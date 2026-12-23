"""Phase 3 Inference call-site UValue probing, call/magic-call synthesis, and binary operator synthesis."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import (
    DiagnosticEngine,
    DiagnosticRecord,
    DiagnosticSeverity,
    is_spec_diag_id,
    spec_diag_index,
)
from mo_check.eval.assumptions import EvalOutcomeKind
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    _unwrap_import_decl,
    eval_comptime_ast_expr,
)
from mo_check.eval.propositions import prove_bool_expr
from mo_check.eval.stage1_fold import (
    IndexParameterReplacer,
    _pvalue_to_param_expr,
)
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
    ScopeKind,
)
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    OriginId,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.transform import (
    DAG_KIND_ORIGIN,
    DAG_KIND_PE,
    DAG_KIND_TRAIT_REF,
    DAG_KIND_TYPE,
    DagWorkItem,
    IndexToDeclHook,
    dag_push_origin_children,
    dag_push_pe_children,
    dag_push_trait_ref_children,
    dag_push_type_children,
    dag_visit_key,
    run_ir_transform_type,
    subst_decl_refs_in_type,
)
from mo_check.ir.types import (
    ArgConvention,
    FnParamSpec,
    PassingKind,
    TypeKind,
    kgen_dtype_byte_size,
)
from mo_check.loader.bridge_ast_helpers import is_ellipsis_param_expr
from mo_check.loader.bridge_origins import intern_origin_union_poc
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.overload import (
    OverloadFitnessMetrics,
    OverloadResolutionResult,
    OverloadResolver,
    OverloadValidity,
    _extract_struct_type_and_params,
    _lookup_type_methods_in_scope,
    _ov_unwrap_dtype_pe,
    _ov_unwrap_int_pe,
    _substitute_type_with_struct_and_fn,
    check_param_slot_bounds_and_types_kind,
    convert_tuple_type_to_tuple_struct,
    resolve_binary_op,
    resolve_in_op,
    resolve_type_call,
)
from mo_check.sema.overload_bounds import (
    _get_deprecated_info,
    _get_unavailable_info,
)
from mo_check.sema.param_helpers import (
    M3FnParamSpec,
    ParamPassingMode,
    _unwrap_closure_trait_fn_type,
    classify_param_spec_passing_mode,
    is_mutable_lvalue_cvalue,
)
from mo_check.sema.param_inf import (
    ParamInfSlot,
    ParamMatcherEnv,
    ParamSlotState,
    _extract_operand_pval_and_type,
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    extract_heterogeneous_pack_elem_types,
    extract_type_from_pe,
    get_bool_type_sema,
    get_int_type_sema,
    is_nonmaterializable_literal_type,
    is_symbolic_or_deferred_type,
    lookup_std_or_prelude_struct,
    pre_align_param,
    resolve_type_projection_sema,
    safe_intern_pvalue,
    subst_mojoc_base_type_params,
    unshift_fn_type_inner_type,
    unwrap_import_decl_fast,
    unwrap_struct_generator_type,
    unwrap_upcast_downcast_pe,
)
from mo_check.sema.solver_ctx import (
    AnyValuePayload,
    ArgUnpackStyle,
    CValue,
    CallOperand,
    CallSyntax,
    ExprContext,
    ExprDest,
    OverloadSet,
    SolverContext,
    UValue,
    ValueCategory,
)
from mo_check.sema.traits import disambiguate_amp_expr
from mo_check.syntax.ast import (
    AstArgUnpackStyle,
    AstBinaryOp,
    AstCallArg,
    AstMagicKind,
    AstUnaryOp,
)
from .infer_attr_sub import (
    _ast_call_args_to_param_and_runtime,
    _eval_call_args_to_operands,
)
from .infer_common_type import (
    _align_direct_call_where_diag,
    _check_rvalue_mut_receiver,
    _is_concrete_op_target,
    _is_deferred_if_else_uvalue_arg,
    _is_direct_inferred_attr_expr,
    _is_untyped_lambda_expr,
    _is_generator_type,
    _make_origin_struct_or_ir_type,
    _try_resolve_or_diagnose_cmp_pair,
    extract_type_or_gen_param_specs,
    probe_param_uvalues_against_specs,
)
from .infer_core import (
    InferCursor,
    InferHooks,
    _call_has_deep_shared_dag,
    _diag_type_name,
    _expr_contains_uvalue_candidate,
    _expr_span,
    _has_ast,
    _is_concrete_non_symbolic_target,
    _is_meta_type_val,
    _lookup_member_on_struct_or_trait,
    _materialize_cvalue,
    _p3_key,
    _poison_expr,
    _push_expr_cond_assumptions,
    _record_expr,
    _simd_fails_bitwise_dtype_constraint,
    _is_ref_type_cvalue,
    _subst_call_arg_origins_in_cvalue,
    _type_exceeds_tree_visit_budget,
    _unwrap_ref_cvalue,
    build_resolved_call_info,
    resolve_nonmaterializable_target,
)
from .infer_type_eval import (
    _eval_type_expr,
    _is_parametric_alias_decl_expr,
    _specialize_mojo_source_anytype_return,
)
from .infer_uvalue_assign import (
    _build_tuple_type_or_struct,
    _finalize_unresolved_lambda_uvalue,
    _subst_cand_slot_type_for_lambda,
    check_assignment_impl,
)


def _ast_arg_exprs(ast_args: List[AstCallArg]) -> List[ExprId]:
    var out = List[ExprId](capacity=len(ast_args))
    for i in range(len(ast_args)):
        out.append(ast_args[i].value)
    return out^


def _ast_arg_keywords(ast_args: List[AstCallArg]) -> List[UInt32]:
    var out = List[UInt32](capacity=len(ast_args))
    for i in range(len(ast_args)):
        out.append(ast_args[i].keyword_sym)
    return out^


def _ast_arg_is_star(ast_args: List[AstCallArg]) -> List[Bool]:
    var out = List[Bool](capacity=len(ast_args))
    for i in range(len(ast_args)):
        out.append(ast_args[i].unpack_style == AstArgUnpackStyle.star)
    return out^


def _eval_call_args_with_if_else_defer(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ast_args: List[AstCallArg],
    is_param_args: Bool,
) -> Tuple[List[CallOperand], List[Int]]:
    """Evaluates call operands while speculatively deferring `if_else` UValue candidates
    (e.g. `takes_color(.red if cond else .blue)`) so unguided synthesis does not emit
    premature `inferred-member-no-context` errors before overload candidate probing.
    """
    var ops = List[CallOperand](capacity=len(ast_args))
    var deferred_idxs = List[Int]()
    for i in range(len(ast_args)):
        var a = ast_args[i]
        var ustyle = ArgUnpackStyle.positional
        if a.unpack_style == AstArgUnpackStyle.star_star:
            ustyle = ArgUnpackStyle.star_star_kwargs
        elif a.unpack_style == AstArgUnpackStyle.star:
            ustyle = ArgUnpackStyle.star_args
        elif a.keyword_sym != 0 or a.unpack_style == AstArgUnpackStyle.keyword:
            ustyle = ArgUnpackStyle.keyword
        var should_defer = (
            _has_ast(cursor, dm)
            and a.value.is_valid()
            and _is_deferred_if_else_uvalue_arg(
                dm.files.asts[Int(cursor.ast_idx)], a.value
            )
        )
        if should_defer:
            var single_a: List[AstCallArg] = [a]
            var _sp_sd = diag.begin_spec_scope()
            var saved_p = cursor.poisoned_exprs.copy()
            var tok = solver.begin_trial(diag)
            _ = _eval_call_args_to_operands(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                single_a,
                is_param_args=is_param_args,
            )
            var had_spec_err = diag.has_spec_errors_since(_sp_sd)
            solver.rollback_trial(tok, diag)
            diag.end_spec_scope_rollback(_sp_sd)
            cursor.poisoned_exprs = saved_p^
            if had_spec_err:
                ops.append(
                    CallOperand(
                        a.value,
                        AnyValuePayload.uvalue(
                            UValue.inferred_base_attr_ref(a.value)
                        ),
                        a.keyword_sym,
                        ustyle,
                    )
                )
                deferred_idxs.append(i)
                continue
        var single_ok: List[AstCallArg] = [a]
        var ev_one = _eval_call_args_to_operands(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            single_ok,
            is_param_args=is_param_args,
        )
        if len(ev_one) > 0:
            ops.append(ev_one[0].copy())
    return (ops^, deferred_idxs^)


def _flush_deferred_if_else_args(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ast_args: List[AstCallArg],
    mut ops: List[CallOperand],
    deferred_idxs: List[Int],
    is_param_args: Bool,
):
    """Re-synthesizes still-unresolved deferred `if_else` UValue operands
    non-speculatively into `diag` when candidate probing did not resolve them.
    """
    for di in range(len(deferred_idxs)):
        var idx = deferred_idxs[di]
        if idx >= 0 and idx < len(ast_args) and idx < len(ops):
            if case .cvalue_idx(_) = ops[idx].value:
                continue
            var single_a: List[AstCallArg] = [ast_args[idx]]
            var ev_one = _eval_call_args_to_operands(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                single_a,
                is_param_args=is_param_args,
            )
            if len(ev_one) > 0:
                ops[idx] = ev_one[0].copy()


def _patch_uvalue_target_fn_params(
    target_pt: TypeId,
    fn_param_decls: SliceSpan,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    explicit_p_ops: List[CallOperand] = List[CallOperand](),
    fn_p_specs: List[FnParamSpec] = List[FnParamSpec](),
) -> TypeId:
    """When a runtime arg target type references candidate fn params (e.g.
    `Layout[Self.T, alignment=alignment]` in `unsafe_with_layout[alignment: Alignment, //]`
    or `alloc[T, alignment=alignment]({length = N})`), first substitutes any
    explicitly passed fn param operands (`T = Scalar[dt]`), then substitutes
    remaining unbound fn params with the struct's own default param exprs (or
    `ellipsis_val`) so `{length = N}` resolves cleanly."""
    var eff_rt_target = target_pt
    if len(explicit_p_ops) > 0 and not fn_param_decls.is_empty():
        var fp_v_exp = dm.arenas.decls.decl_ids_view(fn_param_decls)
        var fp_l_exp = List[DeclId](capacity=len(fp_v_exp))
        for fi_e in range(len(fp_v_exp)):
            fp_l_exp.append(fp_v_exp[fi_e])
        var exp_dmap = Dict[DeclId, ParamExprId]()
        var pos_slot = 0
        for opi in range(len(explicit_p_ops)):
            var p_op = explicit_p_ops[opi].copy()
            var ext_p = _extract_operand_pval_and_type(
                p_op, solver.m4, dm.arenas.types
            )
            var op_pe = ParamExprId.INVALID
            if case .some(op_pv) = ext_p[0]:
                op_pe = safe_intern_pvalue(dm, diag, op_pv, call_span)
            elif ext_p[1].is_valid():
                if case .some(mt_in_p) = _is_meta_type_val(dm, ext_p[1]):
                    op_pe = dm.arenas.param_exprs.make_type(mt_in_p)
            if not op_pe.is_valid():
                if p_op.keyword_sym == 0:
                    pos_slot += 1
                continue
            var target_si = -1
            if p_op.keyword_sym != 0:
                for si_k in range(len(fp_l_exp)):
                    if (
                        si_k < len(fn_p_specs)
                        and fn_p_specs[si_k].name_sym == p_op.keyword_sym
                    ) or (
                        dm.arenas.decls.is_valid_id(fp_l_exp[si_k])
                        and dm.arenas.decls.get_entry(fp_l_exp[si_k]).name_sym
                        == p_op.keyword_sym
                    ):
                        target_si = si_k
                        break
            else:
                while (
                    pos_slot < len(fn_p_specs)
                    and fn_p_specs[pos_slot].passing == PassingKind.infer_only
                ):
                    pos_slot += 1
                if pos_slot < len(fp_l_exp):
                    target_si = pos_slot
                pos_slot += 1
            if target_si >= 0 and target_si < len(fp_l_exp):
                exp_dmap[fp_l_exp[target_si]] = op_pe
        if len(exp_dmap) > 0:
            eff_rt_target = subst_decl_refs_in_type(
                eff_rt_target,
                exp_dmap,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=True,
                unwrap_upcast=False,
            )
    var rt_tc = pre_align_param(eff_rt_target, dm.arenas.types)
    if rt_tc.is_valid() and Int(rt_tc.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(t_sd_r, t_psp) = dm.arenas.types.get(rt_tc).kind:
            var t_psp_c = t_psp
            var t_sd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, t_sd_r, call_span
            )
            if dm.arenas.decls.is_valid_id(t_sd) and not t_psp_c.is_empty():
                if not dm.arenas.decls.has_signature(
                    t_sd
                ) and not dm.active_decls.contains(t_sd):
                    try:
                        _ = solver.materialize_decl_sig(
                            dm, diag, t_sd, call_span
                        )
                    except:
                        pass
                var fd_pds = Set[DeclId]()
                var fp_v = dm.arenas.decls.decl_ids_view(fn_param_decls)
                for fpi in range(len(fp_v)):
                    fd_pds.add(fp_v[fpi])
                var t_sp_span = dm.arenas.decls.get_param_specs(t_sd)
                if t_sp_span.is_empty() and dm.arenas.decls.has_signature(t_sd):
                    var t_st = pre_align_param(
                        dm.arenas.decls.get_signature(t_sd).type_id,
                        dm.arenas.types,
                    )
                    if t_st.is_valid() and Int(t_st.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .type_signature(t_ts) = (
                            dm.arenas.types.get(t_st).kind
                        ):
                            t_sp_span = t_ts
                var t_sps = _snapshot_fn_params(dm.arenas.types, t_sp_span)
                var t_pv = dm.arenas.types.param_slice_view(t_psp_c)
                var is_fd_flags = List[Bool](capacity=len(t_pv))
                var replaced_fn_p = False
                for tpi in range(len(t_pv)):
                    var tp_pe = unwrap_upcast_downcast_pe(dm, t_pv[tpi])
                    var is_fd_p = False
                    if tp_pe.is_valid() and Int(tp_pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(tp_pe.raw)]:
                            case .param_decl_ref(tpd_c, _):
                                if tpd_c in fd_pds:
                                    is_fd_p = True
                            case .param_index_ref(tpd_dp, _, _):
                                if tpd_dp == 0:
                                    is_fd_p = True
                            case _:
                                pass
                    if is_fd_p:
                        replaced_fn_p = True
                    is_fd_flags.append(is_fd_p)
                var new_t_pes = List[ParamExprId](capacity=Int(t_psp_c.count))
                for tpi in range(Int(t_psp_c.count)):
                    var tp_pe = dm.arenas.types.param_slice_view(t_psp_c)[tpi]
                    var is_fd_p = is_fd_flags[tpi]
                    if is_fd_p:
                        if tpi < len(t_sps) and t_sps[tpi].has_default:
                            var def_pe_ok = t_sps[tpi].default_expr.is_valid()
                            if def_pe_ok and Int(
                                t_sps[tpi].default_expr.raw
                            ) < len(dm.arenas.param_exprs.nodes):
                                match dm.arenas.param_exprs.nodes[
                                    Int(t_sps[tpi].default_expr.raw)
                                ]:
                                    case (
                                        .value(.error_pval(_))
                                        | .value(.ellipsis_val())
                                    ):
                                        def_pe_ok = False
                                    case _:
                                        pass
                            if def_pe_ok:
                                var sub_def_pe = t_sps[tpi].default_expr
                                if len(new_t_pes) > 0:
                                    var d_repl_uv = (
                                        IndexParameterReplacer.partial(
                                            ImmSpan(new_t_pes)
                                        )
                                    )
                                    var _sp_tmp_d_uv = diag.begin_spec_scope()
                                    var repl_def = d_repl_uv.replace_expr(
                                        sub_def_pe,
                                        dm.arenas.param_exprs,
                                        dm.arenas.types,
                                        dm.arenas.origins,
                                        dm.arenas.traits,
                                        dm.arenas.constraints,
                                        diag,
                                        call_span,
                                    )
                                    diag.end_spec_scope_rollback(_sp_tmp_d_uv)
                                    if repl_def.is_valid():
                                        sub_def_pe = repl_def
                                var def_still_has_idx = False
                                if sub_def_pe.is_valid() and Int(
                                    sub_def_pe.raw
                                ) < len(dm.arenas.param_exprs.nodes):
                                    match dm.arenas.param_exprs.nodes[
                                        Int(sub_def_pe.raw)
                                    ]:
                                        case .param_index_ref(_, _, _):
                                            def_still_has_idx = True
                                        case .apply(_, a_sp_u, _):
                                            var av_u = (
                                                dm.arenas.param_exprs.args_view(
                                                    a_sp_u
                                                )
                                            )
                                            for aui in range(len(av_u)):
                                                if av_u[aui].is_valid() and Int(
                                                    av_u[aui].raw
                                                ) < len(
                                                    dm.arenas.param_exprs.nodes
                                                ):
                                                    if case .param_index_ref(
                                                        _, _, _
                                                    ) = (
                                                        dm.arenas.param_exprs.nodes[
                                                            Int(av_u[aui].raw)
                                                        ]
                                                    ):
                                                        def_still_has_idx = True
                                                        break
                                        case _:
                                            pass
                                if def_still_has_idx:
                                    def_pe_ok = False
                                else:
                                    new_t_pes.append(sub_def_pe)
                            if not def_pe_ok:
                                var dt_c = pre_align_param(
                                    t_sps[tpi].type_id, dm.arenas.types
                                )
                                var dt_is_struct = False
                                if dt_c.is_valid() and Int(dt_c.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .struct_type(_, _) = (
                                        dm.arenas.types.get(dt_c).kind
                                    ):
                                        dt_is_struct = True
                                if dt_is_struct:
                                    new_t_pes.append(
                                        dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.struct_val(
                                                    dt_c, SliceSpan.EMPTY
                                                )
                                            )
                                        )
                                    )
                                else:
                                    new_t_pes.append(
                                        dm.arenas.param_exprs.intern(
                                            ParamExprNode.param_decl_ref(
                                                t_sd, t_sps[tpi].type_id
                                            )
                                        )
                                    )
                        else:
                            new_t_pes.append(
                                dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(PValue.ellipsis_val())
                                )
                            )
                    else:
                        new_t_pes.append(tp_pe)
                if replaced_fn_p:
                    eff_rt_target = dm.arenas.types.intern(
                        TypeKind.struct_type(
                            t_sd,
                            dm.arenas.types.intern_param_slice(
                                ImmSpan(new_t_pes)
                            ),
                        )
                    )
    return eff_rt_target


def _finalize_uvalue_probed_candidate(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut os: OverloadSet,
    win_fd: DeclId,
    mut explicit_param_operands: List[CallOperand],
    mut runtime_arg_operands: List[CallOperand],
    call_span: FileSpan,
) -> OverloadResolutionResult:
    """Re-evaluates probed UValue param & runtime operands non-speculatively for a unique
    candidate and resolves the call (aligning direct-call `where` diagnostics on failure).
    """
    var resolver = OverloadResolver()
    var win_os = OverloadSet(
        os.scope,
        os.call_expr,
        os.syntax,
        os.base_name_sym,
        os.self_result_type,
        os.contextual_type,
        solver.m4.push_decls([win_fd]),
        False,
        DiagId.INVALID,
    )
    var fsig = dm.arenas.decls.get_signature(win_fd).copy()
    var p_specs_win = List[FnParamSpec]()
    var a_specs = List[FnParamSpec]()
    var win_offset = 0
    var is_method_win = (
        os.syntax == CallSyntax.method_call
        or os.syntax == CallSyntax.method_call_synthetic
        or os.syntax == CallSyntax.type_call
    )
    if case .some(sig_tup) = _unpack_fn_or_generator_sig(
        dm.arenas.types, fsig.type_id
    ):
        var w_pspan = dm.arenas.decls.get_param_specs(win_fd)
        if w_pspan.is_empty():
            w_pspan = sig_tup[0]
        p_specs_win = _snapshot_fn_params(dm.arenas.types, w_pspan)
        a_specs = _snapshot_fn_params(dm.arenas.types, sig_tup[1])
        if (
            is_method_win
            and not dm.arenas.types.fn_metadata(sig_tup[3]).is_static
            and len(a_specs) > 0
            and a_specs[0].name_sym == StringInterner.SYM_SELF
        ):
            win_offset = 1
    var final_p_ops = List[CallOperand](capacity=len(explicit_param_operands))
    var win_pos_p = 0
    for pi in range(len(explicit_param_operands)):
        var op = explicit_param_operands[pi].copy()
        var needs_probe = False
        if case .uvalue(_) = op.value:
            needs_probe = True
        elif _has_ast(cursor, dm) and op.expr.is_valid():
            if _expr_contains_uvalue_candidate(
                dm.files.asts[Int(cursor.ast_idx)], op.expr
            ):
                needs_probe = True
        var target_pt = TypeId.INVALID
        if op.keyword_sym != 0:
            for si in range(len(p_specs_win)):
                if p_specs_win[si].name_sym == op.keyword_sym:
                    target_pt = p_specs_win[si].type_id
                    break
        else:
            while (
                win_pos_p < len(p_specs_win)
                and p_specs_win[win_pos_p].passing == PassingKind.infer_only
            ):
                win_pos_p += 1
            if win_pos_p < len(p_specs_win):
                target_pt = p_specs_win[win_pos_p].type_id
                win_pos_p += 1
        if needs_probe and target_pt.is_valid():
            if os.self_result_type.is_valid():
                target_pt = subst_mojoc_base_type_params(
                    target_pt, os.self_result_type, dm
                )
            target_pt = resolve_type_projection_sema(
                target_pt, solver, dm, diag, call_span
            )
            var p_dest = ExprDest.for_type(
                ExprContext.param_arg,
                target_pt,
                dm.arenas.types.is_error_type(target_pt),
            )
            var cv = hooks.check(
                cursor, cf_ctx, solver, dm, diag, op.expr, p_dest
            )
            if (
                not dm.arenas.types.is_error_type(cv.type_id)
                and not cv.pval
                and cv.type_id.is_valid()
            ):
                var p_fb_fin = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(win_fd, cv.type_id)
                )
                cv.pval = Optional[PValue](PValue.symbolic_param_expr(p_fb_fin))
                cv.is_comptime = True
            var cvi = solver.m4.push_cvalue(cv^)
            op.value = AnyValuePayload.cvalue_idx(cvi)
            explicit_param_operands[pi] = op.copy()
        final_p_ops.append(op^)
    var final_ops = List[CallOperand](capacity=len(runtime_arg_operands))
    for ai in range(len(runtime_arg_operands)):
        var op = runtime_arg_operands[ai].copy()
        var needs_probe = False
        if case .uvalue(_) = op.value:
            needs_probe = True
        elif _has_ast(cursor, dm) and op.expr.is_valid():
            if _expr_contains_uvalue_candidate(
                dm.files.asts[Int(cursor.ast_idx)], op.expr
            ):
                needs_probe = True
        if needs_probe:
            var target_pt = TypeId.INVALID
            if op.keyword_sym != 0:
                for si in range(len(a_specs)):
                    if a_specs[si].name_sym == op.keyword_sym:
                        target_pt = a_specs[si].type_id
                        break
            elif ai + win_offset < len(a_specs):
                target_pt = a_specs[ai + win_offset].type_id
            if target_pt.is_valid():
                if os.self_result_type.is_valid():
                    var eff_os_w = unwrap_struct_generator_type(
                        dm, os.self_result_type
                    )
                    if case .some(st_w) = _extract_struct_type_and_params(
                        dm.arenas.types, eff_os_w
                    ):
                        target_pt = _substitute_type_with_struct_and_fn(
                            target_pt,
                            eff_os_w,
                            st_w[0],
                            st_w[1],
                            win_fd,
                            List[ParamExprId](),
                            dm,
                            diag,
                            call_span,
                            fn_scope_resolved=False,
                        )
                    target_pt = subst_mojoc_base_type_params(
                        target_pt, os.self_result_type, dm
                    )
                target_pt = resolve_type_projection_sema(
                    target_pt, solver, dm, diag, call_span
                )
                target_pt = _patch_uvalue_target_fn_params(
                    target_pt,
                    fsig.param_decls,
                    solver,
                    dm,
                    diag,
                    call_span,
                    explicit_p_ops=final_p_ops,
                    fn_p_specs=p_specs_win,
                )
                var p_dest = ExprDest.for_type(
                    ExprContext.call_arg_value,
                    target_pt,
                    dm.arenas.types.is_error_type(target_pt),
                )
                var cv = hooks.check(
                    cursor, cf_ctx, solver, dm, diag, op.expr, p_dest
                )
                var cvi = solver.m4.push_cvalue(cv^)
                op.value = AnyValuePayload.cvalue_idx(cvi)
                runtime_arg_operands[ai] = op.copy()
        final_ops.append(op^)
    var fin_emitted_non_spec = False
    var fin_tok = solver.begin_trial(diag)
    var final_res = resolver.resolve_call(
        win_os,
        ImmSpan(final_p_ops),
        ImmSpan(final_ops),
        solver,
        dm,
        diag,
        call_span,
        is_speculative=True,
    )
    if final_res.success:
        solver.commit_trial(fin_tok, diag)
    else:
        solver.rollback_trial(fin_tok, diag)
        var resolved_fin_dir = False
        if (
            os.syntax == CallSyntax.method_call
            or os.syntax == CallSyntax.method_call_synthetic
        ) and len(final_ops) > 0:
            var win_os_dir = win_os.copy()
            win_os_dir.syntax = CallSyntax.direct_call
            var fin_dtok = solver.begin_trial(diag)
            var fin_dres = resolver.resolve_call(
                win_os_dir,
                ImmSpan(final_p_ops),
                ImmSpan(final_ops),
                solver,
                dm,
                diag,
                call_span,
                is_speculative=True,
            )
            if fin_dres.success:
                solver.commit_trial(fin_dtok, diag)
                final_res = fin_dres^
                resolved_fin_dir = True
            else:
                solver.rollback_trial(fin_dtok, diag)
        if not resolved_fin_dir:
            fin_emitted_non_spec = True
            final_res = resolver.resolve_call(
                win_os,
                ImmSpan(final_p_ops),
                ImmSpan(final_ops),
                solver,
                dm,
                diag,
                call_span,
                is_speculative=False,
            )
    if not final_res.success:
        _align_direct_call_where_diag(
            win_os,
            final_p_ops,
            final_ops,
            solver,
            dm,
            diag,
            final_res,
            call_span,
        )
    elif not fin_emitted_non_spec:
        _ = _emit_selected_call_stability_diag(
            cursor, dm, diag, final_res.selected_decl, call_span
        )
    return final_res^


def _emit_selected_call_stability_diag(
    cursor: InferCursor,
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    selected_decl: DeclId,
    call_span: FileSpan,
) -> Optional[DiagId]:
    """Emit `@unavailable` error or `@deprecated` warning when a speculative call trial wins.
    """
    if cursor.in_uvalue_probe or not selected_decl.is_valid():
        return None
    var unavail = _get_unavailable_info(dm, selected_decl)
    if unavail[0]:
        return diag.emit(
            "unavailable",
            call_span,
            unavail[1],
            DiagnosticSeverity.error,
        )
    var dep = _get_deprecated_info(dm, selected_decl)
    if dep[0]:
        _ = diag.emit(
            "deprecated",
            call_span,
            dep[1],
            DiagnosticSeverity.warning,
        )
    return None


def _has_unresolved_lambda_operand(ops: List[CallOperand]) -> Bool:
    for i in range(len(ops)):
        if case .uvalue(.unresolved_lambda(_, _)) = ops[i].value:
            return True
    return False


def _finalize_call_unresolved_lambdas(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    os: OverloadSet,
    res: OverloadResolutionResult,
    mut explicit_param_ops: List[CallOperand],
    mut runtime_ops: List[CallOperand],
    span: FileSpan,
) -> Optional[DiagId]:
    """Finalizes every `UValue.unresolved_lambda` operand against the winning
    candidate's substituted parameter/argument callable type ONCE, emitting any
    body diagnostics non-speculatively (`partially-untyped-lambda.md`)."""
    if not _has_unresolved_lambda_operand(
        explicit_param_ops
    ) and not _has_unresolved_lambda_operand(runtime_ops):
        return None
    var fd = _unwrap_import_decl_for_param_inf(
        dm, diag, solver, res.selected_decl, span
    )
    var p_specs = List[FnParamSpec]()
    var a_specs = List[FnParamSpec]()
    var arg_offset = 0
    if dm.arenas.decls.is_valid_id(fd) and dm.arenas.decls.has_signature(fd):
        var fsig = dm.arenas.decls.get_signature(fd).copy()
        if case .some(sig_tup) = _unpack_fn_or_generator_sig(
            dm.arenas.types, fsig.type_id
        ):
            var p_span = dm.arenas.decls.get_param_specs(fd)
            if p_span.is_empty():
                p_span = sig_tup[0]
            p_specs = _snapshot_fn_params(dm.arenas.types, p_span)
            a_specs = _snapshot_fn_params(dm.arenas.types, sig_tup[1])
            var fn_meta = dm.arenas.types.fn_metadata(sig_tup[3])
            var is_method = (
                os.syntax == CallSyntax.method_call
                or os.syntax == CallSyntax.method_call_synthetic
                or os.syntax == CallSyntax.type_call
            )
            if (
                is_method
                and not fn_meta.is_static
                and len(a_specs) > 0
                and a_specs[0].name_sym == StringInterner.SYM_SELF
            ):
                arg_offset = 1
    var res_pes = res.resolved_params.copy()

    var pos_pslot = 0
    for pi in range(len(explicit_param_ops)):
        var target_pt = TypeId.INVALID
        if explicit_param_ops[pi].keyword_sym != 0:
            for si in range(len(p_specs)):
                if p_specs[si].name_sym == explicit_param_ops[pi].keyword_sym:
                    target_pt = p_specs[si].type_id
                    break
        else:
            while pos_pslot < len(p_specs) and (
                p_specs[pos_pslot].passing == PassingKind.infer_only
                or p_specs[pos_pslot].passing == PassingKind.implicit
            ):
                pos_pslot += 1
            if pos_pslot < len(p_specs):
                target_pt = p_specs[pos_pslot].type_id
                pos_pslot += 1
        if case .uvalue(.unresolved_lambda(lam_e, info_idx)) = (
            explicit_param_ops[pi].value
        ):
            var sub_pt = _subst_cand_slot_type_for_lambda(
                target_pt,
                fd,
                res.value.type_id if (
                    os.syntax == CallSyntax.type_call
                    and res.value.type_id.is_valid()
                ) else os.self_result_type,
                res_pes,
                solver,
                dm,
                diag,
                span,
                res.struct_decl,
                res.struct_pspan,
            )
            var fin_av = _finalize_unresolved_lambda_uvalue(
                hooks, cursor, cf_ctx, solver, dm, diag, lam_e, info_idx, sub_pt
            )
            if case .error_val(ed) = fin_av:
                return Optional[DiagId](ed)
            explicit_param_ops[pi].value = fin_av

    var pos_aslot = arg_offset
    for ai in range(len(runtime_ops)):
        var target_at = TypeId.INVALID
        if runtime_ops[ai].keyword_sym != 0:
            for si in range(len(a_specs)):
                if a_specs[si].name_sym == runtime_ops[ai].keyword_sym:
                    target_at = a_specs[si].type_id
                    break
        else:
            if pos_aslot < len(a_specs):
                target_at = a_specs[pos_aslot].type_id
                pos_aslot += 1
        if case .uvalue(.unresolved_lambda(lam_e, info_idx)) = (
            runtime_ops[ai].value
        ):
            var sub_at = _subst_cand_slot_type_for_lambda(
                target_at,
                fd,
                res.value.type_id if (
                    os.syntax == CallSyntax.type_call
                    and res.value.type_id.is_valid()
                ) else os.self_result_type,
                res_pes,
                solver,
                dm,
                diag,
                span,
                res.struct_decl,
                res.struct_pspan,
            )
            var fin_av = _finalize_unresolved_lambda_uvalue(
                hooks, cursor, cf_ctx, solver, dm, diag, lam_e, info_idx, sub_at
            )
            if case .error_val(ed) = fin_av:
                return Optional[DiagId](ed)
            runtime_ops[ai].value = fin_av
    return None


def _try_resolve_call_with_lambda_return_deduction(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    os: OverloadSet,
    mut explicit_param_ops: List[CallOperand],
    mut runtime_ops: List[CallOperand],
    opt_rec_call: Optional[CValue],
    span: FileSpan,
) -> Optional[OverloadResolutionResult]:
    """Fallback when an overload's generic return parameter `R` (e.g.
    `def my_map[R](x: Int, f: Some[def(Int) -> R]) -> R`) is only constrained
    by the body of a `UValue.unresolved_lambda` whose arg types are concrete."""
    if not _has_unresolved_lambda_operand(
        explicit_param_ops
    ) and not _has_unresolved_lambda_operand(runtime_ops):
        return None
    var dv = os.fn_decls.view(ImmSpan(solver.m4.decl_pool))
    var cands = List[DeclId](capacity=len(dv))
    for i in range(len(dv)):
        cands.append(dv[i])
    var resolver = OverloadResolver()
    var winning_cand = DeclId.INVALID
    var win_count = 0
    for ci in range(len(cands)):
        var fd = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, cands[ci], span
        )
        if not dm.arenas.decls.is_valid_id(fd):
            continue
        if not dm.arenas.decls.has_signature(fd) or (
            dm.arenas.decls.get_entry(fd).source_kind
            == DeclOriginSource.mojo_source
            and fd not in dm.finalized_sig_decls
        ):
            try:
                _ = solver.materialize_decl_sig(dm, diag, fd, span)
            except:
                continue
        if not dm.arenas.decls.has_signature(fd):
            continue
        var fsig = dm.arenas.decls.get_signature(fd).copy()
        var sig_opt = _unpack_fn_or_generator_sig(dm.arenas.types, fsig.type_id)
        if not sig_opt:
            continue
        var sig_tup = sig_opt.value()
        var a_specs = _snapshot_fn_params(dm.arenas.types, sig_tup[1])
        var fn_meta = dm.arenas.types.fn_metadata(sig_tup[3])
        var is_method = (
            os.syntax == CallSyntax.method_call
            or os.syntax == CallSyntax.method_call_synthetic
            or os.syntax == CallSyntax.type_call
        )
        var arg_offset = 1 if (
            is_method
            and not fn_meta.is_static
            and len(a_specs) > 0
            and a_specs[0].name_sym == StringInterner.SYM_SELF
        ) else 0
        var _sp_l = diag.begin_spec_scope()
        var saved_p = cursor.poisoned_exprs.copy()
        var tok = solver.begin_trial(diag)
        var trial_rt = runtime_ops.copy()
        var all_fin = True
        var pos_aslot = arg_offset
        for ai in range(len(trial_rt)):
            var target_at = TypeId.INVALID
            if trial_rt[ai].keyword_sym != 0:
                for si in range(len(a_specs)):
                    if a_specs[si].name_sym == trial_rt[ai].keyword_sym:
                        target_at = a_specs[si].type_id
                        break
            else:
                if pos_aslot < len(a_specs):
                    target_at = a_specs[pos_aslot].type_id
                    pos_aslot += 1
            if case .uvalue(.unresolved_lambda(lam_e, info_idx)) = (
                trial_rt[ai].value
            ):
                var sub_at = _subst_cand_slot_type_for_lambda(
                    target_at,
                    fd,
                    os.self_result_type,
                    List[ParamExprId](),
                    solver,
                    dm,
                    diag,
                    span,
                )
                var prev_uvp = cursor.in_uvalue_probe
                cursor.in_uvalue_probe = True
                var fav = _finalize_unresolved_lambda_uvalue(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    lam_e,
                    info_idx,
                    sub_at,
                    allow_unguided_ret_for_generic=True,
                )
                cursor.in_uvalue_probe = prev_uvp
                if case .error_val(_) = fav:
                    all_fin = False
                    break
                trial_rt[ai].value = fav
        var cand_ok = False
        if all_fin:
            var single_os = os.copy()
            var one_d: List[DeclId] = [fd]
            single_os.fn_decls = solver.m4.push_decls(ImmSpan(one_d))
            var tres = resolver.resolve_call(
                single_os,
                ImmSpan(explicit_param_ops),
                ImmSpan(trial_rt),
                solver,
                dm,
                diag,
                span,
                is_speculative=True,
                rec_cv=opt_rec_call,
            )
            cand_ok = tres.success
        solver.rollback_trial(tok, diag)
        diag.end_spec_scope_rollback(_sp_l)
        cursor.poisoned_exprs = saved_p^
        if cand_ok:
            winning_cand = fd
            win_count += 1
    if win_count != 1 or not dm.arenas.decls.is_valid_id(winning_cand):
        return None
    # Materialize the unique winner's lambdas non-speculatively and resolve cleanly!
    var fsig_w = dm.arenas.decls.get_signature(winning_cand).copy()
    var sig_w = _unpack_fn_or_generator_sig(
        dm.arenas.types, fsig_w.type_id
    ).value()
    var a_specs_w = _snapshot_fn_params(dm.arenas.types, sig_w[1])
    var fn_meta_w = dm.arenas.types.fn_metadata(sig_w[3])
    var is_method_w = (
        os.syntax == CallSyntax.method_call
        or os.syntax == CallSyntax.method_call_synthetic
        or os.syntax == CallSyntax.type_call
    )
    var arg_offset_w = 1 if (
        is_method_w
        and not fn_meta_w.is_static
        and len(a_specs_w) > 0
        and a_specs_w[0].name_sym == StringInterner.SYM_SELF
    ) else 0
    var pos_aw = arg_offset_w
    for ai in range(len(runtime_ops)):
        var target_at = TypeId.INVALID
        if runtime_ops[ai].keyword_sym != 0:
            for si in range(len(a_specs_w)):
                if a_specs_w[si].name_sym == runtime_ops[ai].keyword_sym:
                    target_at = a_specs_w[si].type_id
                    break
        else:
            if pos_aw < len(a_specs_w):
                target_at = a_specs_w[pos_aw].type_id
                pos_aw += 1
        if case .uvalue(.unresolved_lambda(lam_e, info_idx)) = (
            runtime_ops[ai].value
        ):
            var sub_at = _subst_cand_slot_type_for_lambda(
                target_at,
                winning_cand,
                os.self_result_type,
                List[ParamExprId](),
                solver,
                dm,
                diag,
                span,
            )
            var fav = _finalize_unresolved_lambda_uvalue(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                lam_e,
                info_idx,
                sub_at,
                allow_unguided_ret_for_generic=True,
            )
            if case .error_val(ed) = fav:
                return OverloadResolutionResult(
                    False,
                    DeclId.INVALID,
                    False,
                    CValue(
                        dm.arenas.types.make_error_type(ed),
                        OriginId.INVALID,
                        ValueCategory.rvalue,
                        False,
                        None,
                    ),
                    OverloadFitnessMetrics(
                        OverloadValidity.invalid,
                        0,
                        False,
                        0,
                        0,
                        False,
                        False,
                    ),
                    ed,
                    False,
                )
            runtime_ops[ai].value = fav
    var win_os = os.copy()
    var win_d: List[DeclId] = [winning_cand]
    win_os.fn_decls = solver.m4.push_decls(ImmSpan(win_d))
    return resolver.resolve_call(
        win_os,
        ImmSpan(explicit_param_ops),
        ImmSpan(runtime_ops),
        solver,
        dm,
        diag,
        span,
        is_speculative=False,
        rec_cv=opt_rec_call,
    )


def _try_resolve_call_with_uvalue_probing(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut os: OverloadSet,
    mut explicit_param_operands: List[CallOperand],
    mut runtime_arg_operands: List[CallOperand],
    call_span: FileSpan,
) -> Optional[OverloadResolutionResult]:
    """Probes candidate parameter types into `UValue.inferred_base_attr_ref` / `if_else`
    call arguments (`ov_take(.only_c2)` vs `take(.red)` `"ambiguous-contextual-member"`).
    """
    var has_uval_arg = False
    for i in range(len(explicit_param_operands)):
        if case .uvalue(uv) = explicit_param_operands[i].value:
            if case .inferred_base_attr_ref(_) = uv:
                has_uval_arg = True
                break
            if case .initializer_lit(_, _) = uv:
                has_uval_arg = True
                break
        elif (
            _has_ast(cursor, dm) and explicit_param_operands[i].expr.is_valid()
        ):
            if _expr_contains_uvalue_candidate(
                dm.files.asts[Int(cursor.ast_idx)],
                explicit_param_operands[i].expr,
            ):
                has_uval_arg = True
                break
    if not has_uval_arg:
        for i in range(len(runtime_arg_operands)):
            if case .uvalue(uv) = runtime_arg_operands[i].value:
                if case .inferred_base_attr_ref(_) = uv:
                    has_uval_arg = True
                    break
                if case .initializer_lit(_, _) = uv:
                    has_uval_arg = True
                    break
            elif (
                _has_ast(cursor, dm) and runtime_arg_operands[i].expr.is_valid()
            ):
                if _expr_contains_uvalue_candidate(
                    dm.files.asts[Int(cursor.ast_idx)],
                    runtime_arg_operands[i].expr,
                ):
                    has_uval_arg = True
                    break
    if not has_uval_arg:
        return None

    var dv = os.fn_decls.view(ImmSpan(solver.m4.decl_pool))
    var cands = List[DeclId](capacity=len(dv))
    for i in range(len(dv)):
        cands.append(dv[i])
    if len(cands) == 0:
        return None

    var matching_cands = List[DeclId]()
    var matching_metrics = List[OverloadFitnessMetrics]()
    var probed_ok_cands = List[DeclId]()
    var resolver = OverloadResolver()
    var has_direct_inferred_attr = False
    var has_direct_init_lit = False
    var has_deferred_if_else_uval = False
    var has_ast_cur = _has_ast(cursor, dm)
    for i in range(len(explicit_param_operands)):
        if case .uvalue(puv_chk) = explicit_param_operands[i].value:
            if case .inferred_base_attr_ref(_) = puv_chk:
                if (
                    has_ast_cur
                    and explicit_param_operands[i].expr.is_valid()
                    and not _is_direct_inferred_attr_expr(
                        dm.files.asts[Int(cursor.ast_idx)],
                        explicit_param_operands[i].expr,
                    )
                ):
                    has_deferred_if_else_uval = True
                else:
                    has_direct_inferred_attr = True
            elif case .initializer_lit(_, _) = puv_chk:
                has_direct_init_lit = True
    for i in range(len(runtime_arg_operands)):
        if case .uvalue(ruv_chk) = runtime_arg_operands[i].value:
            if case .inferred_base_attr_ref(_) = ruv_chk:
                if (
                    has_ast_cur
                    and runtime_arg_operands[i].expr.is_valid()
                    and not _is_direct_inferred_attr_expr(
                        dm.files.asts[Int(cursor.ast_idx)],
                        runtime_arg_operands[i].expr,
                    )
                ):
                    has_deferred_if_else_uval = True
                else:
                    has_direct_inferred_attr = True
            elif case .initializer_lit(_, _) = ruv_chk:
                has_direct_init_lit = True
    var any_symbolic_target = False
    var any_symbolic_init_target = False
    var any_symbolic_deferred_target = False
    var first_attr_err: Optional[Tuple[String, FileSpan, String]] = None
    var first_init_err: Optional[Tuple[String, FileSpan, String]] = None
    var first_deferred_if_else_err: Optional[
        Tuple[String, FileSpan, String]
    ] = None

    for ci in range(len(cands)):
        var fd = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, cands[ci], call_span
        )
        if not dm.arenas.decls.is_valid_id(fd):
            continue
        if not dm.arenas.decls.has_signature(fd) or (
            dm.arenas.decls.get_entry(fd).source_kind
            == DeclOriginSource.mojo_source
            and fd not in dm.finalized_sig_decls
        ):
            try:
                _ = solver.materialize_decl_sig(dm, diag, fd, call_span)
            except:
                continue
        if not dm.arenas.decls.has_signature(fd):
            continue
        var fsig = dm.arenas.decls.get_signature(fd).copy()
        var sig_tup_opt = _unpack_fn_or_generator_sig(
            dm.arenas.types, fsig.type_id
        )
        if not sig_tup_opt:
            continue
        var sig_tup = sig_tup_opt.value()
        var fn_meta = dm.arenas.types.fn_metadata(sig_tup[3])
        var p_spec_span = dm.arenas.decls.get_param_specs(fd)
        if p_spec_span.is_empty():
            p_spec_span = sig_tup[0]
        var p_specs = _snapshot_fn_params(dm.arenas.types, p_spec_span)
        var a_specs = _snapshot_fn_params(dm.arenas.types, sig_tup[1])
        var is_method = (
            os.syntax == CallSyntax.method_call
            or os.syntax == CallSyntax.method_call_synthetic
            or os.syntax == CallSyntax.type_call
        )
        var arg_offset = 1 if (
            is_method
            and not fn_meta.is_static
            and len(a_specs) > 0
            and a_specs[0].name_sym == StringInterner.SYM_SELF
        ) else 0

        var _sp_pd = diag.begin_spec_scope()
        var saved_poisoned = cursor.poisoned_exprs.copy()
        var tok = solver.begin_trial(diag)
        var probed_p_ops = List[CallOperand](
            capacity=len(explicit_param_operands)
        )
        var pos_pslot = 0
        var all_ok = True
        var probed_all_uvalues = True
        for pi in range(len(explicit_param_operands)):
            var op = explicit_param_operands[pi].copy()
            var needs_probe = False
            var is_direct_p_uval = False
            var is_direct_p_init = False
            var is_deferred_p_if_else = False
            if case .uvalue(uv) = op.value:
                if case .inferred_base_attr_ref(_) = uv:
                    needs_probe = True
                    if (
                        has_ast_cur
                        and op.expr.is_valid()
                        and not _is_direct_inferred_attr_expr(
                            dm.files.asts[Int(cursor.ast_idx)], op.expr
                        )
                    ):
                        is_deferred_p_if_else = True
                    else:
                        is_direct_p_uval = True
                elif case .initializer_lit(_, _) = uv:
                    needs_probe = True
                    is_direct_p_init = True
            elif has_ast_cur and op.expr.is_valid():
                if _expr_contains_uvalue_candidate(
                    dm.files.asts[Int(cursor.ast_idx)], op.expr
                ):
                    needs_probe = True
            var target_pt = TypeId.INVALID
            if op.keyword_sym != 0:
                for si in range(len(p_specs)):
                    if p_specs[si].name_sym == op.keyword_sym:
                        target_pt = p_specs[si].type_id
                        break
            else:
                while pos_pslot < len(p_specs) and (
                    p_specs[pos_pslot].passing == PassingKind.infer_only
                    or p_specs[pos_pslot].passing == PassingKind.implicit
                ):
                    pos_pslot += 1
                if pos_pslot < len(p_specs):
                    target_pt = p_specs[pos_pslot].type_id
                    pos_pslot += 1
            if needs_probe:
                if not target_pt.is_valid():
                    probed_all_uvalues = False
                else:
                    if os.self_result_type.is_valid():
                        target_pt = subst_mojoc_base_type_params(
                            target_pt, os.self_result_type, dm
                        )
                    target_pt = resolve_type_projection_sema(
                        target_pt, solver, dm, diag, call_span
                    )
                    var is_conc_p = _is_concrete_non_symbolic_target(
                        target_pt, dm
                    )
                    if is_direct_p_uval and not is_conc_p:
                        any_symbolic_target = True
                    if is_direct_p_init and not is_conc_p:
                        any_symbolic_init_target = True
                    if is_deferred_p_if_else and not is_conc_p:
                        any_symbolic_deferred_target = True
                    var eff_p_target = target_pt
                    if is_direct_p_init and not is_conc_p:
                        # For symbolic param targets like `coefficients: Span[Scalar[dtype], _]`,
                        # synthesize the list/struct literal unguided if `target_pt` contains
                        # unbound candidate params so `[Float32(1.0), ...]` still binds `coefficients`.
                        eff_p_target = TypeId.INVALID
                    var p_dest = ExprDest.for_type(
                        ExprContext.param_arg,
                        eff_p_target,
                        dm.arenas.types.is_error_type(eff_p_target),
                    ) if eff_p_target.is_valid() else ExprDest.unguided(
                        ExprContext.param_arg
                    )
                    var prev_uvp_p = cursor.in_uvalue_probe
                    cursor.in_uvalue_probe = True
                    var cv = hooks.coerce_to_dest(
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        op.value,
                        op.expr,
                        p_dest,
                    ) if is_direct_p_uval else hooks.check(
                        cursor, cf_ctx, solver, dm, diag, op.expr, p_dest
                    )
                    cursor.in_uvalue_probe = prev_uvp_p
                    if (
                        dm.arenas.types.is_error_type(cv.type_id)
                        and is_direct_p_init
                        and not is_conc_p
                    ):
                        # Symbolic list/struct literal parameter (e.g. `polynomial_evaluate[[Float32(1.0), 0.5]](x)`):
                        # preserve symbolic target type with an opaque comptime value so the slot binds cleanly.
                        var p_sym_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(fd, target_pt)
                        )
                        cv = CValue(
                            target_pt,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](
                                PValue.symbolic_param_expr(p_sym_pe)
                            ),
                        )
                    elif (
                        not dm.arenas.types.is_error_type(cv.type_id)
                        and is_direct_p_init
                        and not cv.pval
                    ):
                        # Concrete initializer literal param (e.g. `tile[[tile_size, tile_size_remainder]]`)
                        # whose elements include symbolic comptime params: attach a typed symbolic PValue
                        # so parameter inference binds the slot cleanly.
                        var p_init_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(fd, cv.type_id)
                        )
                        cv = CValue(
                            cv.type_id,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](
                                PValue.symbolic_param_expr(p_init_pe)
                            ),
                        )
                    if dm.arenas.types.is_error_type(cv.type_id):
                        if is_direct_p_uval and not first_attr_err:
                            for ri in range(
                                Int(_sp_pd), len(diag.spec_records)
                            ):
                                if (
                                    not diag.is_record_discarded(
                                        diag.spec_records[ri].id
                                    )
                                    and diag.spec_records[ri].severity
                                    == DiagnosticSeverity.error
                                ):
                                    first_attr_err = (
                                        diag.spec_records[ri].code,
                                        diag.spec_records[ri].span,
                                        diag.spec_records[ri].message,
                                    )
                                    break
                            if not first_attr_err:
                                first_attr_err = (
                                    String("undefined-member"),
                                    call_span,
                                    String(
                                        (
                                            "contextual member does not exist"
                                            " on type '"
                                        ),
                                        _diag_type_name(dm, target_pt),
                                        "'",
                                    ),
                                )
                        elif (
                            is_deferred_p_if_else
                            and is_conc_p
                            and not first_deferred_if_else_err
                        ):
                            for ri in range(
                                Int(_sp_pd), len(diag.spec_records)
                            ):
                                if (
                                    not diag.is_record_discarded(
                                        diag.spec_records[ri].id
                                    )
                                    and diag.spec_records[ri].severity
                                    == DiagnosticSeverity.error
                                    and diag.spec_records[ri].code
                                    != "inferred-member-no-context"
                                ):
                                    first_deferred_if_else_err = (
                                        diag.spec_records[ri].code,
                                        diag.spec_records[ri].span,
                                        diag.spec_records[ri].message,
                                    )
                                    break
                        all_ok = False
                        break
                    if not cv.pval and cv.type_id.is_valid():
                        var p_fb_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(fd, cv.type_id)
                        )
                        cv.pval = Optional[PValue](
                            PValue.symbolic_param_expr(p_fb_pe)
                        )
                        cv.is_comptime = True
                    var cvi = solver.m4.push_cvalue(cv^)
                    op.value = AnyValuePayload.cvalue_idx(cvi)
            probed_p_ops.append(op^)
        var probed_ops = List[CallOperand](capacity=len(runtime_arg_operands))
        for ai in range(len(runtime_arg_operands)):
            if not all_ok:
                break
            var op = runtime_arg_operands[ai].copy()
            var needs_probe = False
            var is_direct_uval_coerce = False
            var is_direct_init_arg = False
            var is_deferred_rt_if_else = False
            if case .uvalue(uv) = op.value:
                if case .inferred_base_attr_ref(_) = uv:
                    needs_probe = True
                    if (
                        has_ast_cur
                        and op.expr.is_valid()
                        and not _is_direct_inferred_attr_expr(
                            dm.files.asts[Int(cursor.ast_idx)], op.expr
                        )
                    ):
                        is_deferred_rt_if_else = True
                    else:
                        is_direct_uval_coerce = True
                elif case .initializer_lit(_, _) = uv:
                    needs_probe = True
                    is_direct_init_arg = True
            elif has_ast_cur and op.expr.is_valid():
                if _expr_contains_uvalue_candidate(
                    dm.files.asts[Int(cursor.ast_idx)], op.expr
                ):
                    needs_probe = True
            if needs_probe:
                var target_pt = TypeId.INVALID
                if op.keyword_sym != 0:
                    for si in range(len(a_specs)):
                        if a_specs[si].name_sym == op.keyword_sym:
                            target_pt = a_specs[si].type_id
                            break
                elif ai + arg_offset < len(a_specs):
                    target_pt = a_specs[ai + arg_offset].type_id
                if not target_pt.is_valid():
                    probed_all_uvalues = False
                if target_pt.is_valid():
                    if os.self_result_type.is_valid():
                        var eff_os_p = unwrap_struct_generator_type(
                            dm, os.self_result_type
                        )
                        if case .some(st_p) = _extract_struct_type_and_params(
                            dm.arenas.types, eff_os_p
                        ):
                            target_pt = _substitute_type_with_struct_and_fn(
                                target_pt,
                                eff_os_p,
                                st_p[0],
                                st_p[1],
                                fd,
                                List[ParamExprId](),
                                dm,
                                diag,
                                call_span,
                                fn_scope_resolved=False,
                            )
                        target_pt = subst_mojoc_base_type_params(
                            target_pt, os.self_result_type, dm
                        )
                    target_pt = resolve_type_projection_sema(
                        target_pt, solver, dm, diag, call_span
                    )
                    var is_conc_rt = _is_concrete_non_symbolic_target(
                        target_pt, dm
                    )
                    if is_direct_uval_coerce and not is_conc_rt:
                        any_symbolic_target = True
                    if is_direct_init_arg and not is_conc_rt:
                        any_symbolic_init_target = True
                    if is_deferred_rt_if_else and not is_conc_rt:
                        any_symbolic_deferred_target = True
                    var eff_rt_target = target_pt
                    if is_direct_init_arg:
                        eff_rt_target = _patch_uvalue_target_fn_params(
                            target_pt,
                            fsig.param_decls,
                            solver,
                            dm,
                            diag,
                            call_span,
                            explicit_p_ops=probed_p_ops,
                            fn_p_specs=p_specs,
                        )
                    var p_dest = ExprDest.for_type(
                        ExprContext.call_arg_value,
                        eff_rt_target,
                        dm.arenas.types.is_error_type(eff_rt_target),
                    )
                    var prev_uvp_p = cursor.in_uvalue_probe
                    cursor.in_uvalue_probe = True
                    var cv = hooks.coerce_to_dest(
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        op.value,
                        op.expr,
                        p_dest,
                    ) if is_direct_uval_coerce else hooks.check(
                        cursor, cf_ctx, solver, dm, diag, op.expr, p_dest
                    )
                    cursor.in_uvalue_probe = prev_uvp_p
                    if dm.arenas.types.is_error_type(cv.type_id):
                        if is_direct_uval_coerce and not first_attr_err:
                            for ri in range(
                                Int(_sp_pd), len(diag.spec_records)
                            ):
                                if (
                                    not diag.is_record_discarded(
                                        diag.spec_records[ri].id
                                    )
                                    and diag.spec_records[ri].severity
                                    == DiagnosticSeverity.error
                                ):
                                    first_attr_err = (
                                        diag.spec_records[ri].code,
                                        diag.spec_records[ri].span,
                                        diag.spec_records[ri].message,
                                    )
                                    break
                            if not first_attr_err:
                                first_attr_err = (
                                    String("undefined-member"),
                                    call_span,
                                    String(
                                        (
                                            "contextual member does not exist"
                                            " on type '"
                                        ),
                                        _diag_type_name(dm, target_pt),
                                        "'",
                                    ),
                                )
                        elif is_direct_init_arg and not first_init_err:
                            for ri in range(
                                Int(_sp_pd), len(diag.spec_records)
                            ):
                                if (
                                    not diag.is_record_discarded(
                                        diag.spec_records[ri].id
                                    )
                                    and diag.spec_records[ri].severity
                                    == DiagnosticSeverity.error
                                ):
                                    first_init_err = (
                                        diag.spec_records[ri].code,
                                        diag.spec_records[ri].span,
                                        diag.spec_records[ri].message,
                                    )
                                    break
                            if not first_init_err:
                                first_init_err = (
                                    String("type-mismatch"),
                                    call_span,
                                    String(
                                        (
                                            "initializer literal cannot convert"
                                            " to '"
                                        ),
                                        _diag_type_name(dm, target_pt),
                                        "'",
                                    ),
                                )
                        elif (
                            is_deferred_rt_if_else
                            and is_conc_rt
                            and not first_deferred_if_else_err
                        ):
                            for ri in range(
                                Int(_sp_pd), len(diag.spec_records)
                            ):
                                if (
                                    not diag.is_record_discarded(
                                        diag.spec_records[ri].id
                                    )
                                    and diag.spec_records[ri].severity
                                    == DiagnosticSeverity.error
                                    and diag.spec_records[ri].code
                                    != "inferred-member-no-context"
                                ):
                                    first_deferred_if_else_err = (
                                        diag.spec_records[ri].code,
                                        diag.spec_records[ri].span,
                                        diag.spec_records[ri].message,
                                    )
                                    break
                        all_ok = False
                        break
                    if not cv.pval and cv.type_id.is_valid():
                        var p_fb_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(fd, cv.type_id)
                        )
                        cv.pval = Optional[PValue](
                            PValue.symbolic_param_expr(p_fb_pe)
                        )
                        cv.is_comptime = True
                    var cvi = solver.m4.push_cvalue(cv^)
                    op.value = AnyValuePayload.cvalue_idx(cvi)
            probed_ops.append(op^)
        if all_ok:
            var sub_os = OverloadSet(
                os.scope,
                os.call_expr,
                os.syntax,
                os.base_name_sym,
                os.self_result_type,
                os.contextual_type,
                solver.m4.push_decls([fd]),
                False,
                DiagId.INVALID,
            )
            var trial_res = resolver.resolve_call(
                sub_os,
                ImmSpan(probed_p_ops),
                ImmSpan(probed_ops),
                solver,
                dm,
                diag,
                call_span,
                is_speculative=True,
            )
            if (
                not trial_res.success
                and (
                    os.syntax == CallSyntax.method_call
                    or os.syntax == CallSyntax.method_call_synthetic
                )
                and len(probed_ops) > 0
            ):
                var sub_os_dir = sub_os.copy()
                sub_os_dir.syntax = CallSyntax.direct_call
                var trial_res_dir = resolver.resolve_call(
                    sub_os_dir,
                    ImmSpan(probed_p_ops),
                    ImmSpan(probed_ops),
                    solver,
                    dm,
                    diag,
                    call_span,
                    is_speculative=True,
                )
                if trial_res_dir.success:
                    trial_res = trial_res_dir^
            if trial_res.success:
                matching_cands.append(fd)
                matching_metrics.append(trial_res.metrics)
            elif probed_all_uvalues:
                probed_ok_cands.append(fd)
        solver.rollback_trial(tok, diag)
        diag.end_spec_scope_rollback(_sp_pd)
        cursor.poisoned_exprs = saved_poisoned^

    if len(matching_cands) >= 2:
        # Apply standard 4-tier OverloadFitness + post-tie ranking (`OverloadSet.cpp:250-328`)
        var best_m = matching_metrics[0]
        for mi in range(1, len(matching_metrics)):
            if matching_metrics[mi].is_better_than(best_m):
                best_m = matching_metrics[mi]
        var filt_idxs = List[Int]()
        for mi in range(len(matching_metrics)):
            if not best_m.is_better_than(matching_metrics[mi]):
                filt_idxs.append(mi)
        if len(filt_idxs) >= 2:
            var has_non_static = False
            for fi in range(len(filt_idxs)):
                if not matching_metrics[filt_idxs[fi]].is_static:
                    has_non_static = True
                    break
            if has_non_static:
                var ns_idxs = List[Int]()
                for fi in range(len(filt_idxs)):
                    if not matching_metrics[filt_idxs[fi]].is_static:
                        ns_idxs.append(filt_idxs[fi])
                filt_idxs = ns_idxs^
        if len(filt_idxs) >= 2:
            var has_explicit_ctor = False
            for fi in range(len(filt_idxs)):
                if not matching_metrics[filt_idxs[fi]].is_implicit_ctor:
                    has_explicit_ctor = True
                    break
            if has_explicit_ctor:
                var ex_idxs = List[Int]()
                for fi in range(len(filt_idxs)):
                    if not matching_metrics[filt_idxs[fi]].is_implicit_ctor:
                        ex_idxs.append(filt_idxs[fi])
                filt_idxs = ex_idxs^
        if len(filt_idxs) >= 2:
            var list_lit_arg_idx = -1
            for ria in range(len(runtime_arg_operands)):
                if case .uvalue(
                    .initializer_lit(InitializerSyntax.list_lit, _)
                ) = runtime_arg_operands[ria].value:
                    list_lit_arg_idx = ria
                    break
            if list_lit_arg_idx >= 0:
                var ll_kw = dm.arenas.interner.intern("__list_literal__")
                var direct_ll_idxs = List[Int]()
                for fi in range(len(filt_idxs)):
                    var cfd = matching_cands[filt_idxs[fi]]
                    if not dm.arenas.decls.has_signature(cfd):
                        continue
                    var cft = pre_align_param(
                        dm.arenas.decls.get_signature(cfd).type_id,
                        dm.arenas.types,
                    )
                    var ca_sp = SliceSpan.EMPTY
                    var c_is_st = False
                    if cft.is_valid() and Int(cft.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .some(cu) = _unpack_fn_or_generator_sig(
                            dm.arenas.types, cft
                        ):
                            ca_sp = cu[1]
                            c_is_st = dm.arenas.types.fn_metadata(
                                cu[3]
                            ).is_static
                    var ca_v = dm.arenas.types.fn_param_slice_view(ca_sp)
                    var c_off = 1 if (
                        os.syntax == CallSyntax.method_call and not c_is_st
                    ) else 0
                    var c_ai = list_lit_arg_idx + c_off
                    if c_ai >= len(ca_v):
                        continue
                    var cp_t = ca_v[c_ai].type_id
                    if os.self_result_type.is_valid():
                        var eff_os_ll = unwrap_struct_generator_type(
                            dm, os.self_result_type
                        )
                        if case .some(st_ll) = _extract_struct_type_and_params(
                            dm.arenas.types, eff_os_ll
                        ):
                            cp_t = _substitute_type_with_struct_and_fn(
                                cp_t,
                                eff_os_ll,
                                st_ll[0],
                                st_ll[1],
                                cfd,
                                List[ParamExprId](),
                                dm,
                                diag,
                                call_span,
                                fn_scope_resolved=False,
                            )
                        cp_t = subst_mojoc_base_type_params(
                            cp_t, os.self_result_type, dm
                        )
                    cp_t = pre_align_param(
                        resolve_type_projection_sema(
                            cp_t, solver, dm, diag, call_span
                        ),
                        dm.arenas.types,
                    )
                    if cp_t.is_valid() and Int(cp_t.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(ll_sd_r, _) = dm.arenas.types.get(
                            cp_t
                        ).kind:
                            var ll_sd = unwrap_import_decl_fast(dm, ll_sd_r)
                            if dm.arenas.decls.is_valid_id(
                                ll_sd
                            ) and dm.arenas.decls.has_signature(ll_sd):
                                var ll_ms = dm.arenas.decls.get_signature(
                                    ll_sd
                                ).members_scope
                                if ll_ms.is_valid():
                                    var ll_inits = (
                                        dm.arenas.scopes.lookup_local(
                                            ll_ms, StringInterner.SYM_INIT
                                        )
                                    )
                                    var has_direct_ll = False
                                    for lii in range(len(ll_inits)):
                                        var lid = unwrap_import_decl_fast(
                                            dm, ll_inits[lii]
                                        )
                                        if not dm.arenas.decls.has_signature(
                                            lid
                                        ):
                                            continue
                                        var lft = pre_align_param(
                                            dm.arenas.decls.get_signature(
                                                lid
                                            ).type_id,
                                            dm.arenas.types,
                                        )
                                        if case .some(
                                            lu
                                        ) = _unpack_fn_or_generator_sig(
                                            dm.arenas.types, lft
                                        ):
                                            var la_v = dm.arenas.types.fn_param_slice_view(
                                                lu[1]
                                            )
                                            for lai in range(len(la_v)):
                                                if la_v[lai].name_sym == ll_kw:
                                                    has_direct_ll = True
                                                    break
                                        if has_direct_ll:
                                            break
                                    if has_direct_ll:
                                        direct_ll_idxs.append(filt_idxs[fi])
                if len(direct_ll_idxs) > 0 and len(direct_ll_idxs) < len(
                    filt_idxs
                ):
                    filt_idxs = direct_ll_idxs^
        if len(filt_idxs) < len(matching_cands):
            var new_cands = List[DeclId](capacity=len(filt_idxs))
            for fi in range(len(filt_idxs)):
                new_cands.append(matching_cands[filt_idxs[fi]])
            matching_cands = new_cands^

    if len(matching_cands) == 1:
        return _finalize_uvalue_probed_candidate(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            os,
            matching_cands[0],
            explicit_param_operands,
            runtime_arg_operands,
            call_span,
        )

    if len(matching_cands) == 0 and len(probed_ok_cands) == 1:
        return _finalize_uvalue_probed_candidate(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            os,
            probed_ok_cands[0],
            explicit_param_operands,
            runtime_arg_operands,
            call_span,
        )

    if len(matching_cands) >= 2:
        var did = diag.emit(
            "ambiguous-contextual-member",
            call_span,
            (
                "contextual member expression is ambiguous across multiple"
                " overloads"
            ),
        )
        for ci in range(len(matching_cands)):
            var cspan = dm.arenas.decls.get_entry(matching_cands[ci]).span
            diag.add_note(
                did,
                cspan if cspan.file.is_valid() else call_span,
                "candidate overload here",
            )
        var err_tid = dm.arenas.types.make_error_type(did)
        return OverloadResolutionResult(
            False,
            DeclId.INVALID,
            False,
            CValue.poisoned(err_tid, did),
            OverloadFitnessMetrics(
                OverloadValidity.invalid,
                0,
                False,
                0,
                0,
                False,
                False,
            ),
            did,
            True,
        )
    if (
        len(matching_cands) == 0
        and has_direct_inferred_attr
        and not any_symbolic_target
    ):
        if case .some(aerr) = first_attr_err:
            var did_m = diag.emit(aerr[0], aerr[1], aerr[2])
            var err_tid_m = dm.arenas.types.make_error_type(did_m)
            return OverloadResolutionResult(
                False,
                DeclId.INVALID,
                False,
                CValue.poisoned(err_tid_m, did_m),
                OverloadFitnessMetrics(
                    OverloadValidity.invalid,
                    0,
                    False,
                    0,
                    0,
                    False,
                    False,
                ),
                did_m,
                False,
            )
    if (
        len(matching_cands) == 0
        and has_direct_init_lit
        and not any_symbolic_init_target
    ):
        if case .some(ierr) = first_init_err:
            var did_i = diag.emit(ierr[0], ierr[1], ierr[2])
            var err_tid_i = dm.arenas.types.make_error_type(did_i)
            return OverloadResolutionResult(
                False,
                DeclId.INVALID,
                False,
                CValue.poisoned(err_tid_i, did_i),
                OverloadFitnessMetrics(
                    OverloadValidity.invalid,
                    0,
                    False,
                    0,
                    0,
                    False,
                    False,
                ),
                did_i,
                False,
            )
    if (
        len(matching_cands) == 0
        and has_deferred_if_else_uval
        and not any_symbolic_deferred_target
    ):
        if case .some(derr) = first_deferred_if_else_err:
            var did_d = diag.emit(derr[0], derr[1], derr[2])
            var err_tid_d = dm.arenas.types.make_error_type(did_d)
            return OverloadResolutionResult(
                False,
                DeclId.INVALID,
                False,
                CValue.poisoned(err_tid_d, did_d),
                OverloadFitnessMetrics(
                    OverloadValidity.invalid,
                    0,
                    False,
                    0,
                    0,
                    False,
                    False,
                ),
                did_d,
                False,
            )
    return None


def _precheck_type_call_bool_splat_and_uvalues(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    resolved_ctor_tid: TypeId,
    rct_c: TypeId,
    mut explicit_param_ops: List[CallOperand],
    mut runtime_ops: List[CallOperand],
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    # Probe contextual `.member` / deferred `if_else` explicit type-call
    # parameter operands against either `generator_type` params (parametric
    # alias `GenAlias[dt: DType] = Box[dt]`) or unspecialized struct params.
    var has_ast_tc = _has_ast(cursor, dm)
    var tc_has_uval_p = False
    for pui in range(len(explicit_param_ops)):
        if case .uvalue(.inferred_base_attr_ref(_)) = explicit_param_ops[
            pui
        ].value:
            tc_has_uval_p = True
            break
        elif has_ast_tc and explicit_param_ops[pui].expr.is_valid():
            if _expr_contains_uvalue_candidate(
                dm.files.asts[Int(cursor.ast_idx)],
                explicit_param_ops[pui].expr,
            ):
                tc_has_uval_p = True
                break
    if tc_has_uval_p:
        var s_pspecs = extract_type_or_gen_param_specs(
            dm, diag, solver, resolved_ctor_tid, DeclId.INVALID, span
        )
        if len(s_pspecs) > 0:
            if case .some(p_err_av) = probe_param_uvalues_against_specs(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                expr,
                s_pspecs,
                explicit_param_ops,
                False,
                span,
            ):
                return p_err_av.copy()

    # Enforce `SIMD[DType.bool, N](value: Bool)` scalar length==1 assertion
    # (`Mojo/stdlib/std/simd.mojo:981`: non-scalar bool splat requires `fill=`).
    if (
        len(runtime_ops) == 1
        and runtime_ops[0].keyword_sym == 0
        and runtime_ops[0].unpack_style == ArgUnpackStyle.positional
    ):
        var simd_dt_chk: Optional[UInt16] = None
        var simd_len_chk: Optional[Int64] = None
        if rct_c.is_valid() and Int(rct_c.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(rct_c).kind:
                case .simd_type(sdt_e, sln_e):
                    simd_dt_chk = _ov_unwrap_dtype_pe(dm, sdt_e)
                    simd_len_chk = _ov_unwrap_int_pe(dm, sln_e)
                case .struct_type(ssd_r, spsp):
                    var ssd_c = ssd_r
                    var spsp_c = spsp
                    var ssd_u = _unwrap_import_decl(dm, diag, ssd_c, span)
                    if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                        ssd_u,
                        dm.arenas.decls,
                        dm.arenas.interner,
                        StdSymbolKind.simd,
                    ):
                        var spv_chk = dm.arenas.types.param_slice_view(spsp_c)
                        if len(spv_chk) >= 2:
                            simd_dt_chk = _ov_unwrap_dtype_pe(dm, spv_chk[0])
                            simd_len_chk = _ov_unwrap_int_pe(dm, spv_chk[1])
                        elif len(explicit_param_ops) >= 2:
                            var ep0_ex = _extract_operand_pval_and_type(
                                explicit_param_ops[0],
                                solver.m4,
                                dm.arenas.types,
                            )
                            var ep1_ex = _extract_operand_pval_and_type(
                                explicit_param_ops[1],
                                solver.m4,
                                dm.arenas.types,
                            )
                            if case .some(pv0_s) = ep0_ex[0]:
                                var pe0_s = safe_intern_pvalue(
                                    dm, diag, pv0_s, span
                                )
                                simd_dt_chk = _ov_unwrap_dtype_pe(dm, pe0_s)
                            if case .some(pv1_s) = ep1_ex[0]:
                                var pe1_s = safe_intern_pvalue(
                                    dm, diag, pv1_s, span
                                )
                                simd_len_chk = _ov_unwrap_int_pe(dm, pe1_s)
                case _:
                    pass
        if (
            simd_dt_chk
            and simd_dt_chk.value() == 1
            and simd_len_chk
            and simd_len_chk.value() != 1
        ):
            var r0_ext = _extract_operand_pval_and_type(
                runtime_ops[0], solver.m4, dm.arenas.types
            )
            var r0_c = pre_align_param(r0_ext[1], dm.arenas.types)
            var r0_is_bool = False
            if r0_c.is_valid() and Int(r0_c.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(r0_c).kind:
                    case .mlir_int_type(bw_s, _):
                        if bw_s == 1:
                            r0_is_bool = True
                    case .struct_type(r0_sd_r, _):
                        var r0_sd = _unwrap_import_decl(dm, diag, r0_sd_r, span)
                        if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                            r0_sd,
                            dm.arenas.decls,
                            dm.arenas.interner,
                            StdSymbolKind.bool_type,
                        ):
                            r0_is_bool = True
                    case _:
                        pass
            if r0_is_bool:
                var did_bs = diag.emit(
                    "unsatisfied-where",
                    span,
                    (
                        "SIMD[DType.bool, N](value: Bool)"
                        " requires scalar length == 1; use"
                        " 'fill=' keyword for splatting"
                    ),
                )
                if cursor.file_id.is_valid():
                    cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
                return Optional[AnyValuePayload](
                    AnyValuePayload.error_val(did_bs)
                )

    # Validate call-site `initializer_lit` / `inferred_base_attr_ref` args
    # against struct `__init__` or `@fieldwise_init` fields (`Box({1: 2})`,
    # `Box[Int][.float32]()`). (`unresolved_lambda` is routed via normal
    # `resolve_type_call` for explicit `__init__`, and finalized against
    # fields for `@fieldwise_init`.)
    var tc_has_uval_arg = False
    var tc_has_unresolved_lam = False
    for pui in range(len(explicit_param_ops)):
        if case .uvalue(.inferred_base_attr_ref(_)) = explicit_param_ops[
            pui
        ].value:
            tc_has_uval_arg = True
            break
    if not tc_has_uval_arg:
        for rui in range(len(runtime_ops)):
            if case .uvalue(r_uv) = runtime_ops[rui].value:
                match r_uv:
                    case .initializer_lit(_, _) | .inferred_base_attr_ref(_):
                        tc_has_uval_arg = True
                        break
                    case .unresolved_lambda(_, _):
                        tc_has_unresolved_lam = True
                    case _:
                        pass
    if tc_has_uval_arg or tc_has_unresolved_lam:
        if case .some(tc_st) = _extract_struct_type_and_params(
            dm.arenas.types, resolved_ctor_tid
        ):
            var tc_sd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, tc_st[0], span
            )
            if dm.arenas.decls.is_valid_id(tc_sd):
                if not dm.arenas.decls.has_body(
                    tc_sd
                ) and not dm.active_decls.contains(tc_sd):
                    try:
                        _ = dm.materialize_decl_body(diag, tc_sd, span)
                    except:
                        pass
                var tc_inits = List[DeclId]()
                if dm.arenas.decls.has_signature(tc_sd):
                    var tc_ms = dm.arenas.decls.get_signature(
                        tc_sd
                    ).members_scope
                    if tc_ms.is_valid():
                        var ih_l = dm.arenas.scopes.lookup_local(
                            tc_ms, StringInterner.SYM_INIT
                        )
                        for ihi in range(len(ih_l)):
                            var id_u = _unwrap_import_decl_for_param_inf(
                                dm, diag, solver, ih_l[ihi], span
                            )
                            if (
                                dm.arenas.decls.is_valid_id(id_u)
                                and dm.arenas.decls.get_entry(id_u).kind
                                == DeclKind.fn_decl
                            ):
                                tc_inits.append(id_u)
                if len(tc_inits) > 0 and tc_has_uval_arg:
                    var tc_probe_os = OverloadSet(
                        cursor.scope,
                        expr,
                        CallSyntax.type_call,
                        StringInterner.SYM_INIT,
                        resolved_ctor_tid,
                        resolved_ctor_tid,
                        solver.m4.push_decls(ImmSpan(tc_inits)),
                        False,
                        DiagId.INVALID,
                    )
                    if case .some(
                        tc_pres
                    ) = _try_resolve_call_with_uvalue_probing(
                        hooks,
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        tc_probe_os,
                        explicit_param_ops,
                        runtime_ops,
                        span,
                    ):
                        if not tc_pres.success:
                            if cursor.file_id.is_valid():
                                cursor.poisoned_exprs.add(
                                    _p3_key(cursor.file_id, expr)
                                )
                            return Optional[AnyValuePayload](
                                AnyValuePayload.error_val(tc_pres.primary_diag)
                            )
                        var out_tc_p = _unwrap_ref_cvalue(
                            tc_pres.value, dm, diag, solver
                        )
                        _record_expr(cursor, solver, expr, out_tc_p.type_id)
                        var out_ip = solver.m4.push_cvalue(out_tc_p^)
                        return Optional[AnyValuePayload](
                            AnyValuePayload.cvalue_idx(out_ip)
                        )
                elif len(tc_inits) == 0 and dm.arenas.decls.has_body(tc_sd):
                    # `@fieldwise_init`: validate UValue args against declared fields
                    var ch_v = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_body(tc_sd).child_decls
                    )
                    var tc_fields = List[DeclId]()
                    for chi in range(len(ch_v)):
                        var cd = ch_v[chi]
                        if (
                            dm.arenas.decls.is_valid_id(cd)
                            and dm.arenas.decls.get_entry(cd).kind
                            == DeclKind.field_decl
                        ):
                            tc_fields.append(cd)
                    if len(tc_fields) > 0:
                        var new_r_ops = List[CallOperand](
                            capacity=len(runtime_ops)
                        )
                        for rui in range(len(runtime_ops)):
                            var rop = runtime_ops[rui].copy()
                            var is_uv_op = False
                            if case .uvalue(r_uv) = rop.value:
                                match r_uv:
                                    case (
                                        .initializer_lit(_, _)
                                        | .inferred_base_attr_ref(_)
                                        | .unresolved_lambda(_, _)
                                    ):
                                        is_uv_op = True
                                    case _:
                                        pass
                            if is_uv_op:
                                var target_f = DeclId.INVALID
                                if rop.keyword_sym != 0:
                                    for fi in range(len(tc_fields)):
                                        if (
                                            dm.arenas.decls.get_entry(
                                                tc_fields[fi]
                                            ).name_sym
                                            == rop.keyword_sym
                                        ):
                                            target_f = tc_fields[fi]
                                            break
                                elif rui < len(tc_fields):
                                    target_f = tc_fields[rui]
                                if dm.arenas.decls.is_valid_id(target_f):
                                    if not dm.arenas.decls.has_signature(
                                        target_f
                                    ):
                                        try:
                                            _ = solver.materialize_decl_sig(
                                                dm, diag, target_f, span
                                            )
                                        except:
                                            pass
                                    if dm.arenas.decls.has_signature(target_f):
                                        var f_tid = (
                                            dm.arenas.decls.get_signature(
                                                target_f
                                            ).type_id
                                        )
                                        if f_tid.is_valid():
                                            f_tid = _substitute_type_with_struct_and_fn(
                                                f_tid,
                                                resolved_ctor_tid,
                                                tc_sd,
                                                tc_st[1],
                                                DeclId.INVALID,
                                                List[ParamExprId](),
                                                dm,
                                                diag,
                                                span,
                                                fn_scope_resolved=False,
                                            )
                                            f_tid = (
                                                resolve_type_projection_sema(
                                                    f_tid,
                                                    solver,
                                                    dm,
                                                    diag,
                                                    span,
                                                )
                                            )
                                            if _is_concrete_non_symbolic_target(
                                                f_tid, dm
                                            ):
                                                var f_dest = ExprDest.for_type(
                                                    ExprContext.call_arg_value,
                                                    f_tid,
                                                    False,
                                                )
                                                var f_cv = hooks.check(
                                                    cursor,
                                                    cf_ctx,
                                                    solver,
                                                    dm,
                                                    diag,
                                                    rop.expr,
                                                    f_dest,
                                                )
                                                if dm.arenas.types.is_error_type(
                                                    f_cv.type_id
                                                ):
                                                    var fed = DiagId.INVALID
                                                    if case .error_type(
                                                        d
                                                    ) = dm.arenas.types.get(
                                                        f_cv.type_id
                                                    ).kind:
                                                        fed = d
                                                    if (
                                                        cursor.file_id.is_valid()
                                                    ):
                                                        cursor.poisoned_exprs.add(
                                                            _p3_key(
                                                                cursor.file_id,
                                                                expr,
                                                            )
                                                        )
                                                    return Optional[
                                                        AnyValuePayload
                                                    ](
                                                        AnyValuePayload.error_val(
                                                            fed
                                                        )
                                                    )
                                                var fcvi = (
                                                    solver.m4.push_cvalue(f_cv^)
                                                )
                                                rop.value = (
                                                    AnyValuePayload.cvalue_idx(
                                                        fcvi
                                                    )
                                                )
                            new_r_ops.append(rop^)
                        runtime_ops = new_r_ops^
    return None


def _is_non_dag_concrete_type(tid: TypeId, dm: DeclMaterializer) -> Bool:
    if not tid.is_valid():
        return False
    var visits = 0
    if _type_exceeds_tree_visit_budget(tid, dm, visits, 256):
        return False
    return _is_concrete_non_symbolic_target(tid, dm)


def _validate_dag_operand_list(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    os: OverloadSet,
    single_cand: Bool,
    specs: List[FnParamSpec],
    arg_offset: Int,
    ast_list: List[AstCallArg],
    ops: List[CallOperand],
    deferred_idxs: List[Int],
    is_param_args: Bool,
    span: FileSpan,
    mut first_dag_err: DiagId,
):
    """Validates ALL unresolved `UValue` operands (both direct `.member` and
    deferred `if_else`) and concrete non-DAG arguments against `specs` on the
    `_call_has_deep_shared_dag` fast-path without triggering exponential walks.
    """
    var def_set = Set[Int]()
    for di in range(len(deferred_idxs)):
        def_set.add(deferred_idxs[di])
    var has_ast = _has_ast(cursor, dm)
    var self_non_dag = False
    if os.self_result_type.is_valid():
        var sv = 0
        self_non_dag = not _type_exceeds_tree_visit_budget(
            os.self_result_type, dm, sv, 256
        )
    var ctx_kind = (
        ExprContext.param_arg if is_param_args else ExprContext.call_arg_value
    )
    var pos_slot = arg_offset
    var has_star_unpack = False
    var supplied_kws = Set[UInt32]()
    for idx in range(len(ops)):
        var op = ops[idx].copy()
        if (
            op.unpack_style == ArgUnpackStyle.star_args
            or op.unpack_style == ArgUnpackStyle.star_star_kwargs
        ):
            has_star_unpack = True
        if op.keyword_sym != 0:
            supplied_kws.add(op.keyword_sym)
        var target_t = TypeId.INVALID
        if (
            single_cand
            and len(specs) > 0
            and op.unpack_style != ArgUnpackStyle.star_args
            and op.unpack_style != ArgUnpackStyle.star_star_kwargs
        ):
            if op.keyword_sym != 0:
                for si in range(len(specs)):
                    if specs[si].name_sym == op.keyword_sym:
                        target_t = specs[si].type_id
                        break
            else:
                if is_param_args:
                    while (
                        pos_slot < len(specs)
                        and specs[pos_slot].passing == PassingKind.infer_only
                    ):
                        pos_slot += 1
                if pos_slot < len(specs):
                    var pk = specs[pos_slot].passing
                    if (
                        pk != PassingKind.variadic_types
                        and pk != PassingKind.variadic_vals
                        and pk != PassingKind.kw_only
                    ):
                        target_t = specs[pos_slot].type_id
                        pos_slot += 1
        var target_ok = False
        if target_t.is_valid():
            var tv = 0
            if not _type_exceeds_tree_visit_budget(target_t, dm, tv, 256):
                if not _is_non_dag_concrete_type(target_t, dm) and self_non_dag:
                    target_t = subst_mojoc_base_type_params(
                        target_t, os.self_result_type, dm
                    )
                target_t = resolve_type_projection_sema(
                    target_t, solver, dm, diag, span
                )
                target_ok = _is_non_dag_concrete_type(target_t, dm)
        var is_def = idx in def_set
        match op.value:
            case .error_val(de):
                if not first_dag_err.is_valid():
                    first_dag_err = de if de.is_valid() else diag.emit(
                        "invalid-expr", span, "invalid call argument"
                    )
            case .uvalue(_):
                if target_ok:
                    var d_dest = ExprDest.for_type(
                        ctx_kind,
                        target_t,
                        dm.arenas.types.is_error_type(target_t),
                    )
                    var use_chk = is_def or (
                        has_ast
                        and op.expr.is_valid()
                        and not _is_direct_inferred_attr_expr(
                            dm.files.asts[Int(cursor.ast_idx)], op.expr
                        )
                    )
                    var arg_e = ast_list[idx].value if (
                        is_def and idx < len(ast_list)
                    ) else op.expr
                    var d_cv = hooks.check(
                        cursor, cf_ctx, solver, dm, diag, arg_e, d_dest
                    ) if use_chk else hooks.coerce_to_dest(
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        op.value,
                        op.expr,
                        d_dest,
                    )
                    if dm.arenas.types.is_error_type(d_cv.type_id):
                        var de = DiagId.INVALID
                        if case .error_type(e0) = dm.arenas.types.get(
                            d_cv.type_id
                        ).kind:
                            de = e0
                        if not de.is_valid():
                            de = diag.emit(
                                "undefined-member",
                                span,
                                String(
                                    (
                                        "contextual member does not exist on"
                                        " type '"
                                    ),
                                    _diag_type_name(dm, target_t),
                                    "'",
                                ),
                            )
                        if not first_dag_err.is_valid():
                            first_dag_err = de
                elif is_def and idx < len(ast_list):
                    var single_d: List[AstCallArg] = [ast_list[idx]]
                    var ev_d = _eval_call_args_to_operands(
                        hooks,
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        single_d,
                        is_param_args=is_param_args,
                    )
                    if len(ev_d) > 0:
                        if case .error_val(de) = ev_d[0].value:
                            if not first_dag_err.is_valid():
                                first_dag_err = (
                                    de if de.is_valid() else diag.emit(
                                        "invalid-expr",
                                        span,
                                        "invalid call argument",
                                    )
                                )
                else:
                    var u_cv = hooks.coerce_to_dest(
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        op.value,
                        op.expr,
                        ExprDest.unguided(ctx_kind),
                    )
                    if dm.arenas.types.is_error_type(u_cv.type_id):
                        var de = DiagId.INVALID
                        if case .error_type(e0) = dm.arenas.types.get(
                            u_cv.type_id
                        ).kind:
                            de = e0
                        if not de.is_valid():
                            de = diag.emit(
                                "inferred-member-no-context",
                                span,
                                (
                                    "cannot resolve inferred member without a"
                                    " contextual type"
                                ),
                            )
                        if not first_dag_err.is_valid():
                            first_dag_err = de
            case .cvalue_idx(cvi):
                if Int(cvi) < len(solver.m4.cvalues):
                    var cv0 = solver.m4.cvalues[Int(cvi)].copy()
                    if dm.arenas.types.is_error_type(cv0.type_id):
                        var de = DiagId.INVALID
                        if case .error_type(e0) = dm.arenas.types.get(
                            cv0.type_id
                        ).kind:
                            de = e0
                        if not de.is_valid():
                            de = diag.emit(
                                "invalid-expr", span, "invalid call argument"
                            )
                        if not first_dag_err.is_valid():
                            first_dag_err = de
                    elif (
                        target_ok
                        and _is_non_dag_concrete_type(cv0.type_id, dm)
                        and (
                            not is_param_args
                            or not _is_meta_type_val(dm, cv0.type_id)
                        )
                    ):
                        var c_cv = hooks.coerce_to_dest(
                            cursor,
                            cf_ctx,
                            solver,
                            dm,
                            diag,
                            op.value,
                            op.expr,
                            ExprDest.for_type(ctx_kind, target_t, False),
                        )
                        if dm.arenas.types.is_error_type(c_cv.type_id):
                            var de = DiagId.INVALID
                            if case .error_type(e0) = dm.arenas.types.get(
                                c_cv.type_id
                            ).kind:
                                de = e0
                            if not de.is_valid():
                                de = diag.emit(
                                    "type-mismatch",
                                    span,
                                    String(
                                        "argument of type '",
                                        _diag_type_name(dm, cv0.type_id),
                                        (
                                            "' cannot be converted to expected"
                                            " type '"
                                        ),
                                        _diag_type_name(dm, target_t),
                                        "'",
                                    ),
                                )
                            if not first_dag_err.is_valid():
                                first_dag_err = de
    if (
        single_cand
        and not is_param_args
        and not first_dag_err.is_valid()
        and not has_star_unpack
        and len(specs) > 0
    ):
        var err_s_dag = dm.arenas.interner.intern("__error__")
        var res_s_dag = dm.arenas.interner.intern("__result__")
        for si in range(pos_slot, len(specs)):
            var sp_rem = specs[si]
            if (
                sp_rem.name_sym == err_s_dag
                or sp_rem.name_sym == res_s_dag
                or sp_rem.convention == ArgConvention.out
                or sp_rem.has_default
                or sp_rem.passing == PassingKind.infer_only
                or sp_rem.passing == PassingKind.implicit
                or sp_rem.passing == PassingKind.variadic_vals
                or sp_rem.passing == PassingKind.variadic_types
                or sp_rem.passing == PassingKind.variadic_kw
            ):
                continue
            if sp_rem.name_sym != 0 and sp_rem.name_sym in supplied_kws:
                continue
            var pnm_dag = String(
                dm.arenas.interner.resolve_ref(sp_rem.name_sym)
            ) if sp_rem.name_sym != 0 else String("#", String(si))
            first_dag_err = diag.emit(
                "missing-argument",
                span,
                String("missing required argument '", pnm_dag, "'"),
            )
            break


@inline(.never)
def _decl_is_async_fn(
    solver: SolverContext, dm: DeclMaterializer, decl: DeclId
) -> Bool:
    if not dm.arenas.decls.is_valid_id(decl):
        return False
    if solver.m4.async_side_table.is_decl_async(decl):
        return True
    if dm.arenas.decls.has_signature(decl):
        var ft = dm.arenas.decls.get_signature(decl).type_id
        if case .some(tup) = _unpack_fn_or_generator_sig(dm.arenas.types, ft):
            if dm.arenas.types.fn_metadata(tup[3]).is_async:
                return True
    if case .some(as_ref) = dm.decl_ast_ref.find(decl):
        if dm.files.has_file(as_ref[0]):
            var as_ai = dm.files.entries[Int(as_ref[0].raw)].ast_idx
            if as_ai != 0xFFFF_FFFF and Int(as_ai) < len(dm.files.asts):
                var as_sk = dm.files.asts[Int(as_ai)].get_stmt(as_ref[1]).kind
                if case .def_decl(as_ddi) = as_sk:
                    if (
                        dm.files.asts[Int(as_ai)]
                        .get_def_decl(as_ddi)
                        .sig.is_async
                    ):
                        return True
    return False


@inline(.never)
def _wrap_async_coroutine_return(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ret_tid: TypeId,
    span: FileSpan,
) -> TypeId:
    var coro_sym = dm.arenas.interner.intern(
        StdSymbols.canonical_name(StdSymbolKind.coroutine)
    )
    var coro_sd = dm.arenas.std_symbols.meta.coroutine_decl
    if not dm.arenas.decls.is_valid_id(coro_sd):
        var coro_hits = dm.lookup_prelude_symbol(diag, coro_sym)
        for chi in range(len(coro_hits)):
            var cd_c = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, coro_hits[chi], span
            )
            if (
                dm.arenas.decls.is_valid_id(cd_c)
                and dm.arenas.decls.get_entry(cd_c).kind == DeclKind.struct_decl
            ):
                coro_sd = cd_c
                break
    if not dm.arenas.decls.is_valid_id(coro_sd):
        for cdi in range(Int(dm.arenas.decls.count())):
            var cd_scan = DeclId(UInt32(cdi))
            ref ce_scan = dm.arenas.decls.get_entry(cd_scan)
            if (
                ce_scan.kind == DeclKind.struct_decl
                and ce_scan.name_sym == coro_sym
            ):
                coro_sd = cd_scan
                break
    if not dm.arenas.decls.is_valid_id(coro_sd):
        try:
            if case .some(cd_std) = dm.lookup_user_symbol_path(
                diag, "std", ["builtin", "_coroutine", "Coroutine"]
            ):
                var cd_u = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, cd_std, span
                )
                if (
                    dm.arenas.decls.is_valid_id(cd_u)
                    and dm.arenas.decls.get_entry(cd_u).kind
                    == DeclKind.struct_decl
                ):
                    coro_sd = cd_u
        except:
            pass
    if dm.arenas.decls.is_valid_id(coro_sd):
        var c_pe0 = dm.arenas.param_exprs.make_type(ret_tid)
        var c_pe1 = dm.arenas.param_exprs.intern(
            ParamExprNode.value(PValue.ellipsis_val())
        )
        var c_pes: List[ParamExprId] = [c_pe0, c_pe1]
        var c_sp = dm.arenas.types.intern_param_slice(ImmSpan(c_pes))
        return dm.arenas.types.intern(TypeKind.struct_type(coro_sd, c_sp))
    return ret_tid


@inline(.never)
def _synth_call_unpack_callee(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    cu: ExprId,
    span: FileSpan,
    mut actual_callee: ExprId,
    mut callee_av: AnyValuePayload,
    mut explicit_param_ops: List[CallOperand],
    mut p_ast_args_saved: List[AstCallArg],
    mut deferred_p_idxs: List[Int],
) -> Optional[AnyValuePayload]:
    var cu_kind = dm.files.asts[Int(cursor.ast_idx)].get_expr(cu).kind
    var callee_is_sub = False
    if case .subscript(sb, sargs_span) = cu_kind:
        var sbu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(sb)
        if sbu.is_valid():
            var sb_av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, sbu)
            if case .error_val(_) = sb_av:
                return Optional[AnyValuePayload](sb_av)
            if case .uvalue(su) = sb_av:
                if case .inferred_base_attr_ref(_) = su:
                    return Optional[AnyValuePayload](
                        AnyValuePayload.uvalue(
                            UValue.inferred_base_attr_ref(expr)
                        )
                    )
            var sb_is_callable_or_type = False
            if case .uvalue(su) = sb_av:
                if case .overload_set(_) = su:
                    sb_is_callable_or_type = True
            elif case .cvalue_idx(cvi) = sb_av:
                if Int(cvi) < len(solver.m4.cvalues):
                    var sb_cv = solver.m4.cvalues[Int(cvi)].copy()
                    var is_alias_gen = False
                    if _is_parametric_alias_decl_expr(
                        cursor, solver, dm, diag, sbu, span
                    ):
                        is_alias_gen = True
                    elif case .some(.generator_val(gd_a, _)) = sb_cv.pval:
                        var ugd = _unwrap_import_decl_for_param_inf(
                            dm, diag, solver, gd_a, span
                        )
                        if (
                            dm.arenas.decls.is_valid_id(ugd)
                            and dm.arenas.decls.get_entry(ugd).kind
                            == DeclKind.alias_decl
                        ):
                            is_alias_gen = True
                    elif case .some(meta_sb) = _is_meta_type_val(
                        dm, sb_cv.type_id
                    ):
                        var msb_c = pre_align_param(meta_sb, dm.arenas.types)
                        if msb_c.is_valid() and Int(msb_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(_, msb_psp) = (
                                dm.arenas.types.get(msb_c).kind
                            ):
                                if not msb_psp.is_empty():
                                    var msb_pv = (
                                        dm.arenas.types.param_slice_view(
                                            msb_psp
                                        )
                                    )
                                    for mbi in range(len(msb_pv)):
                                        if is_ellipsis_param_expr(
                                            dm.arenas, msb_pv[mbi]
                                        ):
                                            is_alias_gen = True
                                            break
                    var sb_is_param_fn = False
                    var sb_tc_f = pre_align_param(
                        sb_cv.type_id, dm.arenas.types
                    )
                    if sb_tc_f.is_valid() and Int(sb_tc_f.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .param_decl_type(sb_pdt) = dm.arenas.types.get(
                            sb_tc_f
                        ).kind:
                            var sb_pdt_u = unwrap_import_decl_fast(dm, sb_pdt)
                            var sb_got_sig = False
                            if dm.arenas.decls.is_valid_id(
                                sb_pdt_u
                            ) and dm.arenas.decls.has_signature(sb_pdt_u):
                                sb_tc_f = pre_align_param(
                                    dm.arenas.decls.get_signature(
                                        sb_pdt_u
                                    ).type_id,
                                    dm.arenas.types,
                                )
                                sb_got_sig = True
                            if not sb_got_sig:
                                if case .some(sb_lcv) = (
                                    cursor.local_cvalues.find(sb_pdt_u)
                                ):
                                    sb_tc_f = pre_align_param(
                                        sb_lcv.type_id, dm.arenas.types
                                    )
                        if sb_tc_f.is_valid() and Int(sb_tc_f.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .some(sb_cl_fn) = (
                                _unwrap_closure_trait_fn_type(dm, sb_tc_f)
                            ):
                                sb_tc_f = pre_align_param(
                                    sb_cl_fn, dm.arenas.types
                                )
                        if sb_tc_f.is_valid() and Int(sb_tc_f.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .fn_type(fn_ps_s, _, _, _) = (
                                dm.arenas.types.get(sb_tc_f).kind
                            ):
                                if not fn_ps_s.is_empty():
                                    sb_is_param_fn = True
                    if not is_alias_gen and (
                        _is_meta_type_val(dm, sb_cv.type_id).__bool__()
                        or _is_generator_type(dm.arenas.types, sb_cv.type_id)
                        or sb_is_param_fn
                    ):
                        sb_is_callable_or_type = True
                    elif not is_alias_gen and not sb_is_callable_or_type:
                        var dcall_sym = dm.arenas.interner.intern("__call__")
                        var dcall_hits = _lookup_member_on_struct_or_trait(
                            sb_cv.type_id, dcall_sym, solver, dm, diag, span
                        )
                        if len(dcall_hits) > 0:
                            var has_param_dcall = False
                            var dcall_kw_match = False
                            var s_av_kws = List[UInt32]()
                            var s_av_chk = dm.files.asts[
                                Int(cursor.ast_idx)
                            ].view_call_args(sargs_span)
                            for sai in range(len(s_av_chk)):
                                if s_av_chk[sai].keyword_sym != 0:
                                    s_av_kws.append(s_av_chk[sai].keyword_sym)
                            for dci in range(len(dcall_hits)):
                                var dcd = _unwrap_import_decl_for_param_inf(
                                    dm, diag, solver, dcall_hits[dci], span
                                )
                                if dm.arenas.decls.is_valid_id(
                                    dcd
                                ) and dm.arenas.decls.has_signature(dcd):
                                    var dcf = pre_align_param(
                                        dm.arenas.decls.get_signature(
                                            dcd
                                        ).type_id,
                                        dm.arenas.types,
                                    )
                                    if case .some(dct) = (
                                        _unpack_fn_or_generator_sig(
                                            dm.arenas.types, dcf
                                        )
                                    ):
                                        if not dct[0].is_empty():
                                            has_param_dcall = True
                                            var dcp = dm.arenas.types.fn_param_slice_view(
                                                dct[0]
                                            )
                                            for sai in range(len(s_av_kws)):
                                                var skw = s_av_kws[sai]
                                                for dpi in range(len(dcp)):
                                                    if dcp[dpi].name_sym == skw:
                                                        dcall_kw_match = True
                                                        break
                                                if dcall_kw_match:
                                                    break
                            if has_param_dcall:
                                if dcall_kw_match:
                                    sb_is_callable_or_type = True
                                else:
                                    var gi_sym = dm.arenas.interner.intern(
                                        "__getitem__"
                                    )
                                    var gi_hits = (
                                        _lookup_member_on_struct_or_trait(
                                            sb_cv.type_id,
                                            gi_sym,
                                            solver,
                                            dm,
                                            diag,
                                            span,
                                        )
                                    )
                                    if len(gi_hits) == 0:
                                        sb_is_callable_or_type = True
            if sb_is_callable_or_type:
                callee_is_sub = True
                actual_callee = sbu
                p_ast_args_saved = _ast_call_args_to_param_and_runtime(
                    dm.files.asts[Int(cursor.ast_idx)], sargs_span
                )
                var p_eval_res = _eval_call_args_with_if_else_defer(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    p_ast_args_saved,
                    is_param_args=True,
                )
                explicit_param_ops = p_eval_res[0].copy()
                deferred_p_idxs = p_eval_res[1].copy()
                callee_av = sb_av
    if not callee_is_sub:
        callee_av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, cu)
        if case .error_val(_) = callee_av:
            return Optional[AnyValuePayload](callee_av)
        if case .uvalue(uv) = callee_av:
            if case .inferred_base_attr_ref(_) = uv:
                return Optional[AnyValuePayload](
                    AnyValuePayload.uvalue(UValue.inferred_base_attr_ref(expr))
                )
            if case .unresolved_lambda(lam_e_c, lidx_c) = uv:
                callee_av = _finalize_unresolved_lambda_uvalue(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    lam_e_c,
                    lidx_c,
                    TypeId.INVALID,
                )
                if case .error_val(_) = callee_av:
                    return Optional[AnyValuePayload](callee_av)

    _ = callee_is_sub
    return None


@inline(.never)
def _synth_call_os_dag_fastpath(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    os: OverloadSet,
    p_ast_args_saved: List[AstCallArg],
    ast_args: List[AstCallArg],
    mut explicit_param_ops: List[CallOperand],
    mut runtime_ops: List[CallOperand],
    deferred_p_idxs: List[Int],
    deferred_rt_idxs: List[Int],
    span: FileSpan,
) -> AnyValuePayload:
    var dag_ret = dm.arenas.types.none_type()
    var dag_p_specs = List[FnParamSpec]()
    var dag_a_specs = List[FnParamSpec]()
    var dag_arg_offset = 0
    var dag_is_single = os.fn_decls.count == 1
    if dag_is_single:
        var dag_d0 = os.fn_decls.view(ImmSpan(solver.m4.decl_pool))[0]
        var dag_fd = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, dag_d0, span
        )
        if dm.arenas.decls.is_valid_id(
            dag_fd
        ) and dm.arenas.decls.has_signature(dag_fd):
            var dag_ft = dm.arenas.decls.get_signature(dag_fd).type_id
            if case .some(dtup) = (
                _unpack_fn_or_generator_sig(
                    dm.arenas.types,
                    pre_align_param(dag_ft, dm.arenas.types),
                )
            ):
                if dtup[2].is_valid():
                    dag_ret = dtup[2]
                dag_p_specs = _snapshot_fn_params(dm.arenas.types, dtup[0])
                dag_a_specs = _snapshot_fn_params(dm.arenas.types, dtup[1])
                var dag_is_method = (
                    os.syntax == CallSyntax.method_call
                    or os.syntax == CallSyntax.method_call_synthetic
                    or os.syntax == CallSyntax.type_call
                )
                if (
                    dag_is_method
                    and not dm.arenas.types.fn_metadata(dtup[3]).is_static
                    and len(dag_a_specs) > 0
                    and dag_a_specs[0].name_sym == StringInterner.SYM_SELF
                ):
                    dag_arg_offset = 1
    # Validate ALL unresolved UValue param/runtime operands
    # and concrete non-DAG args on the DAG fast-path.
    var first_dag_err = DiagId.INVALID
    _validate_dag_operand_list(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        os,
        dag_is_single,
        dag_p_specs,
        0,
        p_ast_args_saved,
        explicit_param_ops,
        deferred_p_idxs,
        True,
        span,
        first_dag_err,
    )
    _validate_dag_operand_list(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        os,
        dag_is_single,
        dag_a_specs,
        dag_arg_offset,
        ast_args,
        runtime_ops,
        deferred_rt_idxs,
        False,
        span,
        first_dag_err,
    )
    if first_dag_err.is_valid():
        if cursor.file_id.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
        return AnyValuePayload.error_val(first_dag_err)
    var dag_cv = CValue(
        dag_ret,
        OriginId.INVALID,
        ValueCategory.rvalue,
        False,
        None,
    )
    _record_expr(cursor, solver, expr, dag_cv.type_id)
    var dag_cvi = solver.m4.push_cvalue(dag_cv^)
    return AnyValuePayload.cvalue_idx(dag_cvi)


@inline(.never)
def _synth_call_os_uvalue_probe_hit(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    os: OverloadSet,
    p_res: OverloadResolutionResult,
    has_self_rec: Bool,
    self_rec_expr: ExprId,
    self_rec_cv: CValue,
    ast_args: List[AstCallArg],
    mut explicit_param_ops: List[CallOperand],
    mut runtime_ops: List[CallOperand],
    span: FileSpan,
) -> AnyValuePayload:
    if not p_res.success:
        if cursor.file_id.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
        return AnyValuePayload.error_val(p_res.primary_diag)
    if case .some(lam_ed_p) = (
        _finalize_call_unresolved_lambdas(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            os,
            p_res,
            explicit_param_ops,
            runtime_ops,
            span,
        )
    ):
        if cursor.file_id.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
        return AnyValuePayload.error_val(lam_ed_p)
    if has_self_rec:
        if case .some(md) = _check_rvalue_mut_receiver(
            cursor,
            solver,
            dm,
            diag,
            p_res.selected_decl,
            self_rec_cv,
            expr,
            span,
        ):
            return AnyValuePayload.error_val(md)
    var p_rec_opt = Optional[CValue](
        self_rec_cv.copy()
    ) if has_self_rec else None
    var p_was_ref = _is_ref_type_cvalue(dm, p_res.value, p_rec_opt)
    var out_cv = _unwrap_ref_cvalue(
        p_res.value,
        dm,
        diag,
        solver,
        p_rec_opt,
        p_res.selected_decl,
    )
    var p_subst_err = _subst_call_arg_origins_in_cvalue(
        out_cv,
        p_res.selected_decl,
        p_rec_opt,
        runtime_ops,
        solver,
        dm,
        was_ref_return=p_was_ref,
        explicit_param_ops=explicit_param_ops,
    )
    _record_expr(cursor, solver, expr, out_cv.type_id)
    cursor.record_call_info(
        expr,
        build_resolved_call_info(
            p_res.selected_decl,
            TypeId.INVALID,
            self_rec_expr,
            _ast_arg_exprs(ast_args),
            out_cv,
            dm,
            _ast_arg_keywords(ast_args),
            _ast_arg_is_star(ast_args),
            subst_error_type=p_subst_err,
        ),
    )
    var cvi = solver.m4.push_cvalue(out_cv^)
    return AnyValuePayload.cvalue_idx(cvi)


@inline(.never)
def _synth_call_os_variadic_param_fallback(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    os: OverloadSet,
    explicit_param_ops: List[CallOperand],
    runtime_ops: List[CallOperand],
    span: FileSpan,
    mut res: OverloadResolutionResult,
    mut resolved_via_fallback: Bool,
):
    var dv_var = os.fn_decls.view(ImmSpan(solver.m4.decl_pool))
    var var_cands = List[DeclId](capacity=len(dv_var))
    for vi in range(len(dv_var)):
        var_cands.append(dv_var[vi])
    for vi in range(len(var_cands)):
        var vfd = var_cands[vi]
        if not dm.arenas.decls.is_valid_id(vfd):
            continue
        if not dm.arenas.decls.has_signature(vfd):
            try:
                _ = solver.materialize_decl_sig(dm, diag, vfd, span)
            except:
                pass
        if not dm.arenas.decls.has_signature(vfd):
            continue
        var vfsig = dm.arenas.decls.get_signature(vfd).copy()
        var v_unp = _unpack_fn_or_generator_sig(
            dm.arenas.types,
            pre_align_param(vfsig.type_id, dm.arenas.types),
        )
        if not v_unp:
            continue
        var vtup = v_unp.value()
        var vpspan = dm.arenas.decls.get_param_specs(vfd)
        if vpspan.is_empty():
            vpspan = vtup[0]
        var vpview = _snapshot_fn_params(dm.arenas.types, vpspan)
        var vaspecs = _snapshot_fn_params(dm.arenas.types, vtup[1])
        var v_idx = -1
        for pi in range(len(vpview)):
            if (
                vpview[pi].passing == PassingKind.variadic_types
                or vpview[pi].passing == PassingKind.variadic_vals
            ):
                v_idx = pi
                break
        if v_idx >= 0 and len(runtime_ops) == 0 and len(vaspecs) == 0:
            # Build resolved params with packed `param_list_val` for `*Ts` / `*vals`
            var r_pids = List[ParamExprId](capacity=len(vpview))
            var can_pack = True
            var pos_k = 0
            for pi in range(len(vpview)):
                if pi == v_idx:
                    var tail_pes = List[ParamExprId]()
                    while (
                        pos_k < len(explicit_param_ops)
                        and explicit_param_ops[pos_k].keyword_sym == 0
                    ):
                        var ex_t = _extract_operand_pval_and_type(
                            explicit_param_ops[pos_k],
                            solver.m4,
                            dm.arenas.types,
                        )
                        if case .some(pv) = ex_t[0]:
                            tail_pes.append(
                                safe_intern_pvalue(dm, diag, pv, span)
                            )
                        else:
                            can_pack = False
                            break
                        pos_k += 1
                    if not can_pack:
                        break
                    var pl_span = dm.arenas.param_exprs.push_args(
                        ImmSpan(tail_pes)
                    )
                    var pl_pv = PValue.param_list_val(
                        vpview[pi].type_id, pl_span
                    )
                    r_pids.append(
                        dm.arenas.param_exprs.intern(ParamExprNode.value(pl_pv))
                    )
                elif (
                    pos_k < len(explicit_param_ops)
                    and explicit_param_ops[pos_k].keyword_sym == 0
                ):
                    var ex_t = _extract_operand_pval_and_type(
                        explicit_param_ops[pos_k],
                        solver.m4,
                        dm.arenas.types,
                    )
                    if case .some(pv) = ex_t[0]:
                        r_pids.append(safe_intern_pvalue(dm, diag, pv, span))
                    else:
                        can_pack = False
                        break
                    pos_k += 1
                elif (
                    vpview[pi].has_default
                    and vpview[pi].default_expr.is_valid()
                ):
                    r_pids.append(vpview[pi].default_expr)
                else:
                    can_pack = False
                    break
            if (
                can_pack
                and pos_k == len(explicit_param_ops)
                and len(r_pids) == len(vpview)
            ):
                var v_m3_specs = List[M3FnParamSpec](capacity=len(vpview))
                for vpi in range(len(vpview)):
                    var vpm = ParamPassingMode.from_passing_kind(
                        vpview[vpi].passing
                    )
                    if (
                        vpm == ParamPassingMode.variadic_types
                        or vpm == ParamPassingMode.variadic_vals
                    ):
                        vpm = classify_param_spec_passing_mode(
                            vpview[vpi].type_id,
                            True,
                            vpm,
                            dm.arenas.types,
                        )
                    v_m3_specs.append(M3FnParamSpec(vpview[vpi], vpm))
                var empty_et = List[TypeId]()
                var vb_chk = check_param_slot_bounds_and_types_kind(
                    ImmSpan(v_m3_specs),
                    ImmSpan(r_pids),
                    ImmSpan(empty_et),
                    solver,
                    dm,
                    diag,
                    span,
                    target_decl=vfd,
                )
                if not vb_chk[0]:
                    continue
                var v_ret = vtup[2]
                var rcv = CValue(
                    v_ret,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    False,
                    None,
                )
                res = OverloadResolutionResult(
                    True,
                    vfd,
                    False,
                    rcv^,
                    res.metrics,
                    DiagId.INVALID,
                    False,
                )
                resolved_via_fallback = True
                break


@inline(.never)
def _synth_call_os_resolve_fallbacks(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut os: OverloadSet,
    mut resolver: OverloadResolver,
    has_self_rec: Bool,
    self_rec_cv: CValue,
    opt_rec_call: Optional[CValue],
    mut explicit_param_ops: List[CallOperand],
    mut runtime_ops: List[CallOperand],
    span: FileSpan,
    mut res: OverloadResolutionResult,
    mut call_emitted_non_spec: Bool,
):
    var is_src_ambig = res.is_ambiguous and not res.has_inconclusive
    var resolved_via_fallback = False
    # Materialized literal tie-breaker (`IntLiteral` -> `Int`,
    # `FloatLiteral` -> `Float64`, `StringLiteral` -> `String`)
    # when overloads tie on implicit conversions (e.g., `Int` vs `Float64`).
    if is_src_ambig and len(runtime_ops) > 0:
        var mat_ops = List[CallOperand](capacity=len(runtime_ops))
        var any_mat = False
        for roi in range(len(runtime_ops)):
            var rop = runtime_ops[roi].copy()
            if case .cvalue_idx(rcvi) = rop.value:
                if Int(rcvi) < len(solver.m4.cvalues):
                    var rcv = solver.m4.cvalues[Int(rcvi)].copy()
                    var mcv = _materialize_cvalue(rcv, solver, dm, diag, span)
                    if mcv.type_id != rcv.type_id:
                        var mcvi = solver.m4.push_cvalue(mcv^)
                        rop.value = AnyValuePayload.cvalue_idx(mcvi)
                        any_mat = True
            mat_ops.append(rop^)
        if any_mat:
            var mtok = solver.begin_trial(diag)
            var mres = resolver.resolve_call(
                os,
                ImmSpan(explicit_param_ops),
                ImmSpan(mat_ops),
                solver,
                dm,
                diag,
                span,
                is_speculative=True,
                rec_cv=opt_rec_call,
            )
            if mres.success:
                solver.commit_trial(mtok, diag)
                res = mres^
                resolved_via_fallback = True
            else:
                solver.rollback_trial(mtok, diag)
    if (
        not is_src_ambig
        and has_self_rec
        and (
            os.syntax == CallSyntax.method_call
            or os.syntax == CallSyntax.method_call_synthetic
        )
    ):
        var rec_idx = solver.m4.push_cvalue(self_rec_cv.copy())
        var dir_ops = List[CallOperand](capacity=1 + len(runtime_ops))
        dir_ops.append(
            CallOperand(
                ExprId.INVALID,
                AnyValuePayload.cvalue_idx(rec_idx),
                0,
                ArgUnpackStyle.positional,
            )
        )
        for roi in range(len(runtime_ops)):
            dir_ops.append(runtime_ops[roi].copy())
        var os_dir = os.copy()
        os_dir.syntax = CallSyntax.direct_call
        var dtok = solver.begin_trial(diag)
        var dres = resolver.resolve_call(
            os_dir,
            ImmSpan(explicit_param_ops),
            ImmSpan(dir_ops),
            solver,
            dm,
            diag,
            span,
            is_speculative=True,
            rec_cv=opt_rec_call,
        )
        if dres.success:
            solver.commit_trial(dtok, diag)
            res = dres^
            resolved_via_fallback = True
        else:
            solver.rollback_trial(dtok, diag)
    if (
        not is_src_ambig
        and not resolved_via_fallback
        and not has_self_rec
        and (
            os.syntax == CallSyntax.method_call
            or os.syntax == CallSyntax.method_call_synthetic
        )
        and len(runtime_ops) > 0
    ):
        var os_dir2 = os.copy()
        os_dir2.syntax = CallSyntax.direct_call
        var dtok2 = solver.begin_trial(diag)
        var dres2 = resolver.resolve_call(
            os_dir2,
            ImmSpan(explicit_param_ops),
            ImmSpan(runtime_ops),
            solver,
            dm,
            diag,
            span,
            is_speculative=True,
            rec_cv=None,
        )
        if dres2.success:
            solver.commit_trial(dtok2, diag)
            res = dres2^
            resolved_via_fallback = True
        else:
            solver.rollback_trial(dtok2, diag)

    if (
        not is_src_ambig
        and not resolved_via_fallback
        and len(explicit_param_ops) > 0
    ):
        _synth_call_os_variadic_param_fallback(
            solver,
            dm,
            diag,
            os,
            explicit_param_ops,
            runtime_ops,
            span,
            res,
            resolved_via_fallback,
        )
    if not is_src_ambig and not resolved_via_fallback:
        if case .some(lret_res) = (
            _try_resolve_call_with_lambda_return_deduction(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                os,
                explicit_param_ops,
                runtime_ops,
                opt_rec_call,
                span,
            )
        ):
            res = lret_res.copy()
            resolved_via_fallback = True
            call_emitted_non_spec = True
    if not resolved_via_fallback:
        call_emitted_non_spec = True
        os.is_erroneous = False
        os.primary_diag = DiagId.INVALID
        res = resolver.resolve_call(
            os,
            ImmSpan(explicit_param_ops),
            ImmSpan(runtime_ops),
            solver,
            dm,
            diag,
            span,
            is_speculative=False,
            rec_cv=opt_rec_call,
        )


@inline(.never)
def _synth_call_os_finalize_winner(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    os: OverloadSet,
    res: OverloadResolutionResult,
    call_emitted_non_spec: Bool,
    has_self_rec: Bool,
    self_rec_expr: ExprId,
    self_rec_cv: CValue,
    ast_args: List[AstCallArg],
    mut explicit_param_ops: List[CallOperand],
    mut runtime_ops: List[CallOperand],
    span: FileSpan,
) -> AnyValuePayload:
    if not res.success:
        if cursor.file_id.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
        return AnyValuePayload.error_val(res.primary_diag)
    if case .some(lam_ed) = _finalize_call_unresolved_lambdas(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        os,
        res,
        explicit_param_ops,
        runtime_ops,
        span,
    ):
        if cursor.file_id.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
        return AnyValuePayload.error_val(lam_ed)
    if not call_emitted_non_spec:
        _ = _emit_selected_call_stability_diag(
            cursor, dm, diag, res.selected_decl, span
        )
    if has_self_rec:
        if case .some(md) = _check_rvalue_mut_receiver(
            cursor,
            solver,
            dm,
            diag,
            res.selected_decl,
            self_rec_cv,
            expr,
            span,
        ):
            return AnyValuePayload.error_val(md)
    var r_rec_opt = Optional[CValue](
        self_rec_cv.copy()
    ) if has_self_rec else None
    var r_was_ref = _is_ref_type_cvalue(dm, res.value, r_rec_opt)
    var out_cv = _unwrap_ref_cvalue(
        res.value,
        dm,
        diag,
        solver,
        r_rec_opt,
        res.selected_decl,
    )
    var r_subst_err = _subst_call_arg_origins_in_cvalue(
        out_cv,
        res.selected_decl,
        r_rec_opt,
        runtime_ops,
        solver,
        dm,
        was_ref_return=r_was_ref,
        explicit_param_ops=explicit_param_ops,
    )
    out_cv.type_id = _specialize_mojo_source_anytype_return(
        hooks,
        res.selected_decl,
        explicit_param_ops,
        self_rec_cv.type_id if has_self_rec else os.self_result_type,
        out_cv.type_id,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        span,
    )
    if (
        out_cv.type_id.is_valid()
        and dm.arenas.decls.is_valid_id(res.selected_decl)
        and dm.arenas.decls.get_entry(res.selected_decl).parent_decl
        == cursor.enclosing_decl
    ):
        var enc_simd_map = Dict[DeclId, ParamExprId]()
        for kv in cursor.local_cvalues.items():
            var ld_k = kv.key
            var lt_v = pre_align_param(kv.value.type_id, dm.arenas.types)
            if lt_v.is_valid() and Int(lt_v.raw) < Int(dm.arenas.types.count()):
                var is_simd_arg = False
                if case .simd_type(_, _) = dm.arenas.types.get(lt_v).kind:
                    is_simd_arg = True
                elif case .struct_type(lsd_r, lpsp) = dm.arenas.types.get(
                    lt_v
                ).kind:
                    if lpsp.count >= 2 and dm.arenas.std_symbols.is_kind(
                        unwrap_import_decl_fast(dm, lsd_r), StdSymbolKind.simd
                    ):
                        is_simd_arg = True
                if is_simd_arg:
                    enc_simd_map[ld_k] = dm.arenas.param_exprs.make_type(lt_v)
        if len(enc_simd_map) > 0:
            out_cv.type_id = subst_decl_refs_in_type(
                out_cv.type_id,
                enc_simd_map,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=True,
                unwrap_upcast=False,
            )
            var out_nested_c = pre_align_param(out_cv.type_id, dm.arenas.types)
            if out_nested_c.is_valid() and Int(out_nested_c.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(nsd_r, npsp) = dm.arenas.types.get(
                    out_nested_c
                ).kind:
                    if npsp.is_empty() and dm.arenas.std_symbols.is_kind(
                        unwrap_import_decl_fast(dm, nsd_r), StdSymbolKind.simd
                    ):
                        if case .some(nref) = dm.decl_ast_ref.find(
                            res.selected_decl
                        ):
                            var n_fid = nref[0]
                            var n_sid = nref[1]
                            if dm.files.has_file(n_fid):
                                var n_ai = dm.files.entries[
                                    Int(n_fid.raw)
                                ].ast_idx
                                if n_ai != 0xFFFF_FFFF and Int(n_ai) < len(
                                    dm.files.asts
                                ):
                                    if case .def_decl(n_ddi) = (
                                        dm.files.asts[Int(n_ai)]
                                        .get_stmt(n_sid)
                                        .kind
                                    ):
                                        var n_ret_e = (
                                            dm.files.asts[Int(n_ai)]
                                            .get_def_decl(n_ddi)
                                            .sig.return_type
                                        )
                                        if n_ret_e.is_valid():
                                            var _sp_nr = diag.begin_spec_scope()
                                            var nr_tok = (
                                                solver.eval_ctx.begin_speculative_diags()
                                            )
                                            var nr_er = eval_comptime_ast_expr(
                                                n_fid,
                                                n_ai,
                                                n_ret_e,
                                                cursor.scope,
                                                dm,
                                                diag,
                                                solver.eval_ctx,
                                                cf_ctx,
                                                require_comptime=False,
                                                is_unevaluated=True,
                                            )
                                            solver.eval_ctx.discard_speculative_diags(
                                                nr_tok, diag
                                            )
                                            solver.eval_ctx.end_speculative_diags(
                                                nr_tok, diag, commit=False
                                            )
                                            diag.end_spec_scope_rollback(_sp_nr)
                                            if (
                                                nr_er.kind
                                                != EvalOutcomeKind.error_poisoned
                                            ):
                                                if case .type_val(
                                                    nr_tv
                                                ) = nr_er.value:
                                                    if (
                                                        nr_tv.is_valid()
                                                        and not dm.arenas.types.is_error_type(
                                                            nr_tv
                                                        )
                                                        and nr_tv
                                                        != dm.arenas.types.type_type()
                                                    ):
                                                        out_cv.type_id = nr_tv

    if _decl_is_async_fn(solver, dm, res.selected_decl):
        out_cv.type_id = _wrap_async_coroutine_return(
            solver, dm, diag, out_cv.type_id, span
        )
    var ret_leak_c = pre_align_param(out_cv.type_id, dm.arenas.types)
    if (
        ret_leak_c.is_valid()
        and Int(ret_leak_c.raw) < Int(dm.arenas.types.count())
        and len(explicit_param_ops) > 0
    ):
        if case .param_index_type(_, pit_idx) = (
            dm.arenas.types.get(ret_leak_c).kind
        ):
            if Int(pit_idx) < len(explicit_param_ops):
                var pit_ex = _extract_operand_pval_and_type(
                    explicit_param_ops[Int(pit_idx)],
                    solver.m4,
                    dm.arenas.types,
                )
                var pit_tv_res = TypeId.INVALID
                if case .some(.type_val(pit_tv)) = pit_ex[0]:
                    pit_tv_res = pit_tv
                elif case .some(pit_mi) = _is_meta_type_val(dm, pit_ex[1]):
                    pit_tv_res = pit_mi
                if pit_tv_res.is_valid():
                    out_cv.type_id = resolve_type_projection_sema(
                        pit_tv_res, solver, dm, diag, span
                    )
                    ret_leak_c = pre_align_param(
                        out_cv.type_id, dm.arenas.types
                    )
    if (
        ret_leak_c.is_valid()
        and Int(ret_leak_c.raw) < Int(dm.arenas.types.count())
        and dm.arenas.decls.is_valid_id(res.selected_decl)
        and res.selected_decl != cursor.enclosing_decl
    ):
        if case .param_decl_type(leak_pd) = (
            dm.arenas.types.get(ret_leak_c).kind
        ):
            if (
                dm.arenas.decls.is_valid_id(leak_pd)
                and dm.arenas.decls.get_entry(leak_pd).parent_decl
                == res.selected_decl
            ):
                out_cv.type_id = dm.arenas.types.type_type()
    _record_expr(cursor, solver, expr, out_cv.type_id)
    cursor.record_call_info(
        expr,
        build_resolved_call_info(
            res.selected_decl,
            TypeId.INVALID,
            self_rec_expr,
            _ast_arg_exprs(ast_args),
            out_cv,
            dm,
            _ast_arg_keywords(ast_args),
            _ast_arg_is_star(ast_args),
            subst_error_type=r_subst_err,
        ),
    )
    var cvi = solver.m4.push_cvalue(out_cv^)
    return AnyValuePayload.cvalue_idx(cvi)


@inline(.never)
def _synth_call_overload_set(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    os_idx: UInt32,
    actual_callee: ExprId,
    p_ast_args_saved: List[AstCallArg],
    ast_args: List[AstCallArg],
    mut explicit_param_ops: List[CallOperand],
    deferred_p_idxs: List[Int],
    span: FileSpan,
) -> AnyValuePayload:
    var os = solver.m4.overload_sets[Int(os_idx)].copy()
    os.call_expr = expr
    var has_self_rec = False
    var self_rec_expr = ExprId.INVALID
    var self_rec_cv = CValue(
        TypeId.INVALID, OriginId.INVALID, ValueCategory.rvalue, False, None
    )
    if (
        os.syntax == CallSyntax.method_call
        or os.syntax == CallSyntax.method_call_synthetic
    ):
        # Synthesize receiver `self` for lvalue / mut-self checking if `actual_callee` is `attr_ref(rec_e, ...)`
        var ac_kind = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(actual_callee).kind
        )
        if case .attr_ref(rec_e, _, _) = ac_kind:
            self_rec_expr = rec_e
            var r_av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, rec_e)
            if case .cvalue_idx(rcvi) = r_av:
                if Int(rcvi) < len(solver.m4.cvalues):
                    var cand_rec_cv = solver.m4.cvalues[Int(rcvi)].copy()
                    var rec_is_meta = False
                    var rct_c = pre_align_param(
                        cand_rec_cv.type_id, dm.arenas.types
                    )
                    if rct_c.is_valid() and Int(rct_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .meta_type(_) = (
                            dm.arenas.types.get(rct_c).kind
                        ):
                            rec_is_meta = True
                    if not rec_is_meta:
                        self_rec_cv = cand_rec_cv^
                        has_self_rec = True

    var rt_eval_res = _eval_call_args_with_if_else_defer(
        hooks, cursor, cf_ctx, solver, dm, diag, ast_args, is_param_args=False
    )
    var runtime_ops = rt_eval_res[0].copy()
    var deferred_rt_idxs = rt_eval_res[1].copy()
    if _call_has_deep_shared_dag(
        os, explicit_param_ops, solver, dm, diag, span
    ):
        return _synth_call_os_dag_fastpath(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            expr,
            os,
            p_ast_args_saved,
            ast_args,
            explicit_param_ops,
            runtime_ops,
            deferred_p_idxs,
            deferred_rt_idxs,
            span,
        )
    if case .some(p_res) = _try_resolve_call_with_uvalue_probing(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        os,
        explicit_param_ops,
        runtime_ops,
        span,
    ):
        return _synth_call_os_uvalue_probe_hit(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            expr,
            os,
            p_res,
            has_self_rec,
            self_rec_expr,
            self_rec_cv,
            ast_args,
            explicit_param_ops,
            runtime_ops,
            span,
        )
    _flush_deferred_if_else_args(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        p_ast_args_saved,
        explicit_param_ops,
        deferred_p_idxs,
        is_param_args=True,
    )
    _flush_deferred_if_else_args(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        ast_args,
        runtime_ops,
        deferred_rt_idxs,
        is_param_args=False,
    )
    var resolver = OverloadResolver()
    var opt_rec_call = Optional[CValue](
        self_rec_cv.copy()
    ) if has_self_rec else None
    var call_emitted_non_spec = False
    var call_tok = solver.begin_trial(diag)
    var res = resolver.resolve_call(
        os,
        ImmSpan(explicit_param_ops),
        ImmSpan(runtime_ops),
        solver,
        dm,
        diag,
        span,
        is_speculative=True,
        rec_cv=opt_rec_call,
    )
    if res.success:
        solver.commit_trial(call_tok, diag)
    else:
        solver.rollback_trial(call_tok, diag)
        _synth_call_os_resolve_fallbacks(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            os,
            resolver,
            has_self_rec,
            self_rec_cv,
            opt_rec_call,
            explicit_param_ops,
            runtime_ops,
            span,
            res,
            call_emitted_non_spec,
        )
    _align_direct_call_where_diag(
        os, explicit_param_ops, runtime_ops, solver, dm, diag, res, span
    )
    return _synth_call_os_finalize_winner(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        os,
        res,
        call_emitted_non_spec,
        has_self_rec,
        self_rec_expr,
        self_rec_cv,
        ast_args,
        explicit_param_ops,
        runtime_ops,
        span,
    )


@inline(.never)
def _synth_call_extract_ctor_target(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ccv: CValue,
    explicit_param_ops: List[CallOperand],
    span: FileSpan,
) -> Optional[TypeId]:
    var ctor_target_opt = _is_meta_type_val(dm, ccv.type_id)
    if not ctor_target_opt:
        var cc_t = pre_align_param(ccv.type_id, dm.arenas.types)
        if (
            len(explicit_param_ops) == 0
            and cc_t.is_valid()
            and Int(cc_t.raw) < Int(dm.arenas.types.count())
        ):
            if case .generator_type(gp_sp_g, gb_g, _) = (
                dm.arenas.types.get(cc_t).kind
            ):
                var gp_g = _snapshot_fn_params(dm.arenas.types, gp_sp_g)
                var has_any_gdef = False
                var gdef_pes = List[ParamExprId](capacity=len(gp_g))
                for gpi in range(len(gp_g)):
                    if (
                        gp_g[gpi].has_default
                        and gp_g[gpi].default_expr.is_valid()
                    ):
                        gdef_pes.append(gp_g[gpi].default_expr)
                        has_any_gdef = True
                    else:
                        gdef_pes.append(ParamExprId.INVALID)
                if has_any_gdef:
                    var gb_in = gb_g
                    if case .some(gb_m) = _is_meta_type_val(dm, gb_in):
                        gb_in = gb_m
                    var repl_gd = IndexParameterReplacer.partial(
                        ImmSpan(gdef_pes)
                    )
                    var sub_gb = repl_gd.replace_type(
                        gb_in,
                        dm.arenas.param_exprs,
                        dm.arenas.types,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        diag,
                        span,
                    )
                    if sub_gb.is_valid():
                        ctor_target_opt = sub_gb
    if not ctor_target_opt:
        var g_unw = unwrap_struct_generator_type(dm, ccv.type_id)
        if g_unw.is_valid() and g_unw != ccv.type_id:
            ctor_target_opt = g_unw
        elif case .some(.generator_val(gd_c_raw, _)) = ccv.pval:
            var gd_c = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, gd_c_raw, span
            )
            if dm.arenas.decls.is_valid_id(gd_c) and dm.arenas.decls.has_body(
                gd_c
            ):
                if case .some(gb_cv) = dm.arenas.decls.get_body(
                    gd_c
                ).comptime_value:
                    match gb_cv:
                        case .type_val(gbt) | .singleton_val(gbt):
                            ctor_target_opt = gbt
                        case .symbolic_param_expr(gb_pe):
                            if gb_pe.is_valid() and Int(gb_pe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(gb_pe.raw)
                                ]:
                                    case (
                                        .type_param(gbt2, _)
                                        | .value(.type_val(gbt2))
                                        | .value(.singleton_val(gbt2))
                                    ):
                                        ctor_target_opt = gbt2
                                    case _:
                                        pass
                        case _:
                            pass

    return ctor_target_opt


@inline(.never)
def _synth_call_ctor_check_trait_init_arity(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    init_cands_abs: List[DeclId],
    runtime_ops: List[CallOperand],
    span: FileSpan,
    mut matched_init_decl: DeclId,
) -> Optional[AnyValuePayload]:
    var has_star_rt_abs = False
    var n_pos_rt_abs = 0
    var kw_rt_syms_abs = List[UInt32]()
    for rai in range(len(runtime_ops)):
        var ru_st = runtime_ops[rai].unpack_style
        if (
            ru_st == ArgUnpackStyle.star_args
            or ru_st == ArgUnpackStyle.star_star_kwargs
        ):
            has_star_rt_abs = True
            break
        if runtime_ops[rai].keyword_sym != 0:
            kw_rt_syms_abs.append(runtime_ops[rai].keyword_sym)
        else:
            n_pos_rt_abs += 1
    if not has_star_rt_abs:
        var any_init_matches_abs = False
        var err_s_abs = dm.arenas.interner.intern("__error__")
        var res_s_abs = dm.arenas.interner.intern("__result__")
        for ici in range(len(init_cands_abs)):
            var icd = unwrap_import_decl_fast(dm, init_cands_abs[ici])
            if not dm.arenas.decls.is_valid_id(icd):
                continue
            if not dm.arenas.decls.has_signature(
                icd
            ) and not dm.active_decls.contains(icd):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, icd, span)
                except:
                    pass
            if not dm.arenas.decls.has_signature(icd):
                any_init_matches_abs = True
                break
            var ict = pre_align_param(
                dm.arenas.decls.get_signature(icd).type_id,
                dm.arenas.types,
            )
            var unp_ic = _unpack_fn_or_generator_sig(dm.arenas.types, ict)
            if not unp_ic:
                any_init_matches_abs = True
                break
            var av_ic = _snapshot_fn_params(dm.arenas.types, unp_ic.value()[1])
            var cand_has_var = False
            var non_out_ic = List[FnParamSpec]()
            for pi_ic in range(len(av_ic)):
                if (
                    av_ic[pi_ic].convention == ArgConvention.out
                    or av_ic[pi_ic].name_sym == err_s_abs
                    or av_ic[pi_ic].name_sym == res_s_abs
                ):
                    continue
                if (
                    av_ic[pi_ic].passing == PassingKind.variadic_vals
                    or av_ic[pi_ic].passing == PassingKind.variadic_types
                    or av_ic[pi_ic].passing == PassingKind.variadic_kw
                ):
                    cand_has_var = True
                    break
                non_out_ic.append(av_ic[pi_ic])
            if cand_has_var:
                any_init_matches_abs = True
                matched_init_decl = icd
                break
            var max_pos_ic = 0
            for pi_ic in range(len(non_out_ic)):
                if non_out_ic[pi_ic].passing != PassingKind.kw_only:
                    max_pos_ic += 1
            if n_pos_rt_abs > max_pos_ic:
                continue
            var kws_ok_ic = True
            var matched_ic = List[Bool](capacity=len(non_out_ic))
            for pi_ic in range(len(non_out_ic)):
                matched_ic.append(pi_ic < n_pos_rt_abs)
            for ki_ic in range(len(kw_rt_syms_abs)):
                var ksym_ic = kw_rt_syms_abs[ki_ic]
                var found_kw_ic = False
                for pi_ic in range(len(non_out_ic)):
                    if (
                        non_out_ic[pi_ic].name_sym == ksym_ic
                        and non_out_ic[pi_ic].passing != PassingKind.pos_only
                        and not matched_ic[pi_ic]
                    ):
                        matched_ic[pi_ic] = True
                        found_kw_ic = True
                        break
                if not found_kw_ic:
                    kws_ok_ic = False
                    break
            if not kws_ok_ic:
                continue
            var req_ok_ic = True
            for pi_ic in range(len(non_out_ic)):
                if not matched_ic[pi_ic] and not non_out_ic[pi_ic].has_default:
                    req_ok_ic = False
                    break
            if req_ok_ic:
                any_init_matches_abs = True
                matched_init_decl = icd
                break
        if not any_init_matches_abs:
            var did_ni2 = diag.emit(
                "no-matching-overload",
                span,
                "invalid initialization: no matching '__init__' overload",
            )
            return Optional[AnyValuePayload](AnyValuePayload.error_val(did_ni2))

    return None


@inline(.never)
def _synth_call_ctor_abstract(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    resolved_ctor_tid: TypeId,
    rct_c: TypeId,
    p_ast_args_saved: List[AstCallArg],
    ast_args: List[AstCallArg],
    mut explicit_param_ops: List[CallOperand],
    mut runtime_ops: List[CallOperand],
    deferred_p_idxs: List[Int],
    deferred_tc_rt_idxs: List[Int],
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    var is_abs_ctor = False
    var is_proj_abs_ctor = False
    var proj_abs_md = DeclId.INVALID
    match dm.arenas.types.get(rct_c).kind:
        case .param_decl_type(_) | .param_index_type(_, _):
            is_abs_ctor = True
        case .type_projection(_, abs_md_p, _):
            if dm.arenas.decls.is_valid_id(abs_md_p):
                is_abs_ctor = True
                is_proj_abs_ctor = True
                proj_abs_md = abs_md_p
        case _:
            pass
    if is_abs_ctor:
        var has_trait_bound_abs = False
        var lookup_init_tid = resolved_ctor_tid
        if case .param_decl_type(abs_pd_r) = (dm.arenas.types.get(rct_c).kind):
            var abs_pd = unwrap_import_decl_fast(dm, abs_pd_r)
            if dm.arenas.decls.is_valid_id(
                abs_pd
            ) and dm.arenas.decls.has_signature(abs_pd):
                var abs_bt = pre_align_param(
                    dm.arenas.decls.get_signature(abs_pd).type_id,
                    dm.arenas.types,
                )
                if case .some(abs_bi) = _is_meta_type_val(dm, abs_bt):
                    abs_bt = pre_align_param(abs_bi, dm.arenas.types)
                if abs_bt.is_valid() and Int(abs_bt.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(abs_bt).kind:
                        case (.trait_type(_) | .trait_intersection(_)):
                            has_trait_bound_abs = True
                        case _:
                            pass
        elif is_proj_abs_ctor and dm.arenas.decls.has_signature(proj_abs_md):
            var pabs_bt = pre_align_param(
                dm.arenas.decls.get_signature(proj_abs_md).type_id,
                dm.arenas.types,
            )
            if case .some(pabs_bi) = _is_meta_type_val(dm, pabs_bt):
                pabs_bt = pre_align_param(pabs_bi, dm.arenas.types)
            if pabs_bt.is_valid() and Int(pabs_bt.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(pabs_bt).kind:
                    case (.trait_type(_) | .trait_intersection(_)):
                        has_trait_bound_abs = True
                        lookup_init_tid = pabs_bt
                    case _:
                        pass
        var abs_matched_init = DeclId.INVALID
        if has_trait_bound_abs:
            var init_sym_abs = dm.arenas.interner.intern("__init__")
            var init_cands_abs = _lookup_member_on_struct_or_trait(
                lookup_init_tid,
                init_sym_abs,
                solver,
                dm,
                diag,
                span,
                cursor.scope,
            )
            if len(init_cands_abs) == 0:
                var did_ni = diag.emit(
                    "no-matching-overload",
                    span,
                    "invalid call to '__init__': no candidates found",
                )
                return Optional[AnyValuePayload](
                    AnyValuePayload.error_val(did_ni)
                )
            # R1-GAP-9b: validate call argument arity and keyword names
            # against the trait bound's `__init__` candidates (e.g.
            # rejecting `T(1, 2)` when `T: Defaultable` only offers `T()`).

            if case .some(arity_err) = _synth_call_ctor_check_trait_init_arity(
                solver,
                dm,
                diag,
                init_cands_abs,
                runtime_ops,
                span,
                abs_matched_init,
            ):
                return Optional[AnyValuePayload](arity_err)
        _flush_deferred_if_else_args(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            p_ast_args_saved,
            explicit_param_ops,
            deferred_p_idxs,
            is_param_args=True,
        )
        _flush_deferred_if_else_args(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_args,
            runtime_ops,
            deferred_tc_rt_idxs,
            is_param_args=False,
        )
        var out_abs = CValue(
            resolved_ctor_tid,
            OriginId.INVALID,
            ValueCategory.rvalue,
            False,
            None,
        )
        _record_expr(cursor, solver, expr, resolved_ctor_tid)
        if abs_matched_init.is_valid():
            cursor.record_call_info(
                expr,
                build_resolved_call_info(
                    abs_matched_init,
                    TypeId.INVALID,
                    ExprId.INVALID,
                    _ast_arg_exprs(ast_args),
                    out_abs,
                    dm,
                    _ast_arg_keywords(ast_args),
                    _ast_arg_is_star(ast_args),
                ),
            )
        var out_i = solver.m4.push_cvalue(out_abs^)
        return Optional[AnyValuePayload](AnyValuePayload.cvalue_idx(out_i))

    return None


@inline(.never)
def _synth_call_ctor_resolve_and_finalize(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    resolved_ctor_tid: TypeId,
    ast_args: List[AstCallArg],
    mut explicit_param_ops: List[CallOperand],
    mut runtime_ops: List[CallOperand],
    span: FileSpan,
) -> AnyValuePayload:
    var tc_emitted_non_spec = False
    var tc_tok = solver.begin_trial(diag)
    var res = resolve_type_call(
        resolved_ctor_tid,
        ImmSpan(explicit_param_ops),
        ImmSpan(runtime_ops),
        solver,
        dm,
        diag,
        span,
        expr,
        cursor.scope,
        is_speculative=True,
    )
    if res.success:
        solver.commit_trial(tc_tok, diag)
    else:
        solver.rollback_trial(tc_tok, diag)
        var tc_resolved_mat = False
        if (
            res.is_ambiguous
            and not res.has_inconclusive
            and len(runtime_ops) > 0
        ):
            var mat_tc_ops = List[CallOperand](capacity=len(runtime_ops))
            var any_tc_mat = False
            for roi in range(len(runtime_ops)):
                var rop = runtime_ops[roi].copy()
                if case .cvalue_idx(rcvi) = rop.value:
                    if Int(rcvi) < len(solver.m4.cvalues):
                        var rcv = solver.m4.cvalues[Int(rcvi)].copy()
                        var mcv = _materialize_cvalue(
                            rcv, solver, dm, diag, span
                        )
                        if mcv.type_id != rcv.type_id:
                            var mcvi = solver.m4.push_cvalue(mcv^)
                            rop.value = AnyValuePayload.cvalue_idx(mcvi)
                            any_tc_mat = True
                mat_tc_ops.append(rop^)
            if any_tc_mat:
                var m_tc_tok = solver.begin_trial(diag)
                var m_tc_res = resolve_type_call(
                    resolved_ctor_tid,
                    ImmSpan(explicit_param_ops),
                    ImmSpan(mat_tc_ops),
                    solver,
                    dm,
                    diag,
                    span,
                    expr,
                    cursor.scope,
                    is_speculative=True,
                )
                if m_tc_res.success:
                    solver.commit_trial(m_tc_tok, diag)
                    res = m_tc_res^
                    tc_resolved_mat = True
                else:
                    solver.rollback_trial(m_tc_tok, diag)
        if not tc_resolved_mat:
            tc_emitted_non_spec = True
            res = resolve_type_call(
                resolved_ctor_tid,
                ImmSpan(explicit_param_ops),
                ImmSpan(runtime_ops),
                solver,
                dm,
                diag,
                span,
                expr,
                cursor.scope,
                is_speculative=False,
            )
    if not res.success:
        if (
            diag.has_record(res.primary_diag)
            and diag.get_record(res.primary_diag).code == "unsatisfied-where"
        ):
            if case .some(st_w) = (
                _extract_struct_type_and_params(
                    dm.arenas.types, resolved_ctor_tid
                )
            ):
                var sd_w = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, st_w[0], span
                )
                if (
                    dm.arenas.decls.is_valid_id(sd_w)
                    and dm.arenas.decls.get_entry(sd_w).source_kind
                    == DeclOriginSource.mojo_source
                    and dm.arenas.decls.has_signature(sd_w)
                    and not dm.arenas.decls.get_signature(
                        sd_w
                    ).where_constraints.is_empty()
                ):
                    if is_spec_diag_id(res.primary_diag):
                        var sidx_w = spec_diag_index(res.primary_diag)
                        if sidx_w >= 0 and sidx_w < len(diag.spec_records):
                            diag.spec_records[sidx_w].code = String(
                                "where-violated"
                            )
                    else:
                        diag.records[Int(res.primary_diag.raw)].code = String(
                            "where-violated"
                        )
        if cursor.file_id.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
        return AnyValuePayload.error_val(res.primary_diag)
    if not tc_emitted_non_spec:
        _ = _emit_selected_call_stability_diag(
            cursor, dm, diag, res.selected_decl, span
        )
    var tc_self_fin = res.value.type_id if res.value.type_id.is_valid() else (
        resolved_ctor_tid
    )
    var tc_fin_os = OverloadSet(
        cursor.scope,
        expr,
        CallSyntax.type_call,
        StringInterner.SYM_INIT,
        tc_self_fin,
        tc_self_fin,
        SliceSpan.EMPTY,
        False,
        DiagId.INVALID,
    )
    if case .some(tc_lam_ed) = (
        _finalize_call_unresolved_lambdas(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            tc_fin_os,
            res,
            explicit_param_ops,
            runtime_ops,
            span,
        )
    ):
        if cursor.file_id.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
        return AnyValuePayload.error_val(tc_lam_ed)
    var tc_was_ref = _is_ref_type_cvalue(dm, res.value)
    var out_tc = _unwrap_ref_cvalue(res.value, dm, diag, solver)
    if not out_tc.pval and len(runtime_ops) == 1:
        var tc_can = pre_align_param(out_tc.type_id, dm.arenas.types)
        if tc_can.is_valid() and Int(tc_can.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(tc_sd_r, _) = (
                dm.arenas.types.get(tc_can).kind
            ):
                var tc_sd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, tc_sd_r, span
                )
                if dm.arenas.std_symbols.is_kind(tc_sd, StdSymbolKind.dtype):
                    if case .cvalue_idx(d_cvi) = (runtime_ops[0].value):
                        if Int(d_cvi) < len(solver.m4.cvalues):
                            if case .some(.dtype_val(d_code)) = (
                                solver.m4.cvalues[Int(d_cvi)].pval
                            ):
                                out_tc.pval = Optional[PValue](
                                    PValue.dtype_val(d_code)
                                )
                                out_tc.is_comptime = True
    var tc_subst_err = _subst_call_arg_origins_in_cvalue(
        out_tc,
        res.selected_decl,
        None,
        runtime_ops,
        solver,
        dm,
        was_ref_return=tc_was_ref,
        explicit_param_ops=explicit_param_ops,
    )
    _record_expr(cursor, solver, expr, out_tc.type_id)
    cursor.record_call_info(
        expr,
        build_resolved_call_info(
            res.selected_decl,
            TypeId.INVALID,
            ExprId.INVALID,
            _ast_arg_exprs(ast_args),
            out_tc,
            dm,
            _ast_arg_keywords(ast_args),
            _ast_arg_is_star(ast_args),
            subst_error_type=tc_subst_err,
        ),
    )
    var out_i = solver.m4.push_cvalue(out_tc^)
    return AnyValuePayload.cvalue_idx(out_i)


@inline(.never)
def _synth_call_ctor(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    ccv: CValue,
    ctor_target_tid: TypeId,
    p_ast_args_saved: List[AstCallArg],
    ast_args: List[AstCallArg],
    mut explicit_param_ops: List[CallOperand],
    deferred_p_idxs: List[Int],
    span: FileSpan,
) -> AnyValuePayload:
    if dm.arenas.types.is_error_type(ctor_target_tid):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(ctor_target_tid).kind:
            ed = d
        return AnyValuePayload.error_val(ed)
    var resolved_ctor_tid = resolve_type_projection_sema(
        ctor_target_tid, solver, dm, diag, span
    )
    var tc_rt_eval = _eval_call_args_with_if_else_defer(
        hooks, cursor, cf_ctx, solver, dm, diag, ast_args, is_param_args=False
    )
    var runtime_ops = tc_rt_eval[0].copy()
    var deferred_tc_rt_idxs = tc_rt_eval[1].copy()
    var rct_c = pre_align_param(resolved_ctor_tid, dm.arenas.types)
    if rct_c.is_valid() and Int(rct_c.raw) < Int(dm.arenas.types.count()):
        if case .some(abs_av) = _synth_call_ctor_abstract(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            expr,
            resolved_ctor_tid,
            rct_c,
            p_ast_args_saved,
            ast_args,
            explicit_param_ops,
            runtime_ops,
            deferred_p_idxs,
            deferred_tc_rt_idxs,
            span,
        ):
            return abs_av
    var precheck_ctor_tid = ccv.type_id if _is_generator_type(
        dm.arenas.types, ccv.type_id
    ) else resolved_ctor_tid
    if case .some(pre_av) = _precheck_type_call_bool_splat_and_uvalues(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        precheck_ctor_tid,
        rct_c,
        explicit_param_ops,
        runtime_ops,
        span,
    ):
        return pre_av.copy()
    _flush_deferred_if_else_args(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        p_ast_args_saved,
        explicit_param_ops,
        deferred_p_idxs,
        is_param_args=True,
    )
    _flush_deferred_if_else_args(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        ast_args,
        runtime_ops,
        deferred_tc_rt_idxs,
        is_param_args=False,
    )
    return _synth_call_ctor_resolve_and_finalize(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        resolved_ctor_tid,
        ast_args,
        explicit_param_ops,
        runtime_ops,
        span,
    )


@inline(.never)
def _synth_call_unwrap_indirect_fn_type(
    cursor: InferCursor,
    mut dm: DeclMaterializer,
    mut ct: TypeId,
    mut pfd_fn_owner: DeclId,
):
    var fk = dm.arenas.types.get(ct).kind
    if case .param_decl_type(pfd_c) = fk:
        var pfd_u = unwrap_import_decl_fast(dm, pfd_c)
        var pfd_bound_t = TypeId.INVALID
        if dm.arenas.decls.is_valid_id(pfd_u) and dm.arenas.decls.has_signature(
            pfd_u
        ):
            pfd_bound_t = pre_align_param(
                dm.arenas.decls.get_signature(pfd_u).type_id,
                dm.arenas.types,
            )
        elif case .some(pfd_cv) = cursor.local_cvalues.find(pfd_u):
            pfd_bound_t = pre_align_param(pfd_cv.type_id, dm.arenas.types)
        if pfd_bound_t.is_valid() and Int(pfd_bound_t.raw) < Int(
            dm.arenas.types.count()
        ):
            match dm.arenas.types.get(pfd_bound_t).kind:
                case .fn_type(_, _, _, _) | .some_trait(_):
                    ct = pfd_bound_t
                    fk = dm.arenas.types.get(ct).kind
                    if dm.arenas.decls.is_valid_id(pfd_u):
                        pfd_fn_owner = dm.arenas.decls.get_entry(
                            pfd_u
                        ).parent_decl
                case _:
                    pass
    if case .some_trait(tr_inner) = fk:
        var tr_c = pre_align_param(tr_inner, dm.arenas.types)
        if tr_c.is_valid() and Int(tr_c.raw) < Int(dm.arenas.types.count()):
            if case .fn_type(_, _, _, _) = dm.arenas.types.get(tr_c).kind:
                ct = tr_c
            elif case .trait_type(tr_id) = dm.arenas.types.get(tr_c).kind:
                var tr_ps = dm.arenas.traits.get(tr_id).params
                var pvs = dm.arenas.types.param_slice_view(tr_ps)
                if len(pvs) > 0:
                    var p0 = pvs[0]
                    if p0.is_valid() and Int(p0.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(v0) = (
                            dm.arenas.param_exprs.nodes[Int(p0.raw)]
                        ):
                            if case .type_val(ft0) = v0:
                                ct = pre_align_param(ft0, dm.arenas.types)


@inline(.never)
def _synth_call_fn_collect_specs_and_arity(
    cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ccv: CValue,
    actual_callee: ExprId,
    pfd_fn_owner: DeclId,
    fn_pspan: SliceSpan,
    aspan: SliceSpan,
    ret_tid: TypeId,
    ast_args: List[AstCallArg],
    span: FileSpan,
    mut enc_fps: List[DeclId],
    mut a_specs: List[FnParamSpec],
    mut out_ret_tid: TypeId,
    mut var_spec_idx: Int,
) -> Optional[AnyValuePayload]:
    var fn_idx_owner = pfd_fn_owner
    if case .some(.symbolic_param_expr(spe_cal)) = ccv.pval:
        if spe_cal.is_valid() and Int(spe_cal.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .param_decl_ref(pd_cal, _) = (
                dm.arenas.param_exprs.nodes[Int(spe_cal.raw)]
            ):
                if dm.arenas.decls.is_valid_id(pd_cal):
                    var pd_par = dm.arenas.decls.get_entry(pd_cal).parent_decl
                    if (
                        dm.arenas.decls.is_valid_id(pd_par)
                        and pd_par == cursor.enclosing_type_decl
                    ):
                        fn_idx_owner = cursor.enclosing_type_decl
    if (
        not dm.arenas.decls.is_valid_id(fn_idx_owner)
        and actual_callee.is_valid()
        and _has_ast(cursor, dm)
    ):
        var ac_k = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(actual_callee).kind
        )
        if case .attr_ref(ac_base, _, _) = ac_k:
            var ac_bu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                ac_base
            )
            if ac_bu.is_valid():
                if case .decl_ref(ac_bsym, _) = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(ac_bu).kind
                ):
                    if ac_bsym == StringInterner.SYM_SELF:
                        fn_idx_owner = cursor.enclosing_type_decl
        elif case .decl_ref(ac_sym, _) = ac_k:
            if ac_sym in cursor.local_sym_cvalues:
                fn_idx_owner = cursor.enclosing_decl
            elif case .some(ac_ld) = (cursor.local_sym_decls.find(ac_sym)):
                if (
                    dm.arenas.decls.is_valid_id(ac_ld)
                    and dm.arenas.decls.get_entry(ac_ld).parent_decl
                    == cursor.enclosing_decl
                ):
                    fn_idx_owner = cursor.enclosing_decl
    if dm.arenas.decls.is_valid_id(
        fn_idx_owner
    ) and dm.arenas.decls.has_signature(fn_idx_owner):
        var enc_fpv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(fn_idx_owner).param_decls
        )
        for epi in range(len(enc_fpv)):
            enc_fps.append(enc_fpv[epi])
    var a_specs_raw = _snapshot_fn_params(dm.arenas.types, aspan)
    out_ret_tid = ret_tid
    for asi in range(len(a_specs_raw)):
        var sp_i = a_specs_raw[asi]
        if fn_pspan.is_empty():
            sp_i.type_id = unshift_fn_type_inner_type(
                sp_i.type_id, dm, diag, span
            )
        if fn_pspan.is_empty() and sp_i.type_id.is_valid() and len(enc_fps) > 0:
            var arg_idx_hook = IndexToDeclHook(
                ImmSpan(enc_fps),
                target_depth=0,
                track_depth=True,
                unwrap_upcast_downcast=True,
            )
            sp_i.type_id = run_ir_transform_type(
                sp_i.type_id,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                arg_idx_hook,
            )
        if sp_i.convention == ArgConvention.out:
            if sp_i.type_id.is_valid() and (
                not out_ret_tid.is_valid()
                or pre_align_param(out_ret_tid, dm.arenas.types)
                == dm.arenas.types.none_type()
            ):
                out_ret_tid = sp_i.type_id
            continue
        if sp_i.passing == PassingKind.variadic_types:
            if case .some(he_tids) = extract_heterogeneous_pack_elem_types(
                dm, diag, solver, sp_i.type_id, span
            ):
                for hei in range(len(he_tids)):
                    a_specs.append(
                        FnParamSpec(
                            sp_i.name_sym,
                            he_tids[hei],
                            sp_i.convention,
                            PassingKind.pos_or_kw,
                            False,
                            ParamExprId.INVALID,
                        )
                    )
                continue
        a_specs.append(sp_i)
    var_spec_idx = -1
    var has_unexpanded_var = False
    var err_sym_ic = dm.arenas.interner.intern("__error__")
    var res_sym_ic = dm.arenas.interner.intern("__result__")
    var min_req_ic = 0
    var max_pos_ic = 0
    for vi_f in range(len(a_specs)):
        var sp_chk = a_specs[vi_f]
        if sp_chk.name_sym == err_sym_ic or sp_chk.name_sym == res_sym_ic:
            continue
        if (
            sp_chk.passing == PassingKind.variadic_vals
            or sp_chk.passing == PassingKind.variadic_types
        ):
            has_unexpanded_var = True
            if var_spec_idx < 0 and sp_chk.passing == PassingKind.variadic_vals:
                var_spec_idx = vi_f
            continue
        max_pos_ic += 1
        if not sp_chk.has_default:
            min_req_ic += 1
    var has_unpack_ic = False
    for ai_u in range(len(ast_args)):
        if (
            ast_args[ai_u].unpack_style == AstArgUnpackStyle.star
            or ast_args[ai_u].unpack_style == AstArgUnpackStyle.star_star
        ):
            has_unpack_ic = True
            break
    if not has_unexpanded_var and not has_unpack_ic:
        if len(ast_args) < min_req_ic:
            var md_ic = diag.emit(
                "missing-argument",
                span,
                String(
                    "too few arguments in indirect call: expected at least ",
                    min_req_ic,
                    ", got ",
                    len(ast_args),
                ),
            )
            return Optional[AnyValuePayload](AnyValuePayload.error_val(md_ic))
        if len(ast_args) > max_pos_ic:
            var td_ic = diag.emit(
                "too-many-arguments",
                span,
                String(
                    "too many arguments in indirect call: expected at most ",
                    max_pos_ic,
                    ", got ",
                    len(ast_args),
                ),
            )
            return Optional[AnyValuePayload](AnyValuePayload.error_val(td_ic))

    return None


@inline(.never)
def _synth_call_fn_collect_orphan_params(
    cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    a_specs: List[FnParamSpec],
    out_ret_tid: TypeId,
    fn_p_specs: List[FnParamSpec],
    explicit_param_ops: List[CallOperand],
    mut fn_slots: List[ParamInfSlot],
    mut fn_env: ParamMatcherEnv,
):
    var fn_orphan_by_sym = Dict[UInt32, DeclId]()
    var fn_w = List[DagWorkItem]()
    var fn_vis = Set[UInt64]()
    for asi_w in range(len(a_specs)):
        if a_specs[asi_w].type_id.is_valid():
            fn_w.append(
                DagWorkItem(
                    DAG_KIND_TYPE,
                    0,
                    a_specs[asi_w].type_id.raw,
                    False,
                )
            )
    if out_ret_tid.is_valid():
        fn_w.append(DagWorkItem(DAG_KIND_TYPE, 0, out_ret_tid.raw, False))
    while len(fn_w) > 0:
        var wi = fn_w.pop()
        var wk = dag_visit_key(wi.kind, 0, wi.raw_id, False)
        if wk in fn_vis:
            continue
        fn_vis.add(wk)
        if wi.kind == DAG_KIND_TYPE:
            var t_w = TypeId(wi.raw_id)
            if t_w.is_valid() and Int(t_w.raw) < Int(dm.arenas.types.count()):
                if case .param_decl_type(pd_w) = (
                    dm.arenas.types.get(t_w).kind
                ):
                    if dm.arenas.decls.is_valid_id(pd_w):
                        var pe_w = dm.arenas.decls.get_entry(pd_w).copy()
                        var pd_ok_w = (
                            pe_w.kind == DeclKind.param_decl
                            and pe_w.name_sym != 0
                            and (
                                not dm.arenas.decls.is_valid_id(
                                    pe_w.parent_decl
                                )
                                or dm.arenas.decls.get_entry(
                                    pe_w.parent_decl
                                ).kind
                                == DeclKind.fn_decl
                                or dm.arenas.decls.get_entry(
                                    pe_w.parent_decl
                                ).kind
                                == DeclKind.alias_decl
                            )
                        )
                        if pd_ok_w:
                            var should_bind_w = (
                                pe_w.name_sym not in fn_orphan_by_sym
                            )
                            if not should_bind_w:
                                var prev_pd = fn_orphan_by_sym.get(
                                    pe_w.name_sym,
                                    DeclId.INVALID,
                                )
                                if (
                                    dm.arenas.decls.is_valid_id(prev_pd)
                                    and dm.arenas.decls.get_entry(
                                        prev_pd
                                    ).parent_decl
                                    == cursor.enclosing_decl
                                    and pe_w.parent_decl
                                    != cursor.enclosing_decl
                                ):
                                    should_bind_w = True
                            if should_bind_w:
                                fn_orphan_by_sym[pe_w.name_sym] = pd_w
                dag_push_type_children(
                    t_w,
                    0,
                    dm.arenas.types,
                    dm.arenas.constraints,
                    fn_w,
                )
        elif wi.kind == DAG_KIND_PE:
            var pe_id = ParamExprId(wi.raw_id)
            if pe_id.is_valid() and Int(pe_id.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .param_decl_ref(pd_w, _) = (
                    dm.arenas.param_exprs.nodes[Int(pe_id.raw)]
                ):
                    if dm.arenas.decls.is_valid_id(pd_w):
                        var pe_w = dm.arenas.decls.get_entry(pd_w).copy()
                        var pd_ok_w = (
                            pe_w.kind == DeclKind.param_decl
                            and pe_w.name_sym != 0
                            and (
                                not dm.arenas.decls.is_valid_id(
                                    pe_w.parent_decl
                                )
                                or dm.arenas.decls.get_entry(
                                    pe_w.parent_decl
                                ).kind
                                == DeclKind.fn_decl
                                or dm.arenas.decls.get_entry(
                                    pe_w.parent_decl
                                ).kind
                                == DeclKind.alias_decl
                            )
                        )
                        if pd_ok_w:
                            var should_bind_w = (
                                pe_w.name_sym not in fn_orphan_by_sym
                            )
                            if not should_bind_w:
                                var prev_pd = fn_orphan_by_sym.get(
                                    pe_w.name_sym,
                                    DeclId.INVALID,
                                )
                                if (
                                    dm.arenas.decls.is_valid_id(prev_pd)
                                    and dm.arenas.decls.get_entry(
                                        prev_pd
                                    ).parent_decl
                                    == cursor.enclosing_decl
                                    and pe_w.parent_decl
                                    != cursor.enclosing_decl
                                ):
                                    should_bind_w = True
                            if should_bind_w:
                                fn_orphan_by_sym[pe_w.name_sym] = pd_w
                dag_push_pe_children(
                    pe_id,
                    0,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    fn_w,
                )
        elif wi.kind == DAG_KIND_ORIGIN:
            dag_push_origin_children(
                OriginId(wi.raw_id),
                0,
                dm.arenas.origins,
                fn_w,
            )
        elif wi.kind == DAG_KIND_TRAIT_REF:
            dag_push_trait_ref_children(
                TraitRefId(wi.raw_id),
                0,
                dm.arenas.types,
                dm.arenas.traits,
                fn_w,
            )
    for fpi in range(len(fn_p_specs)):
        var fps_m3 = M3FnParamSpec(
            fn_p_specs[fpi],
            ParamPassingMode.from_passing_kind(fn_p_specs[fpi].passing),
        )
        fn_slots.append(ParamInfSlot.empty(fps_m3))
        if case .some(opd) = fn_orphan_by_sym.find(fn_p_specs[fpi].name_sym):
            fn_env.implicit_param_decls[UInt32(fpi)] = opd
            fn_env.slot_param_exprs[UInt32(fpi)] = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(opd, fn_p_specs[fpi].type_id)
            )
        else:
            fn_env.slot_param_exprs[UInt32(fpi)] = dm.arenas.param_exprs.intern(
                ParamExprNode.param_index_ref(
                    0,
                    UInt16(fpi),
                    fn_p_specs[fpi].type_id,
                )
            )
    var next_pos_fp = 0
    for epi in range(len(explicit_param_ops)):
        ref eop = explicit_param_ops[epi]
        var target_fpi = -1
        if eop.keyword_sym != 0:
            for fpi2 in range(len(fn_p_specs)):
                if fn_p_specs[fpi2].name_sym == eop.keyword_sym:
                    target_fpi = fpi2
                    break
        else:
            while (
                next_pos_fp < len(fn_p_specs)
                and fn_p_specs[next_pos_fp].passing == PassingKind.infer_only
            ):
                next_pos_fp += 1
            if next_pos_fp < len(fn_p_specs):
                target_fpi = next_pos_fp
                next_pos_fp += 1
        if target_fpi >= 0:
            var ep_ext = _extract_operand_pval_and_type(
                eop, solver.m4, dm.arenas.types
            )
            if case .some(ep_v) = ep_ext[0]:
                fn_slots[target_fpi].value = ep_v
                fn_slots[target_fpi].state = ParamSlotState.bound_explicit
            elif eop.expr.is_valid() and cursor.file_id.is_valid():
                var _sp_efp = diag.begin_spec_scope()
                var efp_tok = solver.eval_ctx.begin_speculative_diags()
                var efp_ev = eval_comptime_ast_expr(
                    cursor.file_id,
                    cursor.ast_idx,
                    eop.expr,
                    cursor.scope,
                    dm,
                    diag,
                    solver.eval_ctx,
                    cf_ctx,
                    require_comptime=False,
                )
                solver.eval_ctx.discard_speculative_diags(efp_tok, diag)
                solver.eval_ctx.end_speculative_diags(
                    efp_tok, diag, commit=False
                )
                diag.end_spec_scope_rollback(_sp_efp)
                if efp_ev.kind != EvalOutcomeKind.error_poisoned:
                    fn_slots[target_fpi].value = Optional[PValue](efp_ev.value)
                    fn_slots[target_fpi].state = ParamSlotState.bound_explicit


@inline(.never)
def _synth_call_fn_check_args_and_infer(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ast_args: List[AstCallArg],
    a_specs: List[FnParamSpec],
    fn_p_specs: List[FnParamSpec],
    var_spec_idx: Int,
    mut fn_slots: List[ParamInfSlot],
    mut fn_env: ParamMatcherEnv,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    for ai in range(len(ast_args)):
        var arg_dest = ExprDest.unguided(ExprContext.call_arg_value)
        var matched_spec_idx = -1
        if var_spec_idx >= 0 and ai >= var_spec_idx:
            matched_spec_idx = var_spec_idx
        elif ai < len(a_specs):
            matched_spec_idx = ai
        var is_unpack_arg_fn = (
            ast_args[ai].unpack_style == AstArgUnpackStyle.star_star
            or ast_args[ai].unpack_style == AstArgUnpackStyle.star
        )
        if (
            matched_spec_idx >= 0
            and len(fn_p_specs) == 0
            and not is_unpack_arg_fn
        ):
            var ai_exp_t = resolve_type_projection_sema(
                a_specs[matched_spec_idx].type_id,
                solver,
                dm,
                diag,
                span,
            )
            arg_dest = ExprDest.for_type(
                ExprContext.call_arg_value,
                ai_exp_t,
                dm.arenas.types.is_error_type(ai_exp_t),
            )
        var acv = hooks.check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_args[ai].value,
            arg_dest,
        )
        if dm.arenas.types.is_error_type(acv.type_id):
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(acv.type_id).kind:
                ed = d
            return Optional[AnyValuePayload](AnyValuePayload.error_val(ed))
        if matched_spec_idx >= 0 and len(fn_p_specs) > 0:
            _ = fn_env.match_type_into_slots_structural(
                a_specs[matched_spec_idx].type_id,
                acv.type_id,
                fn_slots,
                solver,
                dm,
                diag,
                span,
            )
            for fsi_c in range(len(fn_slots)):
                if fn_slots[fsi_c].state == ParamSlotState.unbound:
                    continue
                if case .some(.type_val(bound_ct)) = (fn_slots[fsi_c].value):
                    var b_ft = pre_align_param(bound_ct, dm.arenas.types)
                    if b_ft.is_valid() and Int(b_ft.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .fn_literal(b_fd, _) = dm.arenas.types.get(
                            b_ft
                        ).kind:
                            if dm.arenas.decls.is_valid_id(
                                b_fd
                            ) and dm.arenas.decls.has_signature(b_fd):
                                b_ft = pre_align_param(
                                    dm.arenas.decls.get_signature(b_fd).type_id,
                                    dm.arenas.types,
                                )
                    var slot_ct = fn_slots[fsi_c].spec.base.type_id
                    var cl_target_fn = TypeId.INVALID
                    if case .some(cl_fn_t) = _unwrap_closure_trait_fn_type(
                        dm, slot_ct
                    ):
                        cl_target_fn = cl_fn_t
                        _ = fn_env.match_type_into_slots_structural(
                            slot_ct,
                            b_ft,
                            fn_slots,
                            solver,
                            dm,
                            diag,
                            span,
                        )
                    else:
                        var sl_c = pre_align_param(slot_ct, dm.arenas.types)
                        if sl_c.is_valid() and Int(sl_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .fn_type(_, _, _, _) = dm.arenas.types.get(
                                sl_c
                            ).kind:
                                cl_target_fn = sl_c
                                _ = fn_env.match_type_into_slots_structural(
                                    sl_c,
                                    b_ft,
                                    fn_slots,
                                    solver,
                                    dm,
                                    diag,
                                    span,
                                )
                    if cl_target_fn.is_valid():
                        var cl_sig = _unpack_fn_or_generator_sig(
                            dm.arenas.types,
                            cl_target_fn,
                        )
                        var b_sig = _unpack_fn_or_generator_sig(
                            dm.arenas.types, b_ft
                        )
                        if cl_sig and b_sig:
                            var cl_ret = cl_sig.value()[2]
                            var b_ret = b_sig.value()[2]
                            if cl_ret.is_valid() and b_ret.is_valid():
                                _ = fn_env.match_type_into_slots_structural(
                                    cl_ret,
                                    b_ret,
                                    fn_slots,
                                    solver,
                                    dm,
                                    diag,
                                    span,
                                )
        if matched_spec_idx >= 0:
            var sp_m = a_specs[matched_spec_idx]
            var arg_needs_mut = sp_m.convention == ArgConvention.mut
            if (
                not arg_needs_mut
                and sp_m.convention == ArgConvention.ref_arg
                and sp_m.type_id.is_valid()
            ):
                var sm_c = pre_align_param(sp_m.type_id, dm.arenas.types)
                if sm_c.is_valid() and Int(sm_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(_, sm_oid, _) = dm.arenas.types.get(
                        sm_c
                    ).kind:
                        if (
                            sm_oid.is_valid()
                            and Int(sm_oid.raw) < Int(dm.arenas.origins.count())
                            and dm.arenas.origins.mutability_of(sm_oid)
                            == OriginMutability.mut()
                        ):
                            arg_needs_mut = True
            var arg_is_fn_closure_val = False
            if arg_needs_mut and not is_mutable_lvalue_cvalue(dm, acv):
                var acv_tc = pre_align_param(acv.type_id, dm.arenas.types)
                if acv_tc.is_valid() and Int(acv_tc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(acv_tc).kind:
                        case .fn_type(_, _, _, _) | .fn_literal(_, _):
                            arg_is_fn_closure_val = True
                        case _:
                            pass
            if (
                arg_needs_mut
                and not arg_is_fn_closure_val
                and not is_mutable_lvalue_cvalue(dm, acv)
            ):
                var arg_sp_m = _expr_span(cursor, dm, ast_args[ai].value)
                var mut_msg = String(
                    "invalid indirect call: value passed to mutable argument '",
                    dm.arenas.interner.resolve_ref(sp_m.name_sym),
                    "' must be mutable",
                ) if sp_m.name_sym != 0 else String(
                    "invalid indirect call: value passed to"
                    " mutable argument must be mutable"
                )
                var md_mut = diag.emit(
                    "E-MUTATE-IMMUTABLE",
                    arg_sp_m,
                    mut_msg,
                )
                if cursor.file_id.is_valid() and ast_args[ai].value.is_valid():
                    cursor.poisoned_exprs.add(
                        _p3_key(
                            cursor.file_id,
                            ast_args[ai].value,
                        )
                    )
                return Optional[AnyValuePayload](
                    AnyValuePayload.error_val(md_mut)
                )

    return None


@inline(.never)
def _synth_call_fn_subst_return(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    out_ret_tid: TypeId,
    fn_pspan: SliceSpan,
    fn_p_specs: List[FnParamSpec],
    fn_slots: List[ParamInfSlot],
    fn_env: ParamMatcherEnv,
    enc_fps: List[DeclId],
    span: FileSpan,
) -> TypeId:
    var eff_ret_tid = unshift_fn_type_inner_type(
        out_ret_tid, dm, diag, span
    ) if fn_pspan.is_empty() else out_ret_tid
    if eff_ret_tid.is_valid() and len(fn_slots) > 0:
        var fn_bindings = List[ParamExprId](capacity=len(fn_slots))
        var fn_decl_map = Dict[DeclId, ParamExprId]()
        var any_fn_bound = False
        var all_fn_bound = True
        for fsi in range(len(fn_slots)):
            if case .some(fbv) = fn_slots[fsi].value:
                var fb_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, fbv)
                fn_bindings.append(fb_pe)
                if case .some(opd_b) = (
                    fn_env.implicit_param_decls.find(UInt32(fsi))
                ):
                    fn_decl_map[opd_b] = fb_pe
                any_fn_bound = True
            else:
                fn_bindings.append(ParamExprId.INVALID)
                all_fn_bound = False
        # Also bind `fn_type`-scoped `param_decl`s (`parent_decl == INVALID`)
        # matching `fn_p_specs[fsi].name_sym` inside `eff_ret_tid` (e.g.
        # `StackAllocationFn = def[count: Int, type: AnyType, ...] () -> Pointer[type, ...]`).
        if any_fn_bound:
            var fts_name_to_pe = Dict[UInt32, ParamExprId]()
            for fsi_n in range(min(len(fn_slots), len(fn_p_specs))):
                if (
                    fn_p_specs[fsi_n].name_sym != 0
                    and fn_bindings[fsi_n].is_valid()
                ):
                    fts_name_to_pe[fn_p_specs[fsi_n].name_sym] = fn_bindings[
                        fsi_n
                    ]
            if len(fts_name_to_pe) > 0:
                var ft_work_t = List[TypeId]()
                var ft_work_p = List[ParamExprId]()
                ft_work_t.append(eff_ret_tid)
                var ft_seen_t = Set[TypeId]()
                var ft_seen_p = Set[ParamExprId]()
                var ft_steps = 0
                while (
                    len(ft_work_t) > 0 or len(ft_work_p) > 0
                ) and ft_steps < 256:
                    ft_steps += 1
                    if len(ft_work_t) > 0:
                        var wt = ft_work_t.pop()
                        if (
                            not wt.is_valid()
                            or Int(wt.raw) >= Int(dm.arenas.types.count())
                            or wt in ft_seen_t
                        ):
                            continue
                        ft_seen_t.add(wt)
                        match dm.arenas.types.get(wt).kind:
                            case .param_decl_type(w_pd):
                                if dm.arenas.decls.is_valid_id(w_pd):
                                    var w_pe1 = dm.arenas.decls.get_entry(
                                        w_pd
                                    ).copy()
                                    var w_p1_ok = (
                                        not w_pe1.parent_decl.is_valid()
                                    )
                                    if (
                                        not w_p1_ok
                                        and dm.arenas.decls.is_valid_id(
                                            w_pe1.parent_decl
                                        )
                                    ):
                                        if (
                                            dm.arenas.decls.get_entry(
                                                w_pe1.parent_decl
                                            ).kind
                                            == DeclKind.param_decl
                                        ):
                                            w_p1_ok = True
                                    if (
                                        w_p1_ok
                                        and w_pe1.kind == DeclKind.param_decl
                                    ):
                                        var w_sym = w_pe1.name_sym
                                        if case .some(rep_w) = (
                                            fts_name_to_pe.find(w_sym)
                                        ):
                                            fn_decl_map[w_pd] = rep_w
                            case .struct_type(_, w_psp):
                                var w_pv = dm.arenas.types.param_slice_view(
                                    w_psp
                                )
                                for wpi in range(len(w_pv)):
                                    ft_work_p.append(w_pv[wpi])
                            case (
                                .ref_type(w_in, _, _)
                                | .meta_type(w_in)
                                | .pointer_type(w_in, _, _)
                            ):
                                ft_work_t.append(w_in)
                            case .simd_type(w_dt, w_sz):
                                ft_work_p.append(w_dt)
                                ft_work_p.append(w_sz)
                            case .tuple_type(w_ts):
                                var w_tv = dm.arenas.types.type_slice_view(w_ts)
                                for wti in range(len(w_tv)):
                                    ft_work_t.append(w_tv[wti])
                            case _:
                                pass
                    else:
                        var wp = ft_work_p.pop()
                        if (
                            not wp.is_valid()
                            or Int(wp.raw) >= len(dm.arenas.param_exprs.nodes)
                            or wp in ft_seen_p
                        ):
                            continue
                        ft_seen_p.add(wp)
                        match dm.arenas.param_exprs.nodes[Int(wp.raw)]:
                            case .param_decl_ref(w_pd2, _):
                                if dm.arenas.decls.is_valid_id(w_pd2):
                                    var w_pe2 = dm.arenas.decls.get_entry(
                                        w_pd2
                                    ).copy()
                                    var w_p2_ok = (
                                        not w_pe2.parent_decl.is_valid()
                                    )
                                    if (
                                        not w_p2_ok
                                        and dm.arenas.decls.is_valid_id(
                                            w_pe2.parent_decl
                                        )
                                    ):
                                        if (
                                            dm.arenas.decls.get_entry(
                                                w_pe2.parent_decl
                                            ).kind
                                            == DeclKind.param_decl
                                        ):
                                            w_p2_ok = True
                                    if (
                                        w_p2_ok
                                        and w_pe2.kind == DeclKind.param_decl
                                    ):
                                        var w_sym2 = w_pe2.name_sym
                                        if case .some(rep_w2) = (
                                            fts_name_to_pe.find(w_sym2)
                                        ):
                                            fn_decl_map[w_pd2] = rep_w2
                            case (
                                .value(.type_val(wt2))
                                | .value(.singleton_val(wt2))
                                | .type_param(wt2, _)
                            ):
                                ft_work_t.append(wt2)
                            case (
                                .upcast(wp2, _)
                                | .downcast(wp2, _)
                                | .value(.symbolic_param_expr(wp2))
                            ):
                                ft_work_p.append(wp2)
                            case _:
                                pass
        if len(fn_decl_map) > 0:
            eff_ret_tid = subst_decl_refs_in_type(
                eff_ret_tid,
                fn_decl_map,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=True,
                unwrap_upcast=False,
            )
        if any_fn_bound:
            var fn_repl = IndexParameterReplacer.full(
                ImmSpan(fn_bindings)
            ) if all_fn_bound else IndexParameterReplacer.partial_with_locals(
                ImmSpan(fn_bindings),
                Dict[UInt16, ParamExprId](),
            )
            eff_ret_tid = fn_repl.replace_type(
                eff_ret_tid,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                diag,
                span,
            )
    if fn_pspan.is_empty() and eff_ret_tid.is_valid() and len(enc_fps) > 0:
        var fn_idx_hook = IndexToDeclHook(
            ImmSpan(enc_fps),
            target_depth=0,
            track_depth=True,
            unwrap_upcast_downcast=True,
        )
        eff_ret_tid = run_ir_transform_type(
            eff_ret_tid,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            fn_idx_hook,
        )
    var fn_ret_res = resolve_type_projection_sema(
        eff_ret_tid, solver, dm, diag, span
    )

    return fn_ret_res


@inline(.never)
def _synth_call_indirect_fn(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    ccv: CValue,
    actual_callee: ExprId,
    ast_args: List[AstCallArg],
    explicit_param_ops: List[CallOperand],
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    var ct = pre_align_param(ccv.type_id, dm.arenas.types)
    var pfd_fn_owner = DeclId.INVALID
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    _synth_call_unwrap_indirect_fn_type(cursor, dm, ct, pfd_fn_owner)
    var fk = dm.arenas.types.get(ct).kind
    if case .fn_type(fn_pspan, aspan, ret_tid, f_midx) = fk:
        var enc_fps = List[DeclId]()
        var a_specs = List[FnParamSpec]()
        var out_ret_tid = ret_tid
        var var_spec_idx = -1
        if case .some(spec_err) = _synth_call_fn_collect_specs_and_arity(
            cursor,
            solver,
            dm,
            diag,
            ccv,
            actual_callee,
            pfd_fn_owner,
            fn_pspan,
            aspan,
            ret_tid,
            ast_args,
            span,
            enc_fps,
            a_specs,
            out_ret_tid,
            var_spec_idx,
        ):
            return Optional[AnyValuePayload](spec_err)
        var fn_p_specs = _snapshot_fn_params(dm.arenas.types, fn_pspan)
        var fn_slots = List[ParamInfSlot](capacity=len(fn_p_specs))
        var fn_env = ParamMatcherEnv()
        if len(fn_p_specs) > 0:
            _synth_call_fn_collect_orphan_params(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                a_specs,
                out_ret_tid,
                fn_p_specs,
                explicit_param_ops,
                fn_slots,
                fn_env,
            )
        if case .some(arg_err) = _synth_call_fn_check_args_and_infer(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_args,
            a_specs,
            fn_p_specs,
            var_spec_idx,
            fn_slots,
            fn_env,
            span,
        ):
            return Optional[AnyValuePayload](arg_err)
        var fn_ret_res = _synth_call_fn_subst_return(
            solver,
            dm,
            diag,
            out_ret_tid,
            fn_pspan,
            fn_p_specs,
            fn_slots,
            fn_env,
            enc_fps,
            span,
        )
        if dm.arenas.types.fn_metadata(f_midx).is_async:
            fn_ret_res = _wrap_async_coroutine_return(
                solver, dm, diag, fn_ret_res, span
            )
        var out_cv = _unwrap_ref_cvalue(
            CValue(
                fn_ret_res, OriginId.INVALID, ValueCategory.rvalue, False, None
            ),
            dm,
            diag,
            solver,
        )
        _record_expr(cursor, solver, expr, out_cv.type_id)
        cursor.record_call_info(
            expr,
            build_resolved_call_info(
                DeclId.INVALID,
                ct,
                ExprId.INVALID,
                _ast_arg_exprs(ast_args),
                out_cv,
                dm,
                _ast_arg_keywords(ast_args),
                _ast_arg_is_star(ast_args),
            ),
        )
        var out_i = solver.m4.push_cvalue(out_cv^)
        return Optional[AnyValuePayload](AnyValuePayload.cvalue_idx(out_i))
    return None


@inline(.never)
def _synth_call_dunder_call(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    callee_e: ExprId,
    ccv: CValue,
    call_sym: UInt32,
    call_hits: List[DeclId],
    ast_args: List[AstCallArg],
    mut explicit_param_ops: List[CallOperand],
    span: FileSpan,
) -> AnyValuePayload:
    var ev_ops = _eval_call_args_to_operands(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        ast_args,
        is_param_args=False,
    )
    var os = OverloadSet(
        cursor.scope,
        expr,
        CallSyntax.method_call,
        call_sym,
        ccv.type_id,
        TypeId.INVALID,
        solver.m4.push_decls(ImmSpan(call_hits)),
        False,
        DiagId.INVALID,
    )
    var resolver = OverloadResolver()
    var opt_ccv = Optional[CValue](ccv.copy())
    var call_op_emitted_non_spec = False
    var call_tok = solver.begin_trial(diag)
    var res = resolver.resolve_call(
        os,
        ImmSpan(explicit_param_ops),
        ImmSpan(ev_ops),
        solver,
        dm,
        diag,
        span,
        is_speculative=True,
        rec_cv=opt_ccv,
    )
    if res.success:
        solver.commit_trial(call_tok, diag)
    else:
        solver.rollback_trial(call_tok, diag)
        var call_resolved = False
        var call_src_ambig = res.is_ambiguous and not res.has_inconclusive
        if not call_src_ambig:
            var dir_ops = List[CallOperand](capacity=len(ev_ops) + 1)
            var s_i = solver.m4.push_cvalue(ccv.copy())
            dir_ops.append(
                CallOperand(
                    ExprId.INVALID,
                    AnyValuePayload.cvalue_idx(s_i),
                    0,
                    ArgUnpackStyle.positional,
                )
            )
            for ei in range(len(ev_ops)):
                dir_ops.append(ev_ops[ei].copy())
            var os_dir = os.copy()
            os_dir.syntax = CallSyntax.direct_call
            var dtok = solver.begin_trial(diag)
            var dres = resolver.resolve_call(
                os_dir,
                ImmSpan(explicit_param_ops),
                ImmSpan(dir_ops),
                solver,
                dm,
                diag,
                span,
                is_speculative=True,
                rec_cv=opt_ccv,
            )
            if dres.success:
                solver.commit_trial(dtok, diag)
                res = dres^
                call_resolved = True
            else:
                solver.rollback_trial(dtok, diag)
        if not call_resolved:
            call_op_emitted_non_spec = True
            os.is_erroneous = False
            os.primary_diag = DiagId.INVALID
            res = resolver.resolve_call(
                os,
                ImmSpan(explicit_param_ops),
                ImmSpan(ev_ops),
                solver,
                dm,
                diag,
                span,
                is_speculative=False,
                rec_cv=opt_ccv,
            )
    if not res.success and not res.is_ambiguous:
        if case .some(lret_res) = (
            _try_resolve_call_with_lambda_return_deduction(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                os,
                explicit_param_ops,
                ev_ops,
                opt_ccv,
                span,
            )
        ):
            res = lret_res.copy()
            call_op_emitted_non_spec = True
    if not res.success:
        if cursor.file_id.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
        return AnyValuePayload.error_val(res.primary_diag)
    if case .some(lam_ed) = _finalize_call_unresolved_lambdas(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        os,
        res,
        explicit_param_ops,
        ev_ops,
        span,
    ):
        if cursor.file_id.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
        return AnyValuePayload.error_val(lam_ed)
    if not call_op_emitted_non_spec:
        _ = _emit_selected_call_stability_diag(
            cursor, dm, diag, res.selected_decl, span
        )
    var call_rec_opt = Optional[CValue](ccv.copy())
    var call_was_ref = _is_ref_type_cvalue(dm, res.value, call_rec_opt)
    var out_cv = _unwrap_ref_cvalue(
        res.value,
        dm,
        diag,
        solver,
        call_rec_opt,
        res.selected_decl,
    )
    var call_subst_err = _subst_call_arg_origins_in_cvalue(
        out_cv,
        res.selected_decl,
        call_rec_opt,
        ev_ops,
        solver,
        dm,
        was_ref_return=call_was_ref,
        explicit_param_ops=explicit_param_ops,
    )

    if _decl_is_async_fn(solver, dm, res.selected_decl):
        out_cv.type_id = _wrap_async_coroutine_return(
            solver, dm, diag, out_cv.type_id, span
        )
    _record_expr(cursor, solver, expr, out_cv.type_id)
    cursor.record_call_info(
        expr,
        build_resolved_call_info(
            res.selected_decl,
            TypeId.INVALID,
            callee_e,
            _ast_arg_exprs(ast_args),
            out_cv,
            dm,
            _ast_arg_keywords(ast_args),
            _ast_arg_is_star(ast_args),
            subst_error_type=call_subst_err,
        ),
    )
    var out_i = solver.m4.push_cvalue(out_cv^)
    return AnyValuePayload.cvalue_idx(out_i)


@inline(.never)
def _synth_call_zero_arg_enum_case(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    actual_callee: ExprId,
    callee_av: AnyValuePayload,
    ccv: CValue,
    ast_args: List[AstCallArg],
    explicit_param_ops: List[CallOperand],
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    if (
        len(ast_args) == 0
        and len(explicit_param_ops) == 0
        and _has_ast(cursor, dm)
    ):
        var act_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
            actual_callee
        )
        if act_u.is_valid():
            var c_msym = UInt32(0)
            var has_cm = False
            match dm.files.asts[Int(cursor.ast_idx)].get_expr(act_u).kind:
                case .attr_ref(_, msym_c, _):
                    c_msym = msym_c
                    has_cm = True
                case .inferred_attr_ref(msym_c, _):
                    c_msym = msym_c
                    has_cm = True
                case _:
                    pass
            if has_cm and c_msym != 0:
                var ec_tid = pre_align_param(ccv.type_id, dm.arenas.types)
                if ec_tid.is_valid() and Int(ec_tid.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(esd_r, _) = dm.arenas.types.get(
                        ec_tid
                    ).kind:
                        var esd = _unwrap_import_decl_for_param_inf(
                            dm, diag, solver, esd_r, span
                        )
                        if dm.arenas.decls.is_valid_id(esd):
                            var ek = dm.arenas.decls.get_entry(esd).kind
                            if (
                                ek == DeclKind.enum_decl
                                or ek == DeclKind.union_decl
                            ):
                                var mhits = _lookup_member_on_struct_or_trait(
                                    ccv.type_id,
                                    c_msym,
                                    solver,
                                    dm,
                                    diag,
                                    span,
                                )
                                for mi in range(len(mhits)):
                                    var md = _unwrap_import_decl_for_param_inf(
                                        dm,
                                        diag,
                                        solver,
                                        mhits[mi],
                                        span,
                                    )
                                    if (
                                        dm.arenas.decls.is_valid_id(md)
                                        and dm.arenas.decls.get_entry(md).kind
                                        == DeclKind.enum_case_decl
                                    ):
                                        _record_expr(
                                            cursor,
                                            solver,
                                            expr,
                                            ccv.type_id,
                                        )
                                        return Optional[AnyValuePayload](
                                            callee_av
                                        )

    return None


@inline(.never)
def _synth_call_cvalue_callee(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    callee_e: ExprId,
    actual_callee: ExprId,
    callee_av: AnyValuePayload,
    cvi: UInt32,
    p_ast_args_saved: List[AstCallArg],
    ast_args: List[AstCallArg],
    mut explicit_param_ops: List[CallOperand],
    deferred_p_idxs: List[Int],
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    var ccv = solver.m4.cvalues[Int(cvi)].copy()
    if case .some(ctor_target_tid) = _synth_call_extract_ctor_target(
        solver, dm, diag, ccv, explicit_param_ops, span
    ):
        return Optional[AnyValuePayload](
            _synth_call_ctor(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                expr,
                ccv,
                ctor_target_tid,
                p_ast_args_saved,
                ast_args,
                explicit_param_ops,
                deferred_p_idxs,
                span,
            )
        )
    _flush_deferred_if_else_args(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        p_ast_args_saved,
        explicit_param_ops,
        deferred_p_idxs,
        is_param_args=True,
    )
    if case .some(ifn_av) = _synth_call_indirect_fn(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        ccv,
        actual_callee,
        ast_args,
        explicit_param_ops,
        span,
    ):
        return Optional[AnyValuePayload](ifn_av)
    var call_sym = dm.arenas.interner.intern("__call__")
    var call_hits = _lookup_member_on_struct_or_trait(
        ccv.type_id, call_sym, solver, dm, diag, span
    )
    if len(call_hits) > 0:
        return Optional[AnyValuePayload](
            _synth_call_dunder_call(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                expr,
                callee_e,
                ccv,
                call_sym,
                call_hits,
                ast_args,
                explicit_param_ops,
                span,
            )
        )
    return _synth_call_zero_arg_enum_case(
        cursor,
        solver,
        dm,
        diag,
        expr,
        actual_callee,
        callee_av,
        ccv,
        ast_args,
        explicit_param_ops,
        span,
    )


@inline(.never)
def _synth_call_mlir_op_ptr_gep(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    op_nm: String,
    op_sub_args: SliceSpan,
    ast_args: List[AstCallArg],
    span: FileSpan,
    mut inf_op_tid: TypeId,
):
    if op_nm == "pop.global_constant":
        var gc_elem_t = TypeId.INVALID
        if not op_sub_args.is_empty():
            var gc_av = dm.files.asts[Int(cursor.ast_idx)].view_call_args(
                op_sub_args
            )
            var gc_val_e = ExprId.INVALID
            var val_sym_gc = dm.arenas.interner.intern("value")
            for gci in range(len(gc_av)):
                if gc_av[gci].keyword_sym == val_sym_gc:
                    gc_val_e = gc_av[gci].value
                    break
            if gc_val_e.is_valid():
                var _sp_gc_d = diag.begin_spec_scope()
                var gc_tok = solver.begin_trial(diag)
                var gc_cv = hooks.check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    gc_val_e,
                    ExprDest.unguided(ExprContext.value),
                )
                solver.rollback_trial(gc_tok, diag)
                diag.end_spec_scope_rollback(_sp_gc_d)
                if (
                    gc_cv.type_id.is_valid()
                    and not dm.arenas.types.is_error_type(gc_cv.type_id)
                ):
                    var gc_c = pre_align_param(
                        resolve_type_projection_sema(
                            gc_cv.type_id,
                            solver,
                            dm,
                            diag,
                            span,
                        ),
                        dm.arenas.types,
                    )
                    if gc_c.is_valid() and gc_c != dm.arenas.types.type_type():
                        gc_elem_t = gc_c
        if gc_elem_t.is_valid():
            inf_op_tid = dm.arenas.types.intern(
                TypeKind.pointer_type(gc_elem_t, 0, False)
            )
        else:
            inf_op_tid = dm.arenas.types.intern(
                TypeKind.mlir_opaque_type(
                    dm.arenas.interner.intern("!kgen.pointer<<expr>, 0>")
                )
            )
    elif op_nm == "pop.string.address":
        inf_op_tid = dm.arenas.types.intern(
            TypeKind.pointer_type(
                dm.arenas.types.intern(TypeKind.mlir_int_type(8, True)),
                0,
                False,
            )
        )
    elif (op_nm == "pop.offset" or op_nm == "pop.noalias_pointer_cast") and len(
        ast_args
    ) >= 1:
        var _sp_po_d = diag.begin_spec_scope()
        var po_tok = solver.begin_trial(diag)
        var po_cv = hooks.check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_args[0].value,
            ExprDest.unguided(ExprContext.value),
        )
        solver.rollback_trial(po_tok, diag)
        diag.end_spec_scope_rollback(_sp_po_d)
        if po_cv.type_id.is_valid() and not dm.arenas.types.is_error_type(
            po_cv.type_id
        ):
            var po_c = pre_align_param(
                resolve_type_projection_sema(
                    po_cv.type_id,
                    solver,
                    dm,
                    diag,
                    span,
                ),
                dm.arenas.types,
            )
            if po_c.is_valid() and Int(po_c.raw) < Int(dm.arenas.types.count()):
                if case .pointer_type(_, _, _) = (
                    dm.arenas.types.get(po_c).kind
                ):
                    inf_op_tid = po_c
        if not inf_op_tid.is_valid():
            inf_op_tid = dm.arenas.types.intern(
                TypeKind.mlir_opaque_type(
                    dm.arenas.interner.intern("!kgen.pointer<<expr>, <expr>>")
                )
            )
    elif op_nm == "pop.array.gep" and len(ast_args) >= 1:
        var _sp_ag_d = diag.begin_spec_scope()
        var ag_tok = solver.begin_trial(diag)
        var ag_cv = hooks.check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_args[0].value,
            ExprDest.unguided(ExprContext.value),
        )
        solver.rollback_trial(ag_tok, diag)
        diag.end_spec_scope_rollback(_sp_ag_d)
        if ag_cv.type_id.is_valid() and not dm.arenas.types.is_error_type(
            ag_cv.type_id
        ):
            var ag_c = pre_align_param(
                resolve_type_projection_sema(
                    ag_cv.type_id,
                    solver,
                    dm,
                    diag,
                    span,
                ),
                dm.arenas.types,
            )
            if ag_c.is_valid() and Int(ag_c.raw) < Int(dm.arenas.types.count()):
                if case .pointer_type(ag_pt, ag_as, _) = dm.arenas.types.get(
                    ag_c
                ).kind:
                    var ag_pt_v = ag_pt
                    var ag_as_c = ag_as
                    var ag_pt_c = pre_align_param(
                        resolve_type_projection_sema(
                            ag_pt_v,
                            solver,
                            dm,
                            diag,
                            span,
                        ),
                        dm.arenas.types,
                    )
                    if ag_pt_c.is_valid() and Int(ag_pt_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .pop_array_type(
                            _, ag_elem
                        ) = dm.arenas.types.get(ag_pt_c).kind:
                            var ag_elem_c = ag_elem
                            inf_op_tid = dm.arenas.types.intern(
                                TypeKind.pointer_type(
                                    ag_elem_c,
                                    ag_as_c,
                                    False,
                                )
                            )
        if not inf_op_tid.is_valid():
            inf_op_tid = dm.arenas.types.intern(
                TypeKind.mlir_opaque_type(
                    dm.arenas.interner.intern("!kgen.pointer<<expr>, <expr>>")
                )
            )
    elif (
        op_nm == "pop.string.size"
        or op_nm == "pop.pointer_to_index"
        or op_nm.startswith("index.")
    ):
        inf_op_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())


@inline(.never)
def _synth_call_mlir_op_ref_to_ptr(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    op_nm: String,
    ast_args: List[AstCallArg],
    span: FileSpan,
    mut inf_op_tid: TypeId,
):
    if op_nm == "lit.ref.to_pointer" and len(ast_args) >= 1:
        var _sp_rp_d = diag.begin_spec_scope()
        var rp_tok = solver.begin_trial(diag)
        var rp_cv = hooks.check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_args[0].value,
            ExprDest.unguided(ExprContext.value),
        )
        solver.rollback_trial(rp_tok, diag)
        diag.end_spec_scope_rollback(_sp_rp_d)
        if rp_cv.type_id.is_valid() and not dm.arenas.types.is_error_type(
            rp_cv.type_id
        ):
            var rp_c = pre_align_param(
                resolve_type_projection_sema(
                    rp_cv.type_id,
                    solver,
                    dm,
                    diag,
                    span,
                ),
                dm.arenas.types,
            )
            if rp_c.is_valid() and Int(rp_c.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(rp_c).kind:
                    case .ref_type(rp_elem, _, rp_as):
                        var rp_elem_c = rp_elem
                        var rp_as_c = rp_as
                        inf_op_tid = dm.arenas.types.intern(
                            TypeKind.pointer_type(
                                rp_elem_c,
                                rp_as_c,
                                False,
                            )
                        )
                    case .type_projection(rp_base, _, _):
                        var rp_bc = pre_align_param(rp_base, dm.arenas.types)
                        if rp_bc.is_valid() and Int(rp_bc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(
                                rp_sd, rp_psp
                            ) = dm.arenas.types.get(rp_bc).kind:
                                var rp_pv = dm.arenas.types.param_slice_view(
                                    rp_psp
                                )
                                var rp_found_pt = TypeId.INVALID
                                if dm.arenas.decls.is_valid_id(
                                    rp_sd
                                ) and dm.arenas.decls.has_signature(rp_sd):
                                    var rp_pds = dm.arenas.decls.decl_ids_view(
                                        dm.arenas.decls.get_signature(
                                            rp_sd
                                        ).param_decls
                                    )
                                    var rp_pspecs = (
                                        dm.arenas.types.fn_param_slice_view(
                                            dm.arenas.decls.get_param_specs(
                                                rp_sd
                                            )
                                        )
                                    )
                                    var rp_skip_inf = len(rp_pv) < len(
                                        rp_pds
                                    ) and len(rp_pspecs) == len(rp_pds)
                                    var rp_vi = 0
                                    for rpi in range(len(rp_pds)):
                                        if (
                                            rp_skip_inf
                                            and rp_pspecs[rpi].passing
                                            == PassingKind.infer_only
                                        ):
                                            continue
                                        if rp_vi >= len(rp_pv):
                                            break
                                        var rp_pnm = (
                                            dm.arenas.interner.resolve_ref(
                                                dm.arenas.decls.get_entry(
                                                    rp_pds[rpi]
                                                ).name_sym
                                            )
                                        )
                                        if (
                                            rp_pnm == "type" or rp_pnm == "T"
                                        ) and rp_pv[rp_vi].is_valid():
                                            var rp_pt_n = extract_type_from_pe(
                                                dm,
                                                rp_pv[rp_vi],
                                            )
                                            if rp_pt_n.is_valid():
                                                rp_found_pt = rp_pt_n
                                            else:
                                                rp_found_pt = dm.arenas.types.intern(
                                                    TypeKind.type_projection(
                                                        TypeId.INVALID,
                                                        DeclId.INVALID,
                                                        rp_pv[rp_vi],
                                                    )
                                                )
                                            break
                                        rp_vi += 1
                                if not rp_found_pt.is_valid():
                                    for rpi in range(len(rp_pv)):
                                        var rp_pt = extract_type_from_pe(
                                            dm,
                                            rp_pv[rpi],
                                        )
                                        if rp_pt.is_valid():
                                            rp_found_pt = rp_pt
                                            break
                                if rp_found_pt.is_valid():
                                    inf_op_tid = dm.arenas.types.intern(
                                        TypeKind.pointer_type(
                                            rp_found_pt,
                                            0,
                                            False,
                                        )
                                    )
                    case _:
                        pass
        if not inf_op_tid.is_valid():
            inf_op_tid = dm.arenas.types.intern(
                TypeKind.mlir_opaque_type(
                    dm.arenas.interner.intern("!kgen.pointer<<expr>, <expr>>")
                )
            )


@inline(.never)
def _synth_call_mlir_op_infer(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    cu: ExprId,
    ast_args: List[AstCallArg],
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    if cu.is_valid():
        if case .subscript(_, mlir_sargs) = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(cu).kind
        ):
            var m_type_sym = dm.arenas.interner.intern("_type")
            var m_av = dm.files.asts[Int(cursor.ast_idx)].view_call_args(
                mlir_sargs
            )
            var m_type_expr = ExprId.INVALID
            for mi in range(len(m_av)):
                if m_av[mi].keyword_sym == m_type_sym:
                    m_type_expr = m_av[mi].value
                    break
            if m_type_expr.is_valid():
                var _sp_m_diag = diag.begin_spec_scope()
                var m_tok = solver.begin_trial(diag)
                var m_rt = _eval_type_expr(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    m_type_expr,
                    cursor.scope,
                )
                solver.rollback_trial(m_tok, diag)
                diag.end_spec_scope_rollback(_sp_m_diag)
                if m_rt.is_valid() and not dm.arenas.types.is_error_type(m_rt):
                    var m_rtc = pre_align_param(
                        resolve_type_projection_sema(
                            m_rt, solver, dm, diag, span
                        ),
                        dm.arenas.types,
                    )
                    var m_rt_ok = (
                        m_rtc.is_valid()
                        and Int(m_rtc.raw) < Int(dm.arenas.types.count())
                        and m_rtc != dm.arenas.types.type_type()
                        and m_rtc != dm.arenas.types.non_struct_type()
                    )
                    if m_rt_ok:
                        if case .mlir_deferred_type(_) = (
                            dm.arenas.types.get(m_rtc).kind
                        ):
                            m_rt_ok = False
                    if m_rt_ok:
                        _record_expr(cursor, solver, expr, m_rtc)
                        var m_cvi = solver.m4.push_cvalue(
                            CValue(
                                m_rtc,
                                OriginId.INVALID,
                                ValueCategory.rvalue,
                                False,
                                None,
                            )
                        )
                        return Optional[AnyValuePayload](
                            AnyValuePayload.cvalue_idx(m_cvi)
                        )
        # Fallback for `__mlir_op.<op>(...)` without explicit `_type=`
        var op_ref_u = cu
        var op_sub_args = SliceSpan.EMPTY
        if case .subscript(sub_cu, sub_as) = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(cu).kind
        ):
            op_ref_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(sub_cu)
            op_sub_args = sub_as
        if op_ref_u.is_valid():
            if case .attr_ref(_, op_sym, _) = (
                dm.files.asts[Int(cursor.ast_idx)].get_expr(op_ref_u).kind
            ):
                var op_nm = String(dm.arenas.interner.resolve_ref(op_sym))
                var inf_op_tid = TypeId.INVALID
                if (
                    op_nm == "index.cmp"
                    or op_nm == "kgen.param.cmp"
                    or op_nm == "llvm.icmp"
                    or op_nm == "llvm.fcmp"
                ):
                    inf_op_tid = dm.arenas.types.intern(
                        TypeKind.mlir_int_type(1, False)
                    )
                elif op_nm.startswith("pop.cmp"):
                    var cmp_is_simd = False
                    if len(ast_args) >= 1:
                        var _sp_cmp_d = diag.begin_spec_scope()
                        var cmp_tok = solver.begin_trial(diag)
                        var cmp_a0 = hooks.check(
                            cursor,
                            cf_ctx,
                            solver,
                            dm,
                            diag,
                            ast_args[0].value,
                            ExprDest.unguided(ExprContext.value),
                        )
                        solver.rollback_trial(cmp_tok, diag)
                        diag.end_spec_scope_rollback(_sp_cmp_d)
                        if (
                            cmp_a0.type_id.is_valid()
                            and not dm.arenas.types.is_error_type(
                                cmp_a0.type_id
                            )
                        ):
                            var cmp_c = pre_align_param(
                                resolve_type_projection_sema(
                                    cmp_a0.type_id,
                                    solver,
                                    dm,
                                    diag,
                                    span,
                                ),
                                dm.arenas.types,
                            )
                            if cmp_c.is_valid() and Int(cmp_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(cmp_c).kind:
                                    case .simd_type(_, _):
                                        cmp_is_simd = True
                                    case .mlir_opaque_type(cs_o):
                                        var cso_s = (
                                            dm.arenas.interner.resolve_ref(cs_o)
                                        )
                                        if cso_s.startswith(
                                            "!kgen.simd<"
                                        ) or cso_s.startswith("!kgen.scalar<"):
                                            cmp_is_simd = True
                                    case _:
                                        pass
                    if cmp_is_simd:
                        inf_op_tid = dm.arenas.types.intern(
                            TypeKind.mlir_opaque_type(
                                dm.arenas.interner.intern(
                                    "!kgen.simd<<expr>, bool>"
                                )
                            )
                        )
                    else:
                        inf_op_tid = dm.arenas.types.intern(
                            TypeKind.mlir_int_type(1, False)
                        )
                elif (
                    op_nm == "lit.mojo.version.major"
                    or op_nm == "lit.mojo.version.minor"
                    or op_nm == "lit.mojo.version.patch"
                ):
                    inf_op_tid = dm.arenas.types.intern(
                        TypeKind.mlir_index_type()
                    )
                elif op_nm == "pop.dtype.from_ui8":
                    inf_op_tid = dm.arenas.types.intern(TypeKind.dtype_type())

                if not inf_op_tid.is_valid():
                    _synth_call_mlir_op_ptr_gep(
                        hooks,
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        op_nm,
                        op_sub_args,
                        ast_args,
                        span,
                        inf_op_tid,
                    )
                if not inf_op_tid.is_valid():
                    _synth_call_mlir_op_ref_to_ptr(
                        hooks,
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        op_nm,
                        ast_args,
                        span,
                        inf_op_tid,
                    )
                if not inf_op_tid.is_valid():
                    if (
                        op_nm.startswith("pop.simd.")
                        or op_nm == "pop.div"
                        or op_nm == "pop.add"
                        or op_nm == "pop.sub"
                        or op_nm == "pop.mul"
                        or op_nm == "pop.rem"
                        or op_nm == "pop.floordiv"
                        or op_nm == "pop.shl"
                        or op_nm == "pop.shr"
                        or op_nm == "pop.and"
                        or op_nm == "pop.or"
                        or op_nm == "pop.xor"
                        or op_nm == "pop.neg"
                        or op_nm == "pop.abs"
                        or op_nm == "pop.fma"
                        or op_nm == "pop.min"
                        or op_nm == "pop.max"
                        or op_nm == "pop.select"
                    ) and len(ast_args) >= (2 if op_nm == "pop.select" else 1):
                        var op_arg_idx = 1 if op_nm == "pop.select" else 0
                        var _sp_op_d = diag.begin_spec_scope()
                        var op_tok = solver.begin_trial(diag)
                        var a0_cv = hooks.check(
                            cursor,
                            cf_ctx,
                            solver,
                            dm,
                            diag,
                            ast_args[op_arg_idx].value,
                            ExprDest.unguided(ExprContext.value),
                        )
                        solver.rollback_trial(op_tok, diag)
                        diag.end_spec_scope_rollback(_sp_op_d)
                        if (
                            a0_cv.type_id.is_valid()
                            and not dm.arenas.types.is_error_type(a0_cv.type_id)
                        ):
                            var a0_c = pre_align_param(
                                a0_cv.type_id, dm.arenas.types
                            )
                            if a0_c.is_valid() and Int(a0_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if op_nm == "pop.select":
                                    if a0_c != dm.arenas.types.type_type():
                                        inf_op_tid = a0_c
                                else:
                                    match dm.arenas.types.get(a0_c).kind:
                                        case (
                                            .mlir_opaque_type(_)
                                            | .mlir_int_type(_, _)
                                            | .mlir_index_type()
                                            | .simd_type(_, _)
                                        ):
                                            inf_op_tid = a0_c
                                        case _:
                                            pass

                if inf_op_tid.is_valid():
                    _record_expr(cursor, solver, expr, inf_op_tid)
                    var op_cvi = solver.m4.push_cvalue(
                        CValue(
                            inf_op_tid,
                            OriginId.INVALID,
                            ValueCategory.rvalue,
                            False,
                            None,
                        )
                    )
                    return Optional[AnyValuePayload](
                        AnyValuePayload.cvalue_idx(op_cvi)
                    )
    return None


@inline(.never)
def _synth_call_fallback(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    callee_e: ExprId,
    cu: ExprId,
    ast_args: List[AstCallArg],
    has_nc_av: Bool,
    nc_av: AnyValuePayload,
    span: FileSpan,
) -> AnyValuePayload:
    for ai in range(len(ast_args)):
        var acv = hooks.check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_args[ai].value,
            ExprDest.unguided(ExprContext.call_arg_value),
        )
        if dm.arenas.types.is_error_type(acv.type_id):
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(acv.type_id).kind:
                ed = d
            return AnyValuePayload.error_val(ed)
    var nc_tid = TypeId.INVALID
    var has_nc_tid = False
    if has_nc_av:
        if case .cvalue_idx(nc_cvi) = nc_av:
            if Int(nc_cvi) < len(solver.m4.cvalues):
                nc_tid = solver.m4.cvalues[Int(nc_cvi)].type_id
                has_nc_tid = True
        elif case .uvalue(_) = nc_av:
            var nc_cv = hooks.coerce_to_dest(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                nc_av,
                callee_e,
                ExprDest.unguided(ExprContext.value),
            )
            nc_tid = nc_cv.type_id
            has_nc_tid = True
    if has_nc_tid:
        if dm.arenas.types.is_error_type(nc_tid):
            var ed_nc = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(nc_tid).kind:
                ed_nc = d
            if not ed_nc.is_valid():
                ed_nc = diag.emit(
                    "not-callable", span, "expression is not callable"
                )
            _ = _poison_expr(
                cursor,
                solver,
                dm,
                expr,
                ExprDest.unguided(ExprContext.value),
                ed_nc,
            )
            return AnyValuePayload.error_val(ed_nc)
        var nc_c = pre_align_param(nc_tid, dm.arenas.types)

        if nc_c.is_valid() and Int(nc_c.raw) < Int(dm.arenas.types.count()):
            if case .mlir_deferred_type(_) = dm.arenas.types.get(nc_c).kind:
                if case .some(mlir_av) = _synth_call_mlir_op_infer(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    expr,
                    cu,
                    ast_args,
                    span,
                ):
                    return mlir_av
        var is_fn_lit = False
        if nc_c.is_valid() and Int(nc_c.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(nc_c).kind:
                case (.fn_literal(_, _) | .fn_type(_, _, _, _) | .meta_type(_)):
                    is_fn_lit = True
                case _:
                    pass
        if not is_fn_lit and _is_concrete_non_symbolic_target(nc_tid, dm):
            var did_nc = diag.emit(
                "not-callable",
                span,
                String(
                    "value of type '",
                    _diag_type_name(dm, nc_tid),
                    "' is not callable",
                ),
            )
            _ = _poison_expr(
                cursor,
                solver,
                dm,
                expr,
                ExprDest.unguided(ExprContext.value),
                did_nc,
            )
            return AnyValuePayload.error_val(did_nc)

    var fallback_tid = dm.arenas.types.intern(
        TypeKind.type_projection(nc_tid, DeclId.INVALID, ParamExprId.INVALID)
    ) if (
        has_nc_tid
        and nc_tid.is_valid()
        and is_symbolic_or_deferred_type(dm, nc_tid)
    ) else get_int_type_sema(
        solver, dm, diag, span
    )
    _record_expr(cursor, solver, expr, fallback_tid)
    var fb_i = solver.m4.push_cvalue(
        CValue(
            fallback_tid, OriginId.INVALID, ValueCategory.rvalue, False, None
        )
    )
    return AnyValuePayload.cvalue_idx(fb_i)


@inline(.never)
def _synth_call_valid_callee(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    callee_e: ExprId,
    cu: ExprId,
    ast_args: List[AstCallArg],
    span: FileSpan,
    mut nc_av: AnyValuePayload,
    mut has_nc_av: Bool,
) -> Optional[AnyValuePayload]:
    var explicit_param_ops = List[CallOperand]()
    var actual_callee = cu
    var callee_av = AnyValuePayload.error_val(DiagId.INVALID)
    var p_ast_args_saved = List[AstCallArg]()
    var deferred_p_idxs = List[Int]()
    if case .some(unp_av) = _synth_call_unpack_callee(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        cu,
        span,
        actual_callee,
        callee_av,
        explicit_param_ops,
        p_ast_args_saved,
        deferred_p_idxs,
    ):
        return Optional[AnyValuePayload](unp_av)
    if case .uvalue(uv) = callee_av:
        if case .overload_set(os_idx) = uv:
            if Int(os_idx) < len(solver.m4.overload_sets):
                return Optional[AnyValuePayload](
                    _synth_call_overload_set(
                        hooks,
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        expr,
                        os_idx,
                        actual_callee,
                        p_ast_args_saved,
                        ast_args,
                        explicit_param_ops,
                        deferred_p_idxs,
                        span,
                    )
                )
    if case .cvalue_idx(cvi) = callee_av:
        if Int(cvi) < len(solver.m4.cvalues):
            if case .some(cv_av) = _synth_call_cvalue_callee(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                expr,
                callee_e,
                actual_callee,
                callee_av,
                cvi,
                p_ast_args_saved,
                ast_args,
                explicit_param_ops,
                deferred_p_idxs,
                span,
            ):
                return Optional[AnyValuePayload](cv_av)
    _flush_deferred_if_else_args(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        p_ast_args_saved,
        explicit_param_ops,
        deferred_p_idxs,
        is_param_args=True,
    )
    nc_av = callee_av
    has_nc_av = True
    return None


def _synthesize_call_expr(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    callee_e: ExprId,
    args_span: SliceSpan,
) -> AnyValuePayload:
    var span = _expr_span(cursor, dm, expr)
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var cu = ast.unwrap_parens(callee_e)
    var ast_args = _ast_call_args_to_param_and_runtime(ast, args_span)
    var nc_av = AnyValuePayload.error_val(DiagId.INVALID)
    var has_nc_av = False
    if cu.is_valid():
        if case .some(res_av) = _synth_call_valid_callee(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            expr,
            callee_e,
            cu,
            ast_args,
            span,
            nc_av,
            has_nc_av,
        ):
            return res_av
    return _synth_call_fallback(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        callee_e,
        cu,
        ast_args,
        has_nc_av,
        nc_av,
        span,
    )


def _synthesize_magic_call(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    mk: AstMagicKind,
    args_span: SliceSpan,
) -> AnyValuePayload:
    var span = _expr_span(cursor, dm, expr)
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var ast_args = _ast_call_args_to_param_and_runtime(ast, args_span)
    match mk:
        case .magic_type_of:
            if len(ast_args) > 0:
                var av = hooks.synthesize(
                    cursor, cf_ctx, solver, dm, diag, ast_args[0].value
                )
                if case .cvalue_idx(cvi) = av:
                    if Int(cvi) < len(solver.m4.cvalues):
                        var inner_t = solver.m4.cvalues[Int(cvi)].type_id
                        var mt = dm.arenas.types.make_meta_type(inner_t)
                        _record_expr(cursor, solver, expr, mt)
                        var idx = solver.m4.push_cvalue(
                            CValue(
                                mt,
                                OriginId.INVALID,
                                ValueCategory.pvalue,
                                True,
                                Optional[PValue](PValue.type_val(inner_t)),
                            )
                        )
                        return AnyValuePayload.cvalue_idx(idx)
            var tt = dm.arenas.types.make_meta_type(dm.arenas.types.type_type())
            var idx = solver.m4.push_cvalue(
                CValue(tt, OriginId.INVALID, ValueCategory.pvalue, True, None)
            )
            return AnyValuePayload.cvalue_idx(idx)

        case .magic_origin_of:
            var oids = List[OriginId](capacity=len(ast_args))
            for ai in range(len(ast_args)):
                var ae = ast_args[ai].value
                var acv = hooks.check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    ae,
                    ExprDest.unguided(ExprContext.value),
                )
                var acv_is_untracked = False
                if acv.origin.is_valid() and Int(acv.origin.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    var st_o = dm.arenas.origins.strip_mut_cast(acv.origin)
                    if st_o.is_valid() and Int(st_o.raw) < Int(
                        dm.arenas.origins.count()
                    ):
                        if case .untracked_origin(_) = dm.arenas.origins.get(
                            st_o
                        ):
                            acv_is_untracked = True
                if acv.origin.is_valid() and not acv_is_untracked:
                    oids.append(acv.origin)
                elif case .some(.origin_val(ov)) = acv.pval:
                    if ov.is_valid():
                        oids.append(ov)
                    else:
                        oids.append(
                            dm._lower_ast_to_origin_id(
                                diag,
                                cursor.file_id,
                                cursor.ast_idx,
                                ae,
                                cursor.scope,
                                span,
                            )
                        )
                else:
                    var low_o = dm._lower_ast_to_origin_id(
                        diag,
                        cursor.file_id,
                        cursor.ast_idx,
                        ae,
                        cursor.scope,
                        span,
                    )
                    var low_untracked = False
                    if low_o.is_valid() and Int(low_o.raw) < Int(
                        dm.arenas.origins.count()
                    ):
                        var st_lo = dm.arenas.origins.strip_mut_cast(low_o)
                        if st_lo.is_valid() and Int(st_lo.raw) < Int(
                            dm.arenas.origins.count()
                        ):
                            if case .untracked_origin(_) = (
                                dm.arenas.origins.get(st_lo)
                            ):
                                low_untracked = True
                    if low_o.is_valid() and not low_untracked:
                        oids.append(low_o)
                    elif acv.origin.is_valid():
                        oids.append(acv.origin)
                    else:
                        oids.append(low_o)
            var oid = dm.arenas.origins.imm_static_origin()
            if len(oids) == 1:
                oid = oids[0]
            elif len(oids) > 1:
                oid = intern_origin_union_poc(
                    dm.arenas.origins,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    oids,
                )
            var omut = (
                dm.arenas.origins.mutability_of(oid) if oid.is_valid()
                and Int(oid.raw)
                < Int(dm.arenas.origins.count()) else OriginMutability.imm()
            )
            var ot = _make_origin_struct_or_ir_type(
                oid, omut, solver, dm, diag, span
            )
            _record_expr(cursor, solver, expr, ot)
            var orig_cv = CValue(
                ot,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](PValue.origin_val(oid)),
            )
            cursor.record_expr_cvalue(expr, orig_cv)
            var idx = solver.m4.push_cvalue(orig_cv^)
            return AnyValuePayload.cvalue_idx(idx)

        case .magic_conforms_to:
            var bool_t = get_bool_type_sema(solver, dm, diag, span)
            var cf_pval: Optional[PValue] = None
            if len(ast_args) == 2:
                var _sp_cf_diag = diag.begin_spec_scope()
                var cf_tok = solver.begin_trial(diag)
                var sub_t = _eval_type_expr(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    ast_args[0].value,
                    cursor.scope,
                )
                var tr_t = _eval_type_expr(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    ast_args[1].value,
                    cursor.scope,
                )
                solver.rollback_trial(cf_tok, diag)
                diag.end_spec_scope_rollback(_sp_cf_diag)
                if (
                    sub_t.is_valid()
                    and tr_t.is_valid()
                    and not dm.arenas.types.is_error_type(sub_t)
                    and not dm.arenas.types.is_error_type(tr_t)
                ):
                    var sub_c = pre_align_param(sub_t, dm.arenas.types)
                    var sub_pe = dm.arenas.param_exprs.make_type(sub_c)
                    var tr_c = pre_align_param(tr_t, dm.arenas.types)
                    if tr_c.is_valid() and Int(tr_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(tr_c).kind:
                            case .trait_type(tr_ref):
                                var cf_pe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.type_conforms_to_trait(
                                        sub_pe, tr_ref
                                    )
                                )
                                cf_pval = PValue.symbolic_param_expr(cf_pe)
                            case .trait_intersection(tr_sp):
                                var trv = dm.arenas.types.trait_ref_slice_view(
                                    tr_sp
                                )
                                var acc_pe = ParamExprId.INVALID
                                for tri in range(len(trv)):
                                    var elem_pe = dm.arenas.param_exprs.intern(
                                        ParamExprNode.type_conforms_to_trait(
                                            sub_pe, trv[tri]
                                        )
                                    )
                                    if not acc_pe.is_valid():
                                        acc_pe = elem_pe
                                    else:
                                        var pair = List[ParamExprId](capacity=2)
                                        pair.append(acc_pe)
                                        pair.append(elem_pe)
                                        acc_pe = dm.arenas.param_exprs.intern(
                                            ParamExprNode.param_op(
                                                ParamOpCode.logical_and,
                                                dm.arenas.param_exprs.intern_args(
                                                    ImmSpan(pair)
                                                ),
                                                bool_t,
                                            )
                                        )
                                if acc_pe.is_valid():
                                    cf_pval = PValue.symbolic_param_expr(acc_pe)
                            case _:
                                pass
            _record_expr(cursor, solver, expr, bool_t)
            var idx = solver.m4.push_cvalue(
                CValue(
                    bool_t,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    True,
                    cf_pval,
                )
            )
            return AnyValuePayload.cvalue_idx(idx)

        case .get_address_as_uninit_lvalue:
            var lv_t = dm.arenas.types.type_type()
            if len(ast_args) > 0:
                var acv = hooks.check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    ast_args[0].value,
                    ExprDest.unguided(ExprContext.value),
                )
                var act = pre_align_param(acv.type_id, dm.arenas.types)
                if act.is_valid() and Int(act.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .pointer_type(pt, _, _) = dm.arenas.types.get(
                        act
                    ).kind:
                        lv_t = pt
                    elif case .struct_type(_, psp) = dm.arenas.types.get(
                        act
                    ).kind:
                        var pv = dm.arenas.types.param_slice_view(psp)
                        for pi in range(len(pv)):
                            var pe = unwrap_upcast_downcast_pe(dm, pv[pi])
                            if pe.is_valid() and Int(pe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                                    case .value(.type_val(tv)) | .type_param(
                                        tv, _
                                    ):
                                        lv_t = tv
                                        break
                                    case _:
                                        pass
            var mut_oid = dm.arenas.origins.intern_untracked_origin(
                OriginMutability.mut()
            )
            _record_expr(cursor, solver, expr, lv_t)
            var idx = solver.m4.push_cvalue(
                CValue(lv_t, mut_oid, ValueCategory.lvalue, False, None)
            )
            return AnyValuePayload.cvalue_idx(idx)

        case .get_mvalue_as_litref:
            var ref_t = dm.arenas.types.type_type()
            var ref_oid = OriginId.INVALID
            if len(ast_args) > 0:
                var acv = hooks.check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    ast_args[0].value,
                    ExprDest.unguided(ExprContext.value),
                )
                ref_oid = acv.origin
                if not ref_oid.is_valid():
                    ref_oid = dm.arenas.origins.intern_untracked_origin(
                        OriginMutability.mut()
                    )
                if acv.type_id.is_valid() and not dm.arenas.types.is_error_type(
                    acv.type_id
                ):
                    ref_t = dm.arenas.types.intern(
                        TypeKind.ref_type(acv.type_id, ref_oid, 0)
                    )
            _record_expr(cursor, solver, expr, ref_t)
            var idx = solver.m4.push_cvalue(
                CValue(ref_t, ref_oid, ValueCategory.rvalue, False, None)
            )
            return AnyValuePayload.cvalue_idx(idx)

        case .get_litref_as_mvalue:
            var mv_t = dm.arenas.types.type_type()
            var mv_oid = dm.arenas.origins.intern_untracked_origin(
                OriginMutability.mut()
            )
            if len(ast_args) > 0:
                var acv = hooks.check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    ast_args[0].value,
                    ExprDest.unguided(ExprContext.value),
                )
                var act = pre_align_param(
                    resolve_type_projection_sema(
                        acv.type_id, solver, dm, diag, span
                    ),
                    dm.arenas.types,
                )
                if act.is_valid() and Int(act.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(inner_r, oid_r, _) = dm.arenas.types.get(
                        act
                    ).kind:
                        mv_t = inner_r
                        if oid_r.is_valid():
                            mv_oid = oid_r
                    else:
                        mv_t = act
            _record_expr(cursor, solver, expr, mv_t)
            var idx = solver.m4.push_cvalue(
                CValue(mv_t, mv_oid, ValueCategory.lvalue, False, None)
            )
            return AnyValuePayload.cvalue_idx(idx)

        case .get_address_as_owned_value:
            var ov_t = dm.arenas.types.type_type()
            if len(ast_args) > 0:
                var acv = hooks.check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    ast_args[0].value,
                    ExprDest.unguided(ExprContext.value),
                )
                var act = pre_align_param(acv.type_id, dm.arenas.types)
                if act.is_valid() and Int(act.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .pointer_type(pt, _, _) = dm.arenas.types.get(
                        act
                    ).kind:
                        ov_t = pt
                    elif case .struct_type(_, psp) = dm.arenas.types.get(
                        act
                    ).kind:
                        var pv = dm.arenas.types.param_slice_view(psp)
                        for pi in range(len(pv)):
                            var pe = unwrap_upcast_downcast_pe(dm, pv[pi])
                            var found_ov_t = False
                            if pe.is_valid() and Int(pe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                                    case .value(.type_val(tv)) | .type_param(
                                        tv, _
                                    ):
                                        ov_t = tv
                                        found_ov_t = True
                                    case _:
                                        pass
                            if found_ov_t:
                                break
            _record_expr(cursor, solver, expr, ov_t)
            var idx = solver.m4.push_cvalue(
                CValue(
                    ov_t, OriginId.INVALID, ValueCategory.rvalue, False, None
                )
            )
            return AnyValuePayload.cvalue_idx(idx)

        case .get_current_function_name:
            var fn_sym_s = dm.arenas.interner.intern("")
            if (
                dm.arenas.decls.is_valid_id(cursor.enclosing_decl)
                and dm.arenas.decls.get_entry(cursor.enclosing_decl).kind
                == DeclKind.fn_decl
            ):
                fn_sym_s = dm.arenas.decls.get_entry(
                    cursor.enclosing_decl
                ).name_sym
            var ss_sd = lookup_std_or_prelude_struct(
                StdSymbols.canonical_name(StdSymbolKind.string_literal),
                solver,
                dm,
                diag,
                span,
            )
            var ss_tid = dm.arenas.types.string_type()
            if dm.arenas.decls.is_valid_id(ss_sd):
                var ss_pa = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.string_val(fn_sym_s))
                )
                var ss_ps: List[ParamExprId] = [ss_pa]
                ss_tid = dm.arenas.types.intern(
                    TypeKind.struct_type(
                        ss_sd,
                        dm.arenas.types.intern_param_slice(ImmSpan(ss_ps)),
                    )
                )
            _record_expr(cursor, solver, expr, ss_tid)
            var ss_idx = solver.m4.push_cvalue(
                CValue(
                    ss_tid,
                    dm.arenas.origins.imm_static_origin(),
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](PValue.string_val(fn_sym_s)),
                )
            )
            return AnyValuePayload.cvalue_idx(ss_idx)

        case .functions_in_module:
            if len(ast_args) > 0:
                var fm_did = diag.emit(
                    "too-many-arguments",
                    span,
                    String(
                        "expected 0 arguments, but this call has ",
                        len(ast_args),
                        " arguments",
                    ),
                )
                return AnyValuePayload.error_val(fm_did)
            var mod_scope = cursor.scope
            while (
                mod_scope.is_valid()
                and Int(mod_scope.raw) < Int(dm.arenas.scopes.count())
                and dm.arenas.scopes.kind_of(mod_scope)
                != ScopeKind.module_scope
                and dm.arenas.scopes.kind_of(mod_scope)
                != ScopeKind.package_scope
            ):
                var psc = dm.arenas.scopes.parent_of(mod_scope)
                if not psc.is_valid():
                    break
                mod_scope = psc
            var fn_tids = List[TypeId]()
            var fn_pes = List[ParamExprId]()
            if mod_scope.is_valid() and Int(mod_scope.raw) < Int(
                dm.arenas.scopes.count()
            ):
                for de_i in range(Int(dm.arenas.decls.count())):
                    var cand_d = DeclId(UInt32(de_i))
                    var ce = dm.arenas.decls.get_entry(cand_d).copy()
                    if (
                        ce.scope == mod_scope
                        and ce.kind == DeclKind.fn_decl
                        and not ce.is_erroneous
                    ):
                        if not dm.arenas.decls.has_signature(
                            cand_d
                        ) and not dm.active_decls.contains(cand_d):
                            try:
                                _ = solver.materialize_decl_sig(
                                    dm, diag, cand_d, span
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_signature(cand_d):
                            var ft = dm.arenas.decls.get_signature(
                                cand_d
                            ).type_id
                            if (
                                ft.is_valid()
                                and not dm.arenas.types.is_error_type(ft)
                            ):
                                fn_tids.append(ft)
                                fn_pes.append(
                                    dm.arenas.param_exprs.intern(
                                        ParamExprNode.param_decl_ref(cand_d, ft)
                                    )
                                )
            var tup_tid = _build_tuple_type_or_struct(
                fn_tids, TypeId.INVALID, solver, dm, diag, span
            )
            var tup_pv = PValue.struct_val(
                tup_tid, dm.arenas.param_exprs.push_args(ImmSpan(fn_pes))
            )
            _record_expr(cursor, solver, expr, tup_tid)
            var idx = solver.m4.push_cvalue(
                CValue(
                    tup_tid,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](tup_pv),
                )
            )
            return AnyValuePayload.cvalue_idx(idx)

        case _:
            pass

    for i in range(len(ast_args)):
        _ = hooks.check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_args[i].value,
            ExprDest.unguided(ExprContext.value),
        )
    var fb = dm.arenas.types.none_type()
    _record_expr(cursor, solver, expr, fb)
    var idx = solver.m4.push_cvalue(
        CValue(fb, OriginId.INVALID, ValueCategory.rvalue, False, None)
    )
    return AnyValuePayload.cvalue_idx(idx)


def _binop_method_names(
    op: AstBinaryOp, mut interner: StringInterner
) -> Tuple[UInt32, UInt32]:
    match op:
        case .add | .aug_add:
            return (interner.intern("__add__"), interner.intern("__radd__"))
        case .sub | .aug_sub:
            return (interner.intern("__sub__"), interner.intern("__rsub__"))
        case .mul | .aug_mul:
            return (interner.intern("__mul__"), interner.intern("__rmul__"))
        case .true_div | .aug_true_div:
            return (
                interner.intern("__truediv__"),
                interner.intern("__rtruediv__"),
            )
        case .floor_div | .aug_floor_div:
            return (
                interner.intern("__floordiv__"),
                interner.intern("__rfloordiv__"),
            )
        case .mod | .aug_mod:
            return (interner.intern("__mod__"), interner.intern("__rmod__"))
        case .pow | .aug_pow:
            return (interner.intern("__pow__"), interner.intern("__rpow__"))
        case .matmul | .aug_matmul:
            return (
                interner.intern("__matmul__"),
                interner.intern("__rmatmul__"),
            )
        case .lshift | .aug_lshift:
            return (
                interner.intern("__lshift__"),
                interner.intern("__rlshift__"),
            )
        case .rshift | .aug_rshift:
            return (
                interner.intern("__rshift__"),
                interner.intern("__rrshift__"),
            )
        case .bit_and | .aug_bit_and:
            return (interner.intern("__and__"), interner.intern("__rand__"))
        case .bit_or | .aug_bit_or:
            return (interner.intern("__or__"), interner.intern("__ror__"))
        case .bit_xor | .aug_bit_xor:
            return (interner.intern("__xor__"), interner.intern("__rxor__"))
        case _:
            return (UInt32(0), UInt32(0))


def _is_assign_op(op: AstBinaryOp) -> Bool:
    match op:
        case (
            .assign
            | .aug_add
            | .aug_sub
            | .aug_mul
            | .aug_true_div
            | .aug_floor_div
            | .aug_mod
            | .aug_pow
            | .aug_matmul
            | .aug_lshift
            | .aug_rshift
            | .aug_bit_and
            | .aug_bit_or
            | .aug_bit_xor
        ):
            return True
        case _:
            return False


def _synthesize_binary_op(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    op: AstBinaryOp,
    lhs_e: ExprId,
    rhs_e: ExprId,
) -> AnyValuePayload:
    if _is_assign_op(op):
        var acv = check_assignment_impl(
            hooks, cursor, cf_ctx, solver, dm, diag, expr, op, lhs_e, rhs_e
        )
        if dm.arenas.types.is_error_type(acv.type_id):
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(acv.type_id).kind:
                ed = d
            return AnyValuePayload.error_val(ed)
        var cvi = solver.m4.push_cvalue(acv^)
        return AnyValuePayload.cvalue_idx(cvi)

    # `and` / `or` short-circuit (`MOCO-4525`), flattened iteratively on left spine
    if op == AstBinaryOp.bool_and or op == AstBinaryOp.bool_or:
        var bchain = List[Tuple[ExprId, AstBinaryOp, ExprId, ExprId]]()
        var cur_be = expr
        var cur_bop = op
        var cur_bl = lhs_e
        var cur_br = rhs_e
        while True:
            bchain.append((cur_be, cur_bop, cur_bl, cur_br))
            if not cur_bl.is_valid() or not _has_ast(cursor, dm):
                break
            var lkind = dm.files.asts[Int(cursor.ast_idx)].get_expr(cur_bl).kind
            if case .binary_op(next_op, next_l, next_r) = lkind:
                if (
                    next_op == AstBinaryOp.bool_and
                    or next_op == AstBinaryOp.bool_or
                ):
                    cur_be = cur_bl
                    cur_bop = next_op
                    cur_bl = next_l
                    cur_br = next_r
                    continue
            break

        var base_l = bchain[len(bchain) - 1][2]
        var lcv = hooks.check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            base_l,
            ExprDest.unguided(ExprContext.bool_condition),
        )
        if dm.arenas.types.is_error_type(lcv.type_id):
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(lcv.type_id).kind:
                ed = d
            return AnyValuePayload.error_val(ed)

        var step_res = AnyValuePayload.error_val(DiagId.INVALID)
        var l_const_bool = TriBool.unknown
        if case .some(lpv0) = lcv.pval:
            l_const_bool = prove_bool_expr(
                solver.eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                lpv0,
            )
        for bi in range(len(bchain) - 1, -1, -1):
            var step_e = bchain[bi][0]
            var step_op = bchain[bi][1]
            var step_l = bchain[bi][2]
            var step_r = bchain[bi][3]
            var step_sp = _expr_span(cursor, dm, step_e)
            if l_const_bool == TriBool.unknown and _has_ast(cursor, dm):
                var _sp_sc = diag.begin_spec_scope()
                var _ct_sc = solver.eval_ctx.begin_speculative_diags()
                var cer_l = eval_comptime_ast_expr(
                    cursor.file_id,
                    cursor.ast_idx,
                    step_l,
                    cursor.scope,
                    dm,
                    diag,
                    solver.eval_ctx,
                    cf_ctx,
                    require_comptime=False,
                )
                solver.eval_ctx.discard_speculative_diags(_ct_sc, diag)
                solver.eval_ctx.end_speculative_diags(
                    _ct_sc, diag, commit=False
                )
                diag.end_spec_scope_rollback(_sp_sc)
                if (
                    cer_l.kind == EvalOutcomeKind.folded
                    or cer_l.kind == EvalOutcomeKind.symbolic
                ):
                    l_const_bool = prove_bool_expr(
                        solver.eval_ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        cer_l.value,
                    )

            # MOCO-4525: skip dead concrete RHS arm when LHS folds to False (and) or True (or)
            if (
                step_op == AstBinaryOp.bool_and and l_const_bool == TriBool.no
            ) or (
                step_op == AstBinaryOp.bool_or and l_const_bool == TriBool.yes
            ):
                var bt_sc = get_bool_type_sema(solver, dm, diag, step_sp)
                var sc_val = step_op == AstBinaryOp.bool_or
                _record_expr(cursor, solver, step_e, bt_sc)
                lcv = CValue(
                    bt_sc,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    True,
                    Optional[PValue](PValue.bool_val(sc_val)),
                )
                l_const_bool = TriBool.yes if sc_val else TriBool.no
                if bi > 0:
                    cursor.record_expr_cvalue(step_e, lcv)
                else:
                    var cvi_sc = solver.m4.push_cvalue(lcv.copy())
                    step_res = AnyValuePayload.cvalue_idx(cvi_sc)
                continue

            var g = solver.eval_ctx.push_assumption_scope()
            _push_expr_cond_assumptions(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                step_l,
                invert=(step_op == AstBinaryOp.bool_or),
            )
            var rcv = hooks.check(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                step_r,
                ExprDest.unguided(ExprContext.bool_condition),
            )
            solver.eval_ctx.pop_assumption_scope(g)
            if dm.arenas.types.is_error_type(rcv.type_id):
                var ed = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(rcv.type_id).kind:
                    ed = d
                return AnyValuePayload.error_val(ed)
            var r_const_bool = TriBool.unknown
            if case .some(rpv) = rcv.pval:
                r_const_bool = prove_bool_expr(
                    solver.eval_ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    rpv,
                )
            if step_op == AstBinaryOp.bool_and:
                if r_const_bool == TriBool.no:
                    l_const_bool = TriBool.no
                elif (
                    l_const_bool == TriBool.yes and r_const_bool == TriBool.yes
                ):
                    l_const_bool = TriBool.yes
                else:
                    l_const_bool = TriBool.unknown
            else:
                if r_const_bool == TriBool.yes:
                    l_const_bool = TriBool.yes
                elif l_const_bool == TriBool.no and r_const_bool == TriBool.no:
                    l_const_bool = TriBool.no
                else:
                    l_const_bool = TriBool.unknown
            var bt = get_bool_type_sema(solver, dm, diag, step_sp)
            var lc_bo = pre_align_param(lcv.type_id, dm.arenas.types)
            if lc_bo.is_valid() and Int(lc_bo.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(lsd_bo, _) = dm.arenas.types.get(
                    lc_bo
                ).kind:
                    var lsdu_bo = unwrap_import_decl_fast(dm, lsd_bo)
                    if dm.arenas.std_symbols.is_kind(
                        lsdu_bo, StdSymbolKind.simd
                    ) and solver.unify(dm, lcv.type_id, rcv.type_id):
                        bt = lcv.type_id
            _record_expr(cursor, solver, step_e, bt)
            var step_pv = Optional[PValue](None)
            if l_const_bool == TriBool.yes:
                step_pv = Optional[PValue](PValue.bool_val(True))
            elif l_const_bool == TriBool.no:
                step_pv = Optional[PValue](PValue.bool_val(False))
            lcv = CValue(
                bt,
                OriginId.INVALID,
                ValueCategory.rvalue,
                Bool(step_pv),
                step_pv,
            )
            if bi > 0:
                cursor.record_expr_cvalue(step_e, lcv)
            else:
                var cvi = solver.m4.push_cvalue(lcv.copy())
                step_res = AnyValuePayload.cvalue_idx(cvi)
        return step_res

    # Iteratively flatten left-leaning non-assign / non-short-circuit binary chains
    # so long flat expressions (`1 + 1 + ... + 1`) evaluate in O(1) stack depth.
    var chain = List[Tuple[ExprId, AstBinaryOp, ExprId, ExprId]]()
    var cur_e = expr
    var cur_op = op
    var cur_l = lhs_e
    var cur_r = rhs_e
    while True:
        chain.append((cur_e, cur_op, cur_l, cur_r))
        if not cur_l.is_valid() or not _has_ast(cursor, dm):
            break
        var lkind = dm.files.asts[Int(cursor.ast_idx)].get_expr(cur_l).kind
        if case .binary_op(next_op, next_l, next_r) = lkind:
            if (
                not _is_assign_op(next_op)
                and next_op != AstBinaryOp.bool_and
                and next_op != AstBinaryOp.bool_or
            ):
                cur_e = cur_l
                cur_op = next_op
                cur_l = next_l
                cur_r = next_r
                continue
        break

    var leftmost_l = chain[len(chain) - 1][2]
    var l_av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, leftmost_l)
    if case .error_val(_) = l_av:
        return l_av
    var cur_l_cv = hooks.coerce_to_dest(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        l_av,
        leftmost_l,
        ExprDest.unguided(ExprContext.operator_operand_value),
    )
    if dm.arenas.types.is_error_type(cur_l_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(cur_l_cv.type_id).kind:
            ed = d
        return AnyValuePayload.error_val(ed)

    for ci in range(len(chain) - 1, -1, -1):
        var step_e = chain[ci][0]
        var step_op = chain[ci][1]
        var step_l = chain[ci][2]
        var step_r = chain[ci][3]
        var step_av = _synthesize_binary_op_step(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            step_e,
            step_op,
            step_l,
            cur_l_cv,
            step_r,
        )
        if ci == 0:
            return step_av
        if case .error_val(_) = step_av:
            return step_av
        if case .cvalue_idx(scvi) = step_av:
            if Int(scvi) < len(solver.m4.cvalues):
                cursor.record_expr_cvalue(step_e, solver.m4.cvalues[Int(scvi)])
        cur_l_cv = hooks.coerce_to_dest(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            step_av,
            step_e,
            ExprDest.unguided(ExprContext.operator_operand_value),
        )
        if dm.arenas.types.is_error_type(cur_l_cv.type_id):
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(cur_l_cv.type_id).kind:
                ed = d
            return AnyValuePayload.error_val(ed)

    return AnyValuePayload.error_val(DiagId.INVALID)


def _sema_fixed_shift_bitwidth(dm: DeclMaterializer, tid: TypeId) -> Int64:
    """Returns fixed bit width for integral SIMD/Scalar/Int/UInt types (`#6545`),
    or 0 for `IntLiteral` or unknown/symbolic types.
    """
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return Int64(0)
    match dm.arenas.types.get(ct).kind:
        case .pop_int_literal_type():
            return Int64(0)
        case .mlir_int_type(bits, _):
            return Int64(bits) if bits > 1 else Int64(0)
        case .mlir_index_type():
            return Int64(64)
        case .simd_type(dt_pe, _):
            if case .some(dt) = _ov_unwrap_dtype_pe(dm, dt_pe):
                if dt == 3 or dt == 4 or (dt >= 134 and dt <= 145):
                    if case .some(bsz) = kgen_dtype_byte_size(dt):
                        return bsz * 8
        case .struct_type(sd_r, pspan):
            var sd = unwrap_import_decl_fast(dm, sd_r)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if sk == StdSymbolKind.int_literal:
                return Int64(0)
            if (
                sk == StdSymbolKind.int_type
                or sk == StdSymbolKind.uint_type
                or sk == StdSymbolKind.int64
                or sk == StdSymbolKind.uint64
            ):
                return Int64(64)
            if sk == StdSymbolKind.int8 or sk == StdSymbolKind.uint8:
                return Int64(8)
            if sk == StdSymbolKind.int16 or sk == StdSymbolKind.uint16:
                return Int64(16)
            if sk == StdSymbolKind.int32 or sk == StdSymbolKind.uint32:
                return Int64(32)
            if sk == StdSymbolKind.int128 or sk == StdSymbolKind.uint128:
                return Int64(128)
            if sk == StdSymbolKind.int256 or sk == StdSymbolKind.uint256:
                return Int64(256)
            if StdSymbols.is_simd_or_scalar_kind(sk):
                var pv = dm.arenas.types.param_slice_view(pspan)
                if len(pv) >= 1:
                    if case .some(dt) = _ov_unwrap_dtype_pe(dm, pv[0]):
                        if dt == 3 or dt == 4 or (dt >= 134 and dt <= 145):
                            if case .some(bsz) = kgen_dtype_byte_size(dt):
                                return bsz * 8
        case _:
            pass
    return Int64(0)


def _sema_const_int_from_cvalue_or_ast(
    cursor: InferCursor,
    dm: DeclMaterializer,
    cv: CValue,
    expr: ExprId,
) -> Optional[Int64]:
    if case .some(pv) = cv.pval:
        if case .int_val(iv, _) = pv:
            return iv
    if _has_ast(cursor, dm) and expr.is_valid():
        ref ast = dm.files.asts[Int(cursor.ast_idx)]
        var u = ast.unwrap_parens(expr)
        if u.is_valid():
            match ast.get_expr(u).kind:
                case .int_lit(v, overflow, _):
                    if not overflow and v <= UInt64(0x7FFF_FFFF_FFFF_FFFF):
                        return Int64(v)
                case .unary_op(uop, inner):
                    if uop == AstUnaryOp.neg:
                        var iu = ast.unwrap_parens(inner)
                        if iu.is_valid():
                            if case .int_lit(v, overflow, _) = (
                                ast.get_expr(iu).kind
                            ):
                                if not overflow and v <= UInt64(
                                    0x7FFF_FFFF_FFFF_FFFF
                                ):
                                    return -Int64(v)
                case _:
                    pass
    return None


def _synthesize_binary_op_step(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    op: AstBinaryOp,
    lhs_e: ExprId,
    l_cv: CValue,
    rhs_e: ExprId,
) -> AnyValuePayload:
    var span = _expr_span(cursor, dm, expr)

    # `&` on type/trait expressions -> `disambiguate_amp_expr` (`MOCO-4627`, `T2-E9`)
    if op == AstBinaryOp.bit_and:
        if _is_meta_type_val(dm, l_cv.type_id):
            var r_cv = hooks.check(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                rhs_e,
                ExprDest.unguided(ExprContext.operator_operand_value),
            )
            if dm.arenas.types.is_error_type(r_cv.type_id):
                var ed = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(r_cv.type_id).kind:
                    ed = d
                return AnyValuePayload.error_val(ed)
            if _is_meta_type_val(dm, r_cv.type_id):
                var lt = _is_meta_type_val(dm, l_cv.type_id).value()
                var rt = _is_meta_type_val(dm, r_cv.type_id).value()
                if case .some(amp_res) = disambiguate_amp_expr(
                    lt,
                    rt,
                    dm.arenas.traits,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.decls,
                    dm.arenas.interner,
                    diag,
                    span,
                ):
                    var mt = dm.arenas.types.make_meta_type(amp_res[0])
                    _record_expr(cursor, solver, expr, mt)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            mt,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](PValue.type_val(amp_res[0])),
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)

    var r_av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, rhs_e)
    if case .error_val(_) = r_av:
        return r_av
    # Guide RHS `.member` from LHS type (`error.kind() != .interrupted`),
    # but never guide container RHS of `in` / `not in` (`x in ["a", "b"]`) as element type.
    if op != AstBinaryOp.cmp_in and op != AstBinaryOp.cmp_not_in:
        if case .uvalue(_) = r_av:
            var r_cv = hooks.coerce_to_dest(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                r_av,
                rhs_e,
                ExprDest.for_type(
                    ExprContext.operator_operand_value, l_cv.type_id, False
                ),
            )
            if dm.arenas.types.is_error_type(r_cv.type_id):
                var ed = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(r_cv.type_id).kind:
                    ed = d
                return AnyValuePayload.error_val(ed)
            var rvi = solver.m4.push_cvalue(r_cv^)
            r_av = AnyValuePayload.cvalue_idx(rvi)

    var r_cv = hooks.coerce_to_dest(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        r_av,
        rhs_e,
        ExprDest.unguided(ExprContext.operator_operand_value),
    )
    if dm.arenas.types.is_error_type(r_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(r_cv.type_id).kind:
            ed = d
        return AnyValuePayload.error_val(ed)

    var l_norm = l_cv.copy()
    l_norm.type_id = resolve_type_projection_sema(
        l_cv.type_id, solver, dm, diag, span
    )
    var r_norm = r_cv.copy()
    r_norm.type_id = resolve_type_projection_sema(
        r_cv.type_id, solver, dm, diag, span
    )
    var l_cvi = solver.m4.push_cvalue(l_norm^)
    var r_cvi = solver.m4.push_cvalue(r_norm^)
    var lhs_op = CallOperand(
        lhs_e, AnyValuePayload.cvalue_idx(l_cvi), 0, ArgUnpackStyle.positional
    )
    var rhs_op = CallOperand(
        rhs_e, AnyValuePayload.cvalue_idx(r_cvi), 0, ArgUnpackStyle.positional
    )

    if op == AstBinaryOp.cmp_in or op == AstBinaryOp.cmp_not_in:
        var _sp_in = diag.begin_spec_scope()
        var in_tok = solver.begin_trial(diag)
        var res = resolve_in_op(
            op == AstBinaryOp.cmp_not_in,
            lhs_op,
            rhs_op,
            cursor.scope,
            solver,
            dm,
            diag,
            span,
            expr,
        )
        if res.success:
            solver.commit_trial(in_tok, diag)
            diag.end_spec_scope_rollback(_sp_in)
            if res.selected_decl.is_valid():
                var in_aes: List[ExprId] = [lhs_e]
                cursor.record_call_info(
                    expr,
                    build_resolved_call_info(
                        res.selected_decl,
                        TypeId.INVALID,
                        rhs_e,
                        in_aes,
                        res.value,
                        dm,
                    ),
                )
            var bin_out_cv = res.value.copy()
            if l_cv.is_comptime and r_cv.is_comptime:
                bin_out_cv.is_comptime = True
            _record_expr(cursor, solver, expr, bin_out_cv.type_id)
            var idx = solver.m4.push_cvalue(bin_out_cv^)
            return AnyValuePayload.cvalue_idx(idx)
        solver.rollback_trial(in_tok, diag)
        diag.end_spec_scope_rollback(_sp_in)
        if case .cvalue_idx(rcvi) = rhs_op.value:
            if Int(rcvi) < len(solver.m4.cvalues):
                var rhs_cv = solver.m4.cvalues[Int(rcvi)].copy()
                var eff_rhs_tid = convert_tuple_type_to_tuple_struct(
                    resolve_type_projection_sema(
                        rhs_cv.type_id, solver, dm, diag, span
                    ),
                    solver,
                    dm,
                    diag,
                    span,
                )
                rhs_cv.type_id = eff_rhs_tid
                var contains_sym = dm.arenas.interner.intern("__contains__")
                var chits = _lookup_member_on_struct_or_trait(
                    eff_rhs_tid, contains_sym, solver, dm, diag, span
                )
                var c_fns = List[DeclId]()
                for chi in range(len(chits)):
                    var cd = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, chits[chi], span
                    )
                    if (
                        dm.arenas.decls.is_valid_id(cd)
                        and dm.arenas.decls.get_entry(cd).kind
                        == DeclKind.fn_decl
                    ):
                        c_fns.append(cd)
                if len(c_fns) > 0:
                    var in_os = OverloadSet(
                        cursor.scope,
                        expr,
                        CallSyntax.method_call,
                        contains_sym,
                        eff_rhs_tid,
                        TypeId.INVALID,
                        solver.m4.push_decls(ImmSpan(c_fns)),
                        False,
                        DiagId.INVALID,
                    )
                    var empty_p = List[CallOperand]()
                    var in_r: List[CallOperand] = [lhs_op.copy()]
                    var in_resolver = OverloadResolver()
                    var in_tok2 = solver.begin_trial(diag)
                    var in_rec = Optional[CValue](rhs_cv.copy())
                    var res_m = in_resolver.resolve_call(
                        in_os,
                        ImmSpan(empty_p),
                        ImmSpan(in_r),
                        solver,
                        dm,
                        diag,
                        span,
                        is_speculative=True,
                        rec_cv=in_rec,
                    )
                    if res_m.success:
                        solver.commit_trial(in_tok2, diag)
                        if res_m.selected_decl.is_valid():
                            var in_aes2: List[ExprId] = [lhs_e]
                            cursor.record_call_info(
                                expr,
                                build_resolved_call_info(
                                    res_m.selected_decl,
                                    TypeId.INVALID,
                                    rhs_e,
                                    in_aes2,
                                    res_m.value,
                                    dm,
                                ),
                            )
                        _record_expr(cursor, solver, expr, res_m.value.type_id)
                        var idx = solver.m4.push_cvalue(res_m.value.copy())
                        return AnyValuePayload.cvalue_idx(idx)
                    solver.rollback_trial(in_tok2, diag)
                    var in_os_dir = in_os.copy()
                    in_os_dir.syntax = CallSyntax.direct_call
                    var in_dir_r: List[CallOperand] = [
                        rhs_op.copy(),
                        lhs_op.copy(),
                    ]
                    var in_tok3 = solver.begin_trial(diag)
                    var res_d = in_resolver.resolve_call(
                        in_os_dir,
                        ImmSpan(empty_p),
                        ImmSpan(in_dir_r),
                        solver,
                        dm,
                        diag,
                        span,
                        is_speculative=True,
                        rec_cv=in_rec,
                    )
                    if res_d.success:
                        solver.commit_trial(in_tok3, diag)
                        if res_d.selected_decl.is_valid():
                            var in_aes3: List[ExprId] = [lhs_e]
                            cursor.record_call_info(
                                expr,
                                build_resolved_call_info(
                                    res_d.selected_decl,
                                    TypeId.INVALID,
                                    rhs_e,
                                    in_aes3,
                                    res_d.value,
                                    dm,
                                ),
                            )
                        _record_expr(cursor, solver, expr, res_d.value.type_id)
                        var idx = solver.m4.push_cvalue(res_d.value.copy())
                        return AnyValuePayload.cvalue_idx(idx)
                    solver.rollback_trial(in_tok3, diag)
        var res2 = resolve_in_op(
            op == AstBinaryOp.cmp_not_in,
            lhs_op,
            rhs_op,
            cursor.scope,
            solver,
            dm,
            diag,
            span,
            expr,
        )
        _ = res2
        var bt = get_bool_type_sema(solver, dm, diag, span)
        _record_expr(cursor, solver, expr, bt)
        var idx = solver.m4.push_cvalue(
            CValue(bt, OriginId.INVALID, ValueCategory.rvalue, False, None)
        )
        return AnyValuePayload.cvalue_idx(idx)

    if (
        op == AstBinaryOp.cmp_lt
        or op == AstBinaryOp.cmp_le
        or op == AstBinaryOp.cmp_gt
        or op == AstBinaryOp.cmp_ge
        or op == AstBinaryOp.cmp_eq
        or op == AstBinaryOp.cmp_ne
    ):
        var cmp_res = _try_resolve_or_diagnose_cmp_pair(
            op,
            l_cv,
            r_cv,
            lhs_e,
            rhs_e,
            expr,
            cursor,
            solver,
            dm,
            diag,
            span,
        )
        if not cmp_res[0]:
            if cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
            return AnyValuePayload.error_val(cmp_res[2])
        _record_expr(cursor, solver, expr, cmp_res[1].type_id)
        var idx = solver.m4.push_cvalue(cmp_res[1].copy())
        return AnyValuePayload.cvalue_idx(idx)

    if op == AstBinaryOp.cmp_is or op == AstBinaryOp.cmp_is_not:
        var bt = get_bool_type_sema(solver, dm, diag, span)
        _record_expr(cursor, solver, expr, bt)
        var idx = solver.m4.push_cvalue(
            CValue(bt, OriginId.INVALID, ValueCategory.rvalue, False, None)
        )
        return AnyValuePayload.cvalue_idx(idx)

    var mnames = _binop_method_names(op, dm.arenas.interner)
    if mnames[0] != 0:
        if (
            op == AstBinaryOp.bit_and
            or op == AstBinaryOp.bit_or
            or op == AstBinaryOp.bit_xor
            or op == AstBinaryOp.lshift
            or op == AstBinaryOp.rshift
        ):
            var allow_bool_bw = (
                op == AstBinaryOp.bit_and
                or op == AstBinaryOp.bit_or
                or op == AstBinaryOp.bit_xor
            )
            var l_bw_t = resolve_type_projection_sema(
                l_cv.type_id, solver, dm, diag, span
            )
            var r_bw_t = resolve_type_projection_sema(
                r_cv.type_id, solver, dm, diag, span
            )
            if _simd_fails_bitwise_dtype_constraint(
                dm, diag, l_bw_t, allow_bool_bw
            ) or _simd_fails_bitwise_dtype_constraint(
                dm, diag, r_bw_t, allow_bool_bw
            ):
                var did_bbw = diag.emit(
                    "unsatisfied-where",
                    span,
                    String(
                        "bitwise operation requires an integral",
                        " or bool" if allow_bool_bw else "",
                        " SIMD dtype, got '",
                        _diag_type_name(dm, l_bw_t),
                        "'",
                    ),
                )
                if cursor.file_id.is_valid():
                    cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
                return AnyValuePayload.error_val(did_bbw)
            if op == AstBinaryOp.lshift or op == AstBinaryOp.rshift:
                if case .some(shift_amt) = _sema_const_int_from_cvalue_or_ast(
                    cursor, dm, r_cv, rhs_e
                ):
                    var l_bw_bits = _sema_fixed_shift_bitwidth(dm, l_bw_t)
                    if l_bw_bits > 0 and (
                        shift_amt < 0 or shift_amt >= l_bw_bits
                    ):
                        var did_sh = diag.emit(
                            "comptime-shift-out-of-range",
                            span,
                            String(
                                "shift amount ",
                                String(shift_amt),
                                " is outside the valid range 0..",
                                String(l_bw_bits - 1),
                                " for ",
                                _diag_type_name(dm, l_bw_t),
                            ),
                        )
                        if cursor.file_id.is_valid():
                            cursor.poisoned_exprs.add(
                                _p3_key(cursor.file_id, expr)
                            )
                        return AnyValuePayload.error_val(did_sh)
        var tok = solver.begin_trial(diag)
        var res = resolve_binary_op(
            mnames[0],
            mnames[1],
            lhs_op,
            rhs_op,
            cursor.scope,
            solver,
            dm,
            diag,
            span,
            expr,
            is_speculative=True,
        )
        if res.success:
            solver.commit_trial(tok, diag)
            if res.selected_decl.is_valid():
                var bin_aes: List[ExprId] = [rhs_e]
                cursor.record_call_info(
                    expr,
                    build_resolved_call_info(
                        res.selected_decl,
                        TypeId.INVALID,
                        lhs_e,
                        bin_aes,
                        res.value,
                        dm,
                    ),
                )
            var bin_out_cv = res.value.copy()
            if l_cv.is_comptime and r_cv.is_comptime:
                bin_out_cv.is_comptime = True
            _record_expr(cursor, solver, expr, bin_out_cv.type_id)
            var idx = solver.m4.push_cvalue(bin_out_cv^)
            return AnyValuePayload.cvalue_idx(idx)
        solver.rollback_trial(tok, diag)
        var l_mat_b = _materialize_cvalue(l_cv, solver, dm, diag, span)
        var r_mat_b = _materialize_cvalue(r_cv, solver, dm, diag, span)
        l_mat_b.type_id = resolve_type_projection_sema(
            l_mat_b.type_id, solver, dm, diag, span
        )
        r_mat_b.type_id = resolve_type_projection_sema(
            r_mat_b.type_id, solver, dm, diag, span
        )
        if l_mat_b.type_id != l_cv.type_id or r_mat_b.type_id != r_cv.type_id:
            var lm_bi = solver.m4.push_cvalue(l_mat_b.copy())
            var rm_bi = solver.m4.push_cvalue(r_mat_b.copy())
            var lm_bop = CallOperand(
                lhs_e,
                AnyValuePayload.cvalue_idx(lm_bi),
                0,
                ArgUnpackStyle.positional,
            )
            var rm_bop = CallOperand(
                rhs_e,
                AnyValuePayload.cvalue_idx(rm_bi),
                0,
                ArgUnpackStyle.positional,
            )
            var _sp_tmp_bd = diag.begin_spec_scope()
            var mb_res1 = resolve_binary_op(
                mnames[0],
                mnames[1],
                lm_bop,
                rm_bop,
                cursor.scope,
                solver,
                dm,
                diag,
                span,
                expr,
                is_speculative=True,
            )
            diag.end_spec_scope_rollback(_sp_tmp_bd)
            if mb_res1.success:
                if mb_res1.selected_decl.is_valid():
                    var bin_aes2: List[ExprId] = [rhs_e]
                    cursor.record_call_info(
                        expr,
                        build_resolved_call_info(
                            mb_res1.selected_decl,
                            TypeId.INVALID,
                            lhs_e,
                            bin_aes2,
                            mb_res1.value,
                            dm,
                        ),
                    )
                _record_expr(cursor, solver, expr, mb_res1.value.type_id)
                var idx = solver.m4.push_cvalue(mb_res1.value.copy())
                return AnyValuePayload.cvalue_idx(idx)
        if _is_concrete_op_target(
            l_mat_b.type_id, dm
        ) and _is_concrete_op_target(r_mat_b.type_id, dm):
            var fwd_b = _lookup_type_methods_in_scope(
                l_mat_b.type_id, mnames[0], cursor.scope, solver, dm, diag, span
            )
            var rev_b = (
                _lookup_type_methods_in_scope(
                    r_mat_b.type_id,
                    mnames[1],
                    cursor.scope,
                    solver,
                    dm,
                    diag,
                    span,
                ) if mnames[1]
                != 0 else List[DeclId]()
            )
            var op_mname_s = String(dm.arenas.interner.resolve_ref(mnames[0]))
            var did_b: DiagId
            if len(fwd_b) == 0 and len(rev_b) == 0:
                did_b = diag.emit(
                    "undefined-member",
                    span,
                    String(
                        "'",
                        _diag_type_name(dm, l_mat_b.type_id),
                        "' does not implement the '",
                        op_mname_s,
                        "' method",
                    ),
                )
            else:
                var _sp_bd = diag.begin_spec_scope()
                var ptok_b = solver.begin_trial(diag)
                var pl_bi = solver.m4.push_cvalue(l_mat_b.copy())
                var pr_bi = solver.m4.push_cvalue(r_mat_b.copy())
                var pl_bop = CallOperand(
                    lhs_e,
                    AnyValuePayload.cvalue_idx(pl_bi),
                    0,
                    ArgUnpackStyle.positional,
                )
                var pr_bop = CallOperand(
                    rhs_e,
                    AnyValuePayload.cvalue_idx(pr_bi),
                    0,
                    ArgUnpackStyle.positional,
                )
                _ = resolve_binary_op(
                    mnames[0],
                    mnames[1],
                    pl_bop,
                    pr_bop,
                    cursor.scope,
                    solver,
                    dm,
                    diag,
                    span,
                    expr,
                    is_speculative=False,
                )
                var w_idx = -1
                var pbi = Int(_sp_bd)
                while pbi < len(diag.spec_records):
                    if (
                        not diag.is_record_discarded(diag.spec_records[pbi].id)
                        and diag.spec_records[pbi].severity
                        == DiagnosticSeverity.error
                    ):
                        var pcode = diag.spec_records[pbi].code
                        if (
                            pcode == "where-violated"
                            or pcode == "unsatisfied-where"
                            or pcode == "where-inconclusive"
                        ):
                            w_idx = pbi
                            break
                    pbi += 1
                var w_rec_opt = Optional[DiagnosticRecord](None)
                var extra_notes = List[Tuple[FileSpan, String]]()
                if w_idx >= 0:
                    w_rec_opt = diag.spec_records[w_idx].copy()
                    var nbi = Int(_sp_bd)
                    while nbi < len(diag.spec_records):
                        if (
                            not diag.is_record_discarded(
                                diag.spec_records[nbi].id
                            )
                            and diag.spec_records[nbi].severity
                            == DiagnosticSeverity.note
                        ):
                            extra_notes.append(
                                (
                                    diag.spec_records[nbi].span,
                                    diag.spec_records[nbi].message,
                                )
                            )
                        nbi += 1
                solver.rollback_trial(ptok_b, diag)
                diag.end_spec_scope_rollback(_sp_bd)
                if case .some(w_rec) = w_rec_opt:
                    var out_w_code = String(
                        "where-inconclusive"
                    ) if w_rec.code == "where-inconclusive" else String(
                        "where-violated"
                    )
                    did_b = diag.emit(out_w_code, w_rec.span, w_rec.message)
                    if case .some(cem) = w_rec.custom_else_msg:
                        diag.set_custom_else_msg(did_b, cem)
                    for ni in range(len(w_rec.notes)):
                        diag.add_note(
                            did_b, w_rec.notes[ni].span, w_rec.notes[ni].message
                        )
                    for eni in range(len(extra_notes)):
                        diag.add_note(
                            did_b, extra_notes[eni][0], extra_notes[eni][1]
                        )
                else:
                    did_b = diag.emit(
                        "no-matching-overload",
                        span,
                        String(
                            "invalid operands of types '",
                            _diag_type_name(dm, l_mat_b.type_id),
                            "' and '",
                            _diag_type_name(dm, r_mat_b.type_id),
                            "' to '",
                            op_mname_s,
                            "'",
                        ),
                    )
            if cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
            return AnyValuePayload.error_val(did_b)

    var out_t = l_cv.type_id
    if is_nonmaterializable_literal_type(dm, out_t):
        var l_is_float_lit = False
        var lc_fl = pre_align_param(out_t, dm.arenas.types)
        if lc_fl.is_valid() and Int(lc_fl.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(lc_fl).kind:
                case .pop_float_literal_type():
                    l_is_float_lit = True
                case .struct_type(lsd_fl, _):
                    var lsd_flu = unwrap_import_decl_fast(dm, lsd_fl)
                    if dm.arenas.std_symbols.is_kind(
                        lsd_flu, StdSymbolKind.float_literal
                    ):
                        l_is_float_lit = True
                case _:
                    pass
        if l_is_float_lit and is_nonmaterializable_literal_type(
            dm, r_cv.type_id
        ):
            out_t = (
                resolve_nonmaterializable_target(
                    solver, dm, diag, out_t, span
                ) if op
                == AstBinaryOp.pow else out_t
            )
        elif op == AstBinaryOp.pow and is_nonmaterializable_literal_type(
            dm, r_cv.type_id
        ):
            if case .some(exp_v) = _sema_const_int_from_cvalue_or_ast(
                cursor, dm, r_cv, rhs_e
            ):
                if exp_v < 0:
                    out_t = dm.arenas.types.intern(
                        TypeKind.pop_float_literal_type()
                    )
        else:
            var mat_r = resolve_nonmaterializable_target(
                solver, dm, diag, r_cv.type_id, span
            )
            out_t = r_cv.type_id if not is_nonmaterializable_literal_type(
                dm, r_cv.type_id
            ) else (
                mat_r if mat_r.is_valid() else resolve_nonmaterializable_target(
                    solver, dm, diag, out_t, span
                )
            )
    _record_expr(cursor, solver, expr, out_t)
    var idx = solver.m4.push_cvalue(
        CValue(out_t, OriginId.INVALID, ValueCategory.rvalue, False, None)
    )
    return AnyValuePayload.cvalue_idx(idx)
