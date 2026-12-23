"""Phase 3 Transactional 4-Tier Overload Resolution (MOCO-5244), @implicit (MOCO-2742), Operators, Rules E3-E4, and public facade."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import (
    DiagnosticEngine,
    DiagnosticSeverity,
)
from mo_check.eval.assumptions import (
    EvalContext,
    EvalOutcomeKind,
    materialize_decl_with_cycle_guard,
)
from mo_check.eval.comptime_cf import (
    check_mojoc_fn_comptime_asserts,
    resolve_mojo_source_alias_refs_in_pe,
    resolve_mojo_source_struct_type_projection,
)
from mo_check.eval.propositions import discharge_constraint_list
from mo_check.eval.stage1_fold import (
    ApplyInlinerMemo,
    IndexParameterReplacer,
    M3FnParamSpec,
    ParamBindingMode,
    ParamPassingMode,
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    OriginId,
    ParamExprId,
    ScopeId,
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
    subst_decl_refs_in_pe,
    subst_decl_refs_in_type,
)
from mo_check.ir.types import (
    ArgConvention,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.param_helpers import (
    _unwrap_closure_trait_fn_type,
    _unwrap_closure_trait_fn_type_or_synth,
    is_parametric_origin_pe,
    normalize_default_error_type,
    unwrap_upcast_downcast_pe,
)
from mo_check.sema.param_inf import (
    FnTypeMatchResult,
    ParamImplicitConvertHook,
    ParamInfSlot,
    ParamMatcher,
    ParamMatcherEnv,
    ParamMatcherResult,
    ParamSlotState,
    PogAssignmentResult,
    UnifyOutcome,
    _extract_operand_pval_and_type,
    _fn_metadata_or_default,
    _is_mojoc_mlir_origin_param,
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    align_struct_param_slots_env,
    assign_operands_to_pogs,
    can_zero_cost_convert_fn_types,
    classify_param_spec_passing_mode,
    extract_origin_id_from_pval,
    extract_origin_mut_from_pe,
    extract_origin_mut_from_type,
    fill_companion_values_slots,
    fill_synthetic_origin_slots,
    fn_types_structurally_compatible,
    has_free_param_ref_in_type,
    has_symbolic_or_hole_in_pspan,
    is_mutable_lvalue_cvalue,
    is_nonmaterializable_literal_type,
    is_origin_struct_type,
    is_parametric_tuple_type,
    is_std_none_or_none_struct_type,
    is_tuple_struct_type,
    is_typelist_type,
    match_function_types,
    normalize_variadic_struct_pspan_for_decl,
    pre_align_param,
    resolve_nonmaterializable_target_sema,
    resolve_type_projection_sema,
    safe_intern_pvalue,
    subst_mojoc_base_type_params,
    unshift_fn_type_inner_type,
    unwrap_import_decl_fast,
    unwrap_struct_generator_type,
)
from mo_check.sema.solver_ctx import (
    AnyValuePayload,
    ArgUnpackStyle,
    CValue,
    CallOperand,
    CallSyntax,
    DeferredObligation,
    M4InferenceState,
    OverloadSet,
    SolverContext,
    SolverTrialToken,
    ValueCategory,
    canonicalize_simd_type_for_unify,
    is_effectively_raising,
    is_effectively_raising_eval,
    unify_types,
)
from mo_check.sema.traits import (
    _type_name_for_diag,
    check_trait_conformance_sema,
    register_struct_and_injected_conformances,
)
from mo_check.syntax.ast import AstArgConvention, AstBinaryOp, AstMagicKind
from .overload_bounds import (
    ArgConvStep,
    CandidateEval,
    CandidateFailKind,
    CandidateMatchPlan,
    OverloadFitnessMetrics,
    check_inherited_trait_method_conformance,
    check_variadic_param_slot_bounds,
    convert_tuple_type_to_tuple_struct,
    is_candidate_more_specific_antisymmetric,
    OverloadResolutionResult,
    OverloadValidity,
    _align_struct_args_for_subst_ov,
    _canonical_param_list_val_elem_tid_ov,
    _check_concrete_type_conforms_to_trait_bound,
    _check_fn_type_value_param_bound,
    _check_origin_param_mutability_escalation,
    _check_runtime_arg_convention,
    _check_where_constraints_speculative,
    _collect_struct_field_specs,
    _eval_ast_where_conforms_to_sema,
    _resolve_ast_where_type_expr,
    retry_where_with_ast_fallback,
    _extract_concrete_type_from_pe,
    _extract_struct_type_and_params,
    _extract_variadic_type_list_elems,
    _fn_type_fails_trait_bound,
    _format_arg_type_mismatch_reason,
    _format_constraint_summary_for_diag,
    _format_trait_not_impl_reason,
    _format_type_for_diag_rich,
    _get_deprecated_info,
    _get_unavailable_info,
    _get_fieldwise_init_info,
    _infer_concrete_val_type_from_pe,
    _is_concrete_scalar_pe_for_bounds_cache,
    _is_concrete_scalar_type_for_bounds_cache,
    _is_concrete_type_pval_pe,
    _is_implicit_ctor_decl,
    _is_non_type_concrete_pval_pe,
    _is_symbolic_type_for_bound_cached,
    _is_type_kind_spec_ov,
    _is_unbound_type_param_slot,
    _is_value_param_check_exempt_type,
    _lookup_type_methods_in_scope,
    _specialize_gen_fn_sig_type,
    _normalize_single_fn_explicit_ops,
    _normalize_variadic_struct_type_ov,
    _origin_is_concrete_ground_for_bounds_cache,
    _ov_is_floating_dtype,
    _ov_mlir_prim_matches_bound,
    _ov_unwrap_dtype_pe,
    _ov_unwrap_int_pe,
    _pe_is_ellipsis_val,
    _same_struct_concrete_params_match,
    _substitute_constraints_with_struct_and_fn,
    _substitute_type_with_struct_and_fn,
    _unpack_struct_param_specs,
    _unwrap_bound_trait_target,
    _unwrap_pe_for_bound,
    get_reflected_comparison_names,
    select_best_candidates,
)
from .overload_helpers import (
    _DeferredDefArg,
    _all_resolved_pes_valid,
    eval_mojo_source_dependent_return_type,
    is_struct_pspan_complete_ov,
    _apply_partial_fn_slot_subst,
    _bind_origin_slot_from_ref_type,
    _canonicalize_fn_args_for_call,
    _eval_dependent_mojo_source_tuple_arg,
    _extract_call_arg_cvalue_and_tid,
    _find_slot_idx_in_active_env,
    _init_param_slots_from_assign,
    _is_float_literal_type_ov,
    _is_param_list_get_type_proj_ov,
    _is_sym_head_type_ov,
    _make_f64_simd_type,
    _normalize_expected_arg_type,
    _ov_check_fn_opt_or_variant_target,
    _ov_extract_type_from_pe,
    _ov_float_lit_to_non_float_target,
    _ov_incompatible_simd_implicit_convert,
    _ov_is_imm_to_mut_span_or_ptr,
    _ov_is_incompatible_typelist_trait_conv,
    _poisoned_ov_res,
    _prefill_struct_exp_vals_from_pspan,
    _record_matched_imp_check,
    _record_or_update_imp_check,
    _relax_pspecs_for_assign,
    resolve_or_check_ctor_out_self,
    _run_staged_param_inf_with_sym_defaults,
    _subst_active_slots_into_type,
    _subst_slots_with_decls_and_bound,
    _subst_trait_method_self_if_needed,
    _survivors_have_distinct_imp_targets,
    _try_eval_mojo_source_slot_default_ov,
    _unwrap_variadic_list_elem_type,
)
from .overload_cand_state import (
    CandidateHeader,
    CandidateShiftState,
    _check_explicit_meta_type_vs_value_bound,
    _check_param_slot_trait_bound,
    _collect_type_call_candidates,
    _emit_overload_failure_diag,
    _eval_cand_apply_bound_fn_slots_to_exp,
    _eval_cand_build_active_slots,
    _eval_cand_check_where_and_out_self,
    _eval_cand_finalize_struct_params,
    _eval_cand_infer_origin_and_typelist_from_deferred_exp,
    _eval_cand_pack_variadic_runtime_arg,
    _eval_cand_prepare_fn_header,
    _eval_cand_score_self_convention,
    _extract_fn_cand_for_closure_match,
    _fail_kind_specificity,
    _has_synthesized_defaultable_init,
    _is_trait_target_type_ov,
    _try_symbolic_head_deferral,
)
from .overload_cand_return import (
    _eval_cand_copy_back_and_fill_origins,
    _eval_cand_finalize_ret_type_and_plan,
    _eval_cand_infer_unbound_struct_from_where,
    _eval_cand_propagate_closure_trait_slots,
)


struct OverloadImplicitConvertHook(
    Copyable, Deinitable, ParamImplicitConvertHook
):
    """Bridges ParamMatcher's implicit-conversion hook to single-step `@implicit` resolution.
    """

    var allow_chaining: Bool
    var check_body_asserts: Bool
    var is_comptime_param: Bool
    var last_conv_step: Optional[ArgConvStep]

    def __init__(
        out self,
        allow_chaining: Bool = False,
        check_body_asserts: Bool = True,
        is_comptime_param: Bool = False,
    ):
        self.allow_chaining = allow_chaining
        self.check_body_asserts = check_body_asserts
        self.is_comptime_param = is_comptime_param
        self.last_conv_step = None

    def take_last_step(mut self) -> Optional[ArgConvStep]:
        var out = self.last_conv_step.copy()
        self.last_conv_step = None
        return out^

    def last_converted_type(self) -> TypeId:
        if case .some(st) = self.last_conv_step:
            return st.dst_tid
        return TypeId.INVALID

    def can_implicitly_convert(
        mut self,
        src_type: TypeId,
        dst_type: TypeId,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        use_site: FileSpan,
    ) -> Tuple[Bool, UInt32]:
        self.last_conv_step = None
        var sc = pre_align_param(src_type, dm.arenas.types)
        var dc = pre_align_param(dst_type, dm.arenas.types)
        if sc == dc:
            return (True, UInt32(0))
        if not sc.is_valid() or not dc.is_valid():
            return (False, UInt32(0))
        if dm.arenas.types.is_error_type(sc) or dm.arenas.types.is_error_type(
            dc
        ):
            return (False, UInt32(0))

        # Speculative probe inside begin_trial / rollback_trial (MOCO-5244)
        var tok = solver.begin_trial(diag)
        var src_cv = CValue(
            sc,
            dm.arenas.origins.imm_static_origin() if self.is_comptime_param else OriginId.INVALID,
            ValueCategory.pvalue if self.is_comptime_param else ValueCategory.rvalue,
            self.is_comptime_param,
            None,
        )
        var res = _resolve_implicit_conversion_planned(
            src_cv,
            dc,
            solver,
            dm,
            diag,
            use_site,
            is_speculative=True,
            allow_implicit_chaining=self.allow_chaining,
            check_body_asserts=self.check_body_asserts,
            allow_nested_imp=self.allow_chaining,
        )
        solver.rollback_trial(tok, diag)
        if res[0]:
            self.last_conv_step = res[3].copy()
            return (True, UInt32(2))
        return (False, UInt32(0))


def match_function_types_overload(
    actual_tid: TypeId,
    expected_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    allow_implicit: Bool = True,
    use_site: FileSpan = FileSpan.INVALID,
) -> FnTypeMatchResult:
    """Wraps `param_inf.match_function_types[OverloadImplicitConvertHook]` (MOCO-4470).
    """
    var hook = OverloadImplicitConvertHook(allow_chaining=False)
    return match_function_types[OverloadImplicitConvertHook](
        actual_tid,
        expected_tid,
        hook,
        solver,
        dm,
        diag,
        allow_implicit,
        use_site,
    )


def validate_param_list_elements_moco2742(
    pval: PValue,
    target_elem_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan = FileSpan.INVALID,
) -> Tuple[Bool, UInt32]:
    """MOCO-2742: Validates `PValue.param_list_val(elem_tid, slice)` uniformly
    against `target_elem_tid` without mutating AST element types.
    """
    if case .param_list_val(actual_elem_tid, _) = pval:
        if solver.unify(dm, actual_elem_tid, target_elem_tid):
            return (True, UInt32(0))
        var hook = OverloadImplicitConvertHook(allow_chaining=False)
        var imp = hook.can_implicitly_convert(
            actual_elem_tid, target_elem_tid, solver, dm, diag, use_site
        )
        if imp[0]:
            return (True, imp[1])
        return (False, UInt32(0))
    return (False, UInt32(0))


@inline(.never)
def _check_param_slot_value_bound(
    slot_idx: Int,
    slot_name_sym: UInt32,
    bound_t_in: TypeId,
    resolved_pe: ParamExprId,
    explicit_types: ImmSpan[TypeId, _],
    check_inferred_val_params: Bool,
    skip_origin_mut_slots: List[Int],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[Bool, String, CandidateFailKind]:
    """Checks a non-trait value parameter slot (origin mutability escalation,
    fn-type value bound, meta-type vs value kind, concrete type unification & implicit conv).
    """
    var bound_t = bound_t_in
    var raw_et_om = (
        explicit_types[slot_idx] if slot_idx
        < len(explicit_types) else TypeId.INVALID
    )
    var skip_om = False
    if not raw_et_om.is_valid():
        for smi in range(len(skip_origin_mut_slots)):
            if skip_origin_mut_slots[smi] == slot_idx:
                skip_om = True
                break
    if not skip_om:
        if case .some(om_msg) = _check_origin_param_mutability_escalation(
            bound_t, resolved_pe, raw_et_om, dm, solver.eval_ctx
        ):
            return (False, om_msg, CandidateFailKind.arg_type_mismatch)
    var eff_bound_t = resolve_type_projection_sema(
        bound_t, solver, dm, diag, call_span
    )
    if eff_bound_t.is_valid():
        bound_t = pre_align_param(eff_bound_t, dm.arenas.types)
    var fn_vp_chk = _check_fn_type_value_param_bound(
        slot_name_sym,
        bound_t,
        resolved_pe,
        raw_et_om,
        solver,
        dm,
        diag,
        call_span,
    )
    if not fn_vp_chk[0]:
        return fn_vp_chk^
    if _is_value_param_check_exempt_type(dm, bound_t):
        return (True, String(""), CandidateFailKind.other)
    var bound_is_sym = _is_symbolic_type_for_bound_cached(dm, bound_t, solver)
    var bound_is_sym_struct = False
    if bound_is_sym:
        if bound_t.is_valid() and Int(bound_t.raw) < Int(
            dm.arenas.types.count()
        ):
            if case .struct_type(_, _) = dm.arenas.types.get(bound_t).kind:
                bound_is_sym_struct = True
        if not bound_is_sym_struct:
            return (True, String(""), CandidateFailKind.other)

    var meta_chk = _check_explicit_meta_type_vs_value_bound(
        raw_et_om, resolved_pe, bound_t, check_inferred_val_params, solver, dm
    )
    if not meta_chk[0]:
        return meta_chk^

    var raw_et = raw_et_om
    if not raw_et.is_valid() and check_inferred_val_params:
        raw_et = _infer_concrete_val_type_from_pe(dm, resolved_pe)
    if not raw_et.is_valid():
        return (True, String(""), CandidateFailKind.other)
    var actual_et = pre_align_param(raw_et, dm.arenas.types)
    var cmp_bound_t = bound_t
    if (
        actual_et.is_valid()
        and Int(actual_et.raw) < Int(dm.arenas.types.count())
        and cmp_bound_t.is_valid()
        and Int(cmp_bound_t.raw) < Int(dm.arenas.types.count())
    ):
        var actual_is_tuple_ty = False
        var actual_is_tuple = False
        if case .tuple_type(_) = dm.arenas.types.get(actual_et).kind:
            actual_is_tuple_ty = True
            actual_is_tuple = True
        elif case .struct_type(asd_t, _) = dm.arenas.types.get(actual_et).kind:
            if dm.arenas.std_symbols.is_kind(
                unwrap_import_decl_fast(dm, asd_t), StdSymbolKind.tuple
            ):
                actual_is_tuple = True
        var bound_is_tuple_ty = False
        var bound_is_tuple = False
        if case .tuple_type(_) = dm.arenas.types.get(cmp_bound_t).kind:
            bound_is_tuple_ty = True
            bound_is_tuple = True
        elif case .struct_type(bsd_t, _) = dm.arenas.types.get(
            cmp_bound_t
        ).kind:
            if dm.arenas.std_symbols.is_kind(
                unwrap_import_decl_fast(dm, bsd_t), StdSymbolKind.tuple
            ):
                bound_is_tuple = True
        if actual_is_tuple and not bound_is_tuple and not bound_is_sym:
            if actual_is_tuple_ty:
                actual_et = convert_tuple_type_to_tuple_struct(
                    actual_et, solver, dm, diag, call_span
                )
        if actual_is_tuple and bound_is_tuple:
            if actual_is_tuple_ty and not bound_is_tuple_ty:
                actual_et = convert_tuple_type_to_tuple_struct(
                    actual_et, solver, dm, diag, call_span
                )
            elif bound_is_tuple_ty and not actual_is_tuple_ty:
                cmp_bound_t = convert_tuple_type_to_tuple_struct(
                    cmp_bound_t, solver, dm, diag, call_span
                )
    if (
        actual_et.is_valid()
        and not _is_symbolic_type_for_bound_cached(dm, actual_et, solver)
        and not _is_value_param_check_exempt_type(dm, actual_et)
    ):
        var same_struct_ok = False
        if case .struct_type(bsd_r, b_psp) = dm.arenas.types.get(
            cmp_bound_t
        ).kind:
            var bsd_c = bsd_r
            var b_psp_c = b_psp
            if case .struct_type(asd_r, a_psp) = dm.arenas.types.get(
                actual_et
            ).kind:
                var asd_c = asd_r
                var a_psp_c = a_psp
                if unwrap_import_decl_fast(
                    dm, bsd_c
                ) == unwrap_import_decl_fast(dm, asd_c):
                    same_struct_ok = True if bound_is_sym_struct else (
                        _same_struct_concrete_params_match(
                            a_psp_c, b_psp_c, solver, dm
                        )
                    )
        if (
            not same_struct_ok
            and not _ov_mlir_prim_matches_bound(actual_et, cmp_bound_t, dm)
            and not solver.unify(dm, actual_et, cmp_bound_t)
        ):
            var tmp_cv = CValue(
                actual_et,
                dm.arenas.origins.imm_static_origin(),
                ValueCategory.pvalue,
                True,
                None,
            )
            var _sp_tmp_d = diag.begin_spec_scope()
            var imp = resolve_implicit_conversion(
                tmp_cv,
                bound_t,
                solver,
                dm,
                diag,
                call_span,
                is_speculative=True,
            )
            diag.end_spec_scope_rollback(_sp_tmp_d)
            if not imp[0]:
                return (
                    False,
                    String(
                        "parameter has type '",
                        _type_name_for_diag(
                            dm.arenas.types,
                            dm.arenas.decls,
                            dm.arenas.traits,
                            dm.arenas.interner,
                            bound_t,
                        ),
                        "', but value has type '",
                        _type_name_for_diag(
                            dm.arenas.types,
                            dm.arenas.decls,
                            dm.arenas.traits,
                            dm.arenas.interner,
                            actual_et,
                        ),
                        "'",
                    ),
                    CandidateFailKind.arg_type_mismatch,
                )
    return (True, String(""), CandidateFailKind.other)


def check_param_slot_bounds_and_types_kind(
    pspecs: ImmSpan[M3FnParamSpec, _],
    resolved_params: ImmSpan[ParamExprId, _],
    explicit_types: ImmSpan[TypeId, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    check_inferred_val_params: Bool = False,
    enc_decl: DeclId = DeclId.INVALID,
    enc_type: DeclId = DeclId.INVALID,
    target_decl: DeclId = DeclId.INVALID,
    skip_origin_mut_slots: List[Int] = List[Int](),
) -> Tuple[Bool, String, CandidateFailKind]:
    """Enforces generic parameter trait bounds (`[T: Trait]`, `[T: A & B]`,
    `[*Ts: Trait]`, conditional conformances, stdlib `Indexer`), type-vs-value
    kind matching, and concrete value parameter types (`Tuple.__getitem_param__[idx: Int]`,
    `Fixed[N: Int]`, `SIMD[DType, N]`, dependent `SIMD[dt, w]`)."""
    var n = min(len(pspecs), len(resolved_params))
    var target_pdecls = List[DeclId]()
    if dm.arenas.decls.is_valid_id(
        target_decl
    ) and dm.arenas.decls.has_signature(target_decl):
        var tpv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(target_decl).param_decls
        )
        for ti in range(len(tpv)):
            target_pdecls.append(tpv[ti])
    for i in range(n):
        var raw_bound_t = pspecs[i].base.type_id
        # Substitute prior resolved parameter values into dependent parameter types (`MOCO-3300`, e.g. `val: SIMD[dt, w]`)
        if i > 0 and raw_bound_t.is_valid():
            var prior_pes = List[ParamExprId](capacity=len(resolved_params))
            var prior_dmap = Dict[DeclId, ParamExprId]()
            var any_prior = False
            for j in range(len(resolved_params)):
                if (
                    j < i
                    and resolved_params[j].is_valid()
                    and not _pe_is_ellipsis_val(dm, resolved_params[j])
                ):
                    prior_pes.append(resolved_params[j])
                    any_prior = True
                    if j < len(target_pdecls):
                        prior_dmap[target_pdecls[j]] = resolved_params[j]
                else:
                    prior_pes.append(ParamExprId.INVALID)
            if any_prior:
                var dep_repl = IndexParameterReplacer.partial(
                    ImmSpan(prior_pes)
                )
                raw_bound_t = dep_repl.replace_type(
                    raw_bound_t,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    diag,
                    call_span,
                )
                if len(prior_dmap) > 0:
                    raw_bound_t = subst_decl_refs_in_type(
                        raw_bound_t,
                        prior_dmap,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        fold_ops=True,
                        unwrap_upcast=False,
                    )
        var bt_unw = _unwrap_bound_trait_target(
            raw_bound_t, solver, dm, diag, call_span
        )
        var bound_t = bt_unw[0]
        var q_trait = bt_unw[1]
        var b_was_meta = bt_unw[2]
        if not bound_t.is_valid() or Int(bound_t.raw) >= Int(
            dm.arenas.types.count()
        ):
            if (
                pspecs[i].base.passing == PassingKind.variadic_vals
                or pspecs[i].base.passing == PassingKind.variadic_types
            ):
                var v_mis_nb = List[Tuple[TypeId, TypeId, String]]()
                var v_chk_nb = check_variadic_param_slot_bounds(
                    pspecs[i],
                    TypeId.INVALID,
                    TypeId.INVALID,
                    resolved_params[i],
                    solver,
                    dm,
                    diag,
                    call_span,
                    v_mis_nb,
                )
                if v_chk_nb[0] and not v_chk_nb[1]:
                    return (False, v_chk_nb[2], v_chk_nb[3])
            continue

        var v_mis = List[Tuple[TypeId, TypeId, String]]()
        var v_chk = check_variadic_param_slot_bounds(
            pspecs[i],
            bound_t,
            q_trait,
            resolved_params[i],
            solver,
            dm,
            diag,
            call_span,
            v_mis,
        )
        if v_chk[0]:
            if not v_chk[1]:
                if len(v_mis) > 0:
                    for mi in range(len(v_mis)):
                        var v_cv = CValue(
                            v_mis[mi][0],
                            OriginId.INVALID,
                            ValueCategory.rvalue,
                            True,
                            None,
                        )
                        var _sp_vd = diag.begin_spec_scope()
                        var _vd_ok = resolve_implicit_conversion(
                            v_cv,
                            v_mis[mi][1],
                            solver,
                            dm,
                            diag,
                            call_span,
                            is_speculative=True,
                        )[0]
                        diag.end_spec_scope_rollback(_sp_vd)
                        if not _vd_ok:
                            return (False, v_mis[mi][2], v_chk[3])
                    continue
                return (False, v_chk[2], v_chk[3])
            continue

        if q_trait.is_valid():
            var tr_res = _check_param_slot_trait_bound(
                resolved_params[i],
                q_trait,
                solver,
                dm,
                diag,
                call_span,
                enc_decl,
                enc_type,
            )
            if not tr_res[0]:
                return tr_res^
        elif not b_was_meta:
            var eff_skip_om = skip_origin_mut_slots.copy()
            if i < len(target_pdecls):
                var rp_unw = unwrap_upcast_downcast_pe(dm, resolved_params[i])
                if rp_unw.is_valid() and Int(rp_unw.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .param_decl_ref(rp_pd, _) = (
                        dm.arenas.param_exprs.nodes[Int(rp_unw.raw)]
                    ):
                        if unwrap_import_decl_fast(
                            dm, rp_pd
                        ) == unwrap_import_decl_fast(dm, target_pdecls[i]):
                            eff_skip_om.append(i)
            var val_res = _check_param_slot_value_bound(
                i,
                pspecs[i].base.name_sym,
                bound_t,
                resolved_params[i],
                explicit_types,
                check_inferred_val_params,
                eff_skip_om,
                solver,
                dm,
                diag,
                call_span,
            )
            if not val_res[0]:
                return val_res^
    return (True, String(""), CandidateFailKind.other)


def check_param_slot_bounds_and_types(
    pspecs: ImmSpan[M3FnParamSpec, _],
    resolved_params: ImmSpan[ParamExprId, _],
    explicit_types: ImmSpan[TypeId, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    check_inferred_val_params: Bool = False,
    enc_decl: DeclId = DeclId.INVALID,
    enc_type: DeclId = DeclId.INVALID,
    target_decl: DeclId = DeclId.INVALID,
) -> Tuple[Bool, String]:
    var r = check_param_slot_bounds_and_types_kind(
        pspecs,
        resolved_params,
        explicit_types,
        solver,
        dm,
        diag,
        call_span,
        check_inferred_val_params=check_inferred_val_params,
        enc_decl=enc_decl,
        enc_type=enc_type,
        target_decl=target_decl,
    )
    return (r[0], r[1])


def check_type_param_bounds_deep(
    tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    enc_decl: DeclId = DeclId.INVALID,
    enc_type: DeclId = DeclId.INVALID,
) -> Tuple[Bool, String, CandidateFailKind]:
    """Iteratively walks a type DAG and validates `check_struct_param_trait_bounds_kind`
    on every nested specialized struct type (for `def` params/return and `struct` fields).
    """
    if not tid.is_valid():
        return (True, String(""), CandidateFailKind.other)
    solver.sync_erroneous_epoch(dm.arenas.decls.erroneous_epoch)
    var start_epoch = dm.arenas.decls.erroneous_epoch
    var use_verified_cache = not solver.eval_ctx.assumptions.has_assumptions()
    if use_verified_cache:
        var ct0 = pre_align_param(tid, dm.arenas.types)
        if ct0.is_valid() and ct0 in solver.verified_bounds_types:
            return (True, String(""), CandidateFailKind.other)
    var walk_has_uncacheable = False
    var work_t = List[TypeId]()
    var seen_t = Set[TypeId]()
    var verified_list = List[TypeId]()
    var work_p = List[ParamExprId]()
    var seen_p = Set[ParamExprId]()
    work_t.append(tid)
    while len(work_t) > 0 or len(work_p) > 0:
        while len(work_t) > 0:
            var cur = work_t.pop()
            if not cur.is_valid():
                walk_has_uncacheable = True
                continue
            var ct = pre_align_param(cur, dm.arenas.types)
            if (
                not ct.is_valid()
                or Int(ct.raw) >= Int(dm.arenas.types.count())
                or dm.arenas.types.is_error_type(ct)
            ):
                walk_has_uncacheable = True
                continue
            if ct in seen_t or (
                use_verified_cache and ct in solver.verified_bounds_types
            ):
                continue
            seen_t.add(ct)
            if use_verified_cache:
                verified_list.append(ct)
            match dm.arenas.types.get(ct).kind:
                case .struct_type(sd, pspan):
                    var sd_c = sd
                    var pspan_c = pspan
                    var sd_u = unwrap_import_decl_fast(dm, sd_c)
                    if (
                        not dm.arenas.decls.is_valid_id(sd_c)
                        or dm.arenas.decls.get_entry(sd_c).is_erroneous
                        or not dm.arenas.decls.is_valid_id(sd_u)
                        or dm.arenas.decls.get_entry(sd_u).is_erroneous
                        or (
                            not pspan_c.is_empty()
                            and not dm.arenas.decls.has_signature(sd_u)
                        )
                    ):
                        walk_has_uncacheable = True
                    if not pspan_c.is_empty():
                        var sb = check_struct_param_trait_bounds_kind(
                            sd_c,
                            pspan_c,
                            solver,
                            dm,
                            diag,
                            call_span,
                            enc_decl=enc_decl,
                            enc_type=enc_type,
                        )
                        if not sb[0]:
                            return sb^
                        solver.sync_erroneous_epoch(
                            dm.arenas.decls.erroneous_epoch
                        )
                        if dm.arenas.decls.erroneous_epoch != start_epoch:
                            walk_has_uncacheable = True
                        var pv = dm.arenas.types.param_slice_view(pspan_c)
                        for pi in range(len(pv)):
                            if pv[pi].is_valid():
                                work_p.append(pv[pi])
                            else:
                                walk_has_uncacheable = True
                case .ref_type(inner, oid, _):
                    if not _origin_is_concrete_ground_for_bounds_cache(
                        dm.arenas.origins, oid
                    ):
                        walk_has_uncacheable = True
                    if inner.is_valid():
                        work_t.append(inner)
                    else:
                        walk_has_uncacheable = True
                case .pointer_type(inner, _, _):
                    if inner.is_valid():
                        work_t.append(inner)
                    else:
                        walk_has_uncacheable = True
                case .meta_type(inner):
                    walk_has_uncacheable = True
                    work_t.append(inner)
                case .tuple_type(tspan):
                    var tv = dm.arenas.types.type_slice_view(tspan)
                    for ti in range(len(tv)):
                        if tv[ti].is_valid():
                            work_t.append(tv[ti])
                        else:
                            walk_has_uncacheable = True
                case .simd_type(dt_e, sz_e):
                    if dt_e.is_valid():
                        work_p.append(dt_e)
                    else:
                        walk_has_uncacheable = True
                    if sz_e.is_valid():
                        work_p.append(sz_e)
                    else:
                        walk_has_uncacheable = True
                case .fn_type(p_sp, a_sp, ret_t, meta_id):
                    walk_has_uncacheable = True
                    var pv_fn = _snapshot_fn_params(dm.arenas.types, p_sp)
                    for pfi in range(len(pv_fn)):
                        work_t.append(pv_fn[pfi].type_id)
                    var av = _snapshot_fn_params(dm.arenas.types, a_sp)
                    for ai in range(len(av)):
                        work_t.append(av[ai].type_id)
                    work_t.append(ret_t)
                    if Int(meta_id) < len(dm.arenas.types._fn_metadata_pool):
                        var err_t = dm.arenas.types.fn_metadata(
                            meta_id
                        ).error_type
                        if err_t.is_valid():
                            work_t.append(err_t)
                case .origin_type(m):
                    if case .parametric(_) = m:
                        walk_has_uncacheable = True
                case (
                    .dtype_type()
                    | .string_type()
                    | .none_type()
                    | .never_type()
                    | .target_type()
                    | .build_info_type()
                    | .mlir_index_type()
                    | .mlir_int_type(_, _)
                    | .pop_int_literal_type()
                    | .pop_float_literal_type()
                    | .mlir_opaque_type(_)
                    | .module_type(_)
                    | .origin_set_type()
                ):
                    pass
                case _:
                    walk_has_uncacheable = True
        while len(work_p) > 0:
            var pe = work_p.pop()
            if not pe.is_valid() or Int(pe.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                walk_has_uncacheable = True
                continue
            if pe in seen_p:
                continue
            seen_p.add(pe)
            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                case .upcast(iu, _) | .downcast(iu, _):
                    walk_has_uncacheable = True
                    work_p.append(iu)
                case .value(.type_val(it)) | .value(.singleton_val(it)):
                    if it.is_valid():
                        work_t.append(it)
                    else:
                        walk_has_uncacheable = True
                case .type_param(it, kt):
                    if kt.is_valid():
                        var ktc = pre_align_param(kt, dm.arenas.types)
                        if not ktc.is_valid() or Int(ktc.raw) >= Int(
                            dm.arenas.types.count()
                        ):
                            walk_has_uncacheable = True
                        else:
                            if case .type_type() = dm.arenas.types.get(
                                ktc
                            ).kind:
                                pass
                            else:
                                walk_has_uncacheable = True
                    if it.is_valid():
                        work_t.append(it)
                    else:
                        walk_has_uncacheable = True
                case .value(.param_list_val(et, pl_sp)):
                    if et.is_valid():
                        var etc = pre_align_param(et, dm.arenas.types)
                        if not etc.is_valid() or Int(etc.raw) >= Int(
                            dm.arenas.types.count()
                        ):
                            walk_has_uncacheable = True
                        else:
                            if case .type_type() = dm.arenas.types.get(
                                etc
                            ).kind:
                                pass
                            elif not _is_concrete_scalar_type_for_bounds_cache(
                                dm, etc
                            ):
                                walk_has_uncacheable = True
                    var pls = dm.arenas.param_exprs._snapshot_args(pl_sp)
                    for pli in range(len(pls)):
                        if pls[pli].is_valid():
                            work_p.append(pls[pli])
                        else:
                            walk_has_uncacheable = True
                case .param_list_concat(pl_sp, _):
                    walk_has_uncacheable = True
                    var pls = dm.arenas.param_exprs._snapshot_args(pl_sp)
                    for pli in range(len(pls)):
                        work_p.append(pls[pli])
                case .value(.int_val(_, tv)) | .value(
                    .bigint_val(_, _, tv)
                ) | .value(.float_val(_, tv)):
                    if not _is_concrete_scalar_type_for_bounds_cache(dm, tv):
                        walk_has_uncacheable = True
                case .value(.simd_val(sspan, tv)):
                    if not _is_concrete_scalar_type_for_bounds_cache(dm, tv):
                        walk_has_uncacheable = True
                    else:
                        var svs = dm.arenas.param_exprs._snapshot_args(sspan)
                        for svi in range(len(svs)):
                            if not _is_concrete_scalar_pe_for_bounds_cache(
                                dm, svs[svi]
                            ):
                                walk_has_uncacheable = True
                                break
                case (
                    .value(.bool_val(_))
                    | .value(.dtype_val(_))
                    | .value(.string_val(_))
                    | .value(.none_val())
                    | .value(.target_val(_))
                    | .value(.build_info_val(_))
                ):
                    pass
                case _:
                    walk_has_uncacheable = True
    if (
        use_verified_cache
        and not walk_has_uncacheable
        and not solver.eval_ctx.assumptions.has_assumptions()
        and dm.arenas.decls.erroneous_epoch == start_epoch
    ):
        solver.sync_erroneous_epoch(dm.arenas.decls.erroneous_epoch)
        for vi in range(len(verified_list)):
            var vt = verified_list[vi]
            if not _is_symbolic_type_for_bound_cached(dm, vt, solver):
                solver.verified_bounds_types.add(vt)
    return (True, String(""), CandidateFailKind.other)


def check_struct_param_trait_bounds_kind(
    sd_raw: DeclId,
    pspan: SliceSpan,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    enc_decl: DeclId = DeclId.INVALID,
    enc_type: DeclId = DeclId.INVALID,
) -> Tuple[Bool, String, CandidateFailKind]:
    """Verifies struct type parameter trait bounds (`OnlySpecial[Plain]`) via
    `check_trait_conformance_sema` and returns structured `CandidateFailKind`.
    """
    if pspan.is_empty():
        return (True, String(""), CandidateFailKind.other)
    var sd = unwrap_import_decl_fast(dm, sd_raw)
    if not dm.arenas.decls.is_valid_id(sd) or not dm.arenas.decls.has_signature(
        sd
    ):
        return (True, String(""), CandidateFailKind.other)
    var spspan = dm.arenas.decls.get_param_specs(sd)
    if spspan.is_empty():
        var stid = pre_align_param(
            dm.arenas.decls.get_signature(sd).type_id, dm.arenas.types
        )
        if stid.is_valid() and Int(stid.raw) < Int(dm.arenas.types.count()):
            if case .type_signature(ps) = dm.arenas.types.get(stid).kind:
                spspan = ps
    if spspan.is_empty():
        return (True, String(""), CandidateFailKind.other)
    var spv = dm.arenas.types.fn_param_slice_view(spspan)
    var pv = dm.arenas.types.param_slice_view(pspan)
    var n_infer_only = 0
    for i in range(len(spv)):
        if spv[i].passing == PassingKind.infer_only:
            n_infer_only += 1
    var skip_infer_only = False
    if n_infer_only > 0 and len(pv) <= len(spv) - n_infer_only:
        var first_arg_is_val = len(pv) > 0 and _is_non_type_concrete_pval_pe(
            dm, pv[0]
        )
        var first_spec_is_infer_val = spv[
            0
        ].passing == PassingKind.infer_only and not _is_value_param_check_exempt_type(
            dm, spv[0].type_id
        )
        if first_spec_is_infer_val and not first_arg_is_val:
            skip_infer_only = True
    var s_pspecs = List[M3FnParamSpec](capacity=len(spv))
    for i in range(len(spv)):
        if skip_infer_only and spv[i].passing == PassingKind.infer_only:
            continue
        s_pspecs.append(
            M3FnParamSpec(
                spv[i], ParamPassingMode.from_passing_kind(spv[i].passing)
            )
        )
    var p_list = List[ParamExprId](capacity=len(pv))
    for i in range(len(pv)):
        p_list.append(pv[i])
    var empty_et = List[TypeId]()
    return check_param_slot_bounds_and_types_kind(
        ImmSpan(s_pspecs),
        ImmSpan(p_list),
        ImmSpan(empty_et),
        solver,
        dm,
        diag,
        call_span,
        check_inferred_val_params=True,
        enc_decl=enc_decl,
        enc_type=enc_type,
        target_decl=sd if not skip_infer_only else DeclId.INVALID,
    )


def check_struct_param_trait_bounds_sema(
    sd_raw: DeclId,
    pspan: SliceSpan,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    enc_decl: DeclId = DeclId.INVALID,
    enc_type: DeclId = DeclId.INVALID,
) -> Tuple[Bool, String]:
    """Verifies struct type parameter trait bounds (`OnlySpecial[Plain]`) via
    `check_trait_conformance_sema`."""
    var r = check_struct_param_trait_bounds_kind(
        sd_raw,
        pspan,
        solver,
        dm,
        diag,
        call_span,
        enc_decl=enc_decl,
        enc_type=enc_type,
    )
    return (r[0], r[1])


def _ov_match_arg_against_generator_type(
    actual_tid: TypeId,
    exp_gen_tid: TypeId,
    mut outer_slots: List[ParamInfSlot],
    outer_env: ParamMatcherEnv,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    allow_implicit: Bool,
) -> Optional[ParamMatcherResult]:
    """Matches an argument against a partial member alias `TypeKind.generator_type`
    parameter annotation (e.g. `def take(x: Outer2[Int].M)`), allocating local
    generator slots, matching against the generator body, and validating all bound
    generator parameter bounds."""
    var exp_c = pre_align_param(exp_gen_tid, dm.arenas.types)
    if not exp_c.is_valid() or Int(exp_c.raw) >= Int(dm.arenas.types.count()):
        return None
    var exp_kind = dm.arenas.types.get(exp_c).kind
    if case .generator_type(gp_span, body_tid, _) = exp_kind:
        var gp_span_c = gp_span
        var body_c = pre_align_param(body_tid, dm.arenas.types)
        if not body_c.is_valid() or Int(body_c.raw) >= Int(
            dm.arenas.types.count()
        ):
            return None
        if case .meta_type(inner_b) = dm.arenas.types.get(body_c).kind:
            body_c = pre_align_param(inner_b, dm.arenas.types)
            if not body_c.is_valid() or Int(body_c.raw) >= Int(
                dm.arenas.types.count()
            ):
                return None
        match dm.arenas.types.get(body_c).kind:
            case (
                .fn_type(_, _, _, _)
                | .trait_type(_)
                | .trait_intersection(_)
                | .some_trait(_)
            ):
                return None
            case _:
                pass
        var gp_v = dm.arenas.types.fn_param_slice_view(gp_span_c)
        var n_gen = len(gp_v)
        var n_out = len(outer_slots)
        var gen_pspecs = List[M3FnParamSpec](capacity=n_gen)
        var comb_slots = List[ParamInfSlot](capacity=n_gen + n_out)
        var comb_env = ParamMatcherEnv()
        for gi in range(n_gen):
            var gspec = M3FnParamSpec(
                gp_v[gi],
                ParamPassingMode.from_passing_kind(gp_v[gi].passing),
            )
            gen_pspecs.append(gspec)
            comb_slots.append(ParamInfSlot.empty(gspec))
            comb_env.slot_param_exprs[
                UInt32(gi)
            ] = dm.arenas.param_exprs.intern(
                ParamExprNode.param_index_ref(0, UInt16(gi), gp_v[gi].type_id)
            )
        for oi in range(n_out):
            comb_slots.append(outer_slots[oi].copy())
            if case .some(opd) = outer_env.implicit_param_decls.find(
                UInt32(oi)
            ):
                comb_env.implicit_param_decls[UInt32(n_gen + oi)] = opd
            if case .some(ope) = outer_env.slot_param_exprs.find(UInt32(oi)):
                comb_env.slot_param_exprs[UInt32(n_gen + oi)] = ope
        var mres = matcher.match_types_with_slots(
            actual_tid,
            body_c,
            comb_slots,
            comb_env,
            hook,
            solver,
            dm,
            diag,
            call_span,
            allow_implicit=allow_implicit,
            is_speculative=True,
        )
        if case .unified() = mres.outcome:
            if n_gen > 0:
                var gen_res_pes = List[ParamExprId](capacity=n_gen)
                var gen_exp_ts = List[TypeId](capacity=n_gen)
                var any_gen_bound = False
                for gi in range(n_gen):
                    if (
                        comb_slots[gi].state != ParamSlotState.unbound
                        and comb_slots[gi].value
                    ):
                        var gpv = comb_slots[gi].value.value()
                        var gpe = dm.arenas.param_exprs.intern(
                            ParamExprNode.value(gpv)
                        )
                        gen_res_pes.append(gpe)
                        any_gen_bound = True
                    else:
                        gen_res_pes.append(ParamExprId.INVALID)
                    gen_exp_ts.append(TypeId.INVALID)
                if any_gen_bound:
                    var gb_chk = check_param_slot_bounds_and_types(
                        ImmSpan(gen_pspecs),
                        ImmSpan(gen_res_pes),
                        ImmSpan(gen_exp_ts),
                        solver,
                        dm,
                        diag,
                        call_span,
                    )
                    if not gb_chk[0]:
                        return ParamMatcherResult(
                            UnifyOutcome.failed(), 0, 0, 0, False
                        )
            for oi in range(n_out):
                outer_slots[oi] = comb_slots[n_gen + oi].copy()
        return mres^
    return None


def _verify_arg_conv_step_body_asserts(
    step: ArgConvStep,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Bool:
    """Verifies non-SFINAE body `comptime assert`s directly from a recorded `ArgConvStep`
    without replaying full overload resolution (zero-replay `CandidateMatchPlan`).
    """
    if step.selected_ctor.is_valid():
        if not step.ctor_is_mojoc:
            return True
        var assert_err = check_mojoc_fn_comptime_asserts(
            step.selected_ctor,
            step.ctor_struct_decl,
            step.ctor_struct_pspan,
            step.ctor_resolved_params,
            dm,
            diag,
            solver.eval_ctx,
            call_span,
            solver.defines,
            solver.target,
        )
        if not assert_err:
            return True
        if is_nonmaterializable_literal_type(dm, step.src_cv.type_id):
            var nm_t = resolve_nonmaterializable_target_sema(
                solver, dm, diag, step.src_cv.type_id, call_span
            )
            if nm_t.is_valid() and nm_t != step.src_cv.type_id:
                var nm_cv = CValue(
                    nm_t,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    False,
                    None,
                )
                var tok_nm = solver.begin_trial(diag)
                var nm_r = resolve_implicit_conversion(
                    nm_cv,
                    step.dst_tid,
                    solver,
                    dm,
                    diag,
                    call_span,
                    is_speculative=True,
                    allow_implicit_chaining=False,
                    check_body_asserts=True,
                    allow_nested_imp=False,
                )
                solver.rollback_trial(tok_nm, diag)
                return nm_r[0]
        return False

    # Step did not resolve a specific constructor upfront (e.g. non-ctor coercion);
    # verify via single speculative implicit conversion check.
    var tok_fb = solver.begin_trial(diag)
    var fb_r = resolve_implicit_conversion(
        step.src_cv,
        step.dst_tid,
        solver,
        dm,
        diag,
        call_span,
        is_speculative=True,
        allow_implicit_chaining=False,
        check_body_asserts=True,
        allow_nested_imp=False,
    )
    solver.rollback_trial(tok_fb, diag)
    if fb_r[0]:
        return True
    if is_nonmaterializable_literal_type(dm, step.src_cv.type_id):
        var nm_t2 = resolve_nonmaterializable_target_sema(
            solver, dm, diag, step.src_cv.type_id, call_span
        )
        if nm_t2.is_valid() and nm_t2 != step.src_cv.type_id:
            var nm_cv2 = CValue(
                nm_t2,
                OriginId.INVALID,
                ValueCategory.rvalue,
                False,
                None,
            )
            var tok_nm2 = solver.begin_trial(diag)
            var nm_r2 = resolve_implicit_conversion(
                nm_cv2,
                step.dst_tid,
                solver,
                dm,
                diag,
                call_span,
                is_speculative=True,
                allow_implicit_chaining=False,
                check_body_asserts=True,
                allow_nested_imp=False,
            )
            solver.rollback_trial(tok_nm2, diag)
            return nm_r2[0]
    return False


def _capture_trial_plan_onto_eval(
    mut ev: CandidateEval,
    tok: SolverTrialToken,
    call_scope: ScopeId,
    call_span: FileSpan,
    solver: SolverContext,
):
    """Snapshots deferred obligations and synthesized implicit params produced
    during a candidate trial into `ev.plan` immediately BEFORE `rollback_trial`.
    """
    if not ev.metrics.is_viable():
        return
    var seen_cids = Set[ConstraintId]()
    for oi in range(
        tok.def_cp.constraints_len, len(solver.deferred_ctx.obligations)
    ):
        var ob = solver.deferred_ctx.obligations[oi]
        if ev.plan.is_mojoc and not ob.decl_context.is_valid():
            # `param_inf` defers unlowered `.mojoc` synthetic `where` constraints
            # (e.g. `Span.__init__` `_mlir_origin["element"]` Self-identity checks)
            # when `can_declare_implicit` is active in generic callers; mirror
            # `_check_where_constraints_speculative`'s `mojoc_bytecode` parity.
            continue
        if not ob.decl_context.is_valid():
            ob.decl_context = ev.decl
        if ob.cid not in seen_cids:
            seen_cids.add(ob.cid)
            ev.plan.deferred_obligations.append(ob)
    for di in range(len(ev.deferred_constraints)):
        var dcid = ev.deferred_constraints[di]
        if dcid not in seen_cids:
            seen_cids.add(dcid)
            ev.plan.deferred_obligations.append(
                DeferredObligation(dcid, call_span, call_scope, ev.decl)
            )
    for ii in range(
        tok.def_cp.implicit_decls_len,
        len(solver.deferred_ctx.implicit_manager.implicit_param_decls),
    ):
        ev.plan.implicit_param_decls.append(
            solver.deferred_ctx.implicit_manager.implicit_param_decls[ii]
        )
    for si in range(
        tok.def_cp.implicit_specs_len,
        len(solver.deferred_ctx.implicit_manager.implicit_param_specs),
    ):
        ev.plan.implicit_param_specs.append(
            solver.deferred_ctx.implicit_manager.implicit_param_specs[si].copy()
        )


def _try_speculative_implicit_conv(
    src_cv: CValue,
    target_t: TypeId,
    match_against_t: TypeId,
    verify_match_after: Bool,
    commit_before_match: Bool,
    mut active_slots: List[ParamInfSlot],
    active_env: ParamMatcherEnv,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Optional[Tuple[TypeId, ArgConvStep]]:
    """Speculatively tries single-step `@implicit` conversion `src_cv -> target_t`,
    optionally matching the converted result type against `match_against_t`, and
    returning the converted type + recorded `ArgConvStep` plan."""
    var tok = solver.begin_trial(diag)
    var r = _resolve_implicit_conversion_planned(
        src_cv,
        target_t,
        solver,
        dm,
        diag,
        call_span,
        is_speculative=True,
        allow_implicit_chaining=False,
        check_body_asserts=False,
        allow_nested_imp=False,
    )
    if not r[0]:
        solver.rollback_trial(tok, diag)
        return None
    if commit_before_match:
        solver.commit_trial(tok, diag)
    var res_t = resolve_type_projection_sema(
        r[1].type_id, solver, dm, diag, call_span
    )
    if verify_match_after:
        var m = matcher.match_types_with_slots(
            res_t,
            match_against_t,
            active_slots,
            active_env,
            hook,
            solver,
            dm,
            diag,
            call_span,
            allow_implicit=False,
            is_speculative=True,
        )
        match m.outcome:
            case .failed() | .poisoned(_):
                if not commit_before_match:
                    solver.rollback_trial(tok, diag)
                return None
            case _:
                pass
    if not commit_before_match:
        solver.commit_trial(tok, diag)
    return (res_t, r[3].copy())


@inline(.never)
def _try_match_nonmaterializable_lit_fallback(
    a_tid: TypeId,
    exp_t: TypeId,
    match_src_cv: CValue,
    mres_num_imp: UInt32,
    allow_imp: Bool,
    imp_check_idx: Int,
    mut matched_ok: Bool,
    mut poison_diag: DiagId,
    mut add_imp: UInt32,
    mut active_slots: List[ParamInfSlot],
    active_env: ParamMatcherEnv,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut cand_imp_checks: List[ArgConvStep],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Nonmaterializable literal materialization fallback (e.g. `IntLiteral`/`FloatLiteral`).
    """
    var prev_matched_ok = matched_ok
    var mat_bound_ok = False
    var mat_lit_t = resolve_type_projection_sema(
        resolve_nonmaterializable_target_sema(
            solver, dm, diag, a_tid, call_span
        ),
        solver,
        dm,
        diag,
        call_span,
    )
    var is_flit = _is_float_literal_type_ov(dm, a_tid)
    if (
        not mat_lit_t.is_valid()
        or mat_lit_t == a_tid
        or mat_lit_t == dm.arenas.types.type_type()
    ) and is_flit:
        mat_lit_t = _make_f64_simd_type(dm)
    if mat_lit_t.is_valid() and mat_lit_t != a_tid:
        var mres_lit = matcher.match_types_with_slots(
            mat_lit_t,
            exp_t,
            active_slots,
            active_env,
            hook,
            solver,
            dm,
            diag,
            call_span,
            allow_implicit=False,
            is_speculative=True,
        )
        if case .unified() = mres_lit.outcome:
            mat_bound_ok = True
            add_imp += 1
    if not mat_bound_ok and is_flit:
        var mres_f64 = matcher.match_types_with_slots(
            _make_f64_simd_type(dm),
            exp_t,
            active_slots,
            active_env,
            hook,
            solver,
            dm,
            diag,
            call_span,
            allow_implicit=False,
            is_speculative=True,
        )
        if case .unified() = mres_f64.outcome:
            mat_bound_ok = True
            add_imp += 1
    if (
        not mat_bound_ok
        and not prev_matched_ok
        and allow_imp
        and mat_lit_t.is_valid()
        and mat_lit_t != a_tid
    ):
        var mres_lit_imp = matcher.match_types_with_slots(
            mat_lit_t,
            exp_t,
            active_slots,
            active_env,
            hook,
            solver,
            dm,
            diag,
            call_span,
            allow_implicit=True,
            is_speculative=True,
        )
        if case .unified() = mres_lit_imp.outcome:
            mat_bound_ok = True
            add_imp += 1
            if mres_lit_imp.num_implicit_conversions > 0:
                var lit_step = hook.take_last_step()
                var rec_lit_step = lit_step.take() if lit_step else ArgConvStep(
                    CValue(
                        mat_lit_t,
                        OriginId.INVALID,
                        ValueCategory.rvalue,
                        False,
                        None,
                    ),
                    exp_t,
                )
                add_imp += _record_or_update_imp_check(
                    cand_imp_checks,
                    imp_check_idx,
                    rec_lit_step^,
                    mres_lit_imp.num_implicit_conversions,
                )
    if mat_bound_ok:
        matched_ok = True
        poison_diag = DiagId.INVALID
    elif prev_matched_ok and mres_num_imp > 0:
        add_imp += _record_matched_imp_check(
            exp_t,
            match_src_cv,
            mres_num_imp,
            imp_check_idx,
            cand_imp_checks,
            dm,
            hook.take_last_step(),
        )


@inline(.never)
def _match_fn_cand_against_target_fn(
    a_fn_cand: TypeId,
    target_fn: TypeId,
    mut add_pbind: UInt32,
    mut active_slots: List[ParamInfSlot],
    active_env: ParamMatcherEnv,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Bool:
    """Checks fn-arity and matches `a_fn_cand` against `target_fn` with structural fallback.
    """
    if case .some(a_unp) = _unpack_fn_or_generator_sig(
        dm.arenas.types, a_fn_cand
    ):
        if case .some(e_unp) = _unpack_fn_or_generator_sig(
            dm.arenas.types, target_fn
        ):
            var a_ac = dm.arenas.types.fn_param_slice_view(a_unp[1])
            var e_ac = dm.arenas.types.fn_param_slice_view(e_unp[1])
            if len(a_ac) != len(e_ac):
                return False
            var m_res = matcher.match_types_with_slots(
                a_fn_cand,
                target_fn,
                active_slots,
                active_env,
                hook,
                solver,
                dm,
                diag,
                call_span,
                allow_implicit=False,
                is_speculative=True,
            )
            if case .unified() = m_res.outcome:
                add_pbind += m_res.num_param_bindings
            elif not fn_types_structurally_compatible(
                a_fn_cand, target_fn, solver, dm, diag, call_span
            ):
                return False
    return True


@inline(.never)
def _match_fn_arg_against_closure_or_slot(
    a_tid: TypeId,
    a_oc: TypeId,
    e_oc: TypeId,
    needs_struct_inf: Bool,
    n_s: Int,
    is_revalidation: Bool,
    mut add_pbind: UInt32,
    mut active_slots: List[ParamInfSlot],
    active_env: ParamMatcherEnv,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Optional[Bool]:
    """Matches a function argument against a closure trait or fn-typed/type-typed parameter slot.
    Returns `Some(True)` / `Some(False)` when decisive, or `None` to fall through.
    """
    var a_fn_cand = _extract_fn_cand_for_closure_match(
        a_oc, solver, dm, diag, call_span
    )
    if not _unpack_fn_or_generator_sig(dm.arenas.types, a_fn_cand):
        return None
    var etr = TraitRefId.INVALID
    var fn_slot_idx = -1
    match dm.arenas.types.get(e_oc).kind:
        case .trait_type(tr):
            etr = tr
        case .some_trait(it) | .generator_type(_, it, _):
            var itc = pre_align_param(it, dm.arenas.types)
            if itc.is_valid() and Int(itc.raw) < Int(dm.arenas.types.count()):
                if case .trait_type(tr2) = dm.arenas.types.get(itc).kind:
                    etr = tr2
        case .param_decl_type(epd_fn):
            if not is_revalidation:
                fn_slot_idx = _find_slot_idx_in_active_env(
                    epd_fn,
                    active_slots,
                    active_env,
                    dm,
                    match_by_name=True,
                )
        case .param_index_type(_, epi_fn):
            if not is_revalidation:
                var cand_si = (n_s if needs_struct_inf else 0) + Int(epi_fn)
                if cand_si < len(active_slots):
                    fn_slot_idx = cand_si
        case _:
            pass
    if fn_slot_idx >= 0:
        var sl_t = pre_align_param(
            active_slots[fn_slot_idx].spec.base.type_id, dm.arenas.types
        )
        var sl_ok = False
        var sl_fn_target = TypeId.INVALID
        if sl_t.is_valid() and Int(sl_t.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(sl_t).kind:
                case .trait_type(str_tr):
                    etr = str_tr
                case .some_trait(sit) | .generator_type(_, sit, _):
                    var sitc = pre_align_param(sit, dm.arenas.types)
                    if sitc.is_valid() and Int(sitc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(sitc).kind:
                            case .trait_type(str_tr2):
                                etr = str_tr2
                            case .fn_type(_, _, _, _):
                                sl_fn_target = sitc
                            case _:
                                pass
                case .fn_type(_, _, _, _):
                    sl_fn_target = sl_t
                case .type_type():
                    sl_ok = True
                case _:
                    pass
        if sl_fn_target.is_valid():
            if _match_fn_cand_against_target_fn(
                a_fn_cand,
                sl_fn_target,
                add_pbind,
                active_slots,
                active_env,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
            ):
                sl_ok = True
        if (
            etr.is_valid()
            and Int(etr.raw) < Int(dm.arenas.traits.count())
            and dm.arenas.traits.get(etr).is_closure_trait
        ):
            var closure_sig_ok_s = True
            if case .some(e_ct_fn_s) = _unwrap_closure_trait_fn_type(dm, sl_t):
                closure_sig_ok_s = _match_fn_cand_against_target_fn(
                    a_fn_cand,
                    e_ct_fn_s,
                    add_pbind,
                    active_slots,
                    active_env,
                    matcher,
                    hook,
                    solver,
                    dm,
                    diag,
                    call_span,
                )
            if closure_sig_ok_s:
                sl_ok = True
        if sl_ok:
            if active_slots[fn_slot_idx].state == ParamSlotState.unbound:
                active_slots[fn_slot_idx].value = PValue.type_val(a_tid)
                active_slots[fn_slot_idx].state = ParamSlotState.bound_inferred
            return Optional[Bool](True)
        elif sl_fn_target.is_valid() or (
            etr.is_valid()
            and Int(etr.raw) < Int(dm.arenas.traits.count())
            and dm.arenas.traits.get(etr).is_closure_trait
        ):
            return Optional[Bool](False)
    elif (
        etr.is_valid()
        and Int(etr.raw) < Int(dm.arenas.traits.count())
        and dm.arenas.traits.get(etr).is_closure_trait
    ):
        var closure_sig_ok = True
        if case .some(e_ct_fn) = _unwrap_closure_trait_fn_type(dm, e_oc):
            closure_sig_ok = _match_fn_cand_against_target_fn(
                a_fn_cand,
                e_ct_fn,
                add_pbind,
                active_slots,
                active_env,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
            )
        return Optional[Bool](closure_sig_ok)
    return None


@inline(.never)
def _try_single_step_implicit_conv_fallback(
    a_cv: CValue,
    a_tid: TypeId,
    exp_t: TypeId,
    e_oc: TypeId,
    e_oc_ok: Bool,
    is_nm_lit: Bool,
    needs_struct_inf: Bool,
    n_s: Int,
    is_revalidation: Bool,
    imp_check_idx: Int,
    mut add_imp: UInt32,
    mut active_slots: List[ParamInfSlot],
    active_env: ParamMatcherEnv,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut cand_imp_checks: List[ArgConvStep],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Bool:
    """Single-step `@implicit` conversion fallback (direct, bare-struct, materialized literal).
    """
    var a_norm = a_cv.copy()
    a_norm.type_id = a_tid
    var imp_exp_t = exp_t
    if not is_revalidation and e_oc_ok:
        var b_slot = -1
        match dm.arenas.types.get(e_oc).kind:
            case .param_decl_type(epd_b):
                b_slot = _find_slot_idx_in_active_env(
                    epd_b,
                    active_slots,
                    active_env,
                    dm,
                    match_by_name=True,
                )
            case .param_index_type(_, epi_b):
                var cand_sb = (n_s if needs_struct_inf else 0) + Int(epi_b)
                if cand_sb < len(active_slots):
                    b_slot = cand_sb
            case _:
                pass
        if b_slot >= 0 and active_slots[b_slot].state != ParamSlotState.unbound:
            if case .some(.type_val(bt)) = active_slots[b_slot].value:
                imp_exp_t = bt
    if case .some(imp_r1) = _try_speculative_implicit_conv(
        a_norm,
        imp_exp_t,
        exp_t,
        verify_match_after=(
            not is_revalidation and has_free_param_ref_in_type(dm, exp_t)
        ),
        commit_before_match=False,
        active_slots=active_slots,
        active_env=active_env,
        matcher=matcher,
        hook=hook,
        solver=solver,
        dm=dm,
        diag=diag,
        call_span=call_span,
    ):
        add_imp += _record_or_update_imp_check(
            cand_imp_checks, imp_check_idx, imp_r1[1].copy(), UInt32(2)
        )
        return True

    if (
        _ov_check_fn_opt_or_variant_target(a_tid, exp_t, solver, dm)
        != TriBool.no
        and not _ov_is_incompatible_typelist_trait_conv(
            a_tid, exp_t, solver, dm, diag, call_span
        )
        and e_oc_ok
    ):
        if case .struct_type(exp_sd, exp_ps) = dm.arenas.types.get(e_oc).kind:
            if not exp_ps.is_empty() and (
                has_free_param_ref_in_type(dm, exp_t)
                or has_symbolic_or_hole_in_pspan(dm, exp_ps)
            ):
                var bare_exp = dm.arenas.types.intern(
                    TypeKind.struct_type(exp_sd, SliceSpan.EMPTY)
                )
                if case .some(bre_r) = _try_speculative_implicit_conv(
                    a_norm,
                    bare_exp,
                    exp_t,
                    verify_match_after=True,
                    commit_before_match=True,
                    active_slots=active_slots,
                    active_env=active_env,
                    matcher=matcher,
                    hook=hook,
                    solver=solver,
                    dm=dm,
                    diag=diag,
                    call_span=call_span,
                ):
                    add_imp += _record_or_update_imp_check(
                        cand_imp_checks,
                        imp_check_idx,
                        bre_r[1].copy(),
                        UInt32(2),
                    )
                    return True

    if is_nm_lit:
        var nm_t = resolve_nonmaterializable_target_sema(
            solver, dm, diag, a_tid, call_span
        )
        if nm_t.is_valid():
            var nm_cv = CValue(
                nm_t, OriginId.INVALID, ValueCategory.rvalue, False, None
            )
            if case .some(nm_r) = _try_speculative_implicit_conv(
                nm_cv,
                exp_t,
                exp_t,
                verify_match_after=False,
                commit_before_match=False,
                active_slots=active_slots,
                active_env=active_env,
                matcher=matcher,
                hook=hook,
                solver=solver,
                dm=dm,
                diag=diag,
                call_span=call_span,
            ):
                add_imp += _record_or_update_imp_check(
                    cand_imp_checks, imp_check_idx, nm_r[1].copy(), UInt32(2)
                )
                return True
    return False


@inline(.never)
def _match_single_call_arg_fallbacks(
    a_cv: CValue,
    a_tid: TypeId,
    exp_t: TypeId,
    is_nm_lit: Bool,
    is_inc: Bool,
    poison_diag: DiagId,
    mut add_imp: UInt32,
    add_conv: UInt32,
    mut add_pbind: UInt32,
    mut active_slots: List[ParamInfSlot],
    active_env: ParamMatcherEnv,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    struct_decl: DeclId,
    needs_struct_inf: Bool,
    n_s: Int,
    allow_imp: Bool,
    allow_nested_imp: Bool,
    has_unbound_default_fn_slot: Bool,
    is_revalidation: Bool,
    imp_check_idx: Int,
    mut cand_imp_checks: List[ArgConvStep],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[Bool, Bool, Bool, UInt32, UInt32, UInt32, DiagId]:
    """Post-unification fallback cascade for `_match_single_call_arg`:
    fn structural compat, Origin/closure matching, symbolic deferral,
    default-fn-slot deferral, and single-step `@implicit` conversion."""
    if fn_types_structurally_compatible(
        a_tid, exp_t, solver, dm, diag, call_span
    ):
        return (
            True,
            is_inc,
            False,
            add_imp,
            add_conv,
            add_pbind,
            DiagId.INVALID,
        )
    if (
        not is_revalidation
        and needs_struct_inf
        and dm.arenas.decls.is_valid_id(struct_decl)
        and n_s > 0
        and len(active_slots) > 0
    ):
        var sub_fn_pes = List[ParamExprId](capacity=n_s)
        var sub_fn_any = False
        var ell_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.value(PValue.ellipsis_val())
        )
        for sfi in range(n_s):
            if (
                sfi < len(active_slots)
                and active_slots[sfi].state != ParamSlotState.unbound
            ):
                if case .some(sfv) = active_slots[sfi].value:
                    sub_fn_pes.append(
                        safe_intern_pvalue(dm, diag, sfv, call_span)
                    )
                    sub_fn_any = True
                    continue
            sub_fn_pes.append(ell_pe)
        if sub_fn_any:
            var sf_st = dm.arenas.types.intern(
                TypeKind.struct_type(
                    struct_decl,
                    dm.arenas.types.intern_param_slice(ImmSpan(sub_fn_pes)),
                )
            )
            var sf_exp = resolve_type_projection_sema(
                subst_mojoc_base_type_params(exp_t, sf_st, dm),
                solver,
                dm,
                diag,
                call_span,
            )
            if fn_types_structurally_compatible(
                a_tid, sf_exp, solver, dm, diag, call_span
            ):
                return (
                    True,
                    is_inc,
                    False,
                    add_imp,
                    add_conv,
                    add_pbind,
                    DiagId.INVALID,
                )

    var a_oc = pre_align_param(a_tid, dm.arenas.types)
    var e_oc = pre_align_param(exp_t, dm.arenas.types)
    var a_oc_ok = a_oc.is_valid() and Int(a_oc.raw) < Int(
        dm.arenas.types.count()
    )
    var e_oc_ok = e_oc.is_valid() and Int(e_oc.raw) < Int(
        dm.arenas.types.count()
    )
    if a_oc_ok and e_oc_ok:
        var a_is_orig = False
        var e_is_orig = False
        if case .origin_type(_) = dm.arenas.types.get(a_oc).kind:
            a_is_orig = True
        if case .origin_type(_) = dm.arenas.types.get(e_oc).kind:
            e_is_orig = True
        if (a_is_orig and is_origin_struct_type(dm, e_oc)) or (
            e_is_orig and is_origin_struct_type(dm, a_oc)
        ):
            return (
                True,
                is_inc,
                False,
                add_imp,
                add_conv,
                add_pbind,
                DiagId.INVALID,
            )
        if case .some(cl_res) = _match_fn_arg_against_closure_or_slot(
            a_tid,
            a_oc,
            e_oc,
            needs_struct_inf,
            n_s,
            is_revalidation,
            add_pbind,
            active_slots,
            active_env,
            matcher,
            hook,
            solver,
            dm,
            diag,
            call_span,
        ):
            return (
                cl_res,
                is_inc,
                False,
                add_imp,
                add_conv,
                add_pbind,
                DiagId.INVALID,
            )

    if case .some(sym_res) = _try_symbolic_head_deferral(
        a_oc,
        e_oc,
        active_slots,
        active_env,
        needs_struct_inf,
        n_s,
        add_imp,
        add_conv,
        add_pbind,
        solver,
        dm,
    ):
        return sym_res

    if (
        not is_revalidation
        and has_unbound_default_fn_slot
        and not is_nm_lit
        and e_oc_ok
    ):
        var defer_for_def = False
        match dm.arenas.types.get(e_oc).kind:
            case .type_projection(_, _, _):
                defer_for_def = True
            case .fn_type(_, _, _, _):
                defer_for_def = _unpack_fn_or_generator_sig(
                    dm.arenas.types, a_tid
                ).__bool__()
            case _:
                pass
        if defer_for_def:
            return (
                True,
                True,
                True,
                add_imp,
                add_conv,
                add_pbind,
                DiagId.INVALID,
            )

    if allow_imp and allow_nested_imp:
        if _try_single_step_implicit_conv_fallback(
            a_cv,
            a_tid,
            exp_t,
            e_oc,
            e_oc_ok,
            is_nm_lit,
            needs_struct_inf,
            n_s,
            is_revalidation,
            imp_check_idx,
            add_imp,
            active_slots,
            active_env,
            matcher,
            hook,
            cand_imp_checks,
            solver,
            dm,
            diag,
            call_span,
        ):
            return (
                True,
                is_inc,
                False,
                add_imp,
                add_conv,
                add_pbind,
                DiagId.INVALID,
            )

    return (False, is_inc, False, add_imp, add_conv, add_pbind, poison_diag)


@inline(.never)
def _match_single_call_arg(
    a_cv: CValue,
    a_tid: TypeId,
    exp_t: TypeId,
    mut active_slots: List[ParamInfSlot],
    active_env: ParamMatcherEnv,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    struct_decl: DeclId,
    needs_struct_inf: Bool,
    n_s: Int,
    allow_imp: Bool,
    allow_nested_imp: Bool,
    has_unbound_default_fn_slot: Bool,
    is_revalidation: Bool,
    imp_check_idx: Int,
    mut cand_imp_checks: List[ArgConvStep],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[Bool, Bool, Bool, UInt32, UInt32, UInt32, DiagId]:
    """Unified single-argument matcher shared by Pass-1 runtime arg matching,
    post-Stage-5 `_DeferredDefArg` revalidation, and `@fieldwise_init`.

    Returns `(matched_ok, is_inc, deferred_for_default, add_imp_cost,
              add_conv_cost, add_pbind, poison_diag)`.
    """
    var match_a_tid = a_tid
    var is_nm_lit = is_nonmaterializable_literal_type(dm, a_tid)
    if (
        not is_revalidation
        and is_nm_lit
        and _is_unbound_type_param_slot(exp_t, active_slots, active_env, dm)
    ):
        var mat_u = resolve_type_projection_sema(
            resolve_nonmaterializable_target_sema(
                solver, dm, diag, match_a_tid, call_span
            ),
            solver,
            dm,
            diag,
            call_span,
        )
        if (
            mat_u.is_valid()
            and mat_u != match_a_tid
            and mat_u != dm.arenas.types.type_type()
        ):
            match_a_tid = mat_u

    var add_imp: UInt32 = 0
    var add_conv: UInt32 = 0
    var add_pbind: UInt32 = 0
    var is_inc = False
    var matched_ok = True
    var mres: ParamMatcherResult
    var gen_opt: Optional[ParamMatcherResult] = None
    if not is_revalidation:
        gen_opt = _ov_match_arg_against_generator_type(
            match_a_tid,
            exp_t,
            active_slots,
            active_env,
            matcher,
            hook,
            solver,
            dm,
            diag,
            call_span,
            allow_implicit=allow_imp,
        )
    if case .some(gen_mr) = gen_opt:
        mres = gen_mr.copy()
    else:
        mres = matcher.match_types_with_slots(
            match_a_tid,
            exp_t,
            active_slots,
            active_env,
            hook,
            solver,
            dm,
            diag,
            call_span,
            allow_implicit=allow_imp,
            is_speculative=True,
            pre_substituted_bound_slots=True,
        )

    var poison_diag = DiagId.INVALID
    match mres.outcome:
        case .poisoned(pdid):
            matched_ok = False
            poison_diag = pdid
        case .failed():
            matched_ok = False
        case .deferred():
            is_inc = True
        case .unified():
            pass
    if mres.is_inconclusive:
        is_inc = True

    var has_unbound_slot_lit = False
    if not is_revalidation and is_nm_lit:
        for si_u in range(len(active_slots)):
            if active_slots[si_u].state == ParamSlotState.unbound:
                has_unbound_slot_lit = True
                break
    var defer_lit_imp_for_mat = (
        not is_revalidation
        and is_nm_lit
        and mres.num_implicit_conversions > 0
        and mres.num_param_bindings == 0
        and has_unbound_slot_lit
    )
    var match_src_cv = CValue(
        match_a_tid, a_cv.origin, a_cv.category, a_cv.is_comptime, a_cv.pval
    )
    if matched_ok:
        add_conv += mres.num_mismatched_conventions
        add_pbind += mres.num_param_bindings
        if mres.num_implicit_conversions > 0 and not defer_lit_imp_for_mat:
            add_imp += _record_matched_imp_check(
                exp_t,
                match_src_cv,
                mres.num_implicit_conversions,
                imp_check_idx,
                cand_imp_checks,
                dm,
                hook.take_last_step(),
            )
            return (
                True,
                is_inc,
                False,
                add_imp,
                add_conv,
                add_pbind,
                DiagId.INVALID,
            )

    if is_nm_lit and (not matched_ok or defer_lit_imp_for_mat):
        _try_match_nonmaterializable_lit_fallback(
            a_tid,
            exp_t,
            match_src_cv,
            mres.num_implicit_conversions,
            allow_imp,
            imp_check_idx,
            matched_ok,
            poison_diag,
            add_imp,
            active_slots,
            active_env,
            matcher,
            hook,
            cand_imp_checks,
            solver,
            dm,
            diag,
            call_span,
        )

    if matched_ok:
        return (
            True,
            is_inc,
            False,
            add_imp,
            add_conv,
            add_pbind,
            DiagId.INVALID,
        )

    return _match_single_call_arg_fallbacks(
        a_cv,
        a_tid,
        exp_t,
        is_nm_lit,
        is_inc,
        poison_diag,
        add_imp,
        add_conv,
        add_pbind,
        active_slots,
        active_env,
        matcher,
        hook,
        struct_decl,
        needs_struct_inf,
        n_s,
        allow_imp,
        allow_nested_imp,
        has_unbound_default_fn_slot,
        is_revalidation,
        imp_check_idx,
        cand_imp_checks,
        solver,
        dm,
        diag,
        call_span,
    )


@inline(.never)
def _init_cand_common_setup(
    fn_decl: DeclId,
    is_synthesized_fieldwise: Bool,
    is_implicit_ctor_flag: Bool,
    os: OverloadSet,
    rec_cv: Optional[CValue],
    mut dm: DeclMaterializer,
    mut fail_eval: CandidateEval,
    mut rec_is_mut: Bool,
    mut rec_oid: OriginId,
    mut eff_os_self: TypeId,
    mut struct_decl: DeclId,
    mut struct_pspan: SliceSpan,
    mut s_pspecs: List[M3FnParamSpec],
    mut n_s: Int,
    mut struct_pspan_complete: Bool,
    mut eff_self_tid: TypeId,
):
    """Initializes shared candidate evaluation setup (fail record, receiver mut/origin, struct specs).
    """
    var invalid_metrics = OverloadFitnessMetrics(
        OverloadValidity.invalid,
        0,
        False,
        0,
        0,
        False,
        is_implicit_ctor_flag,
    )
    fail_eval = CandidateEval(
        fn_decl,
        invalid_metrics,
        TypeId.INVALID,
        OriginId.INVALID,
        ValueCategory.rvalue,
        List[ParamExprId](),
        List[ConstraintId](),
        DiagId.INVALID,
        String(""),
        False,
        ConstraintId.INVALID,
        is_synthesized_fieldwise,
        False,
        String(""),
    )
    rec_is_mut = False
    rec_oid = OriginId.INVALID
    if case .some(rcv) = rec_cv:
        rec_is_mut = is_mutable_lvalue_cvalue(dm, rcv)
        rec_oid = rcv.origin
    eff_os_self = unwrap_struct_generator_type(
        dm, os.self_result_type
    ) if os.self_result_type.is_valid() else TypeId.INVALID
    struct_decl = DeclId.INVALID
    struct_pspan = SliceSpan.EMPTY
    if eff_os_self.is_valid():
        if case .some(st_tup) = _extract_struct_type_and_params(
            dm.arenas.types, eff_os_self
        ):
            struct_decl = st_tup[0]
            struct_pspan = st_tup[1]
    s_pspecs = _unpack_struct_param_specs(dm, struct_decl)
    n_s = len(s_pspecs)
    struct_pspan = normalize_variadic_struct_pspan_for_decl(
        struct_decl, struct_pspan, dm
    )
    struct_pspan_complete = is_struct_pspan_complete_ov(
        dm, n_s, struct_pspan, is_synthesized_fieldwise
    )
    eff_self_tid = eff_os_self
    if dm.arenas.decls.is_valid_id(struct_decl) and not struct_pspan.is_empty():
        eff_self_tid = dm.arenas.types.intern(
            TypeKind.struct_type(struct_decl, struct_pspan)
        )


@inline(.never)
def _eval_cand_fieldwise_match_args(
    aspecs: List[M3FnParamSpec],
    a_assign: PogAssignmentResult,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    eff_self_tid: TypeId,
    needs_fw_struct_inf: Bool,
    n_s: Int,
    allow_imp_fw: Bool,
    allow_nested_imp: Bool,
    mut fw_slots: List[ParamInfSlot],
    fw_env: ParamMatcherEnv,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut fw_imp_cost: UInt32,
    mut fw_conv_cost: UInt32,
    mut fw_pbind: UInt32,
    mut fw_any_inc: Bool,
    mut fw_imp_checks: List[ArgConvStep],
    mut fail_eval: CandidateEval,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Bool:
    """Matches runtime arguments against `@fieldwise_init` field specs."""
    var empty_fn_slots_fw = List[ParamInfSlot]()
    var empty_fn_env_fw = ParamMatcherEnv()
    for ai in range(len(aspecs)):
        if ai >= len(a_assign.slot_operand_indices):
            continue
        ref idxs = a_assign.slot_operand_indices[ai]
        for ii in range(len(idxs)):
            var oi = idxs[ii]
            if oi < 0 or oi >= len(runtime_arg_operands):
                continue
            var ext_fw = _extract_call_arg_cvalue_and_tid(
                runtime_arg_operands[oi],
                aspecs[ai].base.convention,
                fw_conv_cost,
                synth_ov_pval=False,
                solver=solver,
                dm=dm,
                diag=diag,
                call_span=call_span,
            )
            if not ext_fw[0]:
                fail_eval.fail_diag = ext_fw[3]
                fail_eval.failure_reason = ext_fw[4]
                return False
            if not ext_fw[2].is_valid():
                continue
            var exp_f_tid = _subst_slots_with_decls_and_bound(
                aspecs[ai].base.type_id,
                struct_decl,
                fw_slots,
                fw_env,
                DeclId.INVALID,
                empty_fn_slots_fw,
                empty_fn_env_fw,
                dm,
                diag,
                call_span,
            ) if needs_fw_struct_inf else _substitute_type_with_struct_and_fn(
                aspecs[ai].base.type_id,
                eff_self_tid,
                struct_decl,
                struct_pspan,
                DeclId.INVALID,
                List[ParamExprId](),
                dm,
                diag,
                call_span,
            )
            exp_f_tid = resolve_type_projection_sema(
                resolve_mojo_source_struct_type_projection(exp_f_tid, dm, diag),
                solver,
                dm,
                diag,
                call_span,
            )
            var mr_fw = _match_single_call_arg(
                ext_fw[1],
                ext_fw[2],
                exp_f_tid,
                fw_slots,
                fw_env,
                matcher,
                hook,
                struct_decl,
                needs_fw_struct_inf,
                n_s,
                allow_imp_fw,
                allow_nested_imp,
                False,
                False,
                -1,
                fw_imp_checks,
                solver,
                dm,
                diag,
                call_span,
            )
            if not mr_fw[0]:
                fail_eval.fail_diag = mr_fw[6]
                if mr_fw[6].is_valid():
                    fail_eval.failure_reason = String("poisoned argument")
                elif _is_trait_target_type_ov(exp_f_tid, dm):
                    fail_eval.fail_kind = CandidateFailKind.trait_bound
                    fail_eval.failure_reason = _format_trait_not_impl_reason(
                        dm,
                        "argument type",
                        _format_type_for_diag_rich(dm, ext_fw[2]),
                        exp_f_tid,
                    )
                else:
                    fail_eval.fail_kind = CandidateFailKind.arg_type_mismatch
                    fail_eval.failure_reason = _format_arg_type_mismatch_reason(
                        dm, ext_fw[2], exp_f_tid
                    )
                return False
            if mr_fw[1]:
                fw_any_inc = True
            fw_imp_cost += mr_fw[3]
            fw_conv_cost += mr_fw[4]
            fw_pbind += mr_fw[5]
    return True


@inline(.never)
def _eval_cand_fieldwise_finalize_and_where(
    struct_decl: DeclId,
    struct_pspan_in: SliceSpan,
    eff_self_tid_in: TypeId,
    needs_fw_struct_inf: Bool,
    n_s: Int,
    rec_is_mut: Bool,
    rec_oid: OriginId,
    is_implicit_ctor_flag: Bool,
    has_runtime_args: Bool,
    passes_var_arg: Bool,
    mut fw_slots: List[ParamInfSlot],
    mut fw_env: ParamMatcherEnv,
    s_exp_vals_fw: List[Optional[PValue]],
    s_exp_exprs_fw: List[ExprId],
    s_exp_types_fw: List[TypeId],
    s_exp_holes_fw: List[Bool],
    s_bmode_fw: ParamBindingMode,
    fw_imp_cost: UInt32,
    fw_conv_cost: UInt32,
    fw_pbind: UInt32,
    fw_any_inc_in: Bool,
    var fw_imp_checks: List[ArgConvStep],
    var fail_eval: CandidateEval,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> CandidateEval:
    """Finalizes `@fieldwise_init` struct param inference, trait bounds, struct `where`, and builds `CandidateEval`.
    """
    var struct_pspan = struct_pspan_in
    var eff_self_tid = eff_self_tid_in
    var fw_any_inc = fw_any_inc_in
    var fw_deferred_cids = List[ConstraintId]()

    if needs_fw_struct_inf:
        fill_synthetic_origin_slots(
            fw_slots,
            fw_env,
            rec_is_mut,
            rec_oid,
            solver,
            dm,
            diag,
            call_span,
        )
        var s_pinf = _run_staged_param_inf_with_sym_defaults(
            fw_slots,
            fw_env,
            struct_decl,
            ImmSpan(s_exp_vals_fw),
            ImmSpan(s_exp_exprs_fw),
            ImmSpan(s_exp_types_fw),
            ImmSpan(s_exp_holes_fw),
            s_bmode_fw,
            has_runtime_args,
            allow_sym_default_retry=False,
            solver=solver,
            dm=dm,
            diag=diag,
            call_span=call_span,
        )
        if not s_pinf.success and not (
            _all_resolved_pes_valid(s_pinf.resolved_params, n_s)
            and len(s_pinf.unprovable_constraints) > 0
        ):
            fail_eval.failure_reason = String(
                "struct parameter inference failed"
            )
            return fail_eval^
        if len(s_pinf.resolved_params) > 0:
            struct_pspan = normalize_variadic_struct_pspan_for_decl(
                struct_decl,
                dm.arenas.types.intern_param_slice(
                    ImmSpan(s_pinf.resolved_params)
                ),
                dm,
            )
            eff_self_tid = dm.arenas.types.intern(
                TypeKind.struct_type(struct_decl, struct_pspan)
            )

    if dm.arenas.decls.is_valid_id(struct_decl) and not struct_pspan.is_empty():
        var sb_fw = check_struct_param_trait_bounds_kind(
            struct_decl, struct_pspan, solver, dm, diag, call_span
        )
        if not sb_fw[0]:
            fail_eval.failure_reason = sb_fw[1]
            fail_eval.fail_kind = sb_fw[2]
            return fail_eval^

    if dm.arenas.decls.is_valid_id(
        struct_decl
    ) and dm.arenas.decls.has_signature(struct_decl):
        var st_cids = List[ConstraintId]()
        var s_cv = dm.arenas.decls.constraints_view(
            dm.arenas.decls.get_signature(struct_decl).where_constraints
        )
        for ci in range(len(s_cv)):
            st_cids.append(s_cv[ci])
        var subst_st_cids = _substitute_constraints_with_struct_and_fn(
            ImmSpan(st_cids),
            struct_decl,
            struct_pspan,
            DeclId.INVALID,
            List[ParamExprId](),
            dm,
            diag,
            call_span,
        )
        var st_is_mojoc_fw = (
            dm.arenas.decls.get_entry(struct_decl).source_kind
            == DeclOriginSource.mojoc_bytecode
        )
        var empty_rfp_fw = List[ParamExprId]()
        var wchk = retry_where_with_ast_fallback(
            _check_where_constraints_speculative(
                ImmSpan(subst_st_cids),
                solver,
                dm,
                diag,
                call_span,
                struct_decl,
            ),
            st_is_mojoc_fw,
            DeclId.INVALID,
            struct_decl,
            struct_pspan,
            ImmSpan(empty_rfp_fw),
            solver,
            dm,
            diag,
            call_span,
        )
        if not wchk[0]:
            fail_eval.failed_where_only = wchk[1]
            fail_eval.failed_constraint = wchk[2]
            fail_eval.failure_reason = wchk[5]
            if wchk[1]:
                fail_eval.fail_kind = CandidateFailKind.where_only
            return fail_eval^
        if wchk[3]:
            fw_any_inc = True
        fw_deferred_cids = wchk[4].copy()

    var dep_info = _get_deprecated_info(dm, struct_decl)
    var metrics = OverloadFitnessMetrics(
        OverloadValidity.fn_constraint_inconclusive if fw_any_inc else OverloadValidity.valid,
        fw_imp_cost,
        passes_var_arg,
        fw_conv_cost,
        fw_pbind,
        False,
        is_implicit_ctor_flag,
    )
    var fw_plan = CandidateMatchPlan(
        struct_decl,
        struct_decl,
        struct_pspan,
        False,
        List[ParamExprId](),
        fw_imp_checks.copy(),
        List[DeferredObligation](),
        List[DeclId](),
        List[M3FnParamSpec](),
        eff_self_tid,
        OriginId.INVALID,
        ValueCategory.rvalue,
        TypeId.INVALID,
        metrics,
    )
    return CandidateEval(
        struct_decl,
        metrics,
        eff_self_tid,
        OriginId.INVALID,
        ValueCategory.rvalue,
        List[ParamExprId](),
        fw_deferred_cids^,
        DiagId.INVALID,
        String(""),
        False,
        ConstraintId.INVALID,
        True,
        dep_info[0],
        dep_info[1],
        struct_pspan,
        fw_imp_checks^,
        plan=fw_plan^,
    )


@inline(.never)
def _eval_cand_fieldwise(
    fn_decl: DeclId,
    is_implicit_ctor_flag: Bool,
    fieldwise_args: ImmSpan[FnParamSpec, _],
    os: OverloadSet,
    explicit_param_operands: ImmSpan[CallOperand, _],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    check_body_asserts: Bool,
    rec_cv: Optional[CValue],
    allow_nested_imp: Bool,
) -> CandidateEval:
    """Evaluates a synthesized `@fieldwise_init` / `@fieldwise_init("implicit")` candidate.
    """
    var fail_eval = CandidateEval(
        fn_decl,
        OverloadFitnessMetrics(
            OverloadValidity.invalid,
            0,
            False,
            0,
            0,
            False,
            is_implicit_ctor_flag,
        ),
        TypeId.INVALID,
        OriginId.INVALID,
        ValueCategory.rvalue,
        List[ParamExprId](),
        List[ConstraintId](),
        DiagId.INVALID,
        String(""),
        False,
        ConstraintId.INVALID,
        True,
        False,
        String(""),
    )
    var rec_is_mut = False
    var rec_oid = OriginId.INVALID
    var eff_os_self = TypeId.INVALID
    var struct_decl = DeclId.INVALID
    var struct_pspan = SliceSpan.EMPTY
    var s_pspecs = List[M3FnParamSpec]()
    var n_s = 0
    var struct_pspan_complete = False
    var eff_self_tid = TypeId.INVALID
    _init_cand_common_setup(
        fn_decl,
        True,
        is_implicit_ctor_flag,
        os,
        rec_cv,
        dm,
        fail_eval,
        rec_is_mut,
        rec_oid,
        eff_os_self,
        struct_decl,
        struct_pspan,
        s_pspecs,
        n_s,
        struct_pspan_complete,
        eff_self_tid,
    )
    var hook = OverloadImplicitConvertHook(
        allow_chaining=False, check_body_asserts=check_body_asserts
    )
    var matcher = ParamMatcher()

    var aspecs = List[M3FnParamSpec](capacity=len(fieldwise_args))
    for i in range(len(fieldwise_args)):
        aspecs.append(
            M3FnParamSpec(
                fieldwise_args[i],
                ParamPassingMode.from_passing_kind(fieldwise_args[i].passing),
            )
        )
    var a_assign = assign_operands_to_pogs(
        ImmSpan(aspecs),
        runtime_arg_operands,
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        call_span,
        is_speculative=True,
    )
    if not a_assign.success:
        fail_eval.failure_reason = a_assign.failure_reason
        fail_eval.fail_kind = CandidateFailKind.arity_or_kw
        return fail_eval^

    var needs_fw_struct_inf = (
        dm.arenas.decls.is_valid_id(struct_decl)
        and dm.arenas.decls.has_signature(struct_decl)
        and n_s > 0
        and (not struct_pspan_complete or len(explicit_param_operands) > 0)
    )
    var fw_imp_cost: UInt32 = 0
    var fw_conv_cost: UInt32 = 0
    var fw_pbind: UInt32 = a_assign.num_param_bindings
    var fw_any_inc = False
    var fw_imp_checks = List[ArgConvStep]()
    var fw_slots = List[ParamInfSlot]()
    var fw_env = ParamMatcherEnv()
    var s_exp_vals_fw = List[Optional[PValue]]()
    var s_exp_exprs_fw = List[ExprId]()
    var s_exp_types_fw = List[TypeId]()
    var s_exp_holes_fw = List[Bool]()
    var s_bmode_fw = ParamBindingMode.contextual

    if needs_fw_struct_inf:
        var norm_fw_exp_ops = _normalize_single_fn_explicit_ops(
            explicit_param_operands,
            solver,
            dm,
            diag,
            call_span,
            ImmSpan(s_pspecs),
        )
        var s_rel_fw = _relax_pspecs_for_assign(
            s_pspecs, ImmSpan(norm_fw_exp_ops), solver, dm, diag, call_span
        )
        ref s_p_assign = s_rel_fw[1]
        if not s_p_assign.success:
            fail_eval.failure_reason = s_p_assign.failure_reason
            fail_eval.fail_kind = CandidateFailKind.arity_or_kw
            return fail_eval^
        fw_pbind += s_p_assign.num_param_bindings
        s_exp_vals_fw = s_p_assign.explicit_vals.copy()
        s_exp_exprs_fw = s_p_assign.explicit_exprs.copy()
        s_exp_types_fw = s_p_assign.explicit_types.copy()
        s_exp_holes_fw = s_p_assign.explicitly_unbound.copy()
        s_bmode_fw = s_p_assign.binding_mode
        if len(norm_fw_exp_ops) == 0 and not struct_pspan.is_empty():
            _prefill_struct_exp_vals_from_pspan(
                struct_decl,
                struct_pspan,
                s_pspecs,
                s_exp_vals_fw,
                s_exp_holes_fw,
                dm,
            )
        _init_param_slots_from_assign(
            struct_decl,
            s_pspecs,
            s_exp_vals_fw,
            s_exp_exprs_fw,
            s_exp_types_fw,
            s_exp_holes_fw,
            s_p_assign.slot_operand_indices,
            ImmSpan(norm_fw_exp_ops),
            allow_variadic_pack=True,
            allow_star_unpack=True,
            require_has_expr_for_defer=True,
            sub_struct_for_fn=False,
            struct_decl=DeclId.INVALID,
            cur_eff_self_tid=TypeId.INVALID,
            eff_struct_pspan=SliceSpan.EMPTY,
            slots=fw_slots,
            env=fw_env,
            solver=solver,
            dm=dm,
            diag=diag,
            call_span=call_span,
        )

    var allow_imp_fw = os.syntax != CallSyntax.implicit_convert
    if not _eval_cand_fieldwise_match_args(
        aspecs,
        a_assign,
        runtime_arg_operands,
        struct_decl,
        struct_pspan,
        eff_self_tid,
        needs_fw_struct_inf,
        n_s,
        allow_imp_fw,
        allow_nested_imp,
        fw_slots,
        fw_env,
        matcher,
        hook,
        fw_imp_cost,
        fw_conv_cost,
        fw_pbind,
        fw_any_inc,
        fw_imp_checks,
        fail_eval,
        solver,
        dm,
        diag,
        call_span,
    ):
        return fail_eval^

    return _eval_cand_fieldwise_finalize_and_where(
        struct_decl,
        struct_pspan,
        eff_self_tid,
        needs_fw_struct_inf,
        n_s,
        rec_is_mut,
        rec_oid,
        is_implicit_ctor_flag,
        len(runtime_arg_operands) > 0,
        a_assign.passes_var_arg,
        fw_slots,
        fw_env,
        s_exp_vals_fw,
        s_exp_exprs_fw,
        s_exp_types_fw,
        s_exp_holes_fw,
        s_bmode_fw,
        fw_imp_cost,
        fw_conv_cost,
        fw_pbind,
        fw_any_inc,
        fw_imp_checks^,
        fail_eval^,
        solver,
        dm,
        diag,
        call_span,
    )


@inline(.never)
def _eval_cand_pre_infer_struct_slots(
    hdr: CandidateHeader,
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Pre-infers unbound `infer_only` struct slots (e.g. `mut: Bool` on `Pointer`)
    from explicit struct param operands and fills companion values slots."""
    var has_unbound_s_inf = False
    for si_iu in range(len(st.s_slots)):
        if (
            st.s_slots[si_iu].state == ParamSlotState.unbound
            and st.s_slots[si_iu].spec.passing_mode
            == ParamPassingMode.infer_only
        ):
            has_unbound_s_inf = True
            break
    if has_unbound_s_inf:
        var s_pre_matcher = ParamMatcher()
        var s_pre_hook = OverloadImplicitConvertHook(
            allow_chaining=False, check_body_asserts=False
        )
        for si_b in range(len(st.s_slots)):
            if st.s_slots[si_b].state == ParamSlotState.unbound:
                continue
            if si_b < len(st.s_exp_types) and st.s_exp_types[si_b].is_valid():
                _ = s_pre_matcher.match_types_with_slots(
                    st.s_exp_types[si_b],
                    hdr.s_pspecs[si_b].base.type_id,
                    st.s_slots,
                    st.s_env,
                    s_pre_hook,
                    solver,
                    dm,
                    diag,
                    call_span,
                    allow_implicit=False,
                    is_speculative=True,
                )
            if (
                len(st.s_slots) > 0
                and st.s_slots[0].state == ParamSlotState.unbound
                and st.s_slots[0].spec.passing_mode
                == ParamPassingMode.infer_only
                and st.s_slots[si_b].value.__bool__()
            ):
                var b_pe0 = safe_intern_pvalue(
                    dm, diag, st.s_slots[si_b].value.value(), call_span
                )
                if case .some(om_b) = extract_origin_mut_from_pe(dm, b_pe0):
                    st.s_slots[0].value = PValue.bool_val(om_b)
                    st.s_slots[0].state = ParamSlotState.bound_inferred
                else:
                    var s_et_b = (
                        st.s_exp_types[si_b] if si_b
                        < len(st.s_exp_types) else TypeId.INVALID
                    )
                    var par_b = is_parametric_origin_pe(dm, b_pe0, s_et_b)
                    if par_b[0]:
                        if par_b[1].is_valid():
                            st.s_slots[0].value = PValue.symbolic_param_expr(
                                par_b[1]
                            )
                        elif case .some(spe0) = st.s_env.slot_param_exprs.find(
                            UInt32(0)
                        ):
                            st.s_slots[0].value = PValue.symbolic_param_expr(
                                spe0
                            )
                        else:
                            st.s_slots[0].value = PValue.symbolic_param_expr(
                                dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_index_ref(
                                        0,
                                        UInt16(0),
                                        st.s_slots[0].spec.base.type_id,
                                    )
                                )
                            )
                        st.s_slots[0].state = ParamSlotState.bound_inferred
    fill_companion_values_slots(st.s_slots, dm, ParamSlotState.bound_explicit)


@inline(.never)
def _eval_cand_infer_fn_valued_explicit_params(
    hdr: CandidateHeader,
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Infers unbound infer-only slots from bound fn-valued explicit params (e.g. `def_function[f]`).
    """
    for i in range(len(st.slots)):
        if (
            st.slots[i].state != ParamSlotState.bound_explicit
            and st.slots[i].state != ParamSlotState.deferred_explicit
        ):
            continue
        var bound_fn_t = TypeId.INVALID
        if case .some(.generator_val(gfd, g_psp)) = st.slots[i].value:
            bound_fn_t = _specialize_gen_fn_sig_type(
                gfd, g_psp, dm, diag, call_span
            )
            if (
                not bound_fn_t.is_valid()
                and dm.arenas.decls.is_valid_id(gfd)
                and dm.arenas.decls.has_signature(gfd)
            ):
                bound_fn_t = dm.arenas.decls.get_signature(gfd).type_id
        elif i < len(st.p_assign.explicit_types):
            var et_i = st.p_assign.explicit_types[i]
            if et_i.is_valid() and _unpack_fn_or_generator_sig(
                dm.arenas.types, et_i
            ):
                bound_fn_t = et_i
        if not bound_fn_t.is_valid():
            continue
        if case .some(bf_tup) = _unpack_fn_or_generator_sig(
            dm.arenas.types, bound_fn_t
        ):
            if case .some(sf_tup) = _unpack_fn_or_generator_sig(
                dm.arenas.types, st.slots[i].spec.base.type_id
            ):
                if (
                    st.slots[i].state == ParamSlotState.deferred_explicit
                    and i < len(st.p_assign.explicit_vals)
                    and st.p_assign.explicit_vals[i].__bool__()
                ):
                    st.slots[i].value = st.p_assign.explicit_vals[i]
                    st.slots[i].state = ParamSlotState.bound_explicit
                var fn_pre_m = ParamMatcher()
                var fn_pre_h = OverloadImplicitConvertHook(
                    allow_chaining=False, check_body_asserts=False
                )
                _ = fn_pre_m.match_types_with_slots(
                    bound_fn_t,
                    st.slots[i].spec.base.type_id,
                    st.slots,
                    st.env,
                    fn_pre_h,
                    solver,
                    dm,
                    diag,
                    call_span,
                    allow_implicit=False,
                    is_speculative=True,
                )
                var bf_ret = resolve_type_projection_sema(
                    bf_tup[2], solver, dm, diag, call_span
                )
                var sf_ret = pre_align_param(sf_tup[2], dm.arenas.types)
                if sf_ret.is_valid() and Int(sf_ret.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .param_index_type(_, r_pi) = dm.arenas.types.get(
                        sf_ret
                    ).kind:
                        if (
                            Int(r_pi) < len(st.slots)
                            and st.slots[Int(r_pi)].state
                            == ParamSlotState.unbound
                        ):
                            st.slots[Int(r_pi)].value = PValue.type_val(bf_ret)
                            st.slots[
                                Int(r_pi)
                            ].state = ParamSlotState.bound_inferred
                var bf_meta = _fn_metadata_or_default(
                    dm.arenas.types, bf_tup[3]
                )
                var sf_meta = _fn_metadata_or_default(
                    dm.arenas.types, sf_tup[3]
                )
                if (
                    is_effectively_raising(sf_meta, solver, dm)
                    and sf_meta.error_type.is_valid()
                ):
                    var sf_err = pre_align_param(
                        sf_meta.error_type, dm.arenas.types
                    )
                    var err_slot_idx = -1
                    if sf_err.is_valid() and Int(sf_err.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(sf_err).kind:
                            case .param_index_type(_, e_pi):
                                if Int(e_pi) < len(st.slots):
                                    err_slot_idx = Int(e_pi)
                            case .param_decl_type(e_pd):
                                var fpdecls_e = dm.arenas.decls.decl_ids_view(
                                    hdr.fsig.param_decls
                                )
                                for _esi in range(
                                    min(len(st.slots), len(fpdecls_e))
                                ):
                                    if fpdecls_e[_esi] == e_pd:
                                        err_slot_idx = _esi
                                        break
                            case _:
                                pass
                    if (
                        err_slot_idx >= 0
                        and st.slots[err_slot_idx].state
                        == ParamSlotState.unbound
                    ):
                        var bf_err_val: TypeId
                        if is_effectively_raising(bf_meta, solver, dm):
                            bf_err_val = normalize_default_error_type(
                                bf_meta.error_type, dm, diag
                            )
                            if not bf_err_val.is_valid():
                                bf_err_val = normalize_default_error_type(
                                    dm.arenas.types.intern(
                                        TypeKind.mlir_deferred_type(
                                            dm.arenas.interner.intern(
                                                StdSymbols.canonical_name(
                                                    StdSymbolKind.error
                                                )
                                            )
                                        )
                                    ),
                                    dm,
                                    diag,
                                )
                        else:
                            bf_err_val = dm.arenas.types.intern(
                                TypeKind.never_type()
                            )
                        st.slots[err_slot_idx].value = PValue.type_val(
                            bf_err_val
                        )
                        st.slots[
                            err_slot_idx
                        ].state = ParamSlotState.bound_inferred
                var bf_args = _snapshot_fn_params(dm.arenas.types, bf_tup[1])
                var bf_pes = List[ParamExprId]()
                for bai in range(len(bf_args)):
                    var bnm = bf_args[bai].name_sym
                    if bnm == hdr.err_sym or bnm == hdr.res_sym:
                        continue
                    bf_pes.append(
                        dm.arenas.param_exprs.make_type(bf_args[bai].type_id)
                    )
                var sf_args_v = _snapshot_fn_params(dm.arenas.types, sf_tup[1])
                var fpdecls_sf = dm.arenas.decls.decl_ids_view(
                    hdr.fsig.param_decls
                )
                var sf_target_slots = Set[Int]()
                for sfi in range(len(sf_args_v)):
                    var sfnm = sf_args_v[sfi].name_sym
                    if sfnm == hdr.err_sym or sfnm == hdr.res_sym:
                        continue
                    var sft = pre_align_param(
                        sf_args_v[sfi].type_id, dm.arenas.types
                    )
                    if not sft.is_valid() or Int(sft.raw) >= Int(
                        dm.arenas.types.count()
                    ):
                        continue
                    var sft_pe = ParamExprId.INVALID
                    match dm.arenas.types.get(sft).kind:
                        case .param_index_type(_, sf_pi):
                            if Int(sf_pi) < len(st.slots):
                                sf_target_slots.add(Int(sf_pi))
                        case .param_decl_type(sf_pd):
                            for _sdi in range(
                                min(len(st.slots), len(fpdecls_sf))
                            ):
                                if fpdecls_sf[_sdi] == sf_pd:
                                    sf_target_slots.add(_sdi)
                                    break
                        case .ref_pack(rp_pe, _, _):
                            sft_pe = rp_pe
                        case .struct_type(vsd_sf, vpsp_sf):
                            var vsdu_sf = unwrap_import_decl_fast(dm, vsd_sf)
                            if dm.arenas.std_symbols.is_kind(
                                vsdu_sf, StdSymbolKind.variadic_pack
                            ) or dm.arenas.std_symbols.is_kind(
                                vsdu_sf, StdSymbolKind.type_list
                            ):
                                var vp_sf = dm.arenas.types.param_slice_view(
                                    vpsp_sf
                                )
                                for vpi_sf in range(len(vp_sf)):
                                    var up_sf = unwrap_upcast_downcast_pe(
                                        dm, vp_sf[vpi_sf]
                                    )
                                    if up_sf.is_valid() and Int(
                                        up_sf.raw
                                    ) < len(dm.arenas.param_exprs.nodes):
                                        match dm.arenas.param_exprs.nodes[
                                            Int(up_sf.raw)
                                        ]:
                                            case .param_index_ref(_, pi_v, _):
                                                if Int(pi_v) < len(st.slots):
                                                    sf_target_slots.add(
                                                        Int(pi_v)
                                                    )
                                            case .param_decl_ref(pd_v, _):
                                                for _sdi in range(
                                                    min(
                                                        len(st.slots),
                                                        len(fpdecls_sf),
                                                    )
                                                ):
                                                    if fpdecls_sf[_sdi] == pd_v:
                                                        sf_target_slots.add(
                                                            _sdi
                                                        )
                                                        break
                                            case _:
                                                pass
                        case _:
                            pass
                    if sft_pe.is_valid():
                        var up_rp = unwrap_upcast_downcast_pe(dm, sft_pe)
                        if up_rp.is_valid() and Int(up_rp.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(up_rp.raw)]:
                                case .param_index_ref(_, pi_r, _):
                                    if Int(pi_r) < len(st.slots):
                                        sf_target_slots.add(Int(pi_r))
                                case .param_decl_ref(pd_r, _):
                                    for _sdi in range(
                                        min(len(st.slots), len(fpdecls_sf))
                                    ):
                                        if fpdecls_sf[_sdi] == pd_r:
                                            sf_target_slots.add(_sdi)
                                            break
                                case _:
                                    pass
                for si2 in range(len(st.slots)):
                    var is_var_or_tl_si2 = (
                        st.slots[si2].spec.passing_mode
                        == ParamPassingMode.variadic_types
                        or is_typelist_type(dm, st.slots[si2].spec.base.type_id)
                        or ".values`"
                        in dm.arenas.interner.resolve_ref(
                            st.slots[si2].spec.base.name_sym
                        )
                    )
                    if st.slots[si2].state == ParamSlotState.unbound and (
                        is_var_or_tl_si2
                        and (
                            len(sf_target_slots) == 0 or si2 in sf_target_slots
                        )
                    ):
                        st.slots[si2].value = PValue.param_list_val(
                            st.slots[si2].spec.base.type_id,
                            dm.arenas.param_exprs.push_args(ImmSpan(bf_pes)),
                        )
                        st.slots[si2].state = ParamSlotState.bound_inferred


@inline(.never)
def _eval_cand_init_shift_params(
    hdr: CandidateHeader,
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Initializes struct & fn parameter slots from explicit operands for one `p_shift`.
    """
    var empty_ops = List[CallOperand]()
    var fn_explicit_ops = ImmSpan(empty_ops) if (
        hdr.needs_struct_inf and hdr.is_ctor_call
    ) else ImmSpan(hdr.norm_explicit_ops)
    var s_explicit_ops = ImmSpan(
        hdr.norm_explicit_ops
    ) if hdr.is_ctor_call else ImmSpan(empty_ops)
    var p_rel = _relax_pspecs_for_assign(
        st.pspecs, fn_explicit_ops, solver, dm, diag, call_span
    )
    st.pspecs = p_rel[0].copy()
    st.p_assign = p_rel[1].copy()
    st.n_slots = len(st.pspecs)
    if not st.p_assign.success:
        st.shift_fail.failure_reason = st.p_assign.failure_reason
        st.shift_fail.fail_kind = CandidateFailKind.arity_or_kw
        st.shift_ok = False
        return

    if hdr.needs_struct_inf:
        var s_rel = _relax_pspecs_for_assign(
            hdr.s_pspecs, s_explicit_ops, solver, dm, diag, call_span
        )
        ref s_p_assign = s_rel[1]
        if not s_p_assign.success:
            st.shift_fail.failure_reason = s_p_assign.failure_reason
            st.shift_fail.fail_kind = CandidateFailKind.arity_or_kw
            st.shift_ok = False
            return
        st.s_exp_vals = s_p_assign.explicit_vals.copy()
        st.s_exp_exprs = s_p_assign.explicit_exprs.copy()
        st.s_exp_types = s_p_assign.explicit_types.copy()
        st.s_exp_holes = s_p_assign.explicitly_unbound.copy()
        st.s_binding_mode = s_p_assign.binding_mode
        st.s_pbind = s_p_assign.num_param_bindings
        st.s_passes_var = s_p_assign.passes_var_arg
        if len(s_explicit_ops) == 0:
            for si_v in range(min(len(hdr.s_pspecs), len(st.s_exp_vals))):
                if (
                    hdr.s_pspecs[si_v].passing_mode
                    == ParamPassingMode.variadic_types
                    or hdr.s_pspecs[si_v].passing_mode
                    == ParamPassingMode.variadic_vals
                ):
                    if case .some(.param_list_val(_, pl_empty_sp)) = (
                        st.s_exp_vals[si_v]
                    ):
                        if pl_empty_sp.is_empty():
                            st.s_exp_vals[si_v] = None
                            if si_v < len(st.s_exp_exprs):
                                st.s_exp_exprs[si_v] = ExprId.INVALID
        if not hdr.struct_pspan.is_empty():
            _prefill_struct_exp_vals_from_pspan(
                hdr.struct_decl,
                hdr.struct_pspan,
                hdr.s_pspecs,
                st.s_exp_vals,
                st.s_exp_holes,
                dm,
            )
        _init_param_slots_from_assign(
            hdr.struct_decl,
            hdr.s_pspecs,
            st.s_exp_vals,
            st.s_exp_exprs,
            st.s_exp_types,
            st.s_exp_holes,
            s_p_assign.slot_operand_indices,
            s_explicit_ops,
            allow_variadic_pack=True,
            allow_star_unpack=True,
            require_has_expr_for_defer=True,
            sub_struct_for_fn=False,
            struct_decl=DeclId.INVALID,
            cur_eff_self_tid=TypeId.INVALID,
            eff_struct_pspan=SliceSpan.EMPTY,
            slots=st.s_slots,
            env=st.s_env,
            solver=solver,
            dm=dm,
            diag=diag,
            call_span=call_span,
        )
        _eval_cand_pre_infer_struct_slots(hdr, st, solver, dm, diag, call_span)

    _init_param_slots_from_assign(
        hdr.eff_fn_decl,
        st.pspecs,
        st.p_assign.explicit_vals,
        st.p_assign.explicit_exprs,
        st.p_assign.explicit_types,
        st.p_assign.explicitly_unbound,
        st.p_assign.slot_operand_indices,
        fn_explicit_ops,
        allow_variadic_pack=True,
        allow_star_unpack=True,
        require_has_expr_for_defer=False,
        sub_struct_for_fn=not hdr.needs_struct_inf,
        struct_decl=hdr.struct_decl,
        cur_eff_self_tid=st.cur_eff_self_tid,
        eff_struct_pspan=st.eff_struct_pspan,
        slots=st.slots,
        env=st.env,
        solver=solver,
        dm=dm,
        diag=diag,
        call_span=call_span,
    )
    _eval_cand_infer_fn_valued_explicit_params(
        hdr, st, solver, dm, diag, call_span
    )


@inline(.never)
def _eval_cand_match_self_receiver_annotation(
    hdr: CandidateHeader,
    rec_cv: Optional[CValue],
    mut st: CandidateShiftState,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Matches receiver against custom explicit `self:` annotation that binds method params.
    """
    if not (
        st.shift_ok
        and hdr.strip_self
        and not hdr.is_ctor_call
        and (rec_cv.__bool__() or hdr.eff_os_self.is_valid())
        and len(st.active_slots) > 0
        and len(hdr.f_args) > 0
        and hdr.f_args[0].name_sym == StringInterner.SYM_SELF
        and hdr.f_args[0].type_id.is_valid()
    ):
        return
    var rec_t_self = (
        rec_cv.value().type_id if rec_cv.__bool__() else hdr.eff_os_self
    )
    if not rec_t_self.is_valid() or dm.arenas.types.is_error_type(rec_t_self):
        return
    var rec_tc_s = pre_align_param(rec_t_self, dm.arenas.types)
    if rec_tc_s.is_valid() and Int(rec_tc_s.raw) < Int(dm.arenas.types.count()):
        if case .ref_type(rec_in_s, _, _) = dm.arenas.types.get(rec_tc_s).kind:
            rec_t_self = rec_in_s
    rec_t_self = resolve_type_projection_sema(
        rec_t_self, solver, dm, diag, call_span
    )
    var self_exp_t = hdr.f_args[0].type_id
    var se_pre = pre_align_param(self_exp_t, dm.arenas.types)
    if se_pre.is_valid() and Int(se_pre.raw) < Int(dm.arenas.types.count()):
        if case .ref_type(se_in, _, _) = dm.arenas.types.get(se_pre).kind:
            self_exp_t = se_in
    if st.sub_self_tid.is_valid():
        if not hdr.needs_struct_inf:
            self_exp_t = _substitute_type_with_struct_and_fn(
                self_exp_t,
                st.sub_self_tid,
                hdr.struct_decl,
                st.sub_struct_pspan,
                hdr.eff_fn_decl,
                List[ParamExprId](),
                dm,
                diag,
                call_span,
                fn_scope_resolved=False,
            )
        self_exp_t = subst_mojoc_base_type_params(
            self_exp_t, st.sub_self_tid, dm
        )
    self_exp_t = resolve_type_projection_sema(
        self_exp_t, solver, dm, diag, call_span
    )
    var sm_res = matcher.match_types_with_slots(
        rec_t_self,
        self_exp_t,
        st.active_slots,
        st.active_env,
        hook,
        solver,
        dm,
        diag,
        call_span,
        allow_implicit=False,
        is_speculative=True,
    )
    if case .unified() = sm_res.outcome:
        st.pbind_count += sm_res.num_param_bindings


@inline(.never)
def _eval_cand_check_deferred_meta_vs_val(
    raw_deferred_type: TypeId,
    d_actual: TypeId,
    d_exp: TypeId,
    dm: DeclMaterializer,
) -> Bool:
    """Returns `True` when a deferred explicit param passed a type expr where a value param is expected.
    """
    var da_mv = pre_align_param(d_actual, dm.arenas.types)
    var de_mv = pre_align_param(d_exp, dm.arenas.types)
    if not (
        da_mv.is_valid()
        and de_mv.is_valid()
        and Int(da_mv.raw) < Int(dm.arenas.types.count())
        and Int(de_mv.raw) < Int(dm.arenas.types.count())
    ):
        return False
    var da_is_type_expr = False
    var raw_dt_c = pre_align_param(raw_deferred_type, dm.arenas.types)
    if raw_dt_c.is_valid() and Int(raw_dt_c.raw) < Int(dm.arenas.types.count()):
        if case .meta_type(raw_mt_in) = dm.arenas.types.get(raw_dt_c).kind:
            var raw_mt_is_pl = False
            var raw_mt_c = pre_align_param(raw_mt_in, dm.arenas.types)
            if raw_mt_c.is_valid() and Int(raw_mt_c.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .param_list_type(_) = dm.arenas.types.get(
                    raw_mt_c
                ).kind:
                    raw_mt_is_pl = True
                elif case .param_decl_type(raw_vp_pd) = dm.arenas.types.get(
                    raw_mt_c
                ).kind:
                    if (
                        unwrap_import_decl_fast(dm, raw_vp_pd)
                        in dm.variadic_param_decls
                    ):
                        raw_mt_is_pl = True
            if (
                not is_typelist_type(dm, raw_mt_in)
                and not is_origin_struct_type(dm, raw_mt_in)
                and not raw_mt_is_pl
            ):
                da_is_type_expr = True
    if not da_is_type_expr:
        match dm.arenas.types.get(da_mv).kind:
            case (
                .meta_type(_)
                | .type_type()
                | .non_struct_type()
                | .pop_union_type(_)
                | .untagged_union_type(_)
                | .pop_array_type(_, _)
            ):
                da_is_type_expr = True
            case .mlir_opaque_type(_):
                var de_is_dtype = False
                if case .dtype_type() = dm.arenas.types.get(de_mv).kind:
                    de_is_dtype = True
                elif case .struct_type(de_sd_r, _) = dm.arenas.types.get(
                    de_mv
                ).kind:
                    var de_sd = unwrap_import_decl_fast(dm, de_sd_r)
                    if dm.arenas.std_symbols.is_kind(
                        de_sd, StdSymbolKind.dtype
                    ):
                        de_is_dtype = True
                if de_is_dtype:
                    da_is_type_expr = True
            case _:
                pass
    if da_is_type_expr:
        match dm.arenas.types.get(de_mv).kind:
            case (
                .struct_type(_, _)
                | .simd_type(_, _)
                | .dtype_type()
                | .string_type()
                | .mlir_int_type(_, _)
                | .mlir_index_type()
                | .pop_int_literal_type()
                | .pop_float_literal_type()
            ):
                return True
            case _:
                pass
    return False


@inline(.never)
def _eval_cand_match_deferred_explicit_slots(
    hdr: CandidateHeader,
    has_runtime_args: Bool,
    mut st: CandidateShiftState,
    mut matcher: ParamMatcher,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Matches `deferred_explicit` slots that carry an explicit type before runtime args.
    """
    if not st.shift_ok:
        return
    for si in range(len(st.active_slots)):
        if not (
            st.active_slots[si].state == ParamSlotState.deferred_explicit
            and st.active_slots[si].deferred_type.is_valid()
        ):
            continue
        var d_actual = resolve_type_projection_sema(
            st.active_slots[si].deferred_type, solver, dm, diag, call_span
        )
        var d_exp = resolve_type_projection_sema(
            st.active_slots[si].spec.base.type_id, solver, dm, diag, call_span
        )
        if is_origin_struct_type(dm, d_actual) or is_typelist_type(
            dm, d_actual
        ):
            d_actual = unwrap_struct_generator_type(dm, d_actual)
        else:
            var da_unw_pl = pre_align_param(d_actual, dm.arenas.types)
            if da_unw_pl.is_valid() and Int(da_unw_pl.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .meta_type(da_pl_in) = dm.arenas.types.get(
                    da_unw_pl
                ).kind:
                    var da_pl_c = pre_align_param(da_pl_in, dm.arenas.types)
                    if da_pl_c.is_valid() and Int(da_pl_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .param_list_type(_) = dm.arenas.types.get(
                            da_pl_c
                        ).kind:
                            d_actual = da_pl_c
                        elif case .param_decl_type(da_vp_pd) = (
                            dm.arenas.types.get(da_pl_c).kind
                        ):
                            var da_vp_u = unwrap_import_decl_fast(dm, da_vp_pd)
                            if (
                                dm.arenas.decls.is_valid_id(da_vp_u)
                                and da_vp_u in dm.variadic_param_decls
                            ):
                                var da_vp_et = dm.arenas.decls.get_signature(
                                    da_vp_u
                                ).type_id if dm.arenas.decls.has_signature(
                                    da_vp_u
                                ) else dm.arenas.types.type_type()
                                var da_vp_etc = pre_align_param(
                                    da_vp_et, dm.arenas.types
                                )
                                if da_vp_etc.is_valid() and Int(
                                    da_vp_etc.raw
                                ) < Int(dm.arenas.types.count()):
                                    if case .param_list_type(da_vp_in) = (
                                        dm.arenas.types.get(da_vp_etc).kind
                                    ):
                                        da_vp_et = da_vp_in
                                d_actual = dm.arenas.types.intern(
                                    TypeKind.param_list_type(da_vp_et)
                                )
        if is_origin_struct_type(dm, d_exp) or is_typelist_type(dm, d_exp):
            d_exp = unwrap_struct_generator_type(dm, d_exp)
        var d_allow_imp = not _is_type_kind_spec_ov(
            dm, st.active_slots[si].spec.base.type_id
        )
        var d_meta_vs_val_mismatch = _eval_cand_check_deferred_meta_vs_val(
            st.active_slots[si].deferred_type, d_actual, d_exp, dm
        ) if d_allow_imp else False
        var d_ok = not d_meta_vs_val_mismatch
        if d_ok:
            var ct_p_hook = OverloadImplicitConvertHook(
                allow_chaining=False,
                check_body_asserts=hdr.check_body_asserts,
                is_comptime_param=True,
            )
            var dmres = matcher.match_types_with_slots(
                d_actual,
                d_exp,
                st.active_slots,
                st.active_env,
                ct_p_hook,
                solver,
                dm,
                diag,
                call_span,
                allow_implicit=d_allow_imp,
                is_speculative=True,
            )
            if case .failed() = dmres.outcome:
                d_ok = False
            elif case .poisoned(_) = dmres.outcome:
                d_ok = False
        if not d_ok:
            var da_c = pre_align_param(d_actual, dm.arenas.types)
            var de_c = pre_align_param(d_exp, dm.arenas.types)
            if (
                da_c.is_valid()
                and de_c.is_valid()
                and Int(da_c.raw) < Int(dm.arenas.types.count())
                and Int(de_c.raw) < Int(dm.arenas.types.count())
            ):
                if case .origin_type(_) = dm.arenas.types.get(da_c).kind:
                    if is_origin_struct_type(dm, de_c):
                        d_ok = True
                elif case .origin_type(_) = dm.arenas.types.get(de_c).kind:
                    if is_origin_struct_type(dm, da_c):
                        d_ok = True
                elif is_origin_struct_type(dm, da_c) and is_origin_struct_type(
                    dm, de_c
                ):
                    var da_om = extract_origin_mut_from_type(dm, da_c)
                    var de_om = extract_origin_mut_from_type(dm, de_c)
                    if (
                        not da_om
                        or not de_om
                        or da_om.value() == de_om.value()
                        or (d_allow_imp and da_om.value() and not de_om.value())
                    ):
                        d_ok = True
        if not d_ok:
            if (
                d_allow_imp
                and has_runtime_args
                and not st.active_env.dependencies_resolved_in_arena(
                    st.active_slots[si].spec.base.type_id,
                    ImmSpan(st.active_slots),
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                )
            ):
                st.deferred_exp_param_checks.append((si, d_actual, d_exp))
                continue
            st.shift_fail.failure_reason = String(
                "explicit parameter type mismatch"
            )
            st.shift_fail.fail_kind = CandidateFailKind.arg_type_mismatch
            st.shift_ok = False
            break
        _eval_cand_infer_origin_and_typelist_from_deferred_exp(
            si, d_actual, d_exp, hdr, st, dm
        )


@inline(.never)
def _try_bind_omitted_empty_tuple_pack_default(
    ai: Int,
    hdr: CandidateHeader,
    mut st: CandidateShiftState,
    mut dm: DeclMaterializer,
):
    """When an omitted runtime arg has a default `= ()` and type `Tuple[*Pack]`
    referencing an unbound variadic/`TypeList` slot, binds `Pack` to empty `[]`.
    """
    if not hdr.eff_args[ai].base.has_default:
        return
    var exp_t = pre_align_param(hdr.eff_args[ai].base.type_id, dm.arenas.types)
    if not exp_t.is_valid() or Int(exp_t.raw) >= Int(dm.arenas.types.count()):
        return
    if case .ref_type(ie_d, _, _) = dm.arenas.types.get(exp_t).kind:
        exp_t = pre_align_param(ie_d, dm.arenas.types)
    if not exp_t.is_valid() or Int(exp_t.raw) >= Int(dm.arenas.types.count()):
        return
    var pack_pe = ParamExprId.INVALID
    match dm.arenas.types.get(exp_t).kind:
        case .struct_type(sd_r, psp_d):
            var sd_u = unwrap_import_decl_fast(dm, sd_r)
            if (
                dm.arenas.decls.is_valid_id(sd_u)
                and dm.arenas.std_symbols.is_kind(sd_u, StdSymbolKind.tuple)
                and not psp_d.is_empty()
            ):
                var pv_d = dm.arenas.types.param_slice_view(psp_d)
                if len(pv_d) == 1:
                    pack_pe = pv_d[0]
        case _:
            return
    if not pack_pe.is_valid():
        return
    var cur_pe = unwrap_upcast_downcast_pe(dm, pack_pe)
    for _ in range(4):
        if not cur_pe.is_valid() or Int(cur_pe.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            break
        match dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]:
            case .unpacked(inner_u):
                cur_pe = unwrap_upcast_downcast_pe(dm, inner_u)
            case .struct_extract(inner_u, _, _) | .struct_extract_named(
                inner_u, _, _
            ):
                cur_pe = unwrap_upcast_downcast_pe(dm, inner_u)
            case .value(.symbolic_param_expr(inner_u)):
                cur_pe = unwrap_upcast_downcast_pe(dm, inner_u)
            case _:
                break
    var slot_idx = -1
    if cur_pe.is_valid() and Int(cur_pe.raw) < len(dm.arenas.param_exprs.nodes):
        match dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]:
            case .param_decl_ref(pd_p, _):
                slot_idx = _find_slot_idx_in_active_env(
                    pd_p, st.active_slots, st.active_env, dm
                )
            case .param_index_ref(_, pi_p, _):
                var cand_si = hdr.n_s + Int(
                    pi_p
                ) if hdr.needs_struct_inf else Int(pi_p)
                if cand_si >= 0 and cand_si < len(st.active_slots):
                    slot_idx = cand_si
            case _:
                pass
    if slot_idx < 0 or slot_idx >= len(st.active_slots):
        return
    if st.active_slots[slot_idx].state != ParamSlotState.unbound:
        return
    var slot_tid = st.active_slots[slot_idx].spec.base.type_id
    if st.active_slots[
        slot_idx
    ].spec.passing_mode != ParamPassingMode.variadic_types and not is_typelist_type(
        dm, slot_tid
    ):
        return
    # For `.mojo_source` functions, verify the AST default expression is `()`.
    if not hdr.is_mojoc and dm.arenas.decls.is_valid_id(hdr.eff_fn_decl):
        var ref_opt = dm.decl_ast_ref.find(hdr.eff_fn_decl)
        if case .some(aref) = ref_opt:
            var fid = aref[0]
            var sid = aref[1]
            if dm.files.has_file(fid):
                var aidx = dm.files.entries[Int(fid.raw)].ast_idx
                if aidx != 0xFFFF_FFFF and Int(aidx) < len(dm.files.asts):
                    var fn_skind = dm.files.asts[Int(aidx)].get_stmt(sid).kind
                    if case .def_decl(ddi) = fn_skind:
                        var dd = dm.files.asts[Int(aidx)].get_def_decl(ddi)
                        var av = dm.files.asts[Int(aidx)].view_params(
                            dd.sig.args
                        )
                        var arg_name = hdr.eff_args[ai].base.name_sym
                        var matched_empty_tup = False
                        for avi in range(len(av)):
                            if av[avi].name_sym == arg_name:
                                var de = av[avi].default_expr
                                if de.is_valid():
                                    var deu = dm.files.asts[
                                        Int(aidx)
                                    ].unwrap_parens(de)
                                    if deu.is_valid():
                                        if case .tuple_lit(tsp_e) = (
                                            dm.files.asts[Int(aidx)]
                                            .get_expr(deu)
                                            .kind
                                        ):
                                            if tsp_e.is_empty():
                                                matched_empty_tup = True
                                break
                        if not matched_empty_tup:
                            return
    st.active_slots[slot_idx].value = PValue.param_list_val(
        _canonical_param_list_val_elem_tid_ov(slot_tid, True, dm),
        SliceSpan.EMPTY,
    )
    st.active_slots[slot_idx].state = ParamSlotState.bound_default


@inline(.never)
def _eval_cand_rematch_struct_default_args(
    hdr: CandidateHeader,
    allow_imp: Bool,
    deferred_s_args: List[Tuple[Int, CValue, TypeId, TypeId]],
    mut st: CandidateShiftState,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Materializes independent defaulted struct slots (e.g. `TileTensor.Engine = DefaultEngine[1]`)
    and re-matches Pass-1 deferred/inconclusive runtime args (e.g. `storage: Self.Engine.StorageType[...]`)
    so remaining struct params (`dtype`, `origin`, `mut`, `address_space`) are inferred.
    """
    if not (st.shift_ok and hdr.needs_struct_inf and len(deferred_s_args) > 0):
        return
    var s_slice = List[ParamInfSlot](capacity=hdr.n_s)
    for si in range(min(hdr.n_s, len(st.active_slots))):
        s_slice.append(st.active_slots[si].copy())
    var bound_any_s_def = False
    for si in range(len(s_slice)):
        if (
            s_slice[si].state != ParamSlotState.unbound
            or not s_slice[si].spec.base.has_default
        ):
            continue
        var def_pv = Optional[PValue](None)
        var de_pe = s_slice[si].spec.base.default_expr
        if de_pe.is_valid() and Int(de_pe.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .value(dv_lit) = dm.arenas.param_exprs.nodes[
                Int(de_pe.raw)
            ]:
                def_pv = dv_lit
            else:
                var _sp_def = diag.begin_spec_scope()
                var def_memo = ApplyInlinerMemo()
                var ev_def = eval_param_expr_with_inliner(
                    de_pe,
                    solver.eval_ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    def_memo,
                    diag,
                    call_span,
                    emit_div_zero_error=False,
                )
                diag.end_spec_scope_rollback(_sp_def)
                if ev_def.kind == EvalOutcomeKind.folded:
                    def_pv = ev_def.value
        if not def_pv:
            def_pv = _try_eval_mojo_source_slot_default_ov(
                hdr.struct_decl, si, s_slice, solver, dm, diag, call_span
            )
        if case .some(dpv) = def_pv:
            var dpv_ok = True
            match dpv:
                case .error_pval(_) | .ellipsis_val():
                    dpv_ok = False
                case .symbolic_param_expr(spe_d):
                    if spe_d.is_valid() and Int(spe_d.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(spe_d.raw)]:
                            case .param_decl_ref(_, _) | .param_index_ref(
                                _, _, _
                            ):
                                dpv_ok = False
                            case _:
                                pass
                case _:
                    pass
            if dpv_ok:
                s_slice[si].value = dpv
                s_slice[si].state = ParamSlotState.bound_default
                st.active_slots[si].value = dpv
                st.active_slots[si].state = ParamSlotState.bound_default
                bound_any_s_def = True
    if not bound_any_s_def:
        return
    for di in range(len(deferred_s_args)):
        var dai = deferred_s_args[di][0]
        var da_cv = deferred_s_args[di][1].copy()
        var da_tid = deferred_s_args[di][2]
        var da_exp_raw = deferred_s_args[di][3]
        var re_exp = _subst_active_slots_into_type(
            da_exp_raw,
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
        re_exp = subst_mojoc_base_type_params(re_exp, st.sub_self_tid, dm)
        re_exp = _subst_trait_method_self_if_needed(
            re_exp, hdr.eff_fn_decl, hdr.eff_os_self, dm
        )
        re_exp = _normalize_expected_arg_type(
            re_exp,
            hdr.is_mojoc,
            st.n_fpdecls >= st.n_slots,
            solver,
            dm,
            diag,
            call_span,
        )
        var arg_allow_imp = (
            allow_imp
            and hdr.eff_args[dai].base.convention != ArgConvention.mut
            and hdr.eff_args[dai].base.convention != ArgConvention.out
        )
        var rmr = _match_single_call_arg(
            da_cv,
            da_tid,
            re_exp,
            st.active_slots,
            st.active_env,
            matcher,
            hook,
            hdr.struct_decl,
            hdr.needs_struct_inf,
            hdr.n_s,
            arg_allow_imp,
            hdr.allow_nested_imp,
            False,
            True,
            -1,
            st.cand_imp_checks,
            solver,
            dm,
            diag,
            call_span,
        )
        if not rmr[0]:
            st.shift_fail.fail_diag = rmr[6]
            if rmr[6].is_valid():
                st.shift_fail.failure_reason = String("poisoned argument")
            elif _is_trait_target_type_ov(re_exp, dm):
                st.shift_fail.fail_kind = CandidateFailKind.trait_bound
                st.shift_fail.failure_reason = _format_trait_not_impl_reason(
                    dm,
                    "argument type",
                    _format_type_for_diag_rich(dm, da_tid),
                    re_exp,
                )
            else:
                st.shift_fail.fail_kind = CandidateFailKind.arg_type_mismatch
                st.shift_fail.failure_reason = _format_arg_type_mismatch_reason(
                    dm, da_tid, re_exp
                )
            st.shift_ok = False
            break
        st.imp_cost += rmr[3]
        st.conv_cost += rmr[4]
        st.pbind_count += rmr[5]


@inline(.never)
def _eval_cand_match_runtime_args(
    hdr: CandidateHeader,
    os: OverloadSet,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut st: CandidateShiftState,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Stage 2: Matches runtime operands via unified `_match_single_call_arg`.
    """
    st.has_unbound_default_fn_slot = False
    if st.shift_ok and not hdr.needs_struct_inf:
        for udi in range(len(st.active_slots)):
            if (
                st.active_slots[udi].state == ParamSlotState.unbound
                and st.active_slots[udi].spec.base.has_default
            ):
                st.has_unbound_default_fn_slot = True
                break
    var has_unbound_def_s_slot = False
    if st.shift_ok and hdr.needs_struct_inf:
        for udi_s in range(min(hdr.n_s, len(st.active_slots))):
            if (
                st.active_slots[udi_s].state == ParamSlotState.unbound
                and st.active_slots[udi_s].spec.base.has_default
            ):
                has_unbound_def_s_slot = True
                break
    var deferred_s_args = List[Tuple[Int, CValue, TypeId, TypeId]]()
    var allow_imp = os.syntax != CallSyntax.implicit_convert
    if not st.shift_ok:
        return
    for ai in range(len(hdr.eff_args)):
        if ai >= len(hdr.a_assign.slot_operand_indices):
            continue
        ref op_idxs = hdr.a_assign.slot_operand_indices[ai]
        if len(op_idxs) == 0 and hdr.eff_args[ai].base.has_default:
            _try_bind_omitted_empty_tuple_pack_default(ai, hdr, st, dm)
            continue
        var pack_res = _eval_cand_pack_variadic_runtime_arg(
            ai,
            op_idxs,
            hdr,
            runtime_arg_operands,
            st,
            solver,
            dm,
            diag,
            call_span,
        )
        if pack_res[0]:
            if not st.shift_ok:
                break
            continue
        var v_elem_override = pack_res[1]

        var arg_counted_implicit_ref = False
        for ii in range(len(op_idxs)):
            var oi = op_idxs[ii]
            if oi < 0 or oi >= len(runtime_arg_operands):
                continue
            var ext = _extract_call_arg_cvalue_and_tid(
                runtime_arg_operands[oi],
                hdr.eff_args[ai].base.convention,
                st.conv_cost,
                synth_ov_pval=True,
                solver=solver,
                dm=dm,
                diag=diag,
                call_span=call_span,
            )
            if not ext[0]:
                st.shift_fail.fail_diag = ext[3]
                st.shift_fail.failure_reason = ext[4]
                st.shift_ok = False
                break
            if not ext[2].is_valid():
                continue
            var a_cv = ext[1].copy()
            var a_tid = ext[2]

            var exp_raw = (
                v_elem_override if v_elem_override.is_valid() else hdr.eff_args[
                    ai
                ].base.type_id
            )
            var exp_c = pre_align_param(exp_raw, dm.arenas.types)
            if (
                (
                    hdr.is_mojoc
                    or hdr.eff_args[ai].base.convention == ArgConvention.ref_arg
                )
                and exp_c.is_valid()
                and Int(exp_c.raw) < Int(dm.arenas.types.count())
            ):
                if case .ref_type(ie, oe, _) = dm.arenas.types.get(exp_c).kind:
                    var ie_c = ie
                    var oe_c = oe
                    var ref_bind = _bind_origin_slot_from_ref_type(
                        oe_c,
                        hdr.eff_args[ai].base.convention,
                        hdr.is_mojoc,
                        a_cv,
                        hdr.needs_struct_inf,
                        hdr.n_s,
                        st.active_slots,
                        st.active_env,
                        dm,
                        allow_imm_defer=(
                            len(os.fn_decls.view(ImmSpan(solver.m4.decl_pool)))
                            == 1
                        ),
                    )
                    if not ref_bind[0]:
                        st.shift_fail.failure_reason = String(
                            "argument convention mismatch"
                        )
                        st.shift_ok = False
                        break
                    if ref_bind[2] >= 0:
                        var df_slot = (
                            ref_bind[2]
                            - hdr.n_s if hdr.needs_struct_inf else ref_bind[2]
                        )
                        if df_slot >= 0:
                            st.deferred_mut_ref_fn_slots.append(df_slot)
                    if ref_bind[1] and not arg_counted_implicit_ref:
                        st.pbind_count += 1
                        arg_counted_implicit_ref = True
                    exp_raw = ie_c

            var exp_t = exp_raw
            if dm.arenas.decls.is_valid_id(hdr.struct_decl):
                exp_t = _subst_active_slots_into_type(
                    exp_raw,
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
                ) if hdr.needs_struct_inf else _substitute_type_with_struct_and_fn(
                    exp_raw,
                    st.sub_self_tid,
                    hdr.struct_decl,
                    st.sub_struct_pspan,
                    hdr.eff_fn_decl,
                    List[ParamExprId](),
                    dm,
                    diag,
                    call_span,
                    fn_scope_resolved=False,
                )
                exp_t = subst_mojoc_base_type_params(exp_t, st.sub_self_tid, dm)
            exp_t = _subst_trait_method_self_if_needed(
                exp_t, hdr.eff_fn_decl, hdr.eff_os_self, dm
            )
            exp_t = _eval_cand_apply_bound_fn_slots_to_exp(
                exp_t, ai, hdr, st, solver, dm, diag, call_span
            )
            exp_t = _normalize_expected_arg_type(
                exp_t,
                hdr.is_mojoc,
                st.n_fpdecls >= st.n_slots,
                solver,
                dm,
                diag,
                call_span,
            )
            var norm_a_tid = _normalize_variadic_struct_type_ov(a_tid, dm)
            var arg_allow_imp = (
                allow_imp
                and hdr.eff_args[ai].base.convention != ArgConvention.mut
                and hdr.eff_args[ai].base.convention != ArgConvention.out
            )
            var imp_chk_before = len(st.cand_imp_checks)
            var mr = _match_single_call_arg(
                a_cv,
                norm_a_tid,
                exp_t,
                st.active_slots,
                st.active_env,
                matcher,
                hook,
                hdr.struct_decl,
                hdr.needs_struct_inf,
                hdr.n_s,
                arg_allow_imp,
                hdr.allow_nested_imp,
                st.has_unbound_default_fn_slot,
                False,
                -1,
                st.cand_imp_checks,
                solver,
                dm,
                diag,
                call_span,
            )
            if not mr[0]:
                st.shift_fail.fail_diag = mr[6]
                if mr[6].is_valid():
                    st.shift_fail.failure_reason = String("poisoned argument")
                elif _is_trait_target_type_ov(exp_t, dm):
                    st.shift_fail.fail_kind = CandidateFailKind.trait_bound
                    st.shift_fail.failure_reason = (
                        _format_trait_not_impl_reason(
                            dm,
                            "argument type",
                            _format_type_for_diag_rich(dm, norm_a_tid),
                            exp_t,
                        )
                    )
                else:
                    st.shift_fail.fail_kind = (
                        CandidateFailKind.arg_type_mismatch
                    )
                    st.shift_fail.failure_reason = (
                        _format_arg_type_mismatch_reason(dm, norm_a_tid, exp_t)
                    )
                st.shift_ok = False
                break
            if mr[1]:
                st.any_inconclusive = True
            if mr[2]:
                st.any_deferred_for_default = True
            st.imp_cost += mr[3]
            st.conv_cost += mr[4]
            st.pbind_count += mr[5]
            if st.has_unbound_default_fn_slot:
                st.deferred_def_args.append(
                    _DeferredDefArg(
                        a_cv.copy(),
                        norm_a_tid,
                        exp_t,
                        imp_chk_before if len(st.cand_imp_checks)
                        > imp_chk_before else -1,
                        mr[1],
                        mr[2],
                    )
                )
            elif has_unbound_def_s_slot and (mr[1] or mr[2]):
                deferred_s_args.append((ai, a_cv.copy(), norm_a_tid, exp_raw))
        if not st.shift_ok:
            break
    if st.shift_ok and has_unbound_def_s_slot and len(deferred_s_args) > 0:
        _eval_cand_rematch_struct_default_args(
            hdr,
            allow_imp,
            deferred_s_args,
            st,
            matcher,
            hook,
            solver,
            dm,
            diag,
            call_span,
        )


@inline(.never)
def _eval_cand_match_self_and_ctor_out(
    hdr: CandidateHeader,
    mut st: CandidateShiftState,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    call_expr: ExprId = ExprId.INVALID,
):
    """Matches `f_args[0]` (`self`) origin & struct params against receiver, and
    matches constructor `out self` return type against target struct type."""
    if (
        st.shift_ok
        and hdr.strip_self
        and st.cur_eff_self_tid.is_valid()
        and len(hdr.f_args) > 0
        and hdr.f_args[0].name_sym == StringInterner.SYM_SELF
        and not hdr.needs_struct_inf
    ):
        var s0_t = pre_align_param(hdr.f_args[0].type_id, dm.arenas.types)
        var s0_inner = s0_t
        if s0_t.is_valid() and Int(s0_t.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(sie, s0_oid, _) = dm.arenas.types.get(s0_t).kind:
                s0_inner = sie
                if s0_oid.is_valid() and Int(s0_oid.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    var bind_oid = hdr.rec_oid if hdr.rec_oid.is_valid() else dm.arenas.origins.intern_untracked_origin(
                        OriginMutability.mut() if hdr.rec_is_mut else OriginMutability.imm()
                    )
                    var o_si = -1
                    match dm.arenas.origins.get(s0_oid):
                        case .param_decl_ref(opd, _):
                            o_si = _find_slot_idx_in_active_env(
                                opd, st.active_slots, st.active_env, dm
                            )
                        case .param_index_ref(_, oidx, _):
                            if Int(oidx) < len(st.active_slots):
                                o_si = Int(oidx)
                        case _:
                            pass
                    if (
                        o_si >= 0
                        and st.active_slots[o_si].state
                        == ParamSlotState.unbound
                    ):
                        st.active_slots[o_si].value = PValue.origin_val(
                            bind_oid
                        )
                        st.active_slots[
                            o_si
                        ].state = ParamSlotState.bound_inferred
                var rec_as_pe = ParamExprId.INVALID
                var walk_oid_as = hdr.rec_oid
                for _ in range(8):
                    if not walk_oid_as.is_valid() or Int(
                        walk_oid_as.raw
                    ) >= Int(dm.arenas.origins.count()):
                        break
                    match dm.arenas.origins.get(walk_oid_as):
                        case .param_decl_ref(rec_vd_as, _):
                            if case .some(found_as_pe) = (
                                solver.m4.decl_addr_space.find(rec_vd_as)
                            ):
                                rec_as_pe = found_as_pe
                            break
                        case .origin_field(in_o_as, _, _, _) | .origin_element(
                            in_o_as, _, _
                        ) | .interior_origin(in_o_as, _, _) | .origin_mut_cast(
                            _, in_o_as
                        ) | .origin_subtree(
                            in_o_as, _
                        ):
                            walk_oid_as = in_o_as
                        case _:
                            break
                if (
                    not rec_as_pe.is_valid()
                    and call_expr.is_valid()
                    and call_span.file.is_valid()
                    and dm.files.has_file(call_span.file)
                ):
                    var c_ai_as = dm.files.entries[
                        Int(call_span.file.raw)
                    ].ast_idx
                    if c_ai_as != 0xFFFF_FFFF and Int(c_ai_as) < len(
                        dm.files.asts
                    ):
                        if case .call(ce_as, _) = (
                            dm.files.asts[Int(c_ai_as)].get_expr(call_expr).kind
                        ):
                            var cu_as = dm.files.asts[
                                Int(c_ai_as)
                            ].unwrap_parens(ce_as)
                            if cu_as.is_valid():
                                var cu_as_k = (
                                    dm.files.asts[Int(c_ai_as)]
                                    .get_expr(cu_as)
                                    .kind
                                )
                                if case .subscript(sub_as_b, _) = cu_as_k:
                                    cu_as = dm.files.asts[
                                        Int(c_ai_as)
                                    ].unwrap_parens(sub_as_b)
                                    if cu_as.is_valid():
                                        cu_as_k = (
                                            dm.files.asts[Int(c_ai_as)]
                                            .get_expr(cu_as)
                                            .kind
                                        )
                                if case .attr_ref(rec_b_as, _, _) = cu_as_k:
                                    var rec_bu_as = dm.files.asts[
                                        Int(c_ai_as)
                                    ].unwrap_parens(rec_b_as)
                                    if case .some(eas_pe) = (
                                        solver.m4.expr_addr_space.find(
                                            rec_bu_as
                                        )
                                    ):
                                        rec_as_pe = eas_pe
                if rec_as_pe.is_valid():
                    var as_si = -1
                    for asi_k in range(len(st.active_slots)):
                        if (
                            st.active_slots[asi_k].state
                            != ParamSlotState.unbound
                        ):
                            continue
                        var as_pt = pre_align_param(
                            st.active_slots[asi_k].spec.base.type_id,
                            dm.arenas.types,
                        )
                        if as_pt.is_valid() and Int(as_pt.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(as_psd_r, _) = (
                                dm.arenas.types.get(as_pt).kind
                            ):
                                var as_psd = unwrap_import_decl_fast(
                                    dm, as_psd_r
                                )
                                if dm.arenas.std_symbols.is_kind(
                                    as_psd, StdSymbolKind.address_space
                                ):
                                    as_si = asi_k
                                    break
                    if as_si >= 0:
                        var as_bind_pv = PValue.symbolic_param_expr(rec_as_pe)
                        if Int(rec_as_pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(as_v) = dm.arenas.param_exprs.nodes[
                                Int(rec_as_pe.raw)
                            ]:
                                as_bind_pv = as_v
                        st.active_slots[as_si].value = as_bind_pv
                        st.active_slots[
                            as_si
                        ].state = ParamSlotState.bound_inferred
        var s0_sub = _substitute_type_with_struct_and_fn(
            s0_inner,
            st.cur_eff_self_tid,
            hdr.struct_decl,
            st.eff_struct_pspan,
            hdr.eff_fn_decl,
            List[ParamExprId](),
            dm,
            diag,
            call_span,
            fn_scope_resolved=False,
        )
        var eff_s0_res = resolve_type_projection_sema(
            st.cur_eff_self_tid, solver, dm, diag, call_span
        )
        var s0_sub_res = resolve_type_projection_sema(
            s0_sub, solver, dm, diag, call_span
        )
        var s0_mres = matcher.match_types_with_slots(
            eff_s0_res,
            s0_sub_res,
            st.active_slots,
            st.active_env,
            hook,
            solver,
            dm,
            diag,
            call_span,
            allow_implicit=False,
            is_speculative=True,
        )
        var s0_matched = True
        if case .failed() = s0_mres.outcome:
            s0_matched = False
        elif case .poisoned(_) = s0_mres.outcome:
            s0_matched = False
        if not s0_matched:
            _ = align_struct_param_slots_env(
                eff_s0_res,
                s0_sub_res,
                st.active_slots,
                st.active_env,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
            )

    st.ctor_raw_out_tid = hdr.fn_ret_tid
    if hdr.is_ctor_call and (
        not st.ctor_raw_out_tid.is_valid()
        or is_std_none_or_none_struct_type(dm, st.ctor_raw_out_tid)
    ):
        for fai_o in range(len(hdr.f_args)):
            if hdr.f_args[fai_o].name_sym == StringInterner.SYM_SELF and (
                hdr.f_args[fai_o].convention == ArgConvention.out
                or Int(fai_o) == Int(hdr.fmeta.named_out_arg_idx)
            ):
                st.ctor_raw_out_tid = hdr.f_args[fai_o].type_id
                break
    if (
        st.shift_ok
        and hdr.is_ctor_call
        and dm.arenas.decls.is_valid_id(hdr.struct_decl)
    ):
        var ctor_ret = resolve_type_projection_sema(
            st.ctor_raw_out_tid, solver, dm, diag, call_span
        )
        if case .some(ct_tup) = _extract_struct_type_and_params(
            dm.arenas.types, ctor_ret
        ):
            if ct_tup[0] == hdr.struct_decl:
                if hdr.needs_struct_inf and st.sub_self_tid.is_valid():
                    var sub_cr = resolve_type_projection_sema(
                        _subst_active_slots_into_type(
                            ctor_ret,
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
                        ),
                        solver,
                        dm,
                        diag,
                        call_span,
                    )
                    _ = matcher.match_types_with_slots(
                        sub_cr,
                        st.sub_self_tid,
                        st.active_slots,
                        st.active_env,
                        hook,
                        solver,
                        dm,
                        diag,
                        call_span,
                        allow_implicit=False,
                        is_speculative=True,
                    )
                elif st.cur_eff_self_tid.is_valid():
                    var sub_ctor_ret = _substitute_type_with_struct_and_fn(
                        ctor_ret,
                        st.cur_eff_self_tid,
                        hdr.struct_decl,
                        st.eff_struct_pspan,
                        hdr.eff_fn_decl,
                        List[ParamExprId](),
                        dm,
                        diag,
                        call_span,
                        fn_scope_resolved=False,
                    )
                    var pre_out_unbound_def = List[Bool](
                        capacity=len(st.active_slots)
                    )
                    for osui in range(len(st.active_slots)):
                        pre_out_unbound_def.append(
                            st.active_slots[osui].state
                            == ParamSlotState.unbound
                            and st.active_slots[osui].spec.base.has_default
                        )
                    _ = matcher.match_types_with_slots(
                        resolve_type_projection_sema(
                            st.cur_eff_self_tid, solver, dm, diag, call_span
                        ),
                        resolve_type_projection_sema(
                            sub_ctor_ret, solver, dm, diag, call_span
                        ),
                        st.active_slots,
                        st.active_env,
                        hook,
                        solver,
                        dm,
                        diag,
                        call_span,
                        allow_implicit=False,
                        is_speculative=True,
                    )
                    for osui in range(len(pre_out_unbound_def)):
                        if (
                            pre_out_unbound_def[osui]
                            and st.active_slots[osui].state
                            == ParamSlotState.bound_inferred
                        ):
                            st.active_slots[
                                osui
                            ].state = ParamSlotState.bound_default


@inline(.never)
def _eval_cand_recheck_deferred_exp_params(
    hdr: CandidateHeader,
    mut st: CandidateShiftState,
    mut matcher: ParamMatcher,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Re-checks explicit param slots whose expected type depended on params bound by runtime args.
    """
    if not (st.shift_ok and len(st.deferred_exp_param_checks) > 0):
        return
    for dei in range(len(st.deferred_exp_param_checks)):
        var dsi = st.deferred_exp_param_checks[dei][0]
        var d_act2 = st.deferred_exp_param_checks[dei][1]
        var d_exp_raw2 = st.deferred_exp_param_checks[dei][2]
        var d_exp_sub2 = d_exp_raw2
        if hdr.needs_struct_inf:
            d_exp_sub2 = _subst_active_slots_into_type(
                d_exp_raw2,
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
        else:
            if dm.arenas.decls.is_valid_id(hdr.struct_decl):
                d_exp_sub2 = _substitute_type_with_struct_and_fn(
                    d_exp_raw2,
                    st.sub_self_tid,
                    hdr.struct_decl,
                    st.sub_struct_pspan,
                    hdr.eff_fn_decl,
                    List[ParamExprId](),
                    dm,
                    diag,
                    call_span,
                    fn_scope_resolved=False,
                )
            d_exp_sub2 = _subst_active_slots_into_type(
                d_exp_sub2,
                DeclId.INVALID,
                0,
                hdr.eff_fn_decl,
                st.n_slots,
                st.active_slots,
                st.s_env,
                st.env,
                dm,
                diag,
                call_span,
            )
        var d_exp2 = resolve_type_projection_sema(
            d_exp_sub2,
            solver,
            dm,
            diag,
            call_span,
        )
        if is_origin_struct_type(dm, d_exp2) or is_typelist_type(dm, d_exp2):
            d_exp2 = unwrap_struct_generator_type(dm, d_exp2)
        var ct_p_hook2 = OverloadImplicitConvertHook(
            allow_chaining=False,
            check_body_asserts=hdr.check_body_asserts,
            is_comptime_param=True,
        )
        var dmres2 = matcher.match_types_with_slots(
            d_act2,
            d_exp2,
            st.active_slots,
            st.active_env,
            ct_p_hook2,
            solver,
            dm,
            diag,
            call_span,
            allow_implicit=True,
            is_speculative=True,
        )
        var d_ok2 = True
        if case .failed() = dmres2.outcome:
            d_ok2 = False
        elif case .poisoned(_) = dmres2.outcome:
            d_ok2 = False
        if not d_ok2:
            var da_c2 = pre_align_param(d_act2, dm.arenas.types)
            var de_c2 = pre_align_param(d_exp2, dm.arenas.types)
            if (
                da_c2.is_valid()
                and de_c2.is_valid()
                and Int(da_c2.raw) < Int(dm.arenas.types.count())
                and Int(de_c2.raw) < Int(dm.arenas.types.count())
            ):
                if case .origin_type(_) = dm.arenas.types.get(da_c2).kind:
                    if is_origin_struct_type(dm, de_c2):
                        d_ok2 = True
                elif case .origin_type(_) = dm.arenas.types.get(de_c2).kind:
                    if is_origin_struct_type(dm, da_c2):
                        d_ok2 = True
                elif is_origin_struct_type(dm, da_c2) and is_origin_struct_type(
                    dm, de_c2
                ):
                    var da_om2 = extract_origin_mut_from_type(dm, da_c2)
                    var de_om2 = extract_origin_mut_from_type(dm, de_c2)
                    if (
                        not da_om2
                        or not de_om2
                        or da_om2.value() == de_om2.value()
                        or (da_om2.value() and not de_om2.value())
                    ):
                        d_ok2 = True
        if not d_ok2:
            st.shift_fail.failure_reason = String(
                "explicit parameter type mismatch"
            )
            st.shift_fail.fail_kind = CandidateFailKind.arg_type_mismatch
            st.shift_ok = False
            break
        st.imp_cost += dmres2.num_implicit_conversions
        st.pbind_count += dmres2.num_param_bindings
        var exp_val_opt2: Optional[PValue] = None
        if hdr.needs_struct_inf and dsi < hdr.n_s:
            if dsi < len(st.s_exp_vals):
                exp_val_opt2 = st.s_exp_vals[dsi]
        else:
            var fn_si2 = dsi - hdr.n_s if hdr.needs_struct_inf else dsi
            if fn_si2 >= 0 and fn_si2 < len(st.p_assign.explicit_vals):
                exp_val_opt2 = st.p_assign.explicit_vals[fn_si2]
        st.active_slots[dsi].state = ParamSlotState.bound_explicit
        if case .some(ev2) = exp_val_opt2:
            st.active_slots[dsi].value = ev2
        else:
            var is_ts2 = _is_type_kind_spec_ov(
                dm, st.active_slots[dsi].spec.base.type_id
            )
            st.active_slots[dsi].value = PValue.type_val(
                d_act2
            ) if is_ts2 else PValue.struct_val(d_act2, SliceSpan.EMPTY)


@inline(.never)
def _eval_cand_revalidate_deferred_def_args(
    hdr: CandidateHeader,
    allow_imp: Bool,
    pre_def_unbound: List[Bool],
    mut st: CandidateShiftState,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Post-Stage-5 revalidation of runtime args deferred on unbound defaulted fn params.
    """
    if not (
        st.shift_ok
        and not hdr.needs_struct_inf
        and len(st.deferred_def_args) > 0
    ):
        return
    var any_bound_default = False
    for ufi in range(len(st.slots)):
        if (
            ufi < len(pre_def_unbound)
            and pre_def_unbound[ufi]
            and st.slots[ufi].state == ParamSlotState.bound_default
        ):
            any_bound_default = True
            break
    if not (any_bound_default or st.any_deferred_for_default):
        return
    var re_bound_fn_pes = List[ParamExprId](capacity=len(st.slots))
    var re_bound_fn_dmap = Dict[DeclId, ParamExprId]()
    var has_re_bound = False
    for bfi in range(len(st.slots)):
        var bpe = ParamExprId.INVALID
        if (
            st.slots[bfi].state != ParamSlotState.unbound
            and not st.slots[bfi].explicitly_unbound
            and bfi < len(st.resolved_fn_params)
            and st.resolved_fn_params[bfi].is_valid()
        ):
            var cand_bpe = st.resolved_fn_params[bfi]
            var is_ell_bpe = False
            if Int(cand_bpe.raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                    Int(cand_bpe.raw)
                ]:
                    is_ell_bpe = True
            if not is_ell_bpe:
                bpe = cand_bpe
                has_re_bound = True
                if case .some(bpd) = st.active_env.implicit_param_decls.find(
                    UInt32(bfi)
                ):
                    re_bound_fn_dmap[bpd] = bpe
        re_bound_fn_pes.append(bpe)
    if not has_re_bound and st.any_deferred_for_default:
        st.shift_fail.failure_reason = String("argument type mismatch")
        st.shift_fail.fail_kind = CandidateFailKind.arg_type_mismatch
        st.shift_ok = False
        return
    if not has_re_bound:
        return

    var re_slots = st.slots.copy()
    var still_inc = False
    for dai in range(len(st.deferred_def_args)):
        ref da = st.deferred_def_args[dai]
        var re_exp_t = _apply_partial_fn_slot_subst(
            da.exp_t,
            re_bound_fn_pes,
            re_bound_fn_dmap,
            dm,
            diag,
            call_span,
        )
        if re_exp_t == da.exp_t and not da.deferred_for_default:
            if da.was_inc:
                still_inc = True
            continue
        re_exp_t = _normalize_expected_arg_type(
            re_exp_t,
            hdr.is_mojoc,
            st.n_fpdecls >= st.n_slots,
            solver,
            dm,
            diag,
            call_span,
        )
        if (
            re_exp_t == da.exp_t
            or not re_exp_t.is_valid()
            or re_exp_t == dm.arenas.types.type_type()
        ):
            if da.deferred_for_default:
                st.shift_fail.failure_reason = String("argument type mismatch")
                st.shift_fail.fail_kind = CandidateFailKind.arg_type_mismatch
                st.shift_ok = False
                break
            if da.was_inc:
                still_inc = True
            continue
        var re_mr = _match_single_call_arg(
            da.a_cv,
            da.a_tid,
            re_exp_t,
            re_slots,
            st.env,
            matcher,
            hook,
            hdr.struct_decl,
            False,
            0,
            allow_imp,
            hdr.allow_nested_imp,
            False,
            True,
            da.imp_check_idx,
            st.cand_imp_checks,
            solver,
            dm,
            diag,
            call_span,
        )
        if not re_mr[0]:
            if _is_trait_target_type_ov(re_exp_t, dm):
                st.shift_fail.fail_kind = CandidateFailKind.trait_bound
                st.shift_fail.failure_reason = _format_trait_not_impl_reason(
                    dm,
                    "argument type",
                    _format_type_for_diag_rich(dm, da.a_tid),
                    re_exp_t,
                )
            else:
                st.shift_fail.fail_kind = CandidateFailKind.arg_type_mismatch
                st.shift_fail.failure_reason = _format_arg_type_mismatch_reason(
                    dm, da.a_tid, re_exp_t
                )
            st.shift_ok = False
            break
        if re_mr[1]:
            still_inc = True
        st.imp_cost += re_mr[3]
    if st.shift_ok:
        st.any_inconclusive = still_inc


@inline(.never)
def _eval_cand_finalize_fn_params_and_bounds(
    hdr: CandidateHeader,
    os: OverloadSet,
    has_runtime_args: Bool,
    mut st: CandidateShiftState,
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Runs Stage 3..6 fn param inference, post-Stage-5 revalidation, and struct/fn slot bounds checks.
    """
    st.resolved_fn_params = List[ParamExprId]()
    st.fn_pinf_success = True
    st.fn_pinf_unprovable = List[ConstraintId]()
    st.all_fn_bound = True
    if st.shift_ok:
        var pre_def_unbound = List[Bool](capacity=len(st.slots))
        for ufi in range(len(st.slots)):
            pre_def_unbound.append(
                st.slots[ufi].state == ParamSlotState.unbound
            )
        var fn_pinf = _run_staged_param_inf_with_sym_defaults(
            st.slots,
            st.env,
            hdr.eff_fn_decl,
            ImmSpan(st.p_assign.explicit_vals),
            ImmSpan(st.p_assign.explicit_exprs),
            ImmSpan(st.p_assign.explicit_types),
            ImmSpan(st.p_assign.explicitly_unbound),
            st.p_assign.binding_mode,
            has_runtime_args,
            allow_sym_default_retry=True,
            solver=solver,
            dm=dm,
            diag=diag,
            call_span=call_span,
        )
        st.resolved_fn_params = fn_pinf.resolved_params.copy()
        st.fn_pinf_success = fn_pinf.success
        st.fn_pinf_unprovable = fn_pinf.unprovable_constraints.copy()
        st.all_fn_bound = _all_resolved_pes_valid(
            st.resolved_fn_params, st.n_slots
        )
        if not st.fn_pinf_success and not (
            st.all_fn_bound and len(st.fn_pinf_unprovable) > 0
        ):
            st.shift_fail.failure_reason = String(
                "could not infer required generic parameter"
            )
            st.shift_ok = False
        _eval_cand_revalidate_deferred_def_args(
            hdr,
            os.syntax != CallSyntax.implicit_convert,
            pre_def_unbound,
            st,
            matcher,
            hook,
            solver,
            dm,
            diag,
            call_span,
        )

    if (
        st.shift_ok
        and hdr.is_ctor_call
        and dm.arenas.decls.is_valid_id(hdr.struct_decl)
        and not st.eff_struct_pspan.is_empty()
    ):
        var sb_chk = check_struct_param_trait_bounds_kind(
            hdr.struct_decl, st.eff_struct_pspan, solver, dm, diag, call_span
        )
        if not sb_chk[0]:
            st.shift_fail.failure_reason = sb_chk[1]
            st.shift_fail.fail_kind = sb_chk[2]
            st.shift_ok = False
    if st.shift_ok and len(st.pspecs) > 0 and len(st.resolved_fn_params) > 0:
        var eff_fn_pspecs = st.pspecs.copy()
        if (
            dm.arenas.decls.is_valid_id(hdr.struct_decl)
            and not st.eff_struct_pspan.is_empty()
        ):
            var self_st_tid = dm.arenas.types.intern(
                TypeKind.struct_type(hdr.struct_decl, st.eff_struct_pspan)
            )
            for psi_f in range(len(eff_fn_pspecs)):
                var orig_bt_f = eff_fn_pspecs[psi_f].base.type_id
                if orig_bt_f.is_valid() and not is_origin_struct_type(
                    dm, orig_bt_f
                ):
                    var sub_bt_f = _substitute_type_with_struct_and_fn(
                        orig_bt_f,
                        self_st_tid,
                        hdr.struct_decl,
                        st.eff_struct_pspan,
                        hdr.eff_fn_decl,
                        List[ParamExprId](),
                        dm,
                        diag,
                        call_span,
                        fn_scope_resolved=False,
                    )
                    if sub_bt_f.is_valid() and sub_bt_f != orig_bt_f:
                        var b_sp = eff_fn_pspecs[psi_f].base
                        eff_fn_pspecs[psi_f] = M3FnParamSpec(
                            FnParamSpec(
                                b_sp.name_sym,
                                sub_bt_f,
                                b_sp.convention,
                                b_sp.passing,
                                b_sp.has_default,
                                b_sp.default_expr,
                            ),
                            eff_fn_pspecs[psi_f].passing_mode,
                        )
        var fb_chk = check_param_slot_bounds_and_types_kind(
            ImmSpan(eff_fn_pspecs),
            ImmSpan(st.resolved_fn_params),
            ImmSpan(st.p_assign.explicit_types),
            solver,
            dm,
            diag,
            call_span,
            target_decl=hdr.eff_fn_decl,
            skip_origin_mut_slots=st.deferred_mut_ref_fn_slots.copy(),
        )
        if not fb_chk[0]:
            st.shift_fail.failure_reason = fb_chk[1]
            st.shift_fail.fail_kind = fb_chk[2]
            st.shift_ok = False


@inline(.never)
def _eval_cand_eval_single_shift(
    p_shift: Int,
    hdr: CandidateHeader,
    os: OverloadSet,
    explicit_param_operands_empty: Bool,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    fail_eval: CandidateEval,
    rec_cv: Optional[CValue],
    mut matcher: ParamMatcher,
    mut hook: OverloadImplicitConvertHook,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[UInt8, CandidateEval]:
    """Runs the 6-stage evaluation pipeline for one `p_shift`.
    Returns `(0, _)` if skipped, `(1, shift_fail)` if failed, `(2, win_eval)` if matched.
    """
    var pspecs = hdr.base_pspecs.copy()
    if p_shift > 0:
        var marked = 0
        for pi in range(len(pspecs)):
            if marked >= p_shift:
                break
            if (
                pspecs[pi].passing_mode == ParamPassingMode.pos_or_kw
                or pspecs[pi].passing_mode == ParamPassingMode.pos_only
            ) and not pspecs[pi].base.has_default:
                pspecs[pi].passing_mode = ParamPassingMode.infer_only
                marked += 1
        if marked < p_shift:
            return (UInt8(0), fail_eval.copy())

    var sh_tok: Optional[SolverTrialToken] = None
    if hdr.max_shift > 0:
        sh_tok = solver.begin_trial(diag)
    var st = CandidateShiftState(
        fail_eval.copy(),
        pspecs^,
        hdr.a_assign.copy(),
        hdr.struct_pspan,
        hdr.eff_self_tid,
        Int(hdr.fsig.param_decls.count),
        hdr.fn_ret_tid,
    )
    var has_rt = len(runtime_arg_operands) > 0
    _eval_cand_init_shift_params(hdr, st, solver, dm, diag, call_span)
    _eval_cand_build_active_slots(hdr, st, dm, diag, call_span)
    _eval_cand_match_self_receiver_annotation(
        hdr, rec_cv, st, matcher, hook, solver, dm, diag, call_span
    )
    _eval_cand_match_deferred_explicit_slots(
        hdr, has_rt, st, matcher, solver, dm, diag, call_span
    )
    _eval_cand_match_runtime_args(
        hdr,
        os,
        runtime_arg_operands,
        st,
        matcher,
        hook,
        solver,
        dm,
        diag,
        call_span,
    )
    _eval_cand_score_self_convention(hdr, rec_cv, st, dm)
    _eval_cand_match_self_and_ctor_out(
        hdr,
        st,
        matcher,
        hook,
        solver,
        dm,
        diag,
        call_span,
        call_expr=os.call_expr,
    )
    _eval_cand_recheck_deferred_exp_params(
        hdr, st, matcher, solver, dm, diag, call_span
    )
    _eval_cand_propagate_closure_trait_slots(
        hdr, st, solver, dm, diag, call_span
    )
    _eval_cand_copy_back_and_fill_origins(
        hdr, rec_cv, runtime_arg_operands, st, solver, dm, diag, call_span
    )
    _eval_cand_infer_unbound_struct_from_where(
        hdr, st, solver, dm, diag, call_span
    )
    _eval_cand_finalize_struct_params(
        hdr, has_rt, runtime_arg_operands, st, solver, dm, diag, call_span
    )
    _eval_cand_finalize_fn_params_and_bounds(
        hdr, os, has_rt, st, matcher, hook, solver, dm, diag, call_span
    )
    _eval_cand_check_where_and_out_self(
        hdr,
        explicit_param_operands_empty,
        runtime_arg_operands,
        st,
        solver,
        dm,
        diag,
        call_span,
    )
    if not st.shift_ok:
        if case .some(stok) = sh_tok:
            solver.rollback_trial(stok, diag)
        return (UInt8(1), st.shift_fail.copy())
    if case .some(stok) = sh_tok:
        solver.commit_trial(stok, diag)
    return (
        UInt8(2),
        _eval_cand_finalize_ret_type_and_plan(
            hdr, runtime_arg_operands, st, solver, dm, diag, call_span
        ),
    )


@inline(.never)
def _eval_cand_fn_pipeline(
    fn_decl: DeclId,
    is_implicit_ctor_flag: Bool,
    os: OverloadSet,
    explicit_param_operands: ImmSpan[CallOperand, _],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    check_body_asserts: Bool,
    rec_cv: Optional[CValue],
    allow_nested_imp: Bool,
) -> CandidateEval:
    """Prepares standard `fn_decl` candidate header and evaluates all `p_shift` alignments.
    """
    var fail_eval = CandidateEval(
        fn_decl,
        OverloadFitnessMetrics(
            OverloadValidity.invalid,
            0,
            False,
            0,
            0,
            False,
            is_implicit_ctor_flag,
        ),
        TypeId.INVALID,
        OriginId.INVALID,
        ValueCategory.rvalue,
        List[ParamExprId](),
        List[ConstraintId](),
        DiagId.INVALID,
        String(""),
        False,
        ConstraintId.INVALID,
        False,
        False,
        String(""),
    )
    var rec_is_mut = False
    var rec_oid = OriginId.INVALID
    var eff_os_self = TypeId.INVALID
    var struct_decl = DeclId.INVALID
    var struct_pspan = SliceSpan.EMPTY
    var s_pspecs = List[M3FnParamSpec]()
    var n_s = 0
    var struct_pspan_complete = False
    var eff_self_tid = TypeId.INVALID
    _init_cand_common_setup(
        fn_decl,
        False,
        is_implicit_ctor_flag,
        os,
        rec_cv,
        dm,
        fail_eval,
        rec_is_mut,
        rec_oid,
        eff_os_self,
        struct_decl,
        struct_pspan,
        s_pspecs,
        n_s,
        struct_pspan_complete,
        eff_self_tid,
    )
    var hdr_opt = _eval_cand_prepare_fn_header(
        fn_decl,
        is_implicit_ctor_flag,
        rec_is_mut,
        rec_oid,
        eff_os_self,
        struct_decl,
        struct_pspan,
        s_pspecs^,
        n_s,
        struct_pspan_complete,
        eff_self_tid,
        check_body_asserts,
        allow_nested_imp,
        os,
        explicit_param_operands,
        runtime_arg_operands,
        fail_eval,
        solver,
        dm,
        diag,
        call_span,
    )
    if not hdr_opt:
        return fail_eval^
    var hdr = hdr_opt.take()
    var hook = OverloadImplicitConvertHook(
        allow_chaining=False, check_body_asserts=check_body_asserts
    )
    var matcher = ParamMatcher()
    var first_fail_recorded = False
    var best_fail = fail_eval.copy()
    for p_shift in range(hdr.max_shift + 1):
        var sh_res = _eval_cand_eval_single_shift(
            p_shift,
            hdr,
            os,
            len(explicit_param_operands) == 0,
            runtime_arg_operands,
            fail_eval,
            rec_cv,
            matcher,
            hook,
            solver,
            dm,
            diag,
            call_span,
        )
        if sh_res[0] == 2:
            return sh_res[1].copy()
        if sh_res[0] == 1:
            if not first_fail_recorded or _fail_kind_specificity(
                sh_res[1].fail_kind
            ) > _fail_kind_specificity(best_fail.fail_kind):
                best_fail = sh_res[1].copy()
                first_fail_recorded = True
    return best_fail^


@inline(.never)
def _eval_one_trial_candidate(
    fn_decl: DeclId,
    is_synthesized_fieldwise: Bool,
    is_implicit_ctor_flag: Bool,
    fieldwise_args: ImmSpan[FnParamSpec, _],
    os: OverloadSet,
    explicit_param_operands: ImmSpan[CallOperand, _],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    rec_cv: Optional[CValue],
    allow_nested_imp: Bool,
) -> CandidateEval:
    """Evaluates one candidate inside a transactional `begin_trial`/`rollback_trial` and captures its plan.
    """
    var tok = solver.begin_trial(diag)
    var ev = OverloadResolver._evaluate_candidate(
        fn_decl,
        is_synthesized_fieldwise,
        is_implicit_ctor_flag,
        fieldwise_args,
        os,
        explicit_param_operands,
        runtime_arg_operands,
        solver,
        dm,
        diag,
        call_span,
        check_body_asserts=False,
        rec_cv=rec_cv,
        allow_nested_imp=allow_nested_imp,
    )
    _capture_trial_plan_onto_eval(ev, tok, os.scope, call_span, solver)
    solver.rollback_trial(tok, diag)
    return ev^


@inline(.never)
def _collect_and_eval_candidates(
    os: OverloadSet,
    explicit_param_operands: ImmSpan[CallOperand, _],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut fw_fields: List[FnParamSpec],
    mut syn_defaultable_idx: Int,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    rec_cv: Optional[CValue],
    allow_nested_imp: Bool,
) -> List[CandidateEval]:
    """Discovers all explicit, `@fieldwise_init`, and synthesized `Defaultable` candidates and evaluates each.
    """
    var cand_decls = List[DeclId]()
    if not os.fn_decls.is_empty():
        var dv = os.fn_decls.view(ImmSpan(solver.m4.decl_pool))
        for i in range(len(dv)):
            cand_decls.append(dv[i])

    var has_fw_init = False
    var fw_is_implicit = False
    var os_struct_decl = DeclId.INVALID
    _collect_type_call_candidates(
        os,
        cand_decls,
        has_fw_init,
        fw_is_implicit,
        fw_fields,
        os_struct_decl,
        solver,
        dm,
        diag,
        call_span,
    )

    var empty_fw_specs = List[FnParamSpec]()
    var evals = List[CandidateEval]()
    for ci in range(len(cand_decls)):
        evals.append(
            _eval_one_trial_candidate(
                cand_decls[ci],
                False,
                False,
                ImmSpan(empty_fw_specs),
                os,
                explicit_param_operands,
                runtime_arg_operands,
                solver,
                dm,
                diag,
                call_span,
                rec_cv,
                allow_nested_imp,
            )
        )

    if has_fw_init and (os.syntax == CallSyntax.type_call or fw_is_implicit):
        evals.append(
            _eval_one_trial_candidate(
                DeclId.INVALID,
                True,
                fw_is_implicit,
                ImmSpan(fw_fields),
                os,
                explicit_param_operands,
                runtime_arg_operands,
                solver,
                dm,
                diag,
                call_span,
                rec_cv,
                allow_nested_imp,
            )
        )

    syn_defaultable_idx = -1
    if _has_synthesized_defaultable_init(
        os,
        len(cand_decls),
        len(runtime_arg_operands),
        has_fw_init,
        len(fw_fields),
        os_struct_decl,
        solver,
        dm,
        diag,
        call_span,
    ):
        syn_defaultable_idx = len(evals)
        evals.append(
            _eval_one_trial_candidate(
                DeclId.INVALID,
                True,
                False,
                ImmSpan(empty_fw_specs),
                os,
                explicit_param_operands,
                runtime_arg_operands,
                solver,
                dm,
                diag,
                call_span,
                rec_cv,
                allow_nested_imp,
            )
        )
    return evals^


@inline(.never)
def _pick_winning_candidate_idx(
    evals: List[CandidateEval],
    best_idxs: List[UInt32],
    has_inc: Bool,
    syn_defaultable_idx: Int,
    fw_fields: List[FnParamSpec],
    os: OverloadSet,
    explicit_param_operands: ImmSpan[CallOperand, _],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    rec_cv: Optional[CValue],
    allow_nested_imp: Bool,
) -> Int:
    """Decides the unique winning candidate index via antisymmetric specificity,
    `.mojoc`/`where` tie-breaking, and `strict_uneval_apply` disambiguation."""
    var chosen_win_idx = -1
    if len(best_idxs) == 1:
        chosen_win_idx = Int(best_idxs[0])
    elif len(best_idxs) >= 2 and not has_inc:
        var spec_win = -1
        var spec_win_n = 0
        for bi in range(len(best_idxs)):
            var da = evals[Int(best_idxs[bi])].decl
            var beats_all_ov = True
            for bj in range(len(best_idxs)):
                if bi == bj:
                    continue
                var db = evals[Int(best_idxs[bj])].decl
                if not is_candidate_more_specific_antisymmetric(da, db, dm):
                    beats_all_ov = False
                    break
            if beats_all_ov:
                spec_win = Int(best_idxs[bi])
                spec_win_n += 1
        if spec_win_n == 1 and spec_win >= 0:
            chosen_win_idx = spec_win
    if chosen_win_idx < 0 and len(best_idxs) >= 2:
        var all_mojoc = True
        for bi in range(len(best_idxs)):
            var cdecl = evals[Int(best_idxs[bi])].decl
            if (
                not dm.arenas.decls.is_valid_id(cdecl)
                or dm.arenas.decls.get_entry(cdecl).source_kind
                != DeclOriginSource.mojoc_bytecode
            ):
                all_mojoc = False
                break
        var allow_tie_break = all_mojoc
        if not allow_tie_break and not has_inc:
            var distinct_imp_targets = _survivors_have_distinct_imp_targets(
                evals, best_idxs, dm
            )
            if not distinct_imp_targets:
                for bi in range(len(best_idxs)):
                    ref ev_b = evals[Int(best_idxs[bi])]
                    var cdecl = ev_b.decl
                    if (
                        not dm.arenas.decls.is_valid_id(cdecl)
                        or not dm.arenas.decls.has_signature(cdecl)
                        or dm.arenas.decls.get_signature(
                            cdecl
                        ).where_constraints.is_empty()
                    ):
                        continue
                    var has_non_lit_imp_chk = False
                    for ici in range(len(ev_b.imp_checks)):
                        var src_t_ic = ev_b.imp_checks[ici].src_cv.type_id
                        if not is_nonmaterializable_literal_type(dm, src_t_ic):
                            has_non_lit_imp_chk = True
                            break
                        var mat_t_ic = resolve_nonmaterializable_target_sema(
                            solver, dm, diag, src_t_ic, call_span
                        )
                        if pre_align_param(
                            ev_b.imp_checks[ici].dst_tid, dm.arenas.types
                        ) != pre_align_param(mat_t_ic, dm.arenas.types):
                            has_non_lit_imp_chk = True
                            break
                    if has_non_lit_imp_chk:
                        allow_tie_break = True
                        break
        if allow_tie_break:
            chosen_win_idx = Int(best_idxs[0])
            for bi in range(len(best_idxs)):
                var cdecl = evals[Int(best_idxs[bi])].decl
                if dm.arenas.decls.is_valid_id(
                    cdecl
                ) and dm.arenas.decls.has_signature(cdecl):
                    var ft_s = pre_align_param(
                        dm.arenas.decls.get_signature(cdecl).type_id,
                        dm.arenas.types,
                    )
                    if case .some(unp_s) = _unpack_fn_or_generator_sig(
                        dm.arenas.types, ft_s
                    ):
                        var fm_s = _fn_metadata_or_default(
                            dm.arenas.types, unp_s[3]
                        )
                        if not is_effectively_raising(fm_s, solver, dm):
                            chosen_win_idx = Int(best_idxs[bi])
                            break

    if (
        chosen_win_idx < 0
        and len(best_idxs) >= 2
        and not has_inc
        and not solver.strict_uneval_apply
    ):
        var empty_fw_specs = List[FnParamSpec]()
        var prev_sua = solver.strict_uneval_apply
        solver.strict_uneval_apply = True
        var strict_survivors = List[Int]()
        for bi in range(len(best_idxs)):
            ref b_ev = evals[Int(best_idxs[bi])]
            var s_tok = solver.begin_trial(diag)
            var s_ev = OverloadResolver._evaluate_candidate(
                b_ev.decl,
                b_ev.is_synthesized_fieldwise,
                b_ev.metrics.is_implicit_ctor,
                ImmSpan(fw_fields) if (
                    b_ev.is_synthesized_fieldwise
                    and Int(best_idxs[bi]) != syn_defaultable_idx
                ) else ImmSpan(empty_fw_specs),
                os,
                explicit_param_operands,
                runtime_arg_operands,
                solver,
                dm,
                diag,
                call_span,
                check_body_asserts=False,
                rec_cv=rec_cv,
                allow_nested_imp=allow_nested_imp,
            )
            solver.rollback_trial(s_tok, diag)
            if s_ev.metrics.validity == OverloadValidity.valid:
                strict_survivors.append(Int(best_idxs[bi]))
        solver.strict_uneval_apply = prev_sua
        if len(strict_survivors) == 1:
            chosen_win_idx = strict_survivors[0]
    return chosen_win_idx


@inline(.never)
def _commit_winning_candidate_plan(
    mut os: OverloadSet,
    win: CandidateEval,
    n_evals: Int,
    err_metrics: OverloadFitnessMetrics,
    is_speculative: Bool,
    check_body_asserts: Bool,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> OverloadResolutionResult:
    """Applies the winning `CandidateMatchPlan` directly (body asserts, deferred obligations, deprecation).
    """
    ref plan = win.plan
    if check_body_asserts and not solver.deferred_ctx.can_declare_implicit:
        if plan.is_mojoc and plan.decl.is_valid():
            if case .some(assert_msg) = check_mojoc_fn_comptime_asserts(
                plan.decl,
                plan.struct_decl,
                plan.struct_pspan,
                plan.resolved_params,
                dm,
                diag,
                solver.eval_ctx,
                call_span,
                solver.defines,
                solver.target,
            ):
                var did = DiagId.INVALID
                if (
                    not is_speculative
                    and os.syntax != CallSyntax.implicit_convert
                ):
                    did = diag.emit(
                        "comptime-assert-failed",
                        call_span,
                        String("constraint failed: ", assert_msg),
                    )
                return _poisoned_ov_res(os, dm, did, err_metrics)
        for step_i in range(len(plan.arg_conv_steps)):
            if not _verify_arg_conv_step_body_asserts(
                plan.arg_conv_steps[step_i],
                solver,
                dm,
                diag,
                call_span,
            ):
                var did_arg = DiagId.INVALID
                if (
                    not is_speculative
                    and os.syntax != CallSyntax.implicit_convert
                ):
                    var cname = String(
                        dm.arenas.interner.resolve_ref(os.base_name_sym)
                    )
                    if cname == "":
                        cname = String("<callable>")
                    var commit_code = String("type-mismatch") if (
                        n_evals == 1
                    ) else String("no-matching-overload")
                    did_arg = diag.emit(
                        commit_code,
                        call_span,
                        String(
                            "invalid call to '",
                            cname,
                            "': argument type mismatch",
                        ) if n_evals
                        == 1 else String(
                            "no matching function in call to '", cname, "'"
                        ),
                    )
                return _poisoned_ov_res(os, dm, did_arg, err_metrics)

    for ii in range(len(plan.implicit_param_decls)):
        solver.deferred_ctx.implicit_manager.implicit_param_decls.append(
            plan.implicit_param_decls[ii]
        )
    for si in range(len(plan.implicit_param_specs)):
        solver.deferred_ctx.implicit_manager.implicit_param_specs.append(
            plan.implicit_param_specs[si].copy()
        )
    for oi in range(len(plan.deferred_obligations)):
        var ob = plan.deferred_obligations[oi]
        if ob.cid not in solver.deferred_ctx.deferred_constraints:
            solver.deferred_ctx.push_obligation(ob)
    if not is_speculative:
        var unavail_win = _get_unavailable_info(dm, win.decl)
        if unavail_win[0]:
            _ = diag.emit(
                "unavailable",
                call_span,
                unavail_win[1],
                DiagnosticSeverity.error,
            )
        elif win.is_deprecated:
            _ = diag.emit(
                "deprecated",
                call_span,
                win.deprecated_msg,
                DiagnosticSeverity.warning,
            )
    if os.call_expr.is_valid() and plan.result_type.is_valid():
        solver.m4.record_expr_type(os.call_expr, plan.result_type)
    var out_cv = CValue(
        plan.result_type,
        plan.result_origin,
        plan.result_category,
        False,
        None,
    )
    return OverloadResolutionResult(
        True,
        win.decl,
        win.is_synthesized_fieldwise,
        out_cv^,
        win.metrics,
        DiagId.INVALID,
        False,
        False,
        plan.resolved_params.copy(),
        plan.struct_decl,
        plan.struct_pspan,
        plan.is_mojoc,
    )


@inline(.never)
def _check_rule_e3_error(
    mut os: OverloadSet,
    explicit_param_operands: ImmSpan[CallOperand, _],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    err_metrics: OverloadFitnessMetrics,
    solver: SolverContext,
    mut dm: DeclMaterializer,
) -> Optional[OverloadResolutionResult]:
    """Rule E3: erroneous OverloadSet, receiver, or operand poisons immediately.
    """
    var err_did = OverloadResolver._has_error_operand(
        os, runtime_arg_operands, solver.m4, dm.arenas.types
    )
    if not err_did:
        err_did = OverloadResolver._has_error_operand(
            os, explicit_param_operands, solver.m4, dm.arenas.types
        )
    if case .some(edid) = err_did:
        os.is_erroneous = True
        os.primary_diag = edid
        var err_tid = dm.arenas.types.make_error_type(edid)
        return OverloadResolutionResult(
            False,
            DeclId.INVALID,
            False,
            CValue.poisoned(err_tid, edid),
            err_metrics,
            edid,
            False,
        )
    return None


@inline(.never)
def _select_and_finalize_overload(
    mut os: OverloadSet,
    evals: List[CandidateEval],
    syn_defaultable_idx: Int,
    fw_fields: List[FnParamSpec],
    explicit_param_operands: ImmSpan[CallOperand, _],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    err_metrics: OverloadFitnessMetrics,
    is_speculative: Bool,
    check_body_asserts: Bool,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    rec_cv: Optional[CValue],
    allow_nested_imp: Bool,
) -> OverloadResolutionResult:
    """Ranks evaluated candidates, resolves tie-breaks, and commits or diagnoses.
    """
    var sel = select_best_candidates(ImmSpan(evals))
    var best_idxs = sel[0].copy()
    var has_inc = sel[1]
    var chosen_win_idx = _pick_winning_candidate_idx(
        evals,
        best_idxs,
        has_inc,
        syn_defaultable_idx,
        fw_fields,
        os,
        explicit_param_operands,
        runtime_arg_operands,
        solver,
        dm,
        diag,
        call_span,
        rec_cv,
        allow_nested_imp,
    )
    if chosen_win_idx >= 0:
        return _commit_winning_candidate_plan(
            os,
            evals[chosen_win_idx],
            len(evals),
            err_metrics,
            is_speculative,
            check_body_asserts,
            solver,
            dm,
            diag,
            call_span,
        )
    return _emit_overload_failure_diag(
        os,
        evals,
        best_idxs,
        has_inc,
        runtime_arg_operands,
        err_metrics,
        is_speculative,
        solver,
        dm,
        diag,
        call_span,
    )


struct OverloadResolver(Copyable, Deinitable):
    """Transactional 4-tier overload resolver (`MOCO-5244`, Rules E3 & E4)."""

    def __init__(out self):
        pass

    @staticmethod
    def _has_error_operand(
        os: OverloadSet,
        operands: ImmSpan[CallOperand, _],
        m4: M4InferenceState,
        type_arena: TypeArena,
    ) -> Optional[DiagId]:
        """Rule E3: detects erroneous OverloadSet, receiver, or any operand."""
        if os.is_erroneous and os.primary_diag.is_valid():
            return os.primary_diag
        if os.self_result_type.is_valid():
            var sc = pre_align_param(os.self_result_type, type_arena)
            if type_arena.is_error_type(sc):
                if case .error_type(d) = type_arena.get(sc).kind:
                    return d
        for i in range(len(operands)):
            match operands[i].value:
                case .error_val(d):
                    if d.is_valid():
                        return d
                case .cvalue_idx(cvi):
                    if Int(cvi) < len(m4.cvalues):
                        var ct = pre_align_param(
                            m4.cvalues[Int(cvi)].type_id, type_arena
                        )
                        if type_arena.is_error_type(ct):
                            if case .error_type(d) = type_arena.get(ct).kind:
                                return d
                case .uvalue(_):
                    pass
        return None

    @staticmethod
    def _evaluate_candidate(
        fn_decl: DeclId,
        is_synthesized_fieldwise: Bool,
        is_implicit_ctor_flag: Bool,
        fieldwise_args: ImmSpan[FnParamSpec, _],
        os: OverloadSet,
        explicit_param_operands: ImmSpan[CallOperand, _],
        runtime_arg_operands: ImmSpan[CallOperand, _],
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        call_span: FileSpan,
        check_body_asserts: Bool = False,
        rec_cv: Optional[CValue] = None,
        allow_nested_imp: Bool = True,
    ) -> CandidateEval:
        """Evaluates one overload candidate inside an already-open `SolverTrialToken`.

        Unified canonical path for both `.mojoc` and `.mojo` candidates.
        NEVER mutates `solver.m4.expr_types` / `cvalues`! All results are captured
        in the returned transient `CandidateEval`.
        """
        if is_synthesized_fieldwise:
            return _eval_cand_fieldwise(
                fn_decl,
                is_implicit_ctor_flag,
                fieldwise_args,
                os,
                explicit_param_operands,
                runtime_arg_operands,
                solver,
                dm,
                diag,
                call_span,
                check_body_asserts,
                rec_cv,
                allow_nested_imp,
            )
        return _eval_cand_fn_pipeline(
            fn_decl,
            is_implicit_ctor_flag,
            os,
            explicit_param_operands,
            runtime_arg_operands,
            solver,
            dm,
            diag,
            call_span,
            check_body_asserts,
            rec_cv,
            allow_nested_imp,
        )

    def resolve_call(
        mut self,
        mut os: OverloadSet,
        explicit_param_operands: ImmSpan[CallOperand, _],
        runtime_arg_operands: ImmSpan[CallOperand, _],
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        call_span: FileSpan,
        is_speculative: Bool = False,
        check_body_asserts: Bool = True,
        rec_cv: Optional[CValue] = None,
        allow_nested_imp: Bool = True,
    ) -> OverloadResolutionResult:
        """Resolves an OverloadSet transactionally (MOCO-5244) with Rules E3 & E4.
        """
        var err_metrics = OverloadFitnessMetrics(
            OverloadValidity.invalid, 0, False, 0, 0, False, False
        )
        # Rule E3: Erroneous OverloadSet, receiver, or operand poisons immediately
        if case .some(err_res) = _check_rule_e3_error(
            os,
            explicit_param_operands,
            runtime_arg_operands,
            err_metrics,
            solver,
            dm,
        ):
            return err_res.copy()

        var fw_fields = List[FnParamSpec]()
        var syn_defaultable_idx = -1
        var evals = _collect_and_eval_candidates(
            os,
            explicit_param_operands,
            runtime_arg_operands,
            fw_fields,
            syn_defaultable_idx,
            solver,
            dm,
            diag,
            call_span,
            rec_cv,
            allow_nested_imp,
        )
        return _select_and_finalize_overload(
            os,
            evals,
            syn_defaultable_idx,
            fw_fields,
            explicit_param_operands,
            runtime_arg_operands,
            err_metrics,
            is_speculative,
            check_body_asserts,
            solver,
            dm,
            diag,
            call_span,
            rec_cv,
            allow_nested_imp,
        )


def _resolve_implicit_conversion_planned(
    src_val: CValue,
    dst_type: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    is_speculative: Bool = False,
    allow_implicit_chaining: Bool = False,
    check_body_asserts: Bool = True,
    allow_nested_imp: Bool = True,
) -> Tuple[Bool, CValue, DiagId, ArgConvStep]:
    """Resolves single-step `@implicit` conversion `src -> dst` (`05` §5.3) and
    captures the selected constructor's `ArgConvStep` for zero-replay application.
    """
    _ = allow_implicit_chaining
    var sc_res = resolve_type_projection_sema(
        src_val.type_id, solver, dm, diag, use_site
    )
    var dc_res = resolve_type_projection_sema(
        dst_type, solver, dm, diag, use_site
    )
    var sc = pre_align_param(sc_res, dm.arenas.types)
    var dc = pre_align_param(dc_res, dm.arenas.types)

    if dm.arenas.types.is_error_type(sc):
        if case .error_type(d) = dm.arenas.types.get(sc).kind:
            return (
                False,
                CValue.poisoned(sc, d),
                d,
                ArgConvStep(src_val.copy(), dst_type),
            )
    if dm.arenas.types.is_error_type(dc):
        if case .error_type(d) = dm.arenas.types.get(dc).kind:
            return (
                False,
                CValue.poisoned(dc, d),
                d,
                ArgConvStep(src_val.copy(), dst_type),
            )

    if sc == dc and sc.is_valid():
        return (
            True,
            CValue(
                dc,
                src_val.origin,
                src_val.category,
                src_val.is_comptime,
                src_val.pval,
            ),
            DiagId.INVALID,
            ArgConvStep(src_val.copy(), dc),
        )

    if _ov_is_imm_to_mut_span_or_ptr(sc, dc, solver, dm):
        return (
            False,
            src_val.copy(),
            DiagId.INVALID,
            ArgConvStep(src_val.copy(), dc),
        )

    if _ov_is_incompatible_typelist_trait_conv(
        sc, dc, solver, dm, diag, use_site
    ):
        return (
            False,
            src_val.copy(),
            DiagId.INVALID,
            ArgConvStep(src_val.copy(), dc),
        )

    var fn_ov_chk = _ov_check_fn_opt_or_variant_target(sc, dc, solver, dm)
    if fn_ov_chk == TriBool.yes:
        return (
            True,
            CValue(
                dc,
                src_val.origin,
                ValueCategory.rvalue,
                src_val.is_comptime,
                None,
            ),
            DiagId.INVALID,
            ArgConvStep(src_val.copy(), dc),
        )
    if fn_ov_chk == TriBool.no:
        return (
            False,
            src_val.copy(),
            DiagId.INVALID,
            ArgConvStep(src_val.copy(), dc),
        )

    if _ov_float_lit_to_non_float_target(sc, dc, dm):
        return (
            False,
            src_val.copy(),
            DiagId.INVALID,
            ArgConvStep(src_val.copy(), dc),
        )

    if _ov_incompatible_simd_implicit_convert(sc, dc, dm):
        return (
            False,
            src_val.copy(),
            DiagId.INVALID,
            ArgConvStep(src_val.copy(), dc),
        )

    var norm_src = src_val.copy()
    norm_src.type_id = sc
    var src_idx = solver.m4.push_cvalue(norm_src.copy())
    var op = CallOperand(
        ExprId.INVALID,
        AnyValuePayload.cvalue_idx(src_idx),
        0,
        ArgUnpackStyle.positional,
    )
    var os = OverloadSet(
        ScopeId.INVALID,
        ExprId.INVALID,
        CallSyntax.implicit_convert,
        StringInterner.SYM_INIT,
        dc,
        dc,
        SliceSpan.EMPTY,
        False,
        DiagId.INVALID,
    )
    var empty_ops = List[CallOperand]()
    var resolver = OverloadResolver()
    var res = resolver.resolve_call(
        os,
        ImmSpan(empty_ops),
        ImmSpan([op.copy()]),
        solver,
        dm,
        diag,
        use_site,
        is_speculative=is_speculative,
        check_body_asserts=check_body_asserts,
        allow_nested_imp=allow_nested_imp,
    )
    var step = ArgConvStep(
        norm_src^,
        res.value.type_id if (
            res.success and res.value.type_id.is_valid()
        ) else dc,
        res.selected_decl if res.success else DeclId.INVALID,
        res.struct_decl if res.success else DeclId.INVALID,
        res.struct_pspan if res.success else SliceSpan.EMPTY,
        res.is_mojoc if res.success else False,
        res.resolved_params.copy() if res.success else List[ParamExprId](),
    )
    return (res.success, res.value.copy(), res.primary_diag, step^)


def resolve_implicit_conversion(
    src_val: CValue,
    dst_type: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    is_speculative: Bool = False,
    allow_implicit_chaining: Bool = False,
    check_body_asserts: Bool = True,
    allow_nested_imp: Bool = True,
) -> Tuple[Bool, CValue, DiagId]:
    """Resolves single-step `@implicit` conversion `src -> dst` (`05` §5.3).

    - Rejects non-`@implicit` constructors upfront (`implicit-convert-disallowed`).
    - Emits `@deprecated` warning if selected constructor is deprecated.
    - Strictly forbids chaining (`allow_implicit_chaining` kept False on inner checks).
    """
    var planned = _resolve_implicit_conversion_planned(
        src_val,
        dst_type,
        solver,
        dm,
        diag,
        use_site,
        is_speculative=is_speculative,
        allow_implicit_chaining=allow_implicit_chaining,
        check_body_asserts=check_body_asserts,
        allow_nested_imp=allow_nested_imp,
    )
    return (planned[0], planned[1].copy(), planned[2])


def resolve_type_call(
    struct_type: TypeId,
    explicit_param_operands: ImmSpan[CallOperand, _],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    call_expr: ExprId = ExprId.INVALID,
    scope: ScopeId = ScopeId.INVALID,
    is_speculative: Bool = False,
) -> OverloadResolutionResult:
    """Resolves `Struct(...)` / `Struct[...](...)` (`CallSyntax.type_call`, `CtorBox[0]()`).
    """
    var os = OverloadSet(
        scope,
        call_expr,
        CallSyntax.type_call,
        StringInterner.SYM_INIT,
        struct_type,
        struct_type,
        SliceSpan.EMPTY,
        False,
        DiagId.INVALID,
    )
    var resolver = OverloadResolver()
    return resolver.resolve_call(
        os,
        explicit_param_operands,
        runtime_arg_operands,
        solver,
        dm,
        diag,
        call_span,
        is_speculative=is_speculative,
    )


def resolve_in_op(
    is_not_in: Bool,
    lhs_op: CallOperand,
    rhs_op: CallOperand,
    scope: ScopeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    call_expr: ExprId = ExprId.INVALID,
) -> OverloadResolutionResult:
    """Lowers `a in b` -> `b.__contains__(a)` and `a not in b` -> `not (a in b)` (`05` §6.3).
    """
    _ = is_not_in
    var contains_sym = dm.arenas.interner.intern("__contains__")
    var rhs_tid = TypeId.INVALID
    var rhs_cv: Optional[CValue] = None
    if case .cvalue_idx(cvi) = rhs_op.value:
        if Int(cvi) < len(solver.m4.cvalues):
            rhs_tid = convert_tuple_type_to_tuple_struct(
                solver.m4.cvalues[Int(cvi)].type_id, solver, dm, diag, call_span
            )
            var rcv_c = solver.m4.cvalues[Int(cvi)].copy()
            rcv_c.type_id = rhs_tid
            rhs_cv = rcv_c^

    var cands = _lookup_type_methods_in_scope(
        rhs_tid, contains_sym, scope, solver, dm, diag, call_span
    )
    var os = OverloadSet(
        scope,
        call_expr,
        CallSyntax.operator_call,
        contains_sym,
        rhs_tid,
        TypeId.INVALID,
        solver.m4.push_decls(ImmSpan(cands)),
        False,
        DiagId.INVALID,
    )
    var empty_ops = List[CallOperand]()
    var resolver = OverloadResolver()
    return resolver.resolve_call(
        os,
        ImmSpan(empty_ops),
        ImmSpan([lhs_op.copy()]),
        solver,
        dm,
        diag,
        call_span,
        is_speculative=False,
        rec_cv=rhs_cv,
    )


def resolve_binary_op(
    op_name_sym: UInt32,
    rop_name_sym: UInt32,
    lhs_op: CallOperand,
    rhs_op: CallOperand,
    scope: ScopeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    call_expr: ExprId = ExprId.INVALID,
    is_speculative: Bool = False,
) -> OverloadResolutionResult:
    """Resolves binary operator `lhs.__op__(rhs)` with reflected `rhs.__rop__(lhs)` fallback.

    If both fail, restores `(lhs, rhs)` and diagnoses forward `lhs.__op__(rhs)` (`05` §6.3).
    """
    var lhs_tid = TypeId.INVALID
    var rhs_tid = TypeId.INVALID
    var lhs_cv: Optional[CValue] = None
    var rhs_cv: Optional[CValue] = None
    if case .cvalue_idx(lvi) = lhs_op.value:
        if Int(lvi) < len(solver.m4.cvalues):
            lhs_tid = solver.m4.cvalues[Int(lvi)].type_id
            lhs_cv = solver.m4.cvalues[Int(lvi)].copy()
    if case .cvalue_idx(rvi) = rhs_op.value:
        if Int(rvi) < len(solver.m4.cvalues):
            rhs_tid = solver.m4.cvalues[Int(rvi)].type_id
            rhs_cv = solver.m4.cvalues[Int(rvi)].copy()

    var fwd_cands = _lookup_type_methods_in_scope(
        lhs_tid, op_name_sym, scope, solver, dm, diag, call_span
    )
    var fwd_os = OverloadSet(
        scope,
        call_expr,
        CallSyntax.operator_call,
        op_name_sym,
        lhs_tid,
        TypeId.INVALID,
        solver.m4.push_decls(ImmSpan(fwd_cands)),
        False,
        DiagId.INVALID,
    )
    var empty_ops = List[CallOperand]()
    var resolver = OverloadResolver()
    if len(fwd_cands) > 0:
        var fwd_tok = solver.begin_trial(diag)
        var fwd_res = resolver.resolve_call(
            fwd_os,
            ImmSpan(empty_ops),
            ImmSpan([rhs_op.copy()]),
            solver,
            dm,
            diag,
            call_span,
            is_speculative=True,
            rec_cv=lhs_cv,
        )
        if fwd_res.success:
            solver.commit_trial(fwd_tok, diag)
            if not is_speculative:
                var unavail = _get_unavailable_info(dm, fwd_res.selected_decl)
                if unavail[0]:
                    _ = diag.emit(
                        "unavailable",
                        call_span,
                        unavail[1],
                        DiagnosticSeverity.error,
                    )
                else:
                    var dep = _get_deprecated_info(dm, fwd_res.selected_decl)
                    if dep[0]:
                        _ = diag.emit(
                            "deprecated",
                            call_span,
                            dep[1],
                            DiagnosticSeverity.warning,
                        )
            return fwd_res^
        solver.rollback_trial(fwd_tok, diag)

    if rop_name_sym != 0:
        var rev_cands = _lookup_type_methods_in_scope(
            rhs_tid, rop_name_sym, scope, solver, dm, diag, call_span
        )
        if len(rev_cands) > 0:
            var rev_os = OverloadSet(
                scope,
                call_expr,
                CallSyntax.reversed_operator,
                rop_name_sym,
                rhs_tid,
                TypeId.INVALID,
                solver.m4.push_decls(ImmSpan(rev_cands)),
                False,
                DiagId.INVALID,
            )
            var rev_tok = solver.begin_trial(diag)
            var rev_res = resolver.resolve_call(
                rev_os,
                ImmSpan(empty_ops),
                ImmSpan([lhs_op.copy()]),
                solver,
                dm,
                diag,
                call_span,
                is_speculative=True,
                rec_cv=rhs_cv,
            )
            if rev_res.success:
                solver.commit_trial(rev_tok, diag)
                if not is_speculative:
                    var unavail = _get_unavailable_info(
                        dm, rev_res.selected_decl
                    )
                    if unavail[0]:
                        _ = diag.emit(
                            "unavailable",
                            call_span,
                            unavail[1],
                            DiagnosticSeverity.error,
                        )
                    else:
                        var dep = _get_deprecated_info(
                            dm, rev_res.selected_decl
                        )
                        if dep[0]:
                            _ = diag.emit(
                                "deprecated",
                                call_span,
                                dep[1],
                                DiagnosticSeverity.warning,
                            )
                return rev_res^
            solver.rollback_trial(rev_tok, diag)

    # Restore `(lhs, rhs)` and emit diagnostic against forward `lhs.__op__(rhs)`
    return resolver.resolve_call(
        fwd_os,
        ImmSpan(empty_ops),
        ImmSpan([rhs_op.copy()]),
        solver,
        dm,
        diag,
        call_span,
        is_speculative=is_speculative,
        rec_cv=lhs_cv,
    )


def resolve_reflected_comparison(
    cmp_op: AstBinaryOp,
    lhs_op: CallOperand,
    rhs_op: CallOperand,
    scope: ScopeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    call_expr: ExprId = ExprId.INVALID,
    is_speculative: Bool = False,
) -> OverloadResolutionResult:
    """Resolves `<`/`<=`/`>`/`>=`/`==`/`!=` with symmetric reflection (`0 < v` -> `v.__gt__(0)`).
    """
    var names = get_reflected_comparison_names(cmp_op, dm.arenas.interner)
    return resolve_binary_op(
        names[0],
        names[1],
        lhs_op,
        rhs_op,
        scope,
        solver,
        dm,
        diag,
        call_span,
        call_expr,
        is_speculative=is_speculative,
    )
