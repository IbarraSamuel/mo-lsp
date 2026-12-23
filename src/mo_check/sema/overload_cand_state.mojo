"""Candidate evaluation state structs and pure stage/diagnostic helpers for overload resolution."""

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
from mo_check.eval.stage1_fold import (
    M3FnParamSpec,
    ParamBindingMode,
    ParamPassingMode,
    _pvalue_to_param_expr,
)
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
    DeclSignature,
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
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.transform import subst_decl_refs_in_type
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.param_helpers import (
    PogAssignmentResult,
    _unwrap_closure_trait_fn_type,
    unwrap_upcast_downcast_pe,
)
from mo_check.sema.param_inf import (
    ParamInfSlot,
    ParamMatcherEnv,
    ParamSlotState,
    _fn_metadata_or_default,
    _is_mojoc_mlir_origin_param,
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    assign_operands_to_pogs,
    classify_param_spec_passing_mode,
    extract_origin_id_from_pval,
    is_nonmaterializable_literal_type,
    is_parametric_tuple_type,
    is_std_none_or_none_struct_type,
    is_tuple_struct_type,
    is_typelist_type,
    normalize_variadic_struct_pspan_for_decl,
    pre_align_param,
    resolve_nonmaterializable_target_sema,
    resolve_type_projection_sema,
    safe_intern_pvalue,
    unwrap_import_decl_fast,
    unwrap_struct_generator_type,
)
from mo_check.sema.solver_ctx import (
    CValue,
    CallOperand,
    CallSyntax,
    OverloadSet,
    SolverContext,
)
from mo_check.sema.traits import (
    _type_name_for_diag,
    check_trait_conformance_sema,
    register_struct_and_injected_conformances,
)
from .overload_bounds import (
    ArgConvStep,
    CandidateEval,
    CandidateFailKind,
    OverloadFitnessMetrics,
    OverloadResolutionResult,
    OverloadValidity,
    _canonical_param_list_val_elem_tid_ov,
    _check_concrete_type_conforms_to_trait_bound,
    _check_runtime_arg_convention,
    _check_where_constraints_speculative,
    _collect_struct_field_specs,
    _eval_ast_where_conforms_to_sema,
    _extract_concrete_type_from_pe,
    _extract_struct_type_and_params,
    _format_constraint_summary_for_diag,
    _format_trait_not_impl_reason,
    _get_fieldwise_init_info,
    _is_concrete_type_pval_pe,
    _is_implicit_ctor_decl,
    _is_value_typed_member_decl,
    _is_non_type_concrete_pval_pe,
    _is_symbolic_type_for_bound_cached,
    _is_type_kind_spec_ov,
    _normalize_single_fn_explicit_ops,
    _substitute_constraints_with_struct_and_fn,
    _unwrap_pe_for_bound,
    check_inherited_trait_method_conformance,
    retry_where_with_ast_fallback,
)
from .overload_helpers import (
    _DeferredDefArg,
    _all_resolved_pes_valid,
    _apply_partial_fn_slot_subst,
    _canonicalize_fn_args_for_call,
    _eval_dependent_mojo_source_tuple_arg,
    _eval_mojo_source_ctor_out_self_ast,
    _extract_call_arg_cvalue_and_tid,
    _find_slot_idx_in_active_env,
    _is_param_list_get_type_proj_ov,
    _is_sym_head_type_ov,
    _ov_extract_type_from_pe,
    _poisoned_ov_res,
    _run_staged_param_inf_with_sym_defaults,
    _unwrap_variadic_list_elem_type,
    resolve_or_check_ctor_out_self,
)


@fieldwise_init
struct CandidateHeader(Movable):
    """Prepared candidate-level metadata shared across all `p_shift` evaluations.
    """

    var fn_decl: DeclId
    var eff_fn_decl: DeclId
    var is_mojoc: Bool
    var fsig: DeclSignature
    var ftid: TypeId
    var fn_p_span: SliceSpan
    var fn_a_span: SliceSpan
    var fn_ret_tid: TypeId
    var fmeta: FnMetadata
    var is_imp_ctor: Bool
    var is_ctor_call: Bool
    var strip_self: Bool
    var f_args: List[FnParamSpec]
    var eff_args: List[M3FnParamSpec]
    var a_assign: PogAssignmentResult
    var is_static_struct_inf: Bool
    var needs_struct_inf: Bool
    var base_pspecs: List[M3FnParamSpec]
    var norm_explicit_ops: List[CallOperand]
    var max_shift: Int
    var err_sym: UInt32
    var res_sym: UInt32
    var rec_is_mut: Bool
    var rec_oid: OriginId
    var eff_os_self: TypeId
    var struct_decl: DeclId
    var struct_pspan: SliceSpan
    var s_pspecs: List[M3FnParamSpec]
    var n_s: Int
    var struct_pspan_complete: Bool
    var eff_self_tid: TypeId
    var check_body_asserts: Bool
    var allow_nested_imp: Bool


struct CandidateShiftState(Movable):
    """Mutable per-`p_shift` evaluation state passed across the 6 candidate stages.
    """

    var shift_fail: CandidateEval
    var shift_ok: Bool
    var pspecs: List[M3FnParamSpec]
    var p_assign: PogAssignmentResult
    var eff_struct_pspan: SliceSpan
    var cur_eff_self_tid: TypeId
    var s_slots: List[ParamInfSlot]
    var s_env: ParamMatcherEnv
    var s_exp_vals: List[Optional[PValue]]
    var s_exp_exprs: List[ExprId]
    var s_exp_types: List[TypeId]
    var s_exp_holes: List[Bool]
    var s_binding_mode: ParamBindingMode
    var s_pbind: UInt32
    var s_passes_var: Bool
    var n_slots: Int
    var slots: List[ParamInfSlot]
    var env: ParamMatcherEnv
    var n_fpdecls: Int
    var imp_cost: UInt32
    var conv_cost: UInt32
    var pbind_count: UInt32
    var any_inconclusive: Bool
    var cand_imp_checks: List[ArgConvStep]
    var active_slots: List[ParamInfSlot]
    var active_env: ParamMatcherEnv
    var sub_self_tid: TypeId
    var sub_struct_pspan: SliceSpan
    var deferred_exp_param_checks: List[Tuple[Int, TypeId, TypeId]]
    var has_unbound_default_fn_slot: Bool
    var deferred_def_args: List[_DeferredDefArg]
    var deferred_mut_ref_fn_slots: List[Int]
    var any_deferred_for_default: Bool
    var ctor_raw_out_tid: TypeId
    var struct_unprovable_only: Bool
    var resolved_fn_params: List[ParamExprId]
    var fn_pinf_success: Bool
    var fn_pinf_unprovable: List[ConstraintId]
    var all_fn_bound: Bool
    var deferred_cids: List[ConstraintId]
    var validity: OverloadValidity
    var ctor_out_self_opt: Optional[TypeId]

    def __init__(
        out self,
        var shift_fail: CandidateEval,
        var pspecs: List[M3FnParamSpec],
        var p_assign: PogAssignmentResult,
        struct_pspan: SliceSpan,
        eff_self_tid: TypeId,
        n_fpdecls: Int,
        fn_ret_tid: TypeId,
    ):
        self.shift_fail = shift_fail^
        self.shift_ok = True
        self.n_slots = len(pspecs)
        self.pspecs = pspecs^
        self.p_assign = p_assign^
        self.eff_struct_pspan = struct_pspan
        self.cur_eff_self_tid = eff_self_tid
        self.s_slots = List[ParamInfSlot]()
        self.s_env = ParamMatcherEnv()
        self.s_exp_vals = List[Optional[PValue]]()
        self.s_exp_exprs = List[ExprId]()
        self.s_exp_types = List[TypeId]()
        self.s_exp_holes = List[Bool]()
        self.s_binding_mode = ParamBindingMode.contextual
        self.s_pbind = UInt32(0)
        self.s_passes_var = False
        self.slots = List[ParamInfSlot](capacity=self.n_slots)
        self.env = ParamMatcherEnv()
        self.n_fpdecls = n_fpdecls
        self.imp_cost = UInt32(0)
        self.conv_cost = UInt32(0)
        self.pbind_count = UInt32(0)
        self.any_inconclusive = False
        self.cand_imp_checks = List[ArgConvStep]()
        self.active_slots = List[ParamInfSlot]()
        self.active_env = ParamMatcherEnv()
        self.sub_self_tid = eff_self_tid
        self.sub_struct_pspan = struct_pspan
        self.deferred_exp_param_checks = List[Tuple[Int, TypeId, TypeId]]()
        self.has_unbound_default_fn_slot = False
        self.deferred_def_args = List[_DeferredDefArg]()
        self.deferred_mut_ref_fn_slots = List[Int]()
        self.any_deferred_for_default = False
        self.ctor_raw_out_tid = fn_ret_tid
        self.struct_unprovable_only = False
        self.resolved_fn_params = List[ParamExprId]()
        self.fn_pinf_success = True
        self.fn_pinf_unprovable = List[ConstraintId]()
        self.all_fn_bound = True
        self.deferred_cids = List[ConstraintId]()
        self.validity = OverloadValidity.valid
        self.ctor_out_self_opt = None


def _is_trait_target_type_ov(tid: TypeId, dm: DeclMaterializer) -> Bool:
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .some_trait(_) | .trait_type(_) | .trait_intersection(_):
            return True
        case _:
            return False


def _fail_kind_specificity(fk: CandidateFailKind) -> Int:
    match fk:
        case .where_only:
            return 4
        case .trait_bound:
            return 3
        case .arg_type_mismatch:
            return 2
        case .other:
            return 1
        case .arity_or_kw:
            return 0


@inline(.never)
def _downcast_pe_satisfies_trait_bound(
    dm: DeclMaterializer, pe: ParamExprId, q_trait: TypeId
) -> Bool:
    """True iff `pe` carries `ParamExprNode.downcast` witnesses covering all
    required traits in `q_trait` (preserving soundness for non-matching bounds).
    """
    var dc_trs = List[TraitRefId]()
    var cur = pe
    var dc_hops = 0
    while (
        dc_hops < 16
        and cur.is_valid()
        and Int(cur.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        dc_hops += 1
        var dc_nk = dm.arenas.param_exprs.nodes[Int(cur.raw)]
        if case .value(.symbolic_param_expr(inner_s)) = dc_nk:
            cur = inner_s
        elif case .downcast(inner_d, dc_tr) = dc_nk:
            if dc_tr.is_valid() and Int(dc_tr.raw) < Int(
                dm.arenas.traits.count()
            ):
                dc_trs.append(dc_tr)
            cur = inner_d
        else:
            break
    if len(dc_trs) == 0:
        return False
    var qc = pre_align_param(q_trait, dm.arenas.types)
    if not qc.is_valid() or Int(qc.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .some_trait(q_in) = dm.arenas.types.get(qc).kind:
        qc = pre_align_param(q_in, dm.arenas.types)
        if not qc.is_valid() or Int(qc.raw) >= Int(dm.arenas.types.count()):
            return False
    var req_trs = List[TraitRefId]()
    match dm.arenas.types.get(qc).kind:
        case .type_type():
            return True
        case .trait_type(rtr):
            req_trs.append(rtr)
        case .trait_intersection(rsp):
            var rtv = dm.arenas.types.trait_ref_slice_view(rsp)
            for ri in range(len(rtv)):
                req_trs.append(rtv[ri])
        case _:
            return False
    if len(req_trs) == 0:
        return False
    for ri in range(len(req_trs)):
        var rtr = req_trs[ri]
        if not rtr.is_valid() or Int(rtr.raw) >= Int(dm.arenas.traits.count()):
            return False
        var rdecl = unwrap_import_decl_fast(dm, dm.arenas.traits.get(rtr).decl)
        if dm.arenas.std_symbols.has_trait_bit(
            rdecl, StdSymbols.TRAIT_BIT_ANY_TYPE
        ):
            continue
        var covered = False
        for di in range(len(dc_trs)):
            var dtr = dc_trs[di]
            if dtr == rtr:
                covered = True
                break
            var ddecl = unwrap_import_decl_fast(
                dm, dm.arenas.traits.get(dtr).decl
            )
            if dm.arenas.decls.is_valid_id(ddecl) and ddecl == rdecl:
                covered = True
                break
            var ancs = dm.arenas.traits.snapshot_canonical_ancestors(dtr)
            for ai in range(len(ancs)):
                var atr = ancs[ai]
                if atr == rtr:
                    covered = True
                    break
                if atr.is_valid() and Int(atr.raw) < Int(
                    dm.arenas.traits.count()
                ):
                    var adecl = unwrap_import_decl_fast(
                        dm, dm.arenas.traits.get(atr).decl
                    )
                    if dm.arenas.decls.is_valid_id(adecl) and adecl == rdecl:
                        covered = True
                        break
            if covered:
                break
        if not covered:
            return False
    return True


@inline(.never)
def _check_param_slot_trait_bound(
    resolved_pe: ParamExprId,
    q_trait: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    enc_decl: DeclId,
    enc_type: DeclId,
) -> Tuple[Bool, String, CandidateFailKind]:
    """Checks a trait-bounded type parameter slot against `resolved_pe`."""
    if _downcast_pe_satisfies_trait_bound(dm, resolved_pe, q_trait):
        return (True, String(""), CandidateFailKind.other)
    var actual_tid = _extract_concrete_type_from_pe(dm, resolved_pe)
    var sym_param_decl = DeclId.INVALID
    if not actual_tid.is_valid():
        var unwrapped_rp = _unwrap_pe_for_bound(dm, resolved_pe)
        if unwrapped_rp.is_valid() and Int(unwrapped_rp.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            match dm.arenas.param_exprs.nodes[Int(unwrapped_rp.raw)]:
                case .param_decl_ref(pd_rp, _):
                    sym_param_decl = pd_rp
                case .param_index_ref(pi_d, pi_i, _):
                    var pi_owner = enc_decl if pi_d == 0 else (
                        enc_type if pi_d == 1 else DeclId.INVALID
                    )
                    if dm.arenas.decls.is_valid_id(
                        pi_owner
                    ) and dm.arenas.decls.has_signature(pi_owner):
                        var pi_pds = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_signature(pi_owner).param_decls
                        )
                        if Int(pi_i) < len(pi_pds):
                            sym_param_decl = pi_pds[Int(pi_i)]
                case _:
                    pass
        if not sym_param_decl.is_valid():
            if _is_non_type_concrete_pval_pe(dm, resolved_pe):
                return (
                    False,
                    String("type parameter expects a type, not a value"),
                    CandidateFailKind.arg_type_mismatch,
                )
            return (True, String(""), CandidateFailKind.other)
    else:
        var act_pre = pre_align_param(actual_tid, dm.arenas.types)
        if act_pre.is_valid() and Int(act_pre.raw) < Int(
            dm.arenas.types.count()
        ):
            match dm.arenas.types.get(act_pre).kind:
                case .type_projection(_, tp_md_r, _):
                    var tp_md = unwrap_import_decl_fast(dm, tp_md_r)
                    if _is_value_typed_member_decl(dm, tp_md):
                        return (
                            False,
                            String(
                                "type parameter expects a type, not a value"
                            ),
                            CandidateFailKind.arg_type_mismatch,
                        )
                case .param_decl_type(pd_at):
                    sym_param_decl = pd_at
                case .param_index_type(pi_d2, pi_i2):
                    var pi_owner2 = enc_decl if pi_d2 == 0 else (
                        enc_type if pi_d2 == 1 else DeclId.INVALID
                    )
                    if dm.arenas.decls.is_valid_id(
                        pi_owner2
                    ) and dm.arenas.decls.has_signature(pi_owner2):
                        var pi_pds2 = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_signature(pi_owner2).param_decls
                        )
                        if Int(pi_i2) < len(pi_pds2):
                            sym_param_decl = pi_pds2[Int(pi_i2)]
                case _:
                    pass
    if dm.arenas.decls.is_valid_id(sym_param_decl):
        var sp_ent = dm.arenas.decls.get_entry(sym_param_decl).copy()
        var sp_parent_ok = False
        if dm.arenas.decls.is_valid_id(sp_ent.parent_decl):
            var sp_pk = dm.arenas.decls.get_entry(sp_ent.parent_decl).kind
            if (
                sp_pk == DeclKind.fn_decl
                or sp_pk == DeclKind.struct_decl
                or sp_pk == DeclKind.alias_decl
                or sp_pk == DeclKind.enum_decl
                or sp_pk == DeclKind.union_decl
            ):
                sp_parent_ok = True
        if (
            sp_ent.kind == DeclKind.param_decl
            and sp_ent.source_kind == DeclOriginSource.mojo_source
            and sp_parent_ok
            and dm.arenas.decls.has_signature(sym_param_decl)
        ):
            var k_bound_raw = pre_align_param(
                dm.arenas.decls.get_signature(sym_param_decl).type_id,
                dm.arenas.types,
            )
            var k_was_meta_type = False
            if k_bound_raw.is_valid() and Int(k_bound_raw.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .meta_type(kb_in) = dm.arenas.types.get(
                    k_bound_raw
                ).kind:
                    k_was_meta_type = True
                    k_bound_raw = pre_align_param(kb_in, dm.arenas.types)
            var k_has_trait_or_any_bound = False
            var k_is_concrete_value_bound = False
            if k_bound_raw.is_valid() and Int(k_bound_raw.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(k_bound_raw).kind:
                    case (
                        .trait_type(_)
                        | .trait_intersection(_)
                        | .some_trait(_)
                        | .type_type()
                    ):
                        k_has_trait_or_any_bound = True
                    case .struct_type(kb_sd_r, _):
                        var kb_sd = unwrap_import_decl_fast(dm, kb_sd_r)
                        var kb_is_typelist = dm.arenas.std_symbols.is_kind(
                            kb_sd, StdSymbolKind.type_list
                        )
                        if not k_was_meta_type and not kb_is_typelist:
                            k_is_concrete_value_bound = True
                    case (
                        .simd_type(_, _)
                        | .dtype_type()
                        | .mlir_index_type()
                        | .mlir_int_type(_, _)
                        | .mlir_opaque_type(_)
                        | .tuple_type(_)
                        | .string_type()
                    ):
                        if not k_was_meta_type:
                            k_is_concrete_value_bound = True
                    case _:
                        pass
            if k_is_concrete_value_bound:
                return (
                    False,
                    String("type parameter expects a type, not a value"),
                    CandidateFailKind.arg_type_mismatch,
                )
            if k_has_trait_or_any_bound:
                var pd_tid = dm.arenas.types.intern(
                    TypeKind.param_decl_type(sym_param_decl)
                )
                var qres_p = check_trait_conformance_sema(
                    dm,
                    diag,
                    solver.eval_ctx,
                    pd_tid,
                    q_trait,
                    call_span,
                    enc_decl=enc_decl,
                )
                if qres_p.verdict != TriBool.yes:
                    var k_nm = String(
                        dm.arenas.interner.resolve_ref(sp_ent.name_sym)
                    )
                    return (
                        False,
                        _format_trait_not_impl_reason(
                            dm, "parameter", k_nm, q_trait
                        ),
                        CandidateFailKind.trait_bound,
                    )
        return (True, String(""), CandidateFailKind.other)
    var chk_tr = _check_concrete_type_conforms_to_trait_bound(
        actual_tid,
        q_trait,
        solver,
        dm,
        diag,
        call_span,
        enc_decl=enc_decl,
        enc_type=enc_type,
    )
    if not chk_tr[0]:
        return (False, chk_tr[1], CandidateFailKind.trait_bound)
    return (True, String(""), CandidateFailKind.other)


@inline(.never)
def _check_explicit_meta_type_vs_value_bound(
    raw_et: TypeId,
    resolved_pe: ParamExprId,
    bound_t: TypeId,
    check_inferred_val_params: Bool,
    mut solver: SolverContext,
    dm: DeclMaterializer,
) -> Tuple[Bool, String, CandidateFailKind]:
    """Rejects passing a type expression/value where a value parameter `bound_t` is expected.
    """
    var raw_et_is_concrete_val = False
    if raw_et.is_valid():
        var raw_ec = pre_align_param(raw_et, dm.arenas.types)
        if raw_ec.is_valid() and Int(raw_ec.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(raw_ec).kind:
                case .meta_type(mt_in):
                    var mt_is_uncond_type = False
                    var mt_c = pre_align_param(mt_in, dm.arenas.types)
                    if mt_c.is_valid() and Int(mt_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(mt_c).kind:
                            case (
                                .struct_type(_, _)
                                | .tuple_type(_)
                                | .fn_type(_, _, _, _)
                                | .simd_type(_, _)
                                | .mlir_opaque_type(_)
                                | .pop_union_type(_)
                                | .untagged_union_type(_)
                                | .pop_array_type(_, _)
                                | .pointer_type(_, _, _)
                                | .mlir_int_type(_, _)
                                | .mlir_index_type()
                                | .trait_type(_)
                                | .trait_intersection(_)
                                | .some_trait(_)
                            ):
                                mt_is_uncond_type = True
                            case .type_projection(_, tp_md_mt, _):
                                var tp_mdu = unwrap_import_decl_fast(
                                    dm, tp_md_mt
                                )
                                if dm.arenas.decls.is_valid_id(
                                    tp_mdu
                                ) and dm.arenas.decls.has_signature(tp_mdu):
                                    var tp_bt = pre_align_param(
                                        dm.arenas.decls.get_signature(
                                            tp_mdu
                                        ).type_id,
                                        dm.arenas.types,
                                    )
                                    if tp_bt.is_valid() and Int(
                                        tp_bt.raw
                                    ) < Int(dm.arenas.types.count()):
                                        match dm.arenas.types.get(tp_bt).kind:
                                            case (
                                                .meta_type(_)
                                                | .type_type()
                                                | .trait_type(_)
                                                | .trait_intersection(_)
                                                | .some_trait(_)
                                            ):
                                                mt_is_uncond_type = True
                                            case _:
                                                pass
                            case .param_decl_type(mt_pd):
                                if dm.arenas.decls.is_valid_id(
                                    mt_pd
                                ) and dm.arenas.decls.has_signature(mt_pd):
                                    var pd_bt = pre_align_param(
                                        dm.arenas.decls.get_signature(
                                            mt_pd
                                        ).type_id,
                                        dm.arenas.types,
                                    )
                                    if pd_bt.is_valid() and Int(
                                        pd_bt.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .meta_type(pd_bi) = (
                                            dm.arenas.types.get(pd_bt).kind
                                        ):
                                            pd_bt = pre_align_param(
                                                pd_bi, dm.arenas.types
                                            )
                                    if pd_bt.is_valid() and Int(
                                        pd_bt.raw
                                    ) < Int(dm.arenas.types.count()):
                                        match dm.arenas.types.get(pd_bt).kind:
                                            case (
                                                .trait_type(_)
                                                | .trait_intersection(_)
                                                | .some_trait(_)
                                                | .type_type()
                                            ):
                                                mt_is_uncond_type = True
                                            case _:
                                                pass
                            case .param_index_type(_, _):
                                mt_is_uncond_type = True
                            case _:
                                pass
                    if (
                        mt_is_uncond_type
                        or not _is_symbolic_type_for_bound_cached(
                            dm, mt_in, solver
                        )
                    ):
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
                                "', but received a type instead of a value",
                            ),
                            CandidateFailKind.arg_type_mismatch,
                        )
                case .type_type():
                    pass
                case _:
                    raw_et_is_concrete_val = True
    if (
        not raw_et_is_concrete_val
        and (check_inferred_val_params or raw_et.is_valid())
        and _is_concrete_type_pval_pe(dm, resolved_pe)
    ):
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
                "', but received a type instead of a value",
            ),
            CandidateFailKind.arg_type_mismatch,
        )
    return (True, String(""), CandidateFailKind.other)


@inline(.never)
def _extract_fn_cand_for_closure_match(
    a_oc: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> TypeId:
    """Extracts an underlying callable `fn_type` from `a_oc` (closure trait,
    param_decl bound, or struct conforming to a closure trait)."""
    var a_fn_cand = a_oc
    if case .some(a_ct_fn) = _unwrap_closure_trait_fn_type(dm, a_oc):
        a_fn_cand = a_ct_fn
    elif case .param_decl_type(a_pd_fn) = dm.arenas.types.get(a_oc).kind:
        var a_pd_u = unwrap_import_decl_fast(dm, a_pd_fn)
        if dm.arenas.decls.is_valid_id(
            a_pd_u
        ) and dm.arenas.decls.has_signature(a_pd_u):
            var a_pd_t = pre_align_param(
                dm.arenas.decls.get_signature(a_pd_u).type_id, dm.arenas.types
            )
            if case .some(a_pd_ct) = _unwrap_closure_trait_fn_type(dm, a_pd_t):
                a_fn_cand = a_pd_ct
            elif (
                a_pd_t.is_valid()
                and Int(a_pd_t.raw) < Int(dm.arenas.types.count())
                and _unpack_fn_or_generator_sig(
                    dm.arenas.types, a_pd_t
                ).__bool__()
            ):
                a_fn_cand = a_pd_t
    elif case .struct_type(a_sd_fn, a_psp_fn) = dm.arenas.types.get(a_oc).kind:
        var a_sd_fn_c = a_sd_fn
        var a_psp_fn_c = a_psp_fn
        var a_sd_u = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, a_sd_fn_c, call_span
        )
        if dm.arenas.decls.is_valid_id(a_sd_u):
            if not dm.arenas.decls.has_signature(
                a_sd_u
            ) and not dm.active_decls.contains(a_sd_u):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, a_sd_u, call_span)
                except:
                    pass
            if dm.arenas.decls.has_signature(a_sd_u):
                var a_ssig = dm.arenas.decls.get_signature(a_sd_u).copy()
                var a_cspecs = dm.arenas.decls.conformance_specs_view(
                    a_ssig.conformances
                )
                var a_ctrefs = List[TraitRefId](capacity=len(a_cspecs))
                for aci in range(len(a_cspecs)):
                    if not a_cspecs[aci].is_negated:
                        a_ctrefs.append(a_cspecs[aci].trait_ref)
                _ = register_struct_and_injected_conformances(
                    dm,
                    diag,
                    solver.eval_ctx,
                    solver.inliner,
                    a_sd_u,
                    call_span,
                )
                var a_cids = dm.arenas.conformances.conformances_for_target(
                    a_sd_u
                )
                for aci in range(len(a_cids)):
                    var arec = dm.arenas.conformances.get(a_cids[aci]).copy()
                    if not arec.is_erroneous and not arec.spec.is_negated:
                        a_ctrefs.append(arec.spec.trait_ref)
                var a_spds = dm.arenas.decls.decl_ids_view(a_ssig.param_decls)
                var a_pmap = Dict[DeclId, ParamExprId]()
                if not a_psp_fn_c.is_empty():
                    var a_pvs = dm.arenas.types.param_slice_view(a_psp_fn_c)
                    for api in range(min(len(a_spds), len(a_pvs))):
                        if a_spds[api].is_valid() and a_pvs[api].is_valid():
                            a_pmap[a_spds[api]] = a_pvs[api]
                for aci in range(len(a_ctrefs)):
                    var act_id = a_ctrefs[aci]
                    if (
                        act_id.is_valid()
                        and Int(act_id.raw) < Int(dm.arenas.traits.count())
                        and dm.arenas.traits.get(act_id).is_closure_trait
                    ):
                        var act_tid = dm.arenas.types.intern(
                            TypeKind.trait_type(act_id)
                        )
                        if case .some(act_fn_raw) = (
                            _unwrap_closure_trait_fn_type(dm, act_tid)
                        ):
                            var act_fn_sub = act_fn_raw
                            if len(a_pmap) > 0:
                                act_fn_sub = subst_decl_refs_in_type(
                                    act_fn_sub,
                                    a_pmap,
                                    dm.arenas.types,
                                    dm.arenas.param_exprs,
                                    dm.arenas.origins,
                                    dm.arenas.traits,
                                    dm.arenas.constraints,
                                )
                            a_fn_cand = act_fn_sub
                            break
    return a_fn_cand


@inline(.never)
def _try_symbolic_head_deferral(
    a_oc: TypeId,
    e_oc: TypeId,
    active_slots: List[ParamInfSlot],
    active_env: ParamMatcherEnv,
    needs_struct_inf: Bool,
    n_s: Int,
    add_imp: UInt32,
    add_conv: UInt32,
    add_pbind: UInt32,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
) -> Optional[Tuple[Bool, Bool, Bool, UInt32, UInt32, UInt32, DiagId]]:
    """Symbolic-head deferral inside generic contexts (`can_declare_implicit`),
    guarding against rescuing distinct trait associated type projections."""
    var a_sym_head = _is_sym_head_type_ov(dm, a_oc)
    var e_sym_head = _is_sym_head_type_ov(dm, e_oc)
    if not solver.deferred_ctx.can_declare_implicit or not (
        a_sym_head or e_sym_head
    ):
        return None
    var block_sym_rescue = (
        a_sym_head
        and not e_sym_head
        and (
            is_nonmaterializable_literal_type(dm, e_oc)
            or is_std_none_or_none_struct_type(dm, e_oc)
            or _is_param_list_get_type_proj_ov(dm, a_oc)
        )
    )
    if (
        not block_sym_rescue
        and a_oc.is_valid()
        and e_oc.is_valid()
        and Int(a_oc.raw) < Int(dm.arenas.types.count())
        and Int(e_oc.raw) < Int(dm.arenas.types.count())
    ):
        if case .type_projection(ab_tp_o, amd_tp_o, _) = dm.arenas.types.get(
            a_oc
        ).kind:
            var ab_o_c = ab_tp_o
            var amd_o_c = amd_tp_o
            if case .type_projection(eb_tp_o, emd_tp_o, _) = (
                dm.arenas.types.get(e_oc).kind
            ):
                var eb_o_c = eb_tp_o
                var emd_o_c = emd_tp_o
                var amd_is_trait_assoc = False
                var emd_is_trait_assoc = False
                if dm.arenas.decls.is_valid_id(amd_o_c):
                    var a_par = dm.arenas.decls.get_entry(amd_o_c).parent_decl
                    if (
                        dm.arenas.decls.is_valid_id(a_par)
                        and dm.arenas.decls.get_entry(a_par).kind
                        == DeclKind.trait_decl
                    ):
                        amd_is_trait_assoc = True
                if dm.arenas.decls.is_valid_id(emd_o_c):
                    var e_par = dm.arenas.decls.get_entry(emd_o_c).parent_decl
                    if (
                        dm.arenas.decls.is_valid_id(e_par)
                        and dm.arenas.decls.get_entry(e_par).kind
                        == DeclKind.trait_decl
                    ):
                        emd_is_trait_assoc = True
                if amd_is_trait_assoc and emd_is_trait_assoc:
                    var eq_assump_tp = False
                    if solver.eval_ctx.assumptions.has_assumptions():
                        var pa_o = dm.arenas.param_exprs.make_type(a_oc)
                        var pe_o = dm.arenas.param_exprs.make_type(e_oc)
                        eq_assump_tp = solver.eval_ctx.assumptions.are_identical_under_assumptions(
                            pa_o, pe_o
                        )
                    if not eq_assump_tp:
                        var eb_res = pre_align_param(eb_o_c, dm.arenas.types)
                        var eb_slot = -1
                        if eb_res.is_valid() and Int(eb_res.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(eb_res).kind:
                                case .param_decl_type(epd_eb):
                                    eb_slot = _find_slot_idx_in_active_env(
                                        epd_eb,
                                        active_slots,
                                        active_env,
                                        dm,
                                        match_by_name=True,
                                    )
                                case .param_index_type(_, epi_eb):
                                    var cs_eb = (
                                        n_s if needs_struct_inf else 0
                                    ) + Int(epi_eb)
                                    if cs_eb < len(active_slots):
                                        eb_slot = cs_eb
                                case _:
                                    pass
                        if (
                            eb_slot >= 0
                            and active_slots[eb_slot].state
                            != ParamSlotState.unbound
                        ):
                            if case .some(.type_val(eb_bt)) = active_slots[
                                eb_slot
                            ].value:
                                eb_res = pre_align_param(eb_bt, dm.arenas.types)
                        var ab_res = pre_align_param(ab_o_c, dm.arenas.types)
                        var both_non_self_pds = False
                        var distinct_non_self_pds = False
                        if (
                            ab_res.is_valid()
                            and eb_res.is_valid()
                            and Int(ab_res.raw) < Int(dm.arenas.types.count())
                            and Int(eb_res.raw) < Int(dm.arenas.types.count())
                        ):
                            if case .param_decl_type(apd_o) = (
                                dm.arenas.types.get(ab_res).kind
                            ):
                                var apd_oc = apd_o
                                if case .param_decl_type(epd_o) = (
                                    dm.arenas.types.get(eb_res).kind
                                ):
                                    var epd_oc = epd_o
                                    var anm_o = dm.arenas.interner.resolve_ref(
                                        dm.arenas.decls.get_entry(
                                            apd_oc
                                        ).name_sym
                                    )
                                    var enm_o = dm.arenas.interner.resolve_ref(
                                        dm.arenas.decls.get_entry(
                                            epd_oc
                                        ).name_sym
                                    )
                                    if (
                                        dm.arenas.decls.get_entry(apd_oc).kind
                                        == DeclKind.param_decl
                                        and dm.arenas.decls.get_entry(
                                            epd_oc
                                        ).kind
                                        == DeclKind.param_decl
                                        and anm_o != "Self"
                                        and enm_o != "Self"
                                        and anm_o != "_Self"
                                        and enm_o != "_Self"
                                    ):
                                        both_non_self_pds = True
                                        if apd_oc != epd_oc:
                                            var base_eq = False
                                            if (
                                                solver.eval_ctx.assumptions.has_assumptions()
                                            ):
                                                var pab_o = dm.arenas.param_exprs.make_type(
                                                    ab_res
                                                )
                                                var peb_o = dm.arenas.param_exprs.make_type(
                                                    eb_res
                                                )
                                                base_eq = solver.eval_ctx.assumptions.are_identical_under_assumptions(
                                                    pab_o, peb_o
                                                )
                                            if not base_eq:
                                                distinct_non_self_pds = True
                        if both_non_self_pds and (
                            amd_o_c != emd_o_c or distinct_non_self_pds
                        ):
                            block_sym_rescue = True
    if not block_sym_rescue:
        var sym_imp = add_imp + (
            UInt32(1) if (a_sym_head and not e_sym_head) else UInt32(0)
        )
        var sym_pbind = add_pbind + (
            UInt32(1) if (e_sym_head and not a_sym_head) else UInt32(0)
        )
        return (
            True,
            True,
            False,
            sym_imp,
            add_conv,
            sym_pbind,
            DiagId.INVALID,
        )
    return None


@inline(.never)
def _eval_cand_prepare_fn_header(
    fn_decl: DeclId,
    is_implicit_ctor_flag: Bool,
    rec_is_mut: Bool,
    rec_oid: OriginId,
    eff_os_self: TypeId,
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    var s_pspecs: List[M3FnParamSpec],
    n_s: Int,
    struct_pspan_complete: Bool,
    eff_self_tid: TypeId,
    check_body_asserts: Bool,
    allow_nested_imp: Bool,
    os: OverloadSet,
    explicit_param_operands: ImmSpan[CallOperand, _],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut fail_eval: CandidateEval,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Optional[CandidateHeader]:
    """Validates candidate signature, assigns runtime args, and prepares `CandidateHeader`.
    """
    var eff_fn_decl = _unwrap_import_decl_for_param_inf(
        dm, diag, solver, fn_decl, call_span
    )
    if not dm.arenas.decls.is_valid_id(eff_fn_decl):
        fail_eval.failure_reason = String("invalid candidate declaration")
        return None
    fail_eval.decl = eff_fn_decl
    var is_mojoc = (
        dm.arenas.decls.get_entry(eff_fn_decl).source_kind
        == DeclOriginSource.mojoc_bytecode
    )
    if not dm.arenas.decls.has_signature(eff_fn_decl) or (
        not is_mojoc and eff_fn_decl not in dm.finalized_sig_decls
    ):
        try:
            _ = solver.materialize_decl_sig(dm, diag, eff_fn_decl, call_span)
        except:
            pass
    if not dm.arenas.decls.has_signature(eff_fn_decl):
        fail_eval.failure_reason = String("candidate missing signature")
        return None

    var fsig = dm.arenas.decls.get_signature(eff_fn_decl).copy()
    var ftid = pre_align_param(fsig.type_id, dm.arenas.types)
    var f_unpack = _unpack_fn_or_generator_sig(dm.arenas.types, ftid)
    if not f_unpack:
        fail_eval.failure_reason = String("candidate is not callable")
        return None
    var tup = f_unpack.value()
    var fmeta = _fn_metadata_or_default(dm.arenas.types, tup[3])
    var is_imp_ctor = (
        is_implicit_ctor_flag
        or fmeta.is_implicit
        or _is_implicit_ctor_decl(dm, eff_fn_decl)
    )

    if os.syntax == CallSyntax.implicit_convert and not is_imp_ctor:
        fail_eval.failure_reason = String("constructor is not marked @implicit")
        return None

    var is_ctor_call = (
        os.syntax == CallSyntax.type_call
        or os.syntax == CallSyntax.implicit_convert
    )
    var strip_self = (
        os.syntax == CallSyntax.method_call
        or os.syntax == CallSyntax.method_call_synthetic
        or os.syntax == CallSyntax.operator_call
        or os.syntax == CallSyntax.reversed_operator
        or os.syntax == CallSyntax.subscript_call
        or os.syntax == CallSyntax.type_call
        or os.syntax == CallSyntax.implicit_convert
    )
    var f_args = _snapshot_fn_params(dm.arenas.types, tup[1])
    var canon_args = _canonicalize_fn_args_for_call(
        f_args,
        fmeta,
        strip_self,
        is_mojoc,
        tup[2],
        len(runtime_arg_operands),
        dm,
    )
    var eff_args = canon_args[0].copy()
    var has_kwargs_p = canon_args[1]

    var a_assign = assign_operands_to_pogs(
        ImmSpan(eff_args),
        runtime_arg_operands,
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        call_span,
        has_kwargs_param=has_kwargs_p,
        is_speculative=True,
    )
    if not a_assign.success:
        fail_eval.failure_reason = a_assign.failure_reason
        fail_eval.fail_kind = CandidateFailKind.arity_or_kw
        return None

    var is_static_struct_inf = (
        not is_ctor_call
        and fmeta.is_static
        and dm.arenas.decls.is_valid_id(struct_decl)
        and dm.arenas.decls.has_signature(struct_decl)
        and n_s > 0
        and not struct_pspan_complete
    )
    var needs_struct_inf = (
        (is_ctor_call or is_static_struct_inf)
        and dm.arenas.decls.is_valid_id(struct_decl)
        and dm.arenas.decls.has_signature(struct_decl)
        and n_s > 0
        and not struct_pspan_complete
    )

    var pspan = dm.arenas.decls.get_param_specs(eff_fn_decl)
    if pspan.is_empty():
        pspan = tup[0]
    var pview = dm.arenas.types.fn_param_slice_view(pspan)
    var base_pspecs = List[M3FnParamSpec](capacity=len(pview))
    for i in range(len(pview)):
        var fp = pview[i]
        var pm = ParamPassingMode.from_passing_kind(fp.passing)
        if (
            pm == ParamPassingMode.variadic_types
            or pm == ParamPassingMode.variadic_vals
        ):
            pm = classify_param_spec_passing_mode(
                fp.type_id, True, pm, dm.arenas.types
            )
        base_pspecs.append(M3FnParamSpec(fp, pm))

    var norm_explicit_ops = _normalize_single_fn_explicit_ops(
        explicit_param_operands,
        solver,
        dm,
        diag,
        call_span,
        ImmSpan(s_pspecs) if (needs_struct_inf and is_ctor_call) else ImmSpan(
            base_pspecs
        ),
    )

    var exp_pos_only_count = 0
    var has_kw_exp = False
    if not (needs_struct_inf and is_ctor_call):
        for oi in range(len(explicit_param_operands)):
            if explicit_param_operands[oi].keyword_sym != 0:
                has_kw_exp = True
            else:
                exp_pos_only_count += 1
    var max_shift = (
        len(base_pspecs)
        - exp_pos_only_count if (
            not (needs_struct_inf and is_ctor_call)
            and not has_kw_exp
            and exp_pos_only_count > 0
            and len(base_pspecs) > exp_pos_only_count
        ) else 0
    )

    var err_sym = dm.arenas.interner.intern("__error__")
    var res_sym = dm.arenas.interner.intern("__result__")
    return CandidateHeader(
        fn_decl,
        eff_fn_decl,
        is_mojoc,
        fsig^,
        ftid,
        tup[0],
        tup[1],
        tup[2],
        fmeta,
        is_imp_ctor,
        is_ctor_call,
        strip_self,
        f_args^,
        eff_args^,
        a_assign^,
        is_static_struct_inf,
        needs_struct_inf,
        base_pspecs^,
        norm_explicit_ops^,
        max_shift,
        err_sym,
        res_sym,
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
    )


@inline(.never)
def _eval_cand_build_active_slots(
    hdr: CandidateHeader,
    mut st: CandidateShiftState,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Builds unified `active_slots`/`active_env` (struct+fn or fn-only)."""
    st.pbind_count = st.p_assign.num_param_bindings + st.s_pbind
    st.sub_self_tid = st.cur_eff_self_tid
    st.sub_struct_pspan = st.eff_struct_pspan
    if not st.shift_ok:
        return
    if hdr.needs_struct_inf:
        for j in range(hdr.n_s):
            st.active_slots.append(st.s_slots[j].copy())
            if case .some(pd) = st.s_env.implicit_param_decls.find(UInt32(j)):
                st.active_env.implicit_param_decls[UInt32(j)] = pd
            if case .some(pe) = st.s_env.slot_param_exprs.find(UInt32(j)):
                st.active_env.slot_param_exprs[UInt32(j)] = pe
        for i in range(st.n_slots):
            st.active_slots.append(st.slots[i].copy())
            if case .some(pd) = st.env.implicit_param_decls.find(UInt32(i)):
                st.active_env.implicit_param_decls[UInt32(hdr.n_s + i)] = pd
            if case .some(pe) = st.env.slot_param_exprs.find(UInt32(i)):
                var remapped = pe
                if pe.is_valid() and Int(pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .param_index_ref(0, idx, ptid) = (
                        dm.arenas.param_exprs.nodes[Int(pe.raw)]
                    ):
                        remapped = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_index_ref(
                                0, UInt16(hdr.n_s) + idx, ptid
                            )
                        )
                st.active_env.slot_param_exprs[UInt32(hdr.n_s + i)] = remapped
        if dm.arenas.decls.is_valid_id(hdr.struct_decl) and hdr.n_s > 0:
            var pre_s_args = List[ParamExprId](capacity=hdr.n_s)
            for j in range(hdr.n_s):
                if (
                    st.s_slots[j].state == ParamSlotState.bound_explicit
                    and st.s_slots[j].value.__bool__()
                ):
                    pre_s_args.append(
                        safe_intern_pvalue(
                            dm, diag, st.s_slots[j].value.value(), call_span
                        )
                    )
                elif case .some(pe) = st.s_env.slot_param_exprs.find(UInt32(j)):
                    pre_s_args.append(pe)
                else:
                    pre_s_args.append(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_index_ref(
                                0, UInt16(j), hdr.s_pspecs[j].base.type_id
                            )
                        )
                    )
            st.sub_struct_pspan = dm.arenas.types.intern_param_slice(
                ImmSpan(pre_s_args)
            )
            st.sub_self_tid = dm.arenas.types.intern(
                TypeKind.struct_type(hdr.struct_decl, st.sub_struct_pspan)
            )
    else:
        for i in range(st.n_slots):
            st.active_slots.append(st.slots[i].copy())
            if case .some(pd) = st.env.implicit_param_decls.find(UInt32(i)):
                st.active_env.implicit_param_decls[UInt32(i)] = pd
            if case .some(pe) = st.env.slot_param_exprs.find(UInt32(i)):
                st.active_env.slot_param_exprs[UInt32(i)] = pe


@inline(.never)
def _eval_cand_infer_origin_and_typelist_from_deferred_exp(
    si: Int,
    d_actual: TypeId,
    d_exp: TypeId,
    hdr: CandidateHeader,
    mut st: CandidateShiftState,
    mut dm: DeclMaterializer,
):
    """Infers companion origin/typelist slots and promotes resolved `deferred_explicit` slot.
    """
    var exp_val_opt: Optional[PValue] = None
    if hdr.needs_struct_inf and si < hdr.n_s:
        if si < len(st.s_exp_vals):
            exp_val_opt = st.s_exp_vals[si]
    else:
        var fn_si = si - hdr.n_s if hdr.needs_struct_inf else si
        if fn_si >= 0 and fn_si < len(st.p_assign.explicit_vals):
            exp_val_opt = st.p_assign.explicit_vals[fn_si]
    if case .some(ev_orig) = exp_val_opt:
        if case .some(e_oid) = extract_origin_id_from_pval(ev_orig, dm):
            var de_c = pre_align_param(d_exp, dm.arenas.types)
            if de_c.is_valid() and Int(de_c.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(_, de_psp) = dm.arenas.types.get(
                    de_c
                ).kind:
                    var de_pv = dm.arenas.types.param_slice_view(de_psp)
                    for dk in range(len(de_pv)):
                        var dpe = de_pv[dk]
                        if dpe.is_valid() and Int(dpe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(dpe.raw)]:
                                case .param_index_ref(_, d_idx, _):
                                    if (
                                        Int(d_idx) < len(st.active_slots)
                                        and st.active_slots[Int(d_idx)].state
                                        == ParamSlotState.unbound
                                        and _is_mojoc_mlir_origin_param(
                                            dpe, st.active_slots, dm
                                        )
                                    ):
                                        st.active_slots[
                                            Int(d_idx)
                                        ].value = PValue.origin_val(e_oid)
                                        st.active_slots[
                                            Int(d_idx)
                                        ].state = ParamSlotState.bound_inferred
                                case .param_decl_ref(d_pd, _):
                                    for s2 in range(len(st.active_slots)):
                                        if (
                                            st.active_slots[s2].state
                                            == ParamSlotState.unbound
                                        ):
                                            if case .some(spd2) = (
                                                st.active_env.implicit_param_decls.find(
                                                    UInt32(s2)
                                                )
                                            ):
                                                if spd2 == d_pd:
                                                    var s2_is_bool = False
                                                    var s2_tc = pre_align_param(
                                                        st.active_slots[
                                                            s2
                                                        ].spec.base.type_id,
                                                        dm.arenas.types,
                                                    )
                                                    if s2_tc.is_valid() and Int(
                                                        s2_tc.raw
                                                    ) < Int(
                                                        dm.arenas.types.count()
                                                    ):
                                                        if case .struct_type(
                                                            s2_sd_r, _
                                                        ) = dm.arenas.types.get(
                                                            s2_tc
                                                        ).kind:
                                                            s2_is_bool = dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                                                unwrap_import_decl_fast(
                                                                    dm, s2_sd_r
                                                                ),
                                                                dm.arenas.decls,
                                                                dm.arenas.interner,
                                                                StdSymbolKind.bool_type,
                                                            )
                                                    if s2_is_bool:
                                                        if e_oid.is_valid() and Int(
                                                            e_oid.raw
                                                        ) < Int(
                                                            dm.arenas.origins.count()
                                                        ):
                                                            match dm.arenas.origins.mutability_of(
                                                                e_oid
                                                            ):
                                                                case .mut():
                                                                    st.active_slots[
                                                                        s2
                                                                    ].value = PValue.bool_val(
                                                                        True
                                                                    )
                                                                    st.active_slots[
                                                                        s2
                                                                    ].state = (
                                                                        ParamSlotState.bound_inferred
                                                                    )
                                                                case .imm():
                                                                    st.active_slots[
                                                                        s2
                                                                    ].value = PValue.bool_val(
                                                                        False
                                                                    )
                                                                    st.active_slots[
                                                                        s2
                                                                    ].state = (
                                                                        ParamSlotState.bound_inferred
                                                                    )
                                                                case .parametric(
                                                                    mpe_s2
                                                                ):
                                                                    st.active_slots[
                                                                        s2
                                                                    ].value = PValue.symbolic_param_expr(
                                                                        mpe_s2
                                                                    )
                                                                    st.active_slots[
                                                                        s2
                                                                    ].state = (
                                                                        ParamSlotState.bound_inferred
                                                                    )
                                                    elif _is_mojoc_mlir_origin_param(
                                                        dpe,
                                                        st.active_slots,
                                                        dm,
                                                    ) or dm._is_origin_type_id(
                                                        s2_tc
                                                    ):
                                                        st.active_slots[
                                                            s2
                                                        ].value = PValue.origin_val(
                                                            e_oid
                                                        )
                                                        st.active_slots[
                                                            s2
                                                        ].state = (
                                                            ParamSlotState.bound_inferred
                                                        )
                                                    break
                                case _:
                                    pass
        elif is_typelist_type(dm, d_exp):
            var de_tl_c = pre_align_param(d_exp, dm.arenas.types)
            if de_tl_c.is_valid() and Int(de_tl_c.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(_, de_tl_psp) = dm.arenas.types.get(
                    de_tl_c
                ).kind:
                    var de_tl_pv = dm.arenas.types.param_slice_view(de_tl_psp)
                    if len(de_tl_pv) >= 2:
                        var tl_v_pe = de_tl_pv[1]
                        var tl_bind_pv = ev_orig
                        if case .type_val(tl_ev_t) = ev_orig:
                            var tl_ev_c = pre_align_param(
                                tl_ev_t, dm.arenas.types
                            )
                            if tl_ev_c.is_valid() and Int(tl_ev_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .param_decl_type(tl_vp_pd) = (
                                    dm.arenas.types.get(tl_ev_c).kind
                                ):
                                    if (
                                        unwrap_import_decl_fast(dm, tl_vp_pd)
                                        in dm.variadic_param_decls
                                    ):
                                        tl_bind_pv = PValue.symbolic_param_expr(
                                            dm.arenas.param_exprs.intern(
                                                ParamExprNode.param_decl_ref(
                                                    tl_vp_pd, d_actual
                                                )
                                            )
                                        )
                        if tl_v_pe.is_valid() and Int(tl_v_pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(tl_v_pe.raw)]:
                                case .param_index_ref(_, tl_d_idx, _):
                                    var tl_s_idx = hdr.n_s + Int(tl_d_idx) if (
                                        hdr.needs_struct_inf and si >= hdr.n_s
                                    ) else Int(tl_d_idx)
                                    if (
                                        tl_s_idx < len(st.active_slots)
                                        and st.active_slots[tl_s_idx].state
                                        == ParamSlotState.unbound
                                    ):
                                        st.active_slots[
                                            tl_s_idx
                                        ].value = tl_bind_pv
                                        st.active_slots[
                                            tl_s_idx
                                        ].state = ParamSlotState.bound_inferred
                                case .param_decl_ref(tl_d_pd, _):
                                    for s2 in range(len(st.active_slots)):
                                        if (
                                            st.active_slots[s2].state
                                            == ParamSlotState.unbound
                                        ):
                                            if case .some(spd2) = (
                                                st.active_env.implicit_param_decls.find(
                                                    UInt32(s2)
                                                )
                                            ):
                                                if spd2 == tl_d_pd:
                                                    st.active_slots[
                                                        s2
                                                    ].value = tl_bind_pv
                                                    st.active_slots[
                                                        s2
                                                    ].state = (
                                                        ParamSlotState.bound_inferred
                                                    )
                                                    break
                                case _:
                                    pass
    if st.active_env.dependencies_resolved_in_arena(
        st.active_slots[si].spec.base.type_id,
        ImmSpan(st.active_slots),
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
    ):
        st.active_slots[si].state = ParamSlotState.bound_explicit
        if case .some(ev) = exp_val_opt:
            st.active_slots[si].value = ev
        else:
            var is_type_spec = _is_type_kind_spec_ov(
                dm, st.active_slots[si].spec.base.type_id
            )
            st.active_slots[si].value = PValue.type_val(
                d_actual
            ) if is_type_spec else PValue.struct_val(d_actual, SliceSpan.EMPTY)


@inline(.never)
def _eval_cand_pack_variadic_runtime_arg(
    ai: Int,
    op_idxs: List[Int],
    hdr: CandidateHeader,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[Bool, TypeId]:
    """Handles variadic runtime pack inference (`*args` / `VariadicList`).
    Returns `(consumed_pack, v_elem_override)`."""
    if (
        hdr.eff_args[ai].passing_mode != ParamPassingMode.variadic_types
        and hdr.eff_args[ai].passing_mode != ParamPassingMode.variadic_vals
    ):
        return (False, TypeId.INVALID)
    var v_elem_override = _unwrap_variadic_list_elem_type(
        dm, hdr.eff_args[ai].base.type_id
    )
    var pack_slot = -1
    var exp_pack_c = pre_align_param(
        hdr.eff_args[ai].base.type_id, dm.arenas.types
    )
    var pack_target = exp_pack_c
    if v_elem_override.is_valid():
        pass
    elif exp_pack_c.is_valid() and Int(exp_pack_c.raw) < Int(
        dm.arenas.types.count()
    ):
        if case .param_list_type(pit) = dm.arenas.types.get(exp_pack_c).kind:
            pack_target = pre_align_param(pit, dm.arenas.types)
        elif case .struct_type(_, psp) = dm.arenas.types.get(exp_pack_c).kind:
            var pv_pk = dm.arenas.types.param_slice_view(psp)
            if len(pv_pk) > 0:
                var pk0 = pv_pk[0]
                if pk0.is_valid() and Int(pk0.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .param_decl_ref(ppd0, _) = (
                        dm.arenas.param_exprs.nodes[Int(pk0.raw)]
                    ):
                        for si in range(len(st.active_slots)):
                            if case .some(spd) = (
                                st.active_env.implicit_param_decls.find(
                                    UInt32(si)
                                )
                            ):
                                if spd == ppd0:
                                    pack_slot = si
                                    break
    if (
        pack_slot < 0
        and pack_target.is_valid()
        and Int(pack_target.raw) < Int(dm.arenas.types.count())
    ):
        match dm.arenas.types.get(pack_target).kind:
            case .param_decl_type(ppd):
                for si in range(len(st.active_slots)):
                    if case .some(spd) = (
                        st.active_env.implicit_param_decls.find(UInt32(si))
                    ):
                        if spd == ppd:
                            pack_slot = si
                            break
            case .param_index_type(_, pidx):
                var si = Int(pidx)
                if si >= 0 and si < len(st.active_slots):
                    pack_slot = si
            case _:
                pass
    if pack_slot < 0 and not v_elem_override.is_valid():
        for si in range(len(st.active_slots)):
            var snm = dm.arenas.interner.resolve_ref(
                st.active_slots[si].spec.base.name_sym
            )
            if (
                st.active_slots[si].spec.passing_mode
                == ParamPassingMode.variadic_types
                or ".values`" in snm
            ):
                pack_slot = si
                break
    if pack_slot < 0:
        return (False, v_elem_override)

    var pack_pes = List[ParamExprId](capacity=len(op_idxs))
    for ii in range(len(op_idxs)):
        var oi = op_idxs[ii]
        if oi < 0 or oi >= len(runtime_arg_operands):
            continue
        var ext = _extract_call_arg_cvalue_and_tid(
            runtime_arg_operands[oi],
            hdr.eff_args[ai].base.convention,
            st.conv_cost,
            synth_ov_pval=False,
            solver=solver,
            dm=dm,
            diag=diag,
            call_span=call_span,
        )
        if not ext[0]:
            st.shift_fail.fail_diag = ext[3]
            st.shift_fail.failure_reason = ext[4]
            st.shift_ok = False
            return (True, v_elem_override)
        var a_tid_p = ext[2]
        if is_nonmaterializable_literal_type(dm, a_tid_p):
            var nm_t = resolve_nonmaterializable_target_sema(
                solver, dm, diag, a_tid_p, call_span
            )
            if nm_t.is_valid():
                a_tid_p = nm_t
        pack_pes.append(dm.arenas.param_exprs.make_type(a_tid_p))

    if st.active_slots[pack_slot].state == ParamSlotState.unbound:
        st.active_slots[pack_slot].value = PValue.param_list_val(
            _canonical_param_list_val_elem_tid_ov(
                st.active_slots[pack_slot].spec.base.type_id, True, dm
            ),
            dm.arenas.param_exprs.push_args(ImmSpan(pack_pes)),
        )
        st.active_slots[pack_slot].state = ParamSlotState.bound_inferred
    elif case .some(bound_pv_pk) = st.active_slots[pack_slot].value:
        if case .param_list_val(_, bsp_pk) = bound_pv_pk:
            var b_elems_pk = dm.arenas.param_exprs.args_view(bsp_pk)
            var b_has_unpack_or_ell = False
            for bi_pk in range(len(b_elems_pk)):
                var be_pk = b_elems_pk[bi_pk]
                if be_pk.is_valid() and Int(be_pk.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(be_pk.raw)]:
                        case .unpacked(_) | .value(.ellipsis_val()):
                            b_has_unpack_or_ell = True
                            break
                        case _:
                            pass
            if not b_has_unpack_or_ell and len(op_idxs) != len(b_elems_pk):
                st.shift_fail.failure_reason = String(
                    "variadic argument count mismatch"
                )
                st.shift_fail.fail_kind = CandidateFailKind.arity_or_kw
                st.shift_ok = False
                return (True, v_elem_override)
    for si2 in range(len(st.active_slots)):
        if st.active_slots[si2].state == ParamSlotState.unbound:
            var snm2 = dm.arenas.interner.resolve_ref(
                st.active_slots[si2].spec.base.name_sym
            )
            if ".values`" in snm2:
                st.active_slots[si2].value = PValue.param_list_val(
                    _canonical_param_list_val_elem_tid_ov(
                        st.active_slots[si2].spec.base.type_id, True, dm
                    ),
                    dm.arenas.param_exprs.push_args(ImmSpan(pack_pes)),
                )
                st.active_slots[si2].state = ParamSlotState.bound_inferred
    return (True, v_elem_override)


@inline(.never)
def _eval_cand_apply_bound_fn_slots_to_exp(
    exp_t_in: TypeId,
    ai: Int,
    hdr: CandidateHeader,
    st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> TypeId:
    """Applies already-bound fn slots into `exp_t_in` (plus dependent `.mojo_source` tuple arg eval).
    """
    var exp_t = exp_t_in
    if hdr.needs_struct_inf or len(st.active_slots) == 0:
        return exp_t
    var bound_fn_pes = List[ParamExprId](capacity=len(st.active_slots))
    var bound_fn_dmap = Dict[DeclId, ParamExprId]()
    var has_bound_fn = False
    for bfi in range(len(st.active_slots)):
        var bpe_p1 = ParamExprId.INVALID
        if (
            st.active_slots[bfi].state != ParamSlotState.unbound
            and not st.active_slots[bfi].explicitly_unbound
            and st.active_slots[bfi].value.__bool__()
        ):
            var bval_p1 = st.active_slots[bfi].value.value()
            var is_ell_p1 = False
            match bval_p1:
                case .ellipsis_val():
                    is_ell_p1 = True
                case .symbolic_param_expr(spe_p1):
                    var su_p1 = unwrap_upcast_downcast_pe(dm, spe_p1)
                    if su_p1.is_valid() and Int(su_p1.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(su_p1.raw)]
                        ):
                            is_ell_p1 = True
                case _:
                    pass
            if not is_ell_p1:
                bpe_p1 = _pvalue_to_param_expr(dm.arenas.param_exprs, bval_p1)
                has_bound_fn = True
                if case .some(bpd) = st.active_env.implicit_param_decls.find(
                    UInt32(bfi)
                ):
                    bound_fn_dmap[bpd] = bpe_p1
        bound_fn_pes.append(bpe_p1)
    if has_bound_fn:
        exp_t = _apply_partial_fn_slot_subst(
            exp_t, bound_fn_pes, bound_fn_dmap, dm, diag, call_span
        )
        var exp_is_param_or_empty_tup = is_parametric_tuple_type(dm, exp_t)
        if not exp_is_param_or_empty_tup:
            if case .some(et_el_chk) = is_tuple_struct_type(dm, exp_t):
                exp_is_param_or_empty_tup = len(et_el_chk) == 0
        if not hdr.is_mojoc and exp_is_param_or_empty_tup:
            var dep_tv = _eval_dependent_mojo_source_tuple_arg(
                hdr.eff_fn_decl,
                hdr.eff_args[ai].base.name_sym,
                ai,
                st.active_slots,
                st.active_env,
                solver,
                dm,
                diag,
            )
            if dep_tv.is_valid():
                exp_t = dep_tv
    return exp_t


@inline(.never)
def _eval_cand_score_self_convention(
    hdr: CandidateHeader,
    rec_cv: Optional[CValue],
    mut st: CandidateShiftState,
    dm: DeclMaterializer,
):
    """Scores receiver `self` convention cost and implicit `ref` origin parameter binding.
    """
    if not (
        st.shift_ok
        and hdr.strip_self
        and not hdr.is_ctor_call
        and len(hdr.f_args) > 0
        and hdr.f_args[0].name_sym == StringInterner.SYM_SELF
    ):
        return
    if case .some(rcv) = rec_cv:
        var self_cr = _check_runtime_arg_convention(
            rcv.category, hdr.f_args[0].convention
        )
        if not self_cr[0] or (
            hdr.f_args[0].convention == ArgConvention.mut and not hdr.rec_is_mut
        ):
            st.conv_cost += 3
        else:
            st.conv_cost += self_cr[1]
    if not hdr.is_mojoc and hdr.f_args[0].convention == ArgConvention.ref_arg:
        var s0_ref_t = pre_align_param(hdr.f_args[0].type_id, dm.arenas.types)
        var s0_has_explicit_origin_param = False
        if s0_ref_t.is_valid() and Int(s0_ref_t.raw) < Int(
            dm.arenas.types.count()
        ):
            if case .ref_type(_, s0_ref_oid, _) = dm.arenas.types.get(
                s0_ref_t
            ).kind:
                if s0_ref_oid.is_valid() and Int(s0_ref_oid.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    match dm.arenas.origins.get(s0_ref_oid):
                        case .param_decl_ref(_, _) | .param_index_ref(_, _, _):
                            s0_has_explicit_origin_param = True
                        case _:
                            pass
        if not s0_has_explicit_origin_param:
            st.pbind_count += 1


@inline(.never)
def _eval_cand_finalize_struct_params(
    hdr: CandidateHeader,
    has_runtime_args: Bool,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Runs Stage 3..6 parameter inference for struct params when `needs_struct_inf`.
    """
    st.struct_unprovable_only = False
    if not (st.shift_ok and hdr.needs_struct_inf):
        return
    var s_pinf = _run_staged_param_inf_with_sym_defaults(
        st.s_slots,
        st.s_env,
        hdr.struct_decl,
        ImmSpan(st.s_exp_vals),
        ImmSpan(st.s_exp_exprs),
        ImmSpan(st.s_exp_types),
        ImmSpan(st.s_exp_holes),
        st.s_binding_mode,
        has_runtime_args,
        allow_sym_default_retry=True,
        solver=solver,
        dm=dm,
        diag=diag,
        call_span=call_span,
    )
    var out_self_rescued = False
    if not s_pinf.success:
        var all_var_slots_ok = len(st.s_slots) > 0
        var has_var_s_slot = False
        var built_var_pes = List[ParamExprId](capacity=len(st.s_slots))
        for sbi in range(len(st.s_slots)):
            if (
                st.s_slots[sbi].spec.passing_mode
                == ParamPassingMode.variadic_types
            ):
                has_var_s_slot = True
            if case .some(sbv) = st.s_slots[sbi].value:
                built_var_pes.append(
                    safe_intern_pvalue(dm, diag, sbv, call_span)
                )
            elif sbi < len(st.s_exp_vals) and st.s_exp_vals[sbi].__bool__():
                built_var_pes.append(
                    safe_intern_pvalue(
                        dm, diag, st.s_exp_vals[sbi].value(), call_span
                    )
                )
            else:
                all_var_slots_ok = False
                break
        if all_var_slots_ok and has_var_s_slot:
            s_pinf.resolved_params = built_var_pes^
        elif (
            _all_resolved_pes_valid(s_pinf.resolved_params, hdr.n_s)
            and len(s_pinf.unprovable_constraints) > 0
        ):
            st.struct_unprovable_only = True
        elif hdr.is_static_struct_inf:
            pass
        else:
            if hdr.is_ctor_call and dm.arenas.decls.is_valid_id(
                hdr.struct_decl
            ):
                var ast_out_rescue = _eval_mojo_source_ctor_out_self_ast(
                    st.cur_eff_self_tid,
                    hdr.struct_decl,
                    st.eff_struct_pspan,
                    hdr.eff_fn_decl,
                    st.resolved_fn_params,
                    hdr.eff_args,
                    hdr.a_assign,
                    runtime_arg_operands,
                    solver,
                    dm,
                    diag,
                    call_span,
                )
                if case .some(resc_tid) = ast_out_rescue:
                    var resc_c = pre_align_param(resc_tid, dm.arenas.types)
                    if resc_c.is_valid() and Int(resc_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(resc_sd, resc_ps) = (
                            dm.arenas.types.get(resc_c).kind
                        ):
                            if (
                                unwrap_import_decl_fast(dm, resc_sd)
                                == hdr.struct_decl
                                and not resc_ps.is_empty()
                            ):
                                st.eff_struct_pspan = resc_ps
                                st.cur_eff_self_tid = resc_c
                                out_self_rescued = True
            if not out_self_rescued:
                st.shift_fail.failure_reason = String(
                    "struct parameter inference failed"
                )
                st.shift_ok = False
    if (
        st.shift_ok
        and not out_self_rescued
        and len(s_pinf.resolved_params) > 0
        and (
            s_pinf.success
            or st.struct_unprovable_only
            or not hdr.is_static_struct_inf
        )
    ):
        st.eff_struct_pspan = normalize_variadic_struct_pspan_for_decl(
            hdr.struct_decl,
            dm.arenas.types.intern_param_slice(ImmSpan(s_pinf.resolved_params)),
            dm,
        )
        st.cur_eff_self_tid = dm.arenas.types.intern(
            TypeKind.struct_type(hdr.struct_decl, st.eff_struct_pspan)
        )


@inline(.never)
def _eval_cand_check_mojo_source_where_unlowered(
    fn_cids: List[ConstraintId],
    hdr: CandidateHeader,
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Detects Phase-2 unlowered `where` clauses on `.mojo_source` functions."""
    if len(fn_cids) == 0 or hdr.is_mojoc:
        return
    if case .some(fref_w) = dm.decl_ast_ref.find(hdr.eff_fn_decl):
        if dm.files.has_file(fref_w[0]):
            var fai_w = dm.files.entries[Int(fref_w[0].raw)].ast_idx
            if fai_w != 0xFFFF_FFFF and Int(fai_w) < len(dm.files.asts):
                if case .def_decl(ddi_w) = (
                    dm.files.asts[Int(fai_w)].get_stmt(fref_w[1]).kind
                ):
                    var dd_w = dm.files.asts[Int(fai_w)].get_def_decl(ddi_w)
                    var wv_a = dm.files.asts[Int(fai_w)].view_constraints(
                        dd_w.sig.where_clauses
                    )
                    var w_conds = List[ExprId](capacity=len(wv_a))
                    for wj in range(len(wv_a)):
                        w_conds.append(wv_a[wj].condition)
                    var n_wchk = min(len(fn_cids), len(w_conds))
                    for wi in range(n_wchk):
                        var c_raw = fn_cids[wi]
                        if dm.arenas.constraints.is_valid_id(c_raw):
                            var cp_raw = dm.arenas.constraints.get(
                                c_raw
                            ).proposition
                            if cp_raw.is_valid() and Int(cp_raw.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .value(.bool_val(bv_w)) = (
                                    dm.arenas.param_exprs.nodes[Int(cp_raw.raw)]
                                ):
                                    if bv_w:
                                        var cu_w = dm.files.asts[
                                            Int(fai_w)
                                        ].unwrap_parens(w_conds[wi])
                                        var is_lit_true = False
                                        if cu_w.is_valid():
                                            if case .bool_lit(bl_w) = (
                                                dm.files.asts[Int(fai_w)]
                                                .get_expr(cu_w)
                                                .kind
                                            ):
                                                is_lit_true = bl_w
                                        if not is_lit_true:
                                            var fn_sc_w = hdr.fsig.members_scope if hdr.fsig.members_scope.is_valid() else dm.arenas.decls.get_entry(
                                                hdr.eff_fn_decl
                                            ).scope
                                            if case .some(ct_v) = (
                                                _eval_ast_where_conforms_to_sema(
                                                    fai_w,
                                                    cu_w,
                                                    fn_sc_w,
                                                    hdr.struct_decl,
                                                    st.eff_struct_pspan,
                                                    hdr.eff_fn_decl,
                                                    ImmSpan(
                                                        st.resolved_fn_params
                                                    ),
                                                    solver,
                                                    dm,
                                                    diag,
                                                    call_span,
                                                )
                                            ):
                                                if ct_v == TriBool.yes:
                                                    continue
                                                if ct_v == TriBool.no:
                                                    st.shift_fail.failed_where_only = (
                                                        True
                                                    )
                                                    st.shift_fail.fail_kind = (
                                                        CandidateFailKind.where_only
                                                    )
                                                    st.shift_fail.failed_constraint = (
                                                        c_raw
                                                    )
                                                    st.shift_fail.failure_reason = String(
                                                        "where constraint"
                                                        " violated"
                                                    )
                                                    st.shift_ok = False
                                                    break
                                            st.any_inconclusive = True
                                            break


@inline(.never)
def _eval_cand_check_where_and_out_self(
    hdr: CandidateHeader,
    explicit_param_operands_empty: Bool,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Declares implicit params, verifies struct+fn `where` constraints, checks
    inherited trait conformance, and resolves/checks constructor `out self`."""
    if st.shift_ok and st.fn_pinf_success and not st.struct_unprovable_only:
        for ii in range(len(st.env.implicit_decls)):
            var s_idx = Int(st.env.implicit_decls[ii])
            if s_idx < len(st.pspecs):
                var is_prepend = (
                    st.pspecs[s_idx].passing_mode == ParamPassingMode.infer_only
                )
                _ = solver.deferred_ctx.implicit_manager.declare_implicit_param(
                    st.pspecs[s_idx].base.name_sym,
                    st.pspecs[s_idx].base.type_id,
                    is_prepend,
                )

    st.deferred_cids = List[ConstraintId]()
    st.validity = OverloadValidity.valid
    if st.shift_ok:
        var fn_cids = List[ConstraintId]()
        var f_cv = dm.arenas.decls.constraints_view(hdr.fsig.where_constraints)
        for ci in range(len(f_cv)):
            fn_cids.append(f_cv[ci])
        var subst_cids = _substitute_constraints_with_struct_and_fn(
            ImmSpan(fn_cids),
            hdr.struct_decl,
            st.eff_struct_pspan,
            hdr.eff_fn_decl,
            st.resolved_fn_params,
            dm,
            diag,
            call_span,
            fn_scope_resolved=True,
        )
        if (
            hdr.is_ctor_call
            and dm.arenas.decls.is_valid_id(hdr.struct_decl)
            and dm.arenas.decls.has_signature(hdr.struct_decl)
        ):
            var st_cids = List[ConstraintId]()
            var s_cv = dm.arenas.decls.constraints_view(
                dm.arenas.decls.get_signature(hdr.struct_decl).where_constraints
            )
            for ci in range(len(s_cv)):
                st_cids.append(s_cv[ci])
            var st_subst = _substitute_constraints_with_struct_and_fn(
                ImmSpan(st_cids),
                hdr.struct_decl,
                st.eff_struct_pspan,
                DeclId.INVALID,
                List[ParamExprId](),
                dm,
                diag,
                call_span,
                fn_scope_resolved=True,
            )
            for si in range(len(st_subst)):
                subst_cids.append(st_subst[si])

        _eval_cand_check_mojo_source_where_unlowered(
            fn_cids, hdr, st, solver, dm, diag, call_span
        )

        if st.shift_ok:
            var wchk = retry_where_with_ast_fallback(
                _check_where_constraints_speculative(
                    ImmSpan(subst_cids),
                    solver,
                    dm,
                    diag,
                    call_span,
                    hdr.eff_fn_decl,
                ),
                hdr.is_mojoc,
                hdr.eff_fn_decl,
                hdr.struct_decl,
                st.eff_struct_pspan,
                ImmSpan(st.resolved_fn_params),
                solver,
                dm,
                diag,
                call_span,
            )
            if not wchk[0]:
                st.shift_fail.failed_where_only = wchk[1]
                if wchk[1]:
                    st.shift_fail.fail_kind = CandidateFailKind.where_only
                st.shift_fail.failed_constraint = wchk[2]
                st.shift_fail.failure_reason = wchk[5]
                st.shift_ok = False
            else:
                if wchk[3]:
                    st.validity = OverloadValidity.fn_constraint_inconclusive
                    st.deferred_cids = wchk[4].copy()
                if (st.struct_unprovable_only and not wchk[0]) or (
                    not st.fn_pinf_success and not (st.all_fn_bound and wchk[0])
                ):
                    st.shift_fail.failed_where_only = True
                    st.shift_fail.fail_kind = CandidateFailKind.where_only
                    if len(st.fn_pinf_unprovable) > 0:
                        st.shift_fail.failed_constraint = st.fn_pinf_unprovable[
                            0
                        ]
                    st.shift_fail.failure_reason = String(
                        "where constraint violated"
                    )
                    st.shift_ok = False

    if st.shift_ok:
        var inh_rec_tid = st.cur_eff_self_tid if st.cur_eff_self_tid.is_valid() else (
            st.sub_self_tid if st.sub_self_tid.is_valid() else hdr.eff_os_self
        )
        if case .some(inh_fail) = check_inherited_trait_method_conformance(
            dm, diag, solver, inh_rec_tid, hdr.eff_fn_decl, call_span
        ):
            st.shift_fail.failed_where_only = True
            st.shift_fail.fail_kind = CandidateFailKind.where_only
            st.shift_fail.failed_constraint = inh_fail[0]
            st.shift_fail.failure_reason = inh_fail[1]
            st.shift_ok = False

    if st.shift_ok and st.any_inconclusive:
        st.validity = OverloadValidity.fn_constraint_inconclusive

    st.ctor_out_self_opt = None
    if st.shift_ok and hdr.is_ctor_call and st.cur_eff_self_tid.is_valid():
        var out_chk = resolve_or_check_ctor_out_self(
            st.ctor_raw_out_tid,
            st.cur_eff_self_tid,
            hdr.eff_os_self,
            hdr.struct_decl,
            st.eff_struct_pspan,
            hdr.eff_fn_decl,
            st.resolved_fn_params,
            explicit_param_operands_empty,
            hdr.eff_args,
            hdr.a_assign,
            runtime_arg_operands,
            solver,
            dm,
            diag,
            call_span,
        )
        if not out_chk[0]:
            st.shift_fail.failure_reason = String(
                "constructor 'out self' type does not match target type"
            )
            st.shift_ok = False
        else:
            st.ctor_out_self_opt = out_chk[1]


@inline(.never)
def _collect_type_call_candidates(
    os: OverloadSet,
    mut cand_decls: List[DeclId],
    mut has_fw_init: Bool,
    mut fw_is_implicit: Bool,
    mut fw_fields: List[FnParamSpec],
    mut os_struct_decl: DeclId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Discovers `__init__` candidates and `@fieldwise_init` fields for `type_call` / `implicit_convert`.
    """
    if not (
        (
            os.syntax == CallSyntax.type_call
            or os.syntax == CallSyntax.implicit_convert
        )
        and os.self_result_type.is_valid()
    ):
        return
    var eff_os_st = unwrap_struct_generator_type(dm, os.self_result_type)
    if case .some(st_tup) = _extract_struct_type_and_params(
        dm.arenas.types, eff_os_st
    ):
        var sd = st_tup[0]
        os_struct_decl = sd
        if not dm.arenas.decls.has_body(sd) and not dm.active_decls.contains(
            sd
        ):
            try:
                _ = dm.materialize_decl_body(diag, sd, call_span)
            except:
                pass
        if len(cand_decls) == 0 and dm.arenas.decls.has_signature(sd):
            var ssig = dm.arenas.decls.get_signature(sd).copy()
            if ssig.members_scope.is_valid():
                var hits = dm.arenas.scopes.lookup_local(
                    ssig.members_scope, StringInterner.SYM_INIT
                )
                for hi in range(len(hits)):
                    cand_decls.append(hits[hi])
            if (
                len(cand_decls) == 0
                and os.syntax == CallSyntax.type_call
                and not ssig.conformances.is_empty()
            ):
                var c_specs = dm.arenas.decls.conformance_specs_view(
                    ssig.conformances
                )
                var c_tr_list = List[TraitRefId](capacity=len(c_specs))
                for cri in range(len(c_specs)):
                    if not c_specs[cri].is_negated:
                        c_tr_list.append(c_specs[cri].trait_ref)
                var seen_c_td = Set[DeclId]()
                for cri in range(len(c_tr_list)):
                    var ctr_i = c_tr_list[cri]
                    if not ctr_i.is_valid() or Int(ctr_i.raw) >= Int(
                        dm.arenas.traits.count()
                    ):
                        continue
                    var ctr_all = List[TraitRefId]()
                    ctr_all.append(ctr_i)
                    var c_ancs = dm.arenas.traits.snapshot_canonical_ancestors(
                        ctr_i
                    )
                    for cai in range(len(c_ancs)):
                        ctr_all.append(c_ancs[cai])
                    for ctai in range(len(ctr_all)):
                        if not ctr_all[ctai].is_valid() or Int(
                            ctr_all[ctai].raw
                        ) >= Int(dm.arenas.traits.count()):
                            continue
                        var c_td = unwrap_import_decl_fast(
                            dm, dm.arenas.traits.get(ctr_all[ctai]).decl
                        )
                        if not dm.arenas.decls.is_valid_id(c_td) or (
                            c_td in seen_c_td
                        ):
                            continue
                        if dm.is_std_package_decl(c_td):
                            continue
                        seen_c_td.add(c_td)
                        if not dm.arenas.decls.has_body(
                            c_td
                        ) and not dm.active_decls.contains(c_td):
                            try:
                                _ = dm.materialize_decl_body(
                                    diag, c_td, call_span
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_signature(c_td):
                            var c_tms = dm.arenas.decls.get_signature(
                                c_td
                            ).members_scope
                            if c_tms.is_valid():
                                var c_thits = dm.arenas.scopes.lookup_local(
                                    c_tms, StringInterner.SYM_INIT
                                )
                                for cthi in range(len(c_thits)):
                                    var c_id = unwrap_import_decl_fast(
                                        dm, c_thits[cthi]
                                    )
                                    if not dm.arenas.decls.is_valid_id(c_id):
                                        continue
                                    var is_defaulted_ti = False
                                    if case .some(tref_ast) = (
                                        dm.decl_ast_ref.find(c_id)
                                    ):
                                        if dm.files.has_file(tref_ast[0]):
                                            var t_aidx = dm.files.entries[
                                                Int(tref_ast[0].raw)
                                            ].ast_idx
                                            if t_aidx != 0xFFFF_FFFF and Int(
                                                t_aidx
                                            ) < len(dm.files.asts):
                                                if case .def_decl(t_ddi) = (
                                                    dm.files.asts[Int(t_aidx)]
                                                    .get_stmt(tref_ast[1])
                                                    .kind
                                                ):
                                                    var t_b_sp = (
                                                        dm.files.asts[
                                                            Int(t_aidx)
                                                        ]
                                                        .get_def_decl(t_ddi)
                                                        .body
                                                    )
                                                    if t_b_sp.count > 1:
                                                        is_defaulted_ti = True
                                                    elif t_b_sp.count == 1:
                                                        var t_s0 = (
                                                            dm.files.asts[
                                                                Int(t_aidx)
                                                            ].view_stmt_ids(
                                                                t_b_sp
                                                            )[
                                                                0
                                                            ]
                                                        )
                                                        var is_ell_s0 = False
                                                        if case .expr_stmt(
                                                            t_es0
                                                        ) = (
                                                            dm.files.asts[
                                                                Int(t_aidx)
                                                            ]
                                                            .get_stmt(t_s0)
                                                            .kind
                                                        ):
                                                            var t_eu = (
                                                                dm.files.asts[
                                                                    Int(t_aidx)
                                                                ].unwrap_parens(
                                                                    t_es0
                                                                )
                                                            )
                                                            if t_eu.is_valid():
                                                                if case .ellipsis_lit() = (
                                                                    dm.files.asts[
                                                                        Int(
                                                                            t_aidx
                                                                        )
                                                                    ]
                                                                    .get_expr(
                                                                        t_eu
                                                                    )
                                                                    .kind
                                                                ):
                                                                    is_ell_s0 = (
                                                                        True
                                                                    )
                                                        if not is_ell_s0:
                                                            is_defaulted_ti = (
                                                                True
                                                            )
                                    if is_defaulted_ti:
                                        cand_decls.append(c_id)
        var fw = _get_fieldwise_init_info(dm, sd)
        has_fw_init = fw[0]
        fw_is_implicit = fw[1]
        if has_fw_init and (
            os.syntax == CallSyntax.type_call or fw_is_implicit
        ):
            fw_fields = _collect_struct_field_specs(
                dm, diag, solver, sd, call_span
            )
        elif (
            not has_fw_init
            and len(cand_decls) == 0
            and os.syntax == CallSyntax.type_call
            and dm.arenas.decls.is_valid_id(sd)
            and dm.arenas.decls.get_entry(sd).source_kind
            == DeclOriginSource.mojo_source
        ):
            var undec_fields = _collect_struct_field_specs(
                dm, diag, solver, sd, call_span
            )
            if len(undec_fields) > 0:
                has_fw_init = True
                fw_fields = undec_fields^
    elif (
        os.syntax == CallSyntax.type_call
        and len(cand_decls) == 0
        and eff_os_st.is_valid()
        and Int(eff_os_st.raw) < Int(dm.arenas.types.count())
    ):
        var tr_refs_tc = List[TraitRefId]()
        var eff_os_c = pre_align_param(eff_os_st, dm.arenas.types)
        if eff_os_c.is_valid() and Int(eff_os_c.raw) < Int(
            dm.arenas.types.count()
        ):
            match dm.arenas.types.get(eff_os_c).kind:
                case .trait_type(tr_tc):
                    tr_refs_tc.append(tr_tc)
                case .trait_intersection(tr_sp_tc):
                    var tv_tc = dm.arenas.types.trait_ref_slice_view(tr_sp_tc)
                    for tvi in range(len(tv_tc)):
                        tr_refs_tc.append(tv_tc[tvi])
                case _:
                    pass
        var seen_tr_d = Set[DeclId]()
        for tri in range(len(tr_refs_tc)):
            var tref_i = tr_refs_tc[tri]
            if not tref_i.is_valid() or Int(tref_i.raw) >= Int(
                dm.arenas.traits.count()
            ):
                continue
            var tr_all = List[TraitRefId]()
            tr_all.append(tref_i)
            var ancs_tc = dm.arenas.traits.snapshot_canonical_ancestors(tref_i)
            for ai_tc in range(len(ancs_tc)):
                tr_all.append(ancs_tc[ai_tc])
            for tai in range(len(tr_all)):
                if not tr_all[tai].is_valid() or Int(tr_all[tai].raw) >= Int(
                    dm.arenas.traits.count()
                ):
                    continue
                var td_tc = unwrap_import_decl_fast(
                    dm, dm.arenas.traits.get(tr_all[tai]).decl
                )
                if not dm.arenas.decls.is_valid_id(td_tc) or (
                    td_tc in seen_tr_d
                ):
                    continue
                seen_tr_d.add(td_tc)
                if not dm.arenas.decls.has_body(
                    td_tc
                ) and not dm.active_decls.contains(td_tc):
                    try:
                        _ = dm.materialize_decl_body(diag, td_tc, call_span)
                    except:
                        pass
                if dm.arenas.decls.has_signature(td_tc):
                    var tms = dm.arenas.decls.get_signature(td_tc).members_scope
                    if tms.is_valid():
                        var thits = dm.arenas.scopes.lookup_local(
                            tms, StringInterner.SYM_INIT
                        )
                        for thi in range(len(thits)):
                            cand_decls.append(thits[thi])


@inline(.never)
def _struct_has_zero_arg_init(
    b_sd: DeclId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Bool:
    """Checks whether struct `b_sd` defines a 0-required-non-self-arg `__init__`.
    """
    if not dm.arenas.decls.has_body(b_sd) and not dm.active_decls.contains(
        b_sd
    ):
        try:
            _ = dm.materialize_decl_body(diag, b_sd, call_span)
        except:
            pass
    if not dm.arenas.decls.has_signature(b_sd):
        return False
    var bms = dm.arenas.decls.get_signature(b_sd).members_scope
    if not bms.is_valid():
        return False
    var bih = dm.arenas.scopes.lookup_local(bms, StringInterner.SYM_INIT)
    for bihi in range(len(bih)):
        var bi_d = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, bih[bihi], call_span
        )
        if not dm.arenas.decls.is_valid_id(bi_d):
            continue
        if not dm.arenas.decls.has_signature(
            bi_d
        ) and not dm.active_decls.contains(bi_d):
            try:
                _ = solver.materialize_decl_sig(dm, diag, bi_d, call_span)
            except:
                pass
        if dm.arenas.decls.has_signature(bi_d):
            var bi_t = pre_align_param(
                dm.arenas.decls.get_signature(bi_d).type_id, dm.arenas.types
            )
            if case .some(bi_tup) = _unpack_fn_or_generator_sig(
                dm.arenas.types, bi_t
            ):
                var bi_av = dm.arenas.types.fn_param_slice_view(bi_tup[1])
                var req_non_self = 0
                for bai in range(len(bi_av)):
                    if (
                        bi_av[bai].convention != ArgConvention.out
                        and bi_av[bai].name_sym != StringInterner.SYM_SELF
                        and not bi_av[bai].has_default
                    ):
                        req_non_self += 1
                if req_non_self == 0:
                    return True
    return False


@inline(.never)
def _check_select_pe_zero_init(
    pe_al: ParamExprId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Bool:
    """Checks if a `select` ParamExprId chooses between two structs with 0-arg `__init__`.
    """
    if not pe_al.is_valid() or Int(pe_al.raw) >= len(
        dm.arenas.param_exprs.nodes
    ):
        return False
    if case .param_op(sel_op, sel_sp, _) = dm.arenas.param_exprs.nodes[
        Int(pe_al.raw)
    ]:
        if sel_op == ParamOpCode.select:
            var sel_av = dm.arenas.param_exprs._snapshot_args(sel_sp)
            if len(sel_av) == 3:
                for sbi in range(1, 3):
                    var br_t_opt = _ov_extract_type_from_pe(dm, sel_av[sbi])
                    if not br_t_opt:
                        return False
                    var br_st = _extract_struct_type_and_params(
                        dm.arenas.types,
                        unwrap_struct_generator_type(dm, br_t_opt.value()),
                    )
                    if not br_st:
                        return False
                    var b_sd_s = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, br_st.value()[0], call_span
                    )
                    if (
                        not dm.arenas.decls.is_valid_id(b_sd_s)
                        or dm.arenas.decls.get_entry(b_sd_s).kind
                        != DeclKind.struct_decl
                    ):
                        return False
                    if not _struct_has_zero_arg_init(
                        b_sd_s, solver, dm, diag, call_span
                    ):
                        return False
                return True
    return False


@inline(.never)
def _check_cond_alias_ast_zero_init(
    start_al_d: DeclId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Bool:
    """Checks `.mojo_source` conditional type alias (`A if cond else B`) for 0-arg `__init__` on both branches.
    """
    var cur_al_d = start_al_d
    for _ in range(4):
        if not dm.arenas.decls.is_valid_id(cur_al_d):
            break
        var cur_al_e = dm.arenas.decls.get_entry(cur_al_d).copy()
        if (
            cur_al_e.kind != DeclKind.alias_decl
            or cur_al_e.source_kind != DeclOriginSource.mojo_source
        ):
            break
        var al_ref_o = dm.decl_ast_ref.find(cur_al_d)
        if not al_ref_o:
            break
        var al_ref = al_ref_o.value()
        if not dm.files.has_file(al_ref[0]):
            break
        var al_ai = dm.files.entries[Int(al_ref[0].raw)].ast_idx
        if al_ai == 0xFFFF_FFFF or Int(al_ai) >= len(dm.files.asts):
            break
        var al_init_e = ExprId.INVALID
        if case .comptime_decl(al_cdi) = (
            dm.files.asts[Int(al_ai)].get_stmt(al_ref[1]).kind
        ):
            al_init_e = (
                dm.files.asts[Int(al_ai)].get_comptime_decl(al_cdi).init_expr
            )
        if not al_init_e.is_valid():
            break
        var al_u = dm.files.asts[Int(al_ai)].unwrap_parens(al_init_e)
        if not al_u.is_valid():
            break
        var al_uk = dm.files.asts[Int(al_ai)].get_expr(al_u).kind
        if case .if_else(_, al_th, al_el) = al_uk:
            var brs: List[ExprId] = [al_th, al_el]
            var both_def_ok = True
            for bri in range(2):
                var bu = dm.files.asts[Int(al_ai)].unwrap_parens(brs[bri])
                if bu.is_valid():
                    var bu_k0 = dm.files.asts[Int(al_ai)].get_expr(bu).kind
                    if case .subscript(bsb, _) = bu_k0:
                        bu = dm.files.asts[Int(al_ai)].unwrap_parens(bsb)
                var b_sd = DeclId.INVALID
                if bu.is_valid():
                    var bu_k1 = dm.files.asts[Int(al_ai)].get_expr(bu).kind
                    if case .decl_ref(bsym, _) = bu_k1:
                        var bsym_v = bsym
                        var bhits: List[DeclId]
                        try:
                            bhits = dm.lookup_in_scope_with_wildcards(
                                diag, cur_al_e.scope, bsym_v, call_span
                            )
                        except:
                            bhits = dm.arenas.scopes.lookup_lexical(
                                cur_al_e.scope, bsym_v
                            )
                        if len(bhits) > 0:
                            b_sd = _unwrap_import_decl_for_param_inf(
                                dm, diag, solver, bhits[0], call_span
                            )
                if (
                    not dm.arenas.decls.is_valid_id(b_sd)
                    or dm.arenas.decls.get_entry(b_sd).kind
                    != DeclKind.struct_decl
                    or not _struct_has_zero_arg_init(
                        b_sd, solver, dm, diag, call_span
                    )
                ):
                    both_def_ok = False
                    break
            return both_def_ok
        var next_al_d = DeclId.INVALID
        if case .subscript(nsb, _) = al_uk:
            var nbu = dm.files.asts[Int(al_ai)].unwrap_parens(nsb)
            if nbu.is_valid():
                var nbu_k = dm.files.asts[Int(al_ai)].get_expr(nbu).kind
                if case .decl_ref(nsym, _) = nbu_k:
                    var nsym_v = nsym
                    var nhits: List[DeclId]
                    try:
                        nhits = dm.lookup_in_scope_with_wildcards(
                            diag, cur_al_e.scope, nsym_v, call_span
                        )
                    except:
                        nhits = dm.arenas.scopes.lookup_lexical(
                            cur_al_e.scope, nsym_v
                        )
                    if len(nhits) > 0:
                        next_al_d = _unwrap_import_decl_for_param_inf(
                            dm, diag, solver, nhits[0], call_span
                        )
        if not dm.arenas.decls.is_valid_id(next_al_d) or next_al_d == cur_al_d:
            break
        cur_al_d = next_al_d
    return False


@inline(.never)
def _has_synthesized_defaultable_init(
    os: OverloadSet,
    cand_decls_len: Int,
    runtime_args_len: Int,
    has_fw_init: Bool,
    fw_fields_len: Int,
    os_struct_decl: DeclId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Bool:
    """Checks whether a 0-arg `type_call` is satisfied by a synthesized `Defaultable.__init__`
    (struct conformance, trait/intersection bound, or conditional type alias).
    """
    if (
        os.syntax != CallSyntax.type_call
        or cand_decls_len != 0
        or runtime_args_len != 0
    ):
        return False
    if not (has_fw_init and fw_fields_len == 0) and dm.arenas.decls.is_valid_id(
        os_struct_decl
    ):
        var sd_def = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, os_struct_decl, call_span
        )
        if dm.arenas.decls.is_valid_id(sd_def):
            var cand_trs_def = List[TraitRefId]()
            if dm.arenas.decls.has_signature(sd_def):
                var cspecs_def = dm.arenas.decls.conformance_specs_view(
                    dm.arenas.decls.get_signature(sd_def).conformances
                )
                for csi in range(len(cspecs_def)):
                    if not cspecs_def[csi].is_negated:
                        cand_trs_def.append(cspecs_def[csi].trait_ref)
            var confs_def = dm.arenas.conformances.conformances_for_target(
                sd_def
            )
            for cdi in range(len(confs_def)):
                var crec_def = dm.arenas.conformances.get(confs_def[cdi]).copy()
                if not crec_def.is_erroneous and not crec_def.spec.is_negated:
                    cand_trs_def.append(crec_def.spec.trait_ref)
            for cdi in range(len(cand_trs_def)):
                var ctr = cand_trs_def[cdi]
                if not ctr.is_valid() or Int(ctr.raw) >= Int(
                    dm.arenas.traits.count()
                ):
                    continue
                var tr_d_def = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, dm.arenas.traits.get(ctr).decl, call_span
                )
                if dm.arenas.std_symbols.has_trait_bit(
                    tr_d_def, StdSymbols.TRAIT_BIT_DEFAULTABLE
                ):
                    return True
                var anc_def = dm.arenas.traits.snapshot_canonical_ancestors(ctr)
                for ai_d in range(len(anc_def)):
                    var atr = anc_def[ai_d]
                    if not atr.is_valid() or Int(atr.raw) >= Int(
                        dm.arenas.traits.count()
                    ):
                        continue
                    var atr_d = _unwrap_import_decl_for_param_inf(
                        dm,
                        diag,
                        solver,
                        dm.arenas.traits.get(atr).decl,
                        call_span,
                    )
                    if dm.arenas.std_symbols.has_trait_bit(
                        atr_d, StdSymbols.TRAIT_BIT_DEFAULTABLE
                    ):
                        return True
    if not os.self_result_type.is_valid():
        return False
    var res_def_t = pre_align_param(
        resolve_type_projection_sema(
            os.self_result_type, solver, dm, diag, call_span
        ),
        dm.arenas.types,
    )
    var def_trs = List[TraitRefId]()
    if res_def_t.is_valid() and Int(res_def_t.raw) < Int(
        dm.arenas.types.count()
    ):
        match dm.arenas.types.get(res_def_t).kind:
            case .trait_type(dtr):
                def_trs.append(dtr)
            case .trait_intersection(dtsp):
                var dtv = dm.arenas.types.trait_ref_slice_view(dtsp)
                for di_t in range(len(dtv)):
                    def_trs.append(dtv[di_t])
            case _:
                pass
    for di_t in range(len(def_trs)):
        var ctr_t = def_trs[di_t]
        if not ctr_t.is_valid() or Int(ctr_t.raw) >= Int(
            dm.arenas.traits.count()
        ):
            continue
        var tr_d_t = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, dm.arenas.traits.get(ctr_t).decl, call_span
        )
        if dm.arenas.decls.is_valid_id(tr_d_t):
            if not dm.arenas.decls.has_signature(
                tr_d_t
            ) and not dm.active_decls.contains(tr_d_t):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, tr_d_t, call_span)
                except:
                    pass
            if dm.arenas.std_symbols.has_trait_bit(
                tr_d_t, StdSymbols.TRAIT_BIT_DEFAULTABLE
            ):
                return True
        var anc_t = dm.arenas.traits.snapshot_canonical_ancestors(ctr_t)
        for ai_t in range(len(anc_t)):
            var atr_t = anc_t[ai_t]
            if not atr_t.is_valid() or Int(atr_t.raw) >= Int(
                dm.arenas.traits.count()
            ):
                continue
            var atr_dt = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, dm.arenas.traits.get(atr_t).decl, call_span
            )
            if dm.arenas.std_symbols.has_trait_bit(
                atr_dt, StdSymbols.TRAIT_BIT_DEFAULTABLE
            ):
                return True

    var cur_tp_t = pre_align_param(os.self_result_type, dm.arenas.types)
    var cur_al_d = DeclId.INVALID
    if cur_tp_t.is_valid() and Int(cur_tp_t.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(cur_tp_t).kind:
            case .type_projection(_, md_al, pe_al):
                var md_al_v = md_al
                var pe_al_v = pe_al
                cur_al_d = unwrap_import_decl_fast(dm, md_al_v)
                if not dm.arenas.decls.is_valid_id(cur_al_d):
                    if _check_select_pe_zero_init(
                        pe_al_v, solver, dm, diag, call_span
                    ):
                        return True
            case .struct_type(sd_al, _):
                var u_sd_al = unwrap_import_decl_fast(dm, sd_al)
                if (
                    dm.arenas.decls.is_valid_id(u_sd_al)
                    and dm.arenas.decls.get_entry(u_sd_al).kind
                    == DeclKind.alias_decl
                ):
                    cur_al_d = u_sd_al
            case _:
                pass
    return _check_cond_alias_ast_zero_init(
        cur_al_d, solver, dm, diag, call_span
    )


@inline(.never)
def _emit_overload_failure_diag(
    mut os: OverloadSet,
    evals: List[CandidateEval],
    best_idxs: List[UInt32],
    has_inc: Bool,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    err_metrics: OverloadFitnessMetrics,
    is_speculative: Bool,
    solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> OverloadResolutionResult:
    """Emits overload resolution failure diagnostics (ambiguous, Rule E4 where,
    implicit-convert-disallowed, trait-not-implemented, type-mismatch, no-matching-overload).
    """
    if len(best_idxs) >= 2:
        var name = String(dm.arenas.interner.resolve_ref(os.base_name_sym))
        if name == "":
            name = String("<callable>")
        var msg = (
            "ambiguous call to '"
            + name
            + "': lacking evidence to select candidate" if has_inc else "ambiguous call to '"
            + name
            + "': multiple matching overloads"
        )
        var did = DiagId.INVALID
        if not is_speculative:
            did = diag.emit("ambiguous-overload", call_span, msg)
            for bi in range(len(best_idxs)):
                var cdecl = evals[Int(best_idxs[bi])].decl
                if dm.arenas.decls.is_valid_id(cdecl):
                    var cspan = dm.arenas.decls.get_entry(cdecl).span
                    diag.add_note(
                        did,
                        cspan if cspan.file.is_valid() else call_span,
                        "candidate function here",
                    )
        return _poisoned_ov_res(
            os,
            dm,
            did,
            err_metrics,
            is_ambiguous=True,
            has_inconclusive=has_inc,
        )

    # Zero viable candidates: check Rule E4 (`unsatisfied-where`) first!
    if len(evals) >= 1:
        var all_where_only = True
        var where_only_count = 0
        var all_where_inconclusive = True
        var first_failed_cid = ConstraintId.INVALID
        for ei in range(len(evals)):
            if not evals[ei].failed_where_only:
                all_where_only = False
                continue
            where_only_count += 1
            if evals[ei].failure_reason != "where constraint inconclusive":
                all_where_inconclusive = False
            if (
                not first_failed_cid.is_valid()
                and evals[ei].failed_constraint.is_valid()
            ):
                first_failed_cid = evals[ei].failed_constraint
        if all_where_only or where_only_count == 1:
            var name = String(dm.arenas.interner.resolve_ref(os.base_name_sym))
            if name == "":
                name = String("<callable>")
            var custom_msg: Optional[String] = None
            var note_loc = FileSpan.INVALID
            if dm.arenas.constraints.is_valid_id(first_failed_cid):
                var cnode = dm.arenas.constraints.get(first_failed_cid)
                note_loc = cnode.loc
                if cnode.else_message_sym != 0:
                    custom_msg = String(
                        dm.arenas.interner.resolve_ref(cnode.else_message_sym)
                    )
            var prop_summary = _format_constraint_summary_for_diag(
                dm, first_failed_cid
            )
            var base_msg = String(
                "invalid call to '",
                name,
                "': lacking evidence to prove correctness",
            ) if all_where_inconclusive else (
                String(
                    "invalid call to '",
                    name,
                    "': violated constraint '",
                    prop_summary,
                    "'",
                ) if prop_summary
                != "" else String(
                    "invalid call to '", name, "': violated constraint"
                )
            )
            if case .some(cm) = custom_msg:
                base_msg = String(base_msg, ": ", cm)
            var did = DiagId.INVALID
            if not is_speculative:
                did = diag.emit(
                    "where-inconclusive" if all_where_inconclusive else (
                        "where-violated" if os.syntax
                        == CallSyntax.subscript_call else "unsatisfied-where"
                    ),
                    call_span,
                    base_msg,
                    DiagnosticSeverity.error,
                    custom_msg,
                )
                if note_loc.file.is_valid():
                    diag.add_note(
                        did,
                        note_loc,
                        "constraint declared here could not be proven" if all_where_inconclusive else "constraint declared here evaluated to False",
                    )
            return _poisoned_ov_res(os, dm, did, err_metrics)

    var did = DiagId.INVALID
    if not is_speculative:
        if os.syntax == CallSyntax.implicit_convert:
            var src_tname = String("<src>")
            if len(runtime_arg_operands) > 0:
                if case .cvalue_idx(cvi) = runtime_arg_operands[0].value:
                    if Int(cvi) < len(solver.m4.cvalues):
                        src_tname = _type_name_for_diag(
                            dm.arenas.types,
                            dm.arenas.decls,
                            dm.arenas.traits,
                            dm.arenas.interner,
                            solver.m4.cvalues[Int(cvi)].type_id,
                        )
            var dst_tname = _type_name_for_diag(
                dm.arenas.types,
                dm.arenas.decls,
                dm.arenas.traits,
                dm.arenas.interner,
                os.self_result_type,
            )
            did = diag.emit(
                "implicit-convert-disallowed",
                call_span,
                String(
                    "cannot implicitly convert '",
                    src_tname,
                    "' to '",
                    dst_tname,
                    "': add an explicit cast",
                ),
            )
        else:
            var name = String(dm.arenas.interner.resolve_ref(os.base_name_sym))
            if name == "":
                name = String("<callable>")
            var all_pos_after_ell = len(evals) >= 1
            var compat_count = 0
            var trait_count = 0
            var first_trait_idx = -1
            var tm_count = 0
            var first_tm_idx = -1
            for ei in range(len(evals)):
                if (
                    evals[ei].failure_reason
                    != "parameter after '...' must be passed by keyword"
                ):
                    all_pos_after_ell = False
                if evals[ei].fail_kind != CandidateFailKind.arity_or_kw:
                    compat_count += 1
                    if evals[ei].fail_kind == CandidateFailKind.trait_bound:
                        trait_count += 1
                        if first_trait_idx < 0:
                            first_trait_idx = ei
                    elif (
                        evals[ei].fail_kind
                        == CandidateFailKind.arg_type_mismatch
                    ):
                        tm_count += 1
                        if first_tm_idx < 0:
                            first_tm_idx = ei
            if all_pos_after_ell:
                did = diag.emit(
                    "param-pos-after-ellipsis",
                    call_span,
                    String(
                        "invalid call to '",
                        name,
                        "': parameter after '...' must be passed by keyword",
                    ),
                )
            elif (
                len(evals) == 1
                and evals[0].fail_kind == CandidateFailKind.trait_bound
            ) or (compat_count >= 1 and trait_count == compat_count):
                var tr_msg = evals[first_trait_idx].failure_reason
                if tr_msg == "":
                    tr_msg = String(
                        "argument type does not conform to required trait"
                    )
                did = diag.emit(
                    "trait-not-implemented",
                    call_span,
                    String("invalid call to '", name, "': ", tr_msg),
                )
            elif compat_count == 1 and tm_count == 1:
                var tm_msg = evals[first_tm_idx].failure_reason
                if tm_msg == "":
                    tm_msg = String("argument type mismatch")
                did = diag.emit(
                    "type-mismatch",
                    call_span,
                    String("invalid call to '", name, "': ", tm_msg),
                )
            else:
                did = diag.emit(
                    "no-matching-overload",
                    call_span,
                    String("no matching function in call to '", name, "'"),
                )
            for ei in range(len(evals)):
                var cdecl = evals[ei].decl
                if dm.arenas.decls.is_valid_id(cdecl):
                    var cspan = dm.arenas.decls.get_entry(cdecl).span
                    diag.add_note(
                        did,
                        cspan if cspan.file.is_valid() else call_span,
                        String(
                            "candidate not viable: ", evals[ei].failure_reason
                        ),
                    )
    return _poisoned_ov_res(os, dm, did, err_metrics)
