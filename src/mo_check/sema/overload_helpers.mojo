"""Phase 3 Overload call-argument canonicalization, implicit-conversion predicates, constructor self resolution, and slot-initialization helpers."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from std.memory import Pointer
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import (
    EvalBudget,
    EvalContext,
    EvalOutcomeKind,
    WhereAssumptionSet,
    unify_origins,
)
from mo_check.eval.target_env import DefinesTable
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    eval_comptime_ast_expr,
    normalize_mojo_source_default_string_pe,
    resolve_mojo_source_alias_refs_in_pe,
    resolve_mojo_source_struct_type_projection,
)
from mo_check.eval.comptime_core import _get_host_target_descriptor
from mo_check.eval.comptime_source_alias import (
    eval_struct_param_slot_or_pe_for_comptime,
)
from mo_check.syntax.ast import (
    AstArgConvention,
    AstArgUnpackStyle,
    AstCallArg,
    AstUnaryOp,
)
from mo_check.eval.stage1_fold import (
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
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    OriginId,
    ParamExprId,
    SliceSpan,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
)
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import (
    ConstraintArena,
    TraitRefArena,
)
from mo_check.ir.transform import (
    IrRewriteHook,
    extract_origin_from_param_expr_with_types,
    extract_type_from_param_expr,
    run_ir_transform_type,
    subst_decl_refs_in_pe,
    subst_decl_refs_in_type,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.param_helpers import (
    subst_trait_self_type,
    _extract_concrete_origin_id,
    _extract_or_intern_origin_id_for_align,
    _is_empty_untracked_origin,
    _is_origin_param_ref_pe,
    _is_static_or_comptime_origin,
    _pe_matches_origin_param_ref,
    extract_dtype_from_pe,
    is_origin_struct_type,
    subst_struct_member_alias_refs_in_type,
)
from mo_check.sema.param_inf import (
    ParamInfResult,
    ParamInfSlot,
    ParamMatcherEnv,
    ParamSlotState,
    PogAssignmentResult,
    _compare_scalar_pes,
    _extract_operand_pval_and_type,
    _fn_metadata_or_default,
    _propagate_body_equalities,
    _resolve_deferred_explicit_slots_with_solver,
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    assign_operands_to_pogs,
    extract_bool_from_pe,
    extract_origin_id_from_pval,
    extract_origin_mut_from_pe,
    extract_origin_mut_from_type,
    extract_type_from_pe,
    has_free_param_ref_in_type,
    has_symbolic_or_hole_in_pspan,
    infer_struct_leading_origin_mut_pe,
    is_mutable_lvalue_cvalue,
    is_parametric_tuple_type,
    is_std_none_or_none_struct_type,
    is_symbolic_or_hole_pe_for_struct,
    normalize_variadic_struct_pspan_for_decl,
    pre_align_param,
    resolve_type_projection_sema,
    resolve_witness_or_apply_type_pe,
    run_param_inf_staged,
    safe_intern_pvalue,
    struct_param_specs_snap,
    subst_mojoc_base_type_params,
    unwrap_import_decl_fast,
    unwrap_upcast_downcast_pe,
)
from mo_check.sema.solver_ctx import (
    ArgUnpackStyle,
    CValue,
    CallOperand,
    OverloadSet,
    SolverContext,
    ValueCategory,
    _is_never_type_dm,
    unify_types,
)
from mo_check.sema.traits import check_trait_conformance_sema
from .overload_bounds import (
    ArgConvStep,
    CandidateEval,
    OverloadFitnessMetrics,
    OverloadResolutionResult,
    _align_struct_args_for_subst_ov,
    _build_subst_maps_for_struct_and_fn,
    _check_runtime_arg_convention,
    _extract_struct_type_and_params,
    _is_symbolic_type_for_bound_cached,
    _is_type_kind_spec_ov,
    _is_type_pe_ov,
    _normalize_variadic_struct_type_ov,
    _ov_extract_origin_mut_pe,
    _ov_is_floating_dtype,
    _ov_unwrap_dtype_pe,
    _ov_unwrap_int_pe,
    _substitute_type_with_struct_and_fn,
    _unwrap_pe_for_bound,
)


def _subst_slots_with_decls_and_bound(
    tid: TypeId,
    struct_decl: DeclId,
    s_slots: List[ParamInfSlot],
    s_env: ParamMatcherEnv,
    fn_decl: DeclId,
    fn_slots: List[ParamInfSlot],
    fn_env: ParamMatcherEnv,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    """Rewrites De Bruijn `d=1` (struct) and `d=0` (fn) params into bound values or `ParamDeclRef`s
    for unified constructor `ParamMatcher` slot binding (`Box(1)`).
    """
    var st_pd_set = Set[DeclId]()
    if dm.arenas.decls.is_valid_id(
        struct_decl
    ) and dm.arenas.decls.has_signature(struct_decl):
        var spdv_s = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(struct_decl).param_decls
        )
        for spdi in range(len(spdv_s)):
            st_pd_set.add(spdv_s[spdi])
    var fn_pd_set = Set[DeclId]()
    if dm.arenas.decls.is_valid_id(fn_decl) and dm.arenas.decls.has_signature(
        fn_decl
    ):
        var fpdv_s = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(fn_decl).param_decls
        )
        for fpdi in range(len(fpdv_s)):
            fn_pd_set.add(fpdv_s[fpdi])

    var st_bindings = List[ParamExprId](capacity=len(s_slots))
    var s_decl_map = Dict[DeclId, ParamExprId]()
    for j in range(len(s_slots)):
        if case .some(bv) = s_slots[j].value:
            var pe = _pvalue_to_param_expr(dm.arenas.param_exprs, bv)
            st_bindings.append(pe)
            if case .some(pd) = s_env.implicit_param_decls.find(UInt32(j)):
                if pd not in st_pd_set:
                    s_decl_map[pd] = pe
        elif case .some(slot_pe) = s_env.slot_param_exprs.find(UInt32(j)):
            st_bindings.append(slot_pe)
        else:
            st_bindings.append(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_index_ref(
                        0, UInt16(j), s_slots[j].spec.base.type_id
                    )
                )
            )

    var fn_bindings = List[ParamExprId](capacity=len(fn_slots))
    var f_decl_map = Dict[DeclId, ParamExprId]()
    for i in range(len(fn_slots)):
        if case .some(bv) = fn_slots[i].value:
            var pe = _pvalue_to_param_expr(dm.arenas.param_exprs, bv)
            fn_bindings.append(pe)
            if case .some(pd) = fn_env.implicit_param_decls.find(UInt32(i)):
                if pd not in fn_pd_set:
                    f_decl_map[pd] = pe
        else:
            var has_decl_ref = False
            if case .some(slot_pe) = fn_env.slot_param_exprs.find(UInt32(i)):
                if slot_pe.is_valid() and Int(slot_pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .param_decl_ref(_, _) = dm.arenas.param_exprs.nodes[
                        Int(slot_pe.raw)
                    ]:
                        fn_bindings.append(slot_pe)
                        has_decl_ref = True
            if not has_decl_ref:
                fn_bindings.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_index_ref(
                            0,
                            UInt16(len(s_slots) + i),
                            fn_slots[i].spec.base.type_id,
                        )
                    )
                )

    var st_pspan = dm.arenas.types.intern_param_slice(ImmSpan(st_bindings))
    var eff_self_sub = TypeId.INVALID
    if dm.arenas.decls.is_valid_id(struct_decl) and not st_pspan.is_empty():
        eff_self_sub = dm.arenas.types.intern(
            TypeKind.struct_type(struct_decl, st_pspan)
        )
    var out = _substitute_type_with_struct_and_fn(
        tid,
        eff_self_sub,
        struct_decl,
        st_pspan,
        fn_decl,
        fn_bindings,
        dm,
        diag,
        use_site,
        fn_scope_resolved=True,
    )
    if len(s_decl_map) > 0:
        out = subst_decl_refs_in_type(
            out,
            s_decl_map,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            fold_ops=True,
            unwrap_upcast=False,
        )
    if len(f_decl_map) > 0:
        out = subst_decl_refs_in_type(
            out,
            f_decl_map,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            fold_ops=True,
            unwrap_upcast=False,
        )
    return out


def _ov_extract_single_overload_tid(
    op: CallOperand,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> TypeId:
    if case .uvalue(.overload_set(osi)) = op.value:
        if Int(osi) < len(solver.m4.overload_sets):
            var a_os = solver.m4.overload_sets[Int(osi)].copy()
            var dv = a_os.fn_decls.view(ImmSpan(solver.m4.decl_pool))
            if len(dv) == 1:
                var fd = dv[0]
                var ihops = 0
                while (
                    ihops < 16
                    and dm.arenas.decls.is_valid_id(fd)
                    and dm.arenas.decls.get_entry(fd).kind
                    == DeclKind.import_decl
                ):
                    if case .some(ntd) = dm.import_resolved_target.get(fd):
                        fd = ntd
                    else:
                        break
                    ihops += 1
                if dm.arenas.decls.is_valid_id(fd):
                    if not dm.arenas.decls.has_signature(fd):
                        try:
                            _ = solver.materialize_decl_sig(
                                dm, diag, fd, call_span
                            )
                        except:
                            pass
                    if dm.arenas.decls.has_signature(fd):
                        return dm.arenas.decls.get_signature(fd).type_id
    return TypeId.INVALID


@always_inline
def _ov_extract_bool_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> Optional[Bool]:
    return extract_bool_from_pe(dm, pe)


def _ov_extract_span_origin_pe(
    dm: DeclMaterializer,
    sd_u: DeclId,
    pv: ImmSpan[ParamExprId, _],
) -> ParamExprId:
    """Extracts the `origin` parameter expression from a `std.Span` /
    `std.Pointer` / `std.UnsafePointer` parameter list, skipping `.mojoc`
    compiler-injected `infer_only` `._mlir_*` specs when `pv` is short."""
    var sm_pv = struct_param_specs_snap(dm, sd_u)
    if len(sm_pv) == 0 or len(pv) == 0:
        return ParamExprId.INVALID
    if len(pv) == len(sm_pv):
        var non_mlir_idx = -1
        var mlir_idx = -1
        var k = 0
        while k < len(sm_pv):
            var pt = pre_align_param(sm_pv[k].type_id, dm.arenas.types)
            if pt.is_valid() and Int(pt.raw) < Int(dm.arenas.types.count()):
                var is_orig: Bool
                match dm.arenas.types.get(pt).kind:
                    case .origin_type(_) | .origin_set_type():
                        is_orig = True
                    case _:
                        is_orig = is_origin_struct_type(dm, pt)
                if is_orig:
                    var is_mlir_inf = sm_pv[
                        k
                    ].passing == PassingKind.infer_only and "._mlir_" in dm.arenas.interner.resolve_ref(
                        sm_pv[k].name_sym
                    )
                    if is_mlir_inf:
                        if mlir_idx < 0:
                            mlir_idx = k
                    else:
                        non_mlir_idx = k
                        break
            k += 1
        if non_mlir_idx >= 0:
            var cand = unwrap_upcast_downcast_pe(dm, pv[non_mlir_idx])
            if cand.is_valid() and Int(cand.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                    Int(cand.raw)
                ]:
                    if mlir_idx >= 0:
                        var mlir_cand = unwrap_upcast_downcast_pe(
                            dm, pv[mlir_idx]
                        )
                        var mlir_oid = _extract_concrete_origin_id(
                            dm, mlir_cand
                        )
                        if (
                            mlir_oid.is_valid()
                            and not _is_empty_untracked_origin(
                                dm.arenas.origins, mlir_oid
                            )
                        ):
                            return mlir_cand
            return cand
        if mlir_idx >= 0:
            return unwrap_upcast_downcast_pe(dm, pv[mlir_idx])
        return ParamExprId.INVALID
    var vis_specs = List[Int](capacity=len(sm_pv))
    for si in range(len(sm_pv)):
        if sm_pv[
            si
        ].passing == PassingKind.infer_only and "._mlir_" in dm.arenas.interner.resolve_ref(
            sm_pv[si].name_sym
        ):
            continue
        vis_specs.append(si)
    if len(vis_specs) == 0:
        return ParamExprId.INVALID
    var orig_vis_idx = -1
    var vi = 0
    while vi < len(vis_specs):
        var sp_v = sm_pv[vis_specs[vi]]
        var pt = pre_align_param(sp_v.type_id, dm.arenas.types)
        if pt.is_valid() and Int(pt.raw) < Int(dm.arenas.types.count()):
            var is_orig: Bool
            match dm.arenas.types.get(pt).kind:
                case .origin_type(_) | .origin_set_type():
                    is_orig = True
                case _:
                    is_orig = is_origin_struct_type(dm, pt)
            if is_orig:
                orig_vis_idx = vi
                break
        vi += 1
    if orig_vis_idx >= 0:
        var lead_sp = sm_pv[vis_specs[0]]
        var has_lead_mut = (
            lead_sp.passing == PassingKind.infer_only
            and "mut" in dm.arenas.interner.resolve_ref(lead_sp.name_sym)
        )
        var pv0_is_mut = False
        if has_lead_mut:
            if len(pv) == len(vis_specs):
                pv0_is_mut = True
            else:
                var pv0_u = unwrap_upcast_downcast_pe(dm, pv[0])
                if extract_bool_from_pe(dm, pv0_u):
                    pv0_is_mut = True
                elif pv0_u.is_valid() and Int(pv0_u.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .param_decl_ref(_, pt0) = (
                        dm.arenas.param_exprs.nodes[Int(pv0_u.raw)]
                    ):
                        var pt0c = pre_align_param(pt0, dm.arenas.types)
                        if pt0c.is_valid() and Int(pt0c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .mlir_int_type(1, _) = dm.arenas.types.get(
                                pt0c
                            ).kind:
                                pv0_is_mut = True
                            elif dm.arenas.types.is_std_bool_type(pt0c):
                                pv0_is_mut = True
        var eff_idx = (
            orig_vis_idx if (not has_lead_mut or pv0_is_mut) else orig_vis_idx
            - 1
        )
        if eff_idx >= 0 and eff_idx < len(pv):
            return unwrap_upcast_downcast_pe(dm, pv[eff_idx])
    return ParamExprId.INVALID


def _ov_decl_encloses_or_eq(
    dm: DeclMaterializer, anc: DeclId, desc: DeclId
) -> Bool:
    if not dm.arenas.decls.is_valid_id(anc) or not dm.arenas.decls.is_valid_id(
        desc
    ):
        return False
    var walk = unwrap_import_decl_fast(dm, desc)
    var target = unwrap_import_decl_fast(dm, anc)
    for _ in range(32):
        if not dm.arenas.decls.is_valid_id(walk):
            break
        if walk == target:
            return True
        walk = unwrap_import_decl_fast(
            dm, dm.arenas.decls.get_entry(walk).parent_decl
        )
    return False


def _ov_origin_param_decls_rigid_mismatch(
    dm: DeclMaterializer, sd_o: DeclId, dd_o: DeclId
) -> Bool:
    """True when `sd_o` and `dd_o` are distinct rigid in-scope origin params
    (same or nested scope), excluding unsubstituted callee params from an
    unrelated `fn_decl`."""
    var s_u = unwrap_import_decl_fast(dm, sd_o)
    var d_u = unwrap_import_decl_fast(dm, dd_o)
    if s_u == d_u:
        return False
    if dm.arenas.decls.is_valid_id(s_u) and dm.arenas.decls.is_valid_id(d_u):
        var d_par = unwrap_import_decl_fast(
            dm, dm.arenas.decls.get_entry(d_u).parent_decl
        )
        var s_par = unwrap_import_decl_fast(
            dm, dm.arenas.decls.get_entry(s_u).parent_decl
        )
        if (
            dm.arenas.decls.is_valid_id(d_par)
            and dm.arenas.decls.get_entry(d_par).kind == DeclKind.fn_decl
            and dm.arenas.decls.is_valid_id(s_par)
            and not _ov_decl_encloses_or_eq(dm, d_par, s_par)
            and not _ov_decl_encloses_or_eq(dm, s_par, d_par)
        ):
            return False
    return True


def _ov_is_imm_to_mut_span_or_ptr(
    sc: TypeId,
    dc: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
) -> Bool:
    if (
        not sc.is_valid()
        or not dc.is_valid()
        or Int(sc.raw) >= Int(dm.arenas.types.count())
        or Int(dc.raw) >= Int(dm.arenas.types.count())
    ):
        return False
    if case .struct_type(ssd, sps) = dm.arenas.types.get(sc).kind:
        var ssd_c = ssd
        var sps_c = sps
        if case .struct_type(dsd, dps) = dm.arenas.types.get(dc).kind:
            var dsd_c = dsd
            var dps_c = dps
            var ssd_u = unwrap_import_decl_fast(dm, ssd_c)
            var dsd_u = unwrap_import_decl_fast(dm, dsd_c)
            if ssd_u != dsd_u:
                return False
            var sk = dm.arenas.std_symbols.kind_of_decl(ssd_u)
            if (
                sk != StdSymbolKind.span
                and sk != StdSymbolKind.pointer
                and sk != StdSymbolKind.unsafe_pointer
            ):
                return False
            var dpv_v = dm.arenas.types.param_slice_view(dps_c)
            var spv_v = dm.arenas.types.param_slice_view(sps_c)
            var dpv = List[ParamExprId](capacity=len(dpv_v))
            for di_s in range(len(dpv_v)):
                dpv.append(dpv_v[di_s])
            var spv = List[ParamExprId](capacity=len(spv_v))
            for si_s in range(len(spv_v)):
                spv.append(spv_v[si_s])
            var dst_mut_opt = Optional[Bool](None)
            for di in range(len(dpv)):
                if case .some(db) = _ov_extract_bool_pe(dm, dpv[di]):
                    dst_mut_opt = db
                    break
            if not dst_mut_opt:
                var dfound_imm = False
                var dfound_mut = False
                for di in range(len(dpv)):
                    if case .some(dm_mut) = _ov_extract_origin_mut_pe(
                        dm, dpv[di]
                    ):
                        if dm_mut:
                            dfound_mut = True
                        else:
                            dfound_imm = True
                if dfound_mut and not dfound_imm:
                    dst_mut_opt = True
                elif dfound_imm and not dfound_mut:
                    dst_mut_opt = False
            var dst_req_mut = Bool(dst_mut_opt) and dst_mut_opt.value()
            var src_mut_opt = Optional[Bool](None)
            for si in range(len(spv)):
                if case .some(sb) = _ov_extract_bool_pe(dm, spv[si]):
                    src_mut_opt = sb
                    break
            if not src_mut_opt:
                var found_imm = False
                var found_mut = False
                for si in range(len(spv)):
                    if case .some(sm_mut) = _ov_extract_origin_mut_pe(
                        dm, spv[si]
                    ):
                        if sm_mut:
                            found_mut = True
                        else:
                            found_imm = True
                if found_mut and not found_imm:
                    src_mut_opt = True
                elif found_imm and not found_mut:
                    src_mut_opt = False
            if dst_req_mut:
                if Bool(src_mut_opt) and not src_mut_opt.value():
                    return True
            # Reject incompatible origin conversion on Span/Pointer/UnsafePointer
            # (e.g., wildcard `_` -> `o1`, `o1` -> wildcard `untracked_origin`,
            # or distinct `o2` -> `o1`), while preserving `MutSpan[T, o1]` ->
            # `Span[T, o1]`, `Span[T, o1]` -> `Span[T, ImmutAnyOrigin]`, and
            # `MutSpan[T, o1/_]` -> `MutSpan[T, MutAnyOrigin]`.
            var src_ope = _ov_extract_span_origin_pe(dm, ssd_u, ImmSpan(spv))
            var dst_ope = _ov_extract_span_origin_pe(dm, dsd_u, ImmSpan(dpv))
            if (
                src_ope.is_valid()
                and dst_ope.is_valid()
                and src_ope != dst_ope
                and Int(src_ope.raw) < len(dm.arenas.param_exprs.nodes)
                and Int(dst_ope.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                var src_is_ell = False
                if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                    Int(src_ope.raw)
                ]:
                    src_is_ell = True
                var dst_is_ell = False
                if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                    Int(dst_ope.raw)
                ]:
                    dst_is_ell = True
                if dst_is_ell:
                    return False
                var src_oid = _extract_or_intern_origin_id_for_align(
                    dm, src_ope
                )
                var dst_oid = _extract_or_intern_origin_id_for_align(
                    dm, dst_ope
                )
                var src_is_any = False
                if src_oid.is_valid() and Int(src_oid.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    var s_oc_a = dm.arenas.origins.strip_mut_cast(src_oid)
                    if case .any_origin(_) = dm.arenas.origins.get(s_oc_a):
                        src_is_any = True
                if not src_is_any:
                    var s_ope_u = unwrap_upcast_downcast_pe(dm, src_ope)
                    if s_ope_u.is_valid() and Int(s_ope_u.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .param_decl_ref(spd_a, _) = (
                            dm.arenas.param_exprs.nodes[Int(s_ope_u.raw)]
                        ):
                            var spdu = unwrap_import_decl_fast(dm, spd_a)
                            var s_ak = dm.arenas.std_symbols.kind_of_decl(spdu)
                            if (
                                s_ak == StdSymbolKind.imm_any_origin
                                or s_ak == StdSymbolKind.mut_any_origin
                            ):
                                src_is_any = True
                var dst_is_any = False
                var dst_is_union = False
                var dst_is_untracked = False
                var d_any_mut_opt = Optional[Bool](None)
                if dst_oid.is_valid() and Int(dst_oid.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    var d_oc = dm.arenas.origins.strip_mut_cast(dst_oid)
                    match dm.arenas.origins.get(d_oc):
                        case .any_origin(_):
                            dst_is_any = True
                            var d_any_om = dm.arenas.origins.mutability_of(
                                dst_oid
                            )
                            if d_any_om == OriginMutability.mut():
                                d_any_mut_opt = True
                            elif d_any_om == OriginMutability.imm():
                                d_any_mut_opt = False
                            elif case .parametric(dmpe) = d_any_om:
                                d_any_mut_opt = extract_bool_from_pe(dm, dmpe)
                        case .origin_union(u_sp, _):
                            if u_sp.is_empty():
                                dst_is_untracked = True
                            else:
                                dst_is_union = True
                        case .untracked_origin(_):
                            dst_is_untracked = True
                        case _:
                            pass
                if not dst_is_any:
                    var d_ope_u = unwrap_upcast_downcast_pe(dm, dst_ope)
                    if d_ope_u.is_valid() and Int(d_ope_u.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(d_ope_u.raw)]:
                            case .param_decl_ref(dpd_a, _):
                                var dpdu = unwrap_import_decl_fast(dm, dpd_a)
                                var d_ak = dm.arenas.std_symbols.kind_of_decl(
                                    dpdu
                                )
                                if d_ak == StdSymbolKind.imm_any_origin:
                                    dst_is_any = True
                                    d_any_mut_opt = False
                                elif d_ak == StdSymbolKind.mut_any_origin:
                                    dst_is_any = True
                                    d_any_mut_opt = True
                            case .apply(acal_pe, _, _):
                                var acu = unwrap_upcast_downcast_pe(dm, acal_pe)
                                if acu.is_valid() and Int(acu.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .param_decl_ref(apd_a, _) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(acu.raw)
                                        ]
                                    ):
                                        var apdu = unwrap_import_decl_fast(
                                            dm, apd_a
                                        )
                                        if dm.arenas.std_symbols.is_kind(
                                            apdu, StdSymbolKind.any_origin
                                        ):
                                            dst_is_any = True
                            case _:
                                pass
                if dst_is_any:
                    if not d_any_mut_opt:
                        d_any_mut_opt = dst_mut_opt
                    if d_any_mut_opt:
                        if d_any_mut_opt.value():
                            return not (
                                Bool(src_mut_opt) and src_mut_opt.value()
                            )
                        if src_is_any:
                            return False
                        return not (
                            Bool(src_mut_opt) and not src_mut_opt.value()
                        )
                    return src_is_ell
                if dst_is_union:
                    if src_oid.is_valid() and dst_oid.is_valid():
                        var s_om_u = dm.arenas.origins.mutability_of(src_oid)
                        var d_om_u = dm.arenas.origins.mutability_of(dst_oid)
                        var s_is_mut_u = s_om_u == OriginMutability.mut()
                        var d_is_imm_u = d_om_u == OriginMutability.imm()
                        if s_is_mut_u and d_is_imm_u:
                            # `MutSpan[T, a]` -> `ImmSpan[T, origin_of(a, b)]`
                            # fails in Mojo 1.3.0 unless origins are identical.
                            var s_imm_u = dm.arenas.origins.intern_mut_cast(
                                src_oid, OriginMutability.imm()
                            )
                            if (
                                unify_origins(
                                    solver.eval_ctx,
                                    dm.arenas.origins,
                                    dm.arenas.param_exprs,
                                    s_imm_u,
                                    dst_oid,
                                )
                                == TriBool.yes
                            ):
                                return False
                            return True
                        if dm.arenas.origins.covers_readonly(dst_oid, src_oid):
                            return False
                        return True
                    return False
                if src_is_ell:
                    if dst_is_untracked:
                        return False
                    if dst_oid.is_valid() or _is_origin_param_ref_pe(
                        dm, dst_ope
                    ):
                        return True
                    return False
                if dst_is_untracked:
                    if src_oid.is_valid() and Int(src_oid.raw) < Int(
                        dm.arenas.origins.count()
                    ):
                        if _is_empty_untracked_origin(
                            dm.arenas.origins, src_oid
                        ):
                            return False
                        return True
                    if _is_origin_param_ref_pe(dm, src_ope):
                        return True
                    return False
                if (
                    sk == StdSymbolKind.span
                    or sk == StdSymbolKind.pointer
                    or sk == StdSymbolKind.unsafe_pointer
                ):
                    if solver.eval_ctx.assumptions.are_identical_under_assumptions(
                        src_ope, dst_ope
                    ):
                        return False
                    if src_oid.is_valid() and dst_oid.is_valid():
                        if (
                            unify_origins(
                                solver.eval_ctx,
                                dm.arenas.origins,
                                dm.arenas.param_exprs,
                                src_oid,
                                dst_oid,
                            )
                            == TriBool.yes
                        ):
                            return False
                        var s_om_ov = dm.arenas.origins.mutability_of(src_oid)
                        var s_can_narrow = s_om_ov == OriginMutability.mut()
                        if case .parametric(_) = s_om_ov:
                            s_can_narrow = True
                        if (
                            Int(src_oid.raw) < Int(dm.arenas.origins.count())
                            and Int(dst_oid.raw)
                            < Int(dm.arenas.origins.count())
                            and s_can_narrow
                            and dm.arenas.origins.mutability_of(dst_oid)
                            == OriginMutability.imm()
                        ):
                            var s_imm = dm.arenas.origins.intern_mut_cast(
                                src_oid, OriginMutability.imm()
                            )
                            if (
                                unify_origins(
                                    solver.eval_ctx,
                                    dm.arenas.origins,
                                    dm.arenas.param_exprs,
                                    s_imm,
                                    dst_oid,
                                )
                                == TriBool.yes
                            ):
                                return False
                        var d_om_cov = dm.arenas.origins.mutability_of(dst_oid)
                        if (
                            s_om_ov == d_om_cov
                            and dm.arenas.origins.covers_readonly(
                                dst_oid, src_oid
                            )
                        ):
                            return False
                        # #7918: reject wider-to-narrower origin conversion (e.g.
                        # `origin_of(a, b)` -> `a`, `origin_of(tup)` -> `origin_of(tup[0])`,
                        # `origin_of(x)` -> `ImmUntrackedOrigin`) when `dst_oid`
                        # does not cover `src_oid`.
                        var s_oc2 = dm.arenas.origins.strip_mut_cast(src_oid)
                        var d_oc2 = dm.arenas.origins.strip_mut_cast(dst_oid)
                        # Preserve `Span(xs)` (`xs["__interior__"]`) -> `Span[T, origin_of(xs)]`
                        # when `dst_oid` covers the interior's container without widening `imm -> mut`.
                        if case .interior_origin(s_ib, _, _) = (
                            dm.arenas.origins.get(s_oc2)
                        ):
                            if dm.arenas.origins.covers_readonly(
                                dst_oid, s_ib
                            ) and not (
                                d_om_cov == OriginMutability.mut()
                                and s_om_ov == OriginMutability.imm()
                            ):
                                return False
                        var s_is_param_or_var = False
                        var s_pd2 = DeclId.INVALID
                        var s_is_compound = False
                        match dm.arenas.origins.get(s_oc2):
                            case .param_decl_ref(sp2, _):
                                s_is_param_or_var = True
                                s_pd2 = sp2
                            case .param_index_ref(_, _, _):
                                s_is_param_or_var = True
                            case (
                                .origin_union(_, _)
                                | .origin_element(_, _, _)
                                | .origin_field(_, _, _, _)
                                | .interior_origin(_, _, _)
                                | .origin_subtree(_, _)
                            ):
                                s_is_compound = True
                            case _:
                                pass
                        var d_is_param_or_var = False
                        var d_pd2 = DeclId.INVALID
                        var d_is_compound = False
                        match dm.arenas.origins.get(d_oc2):
                            case .param_decl_ref(dp2, _):
                                d_is_param_or_var = True
                                d_pd2 = dp2
                            case .param_index_ref(_, _, _):
                                d_is_param_or_var = True
                            case (
                                .origin_union(_, _)
                                | .origin_element(_, _, _)
                                | .origin_field(_, _, _, _)
                                | .interior_origin(_, _, _)
                                | .origin_subtree(_, _)
                            ):
                                d_is_compound = True
                            case _:
                                pass
                        if (
                            (s_is_compound or d_is_compound)
                            and (
                                s_is_param_or_var
                                or s_is_compound
                                or d_is_param_or_var
                                or d_is_compound
                            )
                            and not dm.arenas.origins.covers_readonly(
                                dst_oid, src_oid
                            )
                        ):
                            return True
                        if s_is_param_or_var and d_is_param_or_var:
                            if s_pd2.is_valid() and d_pd2.is_valid():
                                if _ov_origin_param_decls_rigid_mismatch(
                                    dm, s_pd2, d_pd2
                                ):
                                    return True
                            else:
                                return True
                        if _is_static_or_comptime_origin(
                            dm.arenas.origins, dst_oid
                        ):
                            var d_om_st = dm.arenas.origins.mutability_of(
                                dst_oid
                            )
                            if (
                                s_om_ov == OriginMutability.imm()
                                and d_om_st == OriginMutability.imm()
                                and _is_empty_untracked_origin(
                                    dm.arenas.origins, src_oid
                                )
                            ):
                                return False
                            if not _is_static_or_comptime_origin(
                                dm.arenas.origins, src_oid
                            ):
                                return True
                    elif _is_origin_param_ref_pe(
                        dm, src_ope
                    ) and _is_origin_param_ref_pe(dm, dst_ope):
                        if case .param_decl_ref(
                            sd_o, _
                        ) = dm.arenas.param_exprs.nodes[Int(src_ope.raw)]:
                            if case .param_decl_ref(
                                dd_o, _
                            ) = dm.arenas.param_exprs.nodes[Int(dst_ope.raw)]:
                                if _ov_origin_param_decls_rigid_mismatch(
                                    dm, sd_o, dd_o
                                ):
                                    return True
                    elif src_oid.is_valid() and _is_origin_param_ref_pe(
                        dm, dst_ope
                    ):
                        var eff_s = src_oid
                        var s_om_ov2 = dm.arenas.origins.mutability_of(src_oid)
                        var s_can_narrow2 = s_om_ov2 == OriginMutability.mut()
                        if case .parametric(_) = s_om_ov2:
                            s_can_narrow2 = True
                        if (
                            not dst_req_mut
                            and Int(src_oid.raw)
                            < Int(dm.arenas.origins.count())
                            and s_can_narrow2
                        ):
                            eff_s = dm.arenas.origins.intern_mut_cast(
                                src_oid, OriginMutability.imm()
                            )
                        if not _pe_matches_origin_param_ref(dm, dst_ope, eff_s):
                            var s_oc3 = dm.arenas.origins.strip_mut_cast(
                                src_oid
                            )
                            var rigid_ok = True
                            if case .param_decl_ref(sp3, _) = (
                                dm.arenas.origins.get(s_oc3)
                            ):
                                if case .param_decl_ref(dp3, _) = (
                                    dm.arenas.param_exprs.nodes[
                                        Int(dst_ope.raw)
                                    ]
                                ):
                                    rigid_ok = (
                                        _ov_origin_param_decls_rigid_mismatch(
                                            dm, sp3, dp3
                                        )
                                    )
                            if rigid_ok:
                                return True
                    elif dst_oid.is_valid() and _is_origin_param_ref_pe(
                        dm, src_ope
                    ):
                        var m_ok = _pe_matches_origin_param_ref(
                            dm, src_ope, dst_oid
                        )
                        if not m_ok and not dst_req_mut:
                            var dst_as_mut = dm.arenas.origins.intern_mut_cast(
                                dst_oid, OriginMutability.mut()
                            )
                            m_ok = _pe_matches_origin_param_ref(
                                dm, src_ope, dst_as_mut
                            )
                        if not m_ok:
                            var d_oc4 = dm.arenas.origins.strip_mut_cast(
                                dst_oid
                            )
                            var rigid_ok4 = True
                            if case .param_decl_ref(dp4, _) = (
                                dm.arenas.origins.get(d_oc4)
                            ):
                                if case .param_decl_ref(sp4, _) = (
                                    dm.arenas.param_exprs.nodes[
                                        Int(src_ope.raw)
                                    ]
                                ):
                                    rigid_ok4 = (
                                        _ov_origin_param_decls_rigid_mismatch(
                                            dm, sp4, dp4
                                        )
                                    )
                            if rigid_ok4:
                                return True
    return False


def _ov_is_incompatible_typelist_trait_conv(
    sc: TypeId,
    dc: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> Bool:
    """Enforces `TypeList.__init__`'s `where is_refined_type(existing.Trait, Self.Trait)`:
    rejects converting `TypeList[Trait=A, ...]` to `TypeList[Trait=B, ...]` when trait `A`
    does NOT refine trait `B` (e.g. `AnyType` -> `Copyable`), while preserving valid
    narrowing/upcasting conversions (e.g. `Copyable` -> `AnyType`)."""
    var sc_c = pre_align_param(sc, dm.arenas.types)
    var dc_c = pre_align_param(dc, dm.arenas.types)
    if (
        not sc_c.is_valid()
        or not dc_c.is_valid()
        or Int(sc_c.raw) >= Int(dm.arenas.types.count())
        or Int(dc_c.raw) >= Int(dm.arenas.types.count())
    ):
        return False
    var sc_kind = dm.arenas.types.get(sc_c).kind
    var dc_kind = dm.arenas.types.get(dc_c).kind
    if case .struct_type(ssd_r, sps) = sc_kind:
        if case .struct_type(dsd_r, dps) = dc_kind:
            var ssd = unwrap_import_decl_fast(dm, ssd_r)
            var dsd = unwrap_import_decl_fast(dm, dsd_r)
            if ssd != dsd or not dm.arenas.std_symbols.is_kind(
                ssd, StdSymbolKind.type_list
            ):
                return False
            var al_src = _align_struct_args_for_subst_ov(ssd, sps, dm)
            var al_dst = _align_struct_args_for_subst_ov(dsd, dps, dm)
            if len(al_src) == 0 or len(al_dst) == 0:
                return False
            var s_tr_opt = _ov_extract_type_from_pe(dm, al_src[0])
            var d_tr_opt = _ov_extract_type_from_pe(dm, al_dst[0])
            if not s_tr_opt or not d_tr_opt:
                return False
            var s_tr = pre_align_param(s_tr_opt.value(), dm.arenas.types)
            var d_tr = pre_align_param(d_tr_opt.value(), dm.arenas.types)
            if (
                not s_tr.is_valid()
                or not d_tr.is_valid()
                or Int(s_tr.raw) >= Int(dm.arenas.types.count())
                or Int(d_tr.raw) >= Int(dm.arenas.types.count())
                or s_tr == d_tr
            ):
                return False
            var s_is_trait = False
            match dm.arenas.types.get(s_tr).kind:
                case .trait_type(_) | .trait_intersection(_):
                    s_is_trait = True
                case _:
                    pass
            var d_is_trait = False
            match dm.arenas.types.get(d_tr).kind:
                case .trait_type(_) | .trait_intersection(_):
                    d_is_trait = True
                case _:
                    pass
            if s_is_trait and d_is_trait:
                var qres = check_trait_conformance_sema(
                    dm, diag, solver.eval_ctx, s_tr, d_tr, use_site
                )
                if qres.verdict == TriBool.no:
                    return True
    return False


def _ov_extract_type_from_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> Optional[TypeId]:
    var t = extract_type_from_pe(dm, pe)
    if t.is_valid():
        return t
    return None


def _ov_is_concrete_comparable_type(dm: DeclMaterializer, tid: TypeId) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(tid).kind:
        case .type_type() | .param_index_type(_, _) | .param_decl_type(
            _
        ) | .error_type(_) | .mlir_deferred_type(_):
            return False
        case _:
            return True


def _pe_has_ellipsis_ov(
    dm: DeclMaterializer,
    pe: ParamExprId,
    depth: Int = 0,
) -> Bool:
    if (
        depth > 6
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return False
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.ellipsis_val()):
            return True
        case .apply(callee_a, args_sp, _):
            if _pe_has_ellipsis_ov(dm, callee_a, depth + 1):
                return True
            var av = dm.arenas.param_exprs.args_view(args_sp)
            for i in range(len(av)):
                if _pe_has_ellipsis_ov(dm, av[i], depth + 1):
                    return True
            return False
        case .struct_extract_named(base_s, _, _):
            return _pe_has_ellipsis_ov(dm, base_s, depth + 1)
        case .param_op(_, args_sp, _):
            var av = dm.arenas.param_exprs.args_view(args_sp)
            for i in range(len(av)):
                if _pe_has_ellipsis_ov(dm, av[i], depth + 1):
                    return True
            return False
        case .type_param(tv, _) | .value(.type_val(tv)) | .value(
            .singleton_val(tv)
        ):
            var tvc = pre_align_param(tv, dm.arenas.types)
            if tvc.is_valid() and Int(tvc.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(tvc).kind:
                    case .struct_type(_, s_psp):
                        var sv = dm.arenas.types.param_slice_view(s_psp)
                        for i in range(len(sv)):
                            if _pe_has_ellipsis_ov(dm, sv[i], depth + 1):
                                return True
                    case .type_projection(_, _, tp_pe):
                        if tp_pe.is_valid() and _pe_has_ellipsis_ov(
                            dm, tp_pe, depth + 1
                        ):
                            return True
                    case _:
                        pass
            return False
        case .upcast(in_u, _) | .downcast(in_u, _) | .unpacked(in_u) | .value(
            .symbolic_param_expr(in_u)
        ):
            return _pe_has_ellipsis_ov(dm, in_u, depth + 1)
        case _:
            return False


def _ov_aligned_struct_params_compatible(
    struct_decl: DeclId,
    out_pspan: SliceSpan,
    dst_pspan: SliceSpan,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int = 0,
) -> Bool:
    if out_pspan == dst_pspan:
        return True
    if depth > 12:
        return False
    var aligned_out = _align_struct_args_for_subst_ov(
        struct_decl, out_pspan, dm
    )
    var aligned_dst = _align_struct_args_for_subst_ov(
        struct_decl, dst_pspan, dm
    )
    for k in range(min(len(aligned_out), len(aligned_dst))):
        if not aligned_out[k].is_valid() or not aligned_dst[k].is_valid():
            if (
                k == 0
                and aligned_out[0].is_valid()
                and not aligned_dst[0].is_valid()
            ):
                if case .some(ob0) = extract_bool_from_pe(dm, aligned_out[0]):
                    if not ob0:
                        for j in range(len(aligned_dst)):
                            if aligned_dst[j].is_valid():
                                if case .some(dm_mut) = (
                                    extract_origin_mut_from_pe(
                                        dm, aligned_dst[j]
                                    )
                                ):
                                    if dm_mut:
                                        return False
            elif (
                k == 0
                and not aligned_out[0].is_valid()
                and aligned_dst[0].is_valid()
            ):
                if case .some(db0) = extract_bool_from_pe(dm, aligned_dst[0]):
                    for j in range(1, len(aligned_out)):
                        if aligned_out[j].is_valid():
                            if case .some(om_mut) = extract_origin_mut_from_pe(
                                dm, aligned_out[j]
                            ):
                                if om_mut != db0:
                                    return False
                                break
            continue
        var o_pe = unwrap_upcast_downcast_pe(dm, aligned_out[k])
        var d_pe = unwrap_upcast_downcast_pe(dm, aligned_dst[k])
        if o_pe == d_pe:
            continue
        if _pe_has_ellipsis_ov(dm, d_pe) or _pe_has_ellipsis_ov(dm, o_pe):
            continue
        var ot_raw = extract_type_from_pe(dm, o_pe)
        if not ot_raw.is_valid():
            ot_raw = resolve_witness_or_apply_type_pe(
                o_pe, solver, dm, diag, call_span
            )
        var dt_raw = extract_type_from_pe(dm, d_pe)
        if not dt_raw.is_valid():
            dt_raw = resolve_witness_or_apply_type_pe(
                d_pe, solver, dm, diag, call_span
            )
        if ot_raw.is_valid() and dt_raw.is_valid():
            var ot = pre_align_param(
                resolve_type_projection_sema(
                    ot_raw, solver, dm, diag, call_span
                ),
                dm.arenas.types,
            )
            var dt = pre_align_param(
                resolve_type_projection_sema(
                    dt_raw, solver, dm, diag, call_span
                ),
                dm.arenas.types,
            )
            if (
                ot != dt
                and _ov_is_concrete_comparable_type(dm, ot)
                and _ov_is_concrete_comparable_type(dm, dt)
            ):
                var t_tok = solver.begin_trial(diag)
                var u_ok = unify_types(
                    solver.m4,
                    solver.eval_ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    ot,
                    dt,
                )
                solver.rollback_trial(t_tok, diag)
                if not u_ok:
                    var nested_same_ok = False
                    var ot_k = dm.arenas.types.get(ot).kind
                    var dt_k = dm.arenas.types.get(dt).kind
                    if case .struct_type(osd_r, ops_n) = ot_k:
                        if case .struct_type(dsd_r, dps_n) = dt_k:
                            var osd = unwrap_import_decl_fast(dm, osd_r)
                            if (
                                osd == unwrap_import_decl_fast(dm, dsd_r)
                                and dm.arenas.decls.is_valid_id(osd)
                                and ops_n.count != dps_n.count
                            ):
                                nested_same_ok = (
                                    _ov_aligned_struct_params_compatible(
                                        osd,
                                        ops_n,
                                        dps_n,
                                        solver,
                                        dm,
                                        diag,
                                        call_span,
                                        depth + 1,
                                    )
                                )
                    if not nested_same_ok:
                        return False
            continue
        if case .some(ob) = extract_bool_from_pe(dm, o_pe):
            if case .some(db) = extract_bool_from_pe(dm, d_pe):
                if ob != db:
                    return False
                continue
        if case .some(sc_eq) = _compare_scalar_pes(
            dm, o_pe, d_pe, skip_bool=True
        ):
            if not sc_eq:
                return False
            continue
        # Constructor `out self` restricted to a concrete `DType`
        # (e.g. `out self: Int` / `out self: Float64`) does NOT match an arbitrary
        # symbolic target param (`Scalar[dtype]`, `Scalar[CarrierDType]`) unless
        # equality is proven by active comptime assumptions!
        if extract_dtype_from_pe(dm, o_pe).__bool__():
            if (
                solver.eval_ctx.assumptions.has_assumptions()
                and solver.eval_ctx.assumptions.are_identical_under_assumptions(
                    o_pe, d_pe
                )
            ):
                continue
            if d_pe.is_valid() and Int(d_pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(d_pe.raw)]:
                    case .param_decl_ref(_, _) | .param_index_ref(_, _, _):
                        return False
                    case _:
                        pass
        if case .some(om_mut) = extract_origin_mut_from_pe(dm, o_pe):
            if case .some(dm_mut) = extract_origin_mut_from_pe(dm, d_pe):
                if not om_mut and dm_mut:
                    return False
    return True


def _resolve_ctor_out_self_type(
    raw_ret_tid: TypeId,
    eff_self_tid: TypeId,
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    fn_decl: DeclId,
    resolved_fn_params: List[ParamExprId],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Optional[TypeId]:
    """Substitutes and evaluates a constructor's explicit `out self` return type
    (e.g. `Span.__init__`'s `out self: ImmSpan[other.T, ...]` or `Pointer.__init__`'s
    `out self: Pointer[other.T, ImmOrigin(...)]`) to a concrete `struct_type(struct_decl, out_pspan)`.
    """
    if not raw_ret_tid.is_valid() or not dm.arenas.decls.is_valid_id(
        struct_decl
    ):
        return None
    var out_tid = _substitute_type_with_struct_and_fn(
        raw_ret_tid,
        eff_self_tid,
        struct_decl,
        struct_pspan,
        fn_decl,
        resolved_fn_params,
        dm,
        diag,
        call_span,
        fn_scope_resolved=True,
    )
    out_tid = resolve_type_projection_sema(out_tid, solver, dm, diag, call_span)
    var out_c = pre_align_param(out_tid, dm.arenas.types)
    for _step in range(4):
        if not out_c.is_valid() or Int(out_c.raw) >= Int(
            dm.arenas.types.count()
        ):
            return None
        var out_k = dm.arenas.types.get(out_c).kind
        if case .ref_type(in_t, _, _) = out_k:
            out_c = pre_align_param(in_t, dm.arenas.types)
            continue
        if case .meta_type(in_t) = out_k:
            out_c = pre_align_param(in_t, dm.arenas.types)
            continue
        if case .type_projection(_, _, proj_pe) = out_k:
            if not proj_pe.is_valid():
                break
            var next_out = TypeId.INVALID
            var sv_steps = solver.eval_ctx.budget.steps_used
            var _sp_oh1 = diag.begin_spec_scope()
            var ev = eval_param_expr_with_inliner(
                proj_pe,
                solver.eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                solver.inliner,
                diag,
                call_span,
                emit_div_zero_error=False,
            )
            diag.end_spec_scope_rollback(_sp_oh1)
            solver.eval_ctx.budget.steps_used = sv_steps
            if ev.kind == EvalOutcomeKind.folded:
                if case .type_val(tv) = ev.value:
                    next_out = tv
                elif case .singleton_val(tv) = ev.value:
                    next_out = tv
            if not next_out.is_valid() and Int(proj_pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var pn = dm.arenas.param_exprs.nodes[Int(proj_pe.raw)]
                if case .type_param(tv_p, _) = pn:
                    next_out = tv_p
                elif case .apply(callee_pe, app_args, _) = pn:
                    var gd_raw = DeclId.INVALID
                    if callee_pe.is_valid() and Int(callee_pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        var cn = dm.arenas.param_exprs.nodes[Int(callee_pe.raw)]
                        if case .value(.generator_val(gd0, _)) = cn:
                            gd_raw = gd0
                        elif case .param_decl_ref(gd0, _) = cn:
                            gd_raw = gd0
                    var gd = unwrap_import_decl_fast(dm, gd_raw)
                    if dm.arenas.decls.is_valid_id(gd):
                        if not dm.arenas.decls.has_signature(gd):
                            try:
                                _ = solver.materialize_decl_sig(
                                    dm, diag, gd, call_span
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_signature(gd):
                            var gsig_t = pre_align_param(
                                dm.arenas.decls.get_signature(gd).type_id,
                                dm.arenas.types,
                            )
                            if gsig_t.is_valid() and Int(gsig_t.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .generator_type(
                                    _, gbody_t, _
                                ) = dm.arenas.types.get(gsig_t).kind:
                                    var g_args = (
                                        dm.arenas.param_exprs._snapshot_args(
                                            app_args
                                        )
                                    )
                                    var repl_g = IndexParameterReplacer.partial(
                                        ImmSpan(g_args)
                                    )
                                    var gb_in = gbody_t
                                    if gb_in.is_valid() and Int(
                                        gb_in.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .meta_type(m_in) = (
                                            dm.arenas.types.get(gb_in).kind
                                        ):
                                            gb_in = m_in
                                    var _sp_oh2 = diag.begin_spec_scope()
                                    next_out = repl_g.replace_type(
                                        gb_in,
                                        dm.arenas.param_exprs,
                                        dm.arenas.types,
                                        dm.arenas.origins,
                                        dm.arenas.traits,
                                        dm.arenas.constraints,
                                        diag,
                                        call_span,
                                    )
                                    diag.end_spec_scope_rollback(_sp_oh2)
            if next_out.is_valid() and next_out != out_c:
                out_c = pre_align_param(next_out, dm.arenas.types)
                continue
            break
        break
    if not out_c.is_valid() or Int(out_c.raw) >= Int(dm.arenas.types.count()):
        return None
    if case .struct_type(out_sd_raw, ops) = dm.arenas.types.get(out_c).kind:
        if (
            unwrap_import_decl_fast(dm, out_sd_raw) == struct_decl
            and not ops.is_empty()
        ):
            return out_c
    return None


def _check_ctor_out_self_matches_target(
    raw_ret_tid: TypeId,
    eff_self_tid: TypeId,
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    fn_decl: DeclId,
    resolved_fn_params: List[ParamExprId],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Bool:
    """Enforces that a constructor with a specialized `out self: Self[...]`
    (e.g. `Span.__init__(other: Span, out self: ImmSpan[other.T, ...])` or
    `Pointer.__init__(other: Pointer, out self: Pointer[other.T, ImmOrigin(...)])`)
    actually produces a type compatible with the requested destination `eff_self_tid`.
    """
    if (
        not raw_ret_tid.is_valid()
        or not eff_self_tid.is_valid()
        or not dm.arenas.decls.is_valid_id(struct_decl)
    ):
        return True
    var eff_c = pre_align_param(eff_self_tid, dm.arenas.types)
    if not eff_c.is_valid() or Int(eff_c.raw) >= Int(dm.arenas.types.count()):
        return True
    var dst_pspan: SliceSpan
    if case .struct_type(dst_sd_raw, dps) = dm.arenas.types.get(eff_c).kind:
        if unwrap_import_decl_fast(dm, dst_sd_raw) != struct_decl:
            return True
        if dps.is_empty():
            return True
        dst_pspan = dps
    else:
        return True
    var out_opt = _resolve_ctor_out_self_type(
        raw_ret_tid,
        eff_self_tid,
        struct_decl,
        struct_pspan,
        fn_decl,
        resolved_fn_params,
        solver,
        dm,
        diag,
        call_span,
    )
    if not out_opt:
        return True
    var out_c = out_opt.value()
    var out_pspan: SliceSpan
    if case .struct_type(_, ops) = dm.arenas.types.get(out_c).kind:
        out_pspan = ops
    else:
        return True
    return _ov_aligned_struct_params_compatible(
        struct_decl,
        out_pspan,
        dst_pspan,
        solver,
        dm,
        diag,
        call_span,
    )


def _eval_mojo_source_ctor_out_self_ast(
    eff_self_tid: TypeId,
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    fn_decl: DeclId,
    resolved_fn_params: List[ParamExprId],
    eff_args: List[M3FnParamSpec],
    a_assign: PogAssignmentResult,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Optional[TypeId]:
    """Evaluates a `mojo_source` constructor's explicit `out self: <expr>`
    annotation (e.g. `out self: type_of(other).Immut`) in a speculative Phase 4
    context with `Self`, struct/fn params, and matched runtime argument types
    bound."""
    if not dm.arenas.decls.is_valid_id(fn_decl):
        return None
    var fe = dm.arenas.decls.get_entry(fn_decl).copy()
    if fe.source_kind != DeclOriginSource.mojo_source:
        return None
    var ref_opt = dm.decl_ast_ref.find(fn_decl)
    if not ref_opt:
        return None
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return None
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return None
    var out_expr = ExprId.INVALID
    var sk = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
    if case .def_decl(ddi) = sk:
        var dd_args_sp = dm.files.asts[Int(ast_idx)].get_def_decl(ddi).sig.args
        var av = dm.files.asts[Int(ast_idx)].view_params(dd_args_sp)
        for i in range(len(av)):
            if (
                av[i].name_sym == StringInterner.SYM_SELF
                and av[i].convention == AstArgConvention.out
                and av[i].type_expr.is_valid()
            ):
                out_expr = av[i].type_expr
                break
    if not out_expr.is_valid():
        return None
    var eval_sc = fe.scope
    if dm.arenas.decls.has_signature(fn_decl):
        var ms = dm.arenas.decls.get_signature(fn_decl).members_scope
        if ms.is_valid():
            eval_sc = ms
    var tmp_ctx = EvalContext(
        EvalBudget.default_checker(), WhereAssumptionSet.empty()
    )
    var tmp_cf = ComptimeCFContext(
        DefinesTable(), _get_host_target_descriptor()
    )
    var sp_tok = tmp_ctx.begin_speculative_diags()
    var af = tmp_ctx.push_frame()
    if eff_self_tid.is_valid():
        tmp_ctx.bind_local(
            StringInterner.SYM_SELF_TYPE, PValue.type_val(eff_self_tid)
        )
    if (
        dm.arenas.decls.is_valid_id(struct_decl)
        and dm.arenas.decls.has_signature(struct_decl)
        and not struct_pspan.is_empty()
    ):
        var spds_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(struct_decl).param_decls
        )
        var spds = List[DeclId](capacity=len(spds_v))
        for si in range(len(spds_v)):
            spds.append(spds_v[si])
        var spv_s = dm.arenas.types.param_slice_view(struct_pspan)
        var spv_l = List[ParamExprId](capacity=len(spv_s))
        for si in range(len(spv_s)):
            spv_l.append(spv_s[si])
        for si in range(min(len(spds), len(spv_l))):
            var sbv = eval_struct_param_slot_or_pe_for_comptime(
                struct_decl,
                si,
                struct_pspan,
                spv_l[si],
                dm,
                diag,
                tmp_ctx,
                tmp_cf,
                call_span,
            )
            tmp_ctx.bind_decl(spds[si], sbv)
            var ssym = dm.arenas.decls.get_entry(spds[si]).name_sym
            if ssym != 0:
                tmp_ctx.bind_local(ssym, sbv)
    if dm.arenas.decls.has_signature(fn_decl) and len(resolved_fn_params) > 0:
        var fpds_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(fn_decl).param_decls
        )
        var fpds = List[DeclId](capacity=len(fpds_v))
        for fi in range(len(fpds_v)):
            fpds.append(fpds_v[fi])
        for fi in range(min(len(fpds), len(resolved_fn_params))):
            var fev = eval_param_expr_with_inliner(
                resolved_fn_params[fi],
                tmp_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                tmp_cf.memo.inliner,
                diag,
                call_span,
                emit_div_zero_error=False,
            )
            var fbv = (
                fev.value if fev.kind
                != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                    resolved_fn_params[fi]
                )
            )
            tmp_ctx.bind_decl(fpds[fi], fbv)
            var fsym = dm.arenas.decls.get_entry(fpds[fi]).name_sym
            if fsym != 0:
                tmp_ctx.bind_local(fsym, fbv)
    for ai in range(len(eff_args)):
        var asym = eff_args[ai].base.name_sym
        if asym == 0 or ai >= len(a_assign.slot_operand_indices):
            continue
        ref idxs = a_assign.slot_operand_indices[ai]
        if len(idxs) == 1:
            var oi = idxs[0]
            if oi >= 0 and oi < len(runtime_arg_operands):
                var op_val = runtime_arg_operands[oi].value
                if case .cvalue_idx(cvi) = op_val:
                    if Int(cvi) < len(solver.m4.cvalues):
                        var atid = solver.m4.cvalues[Int(cvi)].type_id
                        if atid.is_valid():
                            tmp_cf.exec.runtime_arg_syms.add(asym)
                            tmp_cf.exec.runtime_arg_types[asym] = atid
    var full_rt = eval_comptime_ast_expr(
        fid,
        ast_idx,
        out_expr,
        eval_sc,
        dm,
        diag,
        tmp_ctx,
        tmp_cf,
        require_comptime=True,
    )
    tmp_ctx.pop_frame(af)
    tmp_ctx.discard_speculative_diags(sp_tok, diag)
    tmp_ctx.end_speculative_diags(sp_tok, diag, commit=False)
    if full_rt.kind != EvalOutcomeKind.error_poisoned:
        var full_t = TypeId.INVALID
        match full_rt.value:
            case .type_val(ft_v) | .singleton_val(ft_v):
                full_t = ft_v
            case _:
                pass
        if full_t.is_valid():
            var full_tc = pre_align_param(full_t, dm.arenas.types)
            if full_tc.is_valid() and Int(full_tc.raw) < Int(
                dm.arenas.types.count()
            ):
                var fk = dm.arenas.types.get(full_tc).kind
                if case .struct_type(out_sd_raw, ops) = fk:
                    if (
                        unwrap_import_decl_fast(dm, out_sd_raw) == struct_decl
                        and not ops.is_empty()
                    ):
                        return full_tc
    return None


def _is_ctor_or_struct_owned_param_decl(
    dm: DeclMaterializer, pd: DeclId, struct_decl: DeclId, fn_decl: DeclId
) -> Bool:
    if not dm.arenas.decls.is_valid_id(pd):
        return False
    var p_par = dm.arenas.decls.get_entry(pd).parent_decl
    if dm.arenas.decls.is_valid_id(struct_decl) and p_par == struct_decl:
        return True
    if dm.arenas.decls.is_valid_id(fn_decl) and p_par == fn_decl:
        return True
    if dm.arenas.decls.is_valid_id(
        struct_decl
    ) and dm.arenas.decls.has_signature(struct_decl):
        var spds = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(struct_decl).param_decls
        )
        for i in range(len(spds)):
            if spds[i] == pd:
                return True
    if dm.arenas.decls.is_valid_id(fn_decl) and dm.arenas.decls.has_signature(
        fn_decl
    ):
        var fpds = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(fn_decl).param_decls
        )
        for i in range(len(fpds)):
            if fpds[i] == pd:
                return True
    return False


def _type_has_unresolved_ctor_param_or_hole(
    dm: DeclMaterializer,
    tid: TypeId,
    struct_decl: DeclId,
    fn_decl: DeclId,
    depth: Int = 0,
) -> Bool:
    if depth > 4 or not tid.is_valid():
        return False
    var tc = pre_align_param(tid, dm.arenas.types)
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(tc).kind:
        case .param_index_type(_, _):
            return True
        case .type_projection(tp_b, _, tp_pe):
            if not tp_b.is_valid() and not tp_pe.is_valid():
                return True
            if tp_b.is_valid() and _type_has_unresolved_ctor_param_or_hole(
                dm, tp_b, struct_decl, fn_decl, depth + 1
            ):
                return True
            if tp_pe.is_valid() and _pe_has_unresolved_ctor_param_or_hole(
                dm, tp_pe, struct_decl, fn_decl, depth + 1
            ):
                return True
            return False
        case .param_decl_type(pd):
            return _is_ctor_or_struct_owned_param_decl(
                dm, pd, struct_decl, fn_decl
            )
        case .struct_type(_, psp):
            return _pspan_has_unresolved_ctor_param_or_hole(
                dm, psp, struct_decl, fn_decl, depth + 1
            )
        case .simd_type(dt_pe, sz_pe):
            return _pe_has_unresolved_ctor_param_or_hole(
                dm, dt_pe, struct_decl, fn_decl, depth + 1
            ) or _pe_has_unresolved_ctor_param_or_hole(
                dm, sz_pe, struct_decl, fn_decl, depth + 1
            )
        case .meta_type(inner) | .ref_type(inner, _, _):
            return _type_has_unresolved_ctor_param_or_hole(
                dm, inner, struct_decl, fn_decl, depth + 1
            )
        case _:
            return False


def _pe_has_unresolved_ctor_param_or_hole(
    dm: DeclMaterializer,
    pe: ParamExprId,
    struct_decl: DeclId,
    fn_decl: DeclId,
    depth: Int = 0,
) -> Bool:
    if depth > 4 or not pe.is_valid():
        return True
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return True
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.ellipsis_val()) | .param_index_ref(_, _, _):
            return True
        case .apply(ap_c, ap_args, _):
            if ap_c.is_valid() and _pe_has_unresolved_ctor_param_or_hole(
                dm, ap_c, struct_decl, fn_decl, depth + 1
            ):
                return True
            var ap_v = dm.arenas.param_exprs.args_view(ap_args)
            for ai_p in range(len(ap_v)):
                if _pe_has_unresolved_ctor_param_or_hole(
                    dm, ap_v[ai_p], struct_decl, fn_decl, depth + 1
                ):
                    return True
            return False
        case .param_decl_ref(pd, _):
            return _is_ctor_or_struct_owned_param_decl(
                dm, pd, struct_decl, fn_decl
            )
        case .type_param(tv, _) | .value(.type_val(tv)) | .value(
            .singleton_val(tv)
        ):
            return _type_has_unresolved_ctor_param_or_hole(
                dm, tv, struct_decl, fn_decl, depth + 1
            )
        case .value(.symbolic_param_expr(inner_s)):
            return _pe_has_unresolved_ctor_param_or_hole(
                dm, inner_s, struct_decl, fn_decl, depth + 1
            )
        case .value(.origin_val(oid)):
            if oid.is_valid() and Int(oid.raw) < Int(dm.arenas.origins.count()):
                match dm.arenas.origins.get(oid):
                    case .param_index_ref(_, _, _):
                        return True
                    case .param_decl_ref(opd, _):
                        return _is_ctor_or_struct_owned_param_decl(
                            dm, opd, struct_decl, fn_decl
                        )
                    case _:
                        pass
            return False
        case _:
            return False


def _pspan_has_unresolved_ctor_param_or_hole(
    dm: DeclMaterializer,
    pspan: SliceSpan,
    struct_decl: DeclId,
    fn_decl: DeclId,
    depth: Int = 0,
) -> Bool:
    var pv = dm.arenas.types.param_slice_view(pspan)
    for i in range(len(pv)):
        if _pe_has_unresolved_ctor_param_or_hole(
            dm, pv[i], struct_decl, fn_decl, depth
        ):
            return True
    return False


def resolve_or_check_ctor_out_self(
    raw_ret_tid: TypeId,
    cur_eff_self_tid: TypeId,
    eff_os_self: TypeId,
    struct_decl: DeclId,
    eff_struct_pspan: SliceSpan,
    eff_fn_decl: DeclId,
    resolved_fn_params: List[ParamExprId],
    no_explicit_params: Bool,
    eff_args: List[M3FnParamSpec],
    a_assign: PogAssignmentResult,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[Bool, Optional[TypeId]]:
    """Resolves or validates a constructor's explicit `out self` specialization
    (including Mojo-source dependent `out self: type_of(other).Immut` annotations).
    Returns `(matches_ok, resolved_out_self_for_bare_call)`."""
    var orig_self_bare = eff_struct_pspan.is_empty() and no_explicit_params
    if not orig_self_bare and no_explicit_params and eff_os_self.is_valid():
        var os_sc = pre_align_param(eff_os_self, dm.arenas.types)
        if os_sc.is_valid() and Int(os_sc.raw) < Int(dm.arenas.types.count()):
            var osk = dm.arenas.types.get(os_sc).kind
            if case .struct_type(_, orig_ps) = osk:
                orig_self_bare = orig_ps.is_empty()
    var out_opt = _resolve_ctor_out_self_type(
        raw_ret_tid,
        cur_eff_self_tid,
        struct_decl,
        eff_struct_pspan,
        eff_fn_decl,
        resolved_fn_params,
        solver,
        dm,
        diag,
        call_span,
    )
    var needs_ast_out = not out_opt
    if not needs_ast_out:
        var oc_chk = pre_align_param(out_opt.value(), dm.arenas.types)
        if oc_chk.is_valid() and Int(oc_chk.raw) < Int(dm.arenas.types.count()):
            var ock = dm.arenas.types.get(oc_chk).kind
            if case .struct_type(_, oc_ps) = ock:
                needs_ast_out = _pspan_has_unresolved_ctor_param_or_hole(
                    dm, oc_ps, struct_decl, eff_fn_decl
                )
    if needs_ast_out:
        var ast_out_opt = _eval_mojo_source_ctor_out_self_ast(
            cur_eff_self_tid,
            struct_decl,
            eff_struct_pspan,
            eff_fn_decl,
            resolved_fn_params,
            eff_args,
            a_assign,
            runtime_arg_operands,
            solver,
            dm,
            diag,
            call_span,
        )
        if ast_out_opt:
            out_opt = ast_out_opt
    if orig_self_bare:
        return (True, out_opt)
    if not out_opt:
        return (True, None)
    var eff_c = pre_align_param(cur_eff_self_tid, dm.arenas.types)
    if not eff_c.is_valid() or Int(eff_c.raw) >= Int(dm.arenas.types.count()):
        return (True, None)
    var dst_pspan: SliceSpan
    var eff_k = dm.arenas.types.get(eff_c).kind
    if case .struct_type(dst_sd_raw, dps) = eff_k:
        if unwrap_import_decl_fast(dm, dst_sd_raw) != struct_decl:
            return (True, None)
        if dps.is_empty():
            return (True, None)
        dst_pspan = dps
    else:
        return (True, None)
    var out_c = out_opt.value()
    var out_pspan: SliceSpan
    var out_k = dm.arenas.types.get(out_c).kind
    if case .struct_type(_, ops) = out_k:
        out_pspan = ops
    else:
        return (True, None)
    var orig_ps_eff = SliceSpan.EMPTY
    var orig_has_wildcards = False
    if eff_os_self.is_valid():
        var os_chk = pre_align_param(eff_os_self, dm.arenas.types)
        if os_chk.is_valid() and Int(os_chk.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(osd_r, orig_ps) = dm.arenas.types.get(
                os_chk
            ).kind:
                if (
                    unwrap_import_decl_fast(dm, osd_r) == struct_decl
                    and not orig_ps.is_empty()
                ):
                    orig_ps_eff = orig_ps
                    var orig_pv = dm.arenas.types.param_slice_view(orig_ps)
                    var n_sd_p = Int(
                        dm.arenas.decls.get_param_specs(struct_decl).count
                    ) if dm.arenas.decls.is_valid_id(struct_decl) else 0
                    if n_sd_p > 0 and len(orig_pv) < n_sd_p:
                        orig_has_wildcards = True
                    else:
                        for opi in range(len(orig_pv)):
                            var opu = unwrap_upcast_downcast_pe(
                                dm, orig_pv[opi]
                            )
                            if opu.is_valid() and Int(opu.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .value(.ellipsis_val()) = (
                                    dm.arenas.param_exprs.nodes[Int(opu.raw)]
                                ):
                                    orig_has_wildcards = True
                                    break
    # When the caller target `eff_os_self` explicitly left wildcard slots (`...`
    # / `_`, e.g. `TileTensor[mut=False, DType.int64, address_space=.generic, ...]`),
    # `s_pinf` may have populated those wildcard slots in `dst_pspan` with struct
    # defaults (`Engine=DefaultEngine[1]`) or self-placeholders. Validate the
    # constructor's authoritative `out self` directly against `orig_ps_eff` so
    # caller-constrained slots are enforced while wildcarded slots take `out self`.
    if no_explicit_params and orig_has_wildcards and not orig_ps_eff.is_empty():
        var ok_orig = _ov_aligned_struct_params_compatible(
            struct_decl,
            out_pspan,
            orig_ps_eff,
            solver,
            dm,
            diag,
            call_span,
        )
        if ok_orig and not _pspan_has_unresolved_ctor_param_or_hole(
            dm, out_pspan, struct_decl, eff_fn_decl
        ):
            return (True, out_opt)
        return (ok_orig, None)
    var ok = _ov_aligned_struct_params_compatible(
        struct_decl,
        out_pspan,
        dst_pspan,
        solver,
        dm,
        diag,
        call_span,
    )
    if ok and not orig_ps_eff.is_empty() and orig_ps_eff != dst_pspan:
        ok = _ov_aligned_struct_params_compatible(
            struct_decl,
            out_pspan,
            orig_ps_eff,
            solver,
            dm,
            diag,
            call_span,
        )
    if ok and (
        has_symbolic_or_hole_in_pspan(dm, dst_pspan)
        or has_free_param_ref_in_type(dm, cur_eff_self_tid)
    ):
        if not _pspan_has_unresolved_ctor_param_or_hole(
            dm, out_pspan, struct_decl, eff_fn_decl
        ):
            return (ok, out_opt)
    return (ok, None)


@fieldwise_init
struct _DeferredDefArg(Copyable, Movable):
    var a_cv: CValue
    var a_tid: TypeId
    var exp_t: TypeId
    var imp_check_idx: Int
    var was_inc: Bool
    var deferred_for_default: Bool


def _canonicalize_fn_args_for_call(
    f_args: List[FnParamSpec],
    fmeta: FnMetadata,
    strip_self: Bool,
    is_mojoc: Bool,
    ret_tid: TypeId,
    n_runtime_ops: Int,
    mut dm: DeclMaterializer,
) -> Tuple[List[M3FnParamSpec], Bool]:
    """Canonicalizes `f_args` for call-site POG matching (stripping `self`,
    `__error__`, named `out` results, `KwargsDict` kwargs, and trailing `.mojoc`
    hidden result refs). Returns `(eff_args, has_kwargs_param)`."""
    var err_sym = dm.arenas.interner.intern("__error__")
    var kwargs_sym = dm.arenas.interner.intern("kwargs")
    var eff_args = List[M3FnParamSpec]()
    var has_kwargs_p = False
    var saw_var = False
    for ai in range(len(f_args)):
        var fa = f_args[ai]
        if (
            strip_self
            and fa.name_sym == StringInterner.SYM_SELF
            and (
                ai == 0
                or Int(ai) == Int(fmeta.named_out_arg_idx)
                or fa.convention == ArgConvention.out
            )
        ):
            continue
        if fmeta.is_raising and fa.name_sym == err_sym:
            continue
        if (
            fa.convention == ArgConvention.out
            and fa.name_sym != StringInterner.SYM_SELF
        ):
            continue
        if (
            fmeta.named_out_arg_idx >= 0
            and Int(ai) == Int(fmeta.named_out_arg_idx)
            and fa.name_sym != StringInterner.SYM_SELF
        ):
            continue
        if fa.passing == PassingKind.variadic_kw:
            has_kwargs_p = True
            continue
        var apm = ParamPassingMode.from_passing_kind(fa.passing)
        var fat = pre_align_param(fa.type_id, dm.arenas.types)
        if fat.is_valid() and Int(fat.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(fat_in, _, _) = dm.arenas.types.get(fat).kind:
                fat = pre_align_param(fat_in, dm.arenas.types)
        if fat.is_valid() and Int(fat.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(fat).kind:
                case .ref_pack(_, _, _) | .param_list_type(_):
                    apm = ParamPassingMode.variadic_types
                case .struct_type(f_sd_r, _):
                    var f_sd = unwrap_import_decl_fast(dm, f_sd_r)
                    var f_sk = (
                        dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                            f_sd, dm.arenas.decls, dm.arenas.interner
                        )
                    )
                    if f_sk == StdSymbolKind.kwargs_dict or (
                        f_sk == StdSymbolKind.string_dict
                        and apm == ParamPassingMode.variadic_vals
                    ):
                        has_kwargs_p = True
                        continue
                case _:
                    pass
        if saw_var and (
            fa.name_sym == kwargs_sym
            or apm == ParamPassingMode.variadic_vals
            or apm == ParamPassingMode.variadic_types
        ):
            has_kwargs_p = True
            continue
        if (
            apm == ParamPassingMode.variadic_vals
            or apm == ParamPassingMode.variadic_types
        ):
            saw_var = True
        eff_args.append(M3FnParamSpec(fa, apm))
    if is_mojoc and len(eff_args) == n_runtime_ops + 1 and len(eff_args) > 0:
        var last_t = pre_align_param(
            eff_args[len(eff_args) - 1].base.type_id, dm.arenas.types
        )
        var ret_c = pre_align_param(ret_tid, dm.arenas.types)
        if last_t.is_valid() and Int(last_t.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(last_in, _, _) = dm.arenas.types.get(last_t).kind:
                if pre_align_param(last_in, dm.arenas.types) == ret_c:
                    _ = eff_args.pop()
    return (eff_args^, has_kwargs_p)


def _unwrap_variadic_list_elem_type(
    mut dm: DeclMaterializer,
    raw_tid: TypeId,
    include_variadic_pack: Bool = False,
) -> TypeId:
    """For `VariadicList[..., element_type, ...]` (or `VariadicPack` when
    `include_variadic_pack=True`), returns the element `TypeId`, else `TypeId.INVALID`.
    """
    var ct = pre_align_param(raw_tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    if case .ref_type(inner, _, _) = dm.arenas.types.get(ct).kind:
        ct = pre_align_param(inner, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    if case .struct_type(vsd_raw, vps) = dm.arenas.types.get(ct).kind:
        var vsd = unwrap_import_decl_fast(dm, vsd_raw)
        var vk = dm.arenas.std_symbols.kind_of_decl(vsd)
        if (
            vk == StdSymbolKind.variadic_list
            or vk == StdSymbolKind.variadic_list_mem
            or (include_variadic_pack and vk == StdSymbolKind.variadic_pack)
        ):
            var is_vpack_u = vk == StdSymbolKind.variadic_pack
            var vpv = dm.arenas.types.param_slice_view(vps)
            if len(vpv) == 0:
                return TypeId.INVALID
            var el_idx = -1
            if dm.arenas.decls.has_signature(vsd):
                var vpds = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(vsd).param_decls
                )
                for i in range(len(vpds)):
                    if dm.arenas.decls.is_valid_id(vpds[i]):
                        var pnm = dm.arenas.interner.resolve_ref(
                            dm.arenas.decls.get_entry(vpds[i]).name_sym
                        )
                        if (
                            not is_vpack_u
                            and (
                                pnm == "element_type"
                                or pnm == "elt_type"
                                or pnm == "T"
                            )
                        ) or (
                            is_vpack_u
                            and (
                                pnm == "Ts"
                                or pnm.startswith("Ts.")
                                or pnm == "element_types"
                                or pnm == "elt_types"
                            )
                        ):
                            el_idx = i
                            break
                if el_idx < 0:
                    var vgp_sp = dm.arenas.decls.get_param_specs(vsd)
                    if vgp_sp.is_empty():
                        var vst = pre_align_param(
                            dm.arenas.decls.get_signature(vsd).type_id,
                            dm.arenas.types,
                        )
                        if vst.is_valid() and Int(vst.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(vst).kind:
                                case .type_signature(vps_s) | .generator_type(
                                    vps_s, _, _
                                ):
                                    vgp_sp = vps_s
                                case _:
                                    pass
                    var vgps = dm.arenas.types.fn_param_slice_view(vgp_sp)
                    for i in range(len(vgps)):
                        if (
                            is_vpack_u
                            and vgps[i].passing == PassingKind.variadic_types
                        ):
                            el_idx = i
                            break
                        if vgps[i].name_sym != 0:
                            var pnm = dm.arenas.interner.resolve_ref(
                                vgps[i].name_sym
                            )
                            if (
                                not is_vpack_u
                                and (
                                    pnm == "element_type"
                                    or pnm == "elt_type"
                                    or pnm == "T"
                                )
                            ) or (
                                is_vpack_u
                                and (
                                    pnm == "Ts"
                                    or pnm.startswith("Ts.")
                                    or pnm == "element_types"
                                    or pnm == "elt_types"
                                )
                            ):
                                el_idx = i
                                break
            if el_idx < 0:
                el_idx = (len(vpv) - 1) if is_vpack_u else (
                    3 if len(vpv) >= 5 else (2 if len(vpv) >= 4 else 0)
                )
            if el_idx >= 0 and el_idx < len(vpv):
                var pe = unwrap_upcast_downcast_pe(dm, vpv[el_idx])
                if pe.is_valid() and Int(pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                        case .value(.type_val(tv)) | .value(
                            .singleton_val(tv)
                        ) | .type_param(tv, _):
                            return tv
                        case .param_decl_ref(pd_r, _):
                            return dm.arenas.types.intern(
                                TypeKind.param_decl_type(pd_r)
                            )
                        case .param_index_ref(d_r, i_r, _):
                            return dm.arenas.types.intern(
                                TypeKind.param_index_type(d_r, i_r)
                            )
                        case .value(.symbolic_param_expr(spe_r)):
                            var spe_u = unwrap_upcast_downcast_pe(dm, spe_r)
                            if spe_u.is_valid() and Int(spe_u.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(spe_u.raw)
                                ]:
                                    case .value(.type_val(tv2)) | .value(
                                        .singleton_val(tv2)
                                    ) | .type_param(tv2, _):
                                        if tv2.is_valid():
                                            return tv2
                                    case .param_decl_ref(pdr2, _):
                                        if dm.arenas.decls.is_valid_id(pdr2):
                                            return dm.arenas.types.intern(
                                                TypeKind.param_decl_type(pdr2)
                                            )
                                    case .param_index_ref(dr2, ir2, _):
                                        return dm.arenas.types.intern(
                                            TypeKind.param_index_type(dr2, ir2)
                                        )
                                    case _:
                                        pass
                        case _:
                            pass
    return TypeId.INVALID


def _normalize_some_trait_generator_type(
    tid: TypeId, mut types: TypeArena
) -> TypeId:
    """Unwraps `some_trait(generator_type(ps, trait_type(tref), _))` to
    `some_trait(trait_type(tref))` so `ParamMatcher` checks trait conformance.
    """
    var ct = pre_align_param(tid, types)
    if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
        return tid
    if case .some_trait(inner) = types.get(ct).kind:
        var ic = pre_align_param(inner, types)
        if ic.is_valid() and Int(ic.raw) < Int(types.count()):
            if case .generator_type(_, gbody, _) = types.get(ic).kind:
                var bc = pre_align_param(gbody, types)
                if bc.is_valid() and Int(bc.raw) < Int(types.count()):
                    match types.get(bc).kind:
                        case .trait_type(_) | .trait_intersection(_):
                            return types.intern(TypeKind.some_trait(bc))
                        case _:
                            pass
    return tid


def _sanitize_dangling_alias_param_index_refs(
    tid: TypeId, mut dm: DeclMaterializer, depth: Int = 0
) -> TypeId:
    """Replaces dangling `.param_index_ref` wildcards left by expanded `.mojoc`
    aliases in `mojo_source` function signatures with `ellipsis_val()`."""
    if depth > 4 or not tid.is_valid():
        return tid
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid
    match dm.arenas.types.get(ct).kind:
        case .ref_type(inner, oid, addr):
            var inner_c = inner
            var oid_c = oid
            var addr_c = addr
            var ni = _sanitize_dangling_alias_param_index_refs(
                inner_c, dm, depth + 1
            )
            if ni != inner_c:
                return dm.arenas.types.intern(
                    TypeKind.ref_type(ni, oid_c, addr_c)
                )
            return tid
        case .struct_type(sd, psp):
            var sd_c = sd
            var psp_c = psp
            if psp_c.is_empty():
                return tid
            var pv_snap = List[ParamExprId]()
            var pv0 = dm.arenas.types.param_slice_view(psp_c)
            for i in range(len(pv0)):
                pv_snap.append(pv0[i])
            var np = List[ParamExprId](capacity=len(pv_snap))
            var changed = False
            var ell_pe = dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.ellipsis_val())
            )
            var is_tup_sd = dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                unwrap_import_decl_fast(dm, sd_c),
                dm.arenas.decls,
                dm.arenas.interner,
                StdSymbolKind.tuple,
            )
            for i in range(len(pv_snap)):
                var pe = pv_snap[i]
                if pe.is_valid() and Int(pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                        case .param_index_ref(p_dep, _, _):
                            if p_dep == 0 and not is_tup_sd:
                                np.append(ell_pe)
                                changed = True
                                continue
                        case .value(.type_val(tv)):
                            var tv_c = tv
                            var ntv = _sanitize_dangling_alias_param_index_refs(
                                tv_c, dm, depth + 1
                            )
                            if ntv != tv_c:
                                np.append(
                                    dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.type_val(ntv)
                                        )
                                    )
                                )
                                changed = True
                                continue
                        case .type_param(tv, pt):
                            var tv_c = tv
                            var pt_c = pt
                            var ntv = _sanitize_dangling_alias_param_index_refs(
                                tv_c, dm, depth + 1
                            )
                            if ntv != tv_c:
                                np.append(
                                    dm.arenas.param_exprs.intern(
                                        ParamExprNode.type_param(ntv, pt_c)
                                    )
                                )
                                changed = True
                                continue
                        case _:
                            pass
                np.append(pe)
            if changed:
                return dm.arenas.types.intern(
                    TypeKind.struct_type(
                        sd_c, dm.arenas.types.intern_param_slice(ImmSpan(np))
                    )
                )
            return tid
        case _:
            return tid


def _imp_param_exprs_distinct(
    p0: ParamExprId, p1: ParamExprId, dm: DeclMaterializer, depth: Int = 0
) -> Bool:
    if p0 == p1:
        return False
    if (
        depth > 8
        or not p0.is_valid()
        or not p1.is_valid()
        or Int(p0.raw) >= len(dm.arenas.param_exprs.nodes)
        or Int(p1.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return True
    var n0 = dm.arenas.param_exprs.nodes[Int(p0.raw)]
    var n1 = dm.arenas.param_exprs.nodes[Int(p1.raw)]
    if case .value(.symbolic_param_expr(s0)) = n0:
        return _imp_param_exprs_distinct(s0, p1, dm, depth + 1)
    if case .value(.symbolic_param_expr(s1)) = n1:
        return _imp_param_exprs_distinct(p0, s1, dm, depth + 1)
    var n0_sym = False
    match n0:
        case (
            .param_decl_ref(_, _)
            | .param_index_ref(_, _, _)
            | .value(.origin_val(_))
            | .value(.ellipsis_val())
        ):
            n0_sym = True
        case _:
            pass
    var n1_sym = False
    match n1:
        case (
            .param_decl_ref(_, _)
            | .param_index_ref(_, _, _)
            | .value(.origin_val(_))
            | .value(.ellipsis_val())
        ):
            n1_sym = True
        case _:
            pass
    if n0_sym and n1_sym:
        return False
    if case .value(.param_list_val(_, sp0)) = n0:
        if case .value(.param_list_val(_, sp1)) = n1:
            if sp0 == sp1:
                return False
            var a0 = dm.arenas.param_exprs._snapshot_args(sp0)
            var a1 = dm.arenas.param_exprs._snapshot_args(sp1)
            if len(a0) != len(a1):
                return True
            for i in range(len(a0)):
                if _imp_param_exprs_distinct(a0[i], a1[i], dm, depth + 1):
                    return True
            return False
    var t0_opt = TypeId.INVALID
    match n0:
        case .value(.type_val(tv0)) | .value(.singleton_val(tv0)) | .type_param(
            tv0, _
        ):
            t0_opt = tv0
        case _:
            pass
    var t1_opt = TypeId.INVALID
    match n1:
        case .value(.type_val(tv1)) | .value(.singleton_val(tv1)) | .type_param(
            tv1, _
        ):
            t1_opt = tv1
        case _:
            pass
    if t0_opt.is_valid() and t1_opt.is_valid():
        return _imp_target_types_distinct(t0_opt, t1_opt, dm, depth + 1)
    if case .value(.int_val(iv0, _)) = n0:
        if case .value(.int_val(iv1, _)) = n1:
            return iv0 != iv1
    if case .value(.bool_val(bv0)) = n0:
        if case .value(.bool_val(bv1)) = n1:
            return bv0 != bv1
    if case .value(.dtype_val(dv0)) = n0:
        if case .value(.dtype_val(dv1)) = n1:
            return dv0 != dv1
    if case .value(.string_val(sv0)) = n0:
        if case .value(.string_val(sv1)) = n1:
            return sv0 != sv1
    if case .value(.float_val(fv0, _)) = n0:
        if case .value(.float_val(fv1, _)) = n1:
            return fv0 != fv1
    return True


def _imp_target_types_distinct(
    t0: TypeId, t1: TypeId, dm: DeclMaterializer, depth: Int = 0
) -> Bool:
    var c0 = pre_align_param(t0, dm.arenas.types)
    var c1 = pre_align_param(t1, dm.arenas.types)
    if c0 == c1:
        return False
    if (
        depth > 8
        or not c0.is_valid()
        or not c1.is_valid()
        or Int(c0.raw) >= Int(dm.arenas.types.count())
        or Int(c1.raw) >= Int(dm.arenas.types.count())
    ):
        return True
    var k0 = dm.arenas.types.get(c0).kind
    var k1 = dm.arenas.types.get(c1).kind
    if case .ref_type(i0, _, _) = k0:
        if case .ref_type(i1, _, _) = k1:
            return _imp_target_types_distinct(i0, i1, dm, depth + 1)
    if case .tuple_type(ts0) = k0:
        if case .tuple_type(ts1) = k1:
            var tv0 = dm.arenas.types.type_slice_view(ts0)
            var tv1 = dm.arenas.types.type_slice_view(ts1)
            if len(tv0) != len(tv1):
                return True
            for ti in range(len(tv0)):
                if _imp_target_types_distinct(tv0[ti], tv1[ti], dm, depth + 1):
                    return True
            return False
    if case .struct_type(sd0, ps0) = k0:
        if case .struct_type(sd1, ps1) = k1:
            if sd0 != sd1:
                return True
            var pv0 = dm.arenas.types.param_slice_view(ps0)
            var pv1 = dm.arenas.types.param_slice_view(ps1)
            if len(pv0) != len(pv1):
                return True
            var s_pspan = SliceSpan.EMPTY
            if dm.arenas.decls.is_valid_id(
                sd0
            ) and dm.arenas.decls.has_signature(sd0):
                s_pspan = dm.arenas.decls.get_param_specs(sd0)
            var s_pv = dm.arenas.types.fn_param_slice_view(s_pspan)
            for pi in range(len(pv0)):
                if pv0[pi] == pv1[pi]:
                    continue
                if (
                    pi < len(s_pv)
                    and s_pv[pi].passing == PassingKind.infer_only
                ):
                    var p0_id = pv0[pi]
                    var p1_id = pv1[pi]
                    if (
                        p0_id.is_valid()
                        and p1_id.is_valid()
                        and Int(p0_id.raw) < len(dm.arenas.param_exprs.nodes)
                        and Int(p1_id.raw) < len(dm.arenas.param_exprs.nodes)
                    ):
                        var n0_inf = dm.arenas.param_exprs.nodes[Int(p0_id.raw)]
                        var n1_inf = dm.arenas.param_exprs.nodes[Int(p1_id.raw)]
                        var is_ell_pl = False
                        if case .value(.ellipsis_val()) = n0_inf:
                            if case .value(.param_list_val(_, _)) = n1_inf:
                                is_ell_pl = True
                        elif case .value(.param_list_val(_, _)) = n0_inf:
                            if case .value(.ellipsis_val()) = n1_inf:
                                is_ell_pl = True
                        if is_ell_pl:
                            continue
                if _imp_param_exprs_distinct(pv0[pi], pv1[pi], dm, depth + 1):
                    return True
            return False
    return True


def _survivors_have_distinct_imp_targets(
    evals: List[CandidateEval], best_idxs: List[UInt32], dm: DeclMaterializer
) -> Bool:
    if len(best_idxs) < 2:
        return False
    ref ic0 = evals[Int(best_idxs[0])].imp_checks
    if len(ic0) == 0:
        return False
    for si in range(1, len(best_idxs)):
        ref ics = evals[Int(best_idxs[si])].imp_checks
        if len(ics) != len(ic0):
            return True
        for ji in range(len(ic0)):
            if _imp_target_types_distinct(ic0[ji].dst_tid, ics[ji].dst_tid, dm):
                return True
    return False


def _relax_pspecs_for_assign(
    pspecs: List[M3FnParamSpec],
    explicit_ops: ImmSpan[CallOperand, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[List[M3FnParamSpec], PogAssignmentResult]:
    """Assigns explicit param operands to `pspecs`, relaxing excess positional
    non-defaulted slots to `infer_only` when explicit args are partially omitted.
    """
    var p_assign = assign_operands_to_pogs(
        ImmSpan(pspecs),
        explicit_ops,
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        call_span,
        is_param_list=True,
        is_speculative=True,
    )
    if p_assign.success:
        return (pspecs.copy(), p_assign^)
    var exp_kw = Set[UInt32]()
    var exp_pos_count = 0
    for oi in range(len(explicit_ops)):
        if explicit_ops[oi].keyword_sym != 0:
            exp_kw.add(explicit_ops[oi].keyword_sym)
        else:
            exp_pos_count += 1
    var relaxed = List[M3FnParamSpec](capacity=len(pspecs))
    var rem_pos = exp_pos_count
    for pi in range(len(pspecs)):
        var sp = pspecs[pi]
        if (
            sp.passing_mode == ParamPassingMode.pos_or_kw
            or sp.passing_mode == ParamPassingMode.pos_only
        ):
            if sp.base.name_sym in exp_kw:
                pass
            elif rem_pos > 0:
                rem_pos -= 1
            elif not sp.base.has_default:
                sp.passing_mode = ParamPassingMode.infer_only
        relaxed.append(sp)
    var p_assign2 = assign_operands_to_pogs(
        ImmSpan(relaxed),
        explicit_ops,
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        call_span,
        is_param_list=True,
        is_speculative=True,
    )
    if p_assign2.success:
        return (relaxed^, p_assign2^)
    return (pspecs.copy(), p_assign^)


def _is_alias_or_struct_owned_param_decl(
    dm: DeclMaterializer, pd: DeclId, struct_decl: DeclId
) -> Bool:
    if not dm.arenas.decls.is_valid_id(pd):
        return False
    var sp_par = dm.arenas.decls.get_entry(pd).parent_decl
    return dm.arenas.decls.is_valid_id(sp_par) and (
        sp_par == struct_decl
        or dm.arenas.decls.get_entry(sp_par).kind == DeclKind.alias_decl
    )


def _prefill_struct_exp_vals_from_pspan(
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    s_pspecs: List[M3FnParamSpec],
    mut s_exp_vals: List[Optional[PValue]],
    mut s_exp_holes: List[Bool],
    mut dm: DeclMaterializer,
):
    """Pre-fills explicit struct param slots from partial `struct_pspan`,
    leaving alias-owned / struct-owned symbolic params unbound for inference."""
    var n_s = len(s_pspecs)
    var sp_v = dm.arenas.types.param_slice_view(struct_pspan)
    var exp_s_idxs = List[Int](capacity=n_s)
    for si in range(n_s):
        if s_pspecs[si].passing_mode != ParamPassingMode.infer_only:
            exp_s_idxs.append(si)
    var use_exp_s_map = (
        len(sp_v) < n_s and len(exp_s_idxs) > 0 and len(sp_v) <= len(exp_s_idxs)
    )
    if use_exp_s_map and len(sp_v) > 0:
        var s0_is_type = _is_type_kind_spec_ov(dm, s_pspecs[0].base.type_id)
        var e0_is_type = _is_type_kind_spec_ov(
            dm, s_pspecs[exp_s_idxs[0]].base.type_id
        )
        if not s0_is_type and e0_is_type:
            var pe0 = unwrap_upcast_downcast_pe(dm, sp_v[0])
            var pe0_is_type = _is_type_pe_ov(dm, pe0)
            if (
                not pe0_is_type
                and pe0.is_valid()
                and Int(pe0.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .value(.struct_val(_, _)) = dm.arenas.param_exprs.nodes[
                    Int(pe0.raw)
                ]:
                    pe0_is_type = True
            if not pe0_is_type:
                use_exp_s_map = False
        elif s_pspecs[0].passing_mode == ParamPassingMode.infer_only:
            var s0_tc = pre_align_param(
                s_pspecs[0].base.type_id, dm.arenas.types
            )
            var e0_tc = pre_align_param(
                s_pspecs[exp_s_idxs[0]].base.type_id, dm.arenas.types
            )
            var s0_is_bool = False
            if s0_tc.is_valid() and Int(s0_tc.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(s0_sd_r, _) = dm.arenas.types.get(
                    s0_tc
                ).kind:
                    s0_is_bool = (
                        dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                            unwrap_import_decl_fast(dm, s0_sd_r),
                            dm.arenas.decls,
                            dm.arenas.interner,
                            StdSymbolKind.bool_type,
                        )
                    )
                elif case .mlir_int_type(1, _) = dm.arenas.types.get(
                    s0_tc
                ).kind:
                    s0_is_bool = True
            var e0_is_bool = False
            if e0_tc.is_valid() and Int(e0_tc.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(e0_sd_r, _) = dm.arenas.types.get(
                    e0_tc
                ).kind:
                    e0_is_bool = (
                        dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                            unwrap_import_decl_fast(dm, e0_sd_r),
                            dm.arenas.decls,
                            dm.arenas.interner,
                            StdSymbolKind.bool_type,
                        )
                    )
                elif case .mlir_int_type(1, _) = dm.arenas.types.get(
                    e0_tc
                ).kind:
                    e0_is_bool = True
            if s0_is_bool and not e0_is_bool:
                var pe0_b = unwrap_upcast_downcast_pe(dm, sp_v[0])
                var pe0_is_bool = False
                if pe0_b.is_valid() and Int(pe0_b.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(pe0_b.raw)]:
                        case .value(.bool_val(_)):
                            pe0_is_bool = True
                        case .struct_extract_named(_, msym_b0, rt_b0):
                            if msym_b0 == StringInterner.SYM_MUT:
                                pe0_is_bool = True
                            elif rt_b0.is_valid():
                                var rt_b0c = pre_align_param(
                                    rt_b0, dm.arenas.types
                                )
                                if rt_b0c.is_valid() and Int(rt_b0c.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .struct_type(rb0_sd, _) = (
                                        dm.arenas.types.get(rt_b0c).kind
                                    ):
                                        pe0_is_bool = dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                            unwrap_import_decl_fast(dm, rb0_sd),
                                            dm.arenas.decls,
                                            dm.arenas.interner,
                                            StdSymbolKind.bool_type,
                                        )
                                    elif case .mlir_int_type(1, _) = (
                                        dm.arenas.types.get(rt_b0c).kind
                                    ):
                                        pe0_is_bool = True
                        case (
                            .param_decl_ref(_, pt_b0)
                            | .param_index_ref(_, _, pt_b0)
                            | .param_op(_, _, pt_b0)
                            | .apply(_, _, pt_b0)
                        ):
                            var pt_b0c = pre_align_param(pt_b0, dm.arenas.types)
                            if pt_b0c.is_valid() and Int(pt_b0c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(pb0_sd, _) = (
                                    dm.arenas.types.get(pt_b0c).kind
                                ):
                                    pe0_is_bool = dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                        unwrap_import_decl_fast(dm, pb0_sd),
                                        dm.arenas.decls,
                                        dm.arenas.interner,
                                        StdSymbolKind.bool_type,
                                    )
                                elif case .mlir_int_type(1, _) = (
                                    dm.arenas.types.get(pt_b0c).kind
                                ):
                                    pe0_is_bool = True
                        case _:
                            pass
                if pe0_is_bool:
                    use_exp_s_map = False
    var n_fill = n_s if n_s < len(sp_v) else len(sp_v)
    while len(s_exp_vals) < n_s:
        s_exp_vals.append(None)
    while len(s_exp_holes) < n_s:
        s_exp_holes.append(False)
    var full_no_holes = len(sp_v) == n_s
    if full_no_holes:
        for hi in range(len(sp_v)):
            var hpe = unwrap_upcast_downcast_pe(dm, sp_v[hi])
            if not hpe.is_valid() or Int(hpe.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                full_no_holes = False
                break
            if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                Int(hpe.raw)
            ]:
                full_no_holes = False
                break
    for j in range(n_fill):
        var t_slot = exp_s_idxs[j] if use_exp_s_map else j
        if t_slot < len(s_exp_vals) and s_exp_vals[t_slot].__bool__():
            continue
        var spe = unwrap_upcast_downcast_pe(dm, sp_v[j])
        if not spe.is_valid() or Int(spe.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            continue
        var snode = dm.arenas.param_exprs.nodes[Int(spe.raw)]
        if case .value(.ellipsis_val()) = snode:
            continue
        if not is_symbolic_or_hole_pe_for_struct(dm, spe):
            if case .value(pv) = snode:
                s_exp_vals[t_slot] = pv
            elif case .type_param(tv, _) = snode:
                s_exp_vals[t_slot] = PValue.type_val(tv)
            continue
        var is_alias_owned = False
        match snode:
            case .param_index_ref(_, _, _):
                is_alias_owned = True
            case .param_decl_ref(spd_chk, _):
                if not full_no_holes:
                    is_alias_owned = _is_alias_or_struct_owned_param_decl(
                        dm, spd_chk, struct_decl
                    )
            case .type_param(tp_chk, _) | .value(.type_val(tp_chk)):
                var tpc = pre_align_param(tp_chk, dm.arenas.types)
                if tpc.is_valid() and Int(tpc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(tpc).kind:
                        case .param_index_type(_, _):
                            is_alias_owned = True
                        case .param_decl_type(spd_chk):
                            if not full_no_holes:
                                is_alias_owned = (
                                    _is_alias_or_struct_owned_param_decl(
                                        dm, spd_chk, struct_decl
                                    )
                                )
                        case _:
                            pass
            case .value(.origin_val(oid_chk)):
                if oid_chk.is_valid() and Int(oid_chk.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    match dm.arenas.origins.get(oid_chk):
                        case .param_index_ref(_, _, _):
                            is_alias_owned = True
                        case .param_decl_ref(spd_chk, _):
                            if not full_no_holes:
                                is_alias_owned = (
                                    _is_alias_or_struct_owned_param_decl(
                                        dm, spd_chk, struct_decl
                                    )
                                )
                        case _:
                            pass
            case _:
                pass
        if not is_alias_owned:
            if case .type_param(tv_s, _) = snode:
                s_exp_vals[t_slot] = PValue.type_val(tv_s)
            elif case .value(pv_s) = snode:
                s_exp_vals[t_slot] = pv_s
            elif (
                t_slot < len(s_pspecs)
                and _is_type_kind_spec_ov(dm, s_pspecs[t_slot].base.type_id)
                and s_pspecs[t_slot].base.passing != PassingKind.variadic_types
            ):
                if case .param_decl_ref(pd_s, _) = snode:
                    s_exp_vals[t_slot] = PValue.type_val(
                        dm.arenas.types.intern(TypeKind.param_decl_type(pd_s))
                    )
                else:
                    s_exp_vals[t_slot] = PValue.symbolic_param_expr(spe)
            else:
                s_exp_vals[t_slot] = PValue.symbolic_param_expr(spe)


def _try_bind_star_variadic_param_slot(
    op: CallOperand,
    mut dm: DeclMaterializer,
    solver: SolverContext,
) -> Optional[PValue]:
    """Extracts a `param_list_val` or symbolic pack `PValue` for a `*arg`
    explicit parameter operand (e.g. `*TypeList`)."""
    var vex0 = _extract_operand_pval_and_type(op, solver.m4, dm.arenas.types)
    var star_tl_tid = TypeId.INVALID
    var star_pv_out: Optional[PValue] = None
    if case .some(spv0) = vex0[0]:
        match spv0:
            case .param_list_val(_, _):
                star_pv_out = spv0
            case .type_val(st0) | .singleton_val(st0) | .struct_val(st0, _):
                star_tl_tid = st0
            case .symbolic_param_expr(sspe0):
                var ssu0 = unwrap_upcast_downcast_pe(dm, sspe0)
                if ssu0.is_valid() and Int(ssu0.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(ssu0.raw)]:
                        case (
                            .value(.type_val(st0))
                            | .value(.singleton_val(st0))
                            | .value(.struct_val(st0, _))
                            | .type_param(st0, _)
                        ):
                            star_tl_tid = st0
                        case .value(.param_list_val(pl_t, pl_sp)):
                            star_pv_out = PValue.param_list_val(pl_t, pl_sp)
                        case _:
                            star_pv_out = spv0
            case _:
                pass
    elif vex0[1].is_valid():
        star_tl_tid = vex0[1]
    if star_tl_tid.is_valid():
        if case .some(tl_tup) = _extract_struct_type_and_params(
            dm.arenas.types, star_tl_tid
        ):
            var tl_sd_u = unwrap_import_decl_fast(dm, tl_tup[0])
            if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                tl_sd_u,
                dm.arenas.decls,
                dm.arenas.interner,
                StdSymbolKind.type_list,
            ):
                var tlpv = dm.arenas.types.param_slice_view(tl_tup[1])
                var tl_vpe = tlpv[1] if len(tlpv) >= 2 else (
                    tlpv[0] if len(tlpv) == 1 else ParamExprId.INVALID
                )
                if tl_vpe.is_valid():
                    var tlu = unwrap_upcast_downcast_pe(dm, tl_vpe)
                    if tlu.is_valid() and Int(tlu.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.param_list_val(pt, psp)) = (
                            dm.arenas.param_exprs.nodes[Int(tlu.raw)]
                        ):
                            star_pv_out = PValue.param_list_val(pt, psp)
                        else:
                            star_pv_out = PValue.symbolic_param_expr(tlu)
    if not star_pv_out and star_tl_tid.is_valid():
        var stlc = pre_align_param(star_tl_tid, dm.arenas.types)
        if stlc.is_valid() and Int(stlc.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(stlc).kind:
                case .param_decl_type(pd_tl):
                    if dm.arenas.decls.is_valid_id(pd_tl):
                        star_pv_out = PValue.symbolic_param_expr(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(pd_tl, star_tl_tid)
                            )
                        )
                case .param_index_type(dep_tl, ix_tl):
                    star_pv_out = PValue.symbolic_param_expr(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_index_ref(
                                dep_tl, ix_tl, star_tl_tid
                            )
                        )
                    )
                case .type_projection(_, md_tl, pe_tl):
                    if pe_tl.is_valid():
                        star_pv_out = PValue.symbolic_param_expr(pe_tl)
                    elif dm.arenas.decls.is_valid_id(md_tl):
                        star_pv_out = PValue.symbolic_param_expr(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(md_tl, star_tl_tid)
                            )
                        )
                case _:
                    pass
    return star_pv_out


def _extract_bound_origin_id_from_pval(
    pv: PValue, dm: DeclMaterializer, depth: Int = 0
) -> OriginId:
    """Extracts a bound `OriginId` from `origin_val`, `struct_val` (`Origin`),
    or `symbolic_param_expr` wrapping a constant value."""
    if depth > 6:
        return OriginId.INVALID
    match pv:
        case .origin_val(oid):
            if oid.is_valid() and Int(oid.raw) < Int(dm.arenas.origins.count()):
                return oid
        case .struct_val(stid, fspan):
            var stc = pre_align_param(stid, dm.arenas.types)
            if stc.is_valid() and Int(stc.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(_, pspan) = dm.arenas.types.get(stc).kind:
                    var pv_s = dm.arenas.types.param_slice_view(pspan)
                    for k in range(len(pv_s)):
                        var pe = unwrap_upcast_downcast_pe(dm, pv_s[k])
                        if pe.is_valid() and Int(pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(ppv) = dm.arenas.param_exprs.nodes[
                                Int(pe.raw)
                            ]:
                                var oid_p = _extract_bound_origin_id_from_pval(
                                    ppv, dm, depth + 1
                                )
                                if oid_p.is_valid():
                                    return oid_p
            var flds = dm.arenas.param_exprs._snapshot_args(fspan)
            for fi in range(len(flds)):
                var fpe = unwrap_upcast_downcast_pe(dm, flds[fi])
                if fpe.is_valid() and Int(fpe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(fpv) = dm.arenas.param_exprs.nodes[
                        Int(fpe.raw)
                    ]:
                        var oid_f = _extract_bound_origin_id_from_pval(
                            fpv, dm, depth + 1
                        )
                        if oid_f.is_valid():
                            return oid_f
        case .symbolic_param_expr(spe):
            var u_spe = unwrap_upcast_downcast_pe(dm, spe)
            if u_spe.is_valid() and Int(u_spe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(spv) = dm.arenas.param_exprs.nodes[
                    Int(u_spe.raw)
                ]:
                    return _extract_bound_origin_id_from_pval(
                        spv, dm, depth + 1
                    )
        case _:
            pass
    return OriginId.INVALID


def _origin_is_checkable_for_covers(
    dm: DeclMaterializer, oid: OriginId, depth: Int = 0
) -> Bool:
    """Returns `True` iff `oid` is a valid concrete tracked origin suitable for
    `OriginArena.covers` validation (skipping invalid, untracked, any, static,
    comptime, and parametric origin nodes so generic/stdlib calls stay FP-free).
    """
    if (
        depth > 8
        or not oid.is_valid()
        or Int(oid.raw) >= Int(dm.arenas.origins.count())
    ):
        return False
    match dm.arenas.origins.get(oid):
        case .untracked_origin(_) | .any_origin(_) | .param_index_ref(
            _, _, _
        ) | .implicit_origin_ref(_, _, _) | .witness_origin(
            _, _, _, _
        ) | .static_origin(
            _
        ) | .comptime_origin(
            _
        ):
            return False
        case .param_decl_ref(d, _):
            if not dm.arenas.decls.is_valid_id(d):
                return False
            return dm.arenas.decls.get_entry(d).kind != DeclKind.param_decl
        case .origin_mut_cast(_, inner):
            return _origin_is_checkable_for_covers(dm, inner, depth + 1)
        case .origin_subtree(base, _):
            return _origin_is_checkable_for_covers(dm, base, depth + 1)
        case .origin_field(base, _, _, _):
            return _origin_is_checkable_for_covers(dm, base, depth + 1)
        case .origin_element(base, _, _):
            return _origin_is_checkable_for_covers(dm, base, depth + 1)
        case .interior_origin(base, _, _):
            return _origin_is_checkable_for_covers(dm, base, depth + 1)
        case .origin_union(span, _):
            var members = dm.arenas.origins.snapshot_union_ids(span)
            if len(members) == 0:
                return False
            for i in range(len(members)):
                if not _origin_is_checkable_for_covers(
                    dm, members[i], depth + 1
                ):
                    return False
            return True


def _origin_is_static_sema(dm: DeclMaterializer, oid_in: OriginId) -> Bool:
    """True when `oid_in` is rooted at `static_origin(_)` (including
    `ImmStaticOrigin = origin_field(static_origin(imm), "__constants__")`).
    """
    var cur = oid_in
    var steps = 0
    while (
        steps < 16
        and cur.is_valid()
        and Int(cur.raw) < Int(dm.arenas.origins.count())
    ):
        steps += 1
        var st = dm.arenas.origins.strip_mut_cast(cur)
        if not st.is_valid() or Int(st.raw) >= Int(dm.arenas.origins.count()):
            return False
        match dm.arenas.origins.get(st):
            case .static_origin(_):
                return True
            case (
                .origin_field(base, _, _, _)
                | .origin_element(base, _, _)
                | .origin_subtree(base, _)
                | .interior_origin(base, _, _)
            ):
                cur = base
            case .param_decl_ref(pd, _):
                return StdSymbols.is_static_origin_kind(
                    dm.arenas.std_symbols.kind_of_decl(pd)
                )
            case _:
                return False
    return False


def _bind_origin_slot_from_ref_type(
    oe: OriginId,
    conv: ArgConvention,
    is_mojoc: Bool,
    a_cv: CValue,
    needs_struct_inf: Bool,
    n_s: Int,
    mut active_slots: List[ParamInfSlot],
    active_env: ParamMatcherEnv,
    mut dm: DeclMaterializer,
    allow_imm_defer: Bool = False,
) -> Tuple[Bool, Bool, Int]:
    """Binds or validates an origin slot referenced by `!lit.ref<inner, oe>` and
    enforces `MutOrigin`/`Origin[mut=True]`/`ArgConvention.mut` mutability and
    `OriginArena.covers` containment (`07` §3.1).
    Returns `(ok, needs_implicit_origin_pbind, deferred_mut_ref_slot)` where
    `needs_implicit_origin_pbind` is `True` for `.mojo` source `ref` args whose
    implicit origin parameter is not explicitly represented in `params_span`
    (`05` §6.1), and `deferred_mut_ref_slot >= 0` when a single-candidate
    inferred `ref[o: MutOrigin]` call defers mutability checking to Phase 5
    (`E-MUTATE-IMMUTABLE`)."""
    if not oe.is_valid() or Int(oe.raw) >= Int(dm.arenas.origins.count()):
        return (True, (not is_mojoc) and conv == ArgConvention.ref_arg, -1)
    var o_slot_idx = -1
    var oe_is_param_ref = False
    var oe_stripped = dm.arenas.origins.strip_mut_cast(oe)
    if not oe_stripped.is_valid() or Int(oe_stripped.raw) >= Int(
        dm.arenas.origins.count()
    ):
        oe_stripped = oe
    match dm.arenas.origins.get(oe_stripped):
        case .param_decl_ref(o_pd, _):
            if (
                dm.arenas.decls.is_valid_id(o_pd)
                and dm.arenas.decls.get_entry(o_pd).kind == DeclKind.param_decl
            ):
                oe_is_param_ref = True
            for osi in range(len(active_slots)):
                if case .some(spd) = active_env.implicit_param_decls.find(
                    UInt32(osi)
                ):
                    if spd == o_pd:
                        o_slot_idx = osi
                        oe_is_param_ref = True
                        break
        case .param_index_ref(o_dep, o_idx, _):
            oe_is_param_ref = True
            if needs_struct_inf:
                var cand_si = n_s + Int(o_idx) if o_dep == 0 else (
                    Int(o_idx) if o_dep == 1 else -1
                )
                if cand_si >= 0 and cand_si < len(active_slots):
                    o_slot_idx = cand_si
            elif o_dep == 0:
                var cand_si = Int(o_idx)
                if cand_si >= 0 and cand_si < len(active_slots):
                    o_slot_idx = cand_si
        case _:
            pass
    if o_slot_idx < 0 and _origin_is_static_sema(dm, oe):
        # `ref[ImmStaticOrigin] value: T` (e.g. `StringSpan.__init__(out self: StaticString,
        # ref[ImmStaticOrigin] value: String)`) requires a comptime / static-origin argument.
        if not a_cv.is_comptime:
            var is_arg_static = _origin_is_static_sema(dm, a_cv.origin)
            if (
                not is_arg_static
                and a_cv.origin.is_valid()
                and Int(a_cv.origin.raw) < Int(dm.arenas.origins.count())
            ):
                var ao_st = dm.arenas.origins.strip_mut_cast(a_cv.origin)
                if ao_st.is_valid() and Int(ao_st.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    if case .any_origin(_) | .comptime_origin(_) = (
                        dm.arenas.origins.get(ao_st)
                    ):
                        is_arg_static = True
            if not is_arg_static:
                return (False, False, -1)
    var oe_forces_imm = (
        dm.arenas.origins.mutability_of(oe) == OriginMutability.imm()
    )
    var deferred_slot = -1
    if (
        o_slot_idx >= 0
        and active_slots[o_slot_idx].state == ParamSlotState.unbound
    ):
        var arg_is_mut = is_mutable_lvalue_cvalue(dm, a_cv)
        var o_req_mut = False
        if case .some(om_b) = extract_origin_mut_from_type(
            dm, active_slots[o_slot_idx].spec.base.type_id
        ):
            o_req_mut = om_b
        if o_req_mut and not oe_forces_imm and not arg_is_mut:
            if not allow_imm_defer:
                return (False, False, -1)
            deferred_slot = o_slot_idx
        var arg_oid = a_cv.origin
        if not arg_oid.is_valid():
            arg_oid = dm.arenas.origins.intern_untracked_origin(
                OriginMutability.mut() if arg_is_mut else OriginMutability.imm()
            )
        active_slots[o_slot_idx].value = PValue.origin_val(arg_oid)
        active_slots[o_slot_idx].state = ParamSlotState.bound_inferred
        # If this origin param's type depends on an unbound `mut: Bool` slot
        # (e.g. `Span.__init__[list_origin: Origin[mut=Self.mut], //]`), bind
        # that `mut` slot from the argument's origin mutability.
        var o_st = pre_align_param(
            active_slots[o_slot_idx].spec.base.type_id, dm.arenas.types
        )
        if o_st.is_valid() and Int(o_st.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(o_sd_r, o_psp) = dm.arenas.types.get(
                o_st
            ).kind:
                var o_sd_u = unwrap_import_decl_fast(dm, o_sd_r)
                if (
                    dm.arenas.std_symbols.is_kind(o_sd_u, StdSymbolKind.origin)
                    and not o_psp.is_empty()
                ):
                    var o_pv = dm.arenas.types.param_slice_view(o_psp)
                    var mut_pe = unwrap_upcast_downcast_pe(dm, o_pv[0])
                    var mut_slot_idx = -1
                    if mut_pe.is_valid() and Int(mut_pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(mut_pe.raw)]:
                            case .param_decl_ref(m_pd, _):
                                for msi in range(len(active_slots)):
                                    if case .some(mpd) = (
                                        active_env.implicit_param_decls.find(
                                            UInt32(msi)
                                        )
                                    ):
                                        if mpd == m_pd:
                                            mut_slot_idx = msi
                                            break
                            case .param_index_ref(m_dep, m_idx, _):
                                if needs_struct_inf:
                                    var c_msi = n_s + Int(
                                        m_idx
                                    ) if m_dep == 0 else (
                                        Int(m_idx) if m_dep == 1 else -1
                                    )
                                    if c_msi >= 0 and c_msi < len(active_slots):
                                        mut_slot_idx = c_msi
                                elif m_dep == 0 and Int(m_idx) < len(
                                    active_slots
                                ):
                                    mut_slot_idx = Int(m_idx)
                            case _:
                                pass
                    if (
                        mut_slot_idx >= 0
                        and active_slots[mut_slot_idx].state
                        == ParamSlotState.unbound
                    ):
                        var om_arg = dm.arenas.origins.mutability_of(arg_oid)
                        if (
                            om_arg == OriginMutability.mut()
                            or om_arg == OriginMutability.imm()
                        ):
                            active_slots[mut_slot_idx].value = PValue.bool_val(
                                om_arg == OriginMutability.mut()
                            )
                            active_slots[
                                mut_slot_idx
                            ].state = ParamSlotState.bound_inferred
                        elif case .parametric(mpe_arg) = om_arg:
                            active_slots[
                                mut_slot_idx
                            ].value = PValue.symbolic_param_expr(mpe_arg)
                            active_slots[
                                mut_slot_idx
                            ].state = ParamSlotState.bound_inferred
    elif o_slot_idx >= 0:
        var arg_is_mut = is_mutable_lvalue_cvalue(dm, a_cv)
        var o_req_mut = False
        var o_req_imm = False
        if case .some(om_b) = extract_origin_mut_from_type(
            dm, active_slots[o_slot_idx].spec.base.type_id
        ):
            if om_b:
                o_req_mut = True
            else:
                o_req_imm = True
        var bound_oid = OriginId.INVALID
        var bound_mut_opt = Optional[Bool](None)
        if case .some(bv) = active_slots[o_slot_idx].value:
            bound_oid = _extract_bound_origin_id_from_pval(bv, dm)
            if case .struct_val(bst, _) = bv:
                bound_mut_opt = extract_origin_mut_from_type(dm, bst)
            elif case .symbolic_param_expr(bspe) = bv:
                bound_mut_opt = extract_origin_mut_from_pe(dm, bspe)
        var eff_req_mut = False
        if not o_req_imm and not oe_forces_imm:
            if o_req_mut:
                eff_req_mut = True
            elif case .some(bm) = bound_mut_opt:
                eff_req_mut = bm
            elif bound_oid.is_valid() and Int(bound_oid.raw) < Int(
                dm.arenas.origins.count()
            ):
                eff_req_mut = (
                    dm.arenas.origins.mutability_of(bound_oid)
                    == OriginMutability.mut()
                )
        if eff_req_mut and not arg_is_mut:
            return (False, False, -1)
        if _origin_is_checkable_for_covers(dm, bound_oid):
            if _origin_is_checkable_for_covers(dm, a_cv.origin):
                if not dm.arenas.origins.covers_readonly(
                    bound_oid, a_cv.origin
                ):
                    return (False, False, -1)
            elif a_cv.category == ValueCategory.rvalue:
                return (False, False, -1)
    if (
        dm.arenas.origins.mutability_of(oe) == OriginMutability.mut()
        and conv == ArgConvention.mut
        and not is_mutable_lvalue_cvalue(dm, a_cv)
    ):
        return (False, False, -1)
    var needs_imp_origin = (
        (not is_mojoc)
        and conv == ArgConvention.ref_arg
        and not oe_is_param_ref
        and not _origin_is_static_sema(dm, oe)
    )
    return (True, needs_imp_origin, deferred_slot)


def _eval_dependent_mojo_source_tuple_arg(
    fd: DeclId,
    target_asym: UInt32,
    ai: Int,
    active_slots: List[ParamInfSlot],
    active_env: ParamMatcherEnv,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> TypeId:
    """Evaluates dependent `mojo_source` parametric Tuple arg types
    (e.g. `Tuple[*Args.map[ToPtr]()]`, `MOCO-4635`)."""
    if case .some(fd_ref) = dm.decl_ast_ref.find(fd):
        var fd_fid = fd_ref[0]
        var fd_sid = fd_ref[1]
        if dm.files.has_file(fd_fid):
            var fd_ast_idx = dm.files.entries[Int(fd_fid.raw)].ast_idx
            if fd_ast_idx != 0xFFFF_FFFF and Int(fd_ast_idx) < len(
                dm.files.asts
            ):
                if case .def_decl(fd_dd_idx) = (
                    dm.files.asts[Int(fd_ast_idx)].get_stmt(fd_sid).kind
                ):
                    var fd_dd = dm.files.asts[Int(fd_ast_idx)].get_def_decl(
                        fd_dd_idx
                    )
                    var fd_av = dm.files.asts[Int(fd_ast_idx)].view_params(
                        fd_dd.sig.args
                    )
                    var ast_arg_te = ExprId.INVALID
                    for fai in range(len(fd_av)):
                        if (
                            target_asym != 0
                            and fd_av[fai].name_sym == target_asym
                        ):
                            ast_arg_te = fd_av[fai].type_expr
                            break
                    if not ast_arg_te.is_valid() and ai < len(fd_av):
                        ast_arg_te = fd_av[ai].type_expr
                    if ast_arg_te.is_valid():
                        var fd_sc = dm.arenas.decls.get_entry(fd).scope
                        if dm.arenas.decls.has_signature(fd):
                            var fms = dm.arenas.decls.get_signature(
                                fd
                            ).members_scope
                            if fms.is_valid():
                                fd_sc = fms
                        var ev_fr = solver.eval_ctx.push_frame()
                        for bfi_e in range(len(active_slots)):
                            if (
                                active_slots[bfi_e].state
                                != ParamSlotState.unbound
                            ):
                                if case .some(bpv_e) = active_slots[
                                    bfi_e
                                ].value:
                                    var bsym_e = active_slots[
                                        bfi_e
                                    ].spec.base.name_sym
                                    if bsym_e != 0:
                                        solver.eval_ctx.bind_local(
                                            bsym_e, bpv_e
                                        )
                                    if case .some(bpd_e) = (
                                        active_env.implicit_param_decls.find(
                                            UInt32(bfi_e)
                                        )
                                    ):
                                        solver.eval_ctx.bind_decl(bpd_e, bpv_e)
                        var tmp_cf_dep = ComptimeCFContext(
                            solver.defines.copy(), solver.target.copy()
                        )
                        var dep_ct_tok = (
                            solver.eval_ctx.begin_speculative_diags()
                        )
                        var dep_er = eval_comptime_ast_expr(
                            fd_fid,
                            fd_ast_idx,
                            ast_arg_te,
                            fd_sc,
                            dm,
                            diag,
                            solver.eval_ctx,
                            tmp_cf_dep,
                            require_comptime=False,
                            is_unevaluated=True,
                        )
                        solver.eval_ctx.discard_speculative_diags(
                            dep_ct_tok, diag
                        )
                        solver.eval_ctx.end_speculative_diags(
                            dep_ct_tok, diag, commit=False
                        )
                        solver.eval_ctx.pop_frame(ev_fr)
                        if dep_er.kind != EvalOutcomeKind.error_poisoned:
                            var dep_tv = TypeId.INVALID
                            match dep_er.value:
                                case .type_val(dtv) | .singleton_val(dtv):
                                    dep_tv = dtv
                                case _:
                                    pass
                            if (
                                dep_tv.is_valid()
                                and not dm.arenas.types.is_error_type(dep_tv)
                                and not is_parametric_tuple_type(dm, dep_tv)
                            ):
                                return dep_tv
    return TypeId.INVALID


def _make_f64_simd_type(mut dm: DeclMaterializer) -> TypeId:
    var f64_dt = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.dtype_val(UInt16(13)))
    )
    var f64_w = dm.arenas.param_exprs.intern(
        ParamExprNode.value(
            PValue.int_val(
                1, dm.arenas.types.intern(TypeKind.mlir_index_type())
            )
        )
    )
    return dm.arenas.types.intern(TypeKind.simd_type(f64_dt, f64_w))


def _is_float_literal_type_ov(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .pop_float_literal_type():
            return True
        case .struct_type(lsd_r, _):
            var lsd = unwrap_import_decl_fast(dm, lsd_r)
            return dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                lsd,
                dm.arenas.decls,
                dm.arenas.interner,
                StdSymbolKind.float_literal,
            )
        case _:
            return False


def _record_or_update_imp_check(
    mut cand_imp_checks: List[ArgConvStep],
    imp_check_idx: Int,
    var entry: ArgConvStep,
    delta_cost: UInt32,
) -> UInt32:
    if imp_check_idx >= 0 and imp_check_idx < len(cand_imp_checks):
        cand_imp_checks[imp_check_idx] = entry^
        return UInt32(0)
    cand_imp_checks.append(entry^)
    return delta_cost


def _find_slot_idx_in_active_env(
    decl: DeclId,
    active_slots: List[ParamInfSlot],
    active_env: ParamMatcherEnv,
    dm: DeclMaterializer,
    match_by_name: Bool = False,
) -> Int:
    if not decl.is_valid():
        return -1
    var want_sym: UInt32 = dm.arenas.decls.get_entry(decl).name_sym if (
        match_by_name and dm.arenas.decls.is_valid_id(decl)
    ) else 0
    for si in range(len(active_slots)):
        if case .some(sd) = active_env.implicit_param_decls.find(UInt32(si)):
            if sd == decl:
                return si
        if want_sym != 0 and active_slots[si].spec.base.name_sym == want_sym:
            return si
    return -1


def _is_param_list_get_type_proj_ov(dm: DeclMaterializer, tc: TypeId) -> Bool:
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .type_projection(tp_b, tp_md, tp_pe) = dm.arenas.types.get(tc).kind:
        if (
            not tp_b.is_valid()
            and not tp_md.is_valid()
            and tp_pe.is_valid()
            and Int(tp_pe.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            var pe_c = tp_pe
            if case .value(.symbolic_param_expr(spe_c)) = (
                dm.arenas.param_exprs.nodes[Int(pe_c.raw)]
            ):
                if spe_c.is_valid() and Int(spe_c.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    pe_c = spe_c
            if case .param_list_get(_, _, _) = dm.arenas.param_exprs.nodes[
                Int(pe_c.raw)
            ]:
                return True
    return False


def _is_sym_head_type_ov(dm: DeclMaterializer, tc: TypeId) -> Bool:
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(tc).kind:
        case (
            .type_projection(_, _, _)
            | .type_type()
            | .mlir_deferred_type(_)
            | .param_index_type(_, _)
        ):
            return True
        case _:
            return False


def _record_matched_imp_check(
    exp_t: TypeId,
    src_cv: CValue,
    num_imp: UInt32,
    imp_check_idx: Int,
    mut cand_imp_checks: List[ArgConvStep],
    dm: DeclMaterializer,
    var captured_step: Optional[ArgConvStep] = None,
) -> UInt32:
    if _unpack_fn_or_generator_sig(
        dm.arenas.types, pre_align_param(exp_t, dm.arenas.types)
    ):
        return num_imp
    var step = captured_step.take() if captured_step else ArgConvStep(
        src_cv.copy(), exp_t
    )
    return _record_or_update_imp_check(
        cand_imp_checks, imp_check_idx, step^, num_imp
    )


def _subst_trait_self_in_pe_rec(
    pe: ParamExprId,
    trait_decl: DeclId,
    tr_self_decls: List[DeclId],
    eff_self_tid: TypeId,
    mut dm: DeclMaterializer,
    depth: Int = 0,
) -> ParamExprId:
    """Replaces trait `Self` (`param_decl_ref`, `param_decl_type`, or
    `trait_type(trait_decl)`) with `make_type(eff_self_tid)` inside a default
    parameter `ParamExprId` (e.g. `conforms_to(Self, Output)`)."""
    if (
        depth > 16
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return pe
    var nk = dm.arenas.param_exprs.nodes[Int(pe.raw)]
    match nk:
        case .param_decl_ref(pd, _):
            for i in range(len(tr_self_decls)):
                if tr_self_decls[i] == pd:
                    return dm.arenas.param_exprs.make_type(eff_self_tid)
            return pe
        case .value(.type_val(tv)) | .value(.singleton_val(tv)) | .type_param(
            tv, _
        ):
            var tc = pre_align_param(tv, dm.arenas.types)
            if tc.is_valid() and Int(tc.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(tc).kind:
                    case .param_decl_type(pd):
                        for i in range(len(tr_self_decls)):
                            if tr_self_decls[i] == pd:
                                return dm.arenas.param_exprs.make_type(
                                    eff_self_tid
                                )
                    case .trait_type(tr):
                        if tr.is_valid() and Int(tr.raw) < Int(
                            dm.arenas.traits.count()
                        ):
                            if (
                                unwrap_import_decl_fast(
                                    dm, dm.arenas.traits.get(tr).decl
                                )
                                == trait_decl
                            ):
                                return dm.arenas.param_exprs.make_type(
                                    eff_self_tid
                                )
                    case _:
                        pass
            return pe
        case .type_conforms_to_trait(tgt, tref):
            var ntgt = _subst_trait_self_in_pe_rec(
                tgt, trait_decl, tr_self_decls, eff_self_tid, dm, depth + 1
            )
            if ntgt == tgt:
                return pe
            return dm.arenas.param_exprs.intern(
                ParamExprNode.type_conforms_to_trait(ntgt, tref)
            )
        case .param_op(op, args_sp, rt):
            var av = dm.arenas.param_exprs._snapshot_args(args_sp)
            var nargs = List[ParamExprId](capacity=len(av))
            var changed = False
            for ai in range(len(av)):
                var na = _subst_trait_self_in_pe_rec(
                    av[ai],
                    trait_decl,
                    tr_self_decls,
                    eff_self_tid,
                    dm,
                    depth + 1,
                )
                if na != av[ai]:
                    changed = True
                nargs.append(na)
            if not changed:
                return pe
            return dm.arenas.param_exprs.intern(
                ParamExprNode.param_op(
                    op,
                    dm.arenas.param_exprs.push_args(ImmSpan(nargs)),
                    rt,
                )
            )
        case .struct_extract_named(b, ms, rt):
            var nb = _subst_trait_self_in_pe_rec(
                b, trait_decl, tr_self_decls, eff_self_tid, dm, depth + 1
            )
            if nb == b:
                return pe
            return dm.arenas.param_exprs.intern(
                ParamExprNode.struct_extract_named(nb, ms, rt)
            )
        case _:
            return pe


def _init_param_slots_from_assign(
    target_decl: DeclId,
    pspecs: List[M3FnParamSpec],
    mut exp_vals: List[Optional[PValue]],
    exp_exprs: List[ExprId],
    exp_types: List[TypeId],
    exp_holes: List[Bool],
    slot_operand_indices: List[List[Int]],
    explicit_ops: ImmSpan[CallOperand, _],
    allow_variadic_pack: Bool,
    allow_star_unpack: Bool,
    require_has_expr_for_defer: Bool,
    sub_struct_for_fn: Bool,
    struct_decl: DeclId,
    cur_eff_self_tid: TypeId,
    eff_struct_pspan: SliceSpan,
    mut slots: List[ParamInfSlot],
    mut env: ParamMatcherEnv,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Unified parameter-slot initialization for struct params, fn params, and `@fieldwise_init`.
    """
    var n = len(pspecs)
    var pdecls_v = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(target_decl).param_decls
    )
    var pdecls = List[DeclId](capacity=len(pdecls_v))
    for i in range(len(pdecls_v)):
        pdecls.append(pdecls_v[i])
    for i in range(n):
        var eff_spec = pspecs[i]
        if (
            sub_struct_for_fn
            and dm.arenas.decls.is_valid_id(struct_decl)
            and cur_eff_self_tid.is_valid()
        ):
            var sub_pt = _substitute_type_with_struct_and_fn(
                eff_spec.base.type_id,
                cur_eff_self_tid,
                struct_decl,
                eff_struct_pspan,
                target_decl,
                List[ParamExprId](),
                dm,
                diag,
                call_span,
                fn_scope_resolved=False,
            )
            eff_spec.base.type_id = resolve_type_projection_sema(
                subst_mojoc_base_type_params(sub_pt, cur_eff_self_tid, dm),
                solver,
                dm,
                diag,
                call_span,
            )
        slots.append(ParamInfSlot.empty(eff_spec))
        if i < len(pdecls):
            env.implicit_param_decls[UInt32(i)] = pdecls[i]
            env.slot_param_exprs[UInt32(i)] = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(pdecls[i], eff_spec.base.type_id)
            )
        else:
            env.slot_param_exprs[UInt32(i)] = dm.arenas.param_exprs.intern(
                ParamExprNode.param_index_ref(
                    0, UInt16(i), eff_spec.base.type_id
                )
            )
        if eff_spec.base.has_default and eff_spec.base.default_expr.is_valid():
            var def_pe = normalize_mojo_source_default_string_pe(
                dm, diag, target_decl, eff_spec.base.default_expr
            )
            if (
                sub_struct_for_fn
                and dm.arenas.decls.is_valid_id(struct_decl)
                and not eff_struct_pspan.is_empty()
            ):
                var smaps_def = _build_subst_maps_for_struct_and_fn(
                    struct_decl,
                    eff_struct_pspan,
                    DeclId.INVALID,
                    List[ParamExprId](),
                    dm,
                    diag,
                )
                if len(smaps_def[1]) > 0:
                    def_pe = subst_decl_refs_in_pe(
                        def_pe,
                        smaps_def[1],
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        fold_ops=True,
                        unwrap_upcast=False,
                    )
                if (
                    def_pe.is_valid()
                    and Int(def_pe.raw) < len(dm.arenas.param_exprs.nodes)
                    and len(smaps_def[0]) > 0
                ):
                    if case .param_index_ref(
                        dp_def, idx_def, _
                    ) = dm.arenas.param_exprs.nodes[Int(def_pe.raw)]:
                        if (
                            dp_def == 1
                            and Int(idx_def) < len(smaps_def[0])
                            and smaps_def[0][Int(idx_def)].is_valid()
                        ):
                            def_pe = smaps_def[0][Int(idx_def)]
            if (
                sub_struct_for_fn
                and cur_eff_self_tid.is_valid()
                and dm.arenas.decls.is_valid_id(target_decl)
            ):
                var t_parent_def = unwrap_import_decl_fast(
                    dm, dm.arenas.decls.get_entry(target_decl).parent_decl
                )
                if (
                    dm.arenas.decls.is_valid_id(t_parent_def)
                    and dm.arenas.decls.get_entry(t_parent_def).kind
                    == DeclKind.trait_decl
                    and dm.arenas.decls.has_signature(t_parent_def)
                ):
                    var tr_ms_def = dm.arenas.decls.get_signature(
                        t_parent_def
                    ).members_scope
                    if tr_ms_def.is_valid():
                        var tr_sh_def = dm.arenas.scopes.lookup_local(
                            tr_ms_def, StringInterner.SYM_SELF_TYPE
                        )
                        if len(tr_sh_def) > 0:
                            var eff_self_c = pre_align_param(
                                cur_eff_self_tid, dm.arenas.types
                            )
                            if eff_self_c.is_valid() and Int(
                                eff_self_c.raw
                            ) < Int(dm.arenas.types.count()):
                                if case .ref_type(es_in, _, _) = (
                                    dm.arenas.types.get(eff_self_c).kind
                                ):
                                    eff_self_c = pre_align_param(
                                        es_in, dm.arenas.types
                                    )
                            var tr_self_map = Dict[DeclId, ParamExprId]()
                            var eff_self_pe = dm.arenas.param_exprs.make_type(
                                eff_self_c
                            )
                            for shi in range(len(tr_sh_def)):
                                tr_self_map[tr_sh_def[shi]] = eff_self_pe
                            def_pe = _subst_trait_self_in_pe_rec(
                                def_pe,
                                t_parent_def,
                                tr_sh_def,
                                eff_self_c,
                                dm,
                            )
                            def_pe = subst_decl_refs_in_pe(
                                def_pe,
                                tr_self_map,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                dm.arenas.constraints,
                                fold_ops=True,
                                unwrap_upcast=False,
                            )
                            var ev_tr_def = eval_param_expr_with_inliner(
                                def_pe,
                                solver.eval_ctx,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                solver.inliner,
                                diag,
                                call_span,
                                emit_div_zero_error=False,
                            )
                            if ev_tr_def.kind == EvalOutcomeKind.folded:
                                def_pe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(ev_tr_def.value)
                                )
            env.symbolic_defaults[UInt32(i)] = def_pe
    for i in range(n):
        var is_ell_exp = False
        var is_wild_discard = False
        if i < len(exp_vals):
            if case .some(.ellipsis_val()) = exp_vals[i]:
                is_ell_exp = True
        if not is_ell_exp and i < len(exp_exprs) and exp_exprs[i].is_valid():
            if call_span.file.is_valid() and dm.files.has_file(call_span.file):
                var w_aidx = dm.files.entries[Int(call_span.file.raw)].ast_idx
                if (
                    w_aidx != 0xFFFF_FFFF
                    and Int(w_aidx) < len(dm.files.asts)
                    and Int(exp_exprs[i].raw)
                    < Int(dm.files.asts[Int(w_aidx)].exprs.count())
                ):
                    var w_u = dm.files.asts[Int(w_aidx)].unwrap_parens(
                        exp_exprs[i]
                    )
                    if w_u.is_valid() and Int(w_u.raw) < Int(
                        dm.files.asts[Int(w_aidx)].exprs.count()
                    ):
                        var w_k = dm.files.asts[Int(w_aidx)].get_expr(w_u).kind
                        if case .discard_lit() = w_k:
                            is_wild_discard = True
                        elif case .decl_ref(w_sym, _) = w_k:
                            if w_sym == StringInterner.SYM_WILDCARD:
                                is_wild_discard = True
        if (i < len(exp_holes) and exp_holes[i]) or is_ell_exp:
            slots[i].explicitly_unbound = True
            continue
        if is_wild_discard:
            continue
        var has_val = i < len(exp_vals) and exp_vals[i].__bool__()
        var has_expr = i < len(exp_exprs) and exp_exprs[i].is_valid()
        if has_val or has_expr:
            var need_defer = (
                not require_has_expr_for_defer or has_expr
            ) and not env.dependencies_resolved_in_arena(
                slots[i].spec.base.type_id,
                ImmSpan(slots),
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
            )
            if need_defer:
                slots[i].state = ParamSlotState.deferred_explicit
                if i < len(exp_exprs):
                    slots[i].deferred_expr = exp_exprs[i]
                if i < len(exp_types):
                    slots[i].deferred_type = exp_types[i]
            elif i < len(exp_vals):
                if case .some(v_raw) = exp_vals[i]:
                    var v = v_raw
                    if case .some(req_om_i) = extract_origin_mut_from_type(
                        dm, slots[i].spec.base.type_id
                    ):
                        if not req_om_i:
                            if case .some(
                                e_oid_i
                            ) = extract_origin_id_from_pval(v, dm):
                                if (
                                    dm.arenas.origins.mutability_of(e_oid_i)
                                    == OriginMutability.mut()
                                ):
                                    v = PValue.origin_val(
                                        dm.arenas.origins.intern_mut_cast(
                                            e_oid_i, OriginMutability.imm()
                                        )
                                    )
                    slots[i].value = v
                    slots[i].state = ParamSlotState.bound_explicit
        elif (
            allow_variadic_pack
            and (
                pspecs[i].passing_mode == ParamPassingMode.variadic_types
                or pspecs[i].passing_mode == ParamPassingMode.variadic_vals
            )
            and i < len(slot_operand_indices)
            and len(slot_operand_indices[i]) > 0
        ):
            ref v_idxs = slot_operand_indices[i]
            var v_star_bound = False
            if allow_star_unpack and len(v_idxs) == 1:
                var oi0 = v_idxs[0]
                if (
                    oi0 >= 0
                    and oi0 < len(explicit_ops)
                    and explicit_ops[oi0].unpack_style
                    == ArgUnpackStyle.star_args
                ):
                    if case .some(sp_fin) = _try_bind_star_variadic_param_slot(
                        explicit_ops[oi0], dm, solver
                    ):
                        slots[i].value = sp_fin
                        slots[i].state = ParamSlotState.bound_explicit
                        if i < len(exp_vals):
                            exp_vals[i] = sp_fin
                        v_star_bound = True
            if not v_star_bound:
                var v_pes = List[ParamExprId](capacity=len(v_idxs))
                var all_v_ok = True
                for vi in range(len(v_idxs)):
                    var voi = v_idxs[vi]
                    if voi < 0 or voi >= len(explicit_ops):
                        all_v_ok = False
                        break
                    var vex = _extract_operand_pval_and_type(
                        explicit_ops[voi], solver.m4, dm.arenas.types
                    )
                    if case .some(vpv) = vex[0]:
                        if case .error_pval(epd) = vpv:
                            if not epd.is_valid():
                                all_v_ok = False
                                break
                        var vpe_i = safe_intern_pvalue(dm, diag, vpv, call_span)
                        if (
                            explicit_ops[voi].unpack_style
                            == ArgUnpackStyle.star_args
                            and vpe_i.is_valid()
                            and Int(vpe_i.raw)
                            < len(dm.arenas.param_exprs.nodes)
                        ):
                            if case .unpacked(_) = (
                                dm.arenas.param_exprs.nodes[Int(vpe_i.raw)]
                            ):
                                pass
                            else:
                                vpe_i = dm.arenas.param_exprs.intern(
                                    ParamExprNode.unpacked(vpe_i)
                                )
                        v_pes.append(vpe_i)
                    elif (
                        allow_star_unpack
                        and pspecs[i].passing_mode
                        == ParamPassingMode.variadic_types
                        and vex[1].is_valid()
                    ):
                        v_pes.append(
                            dm.arenas.param_exprs.make_type(
                                resolve_type_projection_sema(
                                    vex[1], solver, dm, diag, call_span
                                )
                            )
                        )
                    else:
                        all_v_ok = False
                        break
                if all_v_ok and len(v_pes) == len(v_idxs):
                    slots[i].value = PValue.param_list_val(
                        slots[i].spec.base.type_id,
                        dm.arenas.param_exprs.push_args(ImmSpan(v_pes)),
                    )
                    slots[i].state = ParamSlotState.bound_explicit


def _run_staged_param_inf_with_sym_defaults(
    mut slots: List[ParamInfSlot],
    mut env: ParamMatcherEnv,
    target_decl: DeclId,
    exp_vals: ImmSpan[Optional[PValue], _],
    exp_exprs: ImmSpan[ExprId, _],
    exp_types: ImmSpan[TypeId, _],
    exp_holes: ImmSpan[Bool, _],
    binding_mode: ParamBindingMode,
    has_runtime_args: Bool,
    allow_sym_default_retry: Bool,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> ParamInfResult:
    """Unified Stage 3..6 parameter inference + symbolic default retry + alias normalization.
    """
    _resolve_deferred_explicit_slots_with_solver(
        slots, env, exp_vals, solver, dm, diag, call_span
    )
    _propagate_body_equalities(slots, env)
    var c_v = dm.arenas.decls.constraints_view(
        dm.arenas.decls.get_signature(target_decl).where_constraints
    )
    for ci in range(len(c_v)):
        env.where_constraints.append(c_v[ci])
    var pinf = run_param_inf_staged(
        diag,
        slots,
        env,
        solver.eval_ctx.assumptions,
        dm.arenas.param_exprs,
        dm.arenas.types,
        dm.arenas.origins,
        target_decl,
        exp_vals,
        exp_exprs,
        exp_types,
        exp_holes,
        binding_mode,
        solver.deferred_ctx.can_declare_implicit,
        has_runtime_args,
        dm.arenas.constraints,
    )
    if not pinf.success and allow_sym_default_retry:
        var can_sym_def = True
        var bound_any_def = False
        for si in range(len(slots)):
            if slots[si].state != ParamSlotState.unbound:
                continue
            if not slots[si].spec.base.has_default:
                can_sym_def = False
                break
            var de = slots[si].spec.base.default_expr
            if not de.is_valid():
                if case .some(spe) = env.slot_param_exprs.find(UInt32(si)):
                    de = spe
            if not de.is_valid():
                var ast_pv_opt = _try_eval_mojo_source_slot_default_ov(
                    target_decl, si, slots, solver, dm, diag, call_span
                )
                if case .some(ast_pv) = ast_pv_opt:
                    slots[si].value = ast_pv
                    slots[si].state = ParamSlotState.bound_default
                    bound_any_def = True
                    continue
                if dm.arenas.decls.is_valid_id(
                    target_decl
                ) and dm.arenas.decls.has_signature(target_decl):
                    if (
                        dm.arenas.decls.get_entry(target_decl).source_kind
                        == DeclOriginSource.mojo_source
                    ):
                        var pds_d = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_signature(
                                target_decl
                            ).param_decls
                        )
                        if si < len(pds_d) and pds_d[si].is_valid():
                            de = dm.arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(
                                    pds_d[si], slots[si].spec.base.type_id
                                )
                            )
            if not de.is_valid():
                can_sym_def = False
                break
            slots[si].value = PValue.symbolic_param_expr(de)
            slots[si].state = ParamSlotState.bound_default
            bound_any_def = True
        if can_sym_def and bound_any_def:
            pinf = run_param_inf_staged(
                diag,
                slots,
                env,
                solver.eval_ctx.assumptions,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                target_decl,
                exp_vals,
                exp_exprs,
                exp_types,
                exp_holes,
                binding_mode,
                solver.deferred_ctx.can_declare_implicit,
                has_runtime_args,
                dm.arenas.constraints,
            )
    for ri in range(len(pinf.resolved_params)):
        pinf.resolved_params[ri] = resolve_mojo_source_alias_refs_in_pe(
            dm, diag, pinf.resolved_params[ri]
        )
    return pinf^


def _all_resolved_pes_valid(pes: List[ParamExprId], expected_len: Int) -> Bool:
    if len(pes) != expected_len:
        return False
    for i in range(len(pes)):
        if not pes[i].is_valid():
            return False
    return True


def is_struct_pspan_complete_ov(
    dm: DeclMaterializer,
    n_s: Int,
    struct_pspan: SliceSpan,
    is_synthesized_fieldwise: Bool,
) -> Bool:
    var sargs_pre = dm.arenas.types.param_slice_view(struct_pspan)
    var struct_pspan_no_hole = n_s == 0 or len(sargs_pre) >= n_s
    if struct_pspan_no_hole and n_s > 0:
        for si in range(n_s):
            if not sargs_pre[si].is_valid():
                struct_pspan_no_hole = False
                break
            if Int(sargs_pre[si].raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                    Int(sargs_pre[si].raw)
                ]:
                    struct_pspan_no_hole = False
                    break
    return struct_pspan_no_hole and (
        is_synthesized_fieldwise
        or not has_symbolic_or_hole_in_pspan(dm, struct_pspan)
    )


def _try_eval_mojo_source_slot_default_ov(
    target_decl: DeclId,
    si: Int,
    slots: List[ParamInfSlot],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    cur_eff_self_tid: TypeId = TypeId.INVALID,
    struct_decl: DeclId = DeclId.INVALID,
    eff_struct_pspan: SliceSpan = SliceSpan.EMPTY,
) -> Optional[PValue]:
    """Evaluates an unlowered Mojo-source default parameter expression on a
    struct/fn/alias (e.g. `TileTensor.linear_idx_type = _get_index_type[LayoutType](address_space)`)
    binding already-resolved prior slots in a speculative `EvalContext`."""
    if (
        not dm.arenas.decls.is_valid_id(target_decl)
        or si < 0
        or si >= len(slots)
    ):
        return None
    var te = dm.arenas.decls.get_entry(target_decl).copy()
    if te.source_kind != DeclOriginSource.mojo_source:
        return None
    var ref_opt = dm.decl_ast_ref.find(target_decl)
    if not ref_opt:
        return None
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return None
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return None
    var def_expr = ExprId.INVALID
    match dm.files.asts[Int(ast_idx)].get_stmt(sid).kind:
        case .type_decl(td_i):
            var td = dm.files.asts[Int(ast_idx)].get_type_decl(td_i)
            var pv = dm.files.asts[Int(ast_idx)].view_params(td.params)
            if si < len(pv) and pv[si].default_expr.is_valid():
                def_expr = pv[si].default_expr
        case .def_decl(dd_i):
            var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_i)
            var pv = dm.files.asts[Int(ast_idx)].view_params(dd.sig.params)
            if si < len(pv) and pv[si].default_expr.is_valid():
                def_expr = pv[si].default_expr
        case _:
            return None
    if not def_expr.is_valid():
        return None
    var def_scope = te.scope
    if dm.arenas.decls.has_signature(target_decl):
        var ms = dm.arenas.decls.get_signature(target_decl).members_scope
        if ms.is_valid():
            def_scope = ms
    var pdecls = List[DeclId]()
    if dm.arenas.decls.has_signature(target_decl):
        var pdv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(target_decl).param_decls
        )
        for j in range(len(pdv)):
            pdecls.append(pdv[j])
    var tmp_ctx = EvalContext(
        EvalBudget.default_checker(), WhereAssumptionSet.empty()
    )
    var tmp_cf = ComptimeCFContext(
        DefinesTable(), _get_host_target_descriptor()
    )
    var sp_tok = tmp_ctx.begin_speculative_diags()
    var af = tmp_ctx.push_frame()
    if cur_eff_self_tid.is_valid():
        tmp_ctx.bind_local(
            StringInterner.SYM_SELF_TYPE, PValue.type_val(cur_eff_self_tid)
        )
    if (
        dm.arenas.decls.is_valid_id(struct_decl)
        and dm.arenas.decls.has_signature(struct_decl)
        and not eff_struct_pspan.is_empty()
    ):
        var spds_d = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(struct_decl).param_decls
        )
        var spds_dl = List[DeclId](capacity=len(spds_d))
        for sj in range(len(spds_d)):
            spds_dl.append(spds_d[sj])
        var spv_d = dm.arenas.types.param_slice_view(eff_struct_pspan)
        var spv_dl = List[ParamExprId](capacity=len(spv_d))
        for sj in range(len(spv_d)):
            spv_dl.append(spv_d[sj])
        for sj in range(min(len(spds_dl), len(spv_dl))):
            var sbv_d = eval_struct_param_slot_or_pe_for_comptime(
                struct_decl,
                sj,
                eff_struct_pspan,
                spv_dl[sj],
                dm,
                diag,
                tmp_ctx,
                tmp_cf,
                call_span,
            )
            tmp_ctx.bind_decl(spds_dl[sj], sbv_d)
            var ssym_d = dm.arenas.decls.get_entry(spds_dl[sj]).name_sym
            if ssym_d != 0:
                tmp_ctx.bind_local(ssym_d, sbv_d)
    for j in range(si):
        if case .some(sv_j) = slots[j].value:
            if j < len(pdecls) and pdecls[j].is_valid():
                tmp_ctx.bind_decl(pdecls[j], sv_j)
            if slots[j].spec.base.name_sym != 0:
                tmp_ctx.bind_local(slots[j].spec.base.name_sym, sv_j)
    var ev_d = eval_comptime_ast_expr(
        fid,
        ast_idx,
        def_expr,
        def_scope,
        dm,
        diag,
        tmp_ctx,
        tmp_cf,
        require_comptime=True,
    )
    tmp_ctx.pop_frame(af)
    tmp_ctx.discard_speculative_diags(sp_tok, diag)
    tmp_ctx.end_speculative_diags(sp_tok, diag, commit=False)
    if (
        ev_d.kind != EvalOutcomeKind.error_poisoned
        and tmp_cf.exec.next_opaque_fallback_id == 0
    ):
        match ev_d.value:
            case .none_val() | .error_pval(_) | .ellipsis_val():
                return None
            case .type_val(tv_d):
                if (
                    not tv_d.is_valid()
                    or dm.arenas.types.is_error_type(tv_d)
                    or tv_d == dm.arenas.types.type_type()
                ):
                    return None
                return ev_d.value
            case _:
                return ev_d.value
    return None


def infer_struct_leading_origin_mut_after_alias(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    """After Phase-3/4 alias expansion (e.g. `ImmTileTensor` / `MutTileTensor`
    -> `TileTensor[ell, dtype, Layout, origin, ...]`), infers any unresolved
    leading `infer_only` `mut: Bool` slot from a bound `Origin[mut=mut]` slot.
    """
    _ = diag
    _ = span
    return infer_struct_leading_origin_mut_pe(tid, dm)


def _variadic_pack_or_list_elt_is_mutable(
    dm: DeclMaterializer, raw_tid: TypeId
) -> Optional[Bool]:
    """For stdlib-gated `VariadicPack` or `VariadicList`, extracts the element
    mutability (`elt_is_mutable` / `is_mutable`, falling back to `origin`) by
    real parameter name. Returns `None` if not a stdlib variadic pack/list or
    if mutability is symbolic/parametric."""
    var ct = pre_align_param(raw_tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    if case .ref_type(inner, _, _) = dm.arenas.types.get(ct).kind:
        ct = pre_align_param(inner, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    if case .struct_type(vsd_raw, vps) = dm.arenas.types.get(ct).kind:
        var vsd = unwrap_import_decl_fast(dm, vsd_raw)
        var vk = dm.arenas.std_symbols.kind_of_decl(vsd)
        if (
            vk != StdSymbolKind.variadic_pack
            and vk != StdSymbolKind.variadic_list
            and vk != StdSymbolKind.variadic_list_mem
        ):
            return None
        var vpv = dm.arenas.types.param_slice_view(vps)
        if len(vpv) == 0:
            return None
        var mut_idx = -1
        var orig_idx = -1
        if dm.arenas.decls.has_signature(vsd):
            var vpds = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(vsd).param_decls
            )
            for i in range(len(vpds)):
                if i >= len(vpv) or not dm.arenas.decls.is_valid_id(vpds[i]):
                    continue
                var pnm = dm.arenas.interner.resolve_ref(
                    dm.arenas.decls.get_entry(vpds[i]).name_sym
                )
                if pnm == "elt_is_mutable" or pnm == "is_mutable":
                    mut_idx = i
                elif pnm == "origin" or pnm.startswith("origin."):
                    if orig_idx < 0:
                        orig_idx = i
            if mut_idx < 0:
                var vgp_sp = dm.arenas.decls.get_param_specs(vsd)
                if vgp_sp.is_empty():
                    var vst = pre_align_param(
                        dm.arenas.decls.get_signature(vsd).type_id,
                        dm.arenas.types,
                    )
                    if vst.is_valid() and Int(vst.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(vst).kind:
                            case .type_signature(vps_s) | .generator_type(
                                vps_s, _, _
                            ):
                                vgp_sp = vps_s
                            case _:
                                pass
                var vgps = dm.arenas.types.fn_param_slice_view(vgp_sp)
                for i in range(len(vgps)):
                    if i >= len(vpv) or vgps[i].name_sym == 0:
                        continue
                    var pnm = dm.arenas.interner.resolve_ref(vgps[i].name_sym)
                    if pnm == "elt_is_mutable" or pnm == "is_mutable":
                        mut_idx = i
                    elif pnm == "origin" or pnm.startswith("origin."):
                        if orig_idx < 0:
                            orig_idx = i
        if mut_idx >= 0 and mut_idx < len(vpv):
            if case .some(bv) = extract_bool_from_pe(dm, vpv[mut_idx]):
                return Optional[Bool](bv)
        if orig_idx >= 0 and orig_idx < len(vpv):
            if case .some(ob) = extract_origin_mut_from_pe(dm, vpv[orig_idx]):
                return Optional[Bool](ob)
    return None


def _extract_call_arg_cvalue_and_tid(
    op: CallOperand,
    expected_conv: ArgConvention,
    mut conv_cost: UInt32,
    synth_ov_pval: Bool,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[Bool, CValue, TypeId, DiagId, String]:
    """Extracts `(ok, a_cv, a_tid, fail_diag, fail_reason)` for a runtime call operand.
    """
    var ext = _extract_operand_pval_and_type(op, solver.m4, dm.arenas.types)
    if case .some(edid) = ext[2]:
        return (
            False,
            CValue(
                TypeId.INVALID,
                OriginId.INVALID,
                ValueCategory.rvalue,
                False,
                None,
            ),
            TypeId.INVALID,
            edid,
            String("poisoned argument"),
        )
    var a_cv = CValue(
        ext[1], OriginId.INVALID, ValueCategory.rvalue, False, ext[0]
    )
    var a_tid = resolve_type_projection_sema(
        ext[1], solver, dm, diag, call_span
    )
    var handled_star_pack_conv = False
    if op.unpack_style == ArgUnpackStyle.star_args and a_tid.is_valid():
        var vp_mut_opt = _variadic_pack_or_list_elt_is_mutable(dm, a_tid)
        if case .some(is_mut_vp) = vp_mut_opt:
            if expected_conv == ArgConvention.mut:
                if not is_mut_vp:
                    return (
                        False,
                        a_cv^,
                        TypeId.INVALID,
                        DiagId.INVALID,
                        String("argument convention mismatch"),
                    )
                handled_star_pack_conv = True
    if case .cvalue_idx(cvi) = op.value:
        if Int(cvi) < len(solver.m4.cvalues):
            a_cv = solver.m4.cvalues[Int(cvi)].copy()
            if not handled_star_pack_conv:
                var cr = _check_runtime_arg_convention(
                    a_cv.category, expected_conv
                )
                if not cr[0]:
                    return (
                        False,
                        a_cv^,
                        TypeId.INVALID,
                        DiagId.INVALID,
                        String("argument convention mismatch"),
                    )
                conv_cost += cr[1]
    if op.unpack_style == ArgUnpackStyle.star_args and a_tid.is_valid():
        var vl_elem = _unwrap_variadic_list_elem_type(
            dm, a_tid, include_variadic_pack=True
        )
        if vl_elem.is_valid():
            a_tid = resolve_type_projection_sema(
                vl_elem, solver, dm, diag, call_span
            )
    if not a_tid.is_valid():
        a_tid = _ov_extract_single_overload_tid(op, solver, dm, diag, call_span)
        if synth_ov_pval and a_tid.is_valid():
            a_cv = CValue(
                a_tid,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](PValue.type_val(a_tid)),
            )
    return (True, a_cv^, a_tid, DiagId.INVALID, String(""))


def _subst_active_slots_into_type(
    raw_t: TypeId,
    struct_decl: DeclId,
    n_s: Int,
    eff_fn_decl: DeclId,
    n_slots: Int,
    active_slots: List[ParamInfSlot],
    s_env: ParamMatcherEnv,
    env: ParamMatcherEnv,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> TypeId:
    var eff_n_s = min(n_s, len(active_slots))
    var cur_s = List[ParamInfSlot](capacity=eff_n_s)
    for j in range(eff_n_s):
        cur_s.append(active_slots[j].copy())
    var rem_f = len(active_slots) - eff_n_s
    var eff_n_slots = min(n_slots, rem_f) if rem_f > 0 else 0
    var cur_f = List[ParamInfSlot](capacity=eff_n_slots)
    for i in range(eff_n_slots):
        cur_f.append(active_slots[eff_n_s + i].copy())
    return _subst_slots_with_decls_and_bound(
        raw_t,
        struct_decl,
        cur_s,
        s_env,
        eff_fn_decl,
        cur_f,
        env,
        dm,
        diag,
        call_span,
    )


def _patch_trait_self_type_proj_pe(
    pe: ParamExprId,
    fn_par_tr: DeclId,
    self_val_tr: TypeId,
    mut dm: DeclMaterializer,
    depth: Int = 0,
) -> ParamExprId:
    if (
        depth > 6
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return pe
    var unwrapped = unwrap_upcast_downcast_pe(dm, pe)
    if not unwrapped.is_valid() or Int(unwrapped.raw) >= len(
        dm.arenas.param_exprs.nodes
    ):
        return pe
    match dm.arenas.param_exprs.nodes[Int(unwrapped.raw)]:
        case .value(.type_val(tv)):
            var tv_c = tv
            var ntv = _patch_trait_self_type_proj_base(
                tv_c, fn_par_tr, self_val_tr, dm, depth + 1
            )
            if ntv != tv_c:
                return dm.arenas.param_exprs.make_type(ntv)
        case .value(.singleton_val(tv)):
            var tv_c = tv
            var ntv = _patch_trait_self_type_proj_base(
                tv_c, fn_par_tr, self_val_tr, dm, depth + 1
            )
            if ntv != tv_c:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.singleton_val(ntv))
                )
        case .type_param(tv, mt_p):
            var tv_c = tv
            var mt_c = mt_p
            var ntv = _patch_trait_self_type_proj_base(
                tv_c, fn_par_tr, self_val_tr, dm, depth + 1
            )
            if ntv != tv_c:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.type_param(ntv, mt_c)
                )
        case .unpacked(in_u):
            var in_u_c = in_u
            var n_in = _patch_trait_self_type_proj_pe(
                in_u_c, fn_par_tr, self_val_tr, dm, depth + 1
            )
            if n_in != in_u_c:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.unpacked(n_in)
                )
        case .param_decl_ref(md_p, _):
            var mdu = unwrap_import_decl_fast(dm, md_p)
            if (
                dm.arenas.decls.is_valid_id(mdu)
                and dm.arenas.decls.get_entry(mdu).kind == DeclKind.alias_decl
                and unwrap_import_decl_fast(
                    dm, dm.arenas.decls.get_entry(mdu).parent_decl
                )
                == fn_par_tr
            ):
                var proj_t = dm.arenas.types.intern(
                    TypeKind.type_projection(
                        self_val_tr, mdu, ParamExprId.INVALID
                    )
                )
                return dm.arenas.param_exprs.make_type(proj_t)
        case .value(.param_list_val(el_t, pl_sp)):
            var el_c = el_t
            var pl_v = dm.arenas.param_exprs.args_view(pl_sp)
            var pl_l = List[ParamExprId](capacity=len(pl_v))
            for k in range(len(pl_v)):
                pl_l.append(pl_v[k])
            var pl_chg = False
            for k in range(len(pl_l)):
                var nk = _patch_trait_self_type_proj_pe(
                    pl_l[k], fn_par_tr, self_val_tr, dm, depth + 1
                )
                if nk != pl_l[k]:
                    pl_l[k] = nk
                    pl_chg = True
            if pl_chg:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(
                        PValue.param_list_val(
                            el_c, dm.arenas.param_exprs.push_args(ImmSpan(pl_l))
                        )
                    )
                )
        case _:
            pass
    return pe


def _patch_trait_self_type_proj_base(
    tid: TypeId,
    fn_par_tr: DeclId,
    self_val_tr: TypeId,
    mut dm: DeclMaterializer,
    depth: Int = 0,
) -> TypeId:
    """Rewrites trait-`Self` `type_projection` bases (both `TypeId.INVALID` and
    `trait_type(fn_par_tr)`) to `self_val_tr` and maps trait-owned associated
    types onto concrete struct member overrides (e.g. `Iterator.nth() ->
    Optional[Self.Element]` on `GraphemeSliceIter`)."""
    if (
        depth > 4
        or not tid.is_valid()
        or Int(tid.raw) >= Int(dm.arenas.types.count())
    ):
        return tid
    var tc = pre_align_param(tid, dm.arenas.types)
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return tid
    match dm.arenas.types.get(tc).kind:
        case .type_projection(bt_tp, md_tp, pe_tp):
            var bt_c = bt_tp
            var md_c = md_tp
            var pe_c = pe_tp
            var eff_bt = bt_c
            var mdu = unwrap_import_decl_fast(
                dm, md_c
            ) if dm.arenas.decls.is_valid_id(md_c) else DeclId.INVALID
            var mpar = unwrap_import_decl_fast(
                dm, dm.arenas.decls.get_entry(mdu).parent_decl
            ) if dm.arenas.decls.is_valid_id(mdu) else DeclId.INVALID
            if not eff_bt.is_valid():
                if mpar == fn_par_tr:
                    eff_bt = self_val_tr
            elif Int(eff_bt.raw) < Int(dm.arenas.types.count()):
                var ebc = pre_align_param(eff_bt, dm.arenas.types)
                if ebc.is_valid() and Int(ebc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .trait_type(b_tr) = dm.arenas.types.get(ebc).kind:
                        if Int(b_tr.raw) < Int(dm.arenas.traits.count()):
                            var b_tr_d = unwrap_import_decl_fast(
                                dm, dm.arenas.traits.get(b_tr).decl
                            )
                            if b_tr_d == fn_par_tr or b_tr_d == mpar:
                                eff_bt = self_val_tr
            if (
                eff_bt.is_valid()
                and Int(eff_bt.raw) < Int(dm.arenas.types.count())
                and dm.arenas.decls.is_valid_id(mdu)
                and dm.arenas.decls.is_valid_id(mpar)
                and dm.arenas.decls.get_entry(mpar).kind == DeclKind.trait_decl
            ):
                var ebc2 = pre_align_param(eff_bt, dm.arenas.types)
                if ebc2.is_valid() and Int(ebc2.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(bsd_r, _) = dm.arenas.types.get(
                        ebc2
                    ).kind:
                        var bsd_u = unwrap_import_decl_fast(dm, bsd_r)
                        if dm.arenas.decls.is_valid_id(
                            bsd_u
                        ) and dm.arenas.decls.has_signature(bsd_u):
                            var bms = dm.arenas.decls.get_signature(
                                bsd_u
                            ).members_scope
                            var m_sym = dm.arenas.decls.get_entry(mdu).name_sym
                            if bms.is_valid() and m_sym != 0:
                                var ov_hits = dm.arenas.scopes.lookup_local(
                                    bms, m_sym
                                )
                                for oi in range(len(ov_hits)):
                                    var ov_u = unwrap_import_decl_fast(
                                        dm, ov_hits[oi]
                                    )
                                    if dm.arenas.decls.is_valid_id(ov_u):
                                        var ov_k = dm.arenas.decls.get_entry(
                                            ov_u
                                        ).kind
                                        if (
                                            ov_k == DeclKind.alias_decl
                                            or ov_k == DeclKind.param_decl
                                        ):
                                            return dm.arenas.types.intern(
                                                TypeKind.type_projection(
                                                    eff_bt,
                                                    ov_u,
                                                    ParamExprId.INVALID,
                                                )
                                            )
            if eff_bt != bt_c:
                return dm.arenas.types.intern(
                    TypeKind.type_projection(eff_bt, md_c, pe_c)
                )
            return tid
        case .simd_type(dt_s, sz_s):
            var dt_c = dt_s
            var sz_c = sz_s
            var ndt = _patch_trait_self_type_proj_pe(
                dt_c, fn_par_tr, self_val_tr, dm, depth + 1
            )
            var nsz = _patch_trait_self_type_proj_pe(
                sz_c, fn_par_tr, self_val_tr, dm, depth + 1
            )
            if ndt != dt_c or nsz != sz_c:
                return dm.arenas.types.intern(TypeKind.simd_type(ndt, nsz))
            return tid
        case .ref_type(in_r, oid_r, addr_r):
            var in_rc = in_r
            var oid_rc = oid_r
            var addr_rc = addr_r
            var n_in_r = _patch_trait_self_type_proj_base(
                in_rc, fn_par_tr, self_val_tr, dm, depth + 1
            )
            if n_in_r != in_rc:
                return dm.arenas.types.intern(
                    TypeKind.ref_type(n_in_r, oid_rc, addr_rc)
                )
            return tid
        case .struct_type(sd_r, psp):
            var sd_c = sd_r
            var psp_c = psp
            if psp_c.is_empty():
                return tid
            var pv_v = dm.arenas.types.param_slice_view(psp_c)
            var pv = List[ParamExprId](capacity=len(pv_v))
            for i in range(len(pv_v)):
                pv.append(pv_v[i])
            var changed = False
            for i in range(len(pv)):
                var npe = _patch_trait_self_type_proj_pe(
                    pv[i], fn_par_tr, self_val_tr, dm, depth + 1
                )
                if npe != pv[i]:
                    pv[i] = npe
                    changed = True
            if changed:
                return dm.arenas.types.intern(
                    TypeKind.struct_type(
                        sd_c, dm.arenas.types.intern_param_slice(ImmSpan(pv))
                    )
                )
            return tid
        case _:
            return tid


def _subst_trait_method_self_if_needed(
    tid: TypeId,
    eff_fn_decl: DeclId,
    eff_os_self: TypeId,
    mut dm: DeclMaterializer,
) -> TypeId:
    if not eff_os_self.is_valid() or not tid.is_valid():
        return tid
    var fn_par_tr = unwrap_import_decl_fast(
        dm, dm.arenas.decls.get_entry(eff_fn_decl).parent_decl
    )
    if (
        not dm.arenas.decls.is_valid_id(fn_par_tr)
        or dm.arenas.decls.get_entry(fn_par_tr).kind != DeclKind.trait_decl
    ):
        return tid
    var self_val_tr = pre_align_param(eff_os_self, dm.arenas.types)
    if self_val_tr.is_valid() and Int(self_val_tr.raw) < Int(
        dm.arenas.types.count()
    ):
        if case .ref_type(sv_in, _, _) = dm.arenas.types.get(self_val_tr).kind:
            self_val_tr = pre_align_param(sv_in, dm.arenas.types)
    if not self_val_tr.is_valid():
        return tid
    var sub_res = subst_trait_self_type(
        tid, fn_par_tr, fn_par_tr, self_val_tr, dm
    )
    sub_res = subst_struct_member_alias_refs_in_type(
        sub_res, fn_par_tr, self_val_tr, DeclId.INVALID, dm
    )
    return _patch_trait_self_type_proj_base(sub_res, fn_par_tr, self_val_tr, dm)


def _expand_bare_param_struct_expected_arg(
    tid: TypeId, mut dm: DeclMaterializer, depth: Int = 0
) -> TypeId:
    """In Mojo source, an unparameterized parameterized struct in a function
    argument annotation (e.g. `other: TileTensor` in `def __init__(other: TileTensor,
    out self: type_of(other).Immut)`) denotes `TileTensor[...]` with inferred
    wildcard struct parameters."""
    if depth > 4 or not tid.is_valid():
        return tid
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid
    var ck = dm.arenas.types.get(ct).kind
    match ck:
        case .ref_type(inner, oid, addr):
            var inner_c = inner
            var oid_c = oid
            var addr_c = addr
            var ni = _expand_bare_param_struct_expected_arg(
                inner_c, dm, depth + 1
            )
            if ni != inner_c:
                return dm.arenas.types.intern(
                    TypeKind.ref_type(ni, oid_c, addr_c)
                )
            return tid
        case .struct_type(sd_r, psp):
            var sd_c = sd_r
            var psp_c = psp
            if not psp_c.is_empty():
                return tid
            var sd_u = unwrap_import_decl_fast(dm, sd_c)
            if (
                not dm.arenas.decls.is_valid_id(sd_u)
                or sd_u in dm.nonmaterializable_decls
            ):
                return tid
            var sm_pv = struct_param_specs_snap(dm, sd_u)
            if len(sm_pv) == 0:
                return tid
            for k in range(len(sm_pv)):
                if (
                    sm_pv[k].passing == PassingKind.variadic_types
                    or sm_pv[k].passing == PassingKind.variadic_vals
                ):
                    return tid
            var ell_pe = dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.ellipsis_val())
            )
            var np = List[ParamExprId](capacity=len(sm_pv))
            for _ in range(len(sm_pv)):
                np.append(ell_pe)
            return dm.arenas.types.intern(
                TypeKind.struct_type(
                    sd_c, dm.arenas.types.intern_param_slice(ImmSpan(np))
                )
            )
        case _:
            return tid


def _normalize_expected_arg_type(
    raw_t: TypeId,
    is_mojoc: Bool,
    has_full_fpdecls: Bool,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> TypeId:
    var t = resolve_type_projection_sema(
        resolve_mojo_source_struct_type_projection(raw_t, dm, diag),
        solver,
        dm,
        diag,
        call_span,
    )
    t = _normalize_variadic_struct_type_ov(t, dm)
    t = _normalize_some_trait_generator_type(t, dm.arenas.types)
    if not is_mojoc and has_full_fpdecls:
        t = _sanitize_dangling_alias_param_index_refs(t, dm)
    if not is_mojoc:
        t = _expand_bare_param_struct_expected_arg(t, dm)
    return t


struct _InPlaceIndexSubstHook[map_o: ImmOrigin](IrRewriteHook):
    """Substitutes bound De Bruijn `d == depth` parameter indices in place
    without renumbering unbound slots (`unbound_rank`) or shifting outer scopes.
    """

    var loc_map: Pointer[Dict[UInt16, ParamExprId], Self.map_o]

    def __init__(
        out self, loc_map: Pointer[Dict[UInt16, ParamExprId], Self.map_o]
    ):
        self.loc_map = loc_map

    def depth_sensitive(self) -> Bool __accesses(none self):
        return True

    def fold_param_ops(self) -> Bool __accesses(none self):
        return True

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
            if d == depth:
                if case .some(bpe) = self.loc_map[].find(idx):
                    if case .some(rt) = extract_type_from_param_expr(
                        bpe, exprs, types
                    ):
                        return rt
            return tid
        return None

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
        if case .param_index_ref(d, idx, ptid) = exprs.nodes[Int(pid.raw)]:
            if d == depth:
                if case .some(bpe) = self.loc_map[].find(idx):
                    if ptid.is_valid() and Int(ptid.raw) < Int(types.count()):
                        var ptc = types.resolve_canonical(ptid)
                        if ptc.is_valid() and Int(ptc.raw) < Int(types.count()):
                            if case .origin_type(_) = types.get(ptc).kind:
                                if not extract_origin_from_param_expr_with_types(
                                    bpe,
                                    exprs,
                                    types,
                                    origins,
                                    OriginMutability.imm(),
                                ):
                                    return pid
                    return bpe
            return pid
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
        if case .param_index_ref(d, idx, omut) = origins.get(oid):
            if d == depth:
                if case .some(bpe) = self.loc_map[].find(idx):
                    if case .some(
                        ro
                    ) = extract_origin_from_param_expr_with_types(
                        bpe, exprs, types, origins, omut, depth
                    ):
                        return ro
            return oid
        return None


def _apply_partial_fn_slot_subst(
    tid: TypeId,
    bound_pes: List[ParamExprId],
    bound_dmap: Dict[DeclId, ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> TypeId:
    _ = diag
    _ = call_span
    var out = tid
    var loc_map = Dict[UInt16, ParamExprId]()
    for i in range(len(bound_pes)):
        if bound_pes[i].is_valid():
            loc_map[UInt16(i)] = bound_pes[i]
    if len(loc_map) > 0:
        var hook = _InPlaceIndexSubstHook(Pointer(to=loc_map))
        out = run_ir_transform_type(
            out,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            hook,
        )
    if len(bound_dmap) > 0:
        out = subst_decl_refs_in_type(
            out,
            bound_dmap,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            fold_ops=True,
            unwrap_upcast=False,
        )
    return out


def _poisoned_ov_res(
    mut os: OverloadSet,
    mut dm: DeclMaterializer,
    did: DiagId,
    err_metrics: OverloadFitnessMetrics,
    is_ambiguous: Bool = False,
    has_inconclusive: Bool = False,
) -> OverloadResolutionResult:
    os.is_erroneous = True
    os.primary_diag = did
    var err_tid = dm.arenas.types.make_error_type(
        did
    ) if did.is_valid() else TypeId.INVALID
    return OverloadResolutionResult(
        False,
        DeclId.INVALID,
        False,
        CValue.poisoned(err_tid, did),
        err_metrics,
        did,
        is_ambiguous,
        has_inconclusive=has_inconclusive,
    )


def _ov_extract_simd_dt_width(
    tid: TypeId, dm: DeclMaterializer
) -> Optional[Tuple[Optional[UInt16], Optional[Int64]]]:
    """Extracts `(dtype, width)` if `tid` is `SIMD`/`simd_type`/`Scalar`."""
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(tid).kind:
        case .mlir_int_type(bw_e, _):
            if bw_e == 1:
                return (Optional[UInt16](UInt16(1)), Optional[Int64](Int64(1)))
            return None
        case .simd_type(dt_e, sz_e):
            return (_ov_unwrap_dtype_pe(dm, dt_e), _ov_unwrap_int_pe(dm, sz_e))
        case .struct_type(sd_r, pspan):
            var sd = unwrap_import_decl_fast(dm, sd_r)
            var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            if sk == StdSymbolKind.bool_type:
                return (Optional[UInt16](UInt16(1)), Optional[Int64](Int64(1)))
            if sk == StdSymbolKind.simd:
                var pv = dm.arenas.types.param_slice_view(pspan)
                var dt = _ov_unwrap_dtype_pe(dm, pv[0]) if len(
                    pv
                ) >= 1 else Optional[UInt16](None)
                var sz = _ov_unwrap_int_pe(dm, pv[1]) if len(
                    pv
                ) >= 2 else Optional[Int64](None)
                return (dt, sz)
            if sk == StdSymbolKind.scalar:
                var pv = dm.arenas.types.param_slice_view(pspan)
                var dt = _ov_unwrap_dtype_pe(dm, pv[0]) if len(
                    pv
                ) >= 1 else Optional[UInt16](None)
                return (dt, Optional[Int64](Int64(1)))
            return None
        case _:
            return None


def _ov_incompatible_simd_implicit_convert(
    sc: TypeId, dc: TypeId, dm: DeclMaterializer
) -> Bool:
    """Enforces Mojo 1.3 `SIMD` implicit conversion rules: only same-dtype
    scalar splatting (`SIMD[dt, 1] -> SIMD[dt, N]`) is implicit."""
    var s_info = _ov_extract_simd_dt_width(sc, dm)
    var d_info = _ov_extract_simd_dt_width(dc, dm)
    if not s_info or not d_info:
        return False
    var sdt = s_info.value()[0]
    var sw = s_info.value()[1]
    var ddt = d_info.value()[0]
    var dw = d_info.value()[1]
    if sdt and ddt:
        var a_dt = sdt.value()
        var b_dt = ddt.value()
        if a_dt != b_dt:
            var both_f64_syn = (a_dt == 13 and _ov_is_floating_dtype(b_dt)) or (
                b_dt == 13 and _ov_is_floating_dtype(a_dt)
            )
            if not both_f64_syn:
                return True
    if sw and dw:
        var a_w = sw.value()
        var b_w = dw.value()
        if a_w != b_w and a_w != 1:
            return True
        if (
            sdt
            and ddt
            and sdt.value() == 1
            and ddt.value() == 1
            and a_w == 1
            and b_w != 1
        ):
            return True
    return False


def _ov_float_lit_to_non_float_target(
    sc: TypeId, dc: TypeId, dm: DeclMaterializer
) -> Bool:
    """Rejects implicit conversion of `FloatLiteral` to integral/bool types
    (e.g. `Int = Scalar[DType.int]`, `SIMD[DType.int32, 1]`, `Bool`)."""
    if not sc.is_valid() or Int(sc.raw) >= Int(dm.arenas.types.count()):
        return False
    var is_flit = False
    match dm.arenas.types.get(sc).kind:
        case .pop_float_literal_type():
            is_flit = True
        case .struct_type(ssd_r, _):
            var ssd = unwrap_import_decl_fast(dm, ssd_r)
            if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                ssd,
                dm.arenas.decls,
                dm.arenas.interner,
                StdSymbolKind.float_literal,
            ):
                is_flit = True
        case _:
            pass
    if not is_flit:
        return False
    if not dc.is_valid() or Int(dc.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(dc).kind:
        case .mlir_index_type() | .mlir_int_type(_, _):
            return True
        case .simd_type(dt_e, _):
            if case .some(dt) = _ov_unwrap_dtype_pe(dm, dt_e):
                return not _ov_is_floating_dtype(dt)
            return False
        case .struct_type(dsd_r, dpspan):
            var dsd = unwrap_import_decl_fast(dm, dsd_r)
            var dk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                dsd, dm.arenas.decls, dm.arenas.interner
            )
            if (
                StdSymbols.is_int_or_bool_scalar_kind(dk)
                or dk == StdSymbolKind.simd_length
            ):
                return True
            if StdSymbols.is_simd_or_scalar_kind(dk):
                var pv = dm.arenas.types.param_slice_view(dpspan)
                if len(pv) >= 1:
                    if case .some(dt) = _ov_unwrap_dtype_pe(dm, pv[0]):
                        return not _ov_is_floating_dtype(dt)
            return False
        case _:
            return False


def _ov_fn_types_match_exact_conv(
    a_tid: TypeId,
    e_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
) -> Bool:
    var a_opt = _unpack_fn_or_generator_sig(dm.arenas.types, a_tid)
    var e_opt = _unpack_fn_or_generator_sig(dm.arenas.types, e_tid)
    if not a_opt or not e_opt:
        return False
    var at = a_opt.value()
    var et = e_opt.value()
    var a_meta = _fn_metadata_or_default(dm.arenas.types, at[3])
    var e_meta = _fn_metadata_or_default(dm.arenas.types, et[3])
    if e_meta.is_thin and not a_meta.is_thin:
        return False
    if e_meta.is_c_abi and not a_meta.is_c_abi:
        return False
    var a_raises = a_meta.is_raising and not _is_never_type_dm(
        dm, a_meta.error_type
    )
    var e_raises = e_meta.is_raising and not _is_never_type_dm(
        dm, e_meta.error_type
    )
    if a_raises and not e_raises:
        return False
    var a_args = _snapshot_fn_params(dm.arenas.types, at[1])
    var e_args = _snapshot_fn_params(dm.arenas.types, et[1])
    var err_s = dm.arenas.interner.intern("__error__")
    var res_s = dm.arenas.interner.intern("__result__")
    var a_eff = List[FnParamSpec]()
    var e_eff = List[FnParamSpec]()
    for i in range(len(a_args)):
        if a_args[i].name_sym != err_s and a_args[i].name_sym != res_s:
            a_eff.append(a_args[i])
    for i in range(len(e_args)):
        if e_args[i].name_sym != err_s and e_args[i].name_sym != res_s:
            e_eff.append(e_args[i])
    if len(a_eff) != len(e_eff):
        return False
    for i in range(len(a_eff)):
        if a_eff[i].convention != e_eff[i].convention:
            return False
        if not (
            solver.unify(dm, a_eff[i].type_id, e_eff[i].type_id)
            or _is_symbolic_type_for_bound_cached(dm, a_eff[i].type_id, solver)
            or _is_symbolic_type_for_bound_cached(dm, e_eff[i].type_id, solver)
        ):
            return False
    if (
        solver.unify(dm, at[2], et[2])
        or _is_symbolic_type_for_bound_cached(dm, at[2], solver)
        or _is_symbolic_type_for_bound_cached(dm, et[2], solver)
    ):
        return True
    return is_std_none_or_none_struct_type(
        dm, at[2]
    ) and is_std_none_or_none_struct_type(dm, et[2])


def _ov_check_fn_opt_or_variant_target(
    sc: TypeId,
    dc: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
) -> TriBool:
    """Checks implicit conversion of a function type into `Optional[T]` or
    `Variant[Ts...]`:
    - `TriBool.yes`: matches a concrete inner type with exact conventions.
    - `TriBool.no`: concrete inner types exist and none match.
    - `TriBool.unknown`: not a fn -> Optional/Variant conversion or inner is symbolic.
    """
    if not _unpack_fn_or_generator_sig(dm.arenas.types, sc):
        return TriBool.unknown
    if not dc.is_valid() or Int(dc.raw) >= Int(dm.arenas.types.count()):
        return TriBool.unknown
    if case .struct_type(dsd_raw, dpspan) = dm.arenas.types.get(dc).kind:
        var dpspan_c = dpspan
        var dsd = unwrap_import_decl_fast(dm, dsd_raw)
        var dk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
            dsd, dm.arenas.decls, dm.arenas.interner
        )
        if dk != StdSymbolKind.optional and dk != StdSymbolKind.variant:
            return TriBool.unknown
        var inner_tids = List[TypeId]()
        var saw_sym = False
        var pv = dm.arenas.types.param_slice_view(dpspan_c)
        var p_snap = List[ParamExprId](capacity=len(pv))
        for pi in range(len(pv)):
            p_snap.append(pv[pi])
        for pi in range(len(p_snap)):
            var pe = _unwrap_pe_for_bound(dm, p_snap[pi])
            if not pe.is_valid() or Int(pe.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                case .value(.type_val(it)) | .value(
                    .singleton_val(it)
                ) | .type_param(it, _):
                    inner_tids.append(it)
                case .value(.param_list_val(_, pl_sp)) | .param_list_concat(
                    pl_sp, _
                ):
                    var els = dm.arenas.param_exprs._snapshot_args(pl_sp)
                    for ei in range(len(els)):
                        var epe = _unwrap_pe_for_bound(dm, els[ei])
                        if not epe.is_valid() or Int(epe.raw) >= len(
                            dm.arenas.param_exprs.nodes
                        ):
                            continue
                        match dm.arenas.param_exprs.nodes[Int(epe.raw)]:
                            case .value(.type_val(it1)) | .value(
                                .singleton_val(it1)
                            ) | .type_param(it1, _):
                                inner_tids.append(it1)
                            case (
                                .param_decl_ref(_, _)
                                | .param_index_ref(_, _, _)
                            ):
                                saw_sym = True
                            case .value(.ellipsis_val()):
                                pass
                            case _:
                                saw_sym = True
                case .param_decl_ref(_, _) | .param_index_ref(_, _, _):
                    saw_sym = True
                case .value(.ellipsis_val()):
                    pass
                case _:
                    saw_sym = True
        if saw_sym or len(inner_tids) == 0:
            return TriBool.unknown
        for iti in range(len(inner_tids)):
            var it = inner_tids[iti]
            if _is_symbolic_type_for_bound_cached(dm, it, solver):
                return TriBool.unknown
            if solver.unify(dm, sc, it) or _ov_fn_types_match_exact_conv(
                sc, it, solver, dm
            ):
                return TriBool.yes
        return TriBool.no
    return TriBool.unknown


def _pe_needs_dependent_ret_re_eval(
    pe: ParamExprId, mut dm: DeclMaterializer, depth: Int = 0
) -> Bool:
    if (
        depth > 6
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return depth <= 6
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.ellipsis_val()):
            return True
        case .value(.symbolic_param_expr(se)):
            return _pe_needs_dependent_ret_re_eval(se, dm, depth + 1)
        case .value(.type_val(t)) | .value(.singleton_val(t)) | .value(
            .struct_val(t, _)
        ) | .type_param(t, _):
            var tc = pre_align_param(t, dm.arenas.types)
            if not tc.is_valid() or tc == dm.arenas.types.type_type():
                return True
            if Int(tc.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(_, spsp) = dm.arenas.types.get(tc).kind:
                    var spsp_v = spsp
                    for si in range(Int(spsp_v.count)):
                        var spe_i = dm.arenas.types.param_slice_view(spsp_v)[si]
                        if _pe_needs_dependent_ret_re_eval(
                            spe_i, dm, depth + 1
                        ):
                            return True
            return False
        case .value(.param_list_val(_, espan)):
            var els = dm.arenas.param_exprs._snapshot_args(espan)
            for i in range(len(els)):
                if _pe_needs_dependent_ret_re_eval(els[i], dm, depth + 1):
                    return True
            return False
        case .param_decl_ref(pdr_d, _):
            if dm.arenas.decls.is_valid_id(pdr_d):
                return (
                    dm.arenas.decls.get_entry(pdr_d).kind == DeclKind.alias_decl
                )
            return False
        case (
            .param_index_ref(_, _, _)
            | .apply(_, _, _)
            | .unpacked(_)
            | .struct_extract_named(_, _, _)
            | .param_list_get(_, _, _)
            | .param_list_concat(_, _)
            | .param_list_tabulate(_, _, _)
            | .param_list_reduce(_, _, _, _)
            | .get_witness(_, _, _, _)
        ):
            return True
        case _:
            return False


def _unpack_star_arg_pval_to_pes(
    pv: PValue, mut dm: DeclMaterializer, mut out: List[ParamExprId]
) -> Bool:
    if case .param_list_val(_, espan) = pv:
        var els = dm.arenas.param_exprs._snapshot_args(espan)
        for i in range(len(els)):
            out.append(els[i])
        return True
    var tid_opt: Optional[TypeId] = None
    if case .struct_val(t, _) = pv:
        tid_opt = t
    elif case .type_val(t) = pv:
        tid_opt = t
    elif case .singleton_val(t) = pv:
        tid_opt = t
    if tid_opt:
        var ct = pre_align_param(tid_opt.value(), dm.arenas.types)
        if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(tsd_r, tpsp) = dm.arenas.types.get(ct).kind:
                var tsd = unwrap_import_decl_fast(dm, tsd_r)
                var tk = dm.arenas.std_symbols.kind_of_decl(tsd)
                if (
                    tk == StdSymbolKind.type_list
                    or tk == StdSymbolKind.parameter_list
                    or tk == StdSymbolKind.variadic_list
                    or tk == StdSymbolKind.variadic_list_mem
                ):
                    var tpv = dm.arenas.types.param_slice_view(tpsp)
                    var vpe = tpv[1] if len(tpv) >= 2 else (
                        tpv[0] if len(tpv) == 1 else ParamExprId.INVALID
                    )
                    if vpe.is_valid() and Int(vpe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.param_list_val(_, esp2)) = (
                            dm.arenas.param_exprs.nodes[Int(vpe.raw)]
                        ):
                            var els2 = dm.arenas.param_exprs._snapshot_args(
                                esp2
                            )
                            for i in range(len(els2)):
                                out.append(els2[i])
                            return True
    return False


def eval_mojo_source_dependent_return_type(
    eff_fn_decl: DeclId,
    ret_tid: TypeId,
    cur_eff_self_tid: TypeId,
    struct_decl: DeclId,
    eff_struct_pspan: SliceSpan,
    resolved_fn_params: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    rt_arg_syms: List[UInt32] = List[UInt32](),
    rt_arg_types: List[TypeId] = List[TypeId](),
) -> TypeId:
    """Re-evaluates a Mojo-source method/function's dependent parameterized
    struct return type (e.g. `Parallel[*_concat_many[Self.fns, other_fns]()]`)
    when Phase 2 could not lower a comptime call inside the return type's
    subscript arguments."""
    if not dm.arenas.decls.is_valid_id(eff_fn_decl) or not ret_tid.is_valid():
        return ret_tid
    var fe = dm.arenas.decls.get_entry(eff_fn_decl).copy()
    if fe.source_kind != DeclOriginSource.mojo_source:
        return ret_tid
    var rc = pre_align_param(ret_tid, dm.arenas.types)
    if not rc.is_valid() or Int(rc.raw) >= Int(dm.arenas.types.count()):
        return ret_tid
    var ret_sd_r: DeclId
    var ret_pspan: SliceSpan
    if case .struct_type(sd_v, ps_v) = dm.arenas.types.get(rc).kind:
        ret_sd_r = sd_v
        ret_pspan = ps_v
    else:
        return ret_tid
    var ret_sd = unwrap_import_decl_fast(dm, ret_sd_r)
    if not dm.arenas.decls.is_valid_id(ret_sd):
        return ret_tid
    var needs_re = ret_pspan.is_empty()
    if not needs_re:
        for i in range(Int(ret_pspan.count)):
            var rpe_i = dm.arenas.types.param_slice_view(ret_pspan)[i]
            if _pe_needs_dependent_ret_re_eval(rpe_i, dm):
                needs_re = True
                break
    if not needs_re:
        return ret_tid
    var ref_opt = dm.decl_ast_ref.find(eff_fn_decl)
    if not ref_opt:
        return ret_tid
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return ret_tid
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return ret_tid
    var rt_expr = ExprId.INVALID
    if case .def_decl(ddi) = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind:
        var dd_r = dm.files.asts[Int(ast_idx)].get_def_decl(ddi)
        rt_expr = dd_r.sig.return_type
        if not rt_expr.is_valid() and fe.name_sym != StringInterner.SYM_INIT:
            var out_av = dm.files.asts[Int(ast_idx)].view_params(dd_r.sig.args)
            for oai in range(len(out_av)):
                if out_av[oai].convention == AstArgConvention.out:
                    rt_expr = out_av[oai].type_expr
                    break
    if not rt_expr.is_valid():
        return ret_tid
    var rt_u = dm.files.asts[Int(ast_idx)].unwrap_parens(rt_expr)
    if not rt_u.is_valid():
        return ret_tid
    var r_args = List[AstCallArg]()
    var rt_uk = dm.files.asts[Int(ast_idx)].get_expr(rt_u).kind
    if case .subscript(_, sp_r) = rt_uk:
        var av_raw = dm.files.asts[Int(ast_idx)].view_call_args(sp_r)
        if len(av_raw) == 0:
            return ret_tid
        r_args = List[AstCallArg](capacity=len(av_raw))
        for i in range(len(av_raw)):
            r_args.append(av_raw[i])
    elif case .attr_ref(_, _, _) = rt_uk:
        pass
    elif case .decl_ref(_, _) = rt_uk:
        pass
    else:
        return ret_tid

    var eval_sc = fe.scope
    if dm.arenas.decls.has_signature(eff_fn_decl):
        var ms = dm.arenas.decls.get_signature(eff_fn_decl).members_scope
        if ms.is_valid():
            eval_sc = ms
    var tmp_ctx = EvalContext(
        EvalBudget.default_checker(), WhereAssumptionSet.empty()
    )
    var tmp_cf = ComptimeCFContext(
        DefinesTable(), _get_host_target_descriptor()
    )
    var sp_tok = tmp_ctx.begin_speculative_diags()
    var af = tmp_ctx.push_frame()
    if cur_eff_self_tid.is_valid():
        tmp_ctx.bind_local(
            StringInterner.SYM_SELF_TYPE, PValue.type_val(cur_eff_self_tid)
        )
    var fn_eval_pvals = List[PValue]()
    var fn_free_param_decls = Set[DeclId]()
    if (
        dm.arenas.decls.has_signature(eff_fn_decl)
        and len(resolved_fn_params) > 0
    ):
        # Evaluate caller-provided function parameters BEFORE binding the
        # callee struct's parameters into `tmp_ctx` so same-struct method
        # calls (e.g. `result.cast[Self.dtype]()`) do not capture the caller's
        # `Self.dtype` via the receiver's `spds` bindings.
        for fi in range(len(resolved_fn_params)):
            var rfp_i = resolved_fn_params[fi]
            if rfp_i.is_valid() and Int(rfp_i.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .param_decl_ref(fpd_r, _) = (
                    dm.arenas.param_exprs.nodes[Int(rfp_i.raw)]
                ):
                    fn_free_param_decls.add(fpd_r)
            var fev = eval_param_expr_with_inliner(
                rfp_i,
                tmp_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                tmp_cf.memo.inliner,
                diag,
                span,
                emit_div_zero_error=False,
            )
            var fbv = (
                fev.value if fev.kind
                != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                    rfp_i
                )
            )
            if case .symbolic_param_expr(f_spe) = fbv:
                if f_spe.is_valid() and Int(f_spe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .param_decl_ref(fpd_r2, _) = (
                        dm.arenas.param_exprs.nodes[Int(f_spe.raw)]
                    ):
                        fn_free_param_decls.add(fpd_r2)
            fn_eval_pvals.append(fbv)
    if (
        dm.arenas.decls.is_valid_id(struct_decl)
        and dm.arenas.decls.has_signature(struct_decl)
        and not eff_struct_pspan.is_empty()
    ):
        var spds_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(struct_decl).param_decls
        )
        var spds = List[DeclId](capacity=len(spds_v))
        for si in range(len(spds_v)):
            spds.append(spds_v[si])
        var spv_s = dm.arenas.types.param_slice_view(eff_struct_pspan)
        var spv_l = List[ParamExprId](capacity=len(spv_s))
        for si in range(len(spv_s)):
            spv_l.append(spv_s[si])
        for si in range(min(len(spds), len(spv_l))):
            var sbv = eval_struct_param_slot_or_pe_for_comptime(
                struct_decl,
                si,
                eff_struct_pspan,
                spv_l[si],
                dm,
                diag,
                tmp_ctx,
                tmp_cf,
                span,
            )
            if spds[si] not in fn_free_param_decls:
                tmp_ctx.bind_decl(spds[si], sbv)
            var ssym = dm.arenas.decls.get_entry(spds[si]).name_sym
            if ssym != 0:
                tmp_ctx.bind_local(ssym, sbv)
    if dm.arenas.decls.has_signature(eff_fn_decl) and len(fn_eval_pvals) > 0:
        var fpds_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(eff_fn_decl).param_decls
        )
        var fpds = List[DeclId](capacity=len(fpds_v))
        for fi in range(len(fpds_v)):
            fpds.append(fpds_v[fi])
        for fi in range(min(len(fpds), len(fn_eval_pvals))):
            var fbv = fn_eval_pvals[fi]
            tmp_ctx.bind_decl(fpds[fi], fbv)
            var fsym = dm.arenas.decls.get_entry(fpds[fi]).name_sym
            if fsym != 0:
                tmp_ctx.bind_local(fsym, fbv)
    for rai in range(min(len(rt_arg_syms), len(rt_arg_types))):
        var rsym_b = rt_arg_syms[rai]
        var rtid_b = rt_arg_types[rai]
        if rsym_b != 0 and rtid_b.is_valid():
            tmp_cf.exec.runtime_arg_syms.add(rsym_b)
            tmp_cf.exec.runtime_arg_types[rsym_b] = rtid_b

    var full_rt = eval_comptime_ast_expr(
        fid,
        ast_idx,
        rt_expr,
        eval_sc,
        dm,
        diag,
        tmp_ctx,
        tmp_cf,
        require_comptime=True,
    )
    var full_best = TypeId.INVALID
    if full_rt.kind != EvalOutcomeKind.error_poisoned:
        var full_t = TypeId.INVALID
        match full_rt.value:
            case .type_val(ft_v) | .singleton_val(ft_v):
                full_t = ft_v
            case _:
                pass
        if full_t.is_valid():
            var full_tc = pre_align_param(full_t, dm.arenas.types)
            if full_tc.is_valid() and Int(full_tc.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(fsd_r, fpsp) = dm.arenas.types.get(
                    full_tc
                ).kind:
                    var fsd_c = fsd_r
                    var fpsp_c = fpsp
                    var fsd_u = unwrap_import_decl_fast(dm, fsd_c)
                    if fsd_u == ret_sd and not fpsp_c.is_empty():
                        # Preserve any valid non-untracked `origin_val` (e.g.
                        # `Self._InteriorOrigin[origin_of(self)]` = `self["element"]`)
                        # already resolved on `ret_tid` when `eval_comptime_ast_expr`
                        # could not bind runtime `self` and degraded it to
                        # `struct_val(Origin)` / `untracked_origin`.
                        var fpv_c = dm.arenas.types.param_slice_view(fpsp_c)
                        var rpv_o = dm.arenas.types.param_slice_view(ret_pspan)
                        var merged_tc = full_tc
                        var degraded_origin = False
                        var merged_psp = fpsp_c
                        if len(fpv_c) == len(rpv_o):
                            var mpes = List[ParamExprId](capacity=len(fpv_c))
                            for mci in range(len(fpv_c)):
                                var chosen_pe = fpv_c[mci]
                                var orig_pe = rpv_o[mci]
                                var orig_has_real_o = False
                                if orig_pe.is_valid() and Int(
                                    orig_pe.raw
                                ) < len(dm.arenas.param_exprs.nodes):
                                    if case .value(.origin_val(ro_id)) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(orig_pe.raw)
                                        ]
                                    ):
                                        if ro_id.is_valid() and Int(
                                            ro_id.raw
                                        ) < Int(dm.arenas.origins.count()):
                                            if case .untracked_origin(_) = (
                                                dm.arenas.origins.get(ro_id)
                                            ):
                                                pass
                                            else:
                                                orig_has_real_o = True
                                if orig_has_real_o:
                                    var new_has_real_o = False
                                    if chosen_pe.is_valid() and Int(
                                        chosen_pe.raw
                                    ) < len(dm.arenas.param_exprs.nodes):
                                        if case .value(.origin_val(no_id)) = (
                                            dm.arenas.param_exprs.nodes[
                                                Int(chosen_pe.raw)
                                            ]
                                        ):
                                            if no_id.is_valid() and Int(
                                                no_id.raw
                                            ) < Int(dm.arenas.origins.count()):
                                                if case .untracked_origin(_) = (
                                                    dm.arenas.origins.get(no_id)
                                                ):
                                                    pass
                                                else:
                                                    new_has_real_o = True
                                    if not new_has_real_o:
                                        chosen_pe = orig_pe
                                        degraded_origin = True
                                mpes.append(chosen_pe)
                            if degraded_origin:
                                merged_psp = dm.arenas.types.intern_param_slice(
                                    ImmSpan(mpes)
                                )
                                merged_tc = dm.arenas.types.intern(
                                    TypeKind.struct_type(fsd_c, merged_psp)
                                )
                        full_best = merged_tc
                        var full_ok = True
                        for fci in range(Int(merged_psp.count)):
                            var fpe_i = dm.arenas.types.param_slice_view(
                                merged_psp
                            )[fci]
                            if _pe_needs_dependent_ret_re_eval(fpe_i, dm):
                                full_ok = False
                                break
                        if full_ok:
                            tmp_ctx.pop_frame(af)
                            tmp_ctx.discard_speculative_diags(sp_tok, diag)
                            tmp_ctx.end_speculative_diags(
                                sp_tok, diag, commit=False
                            )
                            return merged_tc

    var can_raw_sub = len(r_args) > 0
    for ri in range(len(r_args)):
        if r_args[ri].keyword_sym != 0:
            can_raw_sub = False
            break
    if can_raw_sub:
        var has_var_ret = False
        var ret_psp = dm.arenas.decls.get_param_specs(ret_sd)
        if not ret_psp.is_empty():
            var rpv_s = dm.arenas.types.fn_param_slice_view(ret_psp)
            for si in range(len(rpv_s)):
                if (
                    rpv_s[si].passing == PassingKind.variadic_types
                    or rpv_s[si].passing == PassingKind.variadic_vals
                ):
                    has_var_ret = True
                    break
        if not has_var_ret:
            can_raw_sub = False
    if not can_raw_sub:
        tmp_ctx.pop_frame(af)
        tmp_ctx.discard_speculative_diags(sp_tok, diag)
        tmp_ctx.end_speculative_diags(sp_tok, diag, commit=False)
        return full_best if full_best.is_valid() else ret_tid

    var new_pes = List[ParamExprId]()
    var all_ok = True
    for ri in range(len(r_args)):
        var is_star_arg = r_args[ri].unpack_style == AstArgUnpackStyle.star
        var arg_eval_e = r_args[ri].value
        if not is_star_arg:
            var au_r = dm.files.asts[Int(ast_idx)].unwrap_parens(arg_eval_e)
            if au_r.is_valid():
                if case .unary_op(uop_r, inner_r) = (
                    dm.files.asts[Int(ast_idx)].get_expr(au_r).kind
                ):
                    if uop_r == AstUnaryOp.unpack_star:
                        is_star_arg = True
                        arg_eval_e = inner_r
        var ev_r = eval_comptime_ast_expr(
            fid,
            ast_idx,
            arg_eval_e,
            eval_sc,
            dm,
            diag,
            tmp_ctx,
            tmp_cf,
            require_comptime=True,
        )
        if ev_r.kind == EvalOutcomeKind.error_poisoned:
            all_ok = False
            break
        if is_star_arg:
            if not _unpack_star_arg_pval_to_pes(ev_r.value, dm, new_pes):
                all_ok = False
                break
        else:
            new_pes.append(
                _pvalue_to_param_expr(dm.arenas.param_exprs, ev_r.value)
            )
    tmp_ctx.pop_frame(af)
    tmp_ctx.discard_speculative_diags(sp_tok, diag)
    tmp_ctx.end_speculative_diags(sp_tok, diag, commit=False)
    if not all_ok or len(new_pes) == 0:
        return ret_tid
    var new_pspan = normalize_variadic_struct_pspan_for_decl(
        ret_sd,
        dm.arenas.types.intern_param_slice(ImmSpan(new_pes)),
        dm,
    )
    return dm.arenas.types.intern(TypeKind.struct_type(ret_sd, new_pspan))
