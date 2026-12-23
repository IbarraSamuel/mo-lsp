"""Phase 3 Parameter Inference (6-stage MOCO-3300), Passing Kinds, Holes, Origin/Alias Resolution, and public facade."""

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
    EvalResult,
    SpecToken,
    WhereAssumptionSet,
)
from mo_check.eval.comptime_cf import (
    find_unbound_outer_param_in_member_alias,
    normalize_mojo_source_default_string_pe,
    resolve_mojo_source_alias_refs_in_pe,
)
from mo_check.eval.comptime_source_alias import (
    _pe_needs_mojoc_inliner,
    preload_mojoc_inliner_for_pe,
)
from mo_check.eval.comptime_where_guard import is_std_bool_struct_type_wg
from mo_check.eval.propositions import (
    ConstraintCheckOutcome,
    discharge_constraint_list,
)
from mo_check.eval.stage1_fold import (
    ApplyInlinerMemo,
    IndexParameterReplacer,
    M3FnParamSpec,
    ParamBindingMode,
    ParamPassingMode,
    check_partial_member_alias_mismatch,
    eval_param_expr_with_inliner,
    resolve_partial_member_alias,
    validate_hole_usage,
    validate_param_or_arg_list,
)
from mo_check.eval.variadics import check_b1_partition_conflicts
from mo_check.ir.decls import (
    DeclArena,
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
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
    run_ir_transform_type,
    subst_decl_refs_in_type,
)
from mo_check.ir.types import (
    ArgConvention,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.solver_ctx import (
    ArgUnpackStyle,
    CallOperand,
    DeferredTypingContext,
    M4InferenceState,
    SolverContext,
)
from .param_helpers import (
    BodyEqualityEdge,
    FnTypeMatchResult,
    GeneratorDefaultSpec,
    NoOpImplicitConvertHook,
    OriginAliasResolution,
    ParamImplicitConvertHook,
    ParamInfResult,
    ParamInfSlot,
    ParamMatcherResult,
    ParamSlotState,
    PogAssignmentResult,
    UnifyOutcome,
    WherePartitionResult,
    _compare_scalar_pes,
    _fn_metadata_or_default,
    _is_mojoc_mlir_origin_param,
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    can_zero_cost_convert_fn_types,
    check_concrete_type_not_bare_struct,
    classify_param_spec_passing_mode,
    extract_bool_from_pe,
    extract_dtype_from_pe,
    extract_int_from_pe,
    extract_origin_id_from_pval,
    extract_origin_mut_from_pe,
    extract_origin_mut_from_type,
    extract_struct_type_and_params,
    extract_tuple_elem_types_from_pe,
    extract_type_from_pe,
    has_free_param_ref_in_type,
    has_symbolic_or_hole_in_pspan,
    infer_struct_leading_origin_mut_pe,
    subst_struct_member_alias_refs_in_type,
    is_mutable_lvalue_cvalue,
    is_nonmaterializable_literal_type,
    is_origin_struct_type,
    is_parametric_origin_pe,
    is_parametric_tuple_type,
    is_singleton_origin_struct,
    is_std_none_or_none_struct_type,
    is_symbolic_or_deferred_type,
    is_symbolic_or_deferred_type_arenas,
    is_symbolic_or_hole_pe_for_struct,
    is_symbolic_param_expr,
    is_tuple_struct_type,
    is_typelist_type,
    lookup_std_or_prelude_struct,
    normalize_singleton_origin_expr,
    normalize_singleton_origin_pval,
    pre_align_param,
    resolve_self_member_or_origin_param,
    safe_intern_pvalue,
    struct_param_specs_snap,
    subst_mojoc_base_type_params,
    unwrap_import_decl_fast,
    unwrap_struct_generator_type,
    unwrap_upcast_downcast_pe,
)
from .param_matcher import (
    ParamMatcher,
    ParamMatcherEnv,
    align_struct_param_slots,
    canonical_param_list_val_elem_tid,
    extract_heterogeneous_pack_elem_types,
    fn_types_structurally_compatible,
    get_int_type_sema,
    normalize_variadic_struct_pspan_for_decl,
    resolve_struct_or_alias_type,
    resolve_type_projection_sema,
    resolve_witness_or_apply_type_pe,
    unshift_fn_type_inner_type,
    unwrap_concrete_type_param,
)


def match_function_types[
    C: ParamImplicitConvertHook
](
    actual_tid: TypeId,
    expected_tid: TypeId,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    allow_implicit: Bool = True,
    use_site: FileSpan = FileSpan.INVALID,
) -> FnTypeMatchResult:
    """Full structural function-type subtyping (`05` §5.4 + `MOCO-4470` + `MOCO-4022`).
    """
    var a_can = pre_align_param(actual_tid, dm.arenas.types)
    var e_can = pre_align_param(expected_tid, dm.arenas.types)
    if (
        not a_can.is_valid()
        or not e_can.is_valid()
        or dm.arenas.types.is_error_type(a_can)
        or dm.arenas.types.is_error_type(e_can)
    ):
        return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)
    var matcher = ParamMatcher()
    var empty_slots = List[ParamInfSlot]()
    var empty_sbd = Dict[DeclId, Int]()
    return matcher._match_fn_types_into_slots[C](
        a_can,
        e_can,
        empty_slots,
        empty_sbd,
        hook,
        solver,
        dm,
        diag,
        allow_implicit,
        is_speculative=True,
        use_site=use_site,
        depth=0,
        allow_where_deferral=True,
    )


def _append_resolved_where_constraints(
    mut env: ParamMatcherEnv,
    where_span: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    """Appends `where_constraints` into `env`, resolving `mojo_source` comptime
    alias refs (e.g. `Mode.Eager`) so `where` disambiguation folds soundly."""
    var c_v = dm.arenas.decls.constraints_view(where_span)
    var cids = List[ConstraintId](capacity=len(c_v))
    for ci in range(len(c_v)):
        cids.append(c_v[ci])
    for ci in range(len(cids)):
        var cid = cids[ci]
        if dm.arenas.constraints.is_valid_id(cid):
            var cn = dm.arenas.constraints.get(cid)
            var res_p = resolve_mojo_source_alias_refs_in_pe(
                dm, diag, cn.proposition
            )
            if res_p.is_valid() and res_p != cn.proposition:
                cid = dm.arenas.constraints.intern(
                    res_p, cn.else_message_sym, cn.loc
                )
        env.where_constraints.append(cid)


def _resolve_slot_alias_pvals(
    mut slots: List[ParamInfSlot],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    for si in range(len(slots)):
        if case .some(.symbolic_param_expr(spe)) = slots[si].value:
            var res_pe = resolve_mojo_source_alias_refs_in_pe(dm, diag, spe)
            if (
                res_pe != spe
                and res_pe.is_valid()
                and Int(res_pe.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .value(rv) = dm.arenas.param_exprs.nodes[
                    Int(res_pe.raw)
                ]:
                    slots[si].value = rv


def resolve_origin_param_and_alias(
    target_decl: DeclId,
    explicit_args: ImmSpan[ParamExprId, _],
    explicit_keywords: ImmSpan[UInt32, _],
    arg_ref_origins: ImmSpan[OriginId, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan = FileSpan.INVALID,
) -> OriginAliasResolution:
    """Solves origin/mut parameters for parameterized aliases (`MyAliasSpan[O: Origin]`),
    unbound origin wildcards (`Span[Int, _]`), and generic functions (`make_span_2[A: Int, o: Origin]`),
    mapping `ImmutAnyOrigin`/`MutAnyOrigin` -> `imm`/`mut` and solving `mut`/`origin`
    from `RefType` / `RefPackType` arguments via `OriginArena.covers` + `meet_mutability`.
    """
    if not dm.arenas.decls.is_valid_id(target_decl):
        return OriginAliasResolution(
            False,
            TypeId.INVALID,
            None,
            None,
            ParamInfResult(
                False,
                List[ParamExprId](),
                List[ConstraintId](),
                List[ConstraintId](),
                List[M3FnParamSpec](),
                List[ParamExprId](),
                TypeId.INVALID,
                None,
                DiagId.INVALID,
            ),
        )
    try:
        _ = solver.materialize_decl_sig(dm, diag, target_decl, use_site)
    except:
        pass
    if not dm.arenas.decls.has_signature(target_decl):
        return OriginAliasResolution(
            False,
            TypeId.INVALID,
            None,
            None,
            ParamInfResult(
                False,
                List[ParamExprId](),
                List[ConstraintId](),
                List[ConstraintId](),
                List[M3FnParamSpec](),
                List[ParamExprId](),
                TypeId.INVALID,
                None,
                DiagId.INVALID,
            ),
        )

    var sig = dm.arenas.decls.get_signature(target_decl).copy()
    var pspecs_span = dm.arenas.decls.get_param_specs(target_decl)
    var n_pspecs_v = Int(pspecs_span.count)
    var n_pdecls_v = Int(sig.param_decls.count)

    var n_slots = n_pspecs_v if n_pspecs_v > 0 else n_pdecls_v
    var m3_specs = List[M3FnParamSpec](capacity=n_slots)
    var slots = List[ParamInfSlot](capacity=n_slots)
    var env = ParamMatcherEnv()
    for i in range(n_slots):
        var fp: FnParamSpec
        if i < n_pspecs_v:
            fp = dm.arenas.types.fn_param_slice_view(pspecs_span)[i]
        else:
            var pd = dm.arenas.decls.decl_ids_view(sig.param_decls)[i]
            var pe = dm.arenas.decls.get_entry(pd).copy()
            var pt = dm.arenas.decls.get_signature(
                pd
            ).type_id if dm.arenas.decls.has_signature(pd) else TypeId.INVALID
            fp = FnParamSpec(
                pe.name_sym,
                pt,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        var mode = ParamPassingMode.from_passing_kind(fp.passing)
        var m3s = M3FnParamSpec(fp, mode)
        m3_specs.append(m3s)
        slots.append(ParamInfSlot.empty(m3s))
        if i < n_pdecls_v:
            var pd = dm.arenas.decls.decl_ids_view(sig.param_decls)[i]
            var pd_pe = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(pd, fp.type_id)
            )
            env.slot_param_exprs[UInt32(i)] = pd_pe
            env.implicit_param_decls[UInt32(i)] = pd
        if fp.has_default and fp.default_expr.is_valid():
            env.symbolic_defaults[
                UInt32(i)
            ] = normalize_mojo_source_default_string_pe(
                dm, diag, target_decl, fp.default_expr
            )

    # Map explicit args (positional or keyword)
    var exp_vals = List[Optional[PValue]](capacity=n_slots)
    var exp_exprs = List[ExprId](capacity=n_slots)
    var exp_types = List[TypeId](capacity=n_slots)
    var exp_holes = List[Bool](capacity=n_slots)
    for _ in range(n_slots):
        exp_vals.append(None)
        exp_exprs.append(ExprId.INVALID)
        exp_types.append(TypeId.INVALID)
        exp_holes.append(False)

    var pos_cursor = 0
    for ai in range(len(explicit_args)):
        var a_pe = explicit_args[ai]
        var kw = explicit_keywords[ai] if ai < len(
            explicit_keywords
        ) else UInt32(0)
        var target_idx = -1
        if kw != 0:
            for si in range(n_slots):
                if m3_specs[si].base.name_sym == kw:
                    target_idx = si
                    break
        else:
            while pos_cursor < n_slots and (
                m3_specs[pos_cursor].passing_mode == ParamPassingMode.infer_only
                or m3_specs[pos_cursor].passing_mode
                == ParamPassingMode.implicit_auto
            ):
                pos_cursor += 1
            if pos_cursor < n_slots:
                target_idx = pos_cursor
                pos_cursor += 1
        if target_idx >= 0 and target_idx < n_slots:
            if not a_pe.is_valid():
                exp_holes[target_idx] = True
            else:
                var ev = eval_param_expr_with_inliner(
                    a_pe,
                    solver.eval_ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    solver.inliner,
                    diag,
                    use_site,
                )
                if ev.kind == EvalOutcomeKind.folded:
                    exp_vals[target_idx] = ev.value
                else:
                    exp_vals[target_idx] = PValue.symbolic_param_expr(a_pe)

    # Deduce `mut` and `origin` from arg_ref_origins (`RefType` / `RefPackType` args)
    var deduced_mut: Optional[OriginMutability] = None
    var deduced_orig: Optional[OriginId] = None
    if len(arg_ref_origins) > 0:
        var valid_origs = List[OriginId]()
        for oi in range(len(arg_ref_origins)):
            var oid = arg_ref_origins[oi]
            if oid.is_valid():
                valid_origs.append(oid)
        if len(valid_origs) > 0:
            var merged_orig: OriginId
            if len(valid_origs) == 1:
                merged_orig = valid_origs[0]
            else:
                var cur_mut = dm.arenas.origins.mutability_of(valid_origs[0])
                for oi in range(1, len(valid_origs)):
                    var om = dm.arenas.origins.mutability_of(valid_origs[oi])
                    if (
                        cur_mut == OriginMutability.imm()
                        or om == OriginMutability.imm()
                    ):
                        cur_mut = OriginMutability.imm()
                merged_orig = dm.arenas.origins.intern_union_typed(
                    valid_origs, cur_mut
                )
            deduced_orig = merged_orig
            deduced_mut = dm.arenas.origins.mutability_of(merged_orig)
            # Populate unbound origin / mut slots
            for si in range(n_slots):
                if exp_vals[si]:
                    continue
                var ptid = pre_align_param(
                    m3_specs[si].base.type_id, dm.arenas.types
                )
                if not ptid.is_valid():
                    continue
                var pk = dm.arenas.types.get(ptid).kind
                var is_orig_slot = False
                if case .origin_type(_) = pk:
                    is_orig_slot = True
                elif is_singleton_origin_struct(
                    ptid, dm.arenas.types, dm.arenas.decls, dm.arenas.interner
                ):
                    is_orig_slot = True
                if is_orig_slot:
                    exp_vals[si] = PValue.origin_val(merged_orig)
                    exp_holes[si] = False
                else:
                    var sname = String(
                        dm.arenas.interner.resolve_ref(
                            m3_specs[si].base.name_sym
                        )
                    )
                    if sname == "mut" or sname == "is_mutable":
                        if case .some(dm_mut) = deduced_mut:
                            if case .mut() = dm_mut:
                                exp_vals[si] = PValue.bool_val(True)
                                exp_holes[si] = False
                            elif case .imm() = dm_mut:
                                exp_vals[si] = PValue.bool_val(False)
                                exp_holes[si] = False

    # Also infer `mut` from bound origin slot when origin was explicitly passed (e.g. Span[Int, my_orig])
    for si in range(n_slots):
        if case .some(ov) = exp_vals[si]:
            if case .origin_val(oid) = ov:
                var om = dm.arenas.origins.mutability_of(oid)
                deduced_orig = oid
                deduced_mut = om
                for mj in range(n_slots):
                    if exp_vals[mj]:
                        continue
                    var mname = String(
                        dm.arenas.interner.resolve_ref(
                            m3_specs[mj].base.name_sym
                        )
                    )
                    if mname == "mut" or mname == "is_mutable":
                        if case .mut() = om:
                            exp_vals[mj] = PValue.bool_val(True)
                            exp_holes[mj] = False
                        elif case .imm() = om:
                            exp_vals[mj] = PValue.bool_val(False)
                            exp_holes[mj] = False
            elif case .struct_val(stid, _) = ov:
                if is_singleton_origin_struct(
                    stid, dm.arenas.types, dm.arenas.decls, dm.arenas.interner
                ):
                    var s_can = pre_align_param(stid, dm.arenas.types)
                    if case .struct_type(_, sps) = dm.arenas.types.get(
                        s_can
                    ).kind:
                        var pv = dm.arenas.types.param_slice_view(sps)
                        if len(pv) > 0:
                            var first_pe = pv[0]
                            if first_pe.is_valid() and Int(first_pe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .value(
                                    .bool_val(is_m)
                                ) = dm.arenas.param_exprs.nodes[
                                    Int(first_pe.raw)
                                ]:
                                    deduced_mut = (
                                        OriginMutability.mut() if is_m else OriginMutability.imm()
                                    )

    _resolve_slot_alias_pvals(slots, dm, diag)
    _append_resolved_where_constraints(env, sig.where_constraints, dm, diag)

    var pinf_res = run_param_inf_staged(
        diag,
        slots,
        env,
        solver.eval_ctx.assumptions,
        dm.arenas.param_exprs,
        dm.arenas.types,
        dm.arenas.origins,
        target_decl,
        ImmSpan(exp_vals),
        ImmSpan(exp_exprs),
        ImmSpan(exp_types),
        ImmSpan(exp_holes),
        ParamBindingMode.standard,
        solver.deferred_ctx.can_declare_implicit,
        False,
    )

    var resolved_tid = sig.type_id
    if case .meta_type(inner_t) = dm.arenas.types.get(
        pre_align_param(sig.type_id, dm.arenas.types)
    ).kind:
        resolved_tid = inner_t

    var entry = dm.arenas.decls.get_entry(target_decl).copy()
    if entry.kind == DeclKind.alias_decl and dm.arenas.decls.has_body(
        target_decl
    ):
        var body = dm.arenas.decls.get_body(target_decl).copy()
        if case .some(cv) = body.comptime_value:
            if case .type_val(tv) = cv:
                resolved_tid = tv

    if pinf_res.success and len(pinf_res.resolved_params) > 0:
        for rpi in range(len(pinf_res.resolved_params)):
            pinf_res.resolved_params[
                rpi
            ] = resolve_mojo_source_alias_refs_in_pe(
                dm, diag, pinf_res.resolved_params[rpi]
            )
        var repl = IndexParameterReplacer.full(
            ImmSpan(pinf_res.resolved_params)
        )
        resolved_tid = repl.replace_type(
            resolved_tid,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            diag,
            use_site,
        )
        # Also substitute ParamDeclRefs for alias params
        var d_map = Dict[DeclId, ParamExprId]()
        var pdecls_post = dm.arenas.decls.decl_ids_view(sig.param_decls)
        for i in range(len(pdecls_post)):
            if (
                i < len(pinf_res.resolved_params)
                and pinf_res.resolved_params[i].is_valid()
            ):
                d_map[pdecls_post[i]] = pinf_res.resolved_params[i]
        if len(d_map) > 0:
            resolved_tid = subst_decl_refs_in_type(
                resolved_tid,
                d_map,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=True,
                unwrap_upcast=False,
            )

    return OriginAliasResolution(
        pinf_res.success,
        resolved_tid,
        deduced_mut,
        deduced_orig,
        pinf_res^,
    )


def _resolve_deferred_explicit_slots(
    mut slots: List[ParamInfSlot],
    env: ParamMatcherEnv,
    explicit_args: ImmSpan[Optional[PValue], _],
):
    """Resolves `deferred_explicit` slots, transitioning to `bound_explicit` ONLY after
    `slots[i].value` is populated with `Some(v)` (`MOCO-3300`).
    """
    var made_progress = True
    while made_progress:
        made_progress = False
        for i in range(len(slots)):
            if slots[i].state == ParamSlotState.deferred_explicit:
                var spec_tid = slots[i].spec.base.type_id
                var synth_tid = slots[i].deferred_type
                if synth_tid.is_valid():
                    if env.match_type_into_slots(spec_tid, synth_tid, slots):
                        made_progress = True
                if env.dependencies_resolved(spec_tid, ImmSpan(slots)):
                    var resolved_val: Optional[PValue] = None
                    if i < len(explicit_args):
                        if case .some(val) = explicit_args[i]:
                            resolved_val = val
                    if not resolved_val and slots[i].deferred_expr.is_valid():
                        resolved_val = env.eval_deferred_explicit(
                            slots[i].deferred_expr, spec_tid, ImmSpan(slots)
                        )
                    if case .some(v) = resolved_val:
                        slots[i].value = v
                        slots[i].state = ParamSlotState.bound_explicit
                        made_progress = True


def _resolve_deferred_explicit_slots_with_solver(
    mut slots: List[ParamInfSlot],
    env: ParamMatcherEnv,
    explicit_args: ImmSpan[Optional[PValue], _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
):
    """Full arena-aware Stage 3 fixpoint loop (MOCO-3300)."""
    var made_progress = True
    while made_progress:
        made_progress = False
        for i in range(len(slots)):
            if slots[i].state == ParamSlotState.deferred_explicit:
                var spec_tid = slots[i].spec.base.type_id
                var synth_tid = slots[i].deferred_type
                if synth_tid.is_valid():
                    if env.match_type_into_slots_structural(
                        spec_tid, synth_tid, slots, solver, dm, diag, use_site
                    ):
                        made_progress = True
                if env.dependencies_resolved_in_arena(
                    spec_tid,
                    ImmSpan(slots),
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                ):
                    var resolved_val: Optional[PValue] = None
                    if i < len(explicit_args):
                        if case .some(val) = explicit_args[i]:
                            resolved_val = val
                    if not resolved_val and slots[i].deferred_expr.is_valid():
                        resolved_val = env.eval_deferred_explicit(
                            slots[i].deferred_expr, spec_tid, ImmSpan(slots)
                        )
                    if case .some(v) = resolved_val:
                        slots[i].value = v
                        slots[i].state = ParamSlotState.bound_explicit
                        made_progress = True


def _propagate_body_equalities(
    mut slots: List[ParamInfSlot], env: ParamMatcherEnv
):
    var eq_progress = True
    while eq_progress:
        eq_progress = False
        for i in range(len(env.body_equalities)):
            var edge = env.body_equalities[i]
            var l = Int(edge.lhs_slot)
            var r = Int(edge.rhs_slot)
            if l < len(slots) and r < len(slots):
                if case .some(lv) = slots[l].value:
                    if not slots[r].value:
                        slots[r].value = lv
                        slots[r].state = ParamSlotState.bound_inferred
                        slots[r].has_symbolic_quote = slots[
                            l
                        ].has_symbolic_quote
                        eq_progress = True
                elif case .some(rv) = slots[r].value:
                    slots[l].value = rv
                    slots[l].state = ParamSlotState.bound_inferred
                    slots[l].has_symbolic_quote = slots[r].has_symbolic_quote
                    eq_progress = True


def run_param_inf_staged(
    mut diag: DiagnosticEngine,
    mut slots: List[ParamInfSlot],
    mut env: ParamMatcherEnv,
    mut assumptions: WhereAssumptionSet,
    mut expr_store: ParamExprStore,
    mut type_arena: TypeArena,
    target_decl: DeclId,
    explicit_args: ImmSpan[Optional[PValue], _],
    explicit_deferred_exprs: ImmSpan[ExprId, _],
    explicit_deferred_types: ImmSpan[TypeId, _],
    explicitly_unbound_holes: ImmSpan[Bool, _],
    mode: ParamBindingMode,
    can_declare_implicit: Bool,
    has_runtime_args: Bool,
    constraint_arena: ConstraintArena = ConstraintArena(),
) -> ParamInfResult:
    var empty_origins = OriginArena(0, 0)
    return _run_param_inf_staged_impl(
        diag,
        False,
        empty_origins,
        slots,
        env,
        assumptions,
        expr_store,
        type_arena,
        constraint_arena,
        target_decl,
        explicit_args,
        explicit_deferred_exprs,
        explicit_deferred_types,
        explicitly_unbound_holes,
        mode,
        can_declare_implicit,
        has_runtime_args,
    )


def run_param_inf_staged(
    mut diag: DiagnosticEngine,
    mut slots: List[ParamInfSlot],
    mut env: ParamMatcherEnv,
    mut assumptions: WhereAssumptionSet,
    mut expr_store: ParamExprStore,
    mut type_arena: TypeArena,
    mut origin_arena: OriginArena,
    target_decl: DeclId,
    explicit_args: ImmSpan[Optional[PValue], _],
    explicit_deferred_exprs: ImmSpan[ExprId, _],
    explicit_deferred_types: ImmSpan[TypeId, _],
    explicitly_unbound_holes: ImmSpan[Bool, _],
    mode: ParamBindingMode,
    can_declare_implicit: Bool,
    has_runtime_args: Bool,
    constraint_arena: ConstraintArena = ConstraintArena(),
) -> ParamInfResult:
    return _run_param_inf_staged_impl(
        diag,
        True,
        origin_arena,
        slots,
        env,
        assumptions,
        expr_store,
        type_arena,
        constraint_arena,
        target_decl,
        explicit_args,
        explicit_deferred_exprs,
        explicit_deferred_types,
        explicitly_unbound_holes,
        mode,
        can_declare_implicit,
        has_runtime_args,
    )


def _run_default_eval_fixpoint(
    mut diag: DiagnosticEngine,
    mut slots: List[ParamInfSlot],
    env: ParamMatcherEnv,
    explicitly_unbound: ImmSpan[Bool, _],
    mut expr_store: ParamExprStore,
    mut type_arena: TypeArena,
    mut origin_arena: OriginArena,
    has_origin_arena: Bool,
    allow_symbolic_quote: Bool,
) -> Bool:
    var any_progress = False
    var progress = True
    while progress:
        progress = False
        for i in range(len(slots)):
            if (
                explicitly_unbound[i]
                or slots[i].state != ParamSlotState.unbound
                or not slots[i].spec.base.has_default
            ):
                continue
            var def_opt = env.eval_default(
                diag,
                i,
                ImmSpan(slots),
                expr_store,
                type_arena,
                origin_arena,
                allow_symbolic_quote=allow_symbolic_quote,
            ) if has_origin_arena else env.eval_default(
                diag,
                i,
                ImmSpan(slots),
                expr_store,
                allow_symbolic_quote=allow_symbolic_quote,
            )
            if case .some(val) = def_opt:
                slots[i].value = val
                slots[i].state = ParamSlotState.bound_default
                if allow_symbolic_quote:
                    slots[i].has_symbolic_quote = True
                progress = True
                any_progress = True
    return any_progress


def _run_param_inf_staged_impl(
    mut diag: DiagnosticEngine,
    has_origin_arena: Bool,
    mut origin_arena: OriginArena,
    mut slots: List[ParamInfSlot],
    mut env: ParamMatcherEnv,
    mut assumptions: WhereAssumptionSet,
    mut expr_store: ParamExprStore,
    mut type_arena: TypeArena,
    constraint_arena: ConstraintArena,
    target_decl: DeclId,
    explicit_args: ImmSpan[Optional[PValue], _],
    explicit_deferred_exprs: ImmSpan[ExprId, _],
    explicit_deferred_types: ImmSpan[TypeId, _],
    explicitly_unbound_holes: ImmSpan[Bool, _],
    mode: ParamBindingMode,
    can_declare_implicit: Bool,
    has_runtime_args: Bool,
) -> ParamInfResult:
    """6-stage ParamInf driver fixing MOCO-3300 and dependent-default `_` holes.
    """
    var saved_slot_bindings = assumptions.slot_expr_bindings.copy()
    var saved_fixed_values = assumptions.fixed_values.copy()

    var count = len(slots)
    var explicitly_unbound = List[Bool](capacity=count)
    var has_explicitly_unbound = False
    for i in range(count):
        var is_hole = slots[i].explicitly_unbound or (
            i < len(explicitly_unbound_holes) and explicitly_unbound_holes[i]
        )
        slots[i].explicitly_unbound = is_hole
        explicitly_unbound.append(is_hole)
        if is_hole:
            has_explicitly_unbound = True

    # Stage 1: Bind non-dependent explicit [...] arguments; defer dependent ones; skip `_` holes.
    for i in range(count):
        if explicitly_unbound[i]:
            continue
        if (
            slots[i].state == ParamSlotState.bound_explicit
            or slots[i].state == ParamSlotState.bound_inferred
        ):
            continue
        var has_explicit_val = False
        if i < len(explicit_args):
            if case .some(_) = explicit_args[i]:
                has_explicit_val = True
        var has_def_expr = (
            i < len(explicit_deferred_exprs)
            and explicit_deferred_exprs[i].is_valid()
        )
        if has_explicit_val or has_def_expr:
            var deps_ok = env.dependencies_resolved(
                slots[i].spec.base.type_id, ImmSpan(slots)
            )
            if has_def_expr or not deps_ok:
                slots[i].deferred_expr = explicit_deferred_exprs[
                    i
                ] if has_def_expr else ExprId.INVALID
                slots[i].deferred_type = (
                    explicit_deferred_types[i] if i
                    < len(explicit_deferred_types) else TypeId.INVALID
                )
                slots[i].state = ParamSlotState.deferred_explicit
            elif i < len(explicit_args):
                if case .some(val) = explicit_args[i]:
                    slots[i].value = val
                    slots[i].state = ParamSlotState.bound_explicit

    # Stage 2: Unify runtime (...) call arguments via ParamMatcher.
    if has_runtime_args:
        for i in range(len(env.runtime_arg_types)):
            var rt_pair = env.runtime_arg_types[i]
            var slot_idx = Int(rt_pair[0])
            if slot_idx < len(slots) and not explicitly_unbound[slot_idx]:
                _ = env.match_type_into_slots(
                    slots[slot_idx].spec.base.type_id, rt_pair[1], slots
                )

    # Stage 3 (MOCO-3300 fixpoint): Re-resolve deferred_explicit BEFORE defaults.
    _resolve_deferred_explicit_slots(slots, env, explicit_args)

    # Stage 4: Propagate body / where equalities (`T == U`).
    _propagate_body_equalities(slots, env)

    # Stage 5: Fixed-point materialize defaults (suppressed under with_ellipsis).
    if mode != ParamBindingMode.with_ellipsis:
        for _ in range(len(slots) + 2):
            var outer_progress = _run_default_eval_fixpoint(
                diag,
                slots,
                env,
                explicitly_unbound,
                expr_store,
                type_arena,
                origin_arena,
                has_origin_arena,
                allow_symbolic_quote=False,
            )
            var before_bound = 0
            for i in range(len(slots)):
                if slots[i].value:
                    before_bound += 1
            _resolve_deferred_explicit_slots(slots, env, explicit_args)
            _propagate_body_equalities(slots, env)
            var after_bound = 0
            for i in range(len(slots)):
                if slots[i].value:
                    after_bound += 1
            if after_bound > before_bound:
                outer_progress = True
            if not outer_progress:
                break

        # Post-fixpoint symbolic default pass (QuoteNode for NestedDeps[_], Chain[_], TwoDepsRev[5, _]).
        if (
            not can_declare_implicit
            and has_explicitly_unbound
            and (
                mode == ParamBindingMode.standard
                or mode == ParamBindingMode.contextual
            )
        ):
            _ = _run_default_eval_fixpoint(
                diag,
                slots,
                env,
                explicitly_unbound,
                expr_store,
                type_arena,
                origin_arena,
                has_origin_arena,
                allow_symbolic_quote=True,
            )

    # Stage 6a: ImplicitParamManager declaration (only non-defaulted / explicitly_unbound / with_ellipsis)
    var declared_any_implicit = False
    if can_declare_implicit:
        for i in range(len(slots)):
            if (
                slots[i].value
                or slots[i].state == ParamSlotState.deferred_explicit
            ):
                continue
            if (
                explicitly_unbound[i]
                or not slots[i].spec.base.has_default
                or mode == ParamBindingMode.with_ellipsis
            ):
                env.implicit_decls.append(UInt32(i))
                slots[i].state = ParamSlotState.bound_inferred
                # Use non-colliding synthetic high-bit DeclId when no real DeclId is registered
                var decl_id = DeclId(UInt32(0x8000_0000) | UInt32(i))
                if case .some(existing_decl) = env.implicit_param_decls.find(
                    UInt32(i)
                ):
                    decl_id = existing_decl
                var implicit_ref = expr_store.intern(
                    ParamExprNode.param_decl_ref(
                        decl_id, slots[i].spec.base.type_id
                    )
                )
                if case .some(slot_expr) = env.slot_param_exprs.find(UInt32(i)):
                    if case .param_decl_ref(_, _) = expr_store.nodes[
                        Int(slot_expr.raw)
                    ]:
                        implicit_ref = slot_expr
                slots[i].value = PValue.symbolic_param_expr(implicit_ref)
                assumptions.slot_expr_bindings[implicit_ref] = UInt32(i)
                declared_any_implicit = True

    if declared_any_implicit and mode != ParamBindingMode.with_ellipsis:
        for _ in range(len(slots) + 2):
            var re_progress = _run_default_eval_fixpoint(
                diag,
                slots,
                env,
                explicitly_unbound,
                expr_store,
                type_arena,
                origin_arena,
                has_origin_arena,
                allow_symbolic_quote=False,
            )
            _resolve_deferred_explicit_slots(slots, env, explicit_args)
            _propagate_body_equalities(slots, env)
            if not re_progress:
                break
        _ = _run_default_eval_fixpoint(
            diag,
            slots,
            env,
            explicitly_unbound,
            expr_store,
            type_arena,
            origin_arena,
            has_origin_arena,
            allow_symbolic_quote=True,
        )

    # Bind remaining unbound variadic parameter packs to empty lists in standard mode
    if mode == ParamBindingMode.standard:
        for i in range(len(slots)):
            if (
                slots[i].state == ParamSlotState.unbound
                and not explicitly_unbound[i]
                and (
                    slots[i].spec.passing_mode == ParamPassingMode.variadic_vals
                    or slots[i].spec.passing_mode
                    == ParamPassingMode.variadic_types
                )
            ):
                slots[i].value = PValue.param_list_val(
                    slots[i].spec.base.type_id, SliceSpan.EMPTY
                )
                slots[i].state = ParamSlotState.bound_default

    # Stage 6b: Finalize resolved params, rebind quoted defaults, build GeneratorType, partition where
    var resolved = List[ParamExprId](capacity=len(slots))
    var all_bound = True
    var has_remaining_unbound = False
    var has_any_quoted = False
    var unbound_rank: UInt16 = 0
    var gen_params = List[M3FnParamSpec]()
    var gen_fn_params = List[FnParamSpec]()
    var gen_slot_exprs = List[ParamExprId]()
    var orig_to_gen_rank = Dict[UInt32, UInt32]()
    var rebind_bindings = List[ParamExprId](capacity=len(slots))
    var rebind_locals = Dict[UInt16, ParamExprId]()
    var orig_quoted = List[ParamExprId](capacity=len(slots))
    for i in range(len(slots)):
        if case .some(slot_expr) = env.slot_param_exprs.find(UInt32(i)):
            assumptions.slot_expr_bindings[slot_expr] = UInt32(i)

        if case .some(bound_val) = slots[i].value:
            var entry_expr: ParamExprId
            if (
                slots[i].state == ParamSlotState.bound_inferred
                and UInt32(i) in env.implicit_decls
            ):
                if case .symbolic_param_expr(imp_expr) = bound_val:
                    entry_expr = imp_expr
                else:
                    entry_expr = expr_store.intern(
                        ParamExprNode.value(bound_val)
                    )
            else:
                entry_expr = expr_store.intern(ParamExprNode.value(bound_val))
            resolved.append(entry_expr)
            rebind_bindings.append(entry_expr)
            if slots[i].has_symbolic_quote:
                rebind_locals[UInt16(i)] = entry_expr
                orig_quoted.append(entry_expr)
                has_any_quoted = True
            else:
                orig_quoted.append(ParamExprId.INVALID)
        elif slots[i].state == ParamSlotState.deferred_explicit:
            all_bound = False
            resolved.append(ParamExprId.INVALID)
            rebind_bindings.append(ParamExprId.INVALID)
            orig_quoted.append(ParamExprId.INVALID)
        elif not can_declare_implicit and (
            explicitly_unbound[i] or mode == ParamBindingMode.with_ellipsis
        ):
            has_remaining_unbound = True
            orig_to_gen_rank[UInt32(i)] = UInt32(unbound_rank)
            var unbound_ref = expr_store.intern(
                ParamExprNode.param_index_ref(
                    0, unbound_rank, slots[i].spec.base.type_id
                )
            )
            unbound_rank += 1
            resolved.append(unbound_ref)
            rebind_bindings.append(ParamExprId.INVALID)
            orig_quoted.append(ParamExprId.INVALID)
            gen_params.append(slots[i].spec)
            gen_fn_params.append(slots[i].spec.base)
            if case .some(slot_expr) = env.slot_param_exprs.find(UInt32(i)):
                gen_slot_exprs.append(slot_expr)
            else:
                gen_slot_exprs.append(unbound_ref)
        else:
            if mode != ParamBindingMode.contextual:
                all_bound = False
            resolved.append(ParamExprId.INVALID)
            rebind_bindings.append(ParamExprId.INVALID)
            orig_quoted.append(ParamExprId.INVALID)

    var mut_c_arena = ConstraintArena()
    if all_bound and has_any_quoted:
        var rebind_max = len(slots) + 1
        for _ in range(rebind_max):
            var rebind_progress = False
            var replacer = IndexParameterReplacer.partial_with_locals(
                ImmSpan(rebind_bindings), rebind_locals
            )
            for i in range(len(slots)):
                if not orig_quoted[i].is_valid():
                    continue
                var _sp_pi1 = diag.begin_spec_scope()
                var rebound = replacer.replace_expr(
                    orig_quoted[i],
                    expr_store,
                    type_arena,
                    origin_arena,
                    mut_c_arena,
                    diag,
                    FileSpan.INVALID,
                )
                diag.end_spec_scope_rollback(_sp_pi1)
                if rebound != rebind_bindings[i]:
                    rebind_bindings[i] = rebound
                    rebind_locals[UInt16(i)] = rebound
                    resolved[i] = rebound
                    if Int(rebound.raw) < len(expr_store.nodes):
                        if case .value(pv) = expr_store.nodes[Int(rebound.raw)]:
                            slots[i].value = pv
                    rebind_progress = True
            if not rebind_progress:
                break

    if has_origin_arena:
        assumptions.sync_symbolic_types(type_arena, expr_store, origin_arena)
    else:
        assumptions.sync_symbolic_types(type_arena, expr_store)
    var allow_deferral = has_remaining_unbound or can_declare_implicit
    var where_part = env.partition_where_constraints(
        diag,
        ImmSpan(slots),
        assumptions,
        expr_store,
        type_arena,
        origin_arena,
        allow_deferral,
        constraint_arena,
    ) if has_origin_arena else env.partition_where_constraints(
        diag,
        ImmSpan(slots),
        assumptions,
        expr_store,
        type_arena,
        allow_deferral,
        constraint_arena,
    )
    var unprovable = where_part.unprovable.copy()
    var deferred_cids = where_part.deferred.copy()
    var ok = all_bound and len(unprovable) == 0

    var gen_tid = TypeId.INVALID
    var gen_val: Optional[PValue] = None
    var gen_fixed_values = List[Tuple[ParamExprId, PValue]]()
    var gen_quoted_slots = List[Tuple[UInt32, ParamExprId]]()
    var gen_symbolic_defaults = List[GeneratorDefaultSpec]()
    if ok and has_remaining_unbound and not can_declare_implicit:
        for i in range(len(slots)):
            if slots[i].has_symbolic_quote:
                if case .some(slot_expr) = env.slot_param_exprs.find(UInt32(i)):
                    gen_quoted_slots.append((UInt32(i), slot_expr))
            else:
                if case .some(bv) = slots[i].value:
                    if case .some(slot_expr) = env.slot_param_exprs.find(
                        UInt32(i)
                    ):
                        gen_fixed_values.append((slot_expr, bv))
            if case .some(gen_rank) = orig_to_gen_rank.find(UInt32(i)):
                if case .some(sym_def) = env.symbolic_defaults.find(UInt32(i)):
                    var def_replacer = (
                        IndexParameterReplacer.partial_with_locals(
                            ImmSpan(rebind_bindings), rebind_locals
                        )
                    )
                    var _sp_pi2 = diag.begin_spec_scope()
                    var rebound_def = def_replacer.replace_expr(
                        sym_def,
                        expr_store,
                        type_arena,
                        origin_arena,
                        mut_c_arena,
                        diag,
                        FileSpan.INVALID,
                    )
                    diag.end_spec_scope_rollback(_sp_pi2)
                    var remapped_deps = List[UInt32]()
                    if case .some(orig_deps) = env.default_param_deps.find(
                        UInt32(i)
                    ):
                        for d_idx in range(len(orig_deps)):
                            if case .some(dep_rank) = orig_to_gen_rank.find(
                                orig_deps[d_idx]
                            ):
                                remapped_deps.append(dep_rank)
                    gen_symbolic_defaults.append(
                        GeneratorDefaultSpec(
                            gen_rank, rebound_def, remapped_deps^
                        )
                    )
        var bound_slice = expr_store.push_args(ImmSpan(resolved))
        var body_slice = type_arena.intern_param_slice(ImmSpan(resolved))
        var body_tid = type_arena.intern(
            TypeKind.struct_type(target_decl, body_slice)
        )
        var gen_params_span = type_arena.intern_fn_param_slice(
            ImmSpan(gen_fn_params)
        )
        var gen_cids_span = type_arena.intern_constraint_slice(
            ImmSpan(deferred_cids)
        )
        gen_tid = type_arena.intern(
            TypeKind.generator_type(gen_params_span, body_tid, gen_cids_span)
        )
        gen_val = PValue.generator_val(target_decl, bound_slice)

    assumptions.slot_expr_bindings = saved_slot_bindings^
    assumptions.fixed_values = saved_fixed_values^

    return ParamInfResult(
        success=ok,
        resolved_params=resolved^,
        unprovable_constraints=unprovable^,
        deferred_constraints=deferred_cids^,
        generator_params=gen_params^,
        generator_slot_exprs=gen_slot_exprs^,
        generator_type=gen_tid,
        generator_val=gen_val,
        primary_diag=DiagId.INVALID,
        generator_fixed_values=gen_fixed_values^,
        generator_quoted_slots=gen_quoted_slots^,
        generator_symbolic_defaults=gen_symbolic_defaults^,
    )


def _extract_operand_pval_and_type(
    op: CallOperand,
    m4: M4InferenceState,
    type_arena: TypeArena,
) -> Tuple[Optional[PValue], TypeId, Optional[DiagId]]:
    match op.value:
        case .error_val(d):
            return (None, TypeId.INVALID, d)
        case .cvalue_idx(idx):
            if Int(idx) < len(m4.cvalues):
                ref cv = m4.cvalues[Int(idx)]
                if type_arena.is_error_type(
                    type_arena.resolve_canonical(cv.type_id)
                ):
                    if case .error_type(d) = type_arena.get(
                        type_arena.resolve_canonical(cv.type_id)
                    ).kind:
                        return (cv.pval, cv.type_id, d)
                return (cv.pval, cv.type_id, None)
        case .uvalue(uv):
            if case .unresolved_lambda(_, info_idx) = uv:
                if Int(info_idx) < len(m4.unresolved_lambdas):
                    var lft = m4.unresolved_lambdas[
                        Int(info_idx)
                    ].provisional_fn_type
                    return (None, lft, None)
    return (None, TypeId.INVALID, None)


def assign_operands_to_pogs(
    param_specs: ImmSpan[M3FnParamSpec, _],
    operands: ImmSpan[CallOperand, _],
    m4: M4InferenceState,
    mut eval_ctx: EvalContext,
    mut diag: DiagnosticEngine,
    interner: StringInterner,
    call_span: FileSpan,
    is_param_list: Bool = False,
    has_kwargs_param: Bool = False,
    is_speculative: Bool = False,
    has_trailing_ellipsis: Bool = False,
) -> PogAssignmentResult:
    var empty_wildcards = List[Int]()
    return assign_operands_to_pogs(
        param_specs,
        operands,
        m4,
        eval_ctx,
        diag,
        interner,
        call_span,
        is_param_list,
        has_kwargs_param,
        is_speculative,
        has_trailing_ellipsis,
        explicit_wildcard_indices=ImmSpan(empty_wildcards),
    )


def assign_operands_to_pogs(
    param_specs: ImmSpan[M3FnParamSpec, _],
    operands: ImmSpan[CallOperand, _],
    m4: M4InferenceState,
    mut eval_ctx: EvalContext,
    mut diag: DiagnosticEngine,
    interner: StringInterner,
    call_span: FileSpan,
    is_param_list: Bool = False,
    has_kwargs_param: Bool = False,
    is_speculative: Bool = False,
    has_trailing_ellipsis: Bool = False,
    *,
    explicit_wildcard_indices: ImmSpan[Int, _],
) -> PogAssignmentResult:
    """Assigns call/subscript operands onto parameter slots (`CallOperands.assign_to_pogs`, `04` §2.1).

    - Enforces `validate_param_or_arg_list` (single-`*` rule, no `**kwargs` in `[...]`).
    - Rejects `*_` / `**_` and positional args after `...` (`validate_hole_usage`).
    - Skips `implicit_auto` slots and rejects explicit keyword passes to `implicit_auto` or `pos_only`.
    - Enforces `infer_only` (`//`) keyword-only binding.
    - Tracks `passes_var_arg` and `num_param_bindings`.
    """
    var n_slots = len(param_specs)
    var slot_ops = List[List[Int]](capacity=n_slots)
    var exp_vals = List[Optional[PValue]](capacity=n_slots)
    var exp_exprs = List[ExprId](capacity=n_slots)
    var exp_types = List[TypeId](capacity=n_slots)
    var exp_holes = List[Bool](capacity=n_slots)
    for _ in range(n_slots):
        slot_ops.append(List[Int]())
        exp_vals.append(None)
        exp_exprs.append(ExprId.INVALID)
        exp_types.append(TypeId.INVALID)
        exp_holes.append(False)

    var fail_empty = PogAssignmentResult(
        False,
        List[List[Int]](),
        List[Optional[PValue]](),
        List[ExprId](),
        List[TypeId](),
        List[Bool](),
        ParamBindingMode.standard,
        False,
        0,
        DiagId.INVALID,
        String(""),
    )

    var spec_tok = SpecToken(0)
    var diag_mark = diag.checkpoint()
    var rec_len_before = len(diag.records)
    if is_speculative:
        spec_tok = eval_ctx.begin_speculative_diags()

    var order_ok: Bool
    if is_speculative:
        var _sp_spec_diag = diag.begin_spec_scope()
        order_ok = validate_param_or_arg_list(
            param_specs,
            is_param_list,
            diag,
            call_span,
            has_kwargs_param,
        )
        diag.end_spec_scope_rollback(_sp_spec_diag)
    else:
        order_ok = validate_param_or_arg_list(
            param_specs,
            is_param_list,
            diag,
            call_span,
            has_kwargs_param,
        )
    if not order_ok:
        var err_d = DiagId.INVALID
        if not is_speculative:
            if diag.is_in_spec_scope():
                if len(diag.spec_records) > Int(diag_mark):
                    err_d = DiagId(DiagnosticEngine.DIAG_SPEC_BIT | diag_mark)
            elif len(diag.records) > rec_len_before:
                err_d = DiagId(UInt32(rec_len_before))
        if is_speculative:
            eval_ctx.discard_speculative_diags(spec_tok, diag)
            eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
            diag.rollback_speculative(diag_mark)
        fail_empty.error_diag = err_d
        fail_empty.failure_reason = String("invalid parameter passing order")
        return fail_empty^

    var mode = (
        ParamBindingMode.with_ellipsis if has_trailing_ellipsis else ParamBindingMode.standard
    )
    var passes_var_arg = False
    var num_param_bindings: UInt32 = 0
    var seen_ellipsis = has_trailing_ellipsis
    var variadic_slot: Int = -1
    for si in range(n_slots):
        var pm = param_specs[si].passing_mode
        if (
            pm == ParamPassingMode.variadic_types
            or pm == ParamPassingMode.variadic_vals
        ):
            variadic_slot = si
            break

    var pos_cursor = 0
    var bound_flags = List[Bool](capacity=n_slots)
    for _ in range(n_slots):
        bound_flags.append(False)

    var hole_set = Set[Int]()
    for hi in range(len(explicit_wildcard_indices)):
        hole_set.add(explicit_wildcard_indices[hi])

    for oi in range(len(operands)):
        ref op = operands[oi]
        var is_ellipsis = False
        if case .cvalue_idx(cvi) = op.value:
            if Int(cvi) < len(m4.cvalues):
                if case .some(pv) = m4.cvalues[Int(cvi)].pval:
                    if case .ellipsis_val() = pv:
                        is_ellipsis = True
        if is_ellipsis:
            seen_ellipsis = True
            mode = ParamBindingMode.with_ellipsis
            continue

        var is_star = op.unpack_style == ArgUnpackStyle.star_args
        var is_star_star = op.unpack_style == ArgUnpackStyle.star_star_kwargs
        var is_kw = (
            op.unpack_style == ArgUnpackStyle.keyword or op.keyword_sym != 0
        )
        var is_wild = oi in hole_set

        if is_param_list and is_star_star:
            var msg = String(
                "variadic keyword arguments are not supported in '[...]'"
            )
            var did = DiagId.INVALID
            if not is_speculative:
                did = diag.emit("invalid-param-passing-kind", call_span, msg)
            else:
                eval_ctx.discard_speculative_diags(spec_tok, diag)
                eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
                diag.rollback_speculative(diag_mark)
            fail_empty.error_diag = did
            fail_empty.failure_reason = msg
            return fail_empty^

        if not is_speculative:
            if case .some(hdid) = validate_hole_usage(
                is_star or is_star_star,
                is_wild,
                seen_ellipsis,
                is_kw,
                call_span,
                diag,
            ):
                fail_empty.error_diag = hdid
                fail_empty.failure_reason = String(
                    "invalid hole or post-ellipsis argument"
                )
                return fail_empty^
        else:
            if (is_star or is_star_star) and is_wild:
                eval_ctx.discard_speculative_diags(spec_tok, diag)
                eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
                diag.rollback_speculative(diag_mark)
                fail_empty.failure_reason = String(
                    "cannot use '_' as a variadic argument"
                )
                return fail_empty^
            if seen_ellipsis and not is_kw:
                eval_ctx.discard_speculative_diags(spec_tok, diag)
                eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
                diag.rollback_speculative(diag_mark)
                fail_empty.failure_reason = String(
                    "parameter after '...' must be passed by keyword"
                )
                return fail_empty^

        if is_kw:
            var matched_idx = -1
            for si in range(n_slots):
                if param_specs[si].base.name_sym == op.keyword_sym:
                    matched_idx = si
                    break
            if matched_idx < 0:
                if has_kwargs_param and not is_param_list:
                    passes_var_arg = True
                    num_param_bindings += 1
                    continue
                var kname = String(interner.resolve_ref(op.keyword_sym))
                var msg = String("unexpected keyword argument '", kname, "'")
                var did = DiagId.INVALID
                if not is_speculative:
                    did = diag.emit(
                        "unexpected-keyword-argument", call_span, msg
                    )
                else:
                    eval_ctx.discard_speculative_diags(spec_tok, diag)
                    eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
                    diag.rollback_speculative(diag_mark)
                fail_empty.error_diag = did
                fail_empty.failure_reason = msg
                return fail_empty^

            var pm = param_specs[matched_idx].passing_mode
            if (
                pm == ParamPassingMode.pos_only
                or pm == ParamPassingMode.implicit_auto
                or pm == ParamPassingMode.variadic_vals
                or pm == ParamPassingMode.variadic_types
            ):
                var kname = String(interner.resolve_ref(op.keyword_sym))
                var msg = String(
                    "argument '",
                    kname,
                    "' cannot be passed by keyword",
                )
                var did = DiagId.INVALID
                if not is_speculative:
                    did = diag.emit("invalid-keyword-argument", call_span, msg)
                else:
                    eval_ctx.discard_speculative_diags(spec_tok, diag)
                    eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
                    diag.rollback_speculative(diag_mark)
                fail_empty.error_diag = did
                fail_empty.failure_reason = msg
                return fail_empty^

            if bound_flags[matched_idx]:
                var kname = String(interner.resolve_ref(op.keyword_sym))
                var msg = String("argument '", kname, "' passed multiple times")
                var did = DiagId.INVALID
                if not is_speculative:
                    did = diag.emit(
                        "duplicate-keyword-argument", call_span, msg
                    )
                else:
                    eval_ctx.discard_speculative_diags(spec_tok, diag)
                    eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
                    diag.rollback_speculative(diag_mark)
                fail_empty.error_diag = did
                fail_empty.failure_reason = msg
                return fail_empty^

            bound_flags[matched_idx] = True
            slot_ops[matched_idx].append(oi)
            num_param_bindings += 1
            if is_wild:
                exp_holes[matched_idx] = True
            else:
                exp_exprs[matched_idx] = op.expr
                if case .cvalue_idx(cvi) = op.value:
                    if Int(cvi) < len(m4.cvalues):
                        exp_vals[matched_idx] = m4.cvalues[Int(cvi)].pval
                        exp_types[matched_idx] = m4.cvalues[Int(cvi)].type_id
                elif case .uvalue(.unresolved_lambda(_, lidx)) = op.value:
                    if Int(lidx) < len(m4.unresolved_lambdas):
                        var lft = m4.unresolved_lambdas[
                            Int(lidx)
                        ].provisional_fn_type
                        exp_types[matched_idx] = lft
                        if lft.is_valid():
                            exp_vals[matched_idx] = Optional[PValue](
                                PValue.singleton_val(lft)
                            )
        else:
            if is_star_star:
                if has_kwargs_param and not is_param_list:
                    passes_var_arg = True
                    continue
                var msg = String("unexpected '**kwargs' unpack")
                var did = DiagId.INVALID
                if not is_speculative:
                    did = diag.emit(
                        "unexpected-keyword-argument", call_span, msg
                    )
                else:
                    eval_ctx.discard_speculative_diags(spec_tok, diag)
                    eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
                    diag.rollback_speculative(diag_mark)
                fail_empty.error_diag = did
                fail_empty.failure_reason = msg
                return fail_empty^
            if is_star and variadic_slot < 0:
                var msg = String(
                    "cannot unpack '*' into non-variadic parameter"
                )
                var did = DiagId.INVALID
                if not is_speculative:
                    did = diag.emit("invalid-variadic-unpack", call_span, msg)
                else:
                    eval_ctx.discard_speculative_diags(spec_tok, diag)
                    eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
                    diag.rollback_speculative(diag_mark)
                fail_empty.error_diag = did
                fail_empty.failure_reason = msg
                return fail_empty^

            while pos_cursor < n_slots and (
                param_specs[pos_cursor].passing_mode
                == ParamPassingMode.infer_only
                or param_specs[pos_cursor].passing_mode
                == ParamPassingMode.implicit_auto
            ):
                pos_cursor += 1

            if pos_cursor >= n_slots or (
                param_specs[pos_cursor].passing_mode == ParamPassingMode.kw_only
            ):
                if variadic_slot >= 0 and (
                    pos_cursor >= n_slots or pos_cursor == variadic_slot
                ):
                    slot_ops[variadic_slot].append(oi)
                    bound_flags[variadic_slot] = True
                    passes_var_arg = True
                    continue
                var msg = String("too many positional arguments")
                var did = DiagId.INVALID
                if not is_speculative:
                    did = diag.emit("too-many-arguments", call_span, msg)
                else:
                    eval_ctx.discard_speculative_diags(spec_tok, diag)
                    eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
                    diag.rollback_speculative(diag_mark)
                fail_empty.error_diag = did
                fail_empty.failure_reason = msg
                return fail_empty^

            var cur_pm = param_specs[pos_cursor].passing_mode
            if (
                cur_pm == ParamPassingMode.variadic_types
                or cur_pm == ParamPassingMode.variadic_vals
            ):
                slot_ops[pos_cursor].append(oi)
                bound_flags[pos_cursor] = True
                passes_var_arg = True
            else:
                if is_star:
                    var msg = String(
                        "cannot unpack '*' into non-variadic parameter"
                    )
                    var did = DiagId.INVALID
                    if not is_speculative:
                        did = diag.emit(
                            "invalid-variadic-unpack", call_span, msg
                        )
                    else:
                        eval_ctx.discard_speculative_diags(spec_tok, diag)
                        eval_ctx.end_speculative_diags(
                            spec_tok, diag, commit=False
                        )
                        diag.rollback_speculative(diag_mark)
                    fail_empty.error_diag = did
                    fail_empty.failure_reason = msg
                    return fail_empty^
                bound_flags[pos_cursor] = True
                slot_ops[pos_cursor].append(oi)
                num_param_bindings += 1
                if is_wild:
                    exp_holes[pos_cursor] = True
                else:
                    exp_exprs[pos_cursor] = op.expr
                    if case .cvalue_idx(cvi) = op.value:
                        if Int(cvi) < len(m4.cvalues):
                            exp_vals[pos_cursor] = m4.cvalues[Int(cvi)].pval
                            exp_types[pos_cursor] = m4.cvalues[Int(cvi)].type_id
                    elif case .uvalue(.unresolved_lambda(_, lidx)) = op.value:
                        if Int(lidx) < len(m4.unresolved_lambdas):
                            var lft = m4.unresolved_lambdas[
                                Int(lidx)
                            ].provisional_fn_type
                            exp_types[pos_cursor] = lft
                            if lft.is_valid():
                                exp_vals[pos_cursor] = Optional[PValue](
                                    PValue.singleton_val(lft)
                                )
                pos_cursor += 1

    # Check required missing arguments when not in `with_ellipsis` or `is_param_list`
    if not is_param_list and not has_trailing_ellipsis:
        for si in range(n_slots):
            var pm = param_specs[si].passing_mode
            if (
                pm == ParamPassingMode.variadic_types
                or pm == ParamPassingMode.variadic_vals
            ):
                # Tier-2 OverloadFitness (`05` §6.1): matching a variadic arg slot
                # (even with 0 elements) sets `passes_var_arg = True` so non-variadic
                # overloads beat variadic ones.
                passes_var_arg = True
                continue
            if (
                pm == ParamPassingMode.infer_only
                or pm == ParamPassingMode.implicit_auto
            ):
                continue
            if not bound_flags[si] and not param_specs[si].base.has_default:
                var pname = String(
                    interner.resolve_ref(param_specs[si].base.name_sym)
                )
                var msg = String("missing required argument '", pname, "'")
                var did = DiagId.INVALID
                if not is_speculative:
                    did = diag.emit("missing-argument", call_span, msg)
                else:
                    eval_ctx.discard_speculative_diags(spec_tok, diag)
                    eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
                    diag.rollback_speculative(diag_mark)
                fail_empty.error_diag = did
                fail_empty.failure_reason = msg
                return fail_empty^

    if is_speculative:
        eval_ctx.end_speculative_diags(spec_tok, diag, commit=True)

    return PogAssignmentResult(
        True,
        slot_ops^,
        exp_vals^,
        exp_exprs^,
        exp_types^,
        exp_holes^,
        mode,
        passes_var_arg,
        num_param_bindings,
        DiagId.INVALID,
        String(""),
    )


struct _HoistWildcardsHook[
    def_o: MutOrigin,
    decls_o: MutOrigin,
    int_o: MutOrigin,
    diag_o: MutOrigin,
    idx_o: MutOrigin,
](IrRewriteHook):
    """Hoists nested `generator_type` wildcard holes into `ImplicitParamManager`.
    """

    var is_in_param_list: Bool
    var top_level_module: ModuleId
    var span: FileSpan
    var nest_depth: Int
    var deferred_ctx: Pointer[DeferredTypingContext, Self.def_o]
    var decls: Pointer[DeclArena, Self.decls_o]
    var interner: Pointer[StringInterner, Self.int_o]
    var diag: Pointer[DiagnosticEngine, Self.diag_o]
    var added_indices: Pointer[List[UInt32], Self.idx_o]

    def __init__(
        out self,
        is_in_param_list: Bool,
        top_level_module: ModuleId,
        span: FileSpan,
        nest_depth: Int,
        deferred_ctx: Pointer[DeferredTypingContext, Self.def_o],
        decls: Pointer[DeclArena, Self.decls_o],
        interner: Pointer[StringInterner, Self.int_o],
        diag: Pointer[DiagnosticEngine, Self.diag_o],
        added_indices: Pointer[List[UInt32], Self.idx_o],
    ):
        self.is_in_param_list = is_in_param_list
        self.top_level_module = top_level_module
        self.span = span
        self.nest_depth = nest_depth
        self.deferred_ctx = deferred_ctx
        self.decls = decls
        self.interner = interner
        self.diag = diag
        self.added_indices = added_indices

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
        if self.nest_depth > 32:
            return tid
        if case .generator_type(pspan, body_tid, _) = types.get(tid).kind:
            var pv = _snapshot_fn_params(types, pspan)
            var repl_bindings = List[ParamExprId](capacity=len(pv))
            var owner_mod = (
                self.decls[]
                .get_entry(DeclId(0))
                .owner_module if self.decls[]
                .count()
                > 0 else self.top_level_module
            )
            for i in range(len(pv)):
                var imp_sym = pv[i].name_sym
                if imp_sym == 0:
                    imp_sym = self.interner[].intern(
                        "__implicit_" + String(len(self.added_indices[]))
                    )
                var imp_idx = (
                    self.deferred_ctx[].implicit_manager.declare_implicit_param(
                        imp_sym, pv[i].type_id, self.is_in_param_list
                    )
                )
                self.added_indices[].append(imp_idx)
                var imp_decl = self.decls[].alloc_decl(
                    DeclEntry(
                        DeclKind.param_decl,
                        DeclOriginSource.mojo_source,
                        DeclResolvedness.signature,
                        imp_sym,
                        DeclId.INVALID,
                        owner_mod,
                        ScopeId.INVALID,
                        self.span,
                        False,
                        DiagId.INVALID,
                        DeclEntry.INVALID_ARENA_IDX,
                        DeclEntry.INVALID_ARENA_IDX,
                        0,
                    )
                )
                self.deferred_ctx[].implicit_manager.implicit_param_decls.append(
                    imp_decl
                )
                repl_bindings.append(
                    exprs.intern(
                        ParamExprNode.param_decl_ref(imp_decl, pv[i].type_id)
                    )
                )
            var repl = IndexParameterReplacer.full(ImmSpan(repl_bindings))
            var concrete = repl.replace_type(
                body_tid,
                exprs,
                types,
                origins,
                traits,
                constraints,
                self.diag[],
                self.span,
            )
            var sub_hook = _HoistWildcardsHook(
                self.is_in_param_list,
                self.top_level_module,
                self.span,
                self.nest_depth + 1,
                self.deferred_ctx,
                self.decls,
                self.interner,
                self.diag,
                self.added_indices,
            )
            return run_ir_transform_type(
                concrete, types, exprs, origins, traits, constraints, sub_hook
            )
        return None


def _hoist_wildcards_type_rec(
    tid: TypeId,
    is_in_param_list: Bool,
    mut deferred_ctx: DeferredTypingContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut added_indices: List[UInt32],
    span: FileSpan,
    depth: Int,
) -> TypeId:
    if not tid.is_valid() or depth > 32:
        return tid
    var hook = _HoistWildcardsHook(
        is_in_param_list,
        dm.pg.top_level_module,
        span,
        depth,
        Pointer(to=deferred_ctx),
        Pointer(to=dm.arenas.decls),
        Pointer(to=dm.arenas.interner),
        Pointer(to=diag),
        Pointer(to=added_indices),
    )
    return run_ir_transform_type(
        tid,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        hook,
    )


def hoist_nested_wildcards_to_implicit(
    tid: TypeId,
    is_in_param_list: Bool,
    is_comptime_alias_expansion: Bool,
    mut deferred_ctx: DeferredTypingContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> Tuple[TypeId, List[UInt32], Optional[DiagId]]:
    """Hoists nested `_` holes in nominal structs (`Optional[Pointer[Int, _]]`, `Some[Trait]`)
    into `ImplicitParamManager` (`is_prepend_infer_only = True` in `[...]`, `False` ->
    `implicit_auto` in `(...)`), while leaving inner `_` inside `comptime` aliases
    (`ImmPtr[ImmPtr[T, _], _]`) un-hoisted (`04` §2.3 #2).
    """
    var added_indices = List[UInt32]()
    if not deferred_ctx.can_declare_implicit or is_comptime_alias_expansion:
        return (tid, added_indices^, None)
    var concrete = _hoist_wildcards_type_rec(
        tid,
        is_in_param_list,
        deferred_ctx,
        dm,
        diag,
        added_indices,
        span,
        0,
    )
    return (concrete, added_indices^, None)


def propagate_body_constraints(
    enclosing_fn_decl: DeclId,
    extra_constraints: ImmSpan[ConstraintId, _],
    mut dm: DeclMaterializer,
):
    """Hoists undischarged generator `where`/conformance obligations onto enclosing fn signature (`04` §2.3 #5).
    """
    if len(extra_constraints) == 0 or not dm.arenas.decls.is_valid_id(
        enclosing_fn_decl
    ):
        return
    if not dm.arenas.decls.has_signature(enclosing_fn_decl):
        return
    var sig = dm.arenas.decls.get_signature(enclosing_fn_decl).copy()
    var combined = List[ConstraintId]()
    var seen = Set[ConstraintId]()
    var cur_v = dm.arenas.decls.constraints_view(sig.where_constraints)
    for i in range(len(cur_v)):
        if cur_v[i] not in seen:
            seen.add(cur_v[i])
            combined.append(cur_v[i])
    for i in range(len(extra_constraints)):
        if extra_constraints[i] not in seen:
            seen.add(extra_constraints[i])
            combined.append(extra_constraints[i])
    var new_span = dm.arenas.decls.push_constraints(ImmSpan(combined))
    var sig_idx = Int(
        dm.arenas.decls.get_entry(enclosing_fn_decl).signature_idx
    )
    if sig_idx >= 0 and sig_idx < len(dm.arenas.decls._signatures):
        dm.arenas.decls._signatures[sig_idx].where_constraints = new_span


def resolve_partial_member_alias_sema(
    outer_decl: DeclId,
    outer_bound_exprs: ImmSpan[ParamExprId, _],
    member_name_sym: UInt32,
    member_body_expr: ParamExprId,
    member_is_param_access: Bool,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    member_has_own_params: Bool = False,
    member_decl: DeclId = DeclId.INVALID,
) -> EvalResult:
    """Resolves `Outer[bound_subset].M` (`T2-E2` / `Outer2[Int].M`) preserving bound outer params.
    """
    if not dm.arenas.decls.is_valid_id(outer_decl):
        var did = solver.eval_ctx._emit_diag(
            diag, "invalid-decl", span, "invalid outer type declaration"
        )
        return EvalResult.failed(did)
    try:
        _ = solver.materialize_decl_sig(dm, diag, outer_decl, span)
    except:
        pass
    if not dm.arenas.decls.has_signature(outer_decl):
        var did = solver.eval_ctx._emit_diag(
            diag, "invalid-decl", span, "outer type missing signature"
        )
        return EvalResult.failed(did)
    var ssig = dm.arenas.decls.get_signature(outer_decl).copy()
    var pdecls = dm.arenas.decls.decl_ids_view(ssig.param_decls)
    var pdecl_list = List[DeclId](capacity=len(pdecls))
    for i in range(len(pdecls)):
        pdecl_list.append(pdecls[i])

    if not member_is_param_access:
        if case .some(unb_pname) = find_unbound_outer_param_in_member_alias(
            outer_decl,
            outer_bound_exprs,
            member_decl,
            member_body_expr,
            member_has_own_params,
            dm,
            diag,
            span,
        ):
            var member_name = String(
                dm.arenas.interner.resolve_ref(member_name_sym)
            )
            var did = solver.eval_ctx._emit_diag(
                diag,
                "param-unbound-member-alias",
                span,
                String(
                    "cannot access comptime member '",
                    member_name,
                    "' with unbound parameter '",
                    unb_pname,
                    "'",
                ),
            )
            return EvalResult.failed(did)

    if (
        not member_is_param_access
        and member_has_own_params
        and len(outer_bound_exprs) == 0
    ):
        return EvalResult.ok(PValue.symbolic_param_expr(member_body_expr))

    if not member_body_expr.is_valid():
        return EvalResult.ok(PValue.none_val())

    var eff_outer_bound = List[ParamExprId](capacity=len(pdecl_list))
    var n_lead_inf_pm = 0
    if len(outer_bound_exprs) > 0 and len(outer_bound_exprs) < len(pdecl_list):
        var sp_pm = dm.arenas.decls.get_param_specs(outer_decl)
        if not sp_pm.is_empty():
            var spv_pm = dm.arenas.types.fn_param_slice_view(sp_pm)
            for si in range(len(spv_pm)):
                if spv_pm[si].passing == PassingKind.infer_only:
                    n_lead_inf_pm += 1
                else:
                    break
            if len(outer_bound_exprs) + n_lead_inf_pm < len(pdecl_list):
                n_lead_inf_pm = 0
    if n_lead_inf_pm > 0:
        var ell_pm = dm.arenas.param_exprs.intern(
            ParamExprNode.value(PValue.ellipsis_val())
        )
        for _ in range(n_lead_inf_pm):
            eff_outer_bound.append(ell_pm)
    for obi in range(len(outer_bound_exprs)):
        eff_outer_bound.append(outer_bound_exprs[obi])

    return resolve_partial_member_alias(
        outer_decl,
        ImmSpan(pdecl_list),
        ImmSpan(eff_outer_bound),
        member_name_sym,
        member_body_expr,
        member_is_param_access,
        solver.eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        diag,
        dm.arenas.interner,
        span,
    )


def check_partial_member_alias_mismatch_sema(
    expected_tid: TypeId,
    actual_tid: TypeId,
    outer_name: String,
    member_name: String,
    param_name: String,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[DiagId]:
    """Emits `[type-mismatch]` + `[compiler-limitation-partial-member-alias]` note (`T2-E2`).
    """
    return check_partial_member_alias_mismatch(
        expected_tid,
        actual_tid,
        outer_name,
        member_name,
        param_name,
        solver.eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        diag,
        span,
    )


def check_mojoc_generic_where(
    callee_decl: DeclId,
    constraints: ImmSpan[ConstraintId, _],
    in_uninstantiated_generic: Bool,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_site: FileSpan,
) -> ConstraintCheckOutcome:
    """Checks `where` clauses on uninstantiated `.mojoc` generic decls, committing
    only `"where-violated"` while suppressing inconclusive symbolic bounds (`04` §3).
    """
    var c_list = List[ConstraintId](capacity=len(constraints))
    for i in range(len(constraints)):
        c_list.append(constraints[i])
    if len(c_list) == 0:
        return ConstraintCheckOutcome(
            TriBool.yes,
            ConstraintId.INVALID,
            List[ConstraintId](),
            DiagId.INVALID,
        )

    var is_mojoc = (
        dm.arenas.decls.is_valid_id(callee_decl)
        and dm.arenas.decls.get_entry(callee_decl).source_kind
        == DeclOriginSource.mojoc_bytecode
    )
    var scope_guard = solver.eval_ctx.push_assumption_scope()
    if is_mojoc and in_uninstantiated_generic:
        var w_tok = solver.eval_ctx.begin_speculative_diags()
        var out = discharge_constraint_list(
            ImmSpan(c_list),
            solver.eval_ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            dm.arenas.conformances,
            dm.arenas.decls,
            solver.inliner,
            dm.arenas.interner,
            diag,
            call_site,
            allow_deferral=True,
        )
        var wv_err = solver.eval_ctx.end_speculative_diags_commit_matching(
            w_tok, diag, "where-violated"
        )
        solver.eval_ctx.pop_assumption_scope(scope_guard)
        if wv_err:
            return ConstraintCheckOutcome(
                TriBool.no,
                out.failed_constraint,
                List[ConstraintId](),
                wv_err.value(),
            )
        return out^

    var allow_def_w = (
        in_uninstantiated_generic or solver.deferred_ctx.can_declare_implicit
    )
    var w_try_tok = solver.eval_ctx.begin_speculative_diags()
    var out = discharge_constraint_list(
        ImmSpan(c_list),
        solver.eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        dm.arenas.conformances,
        dm.arenas.decls,
        solver.inliner,
        dm.arenas.interner,
        diag,
        call_site,
        allow_deferral=allow_def_w,
    )
    if out.verdict == TriBool.unknown:
        var any_needs_mojoc = False
        for ci in range(len(c_list)):
            if dm.arenas.constraints.is_valid_id(c_list[ci]):
                var cprop = dm.arenas.constraints.get(c_list[ci]).proposition
                if _pe_needs_mojoc_inliner(cprop, dm):
                    any_needs_mojoc = True
                    break
        if any_needs_mojoc:
            var loc_inliner = ApplyInlinerMemo()
            for ci in range(len(c_list)):
                if dm.arenas.constraints.is_valid_id(c_list[ci]):
                    var cprop = dm.arenas.constraints.get(
                        c_list[ci]
                    ).proposition
                    if _pe_needs_mojoc_inliner(cprop, dm):
                        preload_mojoc_inliner_for_pe(
                            cprop,
                            solver.eval_ctx,
                            dm,
                            diag,
                            loc_inliner,
                            call_site,
                        )
            var saved_b = solver.eval_ctx.budget.copy()
            solver.eval_ctx.budget = EvalBudget(
                max_steps=8192,
                steps_used=0,
                max_loop_iters=8192,
                loop_unroll_warn_threshold=8192,
                max_vmem_bytes=saved_b.max_vmem_bytes,
                vmem_bytes_used=saved_b.vmem_bytes_used,
                max_call_depth=24,
                call_depth=0,
                cancel=saved_b.cancel,
                was_cancelled=saved_b.was_cancelled,
            )
            var loc_tok = solver.eval_ctx.begin_speculative_diags()
            var loc_out = discharge_constraint_list(
                ImmSpan(c_list),
                solver.eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                dm.arenas.conformances,
                dm.arenas.decls,
                loc_inliner,
                dm.arenas.interner,
                diag,
                call_site,
                allow_deferral=allow_def_w,
            )
            var hit_probe_limit = (
                solver.eval_ctx.budget.steps_used
                >= solver.eval_ctx.budget.max_steps
            )
            if (
                not hit_probe_limit
                and loc_out.emitted_diag.is_valid()
                and diag.has_record(loc_out.emitted_diag)
            ):
                var em_code = diag.get_record(loc_out.emitted_diag).code
                if (
                    em_code == "comptime-step-limit"
                    or em_code == "comptime-loop-limit"
                    or em_code == "comptime-recursion-limit"
                ):
                    hit_probe_limit = True
            solver.eval_ctx.budget = saved_b^
            if loc_out.verdict != TriBool.unknown and not hit_probe_limit:
                solver.eval_ctx.discard_speculative_diags(w_try_tok, diag)
                solver.eval_ctx.end_speculative_diags(
                    loc_tok, diag, commit=True
                )
                solver.eval_ctx.end_speculative_diags(
                    w_try_tok, diag, commit=True
                )
                solver.eval_ctx.pop_assumption_scope(scope_guard)
                return loc_out^
            solver.eval_ctx.discard_speculative_diags(loc_tok, diag)
            solver.eval_ctx.end_speculative_diags(loc_tok, diag, commit=False)
    solver.eval_ctx.end_speculative_diags(w_try_tok, diag, commit=True)
    solver.eval_ctx.pop_assumption_scope(scope_guard)
    return out^


def partition_param_values_b1(
    pvs: List[PValue],
    slots: ImmSpan[ParamInfSlot, _],
    env: ParamMatcherEnv,
    mut dm: DeclMaterializer,
    pv_deps: List[Set[Int]] = List[Set[Int]](),
    pv_decl_deps: List[Set[DeclId]] = List[Set[DeclId]](),
) -> Tuple[List[Tuple[Int, Int]], List[Tuple[Int, Int]]]:
    """Runs DF1 `check_b1_partition_conflicts` with `comp_bindings` & `decl_slots`
    populated from active `ParamInfSlot`s and `ParamMatcherEnv`.
    """
    var comp_bindings = Dict[ParamExprId, PValue]()
    var decl_slots = Dict[DeclId, PValue]()
    for i in range(len(slots)):
        if case .some(pv) = slots[i].value:
            if case .some(pe) = env.slot_param_exprs.find(UInt32(i)):
                comp_bindings[pe] = pv
            var iref = dm.arenas.param_exprs.intern(
                ParamExprNode.param_index_ref(
                    0, UInt16(i), slots[i].spec.base.type_id
                )
            )
            comp_bindings[iref] = pv
            if case .some(pd) = env.implicit_param_decls.find(UInt32(i)):
                decl_slots[pd] = pv
    return check_b1_partition_conflicts(
        pvs,
        dm.arenas.types,
        dm.arenas.param_exprs,
        comp_bindings,
        decl_slots,
        pv_deps,
        pv_decl_deps,
    )


def run_call_param_inf[
    C: ParamImplicitConvertHook
](
    callee_decl: DeclId,
    explicit_param_operands: ImmSpan[CallOperand, _],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    binding_mode: ParamBindingMode,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    is_speculative: Bool = True,
) -> ParamInfResult:
    var empty_wildcards = List[Int]()
    return run_call_param_inf[C](
        callee_decl,
        explicit_param_operands,
        runtime_arg_operands,
        binding_mode,
        hook,
        solver,
        dm,
        diag,
        call_span,
        is_speculative,
        explicit_wildcard_indices=ImmSpan(empty_wildcards),
    )


def run_call_param_inf[
    C: ParamImplicitConvertHook
](
    callee_decl: DeclId,
    explicit_param_operands: ImmSpan[CallOperand, _],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    binding_mode: ParamBindingMode,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    is_speculative: Bool = True,
    *,
    explicit_wildcard_indices: ImmSpan[Int, _],
) -> ParamInfResult:
    """High-level ParamInf entry point integrating `CallOperands.assign_to_pogs`,
    6-stage `MOCO-3300` fixpoint before defaults, `ParamMatcher` over runtime args,
    `ImplicitParamManager`, and `B1Partitioner` (DF1 `used_bind`).
    """
    if not dm.arenas.decls.is_valid_id(callee_decl):
        return ParamInfResult(
            False,
            List[ParamExprId](),
            List[ConstraintId](),
            List[ConstraintId](),
            List[M3FnParamSpec](),
            List[ParamExprId](),
            TypeId.INVALID,
            None,
            DiagId.INVALID,
        )

    try:
        _ = solver.materialize_decl_sig(dm, diag, callee_decl, call_span)
    except:
        pass

    if not dm.arenas.decls.has_signature(callee_decl):
        return ParamInfResult(
            False,
            List[ParamExprId](),
            List[ConstraintId](),
            List[ConstraintId](),
            List[M3FnParamSpec](),
            List[ParamExprId](),
            TypeId.INVALID,
            None,
            DiagId.INVALID,
        )

    var sig = dm.arenas.decls.get_signature(callee_decl).copy()
    var sig_tid = pre_align_param(sig.type_id, dm.arenas.types)

    var pspan = dm.arenas.decls.get_param_specs(callee_decl)
    var aspan = SliceSpan.EMPTY
    if sig_tid.is_valid() and Int(sig_tid.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(sig_tid).kind:
            case .fn_type(fp, fa, _, _):
                if pspan.is_empty():
                    pspan = fp
                aspan = fa
            case .generator_type(gp, body_t, _):
                if pspan.is_empty():
                    pspan = gp
                var bt = pre_align_param(body_t, dm.arenas.types)
                if bt.is_valid() and Int(bt.raw) < Int(dm.arenas.types.count()):
                    if case .fn_type(_, fa, _, _) = dm.arenas.types.get(
                        bt
                    ).kind:
                        aspan = fa
            case .meta_type(inner_t):
                var ic = pre_align_param(inner_t, dm.arenas.types)
                if ic.is_valid() and Int(ic.raw) < Int(dm.arenas.types.count()):
                    if case .fn_type(fp, fa, _, _) = dm.arenas.types.get(
                        ic
                    ).kind:
                        if pspan.is_empty():
                            pspan = fp
                        aspan = fa
            case _:
                pass

    var pview = dm.arenas.types.fn_param_slice_view(pspan)
    var pspecs = List[M3FnParamSpec](capacity=len(pview))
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
        pspecs.append(M3FnParamSpec(fp, pm))

    var aview = dm.arenas.types.fn_param_slice_view(aspan)
    var aspecs = List[M3FnParamSpec](capacity=len(aview))
    for i in range(len(aview)):
        var fa = aview[i]
        var am = ParamPassingMode.from_passing_kind(fa.passing)
        aspecs.append(M3FnParamSpec(fa, am))

    var p_assign = assign_operands_to_pogs(
        ImmSpan(pspecs),
        explicit_param_operands,
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        call_span,
        is_param_list=True,
        has_kwargs_param=False,
        is_speculative=is_speculative,
        has_trailing_ellipsis=(
            binding_mode == ParamBindingMode.with_ellipsis
            and len(explicit_param_operands) == 0
        ),
        explicit_wildcard_indices=explicit_wildcard_indices,
    )
    if not p_assign.success:
        return ParamInfResult(
            False,
            List[ParamExprId](),
            List[ConstraintId](),
            List[ConstraintId](),
            List[M3FnParamSpec](),
            List[ParamExprId](),
            TypeId.INVALID,
            None,
            p_assign.error_diag,
        )

    var has_kwargs_p_inf = False
    for ai_kw in range(len(aspecs)):
        if aspecs[ai_kw].base.passing == PassingKind.variadic_kw:
            has_kwargs_p_inf = True
            break
    var a_assign = assign_operands_to_pogs(
        ImmSpan(aspecs),
        runtime_arg_operands,
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        call_span,
        is_param_list=False,
        has_kwargs_param=has_kwargs_p_inf,
        is_speculative=is_speculative,
        has_trailing_ellipsis=False,
    )
    if not a_assign.success:
        return ParamInfResult(
            False,
            List[ParamExprId](),
            List[ConstraintId](),
            List[ConstraintId](),
            List[M3FnParamSpec](),
            List[ParamExprId](),
            TypeId.INVALID,
            None,
            a_assign.error_diag,
        )

    var n_slots = len(pspecs)
    var slots = List[ParamInfSlot](capacity=n_slots)
    var env = ParamMatcherEnv()
    var n_pdecls_v = Int(sig.param_decls.count)
    var slot_by_decl = Dict[DeclId, Int]()

    for i in range(n_slots):
        slots.append(ParamInfSlot.empty(pspecs[i]))
        if i < n_pdecls_v:
            var pd = dm.arenas.decls.decl_ids_view(sig.param_decls)[i]
            slot_by_decl[pd] = i
            env.implicit_param_decls[UInt32(i)] = pd
            env.slot_param_exprs[UInt32(i)] = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(pd, pspecs[i].base.type_id)
            )
        if (
            pspecs[i].base.has_default
            and pspecs[i].base.default_expr.is_valid()
        ):
            env.symbolic_defaults[
                UInt32(i)
            ] = normalize_mojo_source_default_string_pe(
                dm, diag, callee_decl, pspecs[i].base.default_expr
            )

    var exp_vals = p_assign.explicit_vals.copy()
    var exp_exprs = p_assign.explicit_exprs.copy()
    var exp_types = p_assign.explicit_types.copy()
    var exp_holes = p_assign.explicitly_unbound.copy()

    # Stage 1: bind non-dependent explicit `[...]` args; defer dependent ones
    for i in range(n_slots):
        if i < len(exp_holes) and exp_holes[i]:
            slots[i].explicitly_unbound = True
            continue
        var has_val = i < len(exp_vals) and exp_vals[i].__bool__()
        var has_expr = i < len(exp_exprs) and exp_exprs[i].is_valid()
        if has_val or has_expr:
            var deps_ok = env.dependencies_resolved_in_arena(
                pspecs[i].base.type_id,
                ImmSpan(slots),
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
            )
            if not deps_ok:
                slots[i].state = ParamSlotState.deferred_explicit
                if i < len(exp_exprs):
                    slots[i].deferred_expr = exp_exprs[i]
                if i < len(exp_types):
                    slots[i].deferred_type = exp_types[i]
            elif i < len(exp_vals):
                if case .some(v) = exp_vals[i]:
                    slots[i].value = v
                    slots[i].state = ParamSlotState.bound_explicit

    # Stage 2: unify runtime `(...)` arguments via ParamMatcher
    var matcher = ParamMatcher()
    var total_imp_cost: UInt32 = 0
    var total_conv_mismatch: UInt32 = 0
    var total_pbind: UInt32 = p_assign.num_param_bindings
    var any_inconclusive = False

    # Match `deferred_explicit` slots that carry an explicit type (e.g. `callee[func]()`)
    for si in range(n_slots):
        if (
            slots[si].state == ParamSlotState.deferred_explicit
            and slots[si].deferred_type.is_valid()
        ):
            var d_act = resolve_type_projection_sema(
                slots[si].deferred_type, solver, dm, diag, call_span
            )
            var d_exp = resolve_type_projection_sema(
                slots[si].spec.base.type_id, solver, dm, diag, call_span
            )
            var dm_res = matcher.match_types_with_slots(
                d_act,
                d_exp,
                slots,
                env,
                hook,
                solver,
                dm,
                diag,
                call_span,
                allow_implicit=False,
                is_speculative=is_speculative,
            )
            if case .unified() = dm_res.outcome:
                total_pbind += dm_res.num_param_bindings

    for ai in range(len(aspecs)):
        if ai >= len(a_assign.slot_operand_indices):
            continue
        ref op_idxs = a_assign.slot_operand_indices[ai]
        for oi_idx in range(len(op_idxs)):
            var oi = op_idxs[oi_idx]
            if oi < 0 or oi >= len(runtime_arg_operands):
                continue
            var op = runtime_arg_operands[oi].copy()
            var extracted = _extract_operand_pval_and_type(
                op, solver.m4, dm.arenas.types
            )
            if case .some(edid) = extracted[2]:
                return ParamInfResult(
                    False,
                    List[ParamExprId](),
                    List[ConstraintId](),
                    List[ConstraintId](),
                    List[M3FnParamSpec](),
                    List[ParamExprId](),
                    TypeId.INVALID,
                    None,
                    edid,
                )
            var a_tid = extracted[1]
            if a_tid.is_valid():
                var m_res = matcher.match_types_with_slots(
                    a_tid,
                    aspecs[ai].base.type_id,
                    slots,
                    env,
                    hook,
                    solver,
                    dm,
                    diag,
                    call_span,
                    allow_implicit=True,
                    is_speculative=is_speculative,
                )
                match m_res.outcome:
                    case .poisoned(pdid):
                        return ParamInfResult(
                            False,
                            List[ParamExprId](),
                            List[ConstraintId](),
                            List[ConstraintId](),
                            List[M3FnParamSpec](),
                            List[ParamExprId](),
                            TypeId.INVALID,
                            None,
                            pdid,
                        )
                    case .failed():
                        return ParamInfResult(
                            False,
                            List[ParamExprId](),
                            List[ConstraintId](),
                            List[ConstraintId](),
                            List[M3FnParamSpec](),
                            List[ParamExprId](),
                            TypeId.INVALID,
                            None,
                            DiagId.INVALID,
                        )
                    case .deferred():
                        any_inconclusive = True
                    case .unified():
                        pass
                total_imp_cost += m_res.num_implicit_conversions
                total_conv_mismatch += m_res.num_mismatched_conventions
                total_pbind += m_res.num_param_bindings
                if m_res.is_inconclusive:
                    any_inconclusive = True

    # Stage 3 (MOCO-3300 fixpoint): resolve deferred_explicit BEFORE defaults!
    _resolve_deferred_explicit_slots_with_solver(
        slots, env, ImmSpan(exp_vals), solver, dm, diag, call_span
    )

    # Stage 4: propagate body equalities
    _propagate_body_equalities(slots, env)

    # Check Stage 3/4 + Stage 5 defaults + DF1 B1 partition check
    _resolve_slot_alias_pvals(slots, dm, diag)
    _append_resolved_where_constraints(env, sig.where_constraints, dm, diag)

    # Materialize remaining slots through Stage 5 & Stage 6 via run_param_inf_staged
    var staged_res = run_param_inf_staged(
        diag,
        slots,
        env,
        solver.eval_ctx.assumptions,
        dm.arenas.param_exprs,
        dm.arenas.types,
        dm.arenas.origins,
        callee_decl,
        ImmSpan(exp_vals),
        ImmSpan(exp_exprs),
        ImmSpan(exp_types),
        ImmSpan(exp_holes),
        binding_mode,
        solver.deferred_ctx.can_declare_implicit,
        len(runtime_arg_operands) > 0,
        dm.arenas.constraints,
    )
    for rpi in range(len(staged_res.resolved_params)):
        staged_res.resolved_params[rpi] = resolve_mojo_source_alias_refs_in_pe(
            dm, diag, staged_res.resolved_params[rpi]
        )

    # DF1 (`used_bind`): check B1 partition conflicts with populated `comp_bindings` & `decl_slots`
    var final_success = staged_res.success
    var final_diag = staged_res.primary_diag
    if final_success and len(env.body_equalities) > 0:
        for bi in range(len(env.body_equalities)):
            var edge = env.body_equalities[bi]
            var l = Int(edge.lhs_slot)
            var r = Int(edge.rhs_slot)
            if l < len(slots) and r < len(slots):
                if case .some(lv) = slots[l].value:
                    if case .some(rv) = slots[r].value:
                        var b1_eq = partition_param_values_b1(
                            [lv, rv], ImmSpan(slots), env, dm
                        )
                        if len(b1_eq[1]) > 0:
                            final_success = False
                            if not is_speculative and not final_diag.is_valid():
                                final_diag = diag.emit(
                                    "param-inference-conflict",
                                    call_span,
                                    (
                                        "conflicting bindings for"
                                        " equal-constrained parameters"
                                    ),
                                )
                            break
    if final_success:
        for ri in range(len(slots)):
            var pm = slots[ri].spec.passing_mode
            if (
                pm == ParamPassingMode.variadic_types
                or pm == ParamPassingMode.variadic_vals
            ):
                if case .some(pv) = slots[ri].value:
                    if case .param_list_val(_, elems_span) = pv:
                        var elems = dm.arenas.param_exprs._snapshot_args(
                            elems_span
                        )
                        if len(elems) > 1:
                            var elem_pvs = List[PValue](capacity=len(elems))
                            for ei in range(len(elems)):
                                var ep = elems[ei]
                                if ep.is_valid() and Int(ep.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .value(
                                        epv
                                    ) = dm.arenas.param_exprs.nodes[
                                        Int(ep.raw)
                                    ]:
                                        elem_pvs.append(epv)
                                    else:
                                        elem_pvs.append(
                                            PValue.symbolic_param_expr(ep)
                                        )
                            if len(elem_pvs) > 1:
                                _ = partition_param_values_b1(
                                    elem_pvs, ImmSpan(slots), env, dm
                                )

    # Sync ImplicitParamManager for any implicit params declared in Stage 6a
    for ii in range(len(env.implicit_decls)):
        var s_idx = Int(env.implicit_decls[ii])
        if s_idx < len(pspecs):
            var is_prepend = (
                pspecs[s_idx].passing_mode == ParamPassingMode.infer_only
            )
            var _ = solver.deferred_ctx.implicit_manager.declare_implicit_param(
                pspecs[s_idx].base.name_sym,
                pspecs[s_idx].base.type_id,
                is_prepend,
            )

    if (
        final_success
        and len(staged_res.deferred_constraints) > 0
        and solver.deferred_ctx.can_declare_implicit
    ):
        for di in range(len(staged_res.deferred_constraints)):
            solver.deferred_ctx.push_constraint(
                staged_res.deferred_constraints[di], call_span
            )

    return ParamInfResult(
        final_success,
        staged_res.resolved_params.copy(),
        staged_res.unprovable_constraints.copy(),
        staged_res.deferred_constraints.copy(),
        staged_res.generator_params.copy(),
        staged_res.generator_slot_exprs.copy(),
        staged_res.generator_type,
        staged_res.generator_val,
        final_diag,
        staged_res.generator_fixed_values.copy(),
        staged_res.generator_quoted_slots.copy(),
        staged_res.generator_symbolic_defaults.copy(),
        total_imp_cost,
        total_conv_mismatch,
        total_pbind + UInt32(len(slots)),
        p_assign.passes_var_arg or a_assign.passes_var_arg,
        any_inconclusive or (len(staged_res.deferred_constraints) > 0),
    )


def get_bool_type_sema(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    var t = resolve_struct_or_alias_type("Bool", solver, dm, diag, use_site)
    if t.is_valid():
        return t
    return dm.arenas.types.intern(TypeKind.mlir_int_type(1, True))


def get_float64_type_sema(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    var t = resolve_struct_or_alias_type("Float64", solver, dm, diag, use_site)
    if t.is_valid():
        return t
    return dm.arenas.types.intern(
        TypeKind.mlir_opaque_type(StringInterner.SYM_F64)
    )


def get_string_type_sema(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    var t = resolve_struct_or_alias_type("String", solver, dm, diag, use_site)
    if t.is_valid():
        return t
    return dm.arenas.types.string_type()


def resolve_nonmaterializable_target_sema(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    tid: TypeId,
    use_site: FileSpan,
) -> TypeId:
    """Resolves `@__nonmaterializable(Target)` (`IntLiteral -> Int`, `FloatLiteral -> Float64`,
    `StringLiteral -> String`, plus `dm.nonmaterializable_decls`), honoring the `MetaType` barrier.
    """
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    match dm.arenas.types.get(ct).kind:
        case .meta_type(_):
            return TypeId.INVALID
        case .pop_int_literal_type():
            return get_int_type_sema(solver, dm, diag, use_site)
        case .pop_float_literal_type():
            return get_float64_type_sema(solver, dm, diag, use_site)
        case .struct_type(sd_raw, _):
            var sd_raw_c = sd_raw
            var sd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, sd_raw_c, use_site
            )
            if case .some(nm_sym) = dm.nonmaterializable_decls.find(sd):
                var t = resolve_struct_or_alias_type(
                    String(dm.arenas.interner.resolve_ref(nm_sym)),
                    solver,
                    dm,
                    diag,
                    use_site,
                )
                if t.is_valid():
                    return t
            if case .some(nm_sym_raw) = dm.nonmaterializable_decls.find(
                sd_raw_c
            ):
                var t = resolve_struct_or_alias_type(
                    String(dm.arenas.interner.resolve_ref(nm_sym_raw)),
                    solver,
                    dm,
                    diag,
                    use_site,
                )
                if t.is_valid():
                    return t
            var sd_kind = dm.arenas.std_symbols.kind_of_decl(sd)
            if sd_kind == StdSymbolKind.int_literal:
                return get_int_type_sema(solver, dm, diag, use_site)
            if sd_kind == StdSymbolKind.float_literal:
                return get_float64_type_sema(solver, dm, diag, use_site)
            if sd_kind == StdSymbolKind.string_literal:
                return get_string_type_sema(solver, dm, diag, use_site)
        case _:
            pass
    return TypeId.INVALID


def build_slot_by_decl_map(
    slots: List[ParamInfSlot], env: ParamMatcherEnv
) -> Dict[DeclId, Int]:
    var slot_by_decl = Dict[DeclId, Int]()
    for si in range(len(slots)):
        if case .some(pd) = env.implicit_param_decls.find(UInt32(si)):
            slot_by_decl[pd] = si
    return slot_by_decl^


def align_struct_param_slots_env[
    C: ParamImplicitConvertHook
](
    a_tid: TypeId,
    e_tid: TypeId,
    mut slots: List[ParamInfSlot],
    env: ParamMatcherEnv,
    mut matcher: ParamMatcher,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    allow_root_widen: Bool = False,
) -> Bool:
    var sbd = build_slot_by_decl_map(slots, env)
    return align_struct_param_slots[C](
        a_tid,
        e_tid,
        slots,
        sbd,
        matcher,
        hook,
        solver,
        dm,
        diag,
        call_span,
        0,
        allow_root_widen=allow_root_widen,
    )


def fill_companion_values_slots(
    mut slot_list: List[ParamInfSlot],
    dm: DeclMaterializer,
    bind_state: ParamSlotState = ParamSlotState.bound_inferred,
):
    """Binds unbound `X.values` / `X.values` companion slots from bound `X`."""
    var n = len(slot_list)
    for i in range(n):
        if slot_list[i].state != ParamSlotState.unbound:
            continue
        var pname = dm.arenas.interner.resolve_ref(
            slot_list[i].spec.base.name_sym
        )
        if not (pname.endswith(".values`") or pname.endswith(".values")):
            continue
        var slen = 8 if pname.endswith(".values`") else 7
        var base_nm = String(pname[byte = : pname.byte_length() - slen])
        for j in range(n):
            if j == i or not slot_list[j].value.__bool__():
                continue
            if (
                dm.arenas.interner.resolve_ref(slot_list[j].spec.base.name_sym)
                == base_nm
            ):
                if case .some(.param_list_val(_, pl_args)) = slot_list[j].value:
                    slot_list[i].value = PValue.param_list_val(
                        slot_list[i].spec.base.type_id, pl_args
                    )
                    slot_list[i].state = bind_state
                    break


def _bind_inferred_slot(mut slot: ParamInfSlot, val: PValue):
    slot.value = val
    slot.state = ParamSlotState.bound_inferred


def _pair_origin_slots(mut slot_list: List[ParamInfSlot], dm: DeclMaterializer):
    """Pairs unbound `origin: Origin[mut, _mlir_origin]` <-> `._mlir_origin: Origin(...)`.
    """
    var n = len(slot_list)
    for _pass in range(2):
        for i in range(n):
            if slot_list[i].state != ParamSlotState.unbound:
                continue
            var pname = dm.arenas.interner.resolve_ref(
                slot_list[i].spec.base.name_sym
            )
            var pt = pre_align_param(
                slot_list[i].spec.base.type_id, dm.arenas.types
            )
            if not pt.is_valid() or Int(pt.raw) >= Int(dm.arenas.types.count()):
                continue
            if case .struct_type(_, psp) = dm.arenas.types.get(pt).kind:
                if not is_origin_struct_type(dm, pt):
                    continue
                var pv_o = dm.arenas.types.param_slice_view(psp)
                for k in range(len(pv_o)):
                    var pe = pv_o[k]
                    if pe.is_valid() and Int(pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .param_index_ref(_, sib_idx, _) = (
                            dm.arenas.param_exprs.nodes[Int(pe.raw)]
                        ):
                            if (
                                Int(sib_idx) < n
                                and slot_list[Int(sib_idx)].value
                            ):
                                if case .some(
                                    oid
                                ) = extract_origin_id_from_pval(
                                    slot_list[Int(sib_idx)].value.value(), dm
                                ):
                                    _bind_inferred_slot(
                                        slot_list[i], PValue.origin_val(oid)
                                    )
                                    break
                if slot_list[i].state == ParamSlotState.unbound:
                    for j in range(n):
                        if j == i or not slot_list[j].value:
                            continue
                        var jname = dm.arenas.interner.resolve_ref(
                            slot_list[j].spec.base.name_sym
                        )
                        if (pname + "._mlir_origin") in jname or (
                            pname == "origin" and "._mlir_origin" in jname
                        ):
                            if case .some(oid) = extract_origin_id_from_pval(
                                slot_list[j].value.value(), dm
                            ):
                                _bind_inferred_slot(
                                    slot_list[i], PValue.origin_val(oid)
                                )
                                break
            elif case .origin_type(_) = dm.arenas.types.get(pt).kind:
                if "._mlir_origin" not in pname:
                    continue
                for j in range(n):
                    if j == i or not slot_list[j].value:
                        continue
                    var jname = dm.arenas.interner.resolve_ref(
                        slot_list[j].spec.base.name_sym
                    )
                    if pname.startswith(String(jname) + "._mlir_origin") or (
                        jname == "origin" and "origin._mlir_origin" in pname
                    ):
                        if case .some(oid) = extract_origin_id_from_pval(
                            slot_list[j].value.value(), dm
                        ):
                            _bind_inferred_slot(
                                slot_list[i], PValue.origin_val(oid)
                            )
                            break


def _extract_bool_from_slot_pval(
    dm: DeclMaterializer, pv: PValue
) -> Optional[Bool]:
    match pv:
        case .bool_val(b):
            return Optional[Bool](b)
        case .int_val(iv, _):
            return Optional[Bool](iv != 0)
        case .struct_val(sv_tid, sv_sp):
            if is_std_bool_struct_type_wg(dm, sv_tid):
                var sv_v = dm.arenas.param_exprs._snapshot_args(sv_sp)
                if (
                    len(sv_v) >= 1
                    and sv_v[0].is_valid()
                    and Int(sv_v[0].raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    if case .value(ipv) = dm.arenas.param_exprs.nodes[
                        Int(sv_v[0].raw)
                    ]:
                        if case .bool_val(ib) = ipv:
                            return Optional[Bool](ib)
                        if case .int_val(iiv, _) = ipv:
                            return Optional[Bool](iiv != 0)
        case .symbolic_param_expr(spe):
            if spe.is_valid() and Int(spe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(ipv) = dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                    return _extract_bool_from_slot_pval(dm, ipv)
        case _:
            pass
    return None


def _resolve_origin_mut_pe_from_slots(
    dm: DeclMaterializer,
    pe: ParamExprId,
    slot_list: List[ParamInfSlot],
    env: ParamMatcherEnv,
) -> Optional[Bool]:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    var target_si = -1
    var is_param_ref = False
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(pv):
            return _extract_bool_from_slot_pval(dm, pv)
        case .param_decl_ref(pd, _):
            is_param_ref = True
            for si in range(len(slot_list)):
                if case .some(spd) = env.implicit_param_decls.find(UInt32(si)):
                    if spd == pd:
                        target_si = si
                        break
        case .param_index_ref(_, idx, _):
            is_param_ref = True
            if Int(idx) >= 0 and Int(idx) < len(slot_list):
                target_si = Int(idx)
        case _:
            pass
    if target_si >= 0 and target_si < len(slot_list):
        if case .some(bv) = slot_list[target_si].value:
            if case .some(b) = _extract_bool_from_slot_pval(dm, bv):
                return Optional[Bool](b)
    if is_param_ref:
        # Fallback for shifted `param_index_ref` when struct + fn slots are combined:
        # locate an already-bound `mut` boolean slot in `slot_list`.
        for si in range(len(slot_list)):
            if not slot_list[si].value:
                continue
            var sn = dm.arenas.interner.resolve_ref(
                slot_list[si].spec.base.name_sym
            )
            if sn == "mut" or sn.endswith(".mut") or sn == "origin.mut":
                if case .some(b) = _extract_bool_from_slot_pval(
                    dm, slot_list[si].value.value()
                ):
                    return Optional[Bool](b)
    return None


def _make_synthetic_origin(
    mut dm: DeclMaterializer,
    rec_oid: OriginId,
    use_rec: Bool,
    is_mut: Bool,
) -> OriginId:
    if use_rec and rec_oid.is_valid():
        if (
            not is_mut
            or dm.arenas.origins.mutability_of(rec_oid)
            == OriginMutability.mut()
        ):
            return rec_oid
    return dm.arenas.origins.intern_untracked_origin(
        OriginMutability.mut() if is_mut else OriginMutability.imm()
    )


def _bind_synthetic_mut_slot(
    mut slot_list: List[ParamInfSlot],
    i: Int,
    pt: TypeId,
    env: ParamMatcherEnv,
    rec_is_mut: Bool,
    mut dm: DeclMaterializer,
):
    """Binds an unbound `mut: Bool` slot from any sibling bound origin slot,
    keeping `mut` symbolic when the bound origin is parametric (`Origin`)."""
    var n = len(slot_list)
    var bval = rec_is_mut
    var saw_param_orig = False
    var param_mpe = ParamExprId.INVALID
    for oi in range(n):
        if oi == i or not slot_list[oi].value:
            continue
        var oname = dm.arenas.interner.resolve_ref(
            slot_list[oi].spec.base.name_sym
        )
        if (
            oname == "origin"
            or oname == "target_origin"
            or "._mlir_origin" in oname
            or is_origin_struct_type(dm, slot_list[oi].spec.base.type_id)
        ):
            var oval = slot_list[oi].value.value()
            if case .some(eoid) = extract_origin_id_from_pval(oval, dm):
                if eoid.is_valid() and Int(eoid.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    var em = dm.arenas.origins.mutability_of(eoid)
                    if em == OriginMutability.mut():
                        bval = True
                        saw_param_orig = False
                        break
                    elif em == OriginMutability.imm():
                        bval = False
                        saw_param_orig = False
                        break
                    elif case .parametric(em_pe) = em:
                        saw_param_orig = True
                        if em_pe.is_valid():
                            param_mpe = em_pe
            elif case .symbolic_param_expr(se) = oval:
                var sm = extract_origin_mut_from_pe(dm, se)
                if not sm and slot_list[oi].deferred_type.is_valid():
                    sm = extract_origin_mut_from_type(
                        dm, slot_list[oi].deferred_type
                    )
                if case .some(sb) = sm:
                    bval = sb
                    saw_param_orig = False
                    break
                var po = is_parametric_origin_pe(
                    dm, se, slot_list[oi].deferred_type
                )
                if po[0]:
                    saw_param_orig = True
                    if po[1].is_valid():
                        param_mpe = po[1]
            elif case .struct_val(sv_tid, _) = oval:
                if is_origin_struct_type(dm, sv_tid):
                    if case .some(sm_sv) = extract_origin_mut_from_type(
                        dm, sv_tid
                    ):
                        bval = sm_sv
                        saw_param_orig = False
                        break
                    var po_sv = is_parametric_origin_pe(
                        dm, ParamExprId.INVALID, sv_tid
                    )
                    if po_sv[0]:
                        saw_param_orig = True
                        if po_sv[1].is_valid():
                            param_mpe = po_sv[1]
    if saw_param_orig:
        if param_mpe.is_valid():
            _bind_inferred_slot(
                slot_list[i], PValue.symbolic_param_expr(param_mpe)
            )
        elif case .some(spe) = env.slot_param_exprs.find(UInt32(i)):
            _bind_inferred_slot(slot_list[i], PValue.symbolic_param_expr(spe))
        else:
            var sym_mut = dm.arenas.param_exprs.intern(
                ParamExprNode.param_index_ref(0, UInt16(i), pt)
            )
            _bind_inferred_slot(
                slot_list[i], PValue.symbolic_param_expr(sym_mut)
            )
    else:
        _bind_inferred_slot(slot_list[i], PValue.bool_val(bval))


def fill_synthetic_origin_slots(
    mut slot_list: List[ParamInfSlot],
    env: ParamMatcherEnv,
    rec_is_mut: Bool,
    rec_oid: OriginId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Fills compiler-synthesized backticked / `infer_only` origin, `mut`,
    `address_space`, and `.values` slots before Stage 5 default materialization.
    """
    _pair_origin_slots(slot_list, dm)
    fill_companion_values_slots(slot_list, dm, ParamSlotState.bound_inferred)
    var n = len(slot_list)
    for i in range(n):
        if slot_list[i].state != ParamSlotState.unbound:
            continue
        if (
            slot_list[i].spec.base.has_default
            and slot_list[i].spec.base.default_expr.is_valid()
        ):
            continue
        var pname = dm.arenas.interner.resolve_ref(
            slot_list[i].spec.base.name_sym
        )
        var is_infer = (
            slot_list[i].spec.passing_mode == ParamPassingMode.infer_only
        )
        var is_origin_or_mut_infer = (
            is_infer
            and (
                pname == "mut"
                or pname == "elt_is_mutable"
                or pname == "origin"
                or pname == "origins"
                or pname == "address_space"
                or "._mlir_origin" in pname
            )
        ) or "._mlir_origin" in pname
        var pt = pre_align_param(
            slot_list[i].spec.base.type_id, dm.arenas.types
        )
        if not pt.is_valid() or Int(pt.raw) >= Int(dm.arenas.types.count()):
            continue
        var is_origin_set_slot: Bool
        match dm.arenas.types.get(pt).kind:
            case .origin_set_type():
                is_origin_set_slot = True
            case .origin_type(_):
                is_origin_set_slot = is_infer
            case _:
                is_origin_set_slot = is_infer and is_origin_struct_type(dm, pt)
        if (
            "`" not in pname
            and not is_origin_or_mut_infer
            and not is_origin_set_slot
        ):
            continue
        var is_self_or_origin_mut = (
            "self" in pname
            or "origin.mut" in pname
            or pname == "mut"
            or "._mlir_origin" in pname
            or pname == "origin"
        )
        var use_rec_oid = (
            "self" in pname or pname == "origin" or "._mlir_origin" in pname
        )
        match dm.arenas.types.get(pt).kind:
            case .origin_type(om_p):
                var om_dep_mut = Optional[Bool](None)
                if case .parametric(om_pe) = om_p:
                    om_dep_mut = _resolve_origin_mut_pe_from_slots(
                        dm, om_pe, slot_list, env
                    )
                var is_m = (
                    (
                        rec_is_mut if is_self_or_origin_mut else (
                            "is_mut" in pname
                        )
                    )
                    or (om_p == OriginMutability.mut())
                    or (Bool(om_dep_mut) and om_dep_mut.value())
                )
                _bind_inferred_slot(
                    slot_list[i],
                    PValue.origin_val(
                        _make_synthetic_origin(
                            dm, rec_oid, "self" in pname, is_m
                        )
                    ),
                )
            case .origin_set_type():
                var is_m = rec_is_mut if is_self_or_origin_mut else (
                    "is_mut" in pname
                )
                _bind_inferred_slot(
                    slot_list[i],
                    PValue.origin_val(
                        _make_synthetic_origin(
                            dm, rec_oid, "self" in pname, is_m
                        )
                    ),
                )
            case .mlir_int_type(w, _):
                if w == 1 and (pname == "mut" or "mut" in pname):
                    _bind_synthetic_mut_slot(
                        slot_list, i, pt, env, rec_is_mut, dm
                    )
                else:
                    _bind_inferred_slot(
                        slot_list[i],
                        PValue.bool_val(
                            rec_is_mut if is_self_or_origin_mut else False
                        ) if w
                        == 1 else PValue.int_val(0, pt),
                    )
            case .mlir_index_type() | .pop_int_literal_type():
                _bind_inferred_slot(slot_list[i], PValue.int_val(0, pt))
            case .pop_float_literal_type():
                _bind_inferred_slot(
                    slot_list[i], PValue.float_val(UInt64(0), pt)
                )
            case .string_type():
                _bind_inferred_slot(slot_list[i], PValue.string_val(0))
            case .dtype_type():
                _bind_inferred_slot(slot_list[i], PValue.dtype_val(UInt16(1)))
            case .simd_type(_, _):
                _bind_inferred_slot(
                    slot_list[i],
                    PValue.bool_val(
                        rec_is_mut if is_self_or_origin_mut else False
                    ) if "mut"
                    in pname else PValue.int_val(0, pt),
                )
            case .struct_type(psd_r, psp_r):
                var psd = unwrap_import_decl_fast(dm, psd_r)
                var ps_kind = (
                    dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                        psd, dm.arenas.decls, dm.arenas.interner
                    )
                )
                if is_origin_struct_type(dm, pt):
                    var pt_req_mut = extract_origin_mut_from_type(dm, pt)
                    if not pt_req_mut and not psp_r.is_empty():
                        var opv = dm.arenas.types.param_slice_view(psp_r)
                        if len(opv) >= 1:
                            pt_req_mut = _resolve_origin_mut_pe_from_slots(
                                dm, opv[0], slot_list, env
                            )
                    var is_m = (
                        (rec_is_mut if is_self_or_origin_mut else False)
                        or ps_kind == StdSymbolKind.mut_origin
                        or (Bool(pt_req_mut) and pt_req_mut.value())
                    )
                    _bind_inferred_slot(
                        slot_list[i],
                        PValue.origin_val(
                            _make_synthetic_origin(
                                dm, rec_oid, use_rec_oid, is_m
                            )
                        ),
                    )
                elif pname == "mut" or (is_infer and "mut" in pname):
                    _bind_synthetic_mut_slot(
                        slot_list, i, pt, env, rec_is_mut, dm
                    )
                elif ps_kind == StdSymbolKind.address_space:
                    var z_args: List[ParamExprId] = [
                        dm.arenas.param_exprs.make_int(
                            0,
                            dm.arenas.types.intern(TypeKind.mlir_index_type()),
                        )
                    ]
                    _bind_inferred_slot(
                        slot_list[i],
                        PValue.struct_val(
                            pt, dm.arenas.param_exprs.push_args(ImmSpan(z_args))
                        ),
                    )
                elif case .some(spe) = env.slot_param_exprs.find(UInt32(i)):
                    _bind_inferred_slot(
                        slot_list[i], PValue.symbolic_param_expr(spe)
                    )
            case _:
                var bool_t = get_bool_type_sema(solver, dm, diag, call_span)
                if (
                    pt == pre_align_param(bool_t, dm.arenas.types)
                    or "is_mut" in pname
                    or "origin.mut" in pname
                    or pname == "mut"
                ):
                    _bind_inferred_slot(
                        slot_list[i],
                        PValue.bool_val(
                            rec_is_mut if is_self_or_origin_mut else False
                        ),
                    )
                elif "origin" in pname:
                    _bind_inferred_slot(
                        slot_list[i],
                        PValue.origin_val(
                            _make_synthetic_origin(
                                dm, rec_oid, use_rec_oid, rec_is_mut
                            )
                        ),
                    )
                elif ".value" in pname and not (
                    pname.endswith(".values`") or pname.endswith(".values")
                ):
                    _bind_inferred_slot(slot_list[i], PValue.string_val(0))
                elif case .some(spe) = env.slot_param_exprs.find(UInt32(i)):
                    _bind_inferred_slot(
                        slot_list[i], PValue.symbolic_param_expr(spe)
                    )
    _pair_origin_slots(slot_list, dm)
