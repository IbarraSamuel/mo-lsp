"""Phase 3 Overload fitness types, AST decorator/field helpers, substitution maps, parameter/trait bound checks, and where-clause probing."""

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
)
from mo_check.eval.target_env import DefinesTable
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    eval_comptime_ast_expr,
    is_floating_dtype_code,
    resolve_mojo_source_alias_refs_in_pe,
    resolve_mojo_source_struct_type_projection,
)
from mo_check.eval.comptime_core import (
    _extract_leading_outer_struct_gen_info,
    _get_host_target_descriptor,
)
from mo_check.eval.comptime_source_alias import (
    eval_struct_param_slot_or_pe_for_comptime,
    pe_is_variadic_pack_node,
    struct_decl_has_variadic_param,
)
from mo_check.eval.comptime_where_guard import (
    ast_where_eligible_for_comptime_fallback,
    is_std_bool_struct_type_wg,
)
from mo_check.eval.dag_walk import (
    is_symbolic_type_cached,
    is_symbolic_type_for_bound,
)
from mo_check.eval.propositions import (
    discharge_constraint_list,
    prove_bool_expr,
)
from mo_check.eval.stage1_fold import (
    IndexParameterReplacer,
    M3FnParamSpec,
    ParamPassingMode,
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstMagicKind,
    AstUnaryOp,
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
    FileId,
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
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
)
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.transform import (
    ContainsErrorPredHook,
    DAG_KIND_ORIGIN,
    DAG_KIND_PE,
    DAG_KIND_TRAIT_REF,
    DAG_KIND_TYPE,
    DagWorkItem,
    IndexToDeclHook,
    TraitSelfSubstHook,
    dag_push_origin_children,
    dag_push_pe_children,
    dag_push_trait_ref_children,
    dag_push_type_children,
    dag_visit_key,
    run_ir_predicate_cached,
    run_ir_transform_pe,
    run_ir_transform_type,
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
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    _unpack_decorator_info,
)
from mo_check.sema.fn_matching import (
    FnWitnessMatchVerdict,
    FnWitnessMatcher,
)
from mo_check.sema.param_helpers import (
    _fn_convs_compatible_for_struct_compat,
    _subst_witness_trait_type,
    _unwrap_closure_trait_fn_type,
    is_parametric_origin_pe,
    normalize_default_error_type,
    subst_trait_self_type,
)
from mo_check.sema.param_inf import (
    ParamInfSlot,
    ParamMatcherEnv,
    ParamSlotState,
    _fn_metadata_or_default,
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    canonical_param_list_val_elem_tid,
    check_mojoc_generic_where,
    classify_param_spec_passing_mode,
    extract_dtype_from_pe,
    extract_int_from_pe,
    extract_origin_mut_from_pe,
    extract_origin_mut_from_type,
    extract_struct_type_and_params,
    extract_type_from_pe,
    is_std_none_or_none_struct_type,
    is_symbolic_or_deferred_type,
    is_tuple_struct_type,
    lookup_std_or_prelude_struct,
    normalize_variadic_struct_pspan_for_decl,
    pre_align_param,
    struct_param_specs_snap,
    subst_struct_member_alias_refs_in_type,
    unwrap_import_decl_fast,
    unwrap_struct_generator_type,
    unwrap_upcast_downcast_pe,
)
from mo_check.sema.param_matcher import (
    fn_types_structurally_compatible,
    resolve_type_projection_sema,
)
from mo_check.sema.solver_ctx import (
    AnyValuePayload,
    CValue,
    CallOperand,
    DeferredObligation,
    SolverContext,
    ValueCategory,
    canonicalize_simd_type_for_unify,
    unify_types,
)
from mo_check.sema.traits import (
    _extract_typelist_alias_elem_bound_from_ast_tr,
    _is_trait_method_default_impl,
    _trait_name,
    _type_name_for_diag,
    check_trait_conformance_sema,
    collect_lexical_extensions,
    lookup_trait_member,
)
from mo_check.syntax.ast import (
    AstArgUnpackStyle,
    AstBinaryOp,
    AstMagicKind,
    AstUnaryOp,
    ExprKind,
)


enum OverloadValidity(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case invalid
    case fn_constraint_inconclusive
    case valid


@fieldwise_init
struct OverloadFitnessMetrics(Equatable, Hashable, TrivialRegisterPassable):
    """4-tier OverloadFitness ranking + 2 order-independent post-fitness tie-breakers.
    """

    var validity: OverloadValidity
    var num_implicit_conversions: UInt32  # Tier 1: +2 @implicit/fallback, +1 nmTarget/raises
    var passes_var_arg: Bool  # Tier 2: False < True
    var num_mismatched_conventions: UInt32  # Tier 3: +1 reg-in-mem/ref-decay, +2 BVal->var
    var num_param_bindings: UInt32  # Tier 4: fewer param bindings wins
    var is_static: Bool  # Post-tie 1: non-static beats @staticmethod
    var is_implicit_ctor: Bool  # Post-tie 2: explicit ctor beats @implicit ctor

    def is_viable(self) -> Bool:
        return (
            self.validity == OverloadValidity.valid
            or self.validity == OverloadValidity.fn_constraint_inconclusive
        )

    def is_better_than(self, other: Self) -> Bool:
        """Exact 4-tier lexicographical order from OverloadFitness.cpp:214-247.
        """
        if self.num_implicit_conversions != other.num_implicit_conversions:
            return (
                self.num_implicit_conversions < other.num_implicit_conversions
            )
        if self.passes_var_arg != other.passes_var_arg:
            return (not self.passes_var_arg) and other.passes_var_arg
        if self.num_mismatched_conventions != other.num_mismatched_conventions:
            return (
                self.num_mismatched_conventions
                < other.num_mismatched_conventions
            )
        return self.num_param_bindings < other.num_param_bindings


enum CandidateFailKind(Equatable, ImplicitlyCopyable, Writable):
    """Structured failure classification for overload attribution (`05` §8, `06` §6.2).
    """

    case other
    case where_only
    case trait_bound
    case arg_type_mismatch
    case arity_or_kw


struct ArgConvStep(Copyable, Deinitable):
    """Recorded single-step `@implicit` conversion plan for zero-replay application.
    """

    var src_cv: CValue
    var dst_tid: TypeId
    var selected_ctor: DeclId
    var ctor_struct_decl: DeclId
    var ctor_struct_pspan: SliceSpan
    var ctor_is_mojoc: Bool
    var ctor_resolved_params: List[ParamExprId]

    def __init__(
        out self,
        var src_cv: CValue,
        dst_tid: TypeId,
        selected_ctor: DeclId = DeclId.INVALID,
        ctor_struct_decl: DeclId = DeclId.INVALID,
        ctor_struct_pspan: SliceSpan = SliceSpan.EMPTY,
        ctor_is_mojoc: Bool = False,
        var ctor_resolved_params: List[ParamExprId] = List[ParamExprId](),
    ):
        self.src_cv = src_cv^
        self.dst_tid = dst_tid
        self.selected_ctor = selected_ctor
        self.ctor_struct_decl = ctor_struct_decl
        self.ctor_struct_pspan = ctor_struct_pspan
        self.ctor_is_mojoc = ctor_is_mojoc
        self.ctor_resolved_params = ctor_resolved_params^


struct CandidateMatchPlan(Copyable, Deinitable):
    """Zero-replay execution plan recorded before candidate trial rollback (`docs/PLAN.md` §2.3).
    """

    var decl: DeclId
    var struct_decl: DeclId
    var struct_pspan: SliceSpan
    var is_mojoc: Bool
    var resolved_params: List[ParamExprId]
    var arg_conv_steps: List[ArgConvStep]
    var deferred_obligations: List[DeferredObligation]
    var implicit_param_decls: List[DeclId]
    var implicit_param_specs: List[M3FnParamSpec]
    var result_type: TypeId
    var result_origin: OriginId
    var result_category: ValueCategory
    var callee_fn_type: TypeId
    var fitness: OverloadFitnessMetrics

    @staticmethod
    def empty() -> Self:
        return Self(
            DeclId.INVALID,
            DeclId.INVALID,
            SliceSpan.EMPTY,
            False,
            List[ParamExprId](),
            List[ArgConvStep](),
            List[DeferredObligation](),
            List[DeclId](),
            List[M3FnParamSpec](),
            TypeId.INVALID,
            OriginId.INVALID,
            ValueCategory.rvalue,
            TypeId.INVALID,
            OverloadFitnessMetrics(
                OverloadValidity.invalid, 0, False, 0, 0, False, False
            ),
        )

    def __init__(
        out self,
        decl: DeclId,
        struct_decl: DeclId,
        struct_pspan: SliceSpan,
        is_mojoc: Bool,
        var resolved_params: List[ParamExprId],
        var arg_conv_steps: List[ArgConvStep],
        var deferred_obligations: List[DeferredObligation],
        var implicit_param_decls: List[DeclId],
        var implicit_param_specs: List[M3FnParamSpec],
        result_type: TypeId,
        result_origin: OriginId,
        result_category: ValueCategory,
        callee_fn_type: TypeId,
        fitness: OverloadFitnessMetrics,
    ):
        self.decl = decl
        self.struct_decl = struct_decl
        self.struct_pspan = struct_pspan
        self.is_mojoc = is_mojoc
        self.resolved_params = resolved_params^
        self.arg_conv_steps = arg_conv_steps^
        self.deferred_obligations = deferred_obligations^
        self.implicit_param_decls = implicit_param_decls^
        self.implicit_param_specs = implicit_param_specs^
        self.result_type = result_type
        self.result_origin = result_origin
        self.result_category = result_category
        self.callee_fn_type = callee_fn_type
        self.fitness = fitness


struct CandidateEval(Copyable, Deinitable):
    """Transient per-candidate trial snapshot (never mutates M4InferenceState before commit).
    """

    var decl: DeclId
    var metrics: OverloadFitnessMetrics
    var result_type: TypeId
    var result_origin: OriginId
    var result_category: ValueCategory
    var resolved_params: List[ParamExprId]
    var deferred_constraints: List[ConstraintId]
    var fail_diag: DiagId
    var failure_reason: String
    var failed_where_only: Bool
    var failed_constraint: ConstraintId
    var is_synthesized_fieldwise: Bool
    var is_deprecated: Bool
    var deprecated_msg: String
    var struct_pspan: SliceSpan
    var imp_checks: List[ArgConvStep]
    var fail_kind: CandidateFailKind
    var is_raising: Bool
    var plan: CandidateMatchPlan

    def __init__(
        out self,
        decl: DeclId,
        metrics: OverloadFitnessMetrics,
        result_type: TypeId,
        result_origin: OriginId,
        result_category: ValueCategory,
        var resolved_params: List[ParamExprId],
        var deferred_constraints: List[ConstraintId],
        fail_diag: DiagId,
        var failure_reason: String,
        failed_where_only: Bool,
        failed_constraint: ConstraintId,
        is_synthesized_fieldwise: Bool,
        is_deprecated: Bool,
        var deprecated_msg: String,
        struct_pspan: SliceSpan = SliceSpan.EMPTY,
        var imp_checks: List[ArgConvStep] = List[ArgConvStep](),
        fail_kind: CandidateFailKind = CandidateFailKind.other,
        is_raising: Bool = False,
        var plan: CandidateMatchPlan = CandidateMatchPlan.empty(),
    ):
        self.decl = decl
        self.metrics = metrics
        self.result_type = result_type
        self.result_origin = result_origin
        self.result_category = result_category
        self.resolved_params = resolved_params^
        self.deferred_constraints = deferred_constraints^
        self.fail_diag = fail_diag
        self.failure_reason = failure_reason^
        self.failed_where_only = failed_where_only
        self.failed_constraint = failed_constraint
        self.is_synthesized_fieldwise = is_synthesized_fieldwise
        self.is_deprecated = is_deprecated
        self.deprecated_msg = deprecated_msg^
        self.struct_pspan = struct_pspan
        self.imp_checks = imp_checks^
        self.fail_kind = fail_kind
        self.is_raising = is_raising
        self.plan = plan^


def _is_candidate_more_specific_dir(
    da: DeclId, db: DeclId, dm: DeclMaterializer
) -> Bool:
    """Directed specificity check: True iff `da`'s runtime parameters are at least
    as specific as `db`'s at every slot and strictly more specific at >= 1 slot.
    """
    if (
        not dm.arenas.decls.is_valid_id(da)
        or not dm.arenas.decls.has_signature(da)
        or not dm.arenas.decls.is_valid_id(db)
        or not dm.arenas.decls.has_signature(db)
    ):
        return False
    var unp_a = _unpack_fn_or_generator_sig(
        dm.arenas.types, dm.arenas.decls.get_signature(da).type_id
    )
    var unp_b = _unpack_fn_or_generator_sig(
        dm.arenas.types, dm.arenas.decls.get_signature(db).type_id
    )
    if not unp_a or not unp_b:
        return False
    var err_s = dm.arenas.interner.lookup("__error__").or_else(0)
    var res_s = dm.arenas.interner.lookup("__result__").or_else(0)
    var ava = _snapshot_fn_params(dm.arenas.types, unp_a.value()[1])
    var avb = _snapshot_fn_params(dm.arenas.types, unp_b.value()[1])
    var ta_raw = List[TypeId]()
    for ai in range(len(ava)):
        if (
            ava[ai].convention == ArgConvention.out
            or (err_s != 0 and ava[ai].name_sym == err_s)
            or (res_s != 0 and ava[ai].name_sym == res_s)
        ):
            continue
        ta_raw.append(ava[ai].type_id)
    var tb_raw = List[TypeId]()
    for aj in range(len(avb)):
        if (
            avb[aj].convention == ArgConvention.out
            or (err_s != 0 and avb[aj].name_sym == err_s)
            or (res_s != 0 and avb[aj].name_sym == res_s)
        ):
            continue
        tb_raw.append(avb[aj].type_id)
    if len(ta_raw) != len(tb_raw):
        return False
    if len(ta_raw) == 0:
        var a_has_vp = False
        var b_has_vp = False
        var apv = dm.arenas.types.fn_param_slice_view(unp_a.value()[0])
        for api in range(len(apv)):
            if (
                apv[api].passing == PassingKind.variadic_vals
                or apv[api].passing == PassingKind.variadic_types
            ):
                a_has_vp = True
                break
        var bpv = dm.arenas.types.fn_param_slice_view(unp_b.value()[0])
        for bpi in range(len(bpv)):
            if (
                bpv[bpi].passing == PassingKind.variadic_vals
                or bpv[bpi].passing == PassingKind.variadic_types
            ):
                b_has_vp = True
                break
        return not a_has_vp and b_has_vp
    var gained_spec = False
    for pk in range(len(ta_raw)):
        var cta = pre_align_param(ta_raw[pk], dm.arenas.types)
        var ctb = pre_align_param(tb_raw[pk], dm.arenas.types)
        if cta.is_valid() and Int(cta.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(ina, _, _) = dm.arenas.types.get(cta).kind:
                cta = pre_align_param(ina, dm.arenas.types)
        if ctb.is_valid() and Int(ctb.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(inb, _, _) = dm.arenas.types.get(ctb).kind:
                ctb = pre_align_param(inb, dm.arenas.types)
        var a_gen = False
        if cta.is_valid() and Int(cta.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(cta).kind:
                case .param_decl_type(_) | .param_index_type(_, _):
                    a_gen = True
                case _:
                    pass
        var b_gen = False
        if ctb.is_valid() and Int(ctb.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(ctb).kind:
                case .param_decl_type(_) | .param_index_type(_, _):
                    b_gen = True
                case _:
                    pass
        if a_gen and not b_gen:
            return False
        if not a_gen and b_gen:
            gained_spec = True
    return gained_spec


def is_candidate_more_specific_antisymmetric(
    da: DeclId, db: DeclId, dm: DeclMaterializer
) -> Bool:
    """Strict antisymmetric specificity tie-breaker: `A` beats `B` iff
    `more_specific(A, B) and not more_specific(B, A)`."""
    return _is_candidate_more_specific_dir(
        da, db, dm
    ) and not _is_candidate_more_specific_dir(db, da, dm)


def select_best_candidates(
    candidates: ImmSpan[CandidateEval, _],
) -> Tuple[List[UInt32], Bool]:
    """Order-independent candidate selection (`OverloadSet.cpp:250-328`).

    Applies 4-tier OverloadFitness first, then `!is_static` reduction across
    all remaining min-fitness candidates, then `!is_implicit_ctor` reduction.
    Returns `(best_indices, has_inconclusive_candidate)`.
    """
    var min_indices = List[UInt32]()
    var first_valid: Int = -1
    for i in range(len(candidates)):
        if candidates[i].metrics.is_viable():
            first_valid = i
            break
    if first_valid < 0:
        return (min_indices^, False)

    var best_metrics = candidates[first_valid].metrics
    for i in range(first_valid, len(candidates)):
        ref ev = candidates[i]
        if not ev.metrics.is_viable():
            continue
        if best_metrics.is_better_than(ev.metrics):
            continue
        if ev.metrics.is_better_than(best_metrics):
            min_indices.clear()
            best_metrics = ev.metrics
        min_indices.append(UInt32(i))

    # Post-fitness tie-breaker 1 (order-independent): prefer non-static over @staticmethod
    var has_non_static = False
    for k in range(len(min_indices)):
        if not candidates[Int(min_indices[k])].metrics.is_static:
            has_non_static = True
            break
    var after_static = List[UInt32]()
    for k in range(len(min_indices)):
        var idx = min_indices[k]
        if not has_non_static or not candidates[Int(idx)].metrics.is_static:
            after_static.append(idx)

    # Post-fitness tie-breaker 2 (order-independent): prefer explicit ctor over @implicit ctor
    var has_explicit_ctor = False
    for k in range(len(after_static)):
        if not candidates[Int(after_static[k])].metrics.is_implicit_ctor:
            has_explicit_ctor = True
            break
    var after_imp_ctor = List[UInt32]()
    for k in range(len(after_static)):
        var idx = after_static[k]
        if (
            not has_explicit_ctor
            or not candidates[Int(idx)].metrics.is_implicit_ctor
        ):
            after_imp_ctor.append(idx)

    # Post-fitness tie-breaker 3 (order-independent): prefer non-raising over `raises`
    # (e.g. `Intable` / `Floatable` overloads strictly beat `IntableRaising` / `FloatableRaising`).
    var has_non_raising = False
    for k in range(len(after_imp_ctor)):
        if not candidates[Int(after_imp_ctor[k])].is_raising:
            has_non_raising = True
            break
    var best_indices = List[UInt32]()
    var has_inconclusive = False
    for k in range(len(after_imp_ctor)):
        var idx = after_imp_ctor[k]
        ref ev = candidates[Int(idx)]
        if not has_non_raising or not ev.is_raising:
            best_indices.append(idx)
            if (
                ev.metrics.validity
                == OverloadValidity.fn_constraint_inconclusive
            ):
                has_inconclusive = True

    return (best_indices^, has_inconclusive)


def _extract_stability_decorator_info(
    dm: DeclMaterializer, decl: DeclId, target_dec: StaticString
) -> Tuple[Bool, String]:
    """Checks `@deprecated` or `@unavailable` on `.mojo_source` `def`, `struct`/`enum`/`union`/`trait`,
    and `comptime` (`alias_decl`) declarations, supporting positional message, `reason=...`, and `use=sibling`.
    """
    if not dm.arenas.decls.is_valid_id(decl):
        return (False, String(""))
    if case .some(ref_loc) = dm.decl_ast_ref.find(decl):
        if not ref_loc[0].is_valid() or Int(ref_loc[0].raw) >= len(
            dm.files.entries
        ):
            return (False, String(""))
        var ast_idx_u = dm.files.entries[Int(ref_loc[0].raw)].ast_idx
        if ast_idx_u == 0xFFFF_FFFF:
            return (False, String(""))
        var ast_idx = Int(ast_idx_u)
        if ast_idx < 0 or ast_idx >= len(dm.files.asts):
            return (False, String(""))
        ref ast = dm.files.asts[ast_idx]
        var st = ast.get_stmt(ref_loc[1])
        var dec_span = SliceSpan.EMPTY
        if case .def_decl(dd_idx) = st.kind:
            dec_span = ast.get_def_decl(dd_idx).decorators
        elif case .type_decl(td_idx) = st.kind:
            dec_span = ast.get_type_decl(td_idx).decorators
        elif case .comptime_decl(cd_idx) = st.kind:
            dec_span = ast.get_comptime_decl(cd_idx).decorators
        var dv = ast.view_expr_ids(dec_span)
        for i in range(len(dv)):
            var info = _unpack_decorator_info(ast, dv[i], dm.arenas.interner)
            var dname = String(dm.arenas.interner.resolve_ref(info[0]))
            if dname == target_dec:
                if len(info[1]) > 0:
                    return (True, info[1][0])
                var dec_u = ast.unwrap_parens(dv[i])
                if dec_u.is_valid():
                    if case .call(_, args_span) = ast.get_expr(dec_u).kind:
                        var av = ast.view_call_args(args_span)
                        for ai in range(len(av)):
                            if (
                                av[ai].unpack_style == AstArgUnpackStyle.keyword
                                and av[ai].keyword_sym != 0
                                and dm.arenas.interner.resolve_ref(
                                    av[ai].keyword_sym
                                )
                                == "use"
                            ):
                                var vu = ast.unwrap_parens(av[ai].value)
                                if vu.is_valid():
                                    if case .decl_ref(rep_sym, _) = (
                                        ast.get_expr(vu).kind
                                    ):
                                        var decl_nm = String(
                                            dm.arenas.interner.resolve_ref(
                                                dm.arenas.decls.get_entry(
                                                    decl
                                                ).name_sym
                                            )
                                        )
                                        var rep_nm = String(
                                            dm.arenas.interner.resolve_ref(
                                                rep_sym
                                            )
                                        )
                                        return (
                                            True,
                                            String(
                                                "'",
                                                decl_nm,
                                                "' is ",
                                                target_dec,
                                                ", use '",
                                                rep_nm,
                                                "' instead",
                                            ),
                                        )
                return (True, String("declaration is ", target_dec))
    return (False, String(""))


def _get_deprecated_info(
    dm: DeclMaterializer, decl: DeclId
) -> Tuple[Bool, String]:
    """Checks `@deprecated` decorator on `.mojo_source` decls via `dm.decl_ast_ref`.
    """
    return _extract_stability_decorator_info(dm, decl, "deprecated")


def _get_unavailable_info(
    dm: DeclMaterializer, decl: DeclId
) -> Tuple[Bool, String]:
    """Checks `@unavailable` decorator on `.mojo_source` decls via `dm.decl_ast_ref`.
    """
    return _extract_stability_decorator_info(dm, decl, "unavailable")


def _get_fieldwise_init_info(
    dm: DeclMaterializer, struct_decl: DeclId
) -> Tuple[Bool, Bool]:
    """Returns `(has_fieldwise_init, is_implicit_ctor)` for `.mojo_source` structs.
    """
    if not dm.arenas.decls.is_valid_id(struct_decl):
        return (False, False)
    if case .some(ref_loc) = dm.decl_ast_ref.find(struct_decl):
        if not ref_loc[0].is_valid() or Int(ref_loc[0].raw) >= len(
            dm.files.entries
        ):
            return (False, False)
        var ast_idx_u = dm.files.entries[Int(ref_loc[0].raw)].ast_idx
        if ast_idx_u == 0xFFFF_FFFF:
            return (False, False)
        var ast_idx = Int(ast_idx_u)
        if ast_idx < 0 or ast_idx >= len(dm.files.asts):
            return (False, False)
        ref ast = dm.files.asts[ast_idx]
        var st = ast.get_stmt(ref_loc[1])
        if case .type_decl(td_idx) = st.kind:
            var td = ast.get_type_decl(td_idx)
            var dv = ast.view_expr_ids(td.decorators)
            for i in range(len(dv)):
                var info = _unpack_decorator_info(
                    ast, dv[i], dm.arenas.interner
                )
                var dname = String(dm.arenas.interner.resolve_ref(info[0]))
                if dname == "fieldwise_init":
                    var is_imp = len(info[1]) > 0 and info[1][0] == "implicit"
                    return (True, is_imp)
    return (False, False)


def _is_implicit_ctor_decl(dm: DeclMaterializer, decl: DeclId) -> Bool:
    if not dm.arenas.decls.is_valid_id(decl):
        return False
    if dm.arenas.decls.has_signature(decl):
        var sig = dm.arenas.decls.get_signature(decl).copy()
        var ct = pre_align_param(sig.type_id, dm.arenas.types)
        if case .some(tup) = _unpack_fn_or_generator_sig(dm.arenas.types, ct):
            var meta = _fn_metadata_or_default(dm.arenas.types, tup[3])
            if meta.is_implicit:
                return True
    # Also check AST `@implicit` directly for `.mojo_source`
    if case .some(ref_loc) = dm.decl_ast_ref.find(decl):
        if ref_loc[0].is_valid() and Int(ref_loc[0].raw) < len(
            dm.files.entries
        ):
            var ast_idx_u = dm.files.entries[Int(ref_loc[0].raw)].ast_idx
            if ast_idx_u != 0xFFFF_FFFF:
                var ast_idx = Int(ast_idx_u)
                if ast_idx >= 0 and ast_idx < len(dm.files.asts):
                    ref ast = dm.files.asts[ast_idx]
                    if case .def_decl(dd_idx) = ast.get_stmt(ref_loc[1]).kind:
                        var dv = ast.view_expr_ids(
                            ast.get_def_decl(dd_idx).decorators
                        )
                        for i in range(len(dv)):
                            var info = _unpack_decorator_info(
                                ast, dv[i], dm.arenas.interner
                            )
                            if (
                                String(dm.arenas.interner.resolve_ref(info[0]))
                                == "implicit"
                            ):
                                return True
    return False


def _collect_struct_field_specs(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    struct_decl: DeclId,
    use_site: FileSpan,
) -> List[FnParamSpec]:
    """Extracts `field_decl`s in order for synthesized `@fieldwise_init` constructor.
    """
    var out = List[FnParamSpec]()
    if not dm.arenas.decls.is_valid_id(struct_decl):
        return out^
    if not dm.arenas.decls.has_body(
        struct_decl
    ) and not dm.active_decls.contains(struct_decl):
        try:
            _ = dm.materialize_decl_body(diag, struct_decl, use_site)
        except:
            pass
    if not dm.arenas.decls.has_body(struct_decl):
        return out^
    var ch_span = dm.arenas.decls.get_body(struct_decl).child_decls
    var ch_v = dm.arenas.decls.decl_ids_view(ch_span)
    var ch_list = List[DeclId](capacity=len(ch_v))
    for i in range(len(ch_v)):
        ch_list.append(ch_v[i])
    for i in range(len(ch_list)):
        var fd = ch_list[i]
        if not dm.arenas.decls.is_valid_id(fd):
            continue
        var fe = dm.arenas.decls.get_entry(fd).copy()
        if fe.kind != DeclKind.field_decl:
            continue
        if not dm.arenas.decls.has_signature(fd):
            try:
                _ = solver.materialize_decl_sig(dm, diag, fd, use_site)
            except:
                pass
        if dm.arenas.decls.has_signature(fd):
            var fsig = dm.arenas.decls.get_signature(fd).copy()
            out.append(
                FnParamSpec(
                    fe.name_sym,
                    fsig.type_id,
                    ArgConvention.owned_var,
                    PassingKind.pos_or_kw,
                    False,
                    ParamExprId.INVALID,
                )
            )
    return out^


struct OverloadResolutionResult(Copyable, Deinitable):
    """Final result of `OverloadResolver.resolve_call`."""

    var success: Bool
    var selected_decl: DeclId
    var is_synthesized_fieldwise: Bool
    var value: CValue
    var metrics: OverloadFitnessMetrics
    var primary_diag: DiagId
    var is_ambiguous: Bool
    var has_inconclusive: Bool
    var resolved_params: List[ParamExprId]
    var struct_decl: DeclId
    var struct_pspan: SliceSpan
    var is_mojoc: Bool

    def __init__(
        out self,
        success: Bool,
        selected_decl: DeclId,
        is_synthesized_fieldwise: Bool,
        var value: CValue,
        metrics: OverloadFitnessMetrics,
        primary_diag: DiagId,
        is_ambiguous: Bool,
        has_inconclusive: Bool = False,
        var resolved_params: List[ParamExprId] = List[ParamExprId](),
        struct_decl: DeclId = DeclId.INVALID,
        struct_pspan: SliceSpan = SliceSpan.EMPTY,
        is_mojoc: Bool = False,
    ):
        self.success = success
        self.selected_decl = selected_decl
        self.is_synthesized_fieldwise = is_synthesized_fieldwise
        self.value = value^
        self.metrics = metrics
        self.primary_diag = primary_diag
        self.is_ambiguous = is_ambiguous
        self.has_inconclusive = has_inconclusive
        self.resolved_params = resolved_params^
        self.struct_decl = struct_decl
        self.struct_pspan = struct_pspan
        self.is_mojoc = is_mojoc


@always_inline
def _extract_struct_type_and_params(
    type_arena: TypeArena, tid: TypeId
) -> Optional[Tuple[DeclId, SliceSpan]]:
    return extract_struct_type_and_params(type_arena, tid)


def _is_type_kind_spec_ov(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var c = pre_align_param(tid, dm.arenas.types)
    if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(c).kind:
        case .type_type() | .trait_type(_) | .trait_intersection(
            _
        ) | .meta_type(_) | .some_trait(_):
            return True
        case _:
            return False


def _is_type_pe_ov(dm: DeclMaterializer, pe: ParamExprId) -> Bool:
    var cur = _unwrap_pe_for_bound(dm, pe)
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return False
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .value(.type_val(_)) | .value(.singleton_val(_)) | .type_param(
                _, _
            ):
                return True
            case .value(.symbolic_param_expr(inner_s)):
                cur = _unwrap_pe_for_bound(dm, inner_s)
                continue
            case .param_decl_ref(pd, pt):
                if _is_type_kind_spec_ov(dm, pt):
                    return True
                if dm.arenas.decls.is_valid_id(
                    pd
                ) and dm.arenas.decls.has_signature(pd):
                    return _is_type_kind_spec_ov(
                        dm, dm.arenas.decls.get_signature(pd).type_id
                    )
                return False
            case .param_index_ref(_, _, pt):
                return _is_type_kind_spec_ov(dm, pt)
            case _:
                return False
    return False


def _align_struct_args_for_subst_ov(
    struct_decl: DeclId,
    struct_param_args: SliceSpan,
    dm: DeclMaterializer,
) -> List[ParamExprId]:
    """Aligns `struct_param_args` against `struct_decl`'s full parameter slots,
    preserving slot alignment when leading `infer_only` non-type params (e.g.
    `Span[mut: Bool, //, T, origin]` / `Pointer[mut: Bool, //, type, origin]`)
    were omitted in user-written type arguments (`Span[Int, MutAnyOrigin]`)."""
    var out = List[ParamExprId]()
    if not dm.arenas.decls.is_valid_id(
        struct_decl
    ) or not dm.arenas.decls.has_signature(struct_decl):
        return out^
    var ssig = dm.arenas.decls.get_signature(struct_decl).copy()
    var spdecls = dm.arenas.decls.decl_ids_view(ssig.param_decls)
    var sargs = dm.arenas.types.param_slice_view(struct_param_args)
    var spv = struct_param_specs_snap(dm, struct_decl)
    var n_bind = max(max(len(spdecls), len(sargs)), len(spv))
    for _ in range(n_bind):
        out.append(ParamExprId.INVALID)

    var use_exp_map = False
    var exp_idxs = List[Int]()
    if len(spv) > 0 and len(sargs) > 0 and len(sargs) < n_bind:
        if spv[0].passing == PassingKind.infer_only:
            for si in range(len(spv)):
                if spv[si].passing != PassingKind.infer_only:
                    exp_idxs.append(si)
            var sp0_is_bool = False
            var sp0_c = pre_align_param(spv[0].type_id, dm.arenas.types)
            if sp0_c.is_valid() and Int(sp0_c.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(sp0_sd, _) = dm.arenas.types.get(
                    sp0_c
                ).kind:
                    sp0_is_bool = dm.arenas.std_symbols.is_kind(
                        unwrap_import_decl_fast(dm, sp0_sd),
                        StdSymbolKind.bool_type,
                    )
            var exp0_is_dtype = False
            if len(exp_idxs) > 0:
                var e0_c = pre_align_param(
                    spv[exp_idxs[0]].type_id, dm.arenas.types
                )
                if e0_c.is_valid() and Int(e0_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(e0_c).kind:
                        case .dtype_type():
                            exp0_is_dtype = True
                        case .struct_type(e0_sd, _):
                            exp0_is_dtype = dm.arenas.std_symbols.is_kind(
                                unwrap_import_decl_fast(dm, e0_sd),
                                StdSymbolKind.dtype,
                            )
                        case _:
                            pass
            var sarg0_is_dtype = False
            if sp0_is_bool and exp0_is_dtype and sargs[0].is_valid():
                if extract_dtype_from_pe(dm, sargs[0]).__bool__():
                    sarg0_is_dtype = True
                elif Int(sargs[0].raw) < len(dm.arenas.param_exprs.nodes):
                    var s0_pt = TypeId.INVALID
                    match dm.arenas.param_exprs.nodes[Int(sargs[0].raw)]:
                        case .param_decl_ref(s0_pd, s0_t):
                            s0_pt = s0_t
                            if (
                                not s0_pt.is_valid()
                                and dm.arenas.decls.is_valid_id(s0_pd)
                                and dm.arenas.decls.has_signature(s0_pd)
                            ):
                                s0_pt = dm.arenas.decls.get_signature(
                                    s0_pd
                                ).type_id
                        case .param_index_ref(
                            _, _, s0_t
                        ) | .struct_extract_named(_, _, s0_t) | .apply(
                            _, _, s0_t
                        ) | .param_op(
                            _, _, s0_t
                        ):
                            s0_pt = s0_t
                        case _:
                            pass
                    if s0_pt.is_valid():
                        var s0_pc = pre_align_param(s0_pt, dm.arenas.types)
                        if s0_pc.is_valid() and Int(s0_pc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(s0_pc).kind:
                                case .dtype_type():
                                    sarg0_is_dtype = True
                                case .struct_type(s0_sd, _):
                                    sarg0_is_dtype = (
                                        dm.arenas.std_symbols.is_kind(
                                            unwrap_import_decl_fast(dm, s0_sd),
                                            StdSymbolKind.dtype,
                                        )
                                    )
                                case _:
                                    pass
            if (
                len(exp_idxs) > 0
                and len(sargs) <= len(exp_idxs)
                and not _is_type_kind_spec_ov(dm, spv[0].type_id)
                and (
                    (
                        _is_type_kind_spec_ov(dm, spv[exp_idxs[0]].type_id)
                        and _is_type_pe_ov(dm, sargs[0])
                    )
                    or (sp0_is_bool and exp0_is_dtype and sarg0_is_dtype)
                )
            ):
                use_exp_map = True

    for j in range(len(sargs)):
        var ti = exp_idxs[j] if use_exp_map else j
        if ti < len(out) and sargs[j].is_valid():
            out[ti] = sargs[j]
    if len(sargs) > 0:
        for si_d in range(min(len(spv), len(out))):
            if (
                not out[si_d].is_valid()
                and spv[si_d].has_default
                and spv[si_d].default_expr.is_valid()
            ):
                out[si_d] = spv[si_d].default_expr
    return out^


def _build_subst_maps_for_struct_and_fn(
    struct_decl: DeclId,
    struct_param_args: SliceSpan,
    fn_decl: DeclId,
    fn_resolved_params: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Tuple[List[ParamExprId], Dict[DeclId, ParamExprId]]:
    """Builds combined De Bruijn bindings and `ParamDeclRef` map for struct + fn params.
    """
    var decl_map = Dict[DeclId, ParamExprId]()
    var bindings = List[ParamExprId]()

    if dm.arenas.decls.is_valid_id(
        struct_decl
    ) and dm.arenas.decls.has_signature(struct_decl):
        var ssig = dm.arenas.decls.get_signature(struct_decl).copy()
        var spdecls_v = dm.arenas.decls.decl_ids_view(ssig.param_decls)
        var spdecls = List[DeclId](capacity=len(spdecls_v))
        for si in range(len(spdecls_v)):
            spdecls.append(spdecls_v[si])
        var aligned = _align_struct_args_for_subst_ov(
            struct_decl, struct_param_args, dm
        )
        if not struct_param_args.is_empty() and Int(
            struct_param_args.count
        ) < len(aligned):
            var spspan_b = dm.arenas.decls.get_param_specs(struct_decl)
            var sp_specs_b = _snapshot_fn_params(dm.arenas.types, spspan_b)
            var n_fill = min(len(aligned), len(sp_specs_b))
            var found_mut: Optional[Bool] = None
            var found_oid = OriginId.INVALID
            var found_ell_origin = False
            for j in range(n_fill):
                if not aligned[j].is_valid():
                    continue
                if not found_mut:
                    found_mut = _ov_extract_origin_mut_pe(dm, aligned[j])
                var aj_u = _unwrap_pe_for_bound(dm, aligned[j])
                if aj_u.is_valid() and Int(aj_u.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(aj_u.raw)]:
                        case .value(.origin_val(oid_j)):
                            if oid_j.is_valid() and not found_oid.is_valid():
                                found_oid = oid_j
                        case .value(.struct_val(stid_j, _)):
                            var stc_j = pre_align_param(stid_j, dm.arenas.types)
                            if stc_j.is_valid() and Int(stc_j.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(_, psp_j) = (
                                    dm.arenas.types.get(stc_j).kind
                                ):
                                    var pv_j = dm.arenas.types.param_slice_view(
                                        psp_j
                                    )
                                    for pk in range(len(pv_j)):
                                        var pku = _unwrap_pe_for_bound(
                                            dm, pv_j[pk]
                                        )
                                        if pku.is_valid() and Int(
                                            pku.raw
                                        ) < len(dm.arenas.param_exprs.nodes):
                                            if case .value(
                                                .origin_val(oid_k)
                                            ) = (
                                                dm.arenas.param_exprs.nodes[
                                                    Int(pku.raw)
                                                ]
                                            ):
                                                if (
                                                    oid_k.is_valid()
                                                    and not found_oid.is_valid()
                                                ):
                                                    found_oid = oid_k
                        case .value(.ellipsis_val()):
                            var jnm = dm.arenas.interner.resolve_ref(
                                sp_specs_b[j].name_sym
                            )
                            if "origin" in jnm:
                                found_ell_origin = True
                        case _:
                            pass
            for i in range(n_fill):
                if aligned[i].is_valid():
                    continue
                if (
                    sp_specs_b[i].has_default
                    and sp_specs_b[i].default_expr.is_valid()
                ):
                    aligned[i] = sp_specs_b[i].default_expr
                elif sp_specs_b[i].passing == PassingKind.infer_only:
                    var inm = String(
                        dm.arenas.interner.resolve_ref(sp_specs_b[i].name_sym)
                    )
                    if "mut" in inm:
                        if found_mut:
                            aligned[i] = dm.arenas.param_exprs.make_bool(
                                found_mut.value()
                            )
                        elif found_ell_origin:
                            aligned[i] = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.ellipsis_val())
                            )
                    elif "._mlir_" in inm:
                        if found_oid.is_valid():
                            aligned[i] = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.origin_val(found_oid)
                                )
                            )
                        elif found_ell_origin:
                            aligned[i] = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.ellipsis_val())
                            )
        for i in range(len(spdecls)):
            if i < len(aligned) and aligned[i].is_valid():
                decl_map[spdecls[i]] = aligned[i]
                bindings.append(aligned[i])
            else:
                bindings.append(ParamExprId.INVALID)

    if dm.arenas.decls.is_valid_id(fn_decl) and dm.arenas.decls.has_signature(
        fn_decl
    ):
        var fsig = dm.arenas.decls.get_signature(fn_decl).copy()
        var fpdecls = dm.arenas.decls.decl_ids_view(fsig.param_decls)
        for i in range(len(fpdecls)):
            if i < len(fn_resolved_params) and fn_resolved_params[i].is_valid():
                decl_map[fpdecls[i]] = fn_resolved_params[i]
        # Notice De Bruijn depth-0 for fn params overrides if fn has own params
        if len(fn_resolved_params) > 0:
            bindings = fn_resolved_params.copy()

    if dm.arenas.decls.is_valid_id(struct_decl) and dm.arenas.decls.has_body(
        struct_decl
    ):
        var chv_view = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(struct_decl).child_decls
        )
        var chv = List[DeclId](capacity=len(chv_view))
        for ci in range(len(chv_view)):
            chv.append(chv_view[ci])
        for ci in range(len(chv)):
            var cd = chv[ci]
            if not dm.arenas.decls.is_valid_id(cd):
                continue
            if dm.arenas.decls.get_entry(cd).kind == DeclKind.alias_decl:
                if not dm.arenas.decls.has_body(
                    cd
                ) and not dm.active_decls.contains(cd):
                    try:
                        _ = dm.materialize_decl_body(diag, cd)
                    except:
                        pass
                if dm.arenas.decls.has_body(cd):
                    if case .some(cv) = dm.arenas.decls.get_body(
                        cd
                    ).comptime_value:
                        decl_map[cd] = _pvalue_to_param_expr(
                            dm.arenas.param_exprs, cv
                        )
                        continue
                if dm.arenas.decls.has_signature(cd):
                    var atid = dm.arenas.decls.get_signature(cd).type_id
                    if atid.is_valid():
                        if case .meta_type(inner_at) = dm.arenas.types.get(
                            pre_align_param(atid, dm.arenas.types)
                        ).kind:
                            decl_map[cd] = dm.arenas.param_exprs.make_type(
                                inner_at
                            )

    return (bindings^, decl_map^)


def _fn_params_all_valid_ov(
    fn_decl: DeclId,
    fn_resolved_params: List[ParamExprId],
    dm: DeclMaterializer,
) -> Bool:
    var n_fn_params = len(fn_resolved_params)
    if dm.arenas.decls.is_valid_id(fn_decl) and dm.arenas.decls.has_signature(
        fn_decl
    ):
        var fp_span = dm.arenas.decls.get_param_specs(fn_decl)
        if not fp_span.is_empty():
            n_fn_params = Int(fp_span.count)
        else:
            var fsig_t = pre_align_param(
                dm.arenas.decls.get_signature(fn_decl).type_id, dm.arenas.types
            )
            if case .some(ft) = _unpack_fn_or_generator_sig(
                dm.arenas.types, fsig_t
            ):
                n_fn_params = Int(ft[0].count)
    if len(fn_resolved_params) < n_fn_params:
        return False
    for fi in range(len(fn_resolved_params)):
        if not fn_resolved_params[fi].is_valid():
            return False
    return True


def _substitute_type_with_struct_and_fn(
    tid: TypeId,
    self_tid: TypeId,
    struct_decl: DeclId,
    struct_param_args: SliceSpan,
    fn_decl: DeclId,
    fn_resolved_params: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    fn_scope_resolved: Bool = True,
) -> TypeId:
    if not tid.is_valid():
        return tid
    var maps = _build_subst_maps_for_struct_and_fn(
        struct_decl, struct_param_args, fn_decl, fn_resolved_params, dm, diag
    )
    var st_bindings = _align_struct_args_for_subst_ov(
        struct_decl, struct_param_args, dm
    )
    var has_fn = dm.arenas.decls.is_valid_id(fn_decl)
    var any_st_valid = False
    var all_st_valid = len(st_bindings) > 0
    for si in range(len(st_bindings)):
        if st_bindings[si].is_valid():
            any_st_valid = True
        else:
            all_st_valid = False

    var out = tid
    var out_is_alias_gen = False
    if has_fn and len(fn_resolved_params) == 0 and not fn_scope_resolved:
        if dm.arenas.decls.get_entry(fn_decl).kind == DeclKind.alias_decl:
            var alias_has_own_params = False
            if dm.arenas.decls.has_signature(fn_decl):
                alias_has_own_params = not dm.arenas.decls.get_signature(
                    fn_decl
                ).param_decls.is_empty()
            if not alias_has_own_params:
                out_is_alias_gen = True
            else:
                var out_pre_g = pre_align_param(out, dm.arenas.types)
                if out_pre_g.is_valid() and Int(out_pre_g.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .generator_type(_, _, _) = dm.arenas.types.get(
                        out_pre_g
                    ).kind:
                        out_is_alias_gen = True
    var st_repl = IndexParameterReplacer.full(
        ImmSpan(st_bindings)
    ) if all_st_valid else IndexParameterReplacer.partial(ImmSpan(st_bindings))
    if has_fn and not out_is_alias_gen:
        var st_dmap = Dict[DeclId, ParamExprId]()
        var fn_dmap = Dict[DeclId, ParamExprId]()
        var fn_pd_set = Set[DeclId]()
        if dm.arenas.decls.has_signature(fn_decl):
            var fpds_sp = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(fn_decl).param_decls
            )
            for fpi in range(len(fpds_sp)):
                fn_pd_set.add(fpds_sp[fpi])
        for entry in maps[1].items():
            if entry.key in fn_pd_set:
                fn_dmap[entry.key] = entry.value
            else:
                st_dmap[entry.key] = entry.value
        if any_st_valid:
            var wrapped = dm.arenas.types.intern(
                TypeKind.fn_type(
                    SliceSpan.EMPTY, SliceSpan.EMPTY, out, 0xFFFF_FFFF
                )
            )
            var sub_wrapped = st_repl.replace_type(
                wrapped,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                diag,
                use_site,
            )
            if case .fn_type(_, _, inner_out, _) = dm.arenas.types.get(
                sub_wrapped
            ).kind:
                out = inner_out
        if (
            self_tid.is_valid()
            and dm.arenas.decls.is_valid_id(struct_decl)
            and dm.arenas.decls.has_signature(struct_decl)
        ):
            var st_ms_h = dm.arenas.decls.get_signature(
                struct_decl
            ).members_scope
            if st_ms_h.is_valid():
                var sh_h = dm.arenas.scopes.lookup_local(
                    st_ms_h, StringInterner.SYM_SELF_TYPE
                )
                var st_pe_h = dm.arenas.param_exprs.make_type(self_tid)
                for shi in range(len(sh_h)):
                    st_dmap[sh_h[shi]] = st_pe_h
        if len(st_dmap) > 0:
            out = subst_decl_refs_in_type(
                out,
                st_dmap,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=True,
                unwrap_upcast=False,
            )
        if self_tid.is_valid() and dm.arenas.decls.is_valid_id(struct_decl):
            out = subst_struct_member_alias_refs_in_type(
                out, struct_decl, self_tid, DeclId.INVALID, dm
            )
            var out_p1 = resolve_mojo_source_struct_type_projection(
                out, dm, diag
            )
            if out_p1 != out:
                out = subst_struct_member_alias_refs_in_type(
                    out_p1, struct_decl, self_tid, DeclId.INVALID, dm
                )
                out = resolve_mojo_source_struct_type_projection(out, dm, diag)
            else:
                out = out_p1
        if len(fn_resolved_params) > 0 or fn_scope_resolved:
            var all_fn_valid = _fn_params_all_valid_ov(
                fn_decl, fn_resolved_params, dm
            )
            if all_fn_valid or len(fn_resolved_params) > 0:
                var fn_repl = IndexParameterReplacer.full(
                    ImmSpan(fn_resolved_params)
                ) if all_fn_valid else IndexParameterReplacer.partial(
                    ImmSpan(fn_resolved_params)
                )
                out = fn_repl.replace_type(
                    out,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    diag,
                    use_site,
                )
        if len(fn_dmap) > 0:
            out = subst_decl_refs_in_type(
                out,
                fn_dmap,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=True,
                unwrap_upcast=False,
            )
        if len(fn_resolved_params) > 0 or len(fn_dmap) > 0:
            out = resolve_mojo_source_struct_type_projection(out, dm, diag)
    else:
        if any_st_valid:
            out = st_repl.replace_type(
                out,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                diag,
                use_site,
            )
        if (
            self_tid.is_valid()
            and dm.arenas.decls.is_valid_id(struct_decl)
            and dm.arenas.decls.has_signature(struct_decl)
        ):
            var st_ms_e = dm.arenas.decls.get_signature(
                struct_decl
            ).members_scope
            if st_ms_e.is_valid():
                var sh_e = dm.arenas.scopes.lookup_local(
                    st_ms_e, StringInterner.SYM_SELF_TYPE
                )
                var st_pe_e = dm.arenas.param_exprs.make_type(self_tid)
                for shi in range(len(sh_e)):
                    maps[1][sh_e[shi]] = st_pe_e
        if len(maps[1]) > 0:
            out = subst_decl_refs_in_type(
                out,
                maps[1],
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=True,
                unwrap_upcast=False,
            )
        if self_tid.is_valid() and dm.arenas.decls.is_valid_id(struct_decl):
            out = subst_struct_member_alias_refs_in_type(
                out, struct_decl, self_tid, DeclId.INVALID, dm
            )
            var out_p1 = resolve_mojo_source_struct_type_projection(
                out, dm, diag
            )
            if out_p1 != out:
                out = subst_struct_member_alias_refs_in_type(
                    out_p1, struct_decl, self_tid, DeclId.INVALID, dm
                )
                out = resolve_mojo_source_struct_type_projection(out, dm, diag)
            else:
                out = out_p1
    var out_c = pre_align_param(out, dm.arenas.types)
    if out_c.is_valid() and Int(out_c.raw) < Int(dm.arenas.types.count()):
        if case .param_decl_type(pd) = dm.arenas.types.get(out_c).kind:
            if (
                dm.arenas.decls.is_valid_id(pd)
                and dm.arenas.decls.get_entry(pd).name_sym
                == StringInterner.SYM_SELF_TYPE
                and self_tid.is_valid()
            ):
                return self_tid
        elif case .trait_type(tr_out) = dm.arenas.types.get(out_c).kind:
            if (
                self_tid.is_valid()
                and dm.arenas.decls.is_valid_id(fn_decl)
                and tr_out.is_valid()
                and Int(tr_out.raw) < Int(dm.arenas.traits.count())
            ):
                var fn_p = unwrap_import_decl_fast(
                    dm, dm.arenas.decls.get_entry(fn_decl).parent_decl
                )
                var tr_d = unwrap_import_decl_fast(
                    dm, dm.arenas.traits.get(tr_out).decl
                )
                if fn_p.is_valid() and fn_p == tr_d:
                    return self_tid
    return out


def _substitute_constraints_with_struct_and_fn(
    cids: ImmSpan[ConstraintId, _],
    struct_decl: DeclId,
    struct_param_args: SliceSpan,
    fn_decl: DeclId,
    fn_resolved_params: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    fn_scope_resolved: Bool = True,
) -> List[ConstraintId]:
    var out = List[ConstraintId](capacity=len(cids))
    if len(cids) == 0:
        return out^
    var maps = _build_subst_maps_for_struct_and_fn(
        struct_decl, struct_param_args, fn_decl, fn_resolved_params, dm, diag
    )
    if (
        dm.arenas.decls.is_valid_id(struct_decl)
        and not struct_param_args.is_empty()
    ):
        var self_tid_c = dm.arenas.types.intern(
            TypeKind.struct_type(struct_decl, struct_param_args)
        )
        var self_tpe_c = dm.arenas.param_exprs.make_type(self_tid_c)
        var ch_list = List[DeclId]()
        if dm.arenas.decls.has_body(struct_decl):
            var ch_v = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_body(struct_decl).child_decls
            )
            for chi in range(len(ch_v)):
                ch_list.append(ch_v[chi])
        elif dm.arenas.decls.has_signature(struct_decl):
            var ms_c = dm.arenas.decls.get_signature(struct_decl).members_scope
            if ms_c.is_valid() and Int(ms_c.raw) < len(
                dm.arenas.scopes._scopes
            ):
                for bucket in dm.arenas.scopes._scopes[
                    Int(ms_c.raw)
                ].bindings.values():
                    for bi in range(len(bucket)):
                        ch_list.append(bucket[bi])
        for chi in range(len(ch_list)):
            var md_c = ch_list[chi]
            if not dm.arenas.decls.is_valid_id(md_c) or md_c in maps[1]:
                continue
            var me_c = dm.arenas.decls.get_entry(md_c).copy()
            if (
                me_c.kind == DeclKind.alias_decl
                and me_c.source_kind == DeclOriginSource.mojo_source
                and me_c.name_sym != 0
                and dm.arenas.decls.get_param_specs(md_c).is_empty()
            ):
                var mtid_c = dm.arenas.decls.get_signature(md_c).type_id if (
                    dm.arenas.decls.has_signature(md_c)
                    and dm.arenas.decls.get_signature(md_c).type_id.is_valid()
                ) else dm.arenas.types.type_type()
                maps[1][md_c] = dm.arenas.param_exprs.intern(
                    ParamExprNode.struct_extract_named(
                        self_tpe_c, me_c.name_sym, mtid_c
                    )
                )
    var st_bindings = _align_struct_args_for_subst_ov(
        struct_decl, struct_param_args, dm
    )
    var has_fn = dm.arenas.decls.is_valid_id(fn_decl)
    var any_st_valid = False
    var all_st_valid = len(st_bindings) > 0
    for si in range(len(st_bindings)):
        if st_bindings[si].is_valid():
            any_st_valid = True
        else:
            all_st_valid = False
    var all_fn_valid = _fn_params_all_valid_ov(fn_decl, fn_resolved_params, dm)
    var st_repl = IndexParameterReplacer.full(
        ImmSpan(st_bindings)
    ) if all_st_valid else IndexParameterReplacer.partial(ImmSpan(st_bindings))
    var fn_repl = IndexParameterReplacer.full(
        ImmSpan(fn_resolved_params)
    ) if all_fn_valid else IndexParameterReplacer.partial(
        ImmSpan(fn_resolved_params)
    )

    var st_pds = List[DeclId]()
    var st_can_i2d = not any_st_valid
    if (
        any_st_valid
        and dm.arenas.decls.is_valid_id(struct_decl)
        and dm.arenas.decls.has_signature(struct_decl)
    ):
        var sp_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(struct_decl).param_decls
        )
        for spi in range(len(sp_v)):
            st_pds.append(sp_v[spi])
        st_can_i2d = len(st_pds) >= len(st_bindings)
        for si in range(len(st_bindings)):
            if st_bindings[si].is_valid() and (
                si >= len(st_pds)
                or not st_pds[si].is_valid()
                or st_pds[si] not in maps[1]
            ):
                st_can_i2d = False
                break
    var fn_needs_sub = has_fn and len(fn_resolved_params) > 0
    var fn_pds = List[DeclId]()
    var fn_can_i2d = not fn_needs_sub
    if fn_needs_sub and dm.arenas.decls.has_signature(fn_decl):
        var fp_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(fn_decl).param_decls
        )
        for fpi in range(len(fp_v)):
            fn_pds.append(fp_v[fpi])
        fn_can_i2d = len(fn_pds) >= len(fn_resolved_params)
        for fi in range(len(fn_resolved_params)):
            if fn_resolved_params[fi].is_valid() and (
                fi >= len(fn_pds)
                or not fn_pds[fi].is_valid()
                or fn_pds[fi] not in maps[1]
            ):
                fn_can_i2d = False
                break
    var use_capture_avoiding_i2d = (
        st_can_i2d and fn_can_i2d and len(maps[1]) > 0
    )

    for i in range(len(cids)):
        var cid = cids[i]
        if not dm.arenas.constraints.is_valid_id(cid):
            continue
        var cnode = dm.arenas.constraints.get(cid)
        var prop = cnode.proposition
        if use_capture_avoiding_i2d:
            if has_fn:
                if any_st_valid and len(st_pds) > 0:
                    var st_i2d = IndexToDeclHook(
                        ImmSpan(st_pds), target_depth=1, track_depth=True
                    )
                    prop = run_ir_transform_pe(
                        prop,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        st_i2d,
                    )
                if fn_needs_sub and len(fn_pds) > 0:
                    var fn_i2d = IndexToDeclHook(
                        ImmSpan(fn_pds), target_depth=0, track_depth=True
                    )
                    prop = run_ir_transform_pe(
                        prop,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        fn_i2d,
                    )
            elif any_st_valid and len(st_pds) > 0:
                var st_i2d0 = IndexToDeclHook(
                    ImmSpan(st_pds), target_depth=0, track_depth=True
                )
                prop = run_ir_transform_pe(
                    prop,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    st_i2d0,
                )
            prop = subst_decl_refs_in_pe(
                prop,
                maps[1],
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=True,
                unwrap_upcast=False,
            )
            out.append(
                dm.arenas.constraints.intern(
                    prop, cnode.else_message_sym, cnode.loc
                )
            )
            continue
        if has_fn:
            if any_st_valid:
                var wrapped = dm.arenas.param_exprs.intern(
                    ParamExprNode.quote_node(prop)
                )
                var sub_wrapped = st_repl.replace_expr(
                    wrapped,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    diag,
                    cnode.loc,
                )
                if case .quote_node(inner_prop) = dm.arenas.param_exprs.nodes[
                    Int(sub_wrapped.raw)
                ]:
                    prop = inner_prop
            if len(fn_resolved_params) > 0 or (
                fn_scope_resolved and all_fn_valid
            ):
                prop = fn_repl.replace_expr(
                    prop,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    diag,
                    cnode.loc,
                )
        elif any_st_valid:
            prop = st_repl.replace_expr(
                prop,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                diag,
                cnode.loc,
            )
        if len(maps[1]) > 0:
            prop = subst_decl_refs_in_pe(
                prop,
                maps[1],
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=True,
                unwrap_upcast=False,
            )
        out.append(
            dm.arenas.constraints.intern(
                prop, cnode.else_message_sym, cnode.loc
            )
        )
    return out^


def _check_runtime_arg_convention(
    actual_cat: ValueCategory,
    expected_conv: ArgConvention,
) -> Tuple[Bool, UInt32]:
    """Checks runtime argument convention & returns `(ok, mismatch_cost)` (`05` §6.1).
    """
    match expected_conv:
        case .mut:
            if actual_cat == ValueCategory.lvalue:
                return (True, UInt32(0))
            if actual_cat == ValueCategory.bvalue:
                return (False, UInt32(0))
            return (False, UInt32(0))
        case .out:
            if actual_cat == ValueCategory.lvalue:
                return (True, UInt32(0))
            return (False, UInt32(0))
        case .owned_var | .deinit_arg:
            if actual_cat == ValueCategory.bvalue:
                return (True, UInt32(2))
            if actual_cat == ValueCategory.lvalue:
                return (True, UInt32(1))
            return (True, UInt32(0))
        case .ref_arg:
            if actual_cat == ValueCategory.lvalue:
                return (True, UInt32(0))
            return (True, UInt32(1))
        case .imm | .comptime_param | .unresolved:
            if actual_cat == ValueCategory.bvalue:
                return (True, UInt32(1))
            return (True, UInt32(0))


def _unpack_struct_param_specs(
    mut dm: DeclMaterializer, struct_decl: DeclId
) -> List[M3FnParamSpec]:
    var out = List[M3FnParamSpec]()
    if not dm.arenas.decls.is_valid_id(
        struct_decl
    ) or not dm.arenas.decls.has_signature(struct_decl):
        return out^
    var pv = struct_param_specs_snap(dm, struct_decl)
    if len(pv) > 0:
        for i in range(len(pv)):
            var fp = pv[i]
            var pm = ParamPassingMode.from_passing_kind(fp.passing)
            if (
                pm == ParamPassingMode.variadic_types
                or pm == ParamPassingMode.variadic_vals
            ):
                pm = classify_param_spec_passing_mode(
                    fp.type_id, True, pm, dm.arenas.types
                )
            out.append(M3FnParamSpec(fp, pm))
        return out^
    var spdecls = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(struct_decl).param_decls
    )
    for i in range(len(spdecls)):
        var pd = spdecls[i]
        var p_sym: UInt32 = 0
        var p_tid = dm.arenas.types.type_type()
        if dm.arenas.decls.is_valid_id(pd):
            p_sym = dm.arenas.decls.get_entry(pd).name_sym
            if dm.arenas.decls.has_signature(pd):
                p_tid = dm.arenas.decls.get_signature(pd).type_id
        out.append(
            M3FnParamSpec(
                FnParamSpec(
                    p_sym,
                    p_tid,
                    ArgConvention.comptime_param,
                    PassingKind.pos_or_kw,
                    False,
                    ParamExprId.INVALID,
                ),
                ParamPassingMode.pos_or_kw,
            )
        )
    return out^


def _is_symbolic_type_for_bound(
    dm: DeclMaterializer, tid: TypeId, depth: Int = 0
) -> Bool:
    _ = depth
    return is_symbolic_type_for_bound(dm, tid)


def _is_symbolic_type_for_bound_cached(
    dm: DeclMaterializer, tid: TypeId, mut solver: SolverContext
) -> Bool:
    solver.sync_erroneous_epoch(dm.arenas.decls.erroneous_epoch)
    return is_symbolic_type_cached(
        dm, tid, solver.clean_non_symbolic_types, solver.clean_non_symbolic_pes
    )


@always_inline
def _extract_concrete_type_from_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> TypeId:
    return extract_type_from_pe(dm, pe)


@always_inline
def _canonical_param_list_val_elem_tid_ov(
    etid: TypeId,
    is_variadic_types: Bool,
    mut dm: DeclMaterializer,
) -> TypeId:
    return canonical_param_list_val_elem_tid(etid, is_variadic_types, dm)


def _normalize_variadic_struct_type_ov(
    tid: TypeId, mut dm: DeclMaterializer
) -> TypeId:
    """Applies `normalize_variadic_struct_pspan_for_decl` to `struct_type` (and
    `ref_type`/`meta_type` wrappers) so parameter matching compares packed
    variadic struct types consistently."""
    if not tid.is_valid():
        return tid
    var c = pre_align_param(tid, dm.arenas.types)
    if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
        return tid
    match dm.arenas.types.get(c).kind:
        case .struct_type(sd, psp):
            var sd_c = sd
            var psp_c = psp
            var npsp = normalize_variadic_struct_pspan_for_decl(sd_c, psp_c, dm)
            if npsp != psp_c:
                return dm.arenas.types.intern(TypeKind.struct_type(sd_c, npsp))
            return tid
        case .ref_type(inner, oid, flags):
            var inner_c = inner
            var oid_c = oid
            var flags_c = flags
            var ni = _normalize_variadic_struct_type_ov(inner_c, dm)
            if ni != inner_c:
                return dm.arenas.types.intern(
                    TypeKind.ref_type(ni, oid_c, flags_c)
                )
            return tid
        case .meta_type(inner):
            var inner_c = inner
            var ni = _normalize_variadic_struct_type_ov(inner_c, dm)
            if ni != inner_c:
                return dm.arenas.types.make_meta_type(ni)
            return tid
        case _:
            return tid


def _is_unbound_type_param_slot(
    exp_t: TypeId,
    slots: List[ParamInfSlot],
    env: ParamMatcherEnv,
    dm: DeclMaterializer,
) -> Bool:
    """Returns True when `exp_t` directly refers to an unbound type parameter slot.
    """
    var ec = pre_align_param(exp_t, dm.arenas.types)
    if not ec.is_valid() or Int(ec.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ec).kind:
        case .param_decl_type(pd):
            for si in range(len(slots)):
                if case .some(spd) = env.implicit_param_decls.find(UInt32(si)):
                    if spd == pd:
                        return slots[si].state == ParamSlotState.unbound
        case .param_index_type(dep, idx):
            if dep == 0 and Int(idx) < len(slots):
                return slots[Int(idx)].state == ParamSlotState.unbound
        case _:
            pass
    return False


def _materialize_nm_literal_for_bound(
    actual_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> TypeId:
    var ct = pre_align_param(actual_tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    var target_kind = StdSymbolKind.none
    match dm.arenas.types.get(ct).kind:
        case .pop_int_literal_type():
            target_kind = StdSymbolKind.int_type
        case .pop_float_literal_type():
            target_kind = StdSymbolKind.float64
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_fast(dm, sd_raw)
            if dm.arenas.decls.is_valid_id(sd):
                var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    sd, dm.arenas.decls, dm.arenas.interner
                )
                if sk == StdSymbolKind.int_literal:
                    target_kind = StdSymbolKind.int_type
                elif sk == StdSymbolKind.float_literal:
                    target_kind = StdSymbolKind.float64
                elif sk == StdSymbolKind.string_literal:
                    target_kind = StdSymbolKind.string
        case _:
            pass
    if target_kind == StdSymbolKind.none:
        return TypeId.INVALID
    var sym = dm.arenas.interner.intern(StdSymbols.canonical_name(target_kind))
    var hits = dm.lookup_prelude_symbol(diag, sym)
    for hi in range(len(hits)):
        var hd = unwrap_import_decl_fast(dm, hits[hi])
        if not dm.arenas.decls.is_valid_id(hd):
            continue
        var hk = dm.arenas.decls.get_entry(hd).kind
        if hk == DeclKind.struct_decl:
            return dm.arenas.types.intern(
                TypeKind.struct_type(hd, SliceSpan.EMPTY)
            )
        if hk == DeclKind.alias_decl:
            if not dm.arenas.decls.has_body(
                hd
            ) and not dm.active_decls.contains(hd):
                try:
                    _ = dm.materialize_decl_body(diag, hd, call_span)
                except:
                    pass
            if dm.arenas.decls.has_body(hd):
                if case .some(cv) = dm.arenas.decls.get_body(hd).comptime_value:
                    if case .type_val(tv) = cv:
                        return tv
                    elif case .singleton_val(tv) = cv:
                        return tv
                    elif case .symbolic_param_expr(spe) = cv:
                        var _sp_tmp_ev_d = diag.begin_spec_scope()
                        var ev = eval_param_expr_with_inliner(
                            spe,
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
                        diag.end_spec_scope_rollback(_sp_tmp_ev_d)
                        if ev.kind != EvalOutcomeKind.error_poisoned:
                            if case .type_val(tv2) = ev.value:
                                return tv2
                            elif case .singleton_val(tv2) = ev.value:
                                return tv2
            if dm.arenas.decls.has_signature(hd):
                var st = pre_align_param(
                    dm.arenas.decls.get_signature(hd).type_id, dm.arenas.types
                )
                if st.is_valid() and Int(st.raw) < Int(dm.arenas.types.count()):
                    if case .meta_type(inner_st) = dm.arenas.types.get(st).kind:
                        return inner_st
    return TypeId.INVALID


def _pe_is_ellipsis_val(dm: DeclMaterializer, pe: ParamExprId) -> Bool:
    var cur = _unwrap_pe_for_bound(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        return True
    return False


def _pe_is_type_type_meta(dm: DeclMaterializer, pe: ParamExprId) -> Bool:
    var cur = pe
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return False
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(iu, _) | .downcast(iu, _) | .value(
                .symbolic_param_expr(iu)
            ):
                cur = iu
            case _:
                break
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    var tid: TypeId
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.type_val(t)) | .value(.singleton_val(t)) | .type_param(
            t, _
        ):
            tid = t
        case _:
            return False
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .type_type() = dm.arenas.types.get(ct).kind:
        return True
    return False


def _type_has_unbound_index_or_placeholder(
    dm: DeclMaterializer, tid: TypeId
) -> Bool:
    """Iterative O(|V|) DAG-memoized check for `param_index_type`, `error_type`,
    unresolved `type_type`/`non_struct_type`/`type_projection`, or non-`Error`
    `mlir_deferred_type` inside a function-type bound or candidate."""
    if not tid.is_valid():
        return True
    var visited = Set[UInt64]()
    var work: List[DagWorkItem] = [
        DagWorkItem(DAG_KIND_TYPE, UInt16(0), tid.raw, False)
    ]
    while len(work) > 0:
        var item = work.pop()
        if item.kind == DAG_KIND_TYPE:
            var t_in = TypeId(item.raw_id)
            if not t_in.is_valid() or Int(t_in.raw) >= Int(
                dm.arenas.types.count()
            ):
                return True
            var ct = pre_align_param(t_in, dm.arenas.types)
            if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
                return True
            var vk = dag_visit_key(DAG_KIND_TYPE, item.depth, ct.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.types.get(ct).kind:
                case (
                    .error_type(_)
                    | .type_type()
                    | .non_struct_type()
                    | .param_index_type(_, _)
                    | .type_projection(_, _, _)
                ):
                    return True
                case .mlir_deferred_type(esym):
                    var m_nm = dm.arenas.interner.resolve_ref(esym)
                    if m_nm.startswith("!"):
                        return True
                case .struct_type(sd_raw, pspan):
                    var pv = dm.arenas.types.param_slice_view(pspan)
                    var sd_u = unwrap_import_decl_fast(dm, sd_raw)
                    var sd_k = StdSymbolKind.none
                    if dm.arenas.decls.is_valid_id(
                        sd_u
                    ) and dm.is_std_package_decl(sd_u):
                        sd_k = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                            sd_u, dm.arenas.decls, dm.arenas.interner
                        )
                    var is_std_tl = sd_k == StdSymbolKind.type_list
                    var is_std_pl = sd_k == StdSymbolKind.parameter_list
                    var sm_pv = struct_param_specs_snap(dm, sd_u)
                    var is_var_sd = struct_decl_has_variadic_param(dm, sd_u)
                    for pi in range(len(pv) - 1, -1, -1):
                        if not pv[pi].is_valid():
                            continue
                        if (
                            is_std_tl
                            and pi == 0
                            and len(pv) >= 2
                            and (
                                _pe_is_ellipsis_val(dm, pv[0])
                                or _pe_is_type_type_meta(dm, pv[0])
                            )
                        ):
                            continue
                        if (
                            is_std_pl
                            and pi == 0
                            and len(pv) >= 2
                            and _pe_is_ellipsis_val(dm, pv[0])
                            and pe_is_variadic_pack_node(dm, pv[1])
                        ):
                            continue
                        if (
                            is_var_sd
                            and _pe_is_ellipsis_val(dm, pv[pi])
                            and (
                                (
                                    pi < len(sm_pv)
                                    and sm_pv[pi].passing
                                    == PassingKind.infer_only
                                )
                                or (
                                    pi == 0
                                    and len(pv) == 2
                                    and pe_is_variadic_pack_node(dm, pv[1])
                                )
                            )
                        ):
                            continue
                        work.append(
                            DagWorkItem(
                                DAG_KIND_PE, item.depth, pv[pi].raw, False
                            )
                        )
                case .param_list_type(inner_pl_t):
                    var iplc = pre_align_param(inner_pl_t, dm.arenas.types)
                    if iplc.is_valid() and Int(iplc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .type_type() = dm.arenas.types.get(iplc).kind:
                            pass
                        else:
                            work.append(
                                DagWorkItem(
                                    DAG_KIND_TYPE, item.depth, iplc.raw, False
                                )
                            )
                case _:
                    dag_push_type_children(
                        ct,
                        item.depth,
                        dm.arenas.types,
                        dm.arenas.constraints,
                        work,
                    )
        elif item.kind == DAG_KIND_PE:
            var pid = ParamExprId(item.raw_id)
            if not pid.is_valid() or Int(pid.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            var vk = dag_visit_key(DAG_KIND_PE, item.depth, pid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
                case .param_index_ref(_, _, _) | .value(.ellipsis_val()):
                    return True
                case .type_param(t0, _):
                    if t0.is_valid():
                        work.append(
                            DagWorkItem(
                                DAG_KIND_TYPE, item.depth, t0.raw, False
                            )
                        )
                case .value(.param_list_val(pl_tv, pl_sp)):
                    var pl_args = dm.arenas.param_exprs._snapshot_args(pl_sp)
                    for ai in range(len(pl_args) - 1, -1, -1):
                        if pl_args[ai].is_valid():
                            work.append(
                                DagWorkItem(
                                    DAG_KIND_PE,
                                    item.depth,
                                    pl_args[ai].raw,
                                    False,
                                )
                            )
                    var pltc = pre_align_param(pl_tv, dm.arenas.types)
                    if pltc.is_valid() and Int(pltc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .type_type() = dm.arenas.types.get(pltc).kind:
                            pass
                        else:
                            work.append(
                                DagWorkItem(
                                    DAG_KIND_TYPE, item.depth, pltc.raw, False
                                )
                            )
                case .param_list_concat(cspan, _):
                    var c_args = dm.arenas.param_exprs._snapshot_args(cspan)
                    for ci in range(len(c_args) - 1, -1, -1):
                        if c_args[ci].is_valid():
                            work.append(
                                DagWorkItem(
                                    DAG_KIND_PE,
                                    item.depth,
                                    c_args[ci].raw,
                                    False,
                                )
                            )
                case _:
                    dag_push_pe_children(
                        pid,
                        item.depth,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        work,
                    )
        elif item.kind == DAG_KIND_ORIGIN:
            var oid = OriginId(item.raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(
                dm.arenas.origins.count()
            ):
                continue
            var vk = dag_visit_key(DAG_KIND_ORIGIN, item.depth, oid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            dag_push_origin_children(oid, item.depth, dm.arenas.origins, work)
        elif item.kind == DAG_KIND_TRAIT_REF:
            var tref = TraitRefId(item.raw_id)
            if not tref.is_valid() or Int(tref.raw) >= Int(
                dm.arenas.traits.count()
            ):
                continue
            var vk = dag_visit_key(
                DAG_KIND_TRAIT_REF, item.depth, tref.raw, True
            )
            if vk in visited:
                continue
            visited.add(vk)
            dag_push_trait_ref_children(
                tref, item.depth, dm.arenas.types, dm.arenas.traits, work
            )
    return False


def _format_fn_type_for_diag(dm: DeclMaterializer, tid: TypeId) -> String:
    var u_opt = _unpack_fn_or_generator_sig(dm.arenas.types, tid)
    if not u_opt:
        return _format_type_for_diag_rich(dm, tid)
    var u = u_opt.value()
    var fmeta = _fn_metadata_or_default(dm.arenas.types, u[3])
    var av = _snapshot_fn_params(dm.arenas.types, u[1])
    var out = String("__async def(") if fmeta.is_async else String("def(")
    var printed = 0
    for i in range(len(av)):
        if av[i].name_sym != 0:
            var anm = dm.arenas.interner.resolve_ref(av[i].name_sym)
            if anm == "__error__" or anm == "__result__":
                continue
        if printed > 0:
            out += ", "
        if av[i].convention == ArgConvention.mut:
            out += "mut "
        elif av[i].convention == ArgConvention.owned_var:
            out += "var "
        elif av[i].convention == ArgConvention.deinit_arg:
            out += "deinit "
        out += _format_type_for_diag_rich(dm, av[i].type_id)
        printed += 1
    out += ")"
    if fmeta.is_raising:
        out += " raises"
    if fmeta.is_thin:
        out += " thin"
    if u[2].is_valid():
        var rc_f = pre_align_param(u[2], dm.arenas.types)
        var is_none_ret = False
        if rc_f.is_valid() and Int(rc_f.raw) < Int(dm.arenas.types.count()):
            if case .none_type() = dm.arenas.types.get(rc_f).kind:
                is_none_ret = True
        if not is_none_ret:
            out += " -> " + _format_type_for_diag_rich(dm, u[2])
    return out^


def _specialize_gen_fn_sig_type(
    gd: DeclId,
    g_pspan: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> TypeId:
    if not dm.arenas.decls.is_valid_id(gd) or not dm.arenas.decls.has_signature(
        gd
    ):
        return TypeId.INVALID
    var sig_t = dm.arenas.decls.get_signature(gd).type_id
    if g_pspan.is_empty() or not sig_t.is_valid():
        return sig_t
    var pv = dm.arenas.param_exprs._snapshot_args(g_pspan)
    var outer_info = _extract_leading_outer_struct_gen_info(
        dm, diag, gd, pv, call_span
    )
    var dmap = Dict[DeclId, ParamExprId]()
    var outer_pds = List[DeclId]()
    var outer_pes = List[ParamExprId]()
    var pv_offset = 0
    if outer_info[0]:
        pv_offset = 1
        var osd = outer_info[1]
        var opspan = outer_info[2]
        if not dm.arenas.decls.has_signature(
            osd
        ) and not dm.active_decls.contains(osd):
            try:
                _ = dm.resolve_decl_signature(diag, osd, call_span)
            except:
                pass
        if dm.arenas.decls.has_signature(osd) and not opspan.is_empty():
            var o_pds_v = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(osd).param_decls
            )
            var o_pv = dm.arenas.types.param_slice_view(opspan)
            var n_o = min(len(o_pds_v), len(o_pv))
            for oi in range(len(o_pds_v)):
                outer_pds.append(o_pds_v[oi])
            for oi in range(n_o):
                dmap[o_pds_v[oi]] = o_pv[oi]
            for oi in range(len(o_pv)):
                outer_pes.append(o_pv[oi])
    var pdecls_v = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(gd).param_decls
    )
    var pdecls_snap = List[DeclId](capacity=len(pdecls_v))
    for i in range(len(pdecls_v)):
        pdecls_snap.append(pdecls_v[i])
    var inner_t = sig_t
    var sc = pre_align_param(sig_t, dm.arenas.types)
    var f_psp_specs = List[FnParamSpec]()
    var is_fn_with_params = False
    var fn_asp = SliceSpan.EMPTY
    var fn_ret = TypeId.INVALID
    var fn_midx: UInt32 = 0
    if sc.is_valid() and Int(sc.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(sc).kind:
            case .generator_type(gp_sp, btid, _):
                inner_t = btid
                var fpv = dm.arenas.types.fn_param_slice_view(gp_sp)
                for fi in range(len(fpv)):
                    f_psp_specs.append(fpv[fi])
            case .fn_type(f_psp, f_asp, f_ret, f_midx):
                if not f_psp.is_empty():
                    is_fn_with_params = True
                    fn_asp = f_asp
                    fn_ret = f_ret
                    fn_midx = f_midx
                    var fpv = dm.arenas.types.fn_param_slice_view(f_psp)
                    for fi in range(len(fpv)):
                        f_psp_specs.append(fpv[fi])
            case _:
                pass
    var fn_pv_len = len(pv) - pv_offset
    var n_slots = max(fn_pv_len, len(f_psp_specs))
    var p_list = List[ParamExprId](capacity=n_slots)
    var any_unbound = False
    for pi in range(n_slots):
        if pi < fn_pv_len:
            var src_pe = pv[pi + pv_offset]
            if src_pe.is_valid() and not _pe_is_ellipsis_val(dm, src_pe):
                var eff_pe = src_pe
                if len(dmap) > 0:
                    eff_pe = subst_decl_refs_in_pe(
                        eff_pe,
                        dmap,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        fold_ops=True,
                        unwrap_upcast=False,
                    )
                if len(p_list) > 0:
                    var d_repl = IndexParameterReplacer.partial(ImmSpan(p_list))
                    eff_pe = d_repl.replace_expr(
                        eff_pe,
                        dm.arenas.param_exprs,
                        dm.arenas.types,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        diag,
                        call_span,
                    )
                p_list.append(eff_pe)
                if pi < len(pdecls_snap):
                    dmap[pdecls_snap[pi]] = eff_pe
            else:
                p_list.append(ParamExprId.INVALID)
                any_unbound = True
        elif (
            pi < len(f_psp_specs)
            and f_psp_specs[pi].has_default
            and f_psp_specs[pi].default_expr.is_valid()
        ):
            var def_pe = f_psp_specs[pi].default_expr
            if len(dmap) > 0:
                def_pe = subst_decl_refs_in_pe(
                    def_pe,
                    dmap,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    fold_ops=True,
                    unwrap_upcast=False,
                )
            if len(p_list) > 0:
                var d_repl = IndexParameterReplacer.partial(ImmSpan(p_list))
                def_pe = d_repl.replace_expr(
                    def_pe,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    diag,
                    call_span,
                )
            p_list.append(def_pe)
            if pi < len(pdecls_snap):
                dmap[pdecls_snap[pi]] = def_pe
        else:
            p_list.append(ParamExprId.INVALID)
            any_unbound = True
    if is_fn_with_params and not any_unbound:
        inner_t = dm.arenas.types.intern(
            TypeKind.fn_type(SliceSpan.EMPTY, fn_asp, fn_ret, fn_midx)
        )
    var out_t = inner_t
    if len(outer_pds) > 0 and out_t.is_valid():
        var o_idx_hook = IndexToDeclHook(
            ImmSpan(outer_pds), target_depth=0, track_depth=True
        )
        out_t = run_ir_transform_type(
            out_t,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            o_idx_hook,
        )
    if len(p_list) > 0:
        var repl = IndexParameterReplacer.partial(
            ImmSpan(p_list)
        ) if any_unbound else IndexParameterReplacer.full(ImmSpan(p_list))
        out_t = repl.replace_type(
            out_t,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            diag,
            call_span,
        )
    elif (
        len(outer_pes) > 0
        and dm.arenas.decls.get_entry(gd).source_kind
        != DeclOriginSource.mojo_source
    ):
        var o_repl = IndexParameterReplacer.partial(ImmSpan(outer_pes))
        out_t = o_repl.replace_type(
            out_t,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            diag,
            call_span,
        )
    if len(dmap) > 0 and out_t.is_valid():
        out_t = subst_decl_refs_in_type(
            out_t,
            dmap,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            fold_ops=True,
            unwrap_upcast=False,
        )
    return out_t


def _is_type_or_trait_bound_for_fn_cp(
    dm: DeclMaterializer, tid: TypeId
) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(tid).kind:
        case .trait_type(_) | .trait_intersection(_) | .some_trait(
            _
        ) | .type_type():
            return True
        case _:
            return False


def _is_anytype_bound_for_fn_cp(dm: DeclMaterializer, tid: TypeId) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(tid).kind:
        case .type_type():
            return True
        case .trait_type(tref):
            if tref.is_valid() and Int(tref.raw) < Int(
                dm.arenas.traits.count()
            ):
                var td = unwrap_import_decl_fast(
                    dm, dm.arenas.traits.get(tref).decl
                )
                if dm.arenas.decls.is_valid_id(td) and dm.is_std_package_decl(
                    td
                ):
                    if dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
                        td,
                        dm.arenas.decls,
                        dm.arenas.interner,
                        StdSymbols.TRAIT_BIT_ANY_TYPE,
                    ):
                        return True
        case _:
            pass
    return False


def _parametric_fn_types_compat_for_bound(
    act_fn_tid: TypeId,
    bound_t: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Bool:
    """Checks parametric function-type compatibility against `bound_t`:
    verifies comptime param count & contravariant bounds, `raises` error-type &
    `async` effect compatibility, exact runtime arity/kw-only/leading-fixed
    params before `*args`, conventions, and symbolic/concrete param & return
    compatibility (`T5-C3`)."""
    var af_opt = _unpack_fn_or_generator_sig(dm.arenas.types, act_fn_tid)
    var bf_opt = _unpack_fn_or_generator_sig(dm.arenas.types, bound_t)
    if not af_opt or not bf_opt:
        return True
    var af = af_opt.value()
    var bf = bf_opt.value()
    var a_meta = _fn_metadata_or_default(dm.arenas.types, af[3])
    var b_meta = _fn_metadata_or_default(dm.arenas.types, bf[3])
    var a_never_err = False
    if a_meta.error_type.is_valid():
        var aec = pre_align_param(a_meta.error_type, dm.arenas.types)
        if aec.is_valid() and Int(aec.raw) < Int(dm.arenas.types.count()):
            if case .never_type() = dm.arenas.types.get(aec).kind:
                a_never_err = True
    var b_never_err = False
    if b_meta.error_type.is_valid():
        var bec = pre_align_param(b_meta.error_type, dm.arenas.types)
        if bec.is_valid() and Int(bec.raw) < Int(dm.arenas.types.count()):
            if case .never_type() = dm.arenas.types.get(bec).kind:
                b_never_err = True
    var a_raises = a_meta.is_raising and not a_never_err
    var b_raises = b_meta.is_raising and not b_never_err
    if a_raises and not b_raises:
        return False
    # Compute explicit (non-`infer_only`, non-`implicit`) comptime parameter lists
    # FIRST so `bound_is_param` is True ONLY for genuinely parametric fn-type
    # bounds (`def[T: AnyType](T)`), NOT bounds whose `bf[0]` holds solely
    # `infer_only`/`implicit` outer capture/type params (`def_function[PyArgs, RetType, //, func]`).
    var ap_v = dm.arenas.types.fn_param_slice_view(af[0])
    var bp_v = dm.arenas.types.fn_param_slice_view(bf[0])
    var a_cp = List[TypeId]()
    var a_cp_infer = List[TypeId]()
    var b_cp = List[TypeId]()
    var a_cp_var = False
    var b_cp_var = False
    for api in range(len(ap_v)):
        var pk = ap_v[api].passing
        if pk == PassingKind.infer_only or pk == PassingKind.implicit:
            a_cp_infer.append(ap_v[api].type_id)
            continue
        if pk == PassingKind.variadic_vals or pk == PassingKind.variadic_types:
            a_cp_var = True
            continue
        a_cp.append(ap_v[api].type_id)
    for bpi in range(len(bp_v)):
        var pk = bp_v[bpi].passing
        if pk == PassingKind.infer_only or pk == PassingKind.implicit:
            continue
        if pk == PassingKind.variadic_vals or pk == PassingKind.variadic_types:
            b_cp_var = True
            continue
        b_cp.append(bp_v[bpi].type_id)
    var bound_is_param = len(b_cp) > 0 or b_cp_var
    if (
        bound_is_param
        and not a_cp_var
        and not b_cp_var
        and len(a_cp) < len(b_cp)
    ):
        if len(a_cp_infer) + len(a_cp) == len(b_cp):
            var a_cp_combined = List[TypeId](
                capacity=len(a_cp_infer) + len(a_cp)
            )
            for ii in range(len(a_cp_infer)):
                a_cp_combined.append(a_cp_infer[ii])
            for ii in range(len(a_cp)):
                a_cp_combined.append(a_cp[ii])
            a_cp = a_cp_combined^
        else:
            # Mojo auto-parameterization: an unbound generic struct in a runtime
            # parameter position (e.g. `def sum(val: SIMD) -> Scalar[val.dtype]`
            # or `def _reduce_add(x: SIMD, y: type_of(x)) -> type_of(x)`)
            # implicitly introduces its non-defaulted struct parameters.
            var a_cp_auto = List[TypeId]()
            var a_rt_v = _snapshot_fn_params(dm.arenas.types, af[1])
            for ari in range(len(a_rt_v)):
                if a_rt_v[ari].convention == ArgConvention.out:
                    continue
                var art = pre_align_param(a_rt_v[ari].type_id, dm.arenas.types)
                if not art.is_valid() or Int(art.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                if case .ref_type(art_in, _, _) = dm.arenas.types.get(art).kind:
                    art = pre_align_param(art_in, dm.arenas.types)
                if not art.is_valid() or Int(art.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                if case .struct_type(asd_r, apsp) = dm.arenas.types.get(
                    art
                ).kind:
                    if apsp.is_empty():
                        var asdu = unwrap_import_decl_fast(dm, asd_r)
                        if dm.arenas.decls.is_valid_id(
                            asdu
                        ) and dm.arenas.decls.has_signature(asdu):
                            var s_pspecs = dm.arenas.types.fn_param_slice_view(
                                dm.arenas.decls.get_param_specs(asdu)
                            )
                            for spi in range(len(s_pspecs)):
                                if (
                                    s_pspecs[spi].passing
                                    == PassingKind.infer_only
                                    or s_pspecs[spi].passing
                                    == PassingKind.implicit
                                    or s_pspecs[spi].has_default
                                ):
                                    continue
                                a_cp_auto.append(s_pspecs[spi].type_id)
            if len(a_cp_auto) > 0 and (
                len(a_cp_infer) + len(a_cp_auto) + len(a_cp) == len(b_cp)
            ):
                var a_cp_combined2 = List[TypeId](
                    capacity=len(a_cp_infer) + len(a_cp_auto) + len(a_cp)
                )
                for ii in range(len(a_cp_infer)):
                    a_cp_combined2.append(a_cp_infer[ii])
                for ii in range(len(a_cp_auto)):
                    a_cp_combined2.append(a_cp_auto[ii])
                for ii in range(len(a_cp)):
                    a_cp_combined2.append(a_cp[ii])
                a_cp = a_cp_combined2^

    if a_raises and b_raises:
        var a_err_sc = normalize_default_error_type(a_meta.error_type, dm, diag)
        var b_err_sc = normalize_default_error_type(b_meta.error_type, dm, diag)
        var a_err_r = pre_align_param(
            resolve_type_projection_sema(a_err_sc, solver, dm, diag, call_span),
            dm.arenas.types,
        )
        var b_err_r = pre_align_param(
            resolve_type_projection_sema(b_err_sc, solver, dm, diag, call_span),
            dm.arenas.types,
        )
        if (
            a_err_r.is_valid()
            and b_err_r.is_valid()
            and not dm.arenas.types.is_error_type(a_err_r)
            and not dm.arenas.types.is_error_type(b_err_r)
        ):
            var a_err_sym = (
                _is_symbolic_type_for_bound_cached(dm, a_err_r, solver)
                or is_symbolic_or_deferred_type(dm, a_err_r)
                or _type_has_unbound_index_or_placeholder(dm, a_err_r)
            )
            var b_err_sym = (
                _is_symbolic_type_for_bound_cached(dm, b_err_r, solver)
                or is_symbolic_or_deferred_type(dm, b_err_r)
                or _type_has_unbound_index_or_placeholder(dm, b_err_r)
            )
            if not a_err_sym and not b_err_sym:
                if not solver.unify(dm, a_err_r, b_err_r):
                    return False
            elif bound_is_param and (a_err_sym != b_err_sym):
                return False
    var a_async = a_meta.is_async or solver.m4.async_side_table.is_type_async(
        pre_align_param(act_fn_tid, dm.arenas.types)
    )
    var b_async = b_meta.is_async or solver.m4.async_side_table.is_type_async(
        pre_align_param(bound_t, dm.arenas.types)
    )
    if a_async != b_async:
        return False

    # T4B-R2 #5a/5b: comptime parameter count & contravariant bound check
    if bound_is_param:
        var a_has_implicit_bare_gen_cp = False
        if not a_cp_var and not b_cp_var and len(a_cp) == 0 and len(b_cp) > 0:
            var aa_chk_v = dm.arenas.types.fn_param_slice_view(af[1])
            for aci in range(len(aa_chk_v)):
                var act_chk = pre_align_param(
                    aa_chk_v[aci].type_id, dm.arenas.types
                )
                if act_chk.is_valid() and Int(act_chk.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(ac_in, _, _) = dm.arenas.types.get(
                        act_chk
                    ).kind:
                        act_chk = pre_align_param(ac_in, dm.arenas.types)
                if act_chk.is_valid() and Int(act_chk.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(act_chk).kind:
                        case .simd_type(sdt_c, ssz_c):
                            if (
                                not sdt_c.is_valid()
                                or not ssz_c.is_valid()
                                or _pe_is_ellipsis_val(dm, sdt_c)
                                or _pe_is_ellipsis_val(dm, ssz_c)
                            ):
                                a_has_implicit_bare_gen_cp = True
                                break
                        case .struct_type(bg_sd_r, bg_psp):
                            if bg_psp.is_empty():
                                var bg_sd = unwrap_import_decl_fast(dm, bg_sd_r)
                                if (
                                    dm.arenas.decls.is_valid_id(bg_sd)
                                    and dm.arenas.decls.has_signature(bg_sd)
                                    and not dm.arenas.decls.get_param_specs(
                                        bg_sd
                                    ).is_empty()
                                ):
                                    a_has_implicit_bare_gen_cp = True
                                    break
                        case _:
                            pass
        if (
            not a_cp_var
            and not b_cp_var
            and not a_has_implicit_bare_gen_cp
            and len(a_cp) != len(b_cp)
        ):
            return False
        var n_cp = min(len(a_cp), len(b_cp))
        for cpi in range(n_cp):
            var a_ct = pre_align_param(
                resolve_type_projection_sema(
                    a_cp[cpi], solver, dm, diag, call_span
                ),
                dm.arenas.types,
            )
            var b_ct = pre_align_param(
                resolve_type_projection_sema(
                    b_cp[cpi], solver, dm, diag, call_span
                ),
                dm.arenas.types,
            )
            if (
                not a_ct.is_valid()
                or not b_ct.is_valid()
                or dm.arenas.types.is_error_type(a_ct)
                or dm.arenas.types.is_error_type(b_ct)
            ):
                continue
            var a_is_tt = _is_type_or_trait_bound_for_fn_cp(dm, a_ct)
            var b_is_tt = _is_type_or_trait_bound_for_fn_cp(dm, b_ct)
            if a_is_tt != b_is_tt:
                return False
            if a_is_tt and b_is_tt:
                if not _is_anytype_bound_for_fn_cp(dm, a_ct):
                    if _is_anytype_bound_for_fn_cp(dm, b_ct):
                        return False
                    var tc_v = check_trait_conformance_sema(
                        dm, diag, solver.eval_ctx, b_ct, a_ct, call_span
                    ).verdict
                    if tc_v == TriBool.no:
                        return False
            else:
                var a_cs = (
                    _is_symbolic_type_for_bound_cached(dm, a_ct, solver)
                    or is_symbolic_or_deferred_type(dm, a_ct)
                    or _type_has_unbound_index_or_placeholder(dm, a_ct)
                )
                var b_cs = (
                    _is_symbolic_type_for_bound_cached(dm, b_ct, solver)
                    or is_symbolic_or_deferred_type(dm, b_ct)
                    or _type_has_unbound_index_or_placeholder(dm, b_ct)
                )
                if not a_cs and not b_cs and not solver.unify(dm, a_ct, b_ct):
                    # `Int` / `mlir_index_type` and `SIMDLength` are implicitly
                    # interchangeable comptime width parameter types in Mojo 1.3.
                    var int_like_compat = False
                    var a_is_int_ct = False
                    var b_is_simd_len = False
                    if case .struct_type(a_sd_c, _) = dm.arenas.types.get(
                        a_ct
                    ).kind:
                        var a_sdu = unwrap_import_decl_fast(dm, a_sd_c)
                        a_is_int_ct = (
                            dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                a_sdu,
                                dm.arenas.decls,
                                dm.arenas.interner,
                                StdSymbolKind.int_type,
                            )
                            or dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                a_sdu,
                                dm.arenas.decls,
                                dm.arenas.interner,
                                StdSymbolKind.simd_length,
                            )
                        )
                    elif case .mlir_index_type() = dm.arenas.types.get(
                        a_ct
                    ).kind:
                        a_is_int_ct = True
                    if a_is_int_ct:
                        if case .struct_type(b_sd_c, _) = dm.arenas.types.get(
                            b_ct
                        ).kind:
                            var b_sdu = unwrap_import_decl_fast(dm, b_sd_c)
                            b_is_simd_len = dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                b_sdu,
                                dm.arenas.decls,
                                dm.arenas.interner,
                                StdSymbolKind.simd_length,
                            ) or dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                b_sdu,
                                dm.arenas.decls,
                                dm.arenas.interner,
                                StdSymbolKind.int_type,
                            )
                        elif case .mlir_index_type() = dm.arenas.types.get(
                            b_ct
                        ).kind:
                            b_is_simd_len = True
                    if a_is_int_ct and b_is_simd_len:
                        int_like_compat = True
                    if not int_like_compat:
                        return False

    var aa_v = dm.arenas.types.fn_param_slice_view(af[1])
    var ba_v = dm.arenas.types.fn_param_slice_view(bf[1])
    var err_s = dm.arenas.interner.intern("__error__")
    var res_s = dm.arenas.interner.intern("__result__")
    var a_has_var = False
    var b_has_var = False
    var a_fixed_n = 0
    var b_fixed_n = 0
    var a_eff = List[TypeId]()
    var b_eff = List[TypeId]()
    var a_convs = List[ArgConvention]()
    var b_convs = List[ArgConvention]()
    var a_pass = List[PassingKind]()
    var b_pass = List[PassingKind]()
    var a_names = List[UInt32]()
    var b_names = List[UInt32]()
    var a_out_ret = TypeId.INVALID
    var b_out_ret = TypeId.INVALID
    for ai in range(len(aa_v)):
        if aa_v[ai].name_sym == err_s:
            continue
        if (
            aa_v[ai].name_sym == res_s
            or aa_v[ai].convention == ArgConvention.out
        ):
            if not a_out_ret.is_valid():
                a_out_ret = aa_v[ai].type_id
            continue
        if (
            aa_v[ai].passing == PassingKind.variadic_vals
            or aa_v[ai].passing == PassingKind.variadic_types
        ):
            a_has_var = True
            continue
        a_eff.append(aa_v[ai].type_id)
        a_convs.append(aa_v[ai].convention)
        a_pass.append(aa_v[ai].passing)
        a_names.append(aa_v[ai].name_sym)
        if not a_has_var:
            a_fixed_n += 1
    for bi in range(len(ba_v)):
        if ba_v[bi].name_sym == err_s:
            continue
        if (
            ba_v[bi].name_sym == res_s
            or ba_v[bi].convention == ArgConvention.out
        ):
            if not b_out_ret.is_valid():
                b_out_ret = ba_v[bi].type_id
            continue
        if (
            ba_v[bi].passing == PassingKind.variadic_vals
            or ba_v[bi].passing == PassingKind.variadic_types
        ):
            b_has_var = True
            continue
        b_eff.append(ba_v[bi].type_id)
        b_convs.append(ba_v[bi].convention)
        b_pass.append(ba_v[bi].passing)
        b_names.append(ba_v[bi].name_sym)
        if not b_has_var:
            b_fixed_n += 1

    var n_chk: Int
    if not a_has_var and not b_has_var:
        if len(a_eff) != len(b_eff):
            return False
        n_chk = len(a_eff)
    else:
        if a_has_var and not b_has_var and a_fixed_n > len(b_eff):
            return False
        if b_has_var and not a_has_var and b_fixed_n > len(a_eff):
            return False
        n_chk = min(a_fixed_n, b_fixed_n)

    for i in range(n_chk):
        var a_kw = a_pass[i] == PassingKind.kw_only
        var b_kw = b_pass[i] == PassingKind.kw_only
        if a_kw != b_kw:
            return False
        if (
            a_kw
            and b_kw
            and a_names[i] != 0
            and b_names[i] != 0
            and a_names[i] != b_names[i]
        ):
            return False

    if n_chk > 0:
        var a_eff_chk = List[TypeId](capacity=n_chk)
        var b_eff_chk = List[TypeId](capacity=n_chk)
        var a_convs_chk = List[ArgConvention](capacity=n_chk)
        var b_convs_chk = List[ArgConvention](capacity=n_chk)
        for i in range(n_chk):
            a_eff_chk.append(
                resolve_type_projection_sema(
                    a_eff[i], solver, dm, diag, call_span
                )
            )
            b_eff_chk.append(
                resolve_type_projection_sema(
                    b_eff[i], solver, dm, diag, call_span
                )
            )
            a_convs_chk.append(a_convs[i])
            b_convs_chk.append(b_convs[i])
        if not _fn_convs_compatible_for_struct_compat(
            dm,
            a_eff_chk,
            b_eff_chk,
            a_convs_chk,
            b_convs_chk,
            allow_conv_widen=True,
        ):
            return False
        for i in range(n_chk):
            var at_i = pre_align_param(a_eff_chk[i], dm.arenas.types)
            var bt_i = pre_align_param(b_eff_chk[i], dm.arenas.types)
            if at_i.is_valid() and Int(at_i.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(ai_in, _, _) = dm.arenas.types.get(at_i).kind:
                    at_i = pre_align_param(ai_in, dm.arenas.types)
            if bt_i.is_valid() and Int(bt_i.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(bi_in, _, _) = dm.arenas.types.get(bt_i).kind:
                    bt_i = pre_align_param(bi_in, dm.arenas.types)
            if (
                not at_i.is_valid()
                or not bt_i.is_valid()
                or dm.arenas.types.is_error_type(at_i)
                or dm.arenas.types.is_error_type(bt_i)
            ):
                continue
            var a_sym_i = (
                _is_symbolic_type_for_bound_cached(dm, at_i, solver)
                or is_symbolic_or_deferred_type(dm, at_i)
                or _type_has_unbound_index_or_placeholder(dm, at_i)
            )
            var a_bare_gen_i = False
            if not a_sym_i:
                if case .struct_type(as_d_r, as_psp) = dm.arenas.types.get(
                    at_i
                ).kind:
                    if as_psp.is_empty():
                        var as_du = unwrap_import_decl_fast(dm, as_d_r)
                        if (
                            dm.arenas.decls.is_valid_id(as_du)
                            and dm.arenas.decls.has_signature(as_du)
                            and not dm.arenas.decls.get_param_specs(
                                as_du
                            ).is_empty()
                        ):
                            a_bare_gen_i = True
                elif case .simd_type(as_dt_pe, as_sz_pe) = dm.arenas.types.get(
                    at_i
                ).kind:
                    if (
                        not as_dt_pe.is_valid()
                        or not as_sz_pe.is_valid()
                        or _pe_is_ellipsis_val(dm, as_dt_pe)
                        or _pe_is_ellipsis_val(dm, as_sz_pe)
                    ):
                        a_bare_gen_i = True
            var b_sym_i = (
                _is_symbolic_type_for_bound_cached(dm, bt_i, solver)
                or is_symbolic_or_deferred_type(dm, bt_i)
                or _type_has_unbound_index_or_placeholder(dm, bt_i)
            )
            var b_bare_gen_i = False
            if not b_sym_i:
                if case .struct_type(bs_d_r, bs_psp) = dm.arenas.types.get(
                    bt_i
                ).kind:
                    if bs_psp.is_empty():
                        var bs_du = unwrap_import_decl_fast(dm, bs_d_r)
                        if (
                            dm.arenas.decls.is_valid_id(bs_du)
                            and dm.arenas.decls.has_signature(bs_du)
                            and not dm.arenas.decls.get_param_specs(
                                bs_du
                            ).is_empty()
                        ):
                            b_bare_gen_i = True
            if a_bare_gen_i or b_bare_gen_i:
                continue
            if a_sym_i or b_sym_i:
                if bound_is_param and (a_sym_i != b_sym_i):
                    return False
                continue
            if solver.unify(dm, at_i, bt_i):
                continue
            if is_std_none_or_none_struct_type(
                dm, at_i
            ) and is_std_none_or_none_struct_type(dm, bt_i):
                continue
            if case .trait_type(_) = dm.arenas.types.get(at_i).kind:
                if (
                    check_trait_conformance_sema(
                        dm, diag, solver.eval_ctx, bt_i, at_i, call_span
                    ).verdict
                    == TriBool.yes
                ):
                    continue
            if _unpack_fn_or_generator_sig(
                dm.arenas.types, at_i
            ) and _unpack_fn_or_generator_sig(dm.arenas.types, bt_i):
                if fn_types_structurally_compatible(
                    at_i,
                    bt_i,
                    solver,
                    dm,
                    diag,
                    call_span,
                    allow_conv_widen=False,
                ):
                    continue
            return False
    var a_ret = resolve_type_projection_sema(af[2], solver, dm, diag, call_span)
    if a_out_ret.is_valid() and (
        not a_ret.is_valid() or is_std_none_or_none_struct_type(dm, a_ret)
    ):
        a_ret = resolve_type_projection_sema(
            a_out_ret, solver, dm, diag, call_span
        )
    var b_ret = resolve_type_projection_sema(bf[2], solver, dm, diag, call_span)
    if b_out_ret.is_valid() and (
        not b_ret.is_valid() or is_std_none_or_none_struct_type(dm, b_ret)
    ):
        b_ret = resolve_type_projection_sema(
            b_out_ret, solver, dm, diag, call_span
        )
    var ar_c = pre_align_param(a_ret, dm.arenas.types)
    var br_c = pre_align_param(b_ret, dm.arenas.types)
    if ar_c.is_valid() and Int(ar_c.raw) < Int(dm.arenas.types.count()):
        if case .ref_type(ar_in, _, _) = dm.arenas.types.get(ar_c).kind:
            ar_c = pre_align_param(ar_in, dm.arenas.types)
    if br_c.is_valid() and Int(br_c.raw) < Int(dm.arenas.types.count()):
        if case .ref_type(br_in, _, _) = dm.arenas.types.get(br_c).kind:
            br_c = pre_align_param(br_in, dm.arenas.types)
    if (
        ar_c.is_valid()
        and br_c.is_valid()
        and not dm.arenas.types.is_error_type(ar_c)
        and not dm.arenas.types.is_error_type(br_c)
    ):
        var ar_sym = (
            _is_symbolic_type_for_bound_cached(dm, ar_c, solver)
            or is_symbolic_or_deferred_type(dm, ar_c)
            or _type_has_unbound_index_or_placeholder(dm, ar_c)
        )
        var ar_bare_gen = False
        if not ar_sym:
            if case .struct_type(ar_d_r, ar_psp) = dm.arenas.types.get(
                ar_c
            ).kind:
                if ar_psp.is_empty():
                    var ar_du = unwrap_import_decl_fast(dm, ar_d_r)
                    if (
                        dm.arenas.decls.is_valid_id(ar_du)
                        and dm.arenas.decls.has_signature(ar_du)
                        and not dm.arenas.decls.get_param_specs(
                            ar_du
                        ).is_empty()
                    ):
                        ar_bare_gen = True
        var br_sym = (
            _is_symbolic_type_for_bound_cached(dm, br_c, solver)
            or is_symbolic_or_deferred_type(dm, br_c)
            or _type_has_unbound_index_or_placeholder(dm, br_c)
        )
        var br_bare_gen = False
        if not br_sym:
            if case .struct_type(br_d_r, br_psp) = dm.arenas.types.get(
                br_c
            ).kind:
                if br_psp.is_empty():
                    var br_du = unwrap_import_decl_fast(dm, br_d_r)
                    if (
                        dm.arenas.decls.is_valid_id(br_du)
                        and dm.arenas.decls.has_signature(br_du)
                        and not dm.arenas.decls.get_param_specs(
                            br_du
                        ).is_empty()
                    ):
                        br_bare_gen = True
        if ar_bare_gen or br_bare_gen:
            return True
        if ar_sym or br_sym:
            if bound_is_param and (ar_sym != br_sym):
                return False
            return True
        if solver.unify(dm, ar_c, br_c):
            return True
        if is_std_none_or_none_struct_type(
            dm, ar_c
        ) and is_std_none_or_none_struct_type(dm, br_c):
            return True
        if _unpack_fn_or_generator_sig(
            dm.arenas.types, ar_c
        ) and _unpack_fn_or_generator_sig(dm.arenas.types, br_c):
            return fn_types_structurally_compatible(
                ar_c, br_c, solver, dm, diag, call_span, allow_conv_widen=False
            )
        return False
    return True


def _check_fn_type_value_param_bound(
    param_name_sym: UInt32,
    bound_t: TypeId,
    resolved_pe: ParamExprId,
    explicit_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[Bool, String, CandidateFailKind]:
    """Checks a function-typed value parameter (`F: def(i) thin -> o`) after
    prior dependent parameters (`i`, `o`) have been substituted into `bound_t`.
    """
    var b_opt = _unpack_fn_or_generator_sig(dm.arenas.types, bound_t)
    if not b_opt:
        return (True, String(""), CandidateFailKind.other)
    var bound_is_parametric = not b_opt.value()[0].is_empty()
    if not bound_is_parametric and _type_has_unbound_index_or_placeholder(
        dm, bound_t
    ):
        return (True, String(""), CandidateFailKind.other)

    var unw_pe = _unwrap_pe_for_bound(dm, resolved_pe)
    if _pe_is_ellipsis_val(dm, unw_pe):
        return (True, String(""), CandidateFailKind.other)

    var p_lbl = String(
        "parameter '", dm.arenas.interner.resolve_ref(param_name_sym), "'"
    ) if param_name_sym != 0 else String("parameter")

    var act_fn_tid = TypeId.INVALID
    var cand_fns = List[DeclId]()
    var cand_pspan = SliceSpan.EMPTY
    if unw_pe.is_valid() and Int(unw_pe.raw) < len(dm.arenas.param_exprs.nodes):
        match dm.arenas.param_exprs.nodes[Int(unw_pe.raw)]:
            case .value(.generator_val(gd_raw, g_psp)):
                var gd = unwrap_import_decl_fast(dm, gd_raw)
                cand_pspan = g_psp
                if dm.arenas.decls.is_valid_id(gd):
                    var ge = dm.arenas.decls.get_entry(gd).copy()
                    if ge.kind == DeclKind.fn_decl:
                        cand_fns.append(gd)
                        var eff_is_unsub = g_psp.is_empty()
                        if not eff_is_unsub:
                            var g_snap_b = dm.arenas.param_exprs._snapshot_args(
                                g_psp
                            )
                            if (
                                len(g_snap_b) == 1
                                and _extract_leading_outer_struct_gen_info(
                                    dm, diag, gd, g_snap_b, call_span
                                )[0]
                            ):
                                eff_is_unsub = True
                        if eff_is_unsub and ge.scope.is_valid():
                            var sibs = dm.arenas.scopes.lookup_local(
                                ge.scope, ge.name_sym
                            )
                            for si in range(len(sibs)):
                                var sd_i = unwrap_import_decl_fast(dm, sibs[si])
                                if (
                                    sd_i != gd
                                    and dm.arenas.decls.is_valid_id(sd_i)
                                    and dm.arenas.decls.get_entry(sd_i).kind
                                    == DeclKind.fn_decl
                                ):
                                    cand_fns.append(sd_i)
                    elif (
                        ge.kind == DeclKind.struct_decl
                        or ge.kind == DeclKind.enum_decl
                        or ge.kind == DeclKind.union_decl
                        or ge.kind == DeclKind.trait_decl
                    ):
                        return (
                            False,
                            String(
                                p_lbl,
                                " has '",
                                _format_fn_type_for_diag(dm, bound_t),
                                "' type, but received a type instead of a",
                                " function",
                            ),
                            CandidateFailKind.arg_type_mismatch,
                        )
            case .param_decl_ref(pdr_fn, ptid):
                act_fn_tid = ptid
                var pdr_fn_u = unwrap_import_decl_fast(dm, pdr_fn)
                if (
                    not _unpack_fn_or_generator_sig(
                        dm.arenas.types, act_fn_tid
                    ).__bool__()
                    and dm.arenas.decls.is_valid_id(pdr_fn_u)
                    and dm.arenas.decls.get_entry(pdr_fn_u).kind
                    == DeclKind.param_decl
                    and dm.arenas.decls.has_signature(pdr_fn_u)
                ):
                    var pdr_sig_t = pre_align_param(
                        dm.arenas.decls.get_signature(pdr_fn_u).type_id,
                        dm.arenas.types,
                    )
                    if (
                        pdr_sig_t.is_valid()
                        and _unpack_fn_or_generator_sig(
                            dm.arenas.types, pdr_sig_t
                        ).__bool__()
                    ):
                        var pdr_par = dm.arenas.decls.get_entry(
                            pdr_fn_u
                        ).parent_decl
                        if dm.arenas.decls.is_valid_id(
                            pdr_par
                        ) and dm.arenas.decls.has_signature(pdr_par):
                            var ppv = dm.arenas.decls.decl_ids_view(
                                dm.arenas.decls.get_signature(
                                    pdr_par
                                ).param_decls
                            )
                            var pp_list = List[DeclId](capacity=len(ppv))
                            for ppi in range(len(ppv)):
                                pp_list.append(ppv[ppi])
                            if len(pp_list) > 0:
                                var idx_hook_p = IndexToDeclHook(
                                    ImmSpan(pp_list),
                                    target_depth=0,
                                    track_depth=True,
                                    unwrap_upcast_downcast=False,
                                )
                                pdr_sig_t = run_ir_transform_type(
                                    pdr_sig_t,
                                    dm.arenas.types,
                                    dm.arenas.param_exprs,
                                    dm.arenas.origins,
                                    dm.arenas.traits,
                                    dm.arenas.constraints,
                                    idx_hook_p,
                                )
                        act_fn_tid = pdr_sig_t
            case .param_index_ref(_, _, ptid):
                act_fn_tid = ptid
            case .value(.type_val(tv_fn)) | .type_param(tv_fn, _):
                var tvc_fn = pre_align_param(tv_fn, dm.arenas.types)
                var is_fn_tv = False
                if tvc_fn.is_valid() and Int(tvc_fn.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(tvc_fn).kind:
                        case .fn_type(_, _, _, _) | .generator_type(_, _, _):
                            is_fn_tv = True
                            act_fn_tid = tvc_fn
                        case .some_trait(_) | .trait_type(_):
                            if case .some(ct_fn_s) = (
                                _unwrap_closure_trait_fn_type(dm, tvc_fn)
                            ):
                                is_fn_tv = True
                                act_fn_tid = ct_fn_s
                        case .param_decl_type(pdt_fn):
                            var pdt_u = unwrap_import_decl_fast(dm, pdt_fn)
                            if dm.arenas.decls.is_valid_id(
                                pdt_u
                            ) and dm.arenas.decls.has_signature(pdt_u):
                                var pdt_st = pre_align_param(
                                    dm.arenas.decls.get_signature(
                                        pdt_u
                                    ).type_id,
                                    dm.arenas.types,
                                )
                                if case .some(ct_fn) = (
                                    _unwrap_closure_trait_fn_type(dm, pdt_st)
                                ):
                                    is_fn_tv = True
                                    act_fn_tid = ct_fn
                                elif pdt_st.is_valid() and Int(
                                    pdt_st.raw
                                ) < Int(dm.arenas.types.count()):
                                    if _unpack_fn_or_generator_sig(
                                        dm.arenas.types, pdt_st
                                    ):
                                        is_fn_tv = True
                                        act_fn_tid = pdt_st
                        case .struct_type(sd_fn_r, psp_fn_r):
                            var sd_fn_c = sd_fn_r
                            var psp_fn_c = psp_fn_r
                            # Mojo 1.3 callable-trait type bound (`F: def(E) -> Bool`):
                            # a struct conforming to a closure trait satisfies a non-thin
                            # fn-type parameter bound (e.g. `_ErrorEquals[E, origin](def(E) -> Bool)`).
                            var bound_is_thin = False
                            if case .some(bt_u) = _unpack_fn_or_generator_sig(
                                dm.arenas.types, bound_t
                            ):
                                bound_is_thin = _fn_metadata_or_default(
                                    dm.arenas.types, bt_u[3]
                                ).is_thin
                            if not bound_is_thin:
                                var sd_fn_u = _unwrap_import_decl_for_param_inf(
                                    dm, diag, solver, sd_fn_c, call_span
                                )
                                if dm.arenas.decls.is_valid_id(sd_fn_u):
                                    if not dm.arenas.decls.has_signature(
                                        sd_fn_u
                                    ) and not dm.active_decls.contains(sd_fn_u):
                                        try:
                                            _ = solver.materialize_decl_sig(
                                                dm, diag, sd_fn_u, call_span
                                            )
                                        except:
                                            pass
                                    if dm.arenas.decls.has_signature(sd_fn_u):
                                        var sd_sig = (
                                            dm.arenas.decls.get_signature(
                                                sd_fn_u
                                            ).copy()
                                        )
                                        var cspecs_v = dm.arenas.decls.conformance_specs_view(
                                            sd_sig.conformances
                                        )
                                        var c_trefs = List[TraitRefId](
                                            capacity=len(cspecs_v)
                                        )
                                        for csi in range(len(cspecs_v)):
                                            if not cspecs_v[csi].is_negated:
                                                c_trefs.append(
                                                    cspecs_v[csi].trait_ref
                                                )
                                        var sp_pds = (
                                            dm.arenas.decls.decl_ids_view(
                                                sd_sig.param_decls
                                            )
                                        )
                                        var p_map = Dict[DeclId, ParamExprId]()
                                        if not psp_fn_c.is_empty():
                                            var p_vals = dm.arenas.types.param_slice_view(
                                                psp_fn_c
                                            )
                                            for pmi in range(
                                                min(len(sp_pds), len(p_vals))
                                            ):
                                                if (
                                                    sp_pds[pmi].is_valid()
                                                    and p_vals[pmi].is_valid()
                                                ):
                                                    p_map[sp_pds[pmi]] = p_vals[
                                                        pmi
                                                    ]
                                        for csi in range(len(c_trefs)):
                                            var ct_id = c_trefs[csi]
                                            if (
                                                ct_id.is_valid()
                                                and Int(ct_id.raw)
                                                < Int(dm.arenas.traits.count())
                                                and dm.arenas.traits.get(
                                                    ct_id
                                                ).is_closure_trait
                                            ):
                                                var ct_tid = (
                                                    dm.arenas.types.intern(
                                                        TypeKind.trait_type(
                                                            ct_id
                                                        )
                                                    )
                                                )
                                                if case .some(ct_fn_raw) = (
                                                    _unwrap_closure_trait_fn_type(
                                                        dm, ct_tid
                                                    )
                                                ):
                                                    var ct_fn_sub = ct_fn_raw
                                                    if len(p_map) > 0:
                                                        ct_fn_sub = subst_decl_refs_in_type(
                                                            ct_fn_sub,
                                                            p_map,
                                                            dm.arenas.types,
                                                            dm.arenas.param_exprs,
                                                            dm.arenas.origins,
                                                            dm.arenas.traits,
                                                            dm.arenas.constraints,
                                                        )
                                                    is_fn_tv = True
                                                    act_fn_tid = ct_fn_sub
                                                    break
                        case _:
                            pass
                if not is_fn_tv:
                    return (
                        False,
                        String(
                            p_lbl,
                            " has '",
                            _format_fn_type_for_diag(dm, bound_t),
                            "' type, but received a type instead of a function",
                        ),
                        CandidateFailKind.arg_type_mismatch,
                    )
            case _:
                if _is_non_type_concrete_pval_pe(dm, unw_pe):
                    var act_vt = _infer_concrete_val_type_from_pe(dm, unw_pe)
                    var act_nm = _format_type_for_diag_rich(
                        dm, act_vt
                    ) if act_vt.is_valid() else String("<value>")
                    return (
                        False,
                        String(
                            p_lbl,
                            " has '",
                            _format_fn_type_for_diag(dm, bound_t),
                            "' type, but value has type '",
                            act_nm,
                            "'",
                        ),
                        CandidateFailKind.arg_type_mismatch,
                    )

    if len(cand_fns) > 0:
        var first_bad_tid = TypeId.INVALID
        for ci in range(len(cand_fns)):
            var cfd = cand_fns[ci]
            if not dm.arenas.decls.has_signature(
                cfd
            ) and not dm.active_decls.contains(cfd):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, cfd, call_span)
                except:
                    pass
            var cft = _specialize_gen_fn_sig_type(
                cfd, cand_pspan, dm, diag, call_span
            )
            if not cft.is_valid():
                return (True, String(""), CandidateFailKind.other)
            var cf_opt = _unpack_fn_or_generator_sig(dm.arenas.types, cft)
            if not cf_opt:
                return (True, String(""), CandidateFailKind.other)
            if not cf_opt.value()[0].is_empty() or bound_is_parametric:
                if _parametric_fn_types_compat_for_bound(
                    cft, bound_t, solver, dm, diag, call_span
                ):
                    return (True, String(""), CandidateFailKind.other)
                if not first_bad_tid.is_valid():
                    first_bad_tid = cft
                continue
            if _type_has_unbound_index_or_placeholder(dm, cft):
                return (True, String(""), CandidateFailKind.other)
            if fn_types_structurally_compatible(
                cft, bound_t, solver, dm, diag, call_span, allow_conv_widen=True
            ):
                return (True, String(""), CandidateFailKind.other)
            if not first_bad_tid.is_valid():
                first_bad_tid = cft
        if first_bad_tid.is_valid():
            return (
                False,
                String(
                    p_lbl,
                    " has '",
                    _format_fn_type_for_diag(dm, bound_t),
                    "' type, but value has type '",
                    _format_fn_type_for_diag(dm, first_bad_tid),
                    "'",
                ),
                CandidateFailKind.arg_type_mismatch,
            )
        return (True, String(""), CandidateFailKind.other)

    if not act_fn_tid.is_valid() and explicit_tid.is_valid():
        var ec = pre_align_param(explicit_tid, dm.arenas.types)
        if ec.is_valid() and Int(ec.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(ec).kind:
                case .meta_type(m_in):
                    var mc_in = pre_align_param(m_in, dm.arenas.types)
                    var meta_is_fn_pdt = False
                    if mc_in.is_valid() and Int(mc_in.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .param_decl_type(pdt_m) = dm.arenas.types.get(
                            mc_in
                        ).kind:
                            var pdt_mu = unwrap_import_decl_fast(dm, pdt_m)
                            if dm.arenas.decls.is_valid_id(
                                pdt_mu
                            ) and dm.arenas.decls.has_signature(pdt_mu):
                                var pdt_ms = pre_align_param(
                                    dm.arenas.decls.get_signature(
                                        pdt_mu
                                    ).type_id,
                                    dm.arenas.types,
                                )
                                if case .some(ct_fn_m) = (
                                    _unwrap_closure_trait_fn_type(dm, pdt_ms)
                                ):
                                    meta_is_fn_pdt = True
                                    act_fn_tid = ct_fn_m
                                elif pdt_ms.is_valid() and Int(
                                    pdt_ms.raw
                                ) < Int(dm.arenas.types.count()):
                                    if _unpack_fn_or_generator_sig(
                                        dm.arenas.types, pdt_ms
                                    ):
                                        meta_is_fn_pdt = True
                                        act_fn_tid = pdt_ms
                    if not meta_is_fn_pdt:
                        return (
                            False,
                            String(
                                p_lbl,
                                " has '",
                                _format_fn_type_for_diag(dm, bound_t),
                                (
                                    "' type, but received a type instead of a"
                                    " function"
                                ),
                            ),
                            CandidateFailKind.arg_type_mismatch,
                        )
                case .fn_type(_, _, _, _) | .generator_type(_, _, _):
                    act_fn_tid = ec
                case _:
                    if not _is_symbolic_type_for_bound_cached(
                        dm, ec, solver
                    ) and not _is_value_param_check_exempt_type(dm, ec):
                        return (
                            False,
                            String(
                                p_lbl,
                                " has '",
                                _format_fn_type_for_diag(dm, bound_t),
                                "' type, but value has type '",
                                _format_type_for_diag_rich(dm, ec),
                                "'",
                            ),
                            CandidateFailKind.arg_type_mismatch,
                        )
    if act_fn_tid.is_valid():
        var af_opt = _unpack_fn_or_generator_sig(dm.arenas.types, act_fn_tid)
        if not af_opt:
            var af_c = pre_align_param(
                unwrap_struct_generator_type(dm, act_fn_tid), dm.arenas.types
            )
            if (
                af_c.is_valid()
                and Int(af_c.raw) < Int(dm.arenas.types.count())
                and not _unwrap_closure_trait_fn_type(dm, af_c)
                and not _is_value_param_check_exempt_type(dm, af_c)
            ):
                match dm.arenas.types.get(af_c).kind:
                    case (
                        .struct_type(_, _)
                        | .simd_type(_, _)
                        | .dtype_type()
                        | .mlir_int_type(_, _)
                        | .mlir_index_type()
                        | .string_type()
                    ):
                        return (
                            False,
                            String(
                                p_lbl,
                                " has '",
                                _format_fn_type_for_diag(dm, bound_t),
                                "' type, but value has type '",
                                _format_type_for_diag_rich(dm, af_c),
                                "'",
                            ),
                            CandidateFailKind.arg_type_mismatch,
                        )
                    case _:
                        pass
            return (True, String(""), CandidateFailKind.other)
        if not af_opt.value()[0].is_empty() or bound_is_parametric:
            if _parametric_fn_types_compat_for_bound(
                act_fn_tid, bound_t, solver, dm, diag, call_span
            ):
                return (True, String(""), CandidateFailKind.other)
            return (
                False,
                String(
                    p_lbl,
                    " has '",
                    _format_fn_type_for_diag(dm, bound_t),
                    "' type, but value has type '",
                    _format_fn_type_for_diag(dm, act_fn_tid),
                    "'",
                ),
                CandidateFailKind.arg_type_mismatch,
            )
        var bound_has_unbound_infer_only = False
        if case .some(b_unp_io) = _unpack_fn_or_generator_sig(
            dm.arenas.types, bound_t
        ):
            var io_work_t = List[TypeId]()
            if b_unp_io[2].is_valid():
                io_work_t.append(b_unp_io[2])
            var b_aps_io = dm.arenas.types.fn_param_slice_view(b_unp_io[1])
            for bio_i in range(len(b_aps_io)):
                if b_aps_io[bio_i].type_id.is_valid():
                    io_work_t.append(b_aps_io[bio_i].type_id)
            var io_steps = 0
            while len(io_work_t) > 0 and io_steps < 64:
                io_steps += 1
                var it_io = pre_align_param(io_work_t.pop(), dm.arenas.types)
                if not it_io.is_valid() or Int(it_io.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                match dm.arenas.types.get(it_io).kind:
                    case .param_index_type(_, _):
                        bound_has_unbound_infer_only = True
                        break
                    case .param_decl_type(io_pd):
                        var io_pdu = unwrap_import_decl_fast(dm, io_pd)
                        if (
                            dm.arenas.decls.is_valid_id(io_pdu)
                            and dm.arenas.decls.get_entry(io_pdu).kind
                            == DeclKind.param_decl
                        ):
                            var io_par = dm.arenas.decls.get_entry(
                                io_pdu
                            ).parent_decl
                            if dm.arenas.decls.is_valid_id(
                                io_par
                            ) and dm.arenas.decls.has_signature(io_par):
                                var io_pspecs = (
                                    dm.arenas.types.fn_param_slice_view(
                                        dm.arenas.decls.get_param_specs(io_par)
                                    )
                                )
                                var io_pds = dm.arenas.decls.decl_ids_view(
                                    dm.arenas.decls.get_signature(
                                        io_par
                                    ).param_decls
                                )
                                for ipi in range(
                                    min(len(io_pds), len(io_pspecs))
                                ):
                                    if (
                                        io_pds[ipi] == io_pdu
                                        and io_pspecs[ipi].passing
                                        == PassingKind.infer_only
                                    ):
                                        bound_has_unbound_infer_only = True
                                        break
                                if bound_has_unbound_infer_only:
                                    break
                    case .param_list_type(io_in) | .ref_type(
                        io_in, _, _
                    ) | .meta_type(io_in) | .pointer_type(io_in, _, _):
                        io_work_t.append(io_in)
                    case _:
                        pass
        if (
            _type_has_unbound_index_or_placeholder(dm, act_fn_tid)
            or bound_has_unbound_infer_only
        ):
            var b_unp_ar = _unpack_fn_or_generator_sig(dm.arenas.types, bound_t)
            if b_unp_ar:
                if bound_has_unbound_infer_only:
                    var a_meta_io = _fn_metadata_or_default(
                        dm.arenas.types, af_opt.value()[3]
                    )
                    var b_meta_io = _fn_metadata_or_default(
                        dm.arenas.types, b_unp_ar.value()[3]
                    )
                    if b_meta_io.is_thin and not a_meta_io.is_thin:
                        return (
                            False,
                            String(
                                p_lbl,
                                " has '",
                                _format_fn_type_for_diag(dm, bound_t),
                                "' type, but value has type '",
                                _format_fn_type_for_diag(dm, act_fn_tid),
                                "'",
                            ),
                            CandidateFailKind.arg_type_mismatch,
                        )
                    if a_meta_io.is_raising and not b_meta_io.is_raising:
                        return (
                            False,
                            String(
                                p_lbl,
                                " has '",
                                _format_fn_type_for_diag(dm, bound_t),
                                "' type, but value has type '",
                                _format_fn_type_for_diag(dm, act_fn_tid),
                                "'",
                            ),
                            CandidateFailKind.arg_type_mismatch,
                        )
                var a_ar_s = _snapshot_fn_params(
                    dm.arenas.types, af_opt.value()[1]
                )
                var b_ar_s = _snapshot_fn_params(
                    dm.arenas.types, b_unp_ar.value()[1]
                )
                var err_s_ar = dm.arenas.interner.lookup("__error__").or_else(0)
                var res_s_ar = dm.arenas.interner.lookup("__result__").or_else(
                    0
                )
                var a_n_ar = 0
                var a_var_ar = False
                for ai_ar in range(len(a_ar_s)):
                    if (
                        a_ar_s[ai_ar].convention == ArgConvention.out
                        or (
                            err_s_ar != 0 and a_ar_s[ai_ar].name_sym == err_s_ar
                        )
                        or (
                            res_s_ar != 0 and a_ar_s[ai_ar].name_sym == res_s_ar
                        )
                    ):
                        continue
                    if (
                        a_ar_s[ai_ar].passing == PassingKind.variadic_vals
                        or a_ar_s[ai_ar].passing == PassingKind.variadic_types
                    ):
                        a_var_ar = True
                        break
                    a_n_ar += 1
                var b_n_ar = 0
                var b_var_ar = False
                for bi_ar in range(len(b_ar_s)):
                    if (
                        b_ar_s[bi_ar].convention == ArgConvention.out
                        or (
                            err_s_ar != 0 and b_ar_s[bi_ar].name_sym == err_s_ar
                        )
                        or (
                            res_s_ar != 0 and b_ar_s[bi_ar].name_sym == res_s_ar
                        )
                    ):
                        continue
                    if (
                        b_ar_s[bi_ar].passing == PassingKind.variadic_vals
                        or b_ar_s[bi_ar].passing == PassingKind.variadic_types
                    ):
                        b_var_ar = True
                        break
                    b_n_ar += 1
                if not a_var_ar and not b_var_ar and a_n_ar != b_n_ar:
                    return (
                        False,
                        String(
                            p_lbl,
                            " has '",
                            _format_fn_type_for_diag(dm, bound_t),
                            "' type, but value has type '",
                            _format_fn_type_for_diag(dm, act_fn_tid),
                            "'",
                        ),
                        CandidateFailKind.arg_type_mismatch,
                    )
            return (True, String(""), CandidateFailKind.other)
        if not fn_types_structurally_compatible(
            act_fn_tid,
            bound_t,
            solver,
            dm,
            diag,
            call_span,
            allow_conv_widen=True,
        ):
            return (
                False,
                String(
                    p_lbl,
                    " has '",
                    _format_fn_type_for_diag(dm, bound_t),
                    "' type, but value has type '",
                    _format_fn_type_for_diag(dm, act_fn_tid),
                    "'",
                ),
                CandidateFailKind.arg_type_mismatch,
            )
    return (True, String(""), CandidateFailKind.other)


def _is_value_param_check_exempt_type(
    dm: DeclMaterializer, tid: TypeId
) -> Bool:
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return True
    match dm.arenas.types.get(ct).kind:
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_fast(dm, sd_raw)
            if not dm.arenas.decls.is_valid_id(sd):
                return True
            var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            return StdSymbols.is_origin_kind(
                sk
            ) or StdSymbols.is_variadic_list_kind(sk)
        case (
            .pop_int_literal_type()
            | .pop_float_literal_type()
            | .string_type()
            | .mlir_int_type(_, _)
            | .mlir_index_type()
            | .simd_type(_, _)
            | .tuple_type(_)
            | .dtype_type()
        ):
            return False
        case _:
            return True


def _unwrap_pe_for_bound(dm: DeclMaterializer, pe: ParamExprId) -> ParamExprId:
    var cur = pe
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return cur
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(inner, _) | .downcast(inner, _):
                cur = inner
            case .value(.symbolic_param_expr(inner)):
                cur = inner
            case _:
                return cur
    return cur


def _is_concrete_value_type_id(dm: DeclMaterializer, tid: TypeId) -> Bool:
    """Returns True iff `tid` is definitively a value type (not a meta/type/trait/TypeList).
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    var ct = pre_align_param(
        unwrap_struct_generator_type(dm, tid), dm.arenas.types
    )
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .simd_type(_, _)
            | .dtype_type()
            | .mlir_index_type()
            | .mlir_int_type(_, _)
            | .tuple_type(_)
            | .string_type()
            | .pointer_type(_, _, _)
            | .pop_array_type(_, _)
        ):
            return True
        case .struct_type(sd_r, _):
            var sd = unwrap_import_decl_fast(dm, sd_r)
            if dm.arenas.decls.is_valid_id(sd):
                if (
                    dm.is_std_package_decl(sd)
                    and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                        sd,
                        dm.arenas.decls,
                        dm.arenas.interner,
                        StdSymbolKind.type_list,
                    )
                ) or StdSymbols.is_variadic_list_kind(
                    StdSymbols.classify_sym(
                        dm.arenas.decls.get_entry(sd).name_sym,
                        dm.arenas.interner,
                    )[0]
                ):
                    return False
            return True
        case _:
            return False


def _is_value_typed_member_decl(dm: DeclMaterializer, md: DeclId) -> Bool:
    """Returns True iff `md` is a value-typed member (`param_decl` or explicitly
    value-annotated `alias_decl` like `comptime dtype: DType` / `rank: Int`),
    excluding unannotated type aliases like `comptime M = BoxWrap[...]`."""
    if not dm.arenas.decls.is_valid_id(md) or not dm.arenas.decls.has_signature(
        md
    ):
        return False
    var me_kind = dm.arenas.decls.get_entry(md).kind
    if me_kind == DeclKind.param_decl:
        return _is_concrete_value_type_id(
            dm, dm.arenas.decls.get_signature(md).type_id
        )
    if me_kind == DeclKind.alias_decl:
        var has_explicit_type_ann = False
        if case .some(aref) = dm.decl_ast_ref.find(md):
            var afid = aref[0]
            var asid = aref[1]
            if dm.files.has_file(afid):
                var aa = dm.files.entries[Int(afid.raw)].ast_idx
                if aa != 0xFFFF_FFFF and Int(aa) < len(dm.files.asts):
                    if case .comptime_decl(cdi) = (
                        dm.files.asts[Int(aa)].get_stmt(asid).kind
                    ):
                        has_explicit_type_ann = (
                            dm.files.asts[Int(aa)]
                            .get_comptime_decl(cdi)
                            .type_ann.is_valid()
                        )
        if not has_explicit_type_ann:
            return False
        return _is_concrete_value_type_id(
            dm, dm.arenas.decls.get_signature(md).type_id
        )
    return False


def _is_non_type_concrete_pval_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> Bool:
    var cur = _unwrap_pe_for_bound(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case (
            .value(.int_val(_, _))
            | .value(.bigint_val(_, _, _))
            | .value(.float_val(_, _))
            | .value(.bool_val(_))
            | .value(.string_val(_))
            | .value(.dtype_val(_))
            | .param_list_size(_)
        ):
            return True
        case .value(.struct_val(sv_tid, _)):
            var sv_c = pre_align_param(
                unwrap_struct_generator_type(dm, sv_tid), dm.arenas.types
            )
            if sv_c.is_valid() and Int(sv_c.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(sv_sd_r, _) = dm.arenas.types.get(
                    sv_c
                ).kind:
                    var sv_sd = unwrap_import_decl_fast(dm, sv_sd_r)
                    if dm.arenas.decls.is_valid_id(sv_sd) and (
                        (
                            dm.is_std_package_decl(sv_sd)
                            and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                sv_sd,
                                dm.arenas.decls,
                                dm.arenas.interner,
                                StdSymbolKind.type_list,
                            )
                        )
                        or StdSymbols.is_variadic_list_kind(
                            StdSymbols.classify_sym(
                                dm.arenas.decls.get_entry(sv_sd).name_sym,
                                dm.arenas.interner,
                            )[0]
                        )
                    ):
                        return False
            return True
        case .value(.type_val(tv)) | .type_param(tv, _) | .value(
            .singleton_val(tv)
        ):
            var tvc = pre_align_param(tv, dm.arenas.types)
            if tvc.is_valid() and Int(tvc.raw) < Int(dm.arenas.types.count()):
                if case .type_projection(_, md_r, _) = dm.arenas.types.get(
                    tvc
                ).kind:
                    var md = unwrap_import_decl_fast(dm, md_r)
                    return _is_value_typed_member_decl(dm, md)
            return False
        case (.param_op(_, _, res_tid) | .param_index_ref(_, _, res_tid)):
            return _is_concrete_value_type_id(dm, res_tid)
        case .struct_extract_named(se_b, se_msym, res_tid):
            var se_bu = _unwrap_pe_for_bound(dm, se_b)
            var se_bt = TypeId.INVALID
            var se_base_is_type = False
            if se_bu.is_valid() and Int(se_bu.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(se_bu.raw)]:
                    case .type_param(bt_s, _) | .value(
                        .type_val(bt_s)
                    ) | .value(.singleton_val(bt_s)):
                        se_bt = bt_s
                        se_base_is_type = True
                    case .param_decl_ref(pd_s, pt_s):
                        var pdu_s = unwrap_import_decl_fast(dm, pd_s)
                        var eff_pts = pt_s
                        if (
                            not eff_pts.is_valid()
                            and dm.arenas.decls.is_valid_id(pdu_s)
                            and dm.arenas.decls.has_signature(pdu_s)
                        ):
                            eff_pts = dm.arenas.decls.get_signature(
                                pdu_s
                            ).type_id
                        if not _is_concrete_value_type_id(dm, eff_pts):
                            se_bt = eff_pts
                            se_base_is_type = True
                    case .param_list_get(plg_base, _, plg_t):
                        se_bt = plg_t
                        se_base_is_type = True
                        var se_bt_is_untyped = not se_bt.is_valid()
                        if not se_bt_is_untyped:
                            var se_bt_chk = pre_align_param(
                                se_bt, dm.arenas.types
                            )
                            if se_bt_chk.is_valid() and Int(
                                se_bt_chk.raw
                            ) < Int(dm.arenas.types.count()):
                                if case .type_type() = dm.arenas.types.get(
                                    se_bt_chk
                                ).kind:
                                    se_bt_is_untyped = True
                        if se_bt_is_untyped:
                            var plgb_u = _unwrap_pe_for_bound(dm, plg_base)
                            if plgb_u.is_valid() and Int(plgb_u.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                var plgb_tid = TypeId.INVALID
                                match dm.arenas.param_exprs.nodes[
                                    Int(plgb_u.raw)
                                ]:
                                    case .value(.param_list_val(plv_et, _)):
                                        se_bt = plv_et
                                    case .param_decl_ref(plgb_pd, plgb_pt):
                                        plgb_tid = plgb_pt
                                        var plgb_pdu = unwrap_import_decl_fast(
                                            dm, plgb_pd
                                        )
                                        if (
                                            not plgb_tid.is_valid()
                                            and dm.arenas.decls.is_valid_id(
                                                plgb_pdu
                                            )
                                            and dm.arenas.decls.has_signature(
                                                plgb_pdu
                                            )
                                        ):
                                            plgb_tid = (
                                                dm.arenas.decls.get_signature(
                                                    plgb_pdu
                                                ).type_id
                                            )
                                    case .param_index_ref(_, _, plgb_pt):
                                        plgb_tid = plgb_pt
                                    case _:
                                        pass
                                if plgb_tid.is_valid():
                                    var plgb_tc = pre_align_param(
                                        plgb_tid, dm.arenas.types
                                    )
                                    if plgb_tc.is_valid() and Int(
                                        plgb_tc.raw
                                    ) < Int(dm.arenas.types.count()):
                                        match dm.arenas.types.get(plgb_tc).kind:
                                            case .param_list_type(pl_elt_v):
                                                se_bt = pl_elt_v
                                            case .struct_type(
                                                tl_sd_v, tl_psp_v
                                            ):
                                                var tl_sdu_v = (
                                                    unwrap_import_decl_fast(
                                                        dm, tl_sd_v
                                                    )
                                                )
                                                if (
                                                    dm.arenas.decls.is_valid_id(
                                                        tl_sdu_v
                                                    )
                                                    and dm.is_std_package_decl(
                                                        tl_sdu_v
                                                    )
                                                    and not tl_psp_v.is_empty()
                                                    and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                                        tl_sdu_v,
                                                        dm.arenas.decls,
                                                        dm.arenas.interner,
                                                        StdSymbolKind.type_list,
                                                    )
                                                ):
                                                    var tl_pv_v = dm.arenas.types.param_slice_view(
                                                        tl_psp_v
                                                    )
                                                    if len(tl_pv_v) > 0:
                                                        var tl_p0_v = _unwrap_pe_for_bound(
                                                            dm, tl_pv_v[0]
                                                        )
                                                        if tl_p0_v.is_valid() and Int(
                                                            tl_p0_v.raw
                                                        ) < len(
                                                            dm.arenas.param_exprs.nodes
                                                        ):
                                                            match dm.arenas.param_exprs.nodes[
                                                                Int(tl_p0_v.raw)
                                                            ]:
                                                                case .value(
                                                                    .type_val(
                                                                        tl_tr_v
                                                                    )
                                                                ) | .value(
                                                                    .singleton_val(
                                                                        tl_tr_v
                                                                    )
                                                                ) | .type_param(
                                                                    tl_tr_v, _
                                                                ):
                                                                    se_bt = (
                                                                        tl_tr_v
                                                                    )
                                                                case _:
                                                                    pass
                                            case _:
                                                pass
                    case _:
                        pass
            if se_base_is_type:
                var se_btc = pre_align_param(
                    unwrap_struct_generator_type(dm, se_bt), dm.arenas.types
                )
                if se_btc.is_valid() and Int(se_btc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .some_trait(se_st_in) = dm.arenas.types.get(
                        se_btc
                    ).kind:
                        se_btc = pre_align_param(se_st_in, dm.arenas.types)
                if se_btc.is_valid() and Int(se_btc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    var se_owners = List[DeclId]()
                    match dm.arenas.types.get(se_btc).kind:
                        case .struct_type(sd_s, _):
                            se_owners.append(unwrap_import_decl_fast(dm, sd_s))
                        case .trait_type(tr_s):
                            if dm.arenas.traits.is_valid_id(tr_s):
                                se_owners.append(
                                    unwrap_import_decl_fast(
                                        dm, dm.arenas.traits.get(tr_s).decl
                                    )
                                )
                        case .trait_intersection(trsp_s):
                            var trv_s = dm.arenas.types.trait_ref_slice_view(
                                trsp_s
                            )
                            for tri_s in range(len(trv_s)):
                                if dm.arenas.traits.is_valid_id(trv_s[tri_s]):
                                    se_owners.append(
                                        unwrap_import_decl_fast(
                                            dm,
                                            dm.arenas.traits.get(
                                                trv_s[tri_s]
                                            ).decl,
                                        )
                                    )
                        case _:
                            pass
                    var se_seen = Set[DeclId]()
                    var se_oi = 0
                    while se_oi < len(se_owners) and se_oi < 32:
                        var cur_od = se_owners[se_oi]
                        se_oi += 1
                        if (
                            not dm.arenas.decls.is_valid_id(cur_od)
                            or cur_od in se_seen
                        ):
                            continue
                        se_seen.add(cur_od)
                        if not dm.arenas.decls.has_signature(cur_od):
                            continue
                        var cur_osig = dm.arenas.decls.get_signature(
                            cur_od
                        ).copy()
                        if cur_osig.members_scope.is_valid():
                            var se_hits = dm.arenas.scopes.lookup_local(
                                cur_osig.members_scope, se_msym
                            )
                            if len(se_hits) > 0:
                                return _is_value_typed_member_decl(
                                    dm, unwrap_import_decl_fast(dm, se_hits[0])
                                )
                        var cur_confs = dm.arenas.decls.conformance_specs_view(
                            cur_osig.conformances
                        )
                        for cci in range(len(cur_confs)):
                            var ctr_c = cur_confs[cci].trait_ref
                            if dm.arenas.traits.is_valid_id(ctr_c):
                                se_owners.append(
                                    unwrap_import_decl_fast(
                                        dm, dm.arenas.traits.get(ctr_c).decl
                                    )
                                )
                return False
            return _is_concrete_value_type_id(dm, res_tid)
        case .apply(ap_c, _, res_tid):
            var ap_is_type_gen = False
            if ap_c.is_valid() and Int(ap_c.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(ap_c.raw)]:
                    case .param_decl_ref(ap_d, _):
                        var ap_du = unwrap_import_decl_fast(dm, ap_d)
                        if dm.arenas.decls.is_valid_id(ap_du):
                            var ap_k = dm.arenas.decls.get_entry(ap_du).kind
                            if (
                                ap_k == DeclKind.alias_decl
                                or ap_k == DeclKind.struct_decl
                                or ap_k == DeclKind.enum_decl
                                or ap_k == DeclKind.union_decl
                            ):
                                ap_is_type_gen = True
                            elif (
                                ap_k == DeclKind.fn_decl
                                and dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(ap_du).name_sym
                                )
                                == "__init__"
                            ):
                                ap_is_type_gen = True
                    case .struct_extract_named(_, _, _) | .type_param(
                        _, _
                    ) | .value(.type_val(_)):
                        ap_is_type_gen = True
                    case _:
                        pass
            if ap_is_type_gen:
                return False
            return _is_concrete_value_type_id(dm, res_tid)
        case .param_decl_ref(pd_r, ptid):
            var pd = unwrap_import_decl_fast(dm, pd_r)
            if dm.arenas.decls.is_valid_id(pd):
                var pdk = dm.arenas.decls.get_entry(pd).kind
                if pdk == DeclKind.alias_decl:
                    return _is_value_typed_member_decl(dm, pd)
            if _is_concrete_value_type_id(dm, ptid):
                return True
            return _is_value_typed_member_decl(dm, pd)
        case _:
            return False


def _is_concrete_type_pval_pe(dm: DeclMaterializer, pe: ParamExprId) -> Bool:
    var tid = _extract_concrete_type_from_pe(dm, pe)
    if not tid.is_valid():
        return False
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .mlir_opaque_type(_)
            | .pop_array_type(_, _)
            | .pop_union_type(_)
            | .untagged_union_type(_)
            | .pointer_type(_, _, _)
            | .ref_type(_, _, _)
            | .simd_type(_, _)
            | .mlir_int_type(_, _)
            | .mlir_index_type()
            | .dtype_type()
            | .none_type()
            | .never_type()
            | .tuple_type(_)
        ):
            return True
        case .type_projection(_, md_r, _):
            var md = unwrap_import_decl_fast(dm, md_r)
            if (
                dm.arenas.decls.is_valid_id(md)
                and dm.arenas.decls.get_entry(md).kind == DeclKind.alias_decl
                and dm.arenas.decls.has_signature(md)
            ):
                var ms_t = pre_align_param(
                    dm.arenas.decls.get_signature(md).type_id, dm.arenas.types
                )
                if ms_t.is_valid() and Int(ms_t.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(ms_t).kind:
                        case .meta_type(_) | .type_type():
                            return True
                        case _:
                            pass
            return False
        case .struct_type(_, _) | .fn_type(_, _, _, _):
            return not _is_symbolic_type_for_bound(dm, ct)
        case _:
            return False


def _infer_concrete_val_type_from_pe(
    mut dm: DeclMaterializer, pe: ParamExprId
) -> TypeId:
    var cur = _unwrap_pe_for_bound(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return TypeId.INVALID
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.int_val(_, t)):
            return t
        case .value(.float_val(_, t)):
            return t
        case .value(.string_val(_)):
            return dm.arenas.types.string_type()
        case .value(.bool_val(_)):
            return dm.arenas.types.intern(TypeKind.mlir_int_type(1, True))
        case .value(.struct_val(st_tid, _)):
            return st_tid
        case .apply(_, _, ret_tid):
            if (
                ret_tid.is_valid()
                and ret_tid != dm.arenas.types.type_type()
                and not dm.arenas.types.is_error_type(ret_tid)
            ):
                return ret_tid
            return TypeId.INVALID
        case _:
            return TypeId.INVALID


def _ov_is_floating_dtype(dt: UInt16) -> Bool:
    return is_floating_dtype_code(dt)


@always_inline
def _ov_unwrap_dtype_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> Optional[UInt16]:
    return extract_dtype_from_pe(dm, pe)


@always_inline
def _ov_unwrap_int_pe(dm: DeclMaterializer, pe: ParamExprId) -> Optional[Int64]:
    return extract_int_from_pe(dm, pe)


def _ov_trait_is_std_indexer(dm: DeclMaterializer, q_trait: TypeId) -> Bool:
    var qt = pre_align_param(q_trait, dm.arenas.types)
    if not qt.is_valid() or Int(qt.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .some_trait(inner) = dm.arenas.types.get(qt).kind:
        qt = pre_align_param(inner, dm.arenas.types)
    if not qt.is_valid() or Int(qt.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(qt).kind:
        case .trait_type(tr):
            if tr.is_valid() and Int(tr.raw) < Int(dm.arenas.traits.count()):
                var td = unwrap_import_decl_fast(
                    dm, dm.arenas.traits.get(tr).decl
                )
                if dm.arenas.decls.is_valid_id(td):
                    return (
                        dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
                            td,
                            dm.arenas.decls,
                            dm.arenas.interner,
                            StdSymbols.TRAIT_BIT_INDEXER,
                        )
                    )
        case .trait_intersection(tspan):
            var tv = dm.arenas.types.trait_ref_slice_view(tspan)
            for ti in range(len(tv)):
                var tr = tv[ti]
                if tr.is_valid() and Int(tr.raw) < Int(
                    dm.arenas.traits.count()
                ):
                    var td = unwrap_import_decl_fast(
                        dm, dm.arenas.traits.get(tr).decl
                    )
                    if dm.arenas.decls.is_valid_id(td):
                        if dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
                            td,
                            dm.arenas.decls,
                            dm.arenas.interner,
                            StdSymbols.TRAIT_BIT_INDEXER,
                        ):
                            return True
        case _:
            pass
    return False


def _simd_fails_indexer_constraint(dm: DeclMaterializer, tid: TypeId) -> Bool:
    """Enforces `SIMD.__mlir_index__` comptime assertions: `dtype.is_integral()`
    and `length == 1` (rejecting `FloatLiteral`/`Float64`/`Float32`/non-scalar SIMD).
    """
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .pop_float_literal_type():
            return True
        case .mlir_int_type(bw_idx, _):
            return bw_idx == 1
        case .simd_type(dt_e, sz_e):
            if case .some(dt) = _ov_unwrap_dtype_pe(dm, dt_e):
                if _ov_is_floating_dtype(dt) or dt == 1:
                    return True
            if case .some(sz) = _ov_unwrap_int_pe(dm, sz_e):
                if sz != 1:
                    return True
            return False
        case .struct_type(sd_raw, pspan):
            var sd = unwrap_import_decl_fast(dm, sd_raw)
            if not dm.arenas.decls.is_valid_id(sd):
                return False
            var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            if sk == StdSymbolKind.bool_type or StdSymbols.is_any_float_kind(
                sk
            ):
                return True
            if sk == StdSymbolKind.simd:
                var pv = dm.arenas.types.param_slice_view(pspan)
                if len(pv) >= 2:
                    if case .some(dt) = _ov_unwrap_dtype_pe(dm, pv[0]):
                        if _ov_is_floating_dtype(dt) or dt == 1:
                            return True
                    if case .some(sz) = _ov_unwrap_int_pe(dm, pv[1]):
                        if sz != 1:
                            return True
            elif sk == StdSymbolKind.scalar:
                var pv = dm.arenas.types.param_slice_view(pspan)
                if len(pv) >= 1:
                    if case .some(dt) = _ov_unwrap_dtype_pe(dm, pv[0]):
                        if _ov_is_floating_dtype(dt) or dt == 1:
                            return True
            return False
        case _:
            return False


def _fn_type_fails_trait_bound(dm: DeclMaterializer, q_trait: TypeId) -> Bool:
    var qt = pre_align_param(q_trait, dm.arenas.types)
    if not qt.is_valid() or Int(qt.raw) >= Int(dm.arenas.types.count()):
        return False
    var trefs = List[TraitRefId]()
    match dm.arenas.types.get(qt).kind:
        case .trait_type(tr):
            trefs.append(tr)
        case .trait_intersection(tspan):
            var tv = dm.arenas.types.trait_ref_slice_view(tspan)
            for i in range(len(tv)):
                trefs.append(tv[i])
        case _:
            return False
    for i in range(len(trefs)):
        var tr = trefs[i]
        if not tr.is_valid() or Int(tr.raw) >= Int(dm.arenas.traits.count()):
            continue
        if dm.arenas.traits.get(tr).is_closure_trait:
            continue
        var td = unwrap_import_decl_fast(dm, dm.arenas.traits.get(tr).decl)
        if not dm.arenas.decls.is_valid_id(td):
            continue
        if not dm.is_std_package_decl(td):
            return True
        comptime FN_TRAIT_MASK: UInt64 = (
            StdSymbols.TRAIT_BIT_ANY_TYPE
            | StdSymbols.TRAIT_BIT_MOVABLE
            | StdSymbols.TRAIT_BIT_COPYABLE
            | StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
            | StdSymbols.TRAIT_BIT_DEINITABLE
            | StdSymbols.TRAIT_BIT_REGISTER_PASSABLE
            | StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
        )
        if (
            dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
                td, dm.arenas.decls, dm.arenas.interner
            )
            & FN_TRAIT_MASK
        ) == 0:
            return True
    return False


def _ov_mlir_prim_matches_bound(
    actual_et: TypeId, bound_t: TypeId, dm: DeclMaterializer
) -> Bool:
    """Allows raw MLIR primitive value types inferred from `PValue`s
    (`i1` from `bool_val`, `index`/`i64` from `int_val`, `string_type` from
    `string_val`) to match their corresponding Mojo stdlib struct types
    (`Bool`, `Int`/`SIMD[integral, 1]`, `String`/`StaticString`)."""
    var ac = pre_align_param(actual_et, dm.arenas.types)
    var bc = pre_align_param(bound_t, dm.arenas.types)
    if (
        not ac.is_valid()
        or not bc.is_valid()
        or Int(ac.raw) >= Int(dm.arenas.types.count())
        or Int(bc.raw) >= Int(dm.arenas.types.count())
    ):
        return False
    var b_k = StdSymbolKind.none
    var b_is_int_simd = False
    var b_is_float_simd = False
    var b_is_bool_simd = False
    var b_is_mlir_int_nonbool = False
    var b_is_mlir_bool = False
    var b_is_mlir_str = False
    var b_is_pop_int = False
    var b_is_pop_float = False
    match dm.arenas.types.get(bc).kind:
        case .struct_type(bsd_r, b_pspan):
            var bsd = unwrap_import_decl_fast(dm, bsd_r)
            if dm.arenas.decls.is_valid_id(bsd):
                b_k = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    bsd, dm.arenas.decls, dm.arenas.interner
                )
            if StdSymbols.is_simd_or_scalar_kind(b_k):
                var bpv = dm.arenas.types.param_slice_view(b_pspan)
                if len(bpv) >= 1:
                    if case .some(bdt) = _ov_unwrap_dtype_pe(dm, bpv[0]):
                        if bdt == 1:
                            b_is_bool_simd = True
                        elif _ov_is_floating_dtype(bdt):
                            b_is_float_simd = True
                        else:
                            b_is_int_simd = True
                    else:
                        b_is_int_simd = True
                        b_is_float_simd = True
                else:
                    b_is_int_simd = True
                    b_is_float_simd = True
        case .simd_type(bdt_e, _):
            if case .some(bdt) = _ov_unwrap_dtype_pe(dm, bdt_e):
                if bdt == 1:
                    b_is_bool_simd = True
                elif _ov_is_floating_dtype(bdt):
                    b_is_float_simd = True
                else:
                    b_is_int_simd = True
            else:
                b_is_int_simd = True
                b_is_float_simd = True
        case .mlir_index_type():
            b_is_mlir_int_nonbool = True
        case .mlir_int_type(bw_b, _):
            if bw_b == 1:
                b_is_mlir_bool = True
            else:
                b_is_mlir_int_nonbool = True
        case .string_type():
            b_is_mlir_str = True
        case .pop_int_literal_type():
            b_is_pop_int = True
        case .pop_float_literal_type():
            b_is_pop_float = True
        case _:
            pass
    var b_accepts_int_lit = (
        StdSymbols.is_any_int_kind(b_k)
        or StdSymbols.is_float_scalar_kind(b_k)
        or b_k == StdSymbolKind.simd_length
        or b_is_int_simd
        or b_is_float_simd
        or b_is_mlir_int_nonbool
        or b_is_pop_int
    )
    var b_accepts_float_lit = (
        StdSymbols.is_any_float_kind(b_k) or b_is_float_simd or b_is_pop_float
    )
    var b_accepts_str_lit = StdSymbols.is_string_kind(b_k) or b_is_mlir_str
    var b_accepts_bool = (
        b_k == StdSymbolKind.bool_type or b_is_bool_simd or b_is_mlir_bool
    )
    match dm.arenas.types.get(ac).kind:
        case .mlir_int_type(w, _):
            if w == 1:
                return b_accepts_bool
            return b_accepts_int_lit
        case .mlir_index_type() | .pop_int_literal_type():
            return b_accepts_int_lit
        case .pop_float_literal_type():
            return b_accepts_float_lit
        case .string_type():
            return b_accepts_str_lit
        case .struct_type(asd_r, _):
            var asd = unwrap_import_decl_fast(dm, asd_r)
            if dm.arenas.decls.is_valid_id(asd):
                var a_k = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    asd, dm.arenas.decls, dm.arenas.interner
                )
                if a_k == StdSymbolKind.int_literal:
                    return b_accepts_int_lit
                if a_k == StdSymbolKind.float_literal:
                    return b_accepts_float_lit
                if a_k == StdSymbolKind.string_literal:
                    return b_accepts_str_lit
                if a_k == StdSymbolKind.bool_type:
                    return b_accepts_bool
            return False
        case _:
            return False


def _same_struct_concrete_params_match(
    a_pspan: SliceSpan,
    b_pspan: SliceSpan,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
) -> Bool:
    if a_pspan.is_empty() or b_pspan.is_empty():
        return True
    if a_pspan.count != b_pspan.count:
        return True
    for pi in range(Int(a_pspan.count)):
        var pa = _unwrap_pe_for_bound(
            dm, dm.arenas.types.param_slice_view(a_pspan)[pi]
        )
        var pb = _unwrap_pe_for_bound(
            dm, dm.arenas.types.param_slice_view(b_pspan)[pi]
        )
        if pa == pb:
            continue
        if case .some(da) = _ov_unwrap_dtype_pe(dm, pa):
            if case .some(db) = _ov_unwrap_dtype_pe(dm, pb):
                if da != db:
                    return False
                continue
        if case .some(ia) = _ov_unwrap_int_pe(dm, pa):
            if case .some(ib) = _ov_unwrap_int_pe(dm, pb):
                if ia != ib:
                    return False
                continue
        if (
            pa.is_valid()
            and pb.is_valid()
            and Int(pa.raw) < len(dm.arenas.param_exprs.nodes)
            and Int(pb.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            if case .value(.bool_val(ba)) = dm.arenas.param_exprs.nodes[
                Int(pa.raw)
            ]:
                if case .value(.bool_val(bb)) = dm.arenas.param_exprs.nodes[
                    Int(pb.raw)
                ]:
                    if ba != bb:
                        return False
                    continue
        var ta = _extract_concrete_type_from_pe(dm, pa)
        var tb = _extract_concrete_type_from_pe(dm, pb)
        if (
            ta.is_valid()
            and tb.is_valid()
            and not _is_symbolic_type_for_bound_cached(dm, ta, solver)
            and not _is_symbolic_type_for_bound_cached(dm, tb, solver)
        ):
            if not solver.unify(dm, ta, tb):
                return False
            continue
    return True


def _unwrap_bound_trait_target(
    raw_t: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[TypeId, TypeId, Bool]:
    """Unwraps `meta_type` / `type_projection` wrappers on a parameter bound type
    and returns `(unwrapped_bound_t, q_trait_or_invalid, saw_meta)`."""
    var bound_t = pre_align_param(raw_t, dm.arenas.types)
    var b_was_meta = False
    for _ in range(8):
        if not bound_t.is_valid() or Int(bound_t.raw) >= Int(
            dm.arenas.types.count()
        ):
            break
        match dm.arenas.types.get(bound_t).kind:
            case .meta_type(inner_b):
                bound_t = pre_align_param(inner_b, dm.arenas.types)
                b_was_meta = True
            case .type_projection(proj_bt, proj_md, proj_pe):
                if (
                    not dm.arenas.decls.is_valid_id(proj_md)
                    and proj_pe.is_valid()
                ):
                    var pbc = pre_align_param(proj_bt, dm.arenas.types)
                    var is_tt = not pbc.is_valid()
                    if pbc.is_valid() and Int(pbc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .type_type() = dm.arenas.types.get(pbc).kind:
                            is_tt = True
                    if is_tt:
                        var unwrapped_tp = TypeId.INVALID
                        if Int(proj_pe.raw) < len(dm.arenas.param_exprs.nodes):
                            match dm.arenas.param_exprs.nodes[Int(proj_pe.raw)]:
                                case .type_param(itv, _):
                                    unwrapped_tp = itv
                                case .value(.type_val(itv)) | .value(
                                    .singleton_val(itv)
                                ):
                                    unwrapped_tp = itv
                                case _:
                                    pass
                        if not unwrapped_tp.is_valid():
                            var _sp_tmp_ev_d = diag.begin_spec_scope()
                            var sv_steps = solver.eval_ctx.budget.steps_used
                            var ev_p = eval_param_expr_with_inliner(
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
                            diag.end_spec_scope_rollback(_sp_tmp_ev_d)
                            solver.eval_ctx.budget.steps_used = sv_steps
                            if ev_p.kind == EvalOutcomeKind.folded:
                                if case .type_val(itv2) = ev_p.value:
                                    unwrapped_tp = itv2
                                elif case .singleton_val(itv2) = ev_p.value:
                                    unwrapped_tp = itv2
                        if unwrapped_tp.is_valid():
                            var next_b = pre_align_param(
                                unwrapped_tp, dm.arenas.types
                            )
                            if next_b != bound_t:
                                bound_t = next_b
                                continue
                break
            case _:
                break
    var q_trait = TypeId.INVALID
    if bound_t.is_valid() and Int(bound_t.raw) < Int(dm.arenas.types.count()):
        var bkind = dm.arenas.types.get(bound_t).kind
        if case .trait_type(_) = bkind:
            q_trait = bound_t
        elif case .trait_intersection(_) = bkind:
            q_trait = bound_t
        elif case .some_trait(inner_tr) = bkind:
            q_trait = inner_tr
    return (bound_t, q_trait, b_was_meta)


def check_inherited_trait_method_conformance(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    receiver_tid: TypeId,
    fn_decl: DeclId,
    call_span: FileSpan,
) -> Optional[Tuple[ConstraintId, String]]:
    """Enforces conditional trait conformances when calling an inherited default
    trait method on a concrete/nominal struct receiver (e.g., `OneOf[Int, NonCopy].copy()`
    inheriting `Copyable.copy` under `Copyable where Ts.all_conforms_to[Copyable]()`).
    """
    if not dm.arenas.decls.is_valid_id(fn_decl) or not receiver_tid.is_valid():
        return None
    var fn_entry = dm.arenas.decls.get_entry(fn_decl).copy()
    var fn_parent = unwrap_import_decl_fast(dm, fn_entry.parent_decl)
    if not dm.arenas.decls.is_valid_id(fn_parent):
        return None
    var fn_parent_kind = dm.arenas.decls.get_entry(fn_parent).kind
    var is_struct_method = fn_parent_kind == DeclKind.struct_decl
    if fn_parent_kind != DeclKind.trait_decl and not is_struct_method:
        return None
    var rec_c = pre_align_param(receiver_tid, dm.arenas.types)
    if not rec_c.is_valid() or Int(rec_c.raw) >= Int(dm.arenas.types.count()):
        return None
    if case .ref_type(rin, _, _) = dm.arenas.types.get(rec_c).kind:
        rec_c = pre_align_param(rin, dm.arenas.types)
    if not rec_c.is_valid() or Int(rec_c.raw) >= Int(dm.arenas.types.count()):
        return None
    var rec_sd = DeclId.INVALID
    if case .struct_type(sd_raw, _) = dm.arenas.types.get(rec_c).kind:
        rec_sd = unwrap_import_decl_fast(dm, sd_raw)
    if (
        not dm.arenas.decls.is_valid_id(rec_sd)
        or dm.arenas.decls.get_entry(rec_sd).is_erroneous
    ):
        return None
    var check_trefs = List[TraitRefId]()
    if fn_parent_kind == DeclKind.trait_decl:
        if not dm.arenas.decls.has_signature(
            fn_parent
        ) and not dm.active_decls.contains(fn_parent):
            try:
                _ = solver.materialize_decl_sig(dm, diag, fn_parent, call_span)
            except:
                pass
        if not dm.arenas.decls.has_signature(fn_parent):
            return None
        var trait_tid = dm.arenas.decls.get_signature(fn_parent).type_id
        var trait_c = pre_align_param(trait_tid, dm.arenas.types)
        if trait_c.is_valid() and Int(trait_c.raw) < Int(
            dm.arenas.types.count()
        ):
            if case .meta_type(ti_in) = dm.arenas.types.get(trait_c).kind:
                trait_c = pre_align_param(ti_in, dm.arenas.types)
        if not trait_c.is_valid() or Int(trait_c.raw) >= Int(
            dm.arenas.types.count()
        ):
            return None
        var parent_tref = dm.arenas.traits.intern_simple(fn_parent)
        if case .trait_type(tr_id) = dm.arenas.types.get(trait_c).kind:
            parent_tref = tr_id
        check_trefs.append(parent_tref)
    else:
        if rec_sd != fn_parent or not dm.arenas.decls.has_signature(fn_decl):
            return None
        var fn_wc_v = dm.arenas.decls.constraints_view(
            dm.arenas.decls.get_signature(fn_decl).where_constraints
        )
        if len(fn_wc_v) == 0:
            return None
        var fn_wc_snap = List[ConstraintId](capacity=len(fn_wc_v))
        for wi in range(len(fn_wc_v)):
            fn_wc_snap.append(fn_wc_v[wi])
        var cond_tr_decls = Set[DeclId]()
        if dm.arenas.decls.has_signature(rec_sd):
            var cs_v = dm.arenas.decls.conformance_specs_view(
                dm.arenas.decls.get_signature(rec_sd).conformances
            )
            for ci in range(len(cs_v)):
                if (
                    not cs_v[ci].is_negated
                    and cs_v[ci].condition.is_valid()
                    and cs_v[ci].trait_ref.is_valid()
                    and Int(cs_v[ci].trait_ref.raw)
                    < Int(dm.arenas.traits.count())
                ):
                    cond_tr_decls.add(
                        unwrap_import_decl_fast(
                            dm, dm.arenas.traits.get(cs_v[ci].trait_ref).decl
                        )
                    )
        if len(cond_tr_decls) == 0:
            return None
        for wi in range(len(fn_wc_snap)):
            var wcid = fn_wc_snap[wi]
            if not dm.arenas.constraints.is_valid_id(wcid):
                continue
            var prop = dm.arenas.constraints.get(wcid).proposition
            if not prop.is_valid():
                continue
            var p_work: List[ParamExprId] = [prop]
            var p_seen = Set[ParamExprId]()
            while len(p_work) > 0:
                var cur_p = p_work.pop()
                if (
                    not cur_p.is_valid()
                    or Int(cur_p.raw) >= len(dm.arenas.param_exprs.nodes)
                    or cur_p in p_seen
                ):
                    continue
                p_seen.add(cur_p)
                match dm.arenas.param_exprs.nodes[Int(cur_p.raw)]:
                    case .param_op(pop_op, pop_args, _):
                        if pop_op == ParamOpCode.logical_and:
                            var pop_v = dm.arenas.param_exprs.args_view(
                                pop_args
                            )
                            for oi in range(len(pop_v) - 1, -1, -1):
                                if pop_v[oi].is_valid():
                                    p_work.append(pop_v[oi])
                    case .type_conforms_to_trait(subj_pe, tr_id):
                        var subj_is_unrelated = False
                        var fn_has_own_params = (
                            not dm.arenas.decls.get_signature(
                                fn_decl
                            ).param_decls.is_empty()
                        )
                        var sp_u = unwrap_upcast_downcast_pe(dm, subj_pe)
                        if sp_u.is_valid() and Int(sp_u.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            var subj_tid = TypeId.INVALID
                            match dm.arenas.param_exprs.nodes[Int(sp_u.raw)]:
                                case .value(.type_val(st_v)):
                                    subj_tid = st_v
                                case .type_param(st_tp, _):
                                    subj_tid = st_tp
                                case .param_decl_ref(st_pd, _):
                                    if (
                                        dm.arenas.decls.is_valid_id(st_pd)
                                        and unwrap_import_decl_fast(
                                            dm,
                                            dm.arenas.decls.get_entry(
                                                st_pd
                                            ).parent_decl,
                                        )
                                        == fn_decl
                                    ):
                                        subj_is_unrelated = True
                                case .param_index_ref(st_dep, _, _):
                                    if fn_has_own_params and st_dep == 0:
                                        subj_is_unrelated = True
                                case _:
                                    pass
                            if not subj_is_unrelated and subj_tid.is_valid():
                                var stc = pre_align_param(
                                    subj_tid, dm.arenas.types
                                )
                                if stc.is_valid() and Int(stc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(stc).kind:
                                        case .struct_type(st_sd, _):
                                            if (
                                                unwrap_import_decl_fast(
                                                    dm, st_sd
                                                )
                                                != rec_sd
                                            ):
                                                subj_is_unrelated = True
                                        case .param_decl_type(st_pd2):
                                            if (
                                                dm.arenas.decls.is_valid_id(
                                                    st_pd2
                                                )
                                                and unwrap_import_decl_fast(
                                                    dm,
                                                    dm.arenas.decls.get_entry(
                                                        st_pd2
                                                    ).parent_decl,
                                                )
                                                == fn_decl
                                            ):
                                                subj_is_unrelated = True
                                        case .param_index_type(st_dep2, _):
                                            if (
                                                fn_has_own_params
                                                and st_dep2 == 0
                                            ):
                                                subj_is_unrelated = True
                                        case _:
                                            pass
                        if subj_is_unrelated:
                            continue
                        var tr_id_c = tr_id
                        if tr_id_c.is_valid() and Int(tr_id_c.raw) < Int(
                            dm.arenas.traits.count()
                        ):
                            var tr_d = unwrap_import_decl_fast(
                                dm, dm.arenas.traits.get(tr_id_c).decl
                            )
                            if tr_d in cond_tr_decls:
                                if not dm.arenas.decls.has_body(
                                    tr_d
                                ) and not dm.active_decls.contains(tr_d):
                                    try:
                                        _ = dm.materialize_decl_body(
                                            diag, tr_d, call_span
                                        )
                                    except:
                                        pass
                                var tr_declares_fn = False
                                if dm.arenas.decls.has_signature(tr_d):
                                    var tr_ms = dm.arenas.decls.get_signature(
                                        tr_d
                                    ).members_scope
                                    if tr_ms.is_valid():
                                        var tr_mhits = (
                                            dm.arenas.scopes.lookup_local(
                                                tr_ms, fn_entry.name_sym
                                            )
                                        )
                                        if len(tr_mhits) > 0:
                                            if (
                                                fn_entry.name_sym
                                                != StringInterner.SYM_INIT
                                            ):
                                                tr_declares_fn = True
                                            else:
                                                # For `__init__`, only match a trait's
                                                # `__init__` requirement when arity and
                                                # keyword-only structure match (e.g., do
                                                # not conflate `MaybeUninit.__init__(out
                                                # self, var value: Self.T)` with
                                                # `Movable.__init__(out self, *, deinit take: Self)`).
                                                var fn_ft = pre_align_param(
                                                    dm.arenas.decls.get_signature(
                                                        fn_decl
                                                    ).type_id,
                                                    dm.arenas.types,
                                                )
                                                var fn_aspan = SliceSpan.EMPTY
                                                if fn_ft.is_valid() and Int(
                                                    fn_ft.raw
                                                ) < Int(
                                                    dm.arenas.types.count()
                                                ):
                                                    if case .generator_type(
                                                        _, fgb, _
                                                    ) = dm.arenas.types.get(
                                                        fn_ft
                                                    ).kind:
                                                        fn_ft = pre_align_param(
                                                            fgb, dm.arenas.types
                                                        )
                                                if fn_ft.is_valid() and Int(
                                                    fn_ft.raw
                                                ) < Int(
                                                    dm.arenas.types.count()
                                                ):
                                                    if case .fn_type(
                                                        _, fas, _, _
                                                    ) = dm.arenas.types.get(
                                                        fn_ft
                                                    ).kind:
                                                        fn_aspan = fas
                                                var fn_av = dm.arenas.types.fn_param_slice_view(
                                                    fn_aspan
                                                )
                                                for tm_i in range(
                                                    len(tr_mhits)
                                                ):
                                                    var tmd = (
                                                        unwrap_import_decl_fast(
                                                            dm, tr_mhits[tm_i]
                                                        )
                                                    )
                                                    if not dm.arenas.decls.is_valid_id(
                                                        tmd
                                                    ) or not dm.arenas.decls.has_signature(
                                                        tmd
                                                    ):
                                                        continue
                                                    var tm_ft = pre_align_param(
                                                        dm.arenas.decls.get_signature(
                                                            tmd
                                                        ).type_id,
                                                        dm.arenas.types,
                                                    )
                                                    var tm_aspan = (
                                                        SliceSpan.EMPTY
                                                    )
                                                    if tm_ft.is_valid() and Int(
                                                        tm_ft.raw
                                                    ) < Int(
                                                        dm.arenas.types.count()
                                                    ):
                                                        if case .generator_type(
                                                            _, tgb, _
                                                        ) = dm.arenas.types.get(
                                                            tm_ft
                                                        ).kind:
                                                            tm_ft = pre_align_param(
                                                                tgb,
                                                                dm.arenas.types,
                                                            )
                                                    if tm_ft.is_valid() and Int(
                                                        tm_ft.raw
                                                    ) < Int(
                                                        dm.arenas.types.count()
                                                    ):
                                                        if case .fn_type(
                                                            _, tas, _, _
                                                        ) = dm.arenas.types.get(
                                                            tm_ft
                                                        ).kind:
                                                            tm_aspan = tas
                                                    var tm_av = dm.arenas.types.fn_param_slice_view(
                                                        tm_aspan
                                                    )
                                                    if len(fn_av) == 0 or len(
                                                        fn_av
                                                    ) != len(tm_av):
                                                        continue
                                                    var init_sig_ok = True
                                                    for ai_i in range(
                                                        1, len(fn_av)
                                                    ):
                                                        var f_kwo = (
                                                            fn_av[ai_i].passing
                                                            == PassingKind.kw_only
                                                        )
                                                        var t_kwo = (
                                                            tm_av[ai_i].passing
                                                            == PassingKind.kw_only
                                                        )
                                                        if f_kwo != t_kwo or (
                                                            f_kwo
                                                            and fn_av[
                                                                ai_i
                                                            ].name_sym
                                                            != tm_av[
                                                                ai_i
                                                            ].name_sym
                                                        ):
                                                            init_sig_ok = False
                                                            break
                                                    if init_sig_ok:
                                                        tr_declares_fn = True
                                                        break
                                if tr_declares_fn:
                                    check_trefs.append(tr_id_c)
                    case _:
                        pass
        if len(check_trefs) == 0:
            return None

    for cti in range(len(check_trefs)):
        var parent_tref = check_trefs[cti]
        var trait_c = dm.arenas.types.intern(TypeKind.trait_type(parent_tref))
        var qres = check_trait_conformance_sema(
            dm,
            diag,
            solver.eval_ctx,
            rec_c,
            trait_c,
            call_span,
            collect_details=True,
        )
        if qres.verdict == TriBool.yes:
            continue
        if (
            qres.verdict == TriBool.unknown
            and qres.failing_constraints.is_empty()
        ):
            continue

        var failed_cid = ConstraintId.INVALID
        if not qres.failing_constraints.is_empty():
            var fc_v = qres.failing_constraints.view(
                ImmSpan(dm.arenas.conformances.constraint_pool)
            )
            if len(fc_v) > 0:
                failed_cid = fc_v[0]
        if not failed_cid.is_valid():
            var prop = dm.arenas.param_exprs.intern(
                ParamExprNode.type_conforms_to_trait(
                    dm.arenas.param_exprs.make_type(rec_c), parent_tref
                )
            )
            failed_cid = dm.arenas.constraints.intern(
                prop, 0, dm.arenas.decls.get_entry(rec_sd).span
            )
        if qres.verdict == TriBool.unknown:
            return (failed_cid, String("where constraint inconclusive"))
        var rname = _type_name_for_diag(
            dm.arenas.types,
            dm.arenas.decls,
            dm.arenas.traits,
            dm.arenas.interner,
            rec_c,
        )
        var tname = _trait_name(
            dm.arenas.traits, dm.arenas.decls, dm.arenas.interner, parent_tref
        )
        var reason = String(
            "type '",
            rname,
            "' does not conform to required trait '",
            tname,
            "'",
        )
        return (failed_cid, reason^)
    return None


def _extract_struct_extract_named_typelist_elem_bound_ov(
    se_in_b: ParamExprId,
    se_msym_b: UInt32,
    se_rt_b: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> TypeId:
    """Extracts the element trait bound of a `TypeList` produced by
    `.struct_extract_named(se_in_b, se_msym_b, se_rt_b)` (e.g. `Self._shape_types`).
    """
    if se_rt_b.is_valid():
        var se_rtc = pre_align_param(se_rt_b, dm.arenas.types)
        if se_rtc.is_valid() and Int(se_rtc.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(se_tl_sd_r, se_tl_psp) = dm.arenas.types.get(
                se_rtc
            ).kind:
                var se_tl_sd = unwrap_import_decl_fast(dm, se_tl_sd_r)
                if (
                    dm.arenas.decls.is_valid_id(se_tl_sd)
                    and dm.is_std_package_decl(se_tl_sd)
                    and not se_tl_psp.is_empty()
                    and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                        se_tl_sd,
                        dm.arenas.decls,
                        dm.arenas.interner,
                        StdSymbolKind.type_list,
                    )
                ):
                    var se_tl_pv = dm.arenas.types.param_slice_view(se_tl_psp)
                    if len(se_tl_pv) > 0:
                        var se_tl_p0 = unwrap_upcast_downcast_pe(
                            dm, se_tl_pv[0]
                        )
                        if se_tl_p0.is_valid() and Int(se_tl_p0.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[
                                Int(se_tl_p0.raw)
                            ]:
                                case .value(.type_val(tr_el_s)) | .value(
                                    .singleton_val(tr_el_s)
                                ) | .type_param(tr_el_s, _):
                                    return tr_el_s
                                case .param_decl_ref(tr_pd_s, _):
                                    var tr_pdu_s = unwrap_import_decl_fast(
                                        dm, tr_pd_s
                                    )
                                    if (
                                        dm.arenas.decls.is_valid_id(tr_pdu_s)
                                        and dm.arenas.decls.get_entry(
                                            tr_pdu_s
                                        ).kind
                                        == DeclKind.trait_decl
                                    ):
                                        return dm.arenas.types.intern(
                                            TypeKind.trait_type(
                                                dm.arenas.traits.intern_simple(
                                                    tr_pdu_s
                                                )
                                            )
                                        )
                                    return dm.arenas.types.intern(
                                        TypeKind.param_decl_type(tr_pd_s)
                                    )
                                case _:
                                    pass
    if se_msym_b == 0:
        return TypeId.INVALID
    var se_bu_b = _unwrap_pe_for_bound(dm, se_in_b)
    var se_bt_b = TypeId.INVALID
    if se_bu_b.is_valid() and Int(se_bu_b.raw) < len(
        dm.arenas.param_exprs.nodes
    ):
        match dm.arenas.param_exprs.nodes[Int(se_bu_b.raw)]:
            case .type_param(bt_s2, _) | .value(.type_val(bt_s2)) | .value(
                .singleton_val(bt_s2)
            ):
                se_bt_b = bt_s2
            case .param_decl_ref(pd_s2, pt_s2):
                var pdu_s2 = unwrap_import_decl_fast(dm, pd_s2)
                se_bt_b = pt_s2
                if (
                    not se_bt_b.is_valid()
                    and dm.arenas.decls.is_valid_id(pdu_s2)
                    and dm.arenas.decls.has_signature(pdu_s2)
                ):
                    se_bt_b = dm.arenas.decls.get_signature(pdu_s2).type_id
            case _:
                pass
    var se_btc = pre_align_param(se_bt_b, dm.arenas.types)
    if se_btc.is_valid() and Int(se_btc.raw) < Int(dm.arenas.types.count()):
        if case .meta_type(se_mi) = dm.arenas.types.get(se_btc).kind:
            se_btc = pre_align_param(se_mi, dm.arenas.types)
    if se_btc.is_valid() and Int(se_btc.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(se_btc).kind:
            case (.trait_type(_) | .some_trait(_) | .trait_intersection(_)):
                if case .some(tr_res_s) = lookup_trait_member(
                    dm,
                    diag,
                    solver.eval_ctx,
                    solver.m4,
                    se_btc,
                    se_msym_b,
                    call_span,
                ):
                    if tr_res_s.found:
                        var tr_mdu_s = unwrap_import_decl_fast(
                            dm, tr_res_s.member_decl
                        )
                        if (
                            dm.arenas.decls.is_valid_id(tr_mdu_s)
                            and dm.arenas.decls.get_entry(tr_mdu_s).kind
                            == DeclKind.alias_decl
                        ):
                            var ast_el_ts = (
                                _extract_typelist_alias_elem_bound_from_ast_tr(
                                    dm, diag, tr_mdu_s
                                )
                            )
                            if ast_el_ts.is_valid():
                                return ast_el_ts
            case .struct_type(se_sd_r, _):
                var se_sd_u = unwrap_import_decl_fast(dm, se_sd_r)
                if dm.arenas.decls.is_valid_id(
                    se_sd_u
                ) and dm.arenas.decls.has_signature(se_sd_u):
                    var se_ms = dm.arenas.decls.get_signature(
                        se_sd_u
                    ).members_scope
                    if se_ms.is_valid():
                        var se_mhits = dm.arenas.scopes.lookup_local(
                            se_ms, se_msym_b
                        )
                        for smi in range(len(se_mhits)):
                            var smd = unwrap_import_decl_fast(dm, se_mhits[smi])
                            if (
                                dm.arenas.decls.is_valid_id(smd)
                                and dm.arenas.decls.get_entry(smd).kind
                                == DeclKind.alias_decl
                            ):
                                var ast_el_s = _extract_typelist_alias_elem_bound_from_ast_tr(
                                    dm, diag, smd
                                )
                                if ast_el_s.is_valid():
                                    return ast_el_s
            case _:
                pass
    return TypeId.INVALID


def _check_concrete_type_conforms_to_trait_bound(
    actual_tid: TypeId,
    q_trait: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    enc_decl: DeclId = DeclId.INVALID,
    enc_type: DeclId = DeclId.INVALID,
) -> Tuple[Bool, String]:
    """Verifies a concrete argument type against a required trait bound,
    skipping symbolic types and undecoded cross-package `.mojoc` structs."""
    var act_c0 = pre_align_param(actual_tid, dm.arenas.types)
    if act_c0.is_valid() and Int(act_c0.raw) < Int(dm.arenas.types.count()):
        var q_ct_opt0 = _unwrap_closure_trait_fn_type(
            dm, pre_align_param(q_trait, dm.arenas.types)
        )
        var a_ct_opt0 = _unwrap_closure_trait_fn_type(dm, act_c0)
        if not a_ct_opt0:
            if case .param_decl_type(a_pd0) = dm.arenas.types.get(act_c0).kind:
                var a_pd0_u = unwrap_import_decl_fast(dm, a_pd0)
                if dm.arenas.decls.is_valid_id(
                    a_pd0_u
                ) and dm.arenas.decls.has_signature(a_pd0_u):
                    var a_pd0_t = pre_align_param(
                        dm.arenas.decls.get_signature(a_pd0_u).type_id,
                        dm.arenas.types,
                    )
                    a_ct_opt0 = _unwrap_closure_trait_fn_type(dm, a_pd0_t)
                    if (
                        not a_ct_opt0
                        and a_pd0_t.is_valid()
                        and Int(a_pd0_t.raw) < Int(dm.arenas.types.count())
                    ):
                        if _unpack_fn_or_generator_sig(
                            dm.arenas.types, a_pd0_t
                        ):
                            a_ct_opt0 = Optional[TypeId](a_pd0_t)
        if case .some(a_ct_fn0) = a_ct_opt0:
            if case .some(q_ct_fn0) = q_ct_opt0:
                if case .some(a_unp0) = _unpack_fn_or_generator_sig(
                    dm.arenas.types, a_ct_fn0
                ):
                    if case .some(q_unp0) = _unpack_fn_or_generator_sig(
                        dm.arenas.types, q_ct_fn0
                    ):
                        var ct0_is_param = (
                            not a_unp0[0].is_empty() or not q_unp0[0].is_empty()
                        )
                        var ct0_ok = _parametric_fn_types_compat_for_bound(
                            a_ct_fn0, q_ct_fn0, solver, dm, diag, call_span
                        ) if ct0_is_param else (
                            a_unp0[1].count == q_unp0[1].count
                            and fn_types_structurally_compatible(
                                a_ct_fn0, q_ct_fn0, solver, dm, diag, call_span
                            )
                        )
                        if ct0_ok:
                            return (True, String(""))
        if case .some(q_ct_fn1) = q_ct_opt0:
            var act_is_fn_like = False
            match dm.arenas.types.get(act_c0).kind:
                case .fn_type(_, _, _, _) | .generator_type(_, _, _):
                    act_is_fn_like = True
                case _:
                    pass
            if act_is_fn_like:
                if case .some(a_unp1) = _unpack_fn_or_generator_sig(
                    dm.arenas.types, act_c0
                ):
                    if case .some(q_unp1) = _unpack_fn_or_generator_sig(
                        dm.arenas.types, q_ct_fn1
                    ):
                        var ct1_is_param = (
                            not a_unp1[0].is_empty() or not q_unp1[0].is_empty()
                        )
                        var ct1_ok = _parametric_fn_types_compat_for_bound(
                            act_c0, q_ct_fn1, solver, dm, diag, call_span
                        ) if ct1_is_param else (
                            a_unp1[1].count == q_unp1[1].count
                            and fn_types_structurally_compatible(
                                act_c0, q_ct_fn1, solver, dm, diag, call_span
                            )
                        )
                        if not ct1_ok:
                            return (
                                False,
                                String(
                                    "argument function type does not conform to"
                                    " required closure trait"
                                ),
                            )
                        if _fn_type_fails_trait_bound(dm, q_trait):
                            return (
                                False,
                                String(
                                    "argument function type does not conform to"
                                    " required trait"
                                ),
                            )
                        return (True, String(""))
        if case .fn_type(_, _, _, _) = dm.arenas.types.get(act_c0).kind:
            if not run_ir_predicate_cached(
                DAG_KIND_TYPE,
                act_c0.raw,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                ContainsErrorPredHook(),
                solver.clean_no_error_types,
                solver.clean_no_error_pes,
            ) and _fn_type_fails_trait_bound(dm, q_trait):
                return (
                    False,
                    String(
                        "argument function type does not conform to required"
                        " trait"
                    ),
                )
            return (True, String(""))
    var eff_actual_tid = actual_tid
    if act_c0.is_valid() and Int(act_c0.raw) < Int(dm.arenas.types.count()):
        if case .type_projection(_, _, _) = dm.arenas.types.get(act_c0).kind:
            var res_tp_b = resolve_type_projection_sema(
                act_c0, solver, dm, diag, call_span
            )
            if res_tp_b.is_valid() and res_tp_b != act_c0:
                eff_actual_tid = res_tp_b
                act_c0 = pre_align_param(eff_actual_tid, dm.arenas.types)
    if _is_symbolic_type_for_bound_cached(dm, eff_actual_tid, solver):
        var is_nominal_struct_sym = False
        var is_bounded_param_sym = False
        var eff_bound_check_tid = eff_actual_tid
        if act_c0.is_valid() and Int(act_c0.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(act_ref_in, _, _) = dm.arenas.types.get(
                act_c0
            ).kind:
                act_c0 = pre_align_param(act_ref_in, dm.arenas.types)
        if act_c0.is_valid() and Int(act_c0.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(act_c0).kind:
                case .struct_type(sd_s, _):
                    var sd_su = unwrap_import_decl_fast(dm, sd_s)
                    if (
                        dm.arenas.decls.is_valid_id(sd_su)
                        and not dm.arenas.decls.get_entry(sd_su).is_erroneous
                    ):
                        is_nominal_struct_sym = True
                case .param_decl_type(pd_s):
                    var pd_su = unwrap_import_decl_fast(dm, pd_s)
                    if (
                        dm.arenas.decls.is_valid_id(pd_su)
                        and (
                            dm.arenas.decls.get_entry(pd_su).kind
                            == DeclKind.param_decl
                            or dm.arenas.decls.get_entry(pd_su).kind
                            == DeclKind.alias_decl
                        )
                        and dm.arenas.decls.has_signature(pd_su)
                    ):
                        var pd_st_b = pre_align_param(
                            dm.arenas.decls.get_signature(pd_su).type_id,
                            dm.arenas.types,
                        )
                        if pd_st_b.is_valid() and Int(pd_st_b.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(pd_st_b).kind:
                                case .trait_type(pt_tr):
                                    if pt_tr.is_valid() and Int(
                                        pt_tr.raw
                                    ) < Int(dm.arenas.traits.count()):
                                        var pt_tdu = unwrap_import_decl_fast(
                                            dm,
                                            dm.arenas.traits.get(pt_tr).decl,
                                        )
                                        if dm.arenas.decls.is_valid_id(pt_tdu):
                                            if not (
                                                dm.is_std_package_decl(pt_tdu)
                                                and dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
                                                    pt_tdu,
                                                    dm.arenas.decls,
                                                    dm.arenas.interner,
                                                    StdSymbols.TRAIT_BIT_ANY_TYPE,
                                                )
                                            ):
                                                is_bounded_param_sym = True
                                case .trait_intersection(_):
                                    is_bounded_param_sym = True
                                case _:
                                    pass
                case .some_trait(st_in_s):
                    var st_ic = pre_align_param(st_in_s, dm.arenas.types)
                    if st_ic.is_valid() and Int(st_ic.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(st_ic).kind:
                            case .trait_type(st_tr):
                                if st_tr.is_valid() and Int(st_tr.raw) < Int(
                                    dm.arenas.traits.count()
                                ):
                                    var st_tdu = unwrap_import_decl_fast(
                                        dm, dm.arenas.traits.get(st_tr).decl
                                    )
                                    if dm.arenas.decls.is_valid_id(st_tdu):
                                        if not (
                                            dm.is_std_package_decl(st_tdu)
                                            and dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
                                                st_tdu,
                                                dm.arenas.decls,
                                                dm.arenas.interner,
                                                StdSymbols.TRAIT_BIT_ANY_TYPE,
                                            )
                                        ):
                                            is_bounded_param_sym = True
                            case .trait_intersection(_):
                                is_bounded_param_sym = True
                            case _:
                                pass
                case .type_projection(_, _, tp_pe_b):
                    if tp_pe_b.is_valid() and Int(tp_pe_b.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        var pl_pe_c = tp_pe_b
                        if case .value(.symbolic_param_expr(spe_c)) = (
                            dm.arenas.param_exprs.nodes[Int(pl_pe_c.raw)]
                        ):
                            if spe_c.is_valid() and Int(spe_c.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                pl_pe_c = spe_c
                        if case .param_list_get(
                            pl_base_b, _, pl_res_tid_b
                        ) = dm.arenas.param_exprs.nodes[Int(pl_pe_c.raw)]:
                            var pl_el_bound = TypeId.INVALID
                            var pl_el_fallback = TypeId.INVALID
                            var pl_cur_b = pl_base_b
                            var pl_res_tid_bc = pl_res_tid_b
                            var pl_hops_b = 0
                            while (
                                pl_hops_b < 8
                                and pl_cur_b.is_valid()
                                and Int(pl_cur_b.raw)
                                < len(dm.arenas.param_exprs.nodes)
                            ):
                                pl_hops_b += 1
                                var pl_n_b = dm.arenas.param_exprs.nodes[
                                    Int(pl_cur_b.raw)
                                ]
                                if case .struct_extract_named(
                                    se_in_b, se_msym_b, se_rt_b
                                ) = pl_n_b:
                                    var se_in_bc = se_in_b
                                    var se_msym_bc = se_msym_b
                                    var se_rt_bc = se_rt_b
                                    var se_el_b = _extract_struct_extract_named_typelist_elem_bound_ov(
                                        se_in_bc,
                                        se_msym_bc,
                                        se_rt_bc,
                                        solver,
                                        dm,
                                        diag,
                                        call_span,
                                    )
                                    if se_el_b.is_valid():
                                        pl_el_bound = se_el_b
                                        break
                                    pl_cur_b = se_in_bc
                                elif case .struct_extract(
                                    se_in_b, _, _
                                ) = pl_n_b:
                                    pl_cur_b = se_in_b
                                elif case .upcast(se_in_b, _) = pl_n_b:
                                    pl_cur_b = se_in_b
                                elif case .downcast(se_in_b, _) = pl_n_b:
                                    pl_cur_b = se_in_b
                                elif case .unpacked(se_in_b) = pl_n_b:
                                    pl_cur_b = se_in_b
                                elif case .value(
                                    .symbolic_param_expr(se_in_b)
                                ) = pl_n_b:
                                    pl_cur_b = se_in_b
                                elif case .value(
                                    .struct_val(_, sv_fsp_b)
                                ) = pl_n_b:
                                    var sv_fv_b = (
                                        dm.arenas.param_exprs.args_view(
                                            sv_fsp_b
                                        )
                                    )
                                    if len(sv_fv_b) == 1:
                                        pl_cur_b = sv_fv_b[0]
                                    else:
                                        break
                                elif case .param_list_concat(
                                    cspan_b, c_rt_b
                                ) = pl_n_b:
                                    var cv_b = dm.arenas.param_exprs.args_view(
                                        cspan_b
                                    )
                                    if len(cv_b) == 1:
                                        pl_cur_b = cv_b[0]
                                    else:
                                        if (
                                            c_rt_b.is_valid()
                                            and c_rt_b
                                            != dm.arenas.types.type_type()
                                        ):
                                            pl_el_bound = c_rt_b
                                        break
                                elif case .value(
                                    .param_list_val(el_t_u, el_sp_u)
                                ) = pl_n_b:
                                    var el_tc_u = pre_align_param(
                                        el_t_u, dm.arenas.types
                                    )
                                    var el_is_trait_u = False
                                    if el_tc_u.is_valid() and Int(
                                        el_tc_u.raw
                                    ) < Int(dm.arenas.types.count()):
                                        var el_tk_u = dm.arenas.types.get(
                                            el_tc_u
                                        ).kind
                                        if case .trait_type(_) = el_tk_u:
                                            el_is_trait_u = True
                                        elif case .trait_intersection(_) = (
                                            el_tk_u
                                        ):
                                            el_is_trait_u = True
                                    var ev_u = dm.arenas.param_exprs.args_view(
                                        el_sp_u
                                    )
                                    if len(ev_u) == 1:
                                        if (
                                            el_is_trait_u
                                            and not pl_el_fallback.is_valid()
                                        ):
                                            pl_el_fallback = el_tc_u
                                        pl_cur_b = ev_u[0]
                                    else:
                                        if el_is_trait_u:
                                            pl_el_bound = el_tc_u
                                        break
                                else:
                                    break
                            if pl_cur_b.is_valid() and Int(pl_cur_b.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                var pl_tid_b = TypeId.INVALID
                                var pl_pd_b = DeclId.INVALID
                                match dm.arenas.param_exprs.nodes[
                                    Int(pl_cur_b.raw)
                                ]:
                                    case .value(.type_val(tv_l)) | .type_param(
                                        tv_l, _
                                    ):
                                        var tv_lc = pre_align_param(
                                            tv_l, dm.arenas.types
                                        )
                                        if tv_lc.is_valid() and Int(
                                            tv_lc.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .type_projection(
                                                _, tp_md_l, _
                                            ) = dm.arenas.types.get(tv_lc).kind:
                                                var tp_md_lu = (
                                                    unwrap_import_decl_fast(
                                                        dm, tp_md_l
                                                    )
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    tp_md_lu
                                                ) and dm.arenas.decls.has_signature(
                                                    tp_md_lu
                                                ):
                                                    pl_tid_b = dm.arenas.decls.get_signature(
                                                        tp_md_lu
                                                    ).type_id
                                    case .param_decl_ref(pd_l, pt_l):
                                        pl_pd_b = unwrap_import_decl_fast(
                                            dm, pd_l
                                        )
                                        pl_tid_b = pt_l
                                    case .param_index_ref(d_l, idx_l, pt_l):
                                        pl_tid_b = pt_l
                                        var pi_own_l = (
                                            enc_decl if d_l
                                            == 0 else (
                                                enc_type if d_l
                                                == 1 else DeclId.INVALID
                                            )
                                        )
                                        if dm.arenas.decls.is_valid_id(
                                            pi_own_l
                                        ) and dm.arenas.decls.has_signature(
                                            pi_own_l
                                        ):
                                            var pi_pds_l = dm.arenas.decls.decl_ids_view(
                                                dm.arenas.decls.get_signature(
                                                    pi_own_l
                                                ).param_decls
                                            )
                                            if Int(idx_l) < len(pi_pds_l):
                                                pl_pd_b = (
                                                    unwrap_import_decl_fast(
                                                        dm, pi_pds_l[Int(idx_l)]
                                                    )
                                                )
                                    case .value(.param_list_val(el_t, _)):
                                        if not pl_el_bound.is_valid():
                                            pl_el_bound = el_t
                                    case .value(
                                        .struct_val(sv_t_l, _)
                                    ) | .value(.type_val(sv_t_l)) | .value(
                                        .singleton_val(sv_t_l)
                                    ) | .type_param(
                                        sv_t_l, _
                                    ):
                                        pl_tid_b = sv_t_l
                                    case _:
                                        pass
                                if (
                                    not pl_el_bound.is_valid()
                                    and dm.arenas.decls.is_valid_id(pl_pd_b)
                                    and dm.arenas.decls.get_entry(pl_pd_b).kind
                                    == DeclKind.alias_decl
                                ):
                                    var ast_el_pd = _extract_typelist_alias_elem_bound_from_ast_tr(
                                        dm, diag, pl_pd_b
                                    )
                                    if ast_el_pd.is_valid():
                                        pl_el_bound = ast_el_pd
                                if (
                                    not pl_el_bound.is_valid()
                                    and (
                                        not pl_tid_b.is_valid()
                                        or pl_tid_b
                                        == dm.arenas.types.type_type()
                                    )
                                    and dm.arenas.decls.is_valid_id(pl_pd_b)
                                    and dm.arenas.decls.has_signature(pl_pd_b)
                                ):
                                    pl_tid_b = dm.arenas.decls.get_signature(
                                        pl_pd_b
                                    ).type_id
                                if (
                                    not pl_el_bound.is_valid()
                                    and pl_tid_b.is_valid()
                                ):
                                    var pl_tc = pre_align_param(
                                        pl_tid_b, dm.arenas.types
                                    )
                                    if pl_tc.is_valid() and Int(
                                        pl_tc.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .meta_type(pl_tc_in) = (
                                            dm.arenas.types.get(pl_tc).kind
                                        ):
                                            pl_tc = pre_align_param(
                                                pl_tc_in, dm.arenas.types
                                            )
                                    if pl_tc.is_valid() and Int(
                                        pl_tc.raw
                                    ) < Int(dm.arenas.types.count()):
                                        var pl_tk = dm.arenas.types.get(
                                            pl_tc
                                        ).kind
                                        match pl_tk:
                                            case .type_projection(
                                                _, tp_md_b_raw, _
                                            ):
                                                var tp_md_bu = (
                                                    unwrap_import_decl_fast(
                                                        dm, tp_md_b_raw
                                                    )
                                                )
                                                if (
                                                    dm.arenas.decls.is_valid_id(
                                                        tp_md_bu
                                                    )
                                                    and dm.arenas.decls.get_entry(
                                                        tp_md_bu
                                                    ).kind
                                                    == DeclKind.alias_decl
                                                ):
                                                    var ast_el_tp = _extract_typelist_alias_elem_bound_from_ast_tr(
                                                        dm, diag, tp_md_bu
                                                    )
                                                    if ast_el_tp.is_valid():
                                                        pl_el_bound = ast_el_tp
                                            case .param_list_type(el_t2):
                                                pl_el_bound = el_t2
                                            case (
                                                .trait_type(_)
                                                | .trait_intersection(_)
                                            ):
                                                pl_el_bound = pl_tc
                                            case .some_trait(st_in_b):
                                                pl_el_bound = st_in_b
                                            case .param_decl_type(pd_in_b):
                                                var pd_in_u = (
                                                    unwrap_import_decl_fast(
                                                        dm, pd_in_b
                                                    )
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    pd_in_u
                                                ) and dm.arenas.decls.has_signature(
                                                    pd_in_u
                                                ):
                                                    var pd_in_st = pre_align_param(
                                                        dm.arenas.decls.get_signature(
                                                            pd_in_u
                                                        ).type_id,
                                                        dm.arenas.types,
                                                    )
                                                    if pd_in_st.is_valid() and Int(
                                                        pd_in_st.raw
                                                    ) < Int(
                                                        dm.arenas.types.count()
                                                    ):
                                                        if case .param_list_type(
                                                            el_t3
                                                        ) = dm.arenas.types.get(
                                                            pd_in_st
                                                        ).kind:
                                                            pl_el_bound = el_t3
                                                        else:
                                                            pl_el_bound = (
                                                                pd_in_st
                                                            )
                                            case .param_index_type(
                                                pi_d_b, pi_i_b
                                            ):
                                                var pi_own_b = (
                                                    enc_decl if pi_d_b
                                                    == 0 else (
                                                        enc_type if pi_d_b
                                                        == 1 else DeclId.INVALID
                                                    )
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    pi_own_b
                                                ) and dm.arenas.decls.has_signature(
                                                    pi_own_b
                                                ):
                                                    var pi_pds_b = dm.arenas.decls.decl_ids_view(
                                                        dm.arenas.decls.get_signature(
                                                            pi_own_b
                                                        ).param_decls
                                                    )
                                                    if Int(pi_i_b) < len(
                                                        pi_pds_b
                                                    ):
                                                        var pd_in_u2 = unwrap_import_decl_fast(
                                                            dm,
                                                            pi_pds_b[
                                                                Int(pi_i_b)
                                                            ],
                                                        )
                                                        if dm.arenas.decls.is_valid_id(
                                                            pd_in_u2
                                                        ) and dm.arenas.decls.has_signature(
                                                            pd_in_u2
                                                        ):
                                                            var pd_in_st2 = pre_align_param(
                                                                dm.arenas.decls.get_signature(
                                                                    pd_in_u2
                                                                ).type_id,
                                                                dm.arenas.types,
                                                            )
                                                            if pd_in_st2.is_valid() and Int(
                                                                pd_in_st2.raw
                                                            ) < Int(
                                                                dm.arenas.types.count()
                                                            ):
                                                                if case .param_list_type(
                                                                    el_t4
                                                                ) = dm.arenas.types.get(
                                                                    pd_in_st2
                                                                ).kind:
                                                                    pl_el_bound = (
                                                                        el_t4
                                                                    )
                                                                else:
                                                                    pl_el_bound = pd_in_st2
                                            case .struct_type(tl_sd_r, tl_psp):
                                                var tl_sd = (
                                                    unwrap_import_decl_fast(
                                                        dm, tl_sd_r
                                                    )
                                                )
                                                if (
                                                    dm.arenas.decls.is_valid_id(
                                                        tl_sd
                                                    )
                                                    and dm.is_std_package_decl(
                                                        tl_sd
                                                    )
                                                    and not tl_psp.is_empty()
                                                    and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                                        tl_sd,
                                                        dm.arenas.decls,
                                                        dm.arenas.interner,
                                                        StdSymbolKind.type_list,
                                                    )
                                                ):
                                                    var tl_pv = dm.arenas.types.param_slice_view(
                                                        tl_psp
                                                    )
                                                    if len(tl_pv) > 0:
                                                        var tl_p0 = unwrap_upcast_downcast_pe(
                                                            dm, tl_pv[0]
                                                        )
                                                        if tl_p0.is_valid() and Int(
                                                            tl_p0.raw
                                                        ) < len(
                                                            dm.arenas.param_exprs.nodes
                                                        ):
                                                            match dm.arenas.param_exprs.nodes[
                                                                Int(tl_p0.raw)
                                                            ]:
                                                                case .value(
                                                                    .type_val(
                                                                        tr_el
                                                                    )
                                                                ) | .value(
                                                                    .singleton_val(
                                                                        tr_el
                                                                    )
                                                                ) | .type_param(
                                                                    tr_el, _
                                                                ):
                                                                    pl_el_bound = (
                                                                        tr_el
                                                                    )
                                                                case .param_decl_ref(
                                                                    tr_pd_r, _
                                                                ):
                                                                    var tr_pdu = unwrap_import_decl_fast(
                                                                        dm,
                                                                        tr_pd_r,
                                                                    )
                                                                    if (
                                                                        dm.arenas.decls.is_valid_id(
                                                                            tr_pdu
                                                                        )
                                                                        and dm.arenas.decls.get_entry(
                                                                            tr_pdu
                                                                        ).kind
                                                                        == DeclKind.trait_decl
                                                                    ):
                                                                        pl_el_bound = dm.arenas.types.intern(
                                                                            TypeKind.trait_type(
                                                                                dm.arenas.traits.intern_simple(
                                                                                    tr_pdu
                                                                                )
                                                                            )
                                                                        )
                                                                    else:
                                                                        pl_el_bound = dm.arenas.types.intern(
                                                                            TypeKind.param_decl_type(
                                                                                tr_pd_r
                                                                            )
                                                                        )
                                                                case _:
                                                                    pass
                                            case _:
                                                pass
                            if (
                                not pl_el_bound.is_valid()
                                and pl_el_fallback.is_valid()
                            ):
                                pl_el_bound = pl_el_fallback
                            if (
                                not pl_el_bound.is_valid()
                                and pl_res_tid_bc.is_valid()
                                and pl_res_tid_bc != dm.arenas.types.type_type()
                            ):
                                pl_el_bound = pl_res_tid_bc
                            if pl_el_bound.is_valid():
                                var pl_bc = pre_align_param(
                                    pl_el_bound, dm.arenas.types
                                )
                                if pl_bc.is_valid() and Int(pl_bc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .meta_type(pl_mi) = (
                                        dm.arenas.types.get(pl_bc).kind
                                    ):
                                        pl_bc = pre_align_param(
                                            pl_mi, dm.arenas.types
                                        )
                                if pl_bc.is_valid() and Int(pl_bc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(pl_bc).kind:
                                        case .trait_type(pt_tr2):
                                            if pt_tr2.is_valid() and Int(
                                                pt_tr2.raw
                                            ) < Int(dm.arenas.traits.count()):
                                                var pt_td2u = (
                                                    unwrap_import_decl_fast(
                                                        dm,
                                                        dm.arenas.traits.get(
                                                            pt_tr2
                                                        ).decl,
                                                    )
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    pt_td2u
                                                ):
                                                    is_bounded_param_sym = True
                                                    eff_bound_check_tid = pl_bc
                                        case .trait_intersection(_):
                                            is_bounded_param_sym = True
                                            eff_bound_check_tid = pl_bc
                                        case _:
                                            pass
                case _:
                    pass
        if is_bounded_param_sym:
            var qres_bp = check_trait_conformance_sema(
                dm,
                diag,
                solver.eval_ctx,
                eff_bound_check_tid,
                q_trait,
                call_span,
                collect_details=False,
            )
            if (
                qres_bp.verdict != TriBool.yes
                and eff_bound_check_tid != eff_actual_tid
            ):
                qres_bp = check_trait_conformance_sema(
                    dm,
                    diag,
                    solver.eval_ctx,
                    eff_actual_tid,
                    q_trait,
                    call_span,
                    collect_details=False,
                )
            if qres_bp.verdict != TriBool.yes:
                return (
                    False,
                    _format_trait_not_impl_reason(
                        dm,
                        "argument",
                        _type_name_for_diag(
                            dm.arenas.types,
                            dm.arenas.decls,
                            dm.arenas.traits,
                            dm.arenas.interner,
                            eff_actual_tid,
                        ),
                        q_trait,
                    ),
                )
        if not is_nominal_struct_sym:
            return (True, String(""))
    var actual_tid_eff = eff_actual_tid
    if _ov_trait_is_std_indexer(dm, q_trait) and _simd_fails_indexer_constraint(
        dm, actual_tid_eff
    ):
        return (
            False,
            String(
                "argument type '",
                _type_name_for_diag(
                    dm.arenas.types,
                    dm.arenas.decls,
                    dm.arenas.traits,
                    dm.arenas.interner,
                    actual_tid_eff,
                ),
                "' cannot be used as an 'Indexer'",
            ),
        )
    var qres = check_trait_conformance_sema(
        dm,
        diag,
        solver.eval_ctx,
        actual_tid_eff,
        q_trait,
        call_span,
        collect_details=True,
    )
    var qres_unproven_cond = (
        qres.verdict == TriBool.unknown
        and not qres.failing_constraints.is_empty()
    )
    if qres.verdict == TriBool.no or qres_unproven_cond:
        var mat_tid = _materialize_nm_literal_for_bound(
            actual_tid, solver, dm, diag, call_span
        )
        if mat_tid.is_valid():
            if _ov_trait_is_std_indexer(
                dm, q_trait
            ) and _simd_fails_indexer_constraint(dm, mat_tid):
                return (
                    False,
                    String(
                        "argument type '",
                        _type_name_for_diag(
                            dm.arenas.types,
                            dm.arenas.decls,
                            dm.arenas.traits,
                            dm.arenas.interner,
                            actual_tid,
                        ),
                        "' cannot be used as an 'Indexer'",
                    ),
                )
            var qres2 = check_trait_conformance_sema(
                dm,
                diag,
                solver.eval_ctx,
                mat_tid,
                q_trait,
                call_span,
                collect_details=True,
            )
            if qres2.verdict == TriBool.yes or (
                qres2.verdict == TriBool.unknown
                and qres2.failing_constraints.is_empty()
            ):
                return (True, String(""))
        # If a `.mojoc` struct has 0 decoded conformances and the trait is
        # also from `.mojoc` (e.g. cross-package `layout.mojoc` / `max.mojoc`),
        # do not emit a false positive from undecoded `.mojoc` conformances.
        var skip_undecoded_mojoc = False
        var act_c = pre_align_param(actual_tid, dm.arenas.types)
        if act_c.is_valid() and Int(act_c.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(a_sd_raw, _) = dm.arenas.types.get(act_c).kind:
                var a_sd = unwrap_import_decl_fast(dm, a_sd_raw)
                if (
                    dm.arenas.decls.is_valid_id(a_sd)
                    and dm.arenas.decls.get_entry(a_sd).source_kind
                    == DeclOriginSource.mojoc_bytecode
                    and (
                        not dm.arenas.decls.has_signature(a_sd)
                        or dm.arenas.decls.get_signature(
                            a_sd
                        ).conformances.is_empty()
                    )
                ):
                    var qt_c = pre_align_param(q_trait, dm.arenas.types)
                    if qt_c.is_valid() and Int(qt_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .trait_type(qtr) = dm.arenas.types.get(
                            qt_c
                        ).kind:
                            if qtr.is_valid() and Int(qtr.raw) < Int(
                                dm.arenas.traits.count()
                            ):
                                var qtd = dm.arenas.traits.get(qtr).decl
                                if (
                                    dm.arenas.decls.is_valid_id(qtd)
                                    and dm.arenas.decls.get_entry(
                                        qtd
                                    ).source_kind
                                    != DeclOriginSource.mojo_source
                                ):
                                    skip_undecoded_mojoc = True
                        elif case .trait_intersection(qt_span) = (
                            dm.arenas.types.get(qt_c).kind
                        ):
                            var qtv = dm.arenas.types.trait_ref_slice_view(
                                qt_span
                            )
                            var every_precompiled_trait = len(qtv) > 0
                            for qti in range(len(qtv)):
                                var qtr_i = qtv[qti]
                                if not qtr_i.is_valid() or Int(
                                    qtr_i.raw
                                ) >= Int(dm.arenas.traits.count()):
                                    every_precompiled_trait = False
                                    break
                                var qtd_i = dm.arenas.traits.get(qtr_i).decl
                                if (
                                    not dm.arenas.decls.is_valid_id(qtd_i)
                                    or dm.arenas.decls.get_entry(
                                        qtd_i
                                    ).source_kind
                                    == DeclOriginSource.mojo_source
                                ):
                                    every_precompiled_trait = False
                                    break
                            if every_precompiled_trait:
                                skip_undecoded_mojoc = True
        if skip_undecoded_mojoc:
            return (True, String(""))
        return (
            False,
            _format_trait_not_impl_reason(
                dm,
                "argument type",
                _format_type_for_diag_rich(dm, actual_tid),
                q_trait,
            ),
        )
    return (True, String(""))


def _extract_variadic_type_list_elems(
    dm: DeclMaterializer, pe: ParamExprId, depth: Int = 0
) -> List[ParamExprId]:
    """Snapshots bound concrete element `ParamExprId`s from a variadic type-list
    `ParamExprId` (`param_list_val`, `param_list_concat`)."""
    if depth > 64:
        return List[ParamExprId]()
    var unwrapped = _unwrap_pe_for_bound(dm, pe)
    if not unwrapped.is_valid() or Int(unwrapped.raw) >= len(
        dm.arenas.param_exprs.nodes
    ):
        return List[ParamExprId]()
    match dm.arenas.param_exprs.nodes[Int(unwrapped.raw)]:
        case .value(.param_list_val(_, sp)):
            return dm.arenas.param_exprs._snapshot_args(sp)
        case .param_list_concat(sp, _):
            var out = List[ParamExprId]()
            var parts = dm.arenas.param_exprs._snapshot_args(sp)
            for pi in range(len(parts)):
                var sub = _extract_variadic_type_list_elems(
                    dm, parts[pi], depth + 1
                )
                if len(sub) > 0:
                    for si in range(len(sub)):
                        out.append(sub[si])
                else:
                    out.append(parts[pi])
            return out^
        case _:
            return List[ParamExprId]()


def _origin_is_concrete_ground_for_bounds_cache(
    origins: OriginArena, oid_in: OriginId
) -> Bool:
    """Returns True strictly when `oid_in` is a ground concrete origin with no
    parametric mutability or symbolic origin parameter references."""
    if not oid_in.is_valid() or Int(oid_in.raw) >= Int(origins.count()):
        return False
    var work = List[OriginId]()
    var seen = Set[OriginId]()
    work.append(oid_in)
    while len(work) > 0:
        var cur = work.pop()
        if not cur.is_valid() or Int(cur.raw) >= Int(origins.count()):
            return False
        if cur in seen:
            continue
        seen.add(cur)
        match origins.get(cur):
            case (
                .static_origin(m)
                | .comptime_origin(m)
                | .any_origin(m)
                | .untracked_origin(m)
            ):
                if case .parametric(_) = m:
                    return False
            case .origin_mut_cast(m, base) | .origin_subtree(
                base, m
            ) | .origin_field(base, _, _, m) | .interior_origin(base, _, m):
                if case .parametric(_) = m:
                    return False
                work.append(base)
            case .origin_element(_, _, _):
                return False
            case .origin_union(span, m):
                if case .parametric(_) = m:
                    return False
                var members = origins.snapshot_union_ids(span)
                for i in range(len(members)):
                    work.append(members[i])
            case _:
                return False
    return True


def _is_concrete_scalar_type_for_bounds_cache(
    dm: DeclMaterializer, tv: TypeId
) -> Bool:
    """Conservative ground-type check for scalar `PValue` type annotations."""
    if not tv.is_valid():
        return True
    var ct = pre_align_param(tv, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .mlir_index_type()
            | .mlir_int_type(_, _)
            | .pop_int_literal_type()
            | .pop_float_literal_type()
            | .dtype_type()
            | .string_type()
            | .none_type()
        ):
            return True
        case .struct_type(sd, pspan):
            var sd_u = unwrap_import_decl_fast(dm, sd)
            return (
                pspan.is_empty()
                and dm.arenas.decls.is_valid_id(sd)
                and not dm.arenas.decls.get_entry(sd).is_erroneous
                and dm.arenas.decls.is_valid_id(sd_u)
                and not dm.arenas.decls.get_entry(sd_u).is_erroneous
            )
        case .simd_type(dt_e, sz_e):
            if (
                not dt_e.is_valid()
                or Int(dt_e.raw) >= len(dm.arenas.param_exprs.nodes)
                or not sz_e.is_valid()
                or Int(sz_e.raw) >= len(dm.arenas.param_exprs.nodes)
            ):
                return False
            var dt_ok = False
            if case .value(.dtype_val(_)) = dm.arenas.param_exprs.nodes[
                Int(dt_e.raw)
            ]:
                dt_ok = True
            if not dt_ok:
                return False
            if case .value(.int_val(_, iv_t)) = dm.arenas.param_exprs.nodes[
                Int(sz_e.raw)
            ]:
                if not iv_t.is_valid():
                    return True
                var ivc = pre_align_param(iv_t, dm.arenas.types)
                if not ivc.is_valid() or Int(ivc.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    return False
                match dm.arenas.types.get(ivc).kind:
                    case (
                        .mlir_index_type()
                        | .mlir_int_type(_, _)
                        | .pop_int_literal_type()
                    ):
                        return True
                    case .struct_type(isd, ipspan):
                        var isd_u = unwrap_import_decl_fast(dm, isd)
                        return (
                            ipspan.is_empty()
                            and dm.arenas.decls.is_valid_id(isd)
                            and not dm.arenas.decls.get_entry(isd).is_erroneous
                            and dm.arenas.decls.is_valid_id(isd_u)
                            and not dm.arenas.decls.get_entry(
                                isd_u
                            ).is_erroneous
                        )
                    case _:
                        return False
            return False
        case _:
            return False


def _is_concrete_scalar_pe_for_bounds_cache(
    dm: DeclMaterializer, pe: ParamExprId
) -> Bool:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.int_val(_, tv)) | .value(.bigint_val(_, _, tv)) | .value(
            .float_val(_, tv)
        ):
            return _is_concrete_scalar_type_for_bounds_cache(dm, tv)
        case .value(.bool_val(_)) | .value(.dtype_val(_)):
            return True
        case _:
            return False


@inline(.never)
def _make_overload_set_fn_gen_pval(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    efd: DeclId,
    receiver_type: TypeId,
    call_span: FileSpan,
) -> Tuple[PValue, SliceSpan]:
    if receiver_type.is_valid():
        var rt = pre_align_param(receiver_type, dm.arenas.types)
        if rt.is_valid() and Int(rt.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(rsd_raw, rpspan) = dm.arenas.types.get(
                rt
            ).kind:
                if not rpspan.is_empty():
                    var rsd_raw_c = rsd_raw
                    var rpspan_c = rpspan
                    var rsd = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, rsd_raw_c, call_span
                    )
                    var p_raw = dm.arenas.decls.get_entry(efd).parent_decl
                    var pdecl = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, p_raw, call_span
                    )
                    var matches = rsd == pdecl
                    if (
                        not matches
                        and dm.arenas.decls.is_valid_id(pdecl)
                        and dm.arenas.decls.get_entry(pdecl).kind
                        == DeclKind.extension_decl
                    ):
                        if case .some(etid) = dm.extension_target_type.get(
                            pdecl
                        ):
                            var ect = pre_align_param(etid, dm.arenas.types)
                            if ect.is_valid() and Int(ect.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(
                                    esd_r, _
                                ) = dm.arenas.types.get(ect).kind:
                                    var esd_raw_c = esd_r
                                    if (
                                        _unwrap_import_decl_for_param_inf(
                                            dm,
                                            diag,
                                            solver,
                                            esd_raw_c,
                                            call_span,
                                        )
                                        == rsd
                                    ):
                                        matches = True
                    if matches:
                        var canon_rt = (
                            rt if rsd
                            == rsd_raw_c else dm.arenas.types.intern(
                                TypeKind.struct_type(rsd, rpspan_c)
                            )
                        )
                        var opes: List[ParamExprId] = [
                            dm.arenas.param_exprs.make_enclosing_struct_ctx(
                                canon_rt
                            )
                        ]
                        var bsp = dm.arenas.param_exprs.push_args(ImmSpan(opes))
                        return (PValue.generator_val(efd, bsp), bsp)
    return (PValue.generator_val(efd, SliceSpan.EMPTY), SliceSpan.EMPTY)


def _build_overload_fn_cvalue_op(
    efd: DeclId,
    self_result_type: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Optional[AnyValuePayload]:
    if not dm.arenas.decls.is_valid_id(efd):
        return None
    if not dm.arenas.decls.has_signature(efd):
        try:
            _ = solver.materialize_decl_sig(dm, diag, efd, call_span)
        except:
            pass
    if not dm.arenas.decls.has_signature(efd):
        return None
    var gen_info = _make_overload_set_fn_gen_pval(
        dm, diag, solver, efd, self_result_type, call_span
    )
    var eft = dm.arenas.decls.get_signature(efd).type_id
    if not gen_info[1].is_empty():
        var _sp_tmp_diag = diag.begin_spec_scope()
        var sp_eft = _specialize_gen_fn_sig_type(
            efd, gen_info[1], dm, diag, call_span
        )
        diag.end_spec_scope_rollback(_sp_tmp_diag)
        if sp_eft.is_valid():
            eft = sp_eft
    var ecvi = solver.m4.push_cvalue(
        CValue(
            eft,
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            Optional[PValue](gen_info[0]),
        )
    )
    return AnyValuePayload.cvalue_idx(ecvi)


def _normalize_single_fn_explicit_ops(
    explicit_param_operands: ImmSpan[CallOperand, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    pspecs: ImmSpan[M3FnParamSpec, _],
) -> List[CallOperand]:
    """Normalizes single-fn `overload_set` explicit parameter operands (e.g.
    `def_function[f]`, `FnWrap[Int, String, itos]()`) AND disambiguates
    multi-overload `overload_set` explicit parameter operands (`FnWrap[ov]()`)
    when a unique overload matches the target parameter's `fn_type` bound.
    """
    var out = List[CallOperand](capacity=len(explicit_param_operands))
    var pos_spec_idx = 0
    for eoi in range(len(explicit_param_operands)):
        var eop = explicit_param_operands[eoi].copy()
        var target_bound_t = TypeId.INVALID
        if len(pspecs) > 0:
            if eop.keyword_sym != 0:
                for pi in range(len(pspecs)):
                    if pspecs[pi].base.name_sym == eop.keyword_sym:
                        target_bound_t = pspecs[pi].base.type_id
                        break
            else:
                while (
                    pos_spec_idx < len(pspecs)
                    and pspecs[pos_spec_idx].passing_mode
                    == ParamPassingMode.infer_only
                ):
                    pos_spec_idx += 1
                if pos_spec_idx < len(pspecs):
                    target_bound_t = pspecs[pos_spec_idx].base.type_id
                    pos_spec_idx += 1
        if case .uvalue(.overload_set(eos_idx)) = eop.value:
            if Int(eos_idx) < len(solver.m4.overload_sets):
                var eos = solver.m4.overload_sets[Int(eos_idx)].copy()
                var edv = eos.fn_decls.view(ImmSpan(solver.m4.decl_pool))
                if len(edv) == 1:
                    var efd = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, edv[0], call_span
                    )
                    if case .some(av_p) = _build_overload_fn_cvalue_op(
                        efd, eos.self_result_type, solver, dm, diag, call_span
                    ):
                        eop.value = av_p
                elif len(edv) > 1 and target_bound_t.is_valid():
                    var b_fn_tid = TypeId.INVALID
                    var bt_c = pre_align_param(target_bound_t, dm.arenas.types)
                    if bt_c.is_valid() and Int(bt_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if _unpack_fn_or_generator_sig(dm.arenas.types, bt_c):
                            b_fn_tid = bt_c
                        elif case .some(ct_bt) = _unwrap_closure_trait_fn_type(
                            dm, bt_c
                        ):
                            b_fn_tid = ct_bt
                    if b_fn_tid.is_valid():
                        var bf_unp = _unpack_fn_or_generator_sig(
                            dm.arenas.types, b_fn_tid
                        )
                        var b_is_param = not bf_unp.value()[
                            0
                        ].is_empty() if bf_unp else False
                        var unique_fd = DeclId.INVALID
                        var match_cnt = 0
                        var edv_snap = List[DeclId](capacity=len(edv))
                        for k in range(len(edv)):
                            edv_snap.append(edv[k])
                        for k in range(len(edv_snap)):
                            var cfd = _unwrap_import_decl_for_param_inf(
                                dm, diag, solver, edv_snap[k], call_span
                            )
                            if not dm.arenas.decls.is_valid_id(cfd):
                                continue
                            if not dm.arenas.decls.has_signature(cfd):
                                try:
                                    _ = solver.materialize_decl_sig(
                                        dm, diag, cfd, call_span
                                    )
                                except:
                                    pass
                            if not dm.arenas.decls.has_signature(cfd):
                                continue
                            var gen_k = _make_overload_set_fn_gen_pval(
                                dm,
                                diag,
                                solver,
                                cfd,
                                eos.self_result_type,
                                call_span,
                            )
                            var cft = dm.arenas.decls.get_signature(cfd).type_id
                            if not gen_k[1].is_empty():
                                var _sp_tmp_d2 = diag.begin_spec_scope()
                                var sp_cft = _specialize_gen_fn_sig_type(
                                    cfd, gen_k[1], dm, diag, call_span
                                )
                                diag.end_spec_scope_rollback(_sp_tmp_d2)
                                if sp_cft.is_valid():
                                    cft = sp_cft
                            var cf_unp = _unpack_fn_or_generator_sig(
                                dm.arenas.types, cft
                            )
                            if not cf_unp:
                                continue
                            var cand_ok: Bool
                            if not cf_unp.value()[0].is_empty() or b_is_param:
                                cand_ok = _parametric_fn_types_compat_for_bound(
                                    cft, b_fn_tid, solver, dm, diag, call_span
                                )
                            else:
                                cand_ok = fn_types_structurally_compatible(
                                    cft,
                                    b_fn_tid,
                                    solver,
                                    dm,
                                    diag,
                                    call_span,
                                    allow_conv_widen=True,
                                )
                            if cand_ok:
                                unique_fd = cfd
                                match_cnt += 1
                        if match_cnt == 1 and unique_fd.is_valid():
                            if case .some(av_p) = _build_overload_fn_cvalue_op(
                                unique_fd,
                                eos.self_result_type,
                                solver,
                                dm,
                                diag,
                                call_span,
                            ):
                                eop.value = av_p
        out.append(eop^)
    return out^


def _eval_bool_alias_ast_with_conforms_to(
    ast_idx: UInt32,
    eid: ExprId,
    scope: ScopeId,
    arg_tids: Dict[UInt32, TypeId],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int = 0,
) -> Optional[Bool]:
    """Evaluates boolean parametric alias AST expressions containing `conforms_to`
    and `if_else` (e.g. `is_trivially_deinitable[T]`, `is_trivially_copyable[T]`,
    `is_trivially_movable[T]`) using full Phase 3 `check_trait_conformance_sema`
    for both concrete and trait-bounded symbolic types."""
    if depth > 12 or not eid.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return None
    var cur = dm.files.asts[Int(ast_idx)].unwrap_parens(eid)
    if not cur.is_valid():
        return None
    var ek = dm.files.asts[Int(ast_idx)].get_expr(cur).kind
    match ek:
        case .bool_lit(bv):
            return bv
        case .unary_op(uop, inner_e):
            if uop == AstUnaryOp.bool_not:
                if case .some(iv) = _eval_bool_alias_ast_with_conforms_to(
                    ast_idx,
                    inner_e,
                    scope,
                    arg_tids,
                    solver,
                    dm,
                    diag,
                    call_span,
                    depth + 1,
                ):
                    return not iv
            return None
        case .binary_op(bop, lhs_e, rhs_e):
            if bop == AstBinaryOp.bool_and:
                var lv = _eval_bool_alias_ast_with_conforms_to(
                    ast_idx,
                    lhs_e,
                    scope,
                    arg_tids,
                    solver,
                    dm,
                    diag,
                    call_span,
                    depth + 1,
                )
                if case .some(lb) = lv:
                    if not lb:
                        return False
                    return _eval_bool_alias_ast_with_conforms_to(
                        ast_idx,
                        rhs_e,
                        scope,
                        arg_tids,
                        solver,
                        dm,
                        diag,
                        call_span,
                        depth + 1,
                    )
                return None
            if bop == AstBinaryOp.bool_or:
                var lv = _eval_bool_alias_ast_with_conforms_to(
                    ast_idx,
                    lhs_e,
                    scope,
                    arg_tids,
                    solver,
                    dm,
                    diag,
                    call_span,
                    depth + 1,
                )
                if case .some(lb) = lv:
                    if lb:
                        return True
                    return _eval_bool_alias_ast_with_conforms_to(
                        ast_idx,
                        rhs_e,
                        scope,
                        arg_tids,
                        solver,
                        dm,
                        diag,
                        call_span,
                        depth + 1,
                    )
                return None
            return None
        case .if_else(then_e, cond_e, else_e):
            var cv = _eval_bool_alias_ast_with_conforms_to(
                ast_idx,
                cond_e,
                scope,
                arg_tids,
                solver,
                dm,
                diag,
                call_span,
                depth + 1,
            )
            if case .some(cb) = cv:
                return _eval_bool_alias_ast_with_conforms_to(
                    ast_idx,
                    then_e if cb else else_e,
                    scope,
                    arg_tids,
                    solver,
                    dm,
                    diag,
                    call_span,
                    depth + 1,
                )
            return None
        case .magic_call(mkind, args_sp):
            if mkind != AstMagicKind.magic_conforms_to:
                return None
            var av_m = dm.files.asts[Int(ast_idx)].view_call_args(args_sp)
            if len(av_m) != 2:
                return None
            var a0_e = av_m[0].value
            var a1_e = av_m[1].value
            return _eval_conforms_to_ast_pair(
                ast_idx,
                a0_e,
                a1_e,
                scope,
                arg_tids,
                solver,
                dm,
                diag,
                call_span,
            )
        case .call(callee_e, args_sp):
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee_e)
            if not cu.is_valid():
                return None
            if case .decl_ref(csym, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(cu).kind
            ):
                if dm.arenas.interner.resolve_ref(csym) == "conforms_to":
                    var av_c = dm.files.asts[Int(ast_idx)].view_call_args(
                        args_sp
                    )
                    if len(av_c) == 2:
                        var a0_e = av_c[0].value
                        var a1_e = av_c[1].value
                        return _eval_conforms_to_ast_pair(
                            ast_idx,
                            a0_e,
                            a1_e,
                            scope,
                            arg_tids,
                            solver,
                            dm,
                            diag,
                            call_span,
                        )
            return None
        case _:
            return None


def _eval_conforms_to_ast_pair(
    ast_idx: UInt32,
    a0_e: ExprId,
    a1_e: ExprId,
    scope: ScopeId,
    arg_tids: Dict[UInt32, TypeId],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Optional[Bool]:
    var a0u = dm.files.asts[Int(ast_idx)].unwrap_parens(a0_e)
    var a1u = dm.files.asts[Int(ast_idx)].unwrap_parens(a1_e)
    if not a0u.is_valid() or not a1u.is_valid():
        return None
    var target_tid = TypeId.INVALID
    if case .decl_ref(t_sym, _) = (
        dm.files.asts[Int(ast_idx)].get_expr(a0u).kind
    ):
        if case .some(bt) = arg_tids.find(t_sym):
            target_tid = bt
    if not target_tid.is_valid():
        return None
    var tr_tid = TypeId.INVALID
    if case .decl_ref(tr_sym, _) = (
        dm.files.asts[Int(ast_idx)].get_expr(a1u).kind
    ):
        var tr_hits = dm.arenas.scopes.lookup_lexical(scope, tr_sym)
        if len(tr_hits) == 0:
            tr_hits = dm.lookup_prelude_symbol(diag, tr_sym)
        for hi in range(len(tr_hits)):
            var hd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, tr_hits[hi], call_span
            )
            if (
                dm.arenas.decls.is_valid_id(hd)
                and dm.arenas.decls.get_entry(hd).kind == DeclKind.trait_decl
            ):
                var tref = dm.arenas.traits.intern_simple(hd)
                tr_tid = dm.arenas.types.intern(TypeKind.trait_type(tref))
                break
    if not tr_tid.is_valid():
        return None
    var is_sym_t = _is_symbolic_type_for_bound_cached(dm, target_tid, solver)
    var _sp_ct = diag.begin_spec_scope()
    var qres = check_trait_conformance_sema(
        dm, diag, solver.eval_ctx, target_tid, tr_tid, call_span
    )
    diag.end_spec_scope_rollback(_sp_ct)
    if qres.verdict == TriBool.yes:
        return True
    if not is_sym_t and qres.verdict == TriBool.no:
        return False
    return None


def _fold_where_conforms_to_sema(
    prop: ParamExprId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int = 0,
) -> ParamExprId:
    """Evaluates `ParamExprNode.type_conforms_to_trait` inside `where` clauses via
    `check_trait_conformance_sema` (which registers struct/injected conformances)
    so `discharge_constraint_list` never sees false `TriBool.unknown` or `TriBool.no`.
    """
    if (
        depth > 16
        or not prop.is_valid()
        or Int(prop.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return prop
    var node = dm.arenas.param_exprs.nodes[Int(prop.raw)]
    match node:
        case .type_conforms_to_trait(target_e, tref) | .is_refined_type(
            target_e, tref
        ):
            var target_u = _unwrap_pe_for_bound(dm, target_e)
            if target_u.is_valid() and Int(target_u.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.param_list_val(_, pl_esp)) = (
                    dm.arenas.param_exprs.nodes[Int(target_u.raw)]
                ):
                    var pl_els = dm.arenas.param_exprs._snapshot_args(pl_esp)
                    var tr_tid = dm.arenas.types.intern(
                        TypeKind.trait_type(tref)
                    )
                    var pl_acc = TriBool.yes
                    for pli in range(len(pl_els)):
                        var el_tid = _extract_concrete_type_from_pe(
                            dm, pl_els[pli]
                        )
                        if not el_tid.is_valid():
                            var ep_u = _unwrap_pe_for_bound(dm, pl_els[pli])
                            if ep_u.is_valid() and Int(ep_u.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(ep_u.raw)
                                ]:
                                    case .param_decl_ref(epd, _):
                                        el_tid = dm.arenas.types.intern(
                                            TypeKind.param_decl_type(epd)
                                        )
                                    case .param_index_ref(ed, ei, _):
                                        el_tid = dm.arenas.types.intern(
                                            TypeKind.param_index_type(ed, ei)
                                        )
                                    case _:
                                        pass
                        if not el_tid.is_valid():
                            pl_acc = pl_acc.logical_and(TriBool.unknown)
                            continue
                        var el_q = check_trait_conformance_sema(
                            dm, diag, solver.eval_ctx, el_tid, tr_tid, call_span
                        )
                        pl_acc = pl_acc.logical_and(el_q.verdict)
                        if pl_acc == TriBool.no:
                            return dm.arenas.param_exprs.make_bool(False)
                    if pl_acc == TriBool.yes:
                        return dm.arenas.param_exprs.make_bool(True)
                    return prop
            var tid = _extract_concrete_type_from_pe(dm, target_e)
            if tid.is_valid():
                var tid_r = resolve_type_projection_sema(
                    resolve_mojo_source_struct_type_projection(tid, dm, diag),
                    solver,
                    dm,
                    diag,
                    call_span,
                )
                if tid_r.is_valid():
                    tid = tid_r
            if tid.is_valid():
                var is_sym_t = _is_symbolic_type_for_bound_cached(
                    dm, tid, solver
                )
                var tr_tid = dm.arenas.types.intern(TypeKind.trait_type(tref))
                var qres = check_trait_conformance_sema(
                    dm, diag, solver.eval_ctx, tid, tr_tid, call_span
                )
                if qres.verdict == TriBool.yes:
                    return dm.arenas.param_exprs.make_bool(True)
                if not is_sym_t and qres.verdict == TriBool.no:
                    return dm.arenas.param_exprs.make_bool(False)
            return prop
        case .apply(app_c_f, app_args_f, _):
            # Fold concrete `mojo_source` parametric boolean aliases (e.g.
            # `is_trivially_deinitable[UInt8]`, `is_trivially_copyable[Int]`).
            var app_cu = _unwrap_pe_for_bound(dm, app_c_f)
            if app_cu.is_valid() and Int(app_cu.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var cal_d_raw = DeclId.INVALID
                match dm.arenas.param_exprs.nodes[Int(app_cu.raw)]:
                    case .param_decl_ref(cd_f, _) | .value(
                        .generator_val(cd_f, _)
                    ):
                        cal_d_raw = cd_f
                    case _:
                        pass
                var cal_d = unwrap_import_decl_fast(dm, cal_d_raw)
                if dm.arenas.decls.is_valid_id(cal_d):
                    var cal_ent = dm.arenas.decls.get_entry(cal_d).copy()
                    if (
                        cal_ent.kind == DeclKind.alias_decl
                        and cal_ent.source_kind == DeclOriginSource.mojo_source
                        and not cal_ent.is_erroneous
                        and dm.arenas.decls.has_signature(cal_d)
                    ):
                        if case .some(cal_ref) = dm.decl_ast_ref.find(cal_d):
                            var cfid = cal_ref[0]
                            var csid = cal_ref[1]
                            if dm.files.has_file(cfid):
                                var cai = dm.files.entries[
                                    Int(cfid.raw)
                                ].ast_idx
                                if cai != 0xFFFF_FFFF and Int(cai) < len(
                                    dm.files.asts
                                ):
                                    if case .comptime_decl(ccdi) = (
                                        dm.files.asts[Int(cai)]
                                        .get_stmt(csid)
                                        .kind
                                    ):
                                        var ccd = dm.files.asts[
                                            Int(cai)
                                        ].get_comptime_decl(ccdi)
                                        if ccd.init_expr.is_valid():
                                            var c_pds_v = dm.arenas.decls.decl_ids_view(
                                                dm.arenas.decls.get_signature(
                                                    cal_d
                                                ).param_decls
                                            )
                                            var c_pds = List[DeclId](
                                                capacity=len(c_pds_v)
                                            )
                                            for cpi_f in range(len(c_pds_v)):
                                                c_pds.append(c_pds_v[cpi_f])
                                            var c_av = dm.arenas.param_exprs._snapshot_args(
                                                app_args_f
                                            )
                                            if len(c_pds) > 0 and len(
                                                c_av
                                            ) == len(c_pds):
                                                # First try Phase-3 conformance-aware boolean AST fold
                                                # (handles `is_trivially_deinitable[T]`, `is_trivially_copyable[T]`,
                                                # `is_trivially_movable[T]` for concrete AND trait-bounded symbolic `T`).
                                                var arg_tids_f = Dict[
                                                    UInt32, TypeId
                                                ]()
                                                for ci_t in range(len(c_pds)):
                                                    var c_psym_t = dm.arenas.decls.get_entry(
                                                        c_pds[ci_t]
                                                    ).name_sym
                                                    if c_psym_t == 0:
                                                        continue
                                                    var av_rt = resolve_mojo_source_alias_refs_in_pe(
                                                        dm, diag, c_av[ci_t]
                                                    )
                                                    var atid_t = _extract_concrete_type_from_pe(
                                                        dm, av_rt
                                                    )
                                                    if (
                                                        not atid_t.is_valid()
                                                        and av_rt.is_valid()
                                                        and Int(av_rt.raw)
                                                        < len(
                                                            dm.arenas.param_exprs.nodes
                                                        )
                                                    ):
                                                        match dm.arenas.param_exprs.nodes[
                                                            Int(av_rt.raw)
                                                        ]:
                                                            case .param_decl_ref(
                                                                pd_at, _
                                                            ):
                                                                atid_t = dm.arenas.types.intern(
                                                                    TypeKind.param_decl_type(
                                                                        pd_at
                                                                    )
                                                                )
                                                            case .param_index_ref(
                                                                d_at, i_at, _
                                                            ):
                                                                atid_t = dm.arenas.types.intern(
                                                                    TypeKind.param_index_type(
                                                                        d_at,
                                                                        i_at,
                                                                    )
                                                                )
                                                            case _:
                                                                atid_t = dm.arenas.types.intern(
                                                                    TypeKind.type_projection(
                                                                        TypeId.INVALID,
                                                                        DeclId.INVALID,
                                                                        av_rt,
                                                                    )
                                                                )
                                                    if atid_t.is_valid():
                                                        var atid_res = resolve_type_projection_sema(
                                                            resolve_mojo_source_struct_type_projection(
                                                                atid_t, dm, diag
                                                            ),
                                                            solver,
                                                            dm,
                                                            diag,
                                                            call_span,
                                                        )
                                                        if atid_res.is_valid():
                                                            atid_t = atid_res
                                                        arg_tids_f[
                                                            c_psym_t
                                                        ] = atid_t
                                                if len(arg_tids_f) > 0:
                                                    if case .some(ct_bv_f) = (
                                                        _eval_bool_alias_ast_with_conforms_to(
                                                            cai,
                                                            ccd.init_expr,
                                                            cal_ent.scope,
                                                            arg_tids_f,
                                                            solver,
                                                            dm,
                                                            diag,
                                                            call_span,
                                                        )
                                                    ):
                                                        return dm.arenas.param_exprs.make_bool(
                                                            ct_bv_f
                                                        )
                                                var tmp_ctx_f = EvalContext(
                                                    EvalBudget.default_checker(),
                                                    WhereAssumptionSet.empty(),
                                                )
                                                var tmp_cf_f = ComptimeCFContext(
                                                    DefinesTable(),
                                                    _get_host_target_descriptor(),
                                                )
                                                var sp_f = (
                                                    tmp_ctx_f.begin_speculative_diags()
                                                )
                                                var af_f = (
                                                    tmp_ctx_f.push_frame()
                                                )
                                                var all_c_bound = True
                                                for ci_f in range(len(c_pds)):
                                                    var av_r = resolve_mojo_source_alias_refs_in_pe(
                                                        dm, diag, c_av[ci_f]
                                                    )
                                                    var pv_f = _pe_to_eval_pvalue_for_where(
                                                        av_r,
                                                        tmp_ctx_f,
                                                        tmp_cf_f,
                                                        dm,
                                                        diag,
                                                        call_span,
                                                    )
                                                    if case .symbolic_param_expr(
                                                        _
                                                    ) = pv_f:
                                                        all_c_bound = False
                                                        break
                                                    if case .type_val(
                                                        tv_f
                                                    ) = pv_f:
                                                        if _is_symbolic_type_for_bound_cached(
                                                            dm, tv_f, solver
                                                        ):
                                                            all_c_bound = False
                                                            break
                                                    tmp_ctx_f.bind_decl(
                                                        c_pds[ci_f], pv_f
                                                    )
                                                    var c_psym = dm.arenas.decls.get_entry(
                                                        c_pds[ci_f]
                                                    ).name_sym
                                                    if c_psym != 0:
                                                        tmp_ctx_f.bind_local(
                                                            c_psym, pv_f
                                                        )
                                                if all_c_bound:
                                                    var ev_f = eval_comptime_ast_expr(
                                                        cfid,
                                                        cai,
                                                        ccd.init_expr,
                                                        cal_ent.scope,
                                                        dm,
                                                        diag,
                                                        tmp_ctx_f,
                                                        tmp_cf_f,
                                                        require_comptime=True,
                                                    )
                                                    tmp_ctx_f.pop_frame(af_f)
                                                    tmp_ctx_f.discard_speculative_diags(
                                                        sp_f, diag
                                                    )
                                                    tmp_ctx_f.end_speculative_diags(
                                                        sp_f,
                                                        diag,
                                                        commit=False,
                                                    )
                                                    if (
                                                        ev_f.kind
                                                        != EvalOutcomeKind.error_poisoned
                                                    ):
                                                        if case .bool_val(
                                                            bv_f
                                                        ) = ev_f.value:
                                                            return dm.arenas.param_exprs.make_bool(
                                                                bv_f
                                                            )
                                                else:
                                                    tmp_ctx_f.pop_frame(af_f)
                                                    tmp_ctx_f.discard_speculative_diags(
                                                        sp_f, diag
                                                    )
                                                    tmp_ctx_f.end_speculative_diags(
                                                        sp_f,
                                                        diag,
                                                        commit=False,
                                                    )
            return prop
        case .param_op(op, args_sp, rtid):
            if (
                op == ParamOpCode.logical_and
                or op == ParamOpCode.logical_or
                or op == ParamOpCode.logical_not
            ):
                var av = dm.arenas.param_exprs._snapshot_args(args_sp)
                var changed = False
                var new_args = List[ParamExprId](capacity=len(av))
                for i in range(len(av)):
                    var na = _fold_where_conforms_to_sema(
                        av[i], solver, dm, diag, call_span, depth + 1
                    )
                    if na != av[i]:
                        changed = True
                    new_args.append(na)
                if (
                    op == ParamOpCode.logical_and
                    or op == ParamOpCode.logical_or
                ) and len(new_args) > 2:
                    var acc = new_args[0]
                    for bi in range(1, len(new_args)):
                        var pair: List[ParamExprId] = [acc, new_args[bi]]
                        acc = dm.arenas.param_exprs.fold_param_op(
                            op,
                            dm.arenas.param_exprs.push_args(ImmSpan(pair)),
                            rtid,
                        )
                    return acc
                if changed:
                    return dm.arenas.param_exprs.fold_param_op(
                        op,
                        dm.arenas.param_exprs.push_args(ImmSpan(new_args)),
                        rtid,
                    )
            elif op == ParamOpCode.eq or op == ParamOpCode.ne:
                var av = dm.arenas.param_exprs._snapshot_args(args_sp)
                if len(av) == 2:
                    var a0 = resolve_mojo_source_alias_refs_in_pe(
                        dm, diag, av[0]
                    )
                    var a1 = resolve_mojo_source_alias_refs_in_pe(
                        dm, diag, av[1]
                    )
                    var t0 = _extract_concrete_type_from_pe(dm, a0)
                    var t1 = _extract_concrete_type_from_pe(dm, a1)
                    if t0.is_valid() and t1.is_valid():
                        t0 = resolve_type_projection_sema(
                            resolve_mojo_source_struct_type_projection(
                                t0, dm, diag
                            ),
                            solver,
                            dm,
                            diag,
                            call_span,
                        )
                        t1 = resolve_type_projection_sema(
                            resolve_mojo_source_struct_type_projection(
                                t1, dm, diag
                            ),
                            solver,
                            dm,
                            diag,
                            call_span,
                        )
                        var t0_c = canonicalize_simd_type_for_unify(
                            dm, pre_align_param(t0, dm.arenas.types)
                        )
                        var t1_c = canonicalize_simd_type_for_unify(
                            dm, pre_align_param(t1, dm.arenas.types)
                        )
                        var both_conc = (
                            t0_c.is_valid()
                            and t1_c.is_valid()
                            and Int(t0_c.raw) < Int(dm.arenas.types.count())
                            and Int(t1_c.raw) < Int(dm.arenas.types.count())
                            and not dm.arenas.types.is_error_type(t0_c)
                            and not dm.arenas.types.is_error_type(t1_c)
                            and t0_c != dm.arenas.types.type_type()
                            and t1_c != dm.arenas.types.type_type()
                            and t0_c != dm.arenas.types.non_struct_type()
                            and t1_c != dm.arenas.types.non_struct_type()
                            and not _is_symbolic_type_for_bound_cached(
                                dm, t0_c, solver
                            )
                            and not _is_symbolic_type_for_bound_cached(
                                dm, t1_c, solver
                            )
                        )
                        if both_conc:
                            var t0_ok = True
                            var t1_ok = True
                            match dm.arenas.types.get(t0_c).kind:
                                case .trait_type(_) | .trait_intersection(_):
                                    t0_ok = False
                                case _:
                                    pass
                            match dm.arenas.types.get(t1_c).kind:
                                case .trait_type(_) | .trait_intersection(_):
                                    t1_ok = False
                                case _:
                                    pass
                            if t0_ok and t1_ok:
                                var is_eq = unify_types(
                                    solver.m4,
                                    solver.eval_ctx,
                                    dm.arenas.types,
                                    dm.arenas.param_exprs,
                                    dm.arenas.origins,
                                    t0_c,
                                    t1_c,
                                )
                                return dm.arenas.param_exprs.make_bool(
                                    is_eq == (op == ParamOpCode.eq)
                                )
            return prop
        case _:
            return prop


def _resolve_ast_trait_expr_for_where(
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int = 0,
) -> TypeId:
    if (
        depth > 8
        or not expr_id.is_valid()
        or Int(ast_idx) >= len(dm.files.asts)
    ):
        return TypeId.INVALID
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not u.is_valid():
        return TypeId.INVALID
    var k = dm.files.asts[Int(ast_idx)].get_expr(u).kind
    match k:
        case .decl_ref(sym, _):
            var hits = dm.arenas.scopes.lookup_lexical(
                scope, sym
            ) if scope.is_valid() else List[DeclId]()
            if len(hits) == 0:
                hits = dm.lookup_prelude_symbol(diag, sym)
            for hi in range(len(hits)):
                var td = unwrap_import_decl_fast(dm, hits[hi])
                if (
                    dm.arenas.decls.is_valid_id(td)
                    and dm.arenas.decls.get_entry(td).kind
                    == DeclKind.trait_decl
                ):
                    if not dm.arenas.decls.has_signature(td):
                        try:
                            _ = dm.resolve_decl_signature(diag, td, call_span)
                        except:
                            pass
                    if dm.arenas.decls.has_signature(td):
                        var st = pre_align_param(
                            dm.arenas.decls.get_signature(td).type_id,
                            dm.arenas.types,
                        )
                        if st.is_valid() and Int(st.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .meta_type(mi) = dm.arenas.types.get(
                                st
                            ).kind:
                                st = pre_align_param(mi, dm.arenas.types)
                            if case .trait_type(_) = dm.arenas.types.get(
                                st
                            ).kind:
                                return st
                    var empty_tr = List[TraitRefId]()
                    var tref = dm.arenas.traits.intern_trait_ref(
                        td,
                        SliceSpan.EMPTY,
                        ImmSpan(empty_tr),
                        ImmSpan(empty_tr),
                    )
                    return dm.arenas.types.intern(TypeKind.trait_type(tref))
            return TypeId.INVALID
        case .binary_op(bop, lhs, rhs):
            if bop == AstBinaryOp.bit_and:
                var lt = _resolve_ast_trait_expr_for_where(
                    ast_idx, lhs, scope, dm, diag, call_span, depth + 1
                )
                var rt = _resolve_ast_trait_expr_for_where(
                    ast_idx, rhs, scope, dm, diag, call_span, depth + 1
                )
                if lt.is_valid() and rt.is_valid():
                    var trefs = List[TraitRefId]()
                    var pair: List[TypeId] = [lt, rt]
                    for pi in range(2):
                        var pt = pre_align_param(pair[pi], dm.arenas.types)
                        if pt.is_valid() and Int(pt.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(pt).kind:
                                case .trait_type(tr):
                                    trefs.append(tr)
                                case .trait_intersection(tspan):
                                    var tv = (
                                        dm.arenas.types.trait_ref_slice_view(
                                            tspan
                                        )
                                    )
                                    for ti in range(len(tv)):
                                        trefs.append(tv[ti])
                                case _:
                                    return TypeId.INVALID
                    if len(trefs) > 0:
                        return dm.arenas.types.make_trait_intersection(
                            ImmSpan(trefs)
                        )
            return TypeId.INVALID
        case _:
            return TypeId.INVALID


def _resolve_ast_where_type_expr(
    ast_idx: UInt32,
    expr_e: ExprId,
    fn_scope: ScopeId,
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    fn_decl: DeclId,
    resolved_fn_params: ImmSpan[ParamExprId, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int = 0,
) -> TypeId:
    """Resolves a type expression inside an AST `where` clause (e.g. `Self.Out`,
    `Self.O`, `Other.I`, `T`, `Self.T`) to a concrete `TypeId` using the
    specialized struct and function parameters."""
    if depth > 8 or not expr_e.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return TypeId.INVALID
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_e)
    if not u.is_valid():
        return TypeId.INVALID
    var k = dm.files.asts[Int(ast_idx)].get_expr(u).kind
    match k:
        case .self_type_lit():
            if dm.arenas.decls.is_valid_id(struct_decl):
                return dm.arenas.types.intern(
                    TypeKind.struct_type(struct_decl, struct_pspan)
                )
        case .decl_ref(sym, _):
            if (
                sym == StringInterner.SYM_SELF_TYPE
                and dm.arenas.decls.is_valid_id(struct_decl)
            ):
                return dm.arenas.types.intern(
                    TypeKind.struct_type(struct_decl, struct_pspan)
                )
            if dm.arenas.decls.is_valid_id(
                fn_decl
            ) and dm.arenas.decls.has_signature(fn_decl):
                var fpv = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(fn_decl).param_decls
                )
                for fi in range(min(len(fpv), len(resolved_fn_params))):
                    if dm.arenas.decls.get_entry(fpv[fi]).name_sym == sym:
                        var ft = _extract_concrete_type_from_pe(
                            dm, resolved_fn_params[fi]
                        )
                        if ft.is_valid():
                            return resolve_type_projection_sema(
                                resolve_mojo_source_struct_type_projection(
                                    ft, dm, diag
                                ),
                                solver,
                                dm,
                                diag,
                                call_span,
                            )
            if dm.arenas.decls.is_valid_id(
                struct_decl
            ) and dm.arenas.decls.has_signature(struct_decl):
                var spv = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(struct_decl).param_decls
                )
                var pv = dm.arenas.types.param_slice_view(struct_pspan)
                for si in range(min(len(spv), len(pv))):
                    if dm.arenas.decls.get_entry(spv[si]).name_sym == sym:
                        var st = _extract_concrete_type_from_pe(dm, pv[si])
                        if st.is_valid():
                            return resolve_type_projection_sema(
                                resolve_mojo_source_struct_type_projection(
                                    st, dm, diag
                                ),
                                solver,
                                dm,
                                diag,
                                call_span,
                            )
            var hits = dm.arenas.scopes.lookup_lexical(
                fn_scope, sym
            ) if fn_scope.is_valid() else List[DeclId]()
            if len(hits) == 0:
                hits = dm.lookup_prelude_symbol(diag, sym)
            for hi in range(len(hits)):
                var td = unwrap_import_decl_fast(dm, hits[hi])
                if dm.arenas.decls.is_valid_id(td):
                    var tk = dm.arenas.decls.get_entry(td).kind
                    if (
                        tk == DeclKind.struct_decl
                        or tk == DeclKind.enum_decl
                        or tk == DeclKind.union_decl
                    ):
                        return dm.arenas.types.intern(
                            TypeKind.struct_type(td, SliceSpan.EMPTY)
                        )
                    elif tk == DeclKind.alias_decl:
                        if not dm.arenas.decls.has_signature(
                            td
                        ) and not dm.active_decls.contains(td):
                            try:
                                _ = dm.resolve_decl_signature(
                                    diag, td, call_span
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_signature(td):
                            var at = pre_align_param(
                                dm.arenas.decls.get_signature(td).type_id,
                                dm.arenas.types,
                            )
                            if at.is_valid() and Int(at.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .meta_type(mi) = dm.arenas.types.get(
                                    at
                                ).kind:
                                    return resolve_type_projection_sema(
                                        resolve_mojo_source_struct_type_projection(
                                            mi, dm, diag
                                        ),
                                        solver,
                                        dm,
                                        diag,
                                        call_span,
                                    )
        case .attr_ref(b_e, msym, _):
            var base_t = _resolve_ast_where_type_expr(
                ast_idx,
                b_e,
                fn_scope,
                struct_decl,
                struct_pspan,
                fn_decl,
                resolved_fn_params,
                solver,
                dm,
                diag,
                call_span,
                depth + 1,
            )
            if not base_t.is_valid():
                return TypeId.INVALID
            var bc = pre_align_param(base_t, dm.arenas.types)
            if not bc.is_valid() or Int(bc.raw) >= Int(dm.arenas.types.count()):
                return TypeId.INVALID
            if case .struct_type(bsd_r, bpspan) = dm.arenas.types.get(bc).kind:
                var bpspan_c = bpspan
                var bsd = unwrap_import_decl_fast(dm, bsd_r)
                if dm.arenas.decls.is_valid_id(bsd):
                    if not dm.arenas.decls.has_signature(
                        bsd
                    ) and not dm.active_decls.contains(bsd):
                        try:
                            _ = dm.resolve_decl_signature(diag, bsd, call_span)
                        except:
                            pass
                    if dm.arenas.decls.has_signature(bsd):
                        var bsig = dm.arenas.decls.get_signature(bsd).copy()
                        var bpds = dm.arenas.decls.decl_ids_view(
                            bsig.param_decls
                        )
                        var bpv = dm.arenas.types.param_slice_view(bpspan_c)
                        for bi in range(min(len(bpds), len(bpv))):
                            if (
                                dm.arenas.decls.get_entry(bpds[bi]).name_sym
                                == msym
                            ):
                                var bt_p = _extract_concrete_type_from_pe(
                                    dm, bpv[bi]
                                )
                                if bt_p.is_valid():
                                    return resolve_type_projection_sema(
                                        resolve_mojo_source_struct_type_projection(
                                            bt_p, dm, diag
                                        ),
                                        solver,
                                        dm,
                                        diag,
                                        call_span,
                                    )
                        if bsig.members_scope.is_valid():
                            var mhits = dm.arenas.scopes.lookup_local(
                                bsig.members_scope, msym
                            )
                            if len(mhits) > 0:
                                var md = unwrap_import_decl_fast(dm, mhits[0])
                                if dm.arenas.decls.is_valid_id(md):
                                    var proj = dm.arenas.types.intern(
                                        TypeKind.type_projection(
                                            bc, md, ParamExprId.INVALID
                                        )
                                    )
                                    var res = resolve_type_projection_sema(
                                        resolve_mojo_source_struct_type_projection(
                                            proj, dm, diag
                                        ),
                                        solver,
                                        dm,
                                        diag,
                                        call_span,
                                    )
                                    if res.is_valid() and res != proj:
                                        return res
        case .subscript(_, _):
            var sub_fid = FileId.INVALID
            if dm.arenas.decls.is_valid_id(fn_decl):
                if case .some(fref_s) = dm.decl_ast_ref.find(fn_decl):
                    sub_fid = fref_s[0]
            if not sub_fid.is_valid() and dm.arenas.decls.is_valid_id(
                struct_decl
            ):
                if case .some(sref_s) = dm.decl_ast_ref.find(struct_decl):
                    sub_fid = sref_s[0]
            if sub_fid.is_valid():
                var tmp_ctx = EvalContext(
                    EvalBudget.default_checker(), WhereAssumptionSet.empty()
                )
                var tmp_cf = ComptimeCFContext(
                    DefinesTable(), _get_host_target_descriptor()
                )
                var sp_tok = tmp_ctx.begin_speculative_diags()
                var af = tmp_ctx.push_frame()
                if dm.arenas.decls.is_valid_id(
                    struct_decl
                ) and dm.arenas.decls.has_signature(struct_decl):
                    if not struct_pspan.is_empty():
                        var eff_self_t = dm.arenas.types.intern(
                            TypeKind.struct_type(struct_decl, struct_pspan)
                        )
                        tmp_ctx.bind_local(
                            StringInterner.SYM_SELF_TYPE,
                            PValue.type_val(eff_self_t),
                        )
                        var spds_v = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_signature(
                                struct_decl
                            ).param_decls
                        )
                        var spds_l = List[DeclId](capacity=len(spds_v))
                        for si in range(len(spds_v)):
                            spds_l.append(spds_v[si])
                        var spv_s = dm.arenas.types.param_slice_view(
                            struct_pspan
                        )
                        var spv_l = List[ParamExprId](capacity=len(spv_s))
                        for si in range(len(spv_s)):
                            spv_l.append(spv_s[si])
                        for si in range(min(len(spds_l), len(spv_l))):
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
                            tmp_ctx.bind_decl(spds_l[si], sbv)
                            var ssym = dm.arenas.decls.get_entry(
                                spds_l[si]
                            ).name_sym
                            if ssym != 0:
                                tmp_ctx.bind_local(ssym, sbv)
                if (
                    dm.arenas.decls.is_valid_id(fn_decl)
                    and dm.arenas.decls.has_signature(fn_decl)
                    and len(resolved_fn_params) > 0
                ):
                    var fpds_v = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(fn_decl).param_decls
                    )
                    var fpds_l = List[DeclId](capacity=len(fpds_v))
                    for fi in range(len(fpds_v)):
                        fpds_l.append(fpds_v[fi])
                    for fi in range(min(len(fpds_l), len(resolved_fn_params))):
                        var rpe_i = resolved_fn_params[fi]
                        if not rpe_i.is_valid():
                            continue
                        var fev = eval_param_expr_with_inliner(
                            rpe_i,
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
                                rpe_i
                            )
                        )
                        tmp_ctx.bind_decl(fpds_l[fi], fbv)
                        var fsym = dm.arenas.decls.get_entry(
                            fpds_l[fi]
                        ).name_sym
                        if fsym != 0:
                            tmp_ctx.bind_local(fsym, fbv)
                var ev_sub = eval_comptime_ast_expr(
                    sub_fid,
                    ast_idx,
                    u,
                    fn_scope,
                    dm,
                    diag,
                    tmp_ctx,
                    tmp_cf,
                    require_comptime=True,
                )
                tmp_ctx.pop_frame(af)
                tmp_ctx.discard_speculative_diags(sp_tok, diag)
                tmp_ctx.end_speculative_diags(sp_tok, diag, commit=False)
                if ev_sub.kind != EvalOutcomeKind.error_poisoned:
                    var sub_tid = TypeId.INVALID
                    match ev_sub.value:
                        case .type_val(st_v) | .singleton_val(st_v):
                            sub_tid = st_v
                        case _:
                            pass
                    if sub_tid.is_valid():
                        return resolve_type_projection_sema(
                            resolve_mojo_source_struct_type_projection(
                                sub_tid, dm, diag
                            ),
                            solver,
                            dm,
                            diag,
                            call_span,
                        )
        case _:
            pass
    return TypeId.INVALID


def _eval_ast_where_type_eq_sema(
    ast_idx: UInt32,
    lhs_e: ExprId,
    rhs_e: ExprId,
    is_eq_op: Bool,
    fn_scope: ScopeId,
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    fn_decl: DeclId,
    resolved_fn_params: ImmSpan[ParamExprId, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Optional[TriBool]:
    var t0 = _resolve_ast_where_type_expr(
        ast_idx,
        lhs_e,
        fn_scope,
        struct_decl,
        struct_pspan,
        fn_decl,
        resolved_fn_params,
        solver,
        dm,
        diag,
        call_span,
    )
    var t1 = _resolve_ast_where_type_expr(
        ast_idx,
        rhs_e,
        fn_scope,
        struct_decl,
        struct_pspan,
        fn_decl,
        resolved_fn_params,
        solver,
        dm,
        diag,
        call_span,
    )
    if not t0.is_valid() or not t1.is_valid():
        return None
    var t0_c = canonicalize_simd_type_for_unify(
        dm, pre_align_param(t0, dm.arenas.types)
    )
    var t1_c = canonicalize_simd_type_for_unify(
        dm, pre_align_param(t1, dm.arenas.types)
    )
    if (
        not t0_c.is_valid()
        or not t1_c.is_valid()
        or Int(t0_c.raw) >= Int(dm.arenas.types.count())
        or Int(t1_c.raw) >= Int(dm.arenas.types.count())
        or dm.arenas.types.is_error_type(t0_c)
        or dm.arenas.types.is_error_type(t1_c)
        or t0_c == dm.arenas.types.type_type()
        or t1_c == dm.arenas.types.type_type()
        or t0_c == dm.arenas.types.non_struct_type()
        or t1_c == dm.arenas.types.non_struct_type()
        or _is_symbolic_type_for_bound_cached(dm, t0_c, solver)
        or _is_symbolic_type_for_bound_cached(dm, t1_c, solver)
    ):
        return None
    match dm.arenas.types.get(t0_c).kind:
        case .trait_type(_) | .trait_intersection(_):
            return None
        case _:
            pass
    match dm.arenas.types.get(t1_c).kind:
        case .trait_type(_) | .trait_intersection(_):
            return None
        case _:
            pass
    var is_eq = unify_types(
        solver.m4,
        solver.eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        t0_c,
        t1_c,
    )
    return TriBool.yes if (is_eq == is_eq_op) else TriBool.no


def _eval_ast_where_conforms_to_sema(
    ast_idx: UInt32,
    cond_e: ExprId,
    fn_scope: ScopeId,
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    fn_decl: DeclId,
    resolved_fn_params: ImmSpan[ParamExprId, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int = 0,
) -> Optional[TriBool]:
    """Evaluates AST `where` conditions (`conforms_to(T, Trait)`,
    `Self.Out == Other.I`, `Self.O == Other.I`, `Self.mut`, and `and`/`or`/`not`
    combinations) when Phase 2 lowered them to placeholder `make_bool(True)`."""
    if depth > 8 or not cond_e.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return None
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(cond_e)
    if not u.is_valid():
        return None
    var cargs_span = SliceSpan.EMPTY
    var is_ct = False
    var uk = dm.files.asts[Int(ast_idx)].get_expr(u).kind
    match uk:
        case .bool_lit(bv_lit):
            return TriBool.yes if bv_lit else TriBool.no
        case .unary_op(uop, operand):
            if uop == AstUnaryOp.bool_not:
                if case .some(ov) = _eval_ast_where_conforms_to_sema(
                    ast_idx,
                    operand,
                    fn_scope,
                    struct_decl,
                    struct_pspan,
                    fn_decl,
                    resolved_fn_params,
                    solver,
                    dm,
                    diag,
                    call_span,
                    depth + 1,
                ):
                    if ov == TriBool.yes:
                        return TriBool.no
                    if ov == TriBool.no:
                        return TriBool.yes
                    return TriBool.unknown
            return None
        case .binary_op(bop, lhs_e, rhs_e):
            if bop == AstBinaryOp.bool_and or bop == AstBinaryOp.bool_or:
                var lv_opt = _eval_ast_where_conforms_to_sema(
                    ast_idx,
                    lhs_e,
                    fn_scope,
                    struct_decl,
                    struct_pspan,
                    fn_decl,
                    resolved_fn_params,
                    solver,
                    dm,
                    diag,
                    call_span,
                    depth + 1,
                )
                var rv_opt = _eval_ast_where_conforms_to_sema(
                    ast_idx,
                    rhs_e,
                    fn_scope,
                    struct_decl,
                    struct_pspan,
                    fn_decl,
                    resolved_fn_params,
                    solver,
                    dm,
                    diag,
                    call_span,
                    depth + 1,
                )
                var lv = lv_opt.value() if lv_opt else TriBool.unknown
                var rv = rv_opt.value() if rv_opt else TriBool.unknown
                if bop == AstBinaryOp.bool_and:
                    if lv == TriBool.no or rv == TriBool.no:
                        return TriBool.no
                    if lv == TriBool.yes and rv == TriBool.yes:
                        return TriBool.yes
                    return None
                else:
                    if lv == TriBool.yes or rv == TriBool.yes:
                        return TriBool.yes
                    if lv == TriBool.no and rv == TriBool.no:
                        return TriBool.no
                    return None
            if bop == AstBinaryOp.cmp_eq or bop == AstBinaryOp.cmp_ne:
                if case .some(teq_v) = _eval_ast_where_type_eq_sema(
                    ast_idx,
                    lhs_e,
                    rhs_e,
                    bop == AstBinaryOp.cmp_eq,
                    fn_scope,
                    struct_decl,
                    struct_pspan,
                    fn_decl,
                    resolved_fn_params,
                    solver,
                    dm,
                    diag,
                    call_span,
                ):
                    return teq_v
            return _eval_ast_where_comptime_fallback(
                ast_idx,
                u,
                fn_scope,
                struct_decl,
                struct_pspan,
                fn_decl,
                resolved_fn_params,
                solver,
                dm,
                diag,
                call_span,
            )
        case .chained_cmp(ops_sp, cmps_sp):
            var evs = dm.files.asts[Int(ast_idx)].view_expr_ids(ops_sp)
            var cvs = dm.files.asts[Int(ast_idx)].view_cmp_ops(cmps_sp)
            if len(evs) == 2 and len(cvs) == 1:
                var cop = cvs[0].op
                if cop == AstBinaryOp.cmp_eq or cop == AstBinaryOp.cmp_ne:
                    if case .some(teq_v2) = _eval_ast_where_type_eq_sema(
                        ast_idx,
                        evs[0],
                        evs[1],
                        cop == AstBinaryOp.cmp_eq,
                        fn_scope,
                        struct_decl,
                        struct_pspan,
                        fn_decl,
                        resolved_fn_params,
                        solver,
                        dm,
                        diag,
                        call_span,
                    ):
                        return teq_v2
            return _eval_ast_where_comptime_fallback(
                ast_idx,
                u,
                fn_scope,
                struct_decl,
                struct_pspan,
                fn_decl,
                resolved_fn_params,
                solver,
                dm,
                diag,
                call_span,
            )
        case .attr_ref(b_e, msym, _):
            var msym_c = msym
            var base_t = _resolve_ast_where_type_expr(
                ast_idx,
                b_e,
                fn_scope,
                struct_decl,
                struct_pspan,
                fn_decl,
                resolved_fn_params,
                solver,
                dm,
                diag,
                call_span,
                depth + 1,
            )
            if not base_t.is_valid():
                return None
            var bc = pre_align_param(base_t, dm.arenas.types)
            if not bc.is_valid() or Int(bc.raw) >= Int(dm.arenas.types.count()):
                return None
            if case .struct_type(bsd_r, bpspan) = dm.arenas.types.get(bc).kind:
                var bpspan_c = bpspan
                var bsd = unwrap_import_decl_fast(dm, bsd_r)
                if dm.arenas.decls.is_valid_id(bsd):
                    if not dm.arenas.decls.has_signature(
                        bsd
                    ) and not dm.active_decls.contains(bsd):
                        try:
                            _ = dm.resolve_decl_signature(diag, bsd, call_span)
                        except:
                            pass
                    if dm.arenas.decls.has_signature(bsd):
                        var bsig = dm.arenas.decls.get_signature(bsd).copy()
                        var spv = dm.arenas.decls.decl_ids_view(
                            bsig.param_decls
                        )
                        var pv = dm.arenas.types.param_slice_view(bpspan_c)
                        for si in range(min(len(spv), len(pv))):
                            if (
                                dm.arenas.decls.get_entry(spv[si]).name_sym
                                == msym_c
                            ):
                                var pe_s = unwrap_upcast_downcast_pe(dm, pv[si])
                                if pe_s.is_valid() and Int(pe_s.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .value(.bool_val(bv)) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(pe_s.raw)
                                        ]
                                    ):
                                        return TriBool.yes if bv else TriBool.no
                        var bpe_t = dm.arenas.param_exprs.make_type(bc)
                        var ext_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.struct_extract_named(
                                bpe_t,
                                msym_c,
                                dm.arenas.types.intern(
                                    TypeKind.mlir_int_type(1, False)
                                ),
                            )
                        )
                        var res_pe = resolve_mojo_source_alias_refs_in_pe(
                            dm, diag, ext_pe
                        )
                        var res_u = unwrap_upcast_downcast_pe(dm, res_pe)
                        if res_u.is_valid() and Int(res_u.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(.bool_val(bv2)) = (
                                dm.arenas.param_exprs.nodes[Int(res_u.raw)]
                            ):
                                return TriBool.yes if bv2 else TriBool.no
                            if case .value(.struct_val(sv_tid2, sv_sp2)) = (
                                dm.arenas.param_exprs.nodes[Int(res_u.raw)]
                            ):
                                if is_std_bool_struct_type_wg(dm, sv_tid2):
                                    var sv_a2 = (
                                        dm.arenas.param_exprs._snapshot_args(
                                            sv_sp2
                                        )
                                    )
                                    if (
                                        len(sv_a2) == 1
                                        and sv_a2[0].is_valid()
                                        and Int(sv_a2[0].raw)
                                        < len(dm.arenas.param_exprs.nodes)
                                    ):
                                        if case .value(sv_fv2) = (
                                            dm.arenas.param_exprs.nodes[
                                                Int(sv_a2[0].raw)
                                            ]
                                        ):
                                            if case .bool_val(sbv2) = sv_fv2:
                                                return (
                                                    TriBool.yes if sbv2 else TriBool.no
                                                )
                                            if case .int_val(
                                                siv2, sit2
                                            ) = sv_fv2:
                                                var sic2 = dm.arenas.types.resolve_canonical(
                                                    sit2
                                                )
                                                if sic2.is_valid() and Int(
                                                    sic2.raw
                                                ) < Int(
                                                    dm.arenas.types.count()
                                                ):
                                                    if case .mlir_int_type(
                                                        sbw2, _
                                                    ) = dm.arenas.types.get(
                                                        sic2
                                                    ).kind:
                                                        if sbw2 == 1:
                                                            return (
                                                                TriBool.yes if siv2
                                                                != 0 else TriBool.no
                                                            )
                        if solver.eval_ctx.assumptions.has_assumptions():
                            var pr_assump = prove_bool_expr(
                                solver.eval_ctx,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                PValue.symbolic_param_expr(res_u),
                            )
                            if pr_assump != TriBool.unknown:
                                return pr_assump
                            if bsig.members_scope.is_valid():
                                var mhits_as = dm.arenas.scopes.lookup_local(
                                    bsig.members_scope, msym_c
                                )
                                if len(mhits_as) > 0:
                                    var md_as = unwrap_import_decl_fast(
                                        dm, mhits_as[0]
                                    )
                                    if dm.arenas.decls.is_valid_id(md_as):
                                        var md_t_as = dm.arenas.decls.get_signature(
                                            md_as
                                        ).type_id if dm.arenas.decls.has_signature(
                                            md_as
                                        ) else dm.arenas.types.type_type()
                                        var md_pe_as = resolve_mojo_source_alias_refs_in_pe(
                                            dm,
                                            diag,
                                            dm.arenas.param_exprs.intern(
                                                ParamExprNode.param_decl_ref(
                                                    md_as, md_t_as
                                                )
                                            ),
                                        )
                                        var pr_md = prove_bool_expr(
                                            solver.eval_ctx,
                                            dm.arenas.types,
                                            dm.arenas.param_exprs,
                                            dm.arenas.origins,
                                            dm.arenas.traits,
                                            PValue.symbolic_param_expr(
                                                md_pe_as
                                            ),
                                        )
                                        if pr_md != TriBool.unknown:
                                            return pr_md
                                        for (
                                            rf_pe
                                        ) in (
                                            solver.eval_ctx.assumptions.raw_facts
                                        ):
                                            if rf_pe.is_valid() and Int(
                                                rf_pe.raw
                                            ) < len(
                                                dm.arenas.param_exprs.nodes
                                            ):
                                                if case .param_decl_ref(
                                                    rf_pd, _
                                                ) = dm.arenas.param_exprs.nodes[
                                                    Int(rf_pe.raw)
                                                ]:
                                                    if (
                                                        unwrap_import_decl_fast(
                                                            dm, rf_pd
                                                        )
                                                        == md_as
                                                    ):
                                                        return TriBool.yes
                        var tr_work = List[DeclId]()
                        var confs = dm.arenas.decls.conformance_specs_view(
                            bsig.conformances
                        )
                        for ci_w in range(len(confs)):
                            var ctr = confs[ci_w].trait_ref
                            if ctr.is_valid() and Int(ctr.raw) < len(
                                dm.arenas.traits._nodes
                            ):
                                tr_work.append(dm.arenas.traits.get(ctr).decl)
                        var seen_td = Set[DeclId]()
                        var twi = 0
                        while twi < len(tr_work) and twi < 32:
                            var td = unwrap_import_decl_fast(dm, tr_work[twi])
                            twi += 1
                            if (
                                not dm.arenas.decls.is_valid_id(td)
                                or td in seen_td
                            ):
                                continue
                            seen_td.add(td)
                            if not dm.arenas.decls.has_body(
                                td
                            ) and not dm.active_decls.contains(td):
                                try:
                                    _ = dm.materialize_decl_body(
                                        diag, td, call_span
                                    )
                                except:
                                    pass
                            if not dm.arenas.decls.has_signature(td):
                                continue
                            var tsig_w = dm.arenas.decls.get_signature(
                                td
                            ).copy()
                            if tsig_w.members_scope.is_valid():
                                var thits = dm.arenas.scopes.lookup_local(
                                    tsig_w.members_scope, msym_c
                                )
                                var thi = 0
                                while thi < len(thits):
                                    var tmd = unwrap_import_decl_fast(
                                        dm, thits[thi]
                                    )
                                    thi += 1
                                    if (
                                        dm.arenas.decls.is_valid_id(tmd)
                                        and dm.arenas.decls.get_entry(tmd).kind
                                        == DeclKind.alias_decl
                                    ):
                                        if case .some(tref) = (
                                            dm.decl_ast_ref.find(tmd)
                                        ):
                                            var tfid = tref[0]
                                            var tsid = tref[1]
                                            if dm.files.has_file(tfid):
                                                var tai = dm.files.entries[
                                                    Int(tfid.raw)
                                                ].ast_idx
                                                if tai != 0xFFFF_FFFF and Int(
                                                    tai
                                                ) < len(dm.files.asts):
                                                    var tsk = (
                                                        dm.files.asts[Int(tai)]
                                                        .get_stmt(tsid)
                                                        .kind
                                                    )
                                                    if case .comptime_decl(
                                                        tcdi
                                                    ) = tsk:
                                                        var tie = (
                                                            dm.files.asts[
                                                                Int(tai)
                                                            ]
                                                            .get_comptime_decl(
                                                                tcdi
                                                            )
                                                            .init_expr
                                                        )
                                                        if tie.is_valid():
                                                            var tiu = (
                                                                dm.files.asts[
                                                                    Int(tai)
                                                                ].unwrap_parens(
                                                                    tie
                                                                )
                                                            )
                                                            if tiu.is_valid():
                                                                var tiuk = (
                                                                    dm.files.asts[
                                                                        Int(tai)
                                                                    ]
                                                                    .get_expr(
                                                                        tiu
                                                                    )
                                                                    .kind
                                                                )
                                                                if case .bool_lit(
                                                                    tbv
                                                                ) = tiuk:
                                                                    return (
                                                                        TriBool.yes if tbv else TriBool.no
                                                                    )
                            var tconfs = dm.arenas.decls.conformance_specs_view(
                                tsig_w.conformances
                            )
                            for tci in range(len(tconfs)):
                                var tctr = tconfs[tci].trait_ref
                                if tctr.is_valid() and Int(tctr.raw) < len(
                                    dm.arenas.traits._nodes
                                ):
                                    tr_work.append(
                                        dm.arenas.traits.get(tctr).decl
                                    )
            return _eval_ast_where_comptime_fallback(
                ast_idx,
                u,
                fn_scope,
                struct_decl,
                struct_pspan,
                fn_decl,
                resolved_fn_params,
                solver,
                dm,
                diag,
                call_span,
            )
        case .magic_call(mk, asp):
            if mk == AstMagicKind.magic_conforms_to:
                cargs_span = asp
                is_ct = True
        case .call(cal_e, asp):
            var asp_c = asp
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(cal_e)
            if cu.is_valid():
                if case .decl_ref(csym, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                ):
                    if dm.arenas.interner.resolve_ref(csym) == "conforms_to":
                        cargs_span = asp_c
                        is_ct = True
        case _:
            pass
    if not is_ct:
        return _eval_ast_where_comptime_fallback(
            ast_idx,
            u,
            fn_scope,
            struct_decl,
            struct_pspan,
            fn_decl,
            resolved_fn_params,
            solver,
            dm,
            diag,
            call_span,
        )
    var av = dm.files.asts[Int(ast_idx)].view_call_args(cargs_span)
    if len(av) < 2:
        return TriBool.unknown
    var a0_e = av[0].value
    var a1_e = av[1].value
    var a0_u = dm.files.asts[Int(ast_idx)].unwrap_parens(a0_e)
    var target_tid = TypeId.INVALID
    if a0_u.is_valid():
        var a0_k = dm.files.asts[Int(ast_idx)].get_expr(a0_u).kind
        var lookup_sym: UInt32 = 0
        var prefer_struct = False
        if case .decl_ref(s0, _) = a0_k:
            lookup_sym = s0
        elif case .attr_ref(b_e, msym, _) = a0_k:
            var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(b_e)
            if bu.is_valid():
                if case .decl_ref(bsym, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(bu).kind
                ):
                    if dm.arenas.interner.resolve_ref(bsym) == "Self":
                        lookup_sym = msym
                        prefer_struct = True
        if lookup_sym != 0:
            if (
                not prefer_struct
                and dm.arenas.decls.is_valid_id(fn_decl)
                and dm.arenas.decls.has_signature(fn_decl)
            ):
                var fpv = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(fn_decl).param_decls
                )
                for fi in range(min(len(fpv), len(resolved_fn_params))):
                    if (
                        dm.arenas.decls.get_entry(fpv[fi]).name_sym
                        == lookup_sym
                    ):
                        target_tid = _extract_concrete_type_from_pe(
                            dm, resolved_fn_params[fi]
                        )
                        break
            if (
                not target_tid.is_valid()
                and dm.arenas.decls.is_valid_id(struct_decl)
                and dm.arenas.decls.has_signature(struct_decl)
            ):
                var spv = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(struct_decl).param_decls
                )
                var pv = dm.arenas.types.param_slice_view(struct_pspan)
                for si in range(min(len(spv), len(pv))):
                    if (
                        dm.arenas.decls.get_entry(spv[si]).name_sym
                        == lookup_sym
                    ):
                        target_tid = _extract_concrete_type_from_pe(dm, pv[si])
                        break
    if not target_tid.is_valid() or _is_symbolic_type_for_bound_cached(
        dm, target_tid, solver
    ):
        return TriBool.unknown
    var trait_tid = _resolve_ast_trait_expr_for_where(
        ast_idx, a1_e, fn_scope, dm, diag, call_span
    )
    if not trait_tid.is_valid():
        return TriBool.unknown
    var qres = check_trait_conformance_sema(
        dm, diag, solver.eval_ctx, target_tid, trait_tid, call_span
    )
    return qres.verdict


def _pe_to_eval_pvalue_for_where(
    pe: ParamExprId,
    mut tmp_ctx: EvalContext,
    mut tmp_cf: ComptimeCFContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> PValue:
    var u = unwrap_upcast_downcast_pe(dm, pe)
    if not u.is_valid() or Int(u.raw) >= len(dm.arenas.param_exprs.nodes):
        return PValue.symbolic_param_expr(pe)
    match dm.arenas.param_exprs.nodes[Int(u.raw)]:
        case .value(pv):
            return pv
        case .type_param(tv, _):
            return PValue.type_val(tv)
        case _:
            var ev = eval_param_expr_with_inliner(
                u,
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
            if ev.kind != EvalOutcomeKind.error_poisoned:
                return ev.value
            return PValue.symbolic_param_expr(u)


def _eval_ast_where_comptime_fallback(
    ast_idx: UInt32,
    cond_u: ExprId,
    fn_scope: ScopeId,
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    fn_decl: DeclId,
    resolved_fn_params: ImmSpan[ParamExprId, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Optional[TriBool]:
    """Evaluates complex `mojo_source` AST `where` conditions (e.g.
    `AllSameInput[other_fns]`, `AllSameInput[_concat_many[Self.fns, other_fns]()]`)
    via `eval_comptime_ast_expr` in a speculative `EvalContext`."""
    var fid = FileId.INVALID
    if dm.arenas.decls.is_valid_id(fn_decl):
        if case .some(fr_f) = dm.decl_ast_ref.find(fn_decl):
            fid = fr_f[0]
    if not fid.is_valid() and dm.arenas.decls.is_valid_id(struct_decl):
        if case .some(fr_s) = dm.decl_ast_ref.find(struct_decl):
            fid = fr_s[0]
    if not fid.is_valid():
        return None
    var tmp_cf = ComptimeCFContext(
        DefinesTable(), _get_host_target_descriptor()
    )
    var self_st_for_rt = TypeId.INVALID
    if dm.arenas.decls.is_valid_id(
        struct_decl
    ) and dm.arenas.decls.has_signature(struct_decl):
        self_st_for_rt = dm.arenas.types.intern(
            TypeKind.struct_type(struct_decl, struct_pspan)
        )
    if dm.arenas.decls.is_valid_id(fn_decl) and dm.arenas.decls.has_signature(
        fn_decl
    ):
        var fsig_w = dm.arenas.decls.get_signature(fn_decl).copy()
        var rf_list = List[ParamExprId](capacity=len(resolved_fn_params))
        for fi in range(len(resolved_fn_params)):
            rf_list.append(resolved_fn_params[fi])
        if case .some(ft_tup) = _unpack_fn_or_generator_sig(
            dm.arenas.types, fsig_w.type_id
        ):
            var a_specs_w = _snapshot_fn_params(dm.arenas.types, ft_tup[1])
            for ai in range(len(a_specs_w)):
                var asym = a_specs_w[ai].name_sym
                if asym == 0 or not a_specs_w[ai].type_id.is_valid():
                    continue
                var _sp_rt = diag.begin_spec_scope()
                var sub_at = _substitute_type_with_struct_and_fn(
                    a_specs_w[ai].type_id,
                    self_st_for_rt,
                    struct_decl,
                    struct_pspan,
                    fn_decl,
                    rf_list,
                    dm,
                    diag,
                    call_span,
                )
                diag.end_spec_scope_rollback(_sp_rt)
                sub_at = resolve_type_projection_sema(
                    sub_at, solver, dm, diag, call_span
                )
                var sub_atc = pre_align_param(sub_at, dm.arenas.types)
                if (
                    sub_atc.is_valid()
                    and not dm.arenas.types.is_error_type(sub_atc)
                    and sub_atc != dm.arenas.types.type_type()
                ):
                    tmp_cf.exec.runtime_arg_syms.add(asym)
                    tmp_cf.exec.runtime_arg_types[asym] = sub_atc
    if not ast_where_eligible_for_comptime_fallback(
        ast_idx, cond_u, fn_scope, dm, diag, tmp_cf.exec.runtime_arg_syms
    ):
        return None
    var _ag_w = solver.eval_ctx.push_assumption_scope()
    var sp_tok = solver.eval_ctx.begin_speculative_diags()
    var af = solver.eval_ctx.push_frame()
    if dm.arenas.decls.is_valid_id(
        struct_decl
    ) and dm.arenas.decls.has_signature(struct_decl):
        solver.eval_ctx.bind_local(
            StringInterner.SYM_SELF_TYPE, PValue.type_val(self_st_for_rt)
        )
        var sp_span = dm.arenas.decls.get_signature(struct_decl).param_decls
        var n_sp_decls = Int(sp_span.count)
        var n_sp_args = Int(struct_pspan.count)
        var n_sp = min(n_sp_decls, n_sp_args)
        for si in range(n_sp):
            var spd_i = dm.arenas.decls.decl_ids_view(sp_span)[si]
            if not spd_i.is_valid():
                continue
            var sv: PValue
            if (
                spd_i in dm.variadic_param_decls
                and si == n_sp_decls - 1
                and n_sp_args > n_sp_decls
            ):
                var tail_pes = List[ParamExprId](capacity=n_sp_args - si)
                var s_pv = dm.arenas.types.param_slice_view(struct_pspan)
                for ti in range(si, n_sp_args):
                    tail_pes.append(s_pv[ti])
                sv = PValue.param_list_val(
                    dm.arenas.types.type_type(),
                    dm.arenas.param_exprs.push_args(ImmSpan(tail_pes)),
                )
            else:
                var pv_i = dm.arenas.types.param_slice_view(struct_pspan)[si]
                if not pv_i.is_valid():
                    continue
                sv = _pe_to_eval_pvalue_for_where(
                    pv_i, solver.eval_ctx, tmp_cf, dm, diag, call_span
                )
            solver.eval_ctx.bind_decl(spd_i, sv)
            var ssym = dm.arenas.decls.get_entry(spd_i).name_sym
            if ssym != 0:
                solver.eval_ctx.bind_local(ssym, sv)
    if dm.arenas.decls.is_valid_id(fn_decl) and dm.arenas.decls.has_signature(
        fn_decl
    ):
        var fsig_w2 = dm.arenas.decls.get_signature(fn_decl).copy()
        var n_fp_decls = Int(fsig_w2.param_decls.count)
        var n_fp_args = len(resolved_fn_params)
        var n_fp = min(n_fp_decls, n_fp_args)
        for fi in range(n_fp):
            var fpd_i = dm.arenas.decls.decl_ids_view(fsig_w2.param_decls)[fi]
            if not fpd_i.is_valid():
                continue
            var fv: PValue
            if (
                fpd_i in dm.variadic_param_decls
                and fi == n_fp_decls - 1
                and n_fp_args > n_fp_decls
            ):
                var tail_pes = List[ParamExprId](capacity=n_fp_args - fi)
                for ti in range(fi, n_fp_args):
                    tail_pes.append(resolved_fn_params[ti])
                fv = PValue.param_list_val(
                    dm.arenas.types.type_type(),
                    dm.arenas.param_exprs.push_args(ImmSpan(tail_pes)),
                )
            elif resolved_fn_params[fi].is_valid():
                fv = _pe_to_eval_pvalue_for_where(
                    resolved_fn_params[fi],
                    solver.eval_ctx,
                    tmp_cf,
                    dm,
                    diag,
                    call_span,
                )
            else:
                continue
            solver.eval_ctx.bind_decl(fpd_i, fv)
            var fsym = dm.arenas.decls.get_entry(fpd_i).name_sym
            if fsym != 0:
                solver.eval_ctx.bind_local(fsym, fv)
        if n_fp_decls == n_fp_args + 1:
            var last_fpd = dm.arenas.decls.decl_ids_view(fsig_w2.param_decls)[
                n_fp_decls - 1
            ]
            if last_fpd.is_valid() and last_fpd in dm.variadic_param_decls:
                var empty_fv = PValue.param_list_val(
                    dm.arenas.types.type_type(), SliceSpan.EMPTY
                )
                solver.eval_ctx.bind_decl(last_fpd, empty_fv)
                var lfsym = dm.arenas.decls.get_entry(last_fpd).name_sym
                if lfsym != 0:
                    solver.eval_ctx.bind_local(lfsym, empty_fv)
    var ev_w = eval_comptime_ast_expr(
        fid,
        ast_idx,
        cond_u,
        fn_scope,
        dm,
        diag,
        solver.eval_ctx,
        tmp_cf,
        require_comptime=True,
    )
    solver.eval_ctx.pop_frame(af)
    solver.eval_ctx.discard_speculative_diags(sp_tok, diag)
    solver.eval_ctx.end_speculative_diags(sp_tok, diag, commit=False)
    solver.eval_ctx.pop_assumption_scope(_ag_w)
    if ev_w.kind != EvalOutcomeKind.error_poisoned:
        if case .bool_val(bv) = ev_w.value:
            return TriBool.yes if bv else TriBool.no
        if case .symbolic_param_expr(spe_w) = ev_w.value:
            var spe_norm = _fold_where_conforms_to_sema(
                resolve_mojo_source_alias_refs_in_pe(dm, diag, spe_w),
                solver,
                dm,
                diag,
                call_span,
            )
            var pv_sym = prove_bool_expr(
                solver.eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                PValue.symbolic_param_expr(spe_norm),
            )
            if pv_sym != TriBool.unknown:
                return pv_sym
        if case .int_val(iv_w, it_w) = ev_w.value:
            var ic_w = dm.arenas.types.resolve_canonical(it_w)
            if ic_w.is_valid() and Int(ic_w.raw) < Int(dm.arenas.types.count()):
                if case .mlir_int_type(bw_w, _) = dm.arenas.types.get(
                    ic_w
                ).kind:
                    if bw_w == 1:
                        return TriBool.yes if iv_w != 0 else TriBool.no
        if case .struct_val(sv_tid, bfsp) = ev_w.value:
            if is_std_bool_struct_type_wg(dm, sv_tid):
                var bf = dm.arenas.param_exprs._snapshot_args(bfsp)
                if (
                    len(bf) == 1
                    and bf[0].is_valid()
                    and Int(bf[0].raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    if case .value(bfv) = dm.arenas.param_exprs.nodes[
                        Int(bf[0].raw)
                    ]:
                        if case .bool_val(bv2) = bfv:
                            return TriBool.yes if bv2 else TriBool.no
                        if case .int_val(iv2, it2) = bfv:
                            var ic2 = dm.arenas.types.resolve_canonical(it2)
                            if ic2.is_valid() and Int(ic2.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .mlir_int_type(
                                    bw2, _
                                ) = dm.arenas.types.get(ic2).kind:
                                    if bw2 == 1:
                                        return (
                                            TriBool.yes if iv2
                                            != 0 else TriBool.no
                                        )
    return None


def eval_mojo_source_fn_ast_where_clauses_sema(
    fn_decl: DeclId,
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    resolved_fn_params: ImmSpan[ParamExprId, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Optional[TriBool]:
    """Fallback evaluator for `mojo_source` function AST `where` clauses when
    symbolic IR constraint discharge returns `TriBool.unknown` (e.g.
    `where AllSameInput[other_fns] and AllSameInput[_concat_many[Self.fns, other_fns]()]`).
    """
    var any_clauses = False
    var all_yes = True
    if dm.arenas.decls.is_valid_id(fn_decl):
        var fe = dm.arenas.decls.get_entry(fn_decl).copy()
        if fe.source_kind == DeclOriginSource.mojo_source:
            if case .some(f_ref) = dm.decl_ast_ref.find(fn_decl):
                var fid = f_ref[0]
                var sid = f_ref[1]
                if dm.files.has_file(fid):
                    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
                    if ast_idx != 0xFFFF_FFFF and Int(ast_idx) < len(
                        dm.files.asts
                    ):
                        if case .def_decl(dd_i) = (
                            dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
                        ):
                            var dd = dm.files.asts[Int(ast_idx)].get_def_decl(
                                dd_i
                            )
                            var wv = dm.files.asts[
                                Int(ast_idx)
                            ].view_constraints(dd.sig.where_clauses)
                            if len(wv) > 0:
                                any_clauses = True
                                var w_conds = List[ExprId](capacity=len(wv))
                                for wi in range(len(wv)):
                                    w_conds.append(wv[wi].condition)
                                var fn_sc = fe.scope
                                if dm.arenas.decls.has_signature(fn_decl):
                                    var ms = dm.arenas.decls.get_signature(
                                        fn_decl
                                    ).members_scope
                                    if ms.is_valid():
                                        fn_sc = ms
                                for wi in range(len(w_conds)):
                                    var ev = _eval_ast_where_conforms_to_sema(
                                        ast_idx,
                                        w_conds[wi],
                                        fn_sc,
                                        struct_decl,
                                        struct_pspan,
                                        fn_decl,
                                        resolved_fn_params,
                                        solver,
                                        dm,
                                        diag,
                                        call_span,
                                    )
                                    if not ev:
                                        all_yes = False
                                    elif ev.value() == TriBool.no:
                                        return TriBool.no
                                    elif ev.value() != TriBool.yes:
                                        all_yes = False
    if dm.arenas.decls.is_valid_id(struct_decl):
        var se = dm.arenas.decls.get_entry(struct_decl).copy()
        if se.source_kind == DeclOriginSource.mojo_source:
            if case .some(s_ref) = dm.decl_ast_ref.find(struct_decl):
                var sfid = s_ref[0]
                var ssid = s_ref[1]
                if dm.files.has_file(sfid):
                    var sast_idx = dm.files.entries[Int(sfid.raw)].ast_idx
                    if sast_idx != 0xFFFF_FFFF and Int(sast_idx) < len(
                        dm.files.asts
                    ):
                        if case .type_decl(td_i) = (
                            dm.files.asts[Int(sast_idx)].get_stmt(ssid).kind
                        ):
                            var td = dm.files.asts[Int(sast_idx)].get_type_decl(
                                td_i
                            )
                            var swv = dm.files.asts[
                                Int(sast_idx)
                            ].view_constraints(td.where_clauses)
                            if len(swv) > 0:
                                any_clauses = True
                                var sw_conds = List[ExprId](capacity=len(swv))
                                for wi in range(len(swv)):
                                    sw_conds.append(swv[wi].condition)
                                var st_sc = se.scope
                                if dm.arenas.decls.has_signature(struct_decl):
                                    var sms = dm.arenas.decls.get_signature(
                                        struct_decl
                                    ).members_scope
                                    if sms.is_valid():
                                        st_sc = sms
                                for wi in range(len(sw_conds)):
                                    var sev = _eval_ast_where_conforms_to_sema(
                                        sast_idx,
                                        sw_conds[wi],
                                        st_sc,
                                        struct_decl,
                                        struct_pspan,
                                        fn_decl,
                                        resolved_fn_params,
                                        solver,
                                        dm,
                                        diag,
                                        call_span,
                                    )
                                    if not sev:
                                        all_yes = False
                                    elif sev.value() == TriBool.no:
                                        return TriBool.no
                                    elif sev.value() != TriBool.yes:
                                        all_yes = False
    if any_clauses and all_yes:
        return TriBool.yes
    return None


def retry_where_with_ast_fallback(
    wchk: Tuple[Bool, Bool, ConstraintId, Bool, List[ConstraintId], String],
    is_mojoc: Bool,
    eff_fn_decl: DeclId,
    struct_decl: DeclId,
    eff_struct_pspan: SliceSpan,
    resolved_fn_params: ImmSpan[ParamExprId, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[Bool, Bool, ConstraintId, Bool, List[ConstraintId], String]:
    if not is_mojoc and (
        (not wchk[0] and wchk[5] == "where constraint inconclusive")
        or (wchk[0] and wchk[3])
    ):
        if case .some(ast_wv) = eval_mojo_source_fn_ast_where_clauses_sema(
            eff_fn_decl,
            struct_decl,
            eff_struct_pspan,
            resolved_fn_params,
            solver,
            dm,
            diag,
            call_span,
        ):
            if ast_wv == TriBool.yes:
                return (
                    True,
                    False,
                    ConstraintId.INVALID,
                    False,
                    List[ConstraintId](),
                    String(""),
                )
            if ast_wv == TriBool.no:
                return (
                    False,
                    True,
                    wchk[2],
                    False,
                    List[ConstraintId](),
                    String("where constraint violated"),
                )
    return (
        wchk[0],
        wchk[1],
        wchk[2],
        wchk[3],
        wchk[4].copy(),
        wchk[5],
    )


def _check_where_constraints_speculative(
    subst_cids: ImmSpan[ConstraintId, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    callee_decl: DeclId = DeclId.INVALID,
) -> Tuple[Bool, Bool, ConstraintId, Bool, List[ConstraintId], String]:
    """Discharges `where` constraints inside a speculative `SpecToken` for Rule E4.

    Delegates `.mojoc` uninstantiated-generic constraint checking through
    `check_mojoc_generic_where` so both `.mojoc` and `.mojo` share one live path.

    Returns `(ok, failed_where_only, failed_constraint, is_inconclusive, deferred_cids, reason)`.
    """
    var deferred_cids = List[ConstraintId]()
    if len(subst_cids) == 0:
        return (
            True,
            False,
            ConstraintId.INVALID,
            False,
            deferred_cids^,
            String(""),
        )
    var eff_cids = List[ConstraintId](capacity=len(subst_cids))
    for i in range(len(subst_cids)):
        var cid = subst_cids[i]
        if dm.arenas.constraints.is_valid_id(cid):
            var cnode = dm.arenas.constraints.get(cid)
            var folded_p = _fold_where_conforms_to_sema(
                resolve_mojo_source_alias_refs_in_pe(
                    dm, diag, cnode.proposition
                ),
                solver,
                dm,
                diag,
                call_span,
            )
            if folded_p != cnode.proposition:
                eff_cids.append(
                    dm.arenas.constraints.intern(
                        folded_p, cnode.else_message_sym, cnode.loc
                    )
                )
            else:
                eff_cids.append(cid)
        else:
            eff_cids.append(cid)
    var w_spec = solver.eval_ctx.begin_speculative_diags()
    var w_out = check_mojoc_generic_where(
        callee_decl,
        ImmSpan(eff_cids),
        solver.deferred_ctx.can_declare_implicit,
        solver,
        dm,
        diag,
        call_span,
    )
    solver.eval_ctx.discard_speculative_diags(w_spec, diag)
    solver.eval_ctx.end_speculative_diags(w_spec, diag, commit=False)

    if w_out.verdict == TriBool.no:
        var all_tup_or_sym_ok = True
        for sci in range(len(eff_cids)):
            var sc_one: List[ConstraintId] = [eff_cids[sci]]
            var w1_tok = solver.eval_ctx.begin_speculative_diags()
            var w1 = discharge_constraint_list(
                ImmSpan(sc_one),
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
                call_span,
                allow_deferral=solver.deferred_ctx.can_declare_implicit,
            )
            solver.eval_ctx.discard_speculative_diags(w1_tok, diag)
            solver.eval_ctx.end_speculative_diags(w1_tok, diag, commit=False)
            if w1.verdict != TriBool.no:
                continue
            var tup_ok = False
            if dm.arenas.constraints.is_valid_id(eff_cids[sci]):
                var prop = dm.arenas.constraints.get(eff_cids[sci]).proposition
                tup_ok = _is_tuple_or_generic_symbolic_where_prop(
                    prop, solver, dm, diag, call_span
                )
            if not tup_ok:
                all_tup_or_sym_ok = False
                break
        if all_tup_or_sym_ok:
            return (
                True,
                False,
                ConstraintId.INVALID,
                False,
                deferred_cids^,
                String(""),
            )
        var orig_failed_cid = w_out.failed_constraint
        if orig_failed_cid.is_valid():
            for fi in range(min(len(eff_cids), len(subst_cids))):
                if eff_cids[fi] == orig_failed_cid:
                    orig_failed_cid = subst_cids[fi]
                    break
        return (
            False,
            True,
            orig_failed_cid,
            False,
            deferred_cids^,
            String("where constraint violated"),
        )
    if w_out.verdict == TriBool.unknown:
        if dm.arenas.decls.is_valid_id(callee_decl):
            var ce_w0 = dm.arenas.decls.get_entry(callee_decl).copy()
            if ce_w0.source_kind == DeclOriginSource.mojoc_bytecode:
                return (
                    True,
                    False,
                    ConstraintId.INVALID,
                    True,
                    deferred_cids^,
                    String(""),
                )
        if solver.deferred_ctx.can_declare_implicit:
            deferred_cids = w_out.deferred_constraints.copy()
            return (
                True,
                False,
                ConstraintId.INVALID,
                True,
                deferred_cids^,
                String(""),
            )
        if dm.arenas.decls.is_valid_id(callee_decl):
            var ce_w = dm.arenas.decls.get_entry(callee_decl).copy()
            # Parameterless struct method with an inconclusive (symbolic/unlowered
            # alias) `where` constraint (e.g. `Span.__iter__ where Self._is_generic_as`),
            # mirroring `infer.mojo:8686` and `.mojoc` behavior.
            if (
                dm.arenas.decls.has_signature(callee_decl)
                and dm.arenas.decls.get_signature(
                    callee_decl
                ).param_decls.is_empty()
                and dm.arenas.decls.is_valid_id(ce_w.parent_decl)
                and dm.arenas.decls.get_entry(ce_w.parent_decl).kind
                == DeclKind.struct_decl
            ):
                return (
                    True,
                    False,
                    ConstraintId.INVALID,
                    True,
                    deferred_cids^,
                    String(""),
                )
        return (
            False,
            True,
            w_out.failed_constraint,
            False,
            deferred_cids^,
            String("where constraint inconclusive"),
        )
    return (
        True,
        False,
        ConstraintId.INVALID,
        False,
        deferred_cids^,
        String(""),
    )


@always_inline
def _ov_extract_origin_mut_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> Optional[Bool]:
    return extract_origin_mut_from_pe(dm, pe)


def _tuple_elements_conform_to_trait(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    raw_tid: TypeId,
    tr_tid: TypeId,
    span: FileSpan,
    depth: Int = 0,
) -> Bool:
    if depth > 4:
        return False
    if case .some(els) = is_tuple_struct_type(dm, raw_tid):
        for i in range(len(els)):
            var el_t = els[i]
            if case .some(_) = is_tuple_struct_type(dm, el_t):
                if not _tuple_elements_conform_to_trait(
                    dm, diag, solver, el_t, tr_tid, span, depth + 1
                ):
                    return False
                continue
            var q = check_trait_conformance_sema(
                dm, diag, solver.eval_ctx, el_t, tr_tid, span
            )
            if q.verdict == TriBool.no:
                return False
        return True
    return False


def _is_tuple_or_generic_symbolic_where_prop(
    prop: ParamExprId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int = 0,
) -> Bool:
    if (
        depth > 8
        or not prop.is_valid()
        or Int(prop.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return False
    match dm.arenas.param_exprs.nodes[Int(prop.raw)]:
        case .param_op(opc, args_sp, _):
            if opc == ParamOpCode.logical_and:
                var args = dm.arenas.param_exprs._snapshot_args(args_sp)
                if len(args) == 0:
                    return False
                for i in range(len(args)):
                    var sub_cid = dm.arenas.constraints.intern(
                        args[i], 0, call_span
                    )
                    var sub_list: List[ConstraintId] = [sub_cid]
                    var wt = solver.eval_ctx.begin_speculative_diags()
                    var wr = discharge_constraint_list(
                        ImmSpan(sub_list),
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
                        call_span,
                        allow_deferral=solver.deferred_ctx.can_declare_implicit,
                    )
                    solver.eval_ctx.discard_speculative_diags(wt, diag)
                    solver.eval_ctx.end_speculative_diags(
                        wt, diag, commit=False
                    )
                    if wr.verdict != TriBool.no:
                        continue
                    if not _is_tuple_or_generic_symbolic_where_prop(
                        args[i], solver, dm, diag, call_span, depth + 1
                    ):
                        return False
                return True
        case .type_conforms_to_trait(t_pe, t_ref):
            var pe_u = unwrap_upcast_downcast_pe(dm, t_pe)
            var cand_t = TypeId.INVALID
            var is_sym_pe = False
            if pe_u.is_valid() and Int(pe_u.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(pe_u.raw)]:
                    case (
                        .value(.type_val(tv))
                        | .value(.singleton_val(tv))
                        | .type_param(tv, _)
                    ):
                        cand_t = tv
                    case (
                        .param_op(_, _, _)
                        | .apply(_, _, _)
                        | .struct_extract(_, _, _)
                        | .struct_extract_named(_, _, _)
                        | .param_list_get(_, _, _)
                        | .reflect_query(_, _, _, _, _)
                        | .param_index_ref(_, _, _)
                    ):
                        is_sym_pe = True
                    case _:
                        pass
            if cand_t.is_valid():
                var tr_tid = dm.arenas.types.intern(TypeKind.trait_type(t_ref))
                if _tuple_elements_conform_to_trait(
                    dm, diag, solver, cand_t, tr_tid, call_span
                ):
                    return True
                if solver.deferred_ctx.can_declare_implicit:
                    var cc_w = pre_align_param(cand_t, dm.arenas.types)
                    if cc_w.is_valid() and Int(cc_w.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(cc_w).kind:
                            case (
                                .type_type()
                                | .type_projection(_, _, _)
                                | .mlir_deferred_type(_)
                                | .param_index_type(_, _)
                            ):
                                return True
                            case _:
                                pass
            elif is_sym_pe and solver.deferred_ctx.can_declare_implicit:
                return True
        case _:
            pass
    return False


def _remap_trait_assoc_proj_to_struct_ov(
    tid: TypeId, target_tid: TypeId, mut dm: DeclMaterializer
) -> TypeId:
    var tc = pre_align_param(tid, dm.arenas.types)
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return tid
    var eff_bt = TypeId.INVALID
    var md_raw = DeclId.INVALID
    match dm.arenas.types.get(tc).kind:
        case .type_projection(tp_bt, tp_md, _):
            eff_bt = tp_bt
            md_raw = tp_md
            if not eff_bt.is_valid():
                eff_bt = target_tid
            elif Int(eff_bt.raw) < Int(dm.arenas.types.count()):
                var ebc = pre_align_param(eff_bt, dm.arenas.types)
                if ebc.is_valid() and Int(ebc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .trait_type(_) = dm.arenas.types.get(ebc).kind:
                        eff_bt = target_tid
        case .param_decl_type(pd_a):
            var pdu_a = unwrap_import_decl_fast(dm, pd_a)
            if (
                dm.arenas.decls.is_valid_id(pdu_a)
                and dm.arenas.decls.get_entry(pdu_a).kind == DeclKind.alias_decl
            ):
                var par_a = unwrap_import_decl_fast(
                    dm, dm.arenas.decls.get_entry(pdu_a).parent_decl
                )
                if (
                    dm.arenas.decls.is_valid_id(par_a)
                    and dm.arenas.decls.get_entry(par_a).kind
                    == DeclKind.trait_decl
                ):
                    eff_bt = target_tid
                    md_raw = pdu_a
        case _:
            return tid
    if not eff_bt.is_valid() or not dm.arenas.decls.is_valid_id(md_raw):
        return tid
    var mdu = unwrap_import_decl_fast(dm, md_raw)
    var ebc2 = pre_align_param(eff_bt, dm.arenas.types)
    if (
        not dm.arenas.decls.is_valid_id(mdu)
        or not ebc2.is_valid()
        or Int(ebc2.raw) >= Int(dm.arenas.types.count())
    ):
        return tid
    if case .struct_type(bsd_r, _) = dm.arenas.types.get(ebc2).kind:
        var bsd = unwrap_import_decl_fast(dm, bsd_r)
        if dm.arenas.decls.is_valid_id(bsd) and dm.arenas.decls.has_signature(
            bsd
        ):
            var bms = dm.arenas.decls.get_signature(bsd).members_scope
            var msym = dm.arenas.decls.get_entry(mdu).name_sym
            if bms.is_valid() and msym != 0:
                var hits = dm.arenas.scopes.lookup_local(bms, msym)
                for hi in range(len(hits)):
                    var hu = unwrap_import_decl_fast(dm, hits[hi])
                    if dm.arenas.decls.is_valid_id(hu):
                        var hk = dm.arenas.decls.get_entry(hu).kind
                        if (
                            hk == DeclKind.alias_decl
                            or hk == DeclKind.param_decl
                        ):
                            return dm.arenas.types.intern(
                                TypeKind.type_projection(
                                    eff_bt, hu, ParamExprId.INVALID
                                )
                            )
    return tid


def _direct_fn_overrides_trait_fn(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    imp_fn: DeclId,
    tr_fn: DeclId,
    tr: TraitRefId,
    target_tid: TypeId,
    sd_self_tid: TypeId,
    use_site: FileSpan,
) -> Bool:
    """Returns True if direct struct/extension method `imp_fn` has the same
    callable signature as inherited trait method `tr_fn` (allowing `pos_or_kw`
    to satisfy `pos_only` `/` and matching `Self` against both `target_tid` and
    the struct's generic `sd_self_tid`)."""
    if not dm.arenas.decls.is_valid_id(
        imp_fn
    ) or not dm.arenas.decls.is_valid_id(tr_fn):
        return False
    if dm.arenas.decls.get_entry(imp_fn).kind != DeclKind.fn_decl:
        return False
    if not dm.arenas.decls.has_signature(
        imp_fn
    ) and not dm.active_decls.contains(imp_fn):
        try:
            _ = solver.materialize_decl_sig(dm, diag, imp_fn, use_site)
        except:
            pass
    if not dm.arenas.decls.has_signature(
        tr_fn
    ) and not dm.active_decls.contains(tr_fn):
        try:
            _ = solver.materialize_decl_sig(dm, diag, tr_fn, use_site)
        except:
            pass
    if not dm.arenas.decls.has_signature(
        imp_fn
    ) or not dm.arenas.decls.has_signature(tr_fn):
        return False
    var imp_u = _unpack_fn_or_generator_sig(
        dm.arenas.types, dm.arenas.decls.get_signature(imp_fn).type_id
    )
    var tr_u = _unpack_fn_or_generator_sig(
        dm.arenas.types, dm.arenas.decls.get_signature(tr_fn).type_id
    )
    if not imp_u or not tr_u:
        return False
    var it = imp_u.value()
    var tt = tr_u.value()
    var im = _fn_metadata_or_default(dm.arenas.types, it[3])
    var tm = _fn_metadata_or_default(dm.arenas.types, tt[3])
    if im.is_static != tm.is_static:
        return False
    var imp_p_raw = _snapshot_fn_params(dm.arenas.types, it[0])
    var tr_p_raw = _snapshot_fn_params(dm.arenas.types, tt[0])
    var n_imp_p = 0
    for pi in range(len(imp_p_raw)):
        if (
            imp_p_raw[pi].passing != PassingKind.implicit
            and imp_p_raw[pi].passing != PassingKind.infer_only
        ):
            n_imp_p += 1
    var n_tr_p = 0
    for pi in range(len(tr_p_raw)):
        if (
            tr_p_raw[pi].passing != PassingKind.implicit
            and tr_p_raw[pi].passing != PassingKind.infer_only
        ):
            n_tr_p += 1
    if n_imp_p != n_tr_p:
        return False
    var err_s = dm.arenas.interner.intern("__error__")
    var res_s = dm.arenas.interner.intern("__result__")
    var imp_a_raw = _snapshot_fn_params(dm.arenas.types, it[1])
    var tr_a_raw = _snapshot_fn_params(dm.arenas.types, tt[1])
    var imp_a = List[FnParamSpec](capacity=len(imp_a_raw))
    var tr_a = List[FnParamSpec](capacity=len(tr_a_raw))
    for i in range(len(imp_a_raw)):
        if imp_a_raw[i].name_sym != err_s and imp_a_raw[i].name_sym != res_s:
            imp_a.append(imp_a_raw[i])
    for i in range(len(tr_a_raw)):
        if tr_a_raw[i].name_sym != err_s and tr_a_raw[i].name_sym != res_s:
            tr_a.append(tr_a_raw[i])
    if len(imp_a) != len(tr_a):
        return False
    var tr_entry = dm.arenas.decls.get_entry(tr_fn).copy()
    var trait_decl = (
        dm.arenas.traits.get(tr).decl if tr.is_valid()
        and Int(tr.raw)
        < Int(dm.arenas.traits.count()) else tr_entry.parent_decl
    )
    var self_map_t = Dict[DeclId, ParamExprId]()
    var self_map_s = Dict[DeclId, ParamExprId]()
    if dm.arenas.decls.is_valid_id(
        trait_decl
    ) and dm.arenas.decls.has_signature(trait_decl):
        var tr_scope = dm.arenas.decls.get_signature(trait_decl).members_scope
        if tr_scope.is_valid():
            var self_hits = dm.arenas.scopes.lookup_local(
                tr_scope, StringInterner.SYM_SELF_TYPE
            )
            var t_pe = dm.arenas.param_exprs.make_type(target_tid)
            var s_pe = dm.arenas.param_exprs.make_type(
                sd_self_tid
            ) if sd_self_tid.is_valid() else t_pe
            for si in range(len(self_hits)):
                self_map_t[self_hits[si]] = t_pe
                self_map_s[self_hits[si]] = s_pe
    var p_guard = solver.eval_ctx.push_assumption_scope()
    var imp_sig_o = dm.arenas.decls.get_signature(imp_fn).copy()
    var tr_sig_o = dm.arenas.decls.get_signature(tr_fn).copy()
    var imp_pds_o = dm.arenas.decls.decl_ids_view(imp_sig_o.param_decls)
    var tr_pds_o = dm.arenas.decls.decl_ids_view(tr_sig_o.param_decls)
    var type_t_o = dm.arenas.types.type_type()
    for pi in range(min(len(imp_pds_o), len(tr_pds_o))):
        var imp_p_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(imp_pds_o[pi], type_t_o)
        )
        var tr_p_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(tr_pds_o[pi], type_t_o)
        )
        solver.eval_ctx.assumptions.union_eq(imp_p_pe, tr_p_pe)
        var is_type_p_o = False
        var chk_pd_o = imp_pds_o[pi]
        if dm.arenas.decls.is_valid_id(
            chk_pd_o
        ) and dm.arenas.decls.has_signature(chk_pd_o):
            var chk_pt_o = pre_align_param(
                dm.arenas.decls.get_signature(chk_pd_o).type_id, dm.arenas.types
            )
            if chk_pt_o.is_valid() and Int(chk_pt_o.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(chk_pt_o).kind:
                    case (
                        .type_type()
                        | .trait_type(_)
                        | .trait_intersection(_)
                        | .some_trait(_)
                        | .meta_type(_)
                        | .param_decl_type(_)
                    ):
                        is_type_p_o = True
                    case _:
                        pass
        var imp_p_map = dm.arenas.param_exprs.make_type(
            dm.arenas.types.intern(TypeKind.param_decl_type(imp_pds_o[pi]))
        ) if is_type_p_o else imp_p_pe
        if is_type_p_o:
            var tr_p_tpe = dm.arenas.param_exprs.make_type(
                dm.arenas.types.intern(TypeKind.param_decl_type(tr_pds_o[pi]))
            )
            solver.eval_ctx.assumptions.union_eq(imp_p_map, tr_p_tpe)
        self_map_t[tr_pds_o[pi]] = imp_p_map
        self_map_s[tr_pds_o[pi]] = imp_p_map
    for i in range(len(imp_a)):
        var ip = imp_a[i].passing
        var tp = tr_a[i].passing
        var pk_ok = (
            ip == tp
            or (ip == PassingKind.pos_or_kw and tp == PassingKind.pos_only)
            or (ip == PassingKind.pos_only and tp == PassingKind.pos_or_kw)
        )
        if not pk_ok:
            solver.eval_ctx.pop_assumption_scope(p_guard)
            return False
        if ip == PassingKind.kw_only and imp_a[i].name_sym != tr_a[i].name_sym:
            solver.eval_ctx.pop_assumption_scope(p_guard)
            return False
        if (
            i == 0
            and imp_a[0].name_sym == StringInterner.SYM_SELF
            and tr_a[0].name_sym == StringInterner.SYM_SELF
        ):
            continue
        if (
            (
                ip == PassingKind.variadic_vals
                or ip == PassingKind.variadic_types
            )
            and (
                tp == PassingKind.variadic_vals
                or tp == PassingKind.variadic_types
            )
            and n_imp_p > 0
            and n_imp_p == n_tr_p
        ):
            continue
        var ia_t = pre_align_param(imp_a[i].type_id, dm.arenas.types)
        if (
            imp_a[i].convention != ArgConvention.ref_arg
            and ia_t.is_valid()
            and Int(ia_t.raw) < Int(dm.arenas.types.count())
        ):
            if case .ref_type(ai_in, _, _) = dm.arenas.types.get(ia_t).kind:
                ia_t = pre_align_param(ai_in, dm.arenas.types)
        var ta_raw_t = tr_a[i].type_id
        if tr_a[i].convention != ArgConvention.ref_arg:
            var tac0 = pre_align_param(ta_raw_t, dm.arenas.types)
            if tac0.is_valid() and Int(tac0.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(ti_in, _, _) = dm.arenas.types.get(tac0).kind:
                    ta_raw_t = ti_in
        var sub_ta_t = _remap_trait_assoc_proj_to_struct_ov(
            _subst_witness_trait_type(
                ta_raw_t,
                self_map_t,
                trait_decl,
                tr_entry.parent_decl,
                target_tid,
                dm,
            ),
            target_tid,
            dm,
        )
        if solver.unify(dm, ia_t, sub_ta_t):
            continue
        var ia_res = resolve_type_projection_sema(
            resolve_mojo_source_struct_type_projection(ia_t, dm, diag),
            solver,
            dm,
            diag,
            use_site,
        )
        var sub_ta_t_res = resolve_type_projection_sema(
            resolve_mojo_source_struct_type_projection(sub_ta_t, dm, diag),
            solver,
            dm,
            diag,
            use_site,
        )
        if (ia_res != ia_t or sub_ta_t_res != sub_ta_t) and solver.unify(
            dm, ia_res, sub_ta_t_res
        ):
            continue
        var same_assoc_proj = False
        var ia_md_sym: UInt32 = 0
        var ia_c_p = pre_align_param(ia_t, dm.arenas.types)
        if ia_c_p.is_valid() and Int(ia_c_p.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(ia_c_p).kind:
                case .type_projection(_, ia_md, _):
                    if dm.arenas.decls.is_valid_id(ia_md):
                        ia_md_sym = dm.arenas.decls.get_entry(ia_md).name_sym
                case .param_decl_type(ia_pd):
                    if (
                        dm.arenas.decls.is_valid_id(ia_pd)
                        and dm.arenas.decls.get_entry(ia_pd).kind
                        == DeclKind.alias_decl
                    ):
                        ia_md_sym = dm.arenas.decls.get_entry(ia_pd).name_sym
                case _:
                    pass
        var ta_md_sym: UInt32 = 0
        var ta_c_p = pre_align_param(sub_ta_t, dm.arenas.types)
        if ta_c_p.is_valid() and Int(ta_c_p.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(ta_c_p).kind:
                case .type_projection(_, ta_md, _):
                    if dm.arenas.decls.is_valid_id(ta_md):
                        ta_md_sym = dm.arenas.decls.get_entry(ta_md).name_sym
                case .param_decl_type(ta_pd):
                    if (
                        dm.arenas.decls.is_valid_id(ta_pd)
                        and dm.arenas.decls.get_entry(ta_pd).kind
                        == DeclKind.alias_decl
                    ):
                        ta_md_sym = dm.arenas.decls.get_entry(ta_pd).name_sym
                case _:
                    pass
        if ia_md_sym == 0 or ta_md_sym == 0:
            if ia_md_sym == 0:
                if case .some(iref) = dm.decl_ast_ref.find(imp_fn):
                    var ifid = iref[0]
                    var isid = iref[1]
                    if dm.files.has_file(ifid):
                        var iast_idx = dm.files.entries[Int(ifid.raw)].ast_idx
                        if iast_idx != 0xFFFF_FFFF:
                            var i_sk = (
                                dm.files.asts[Int(iast_idx)].get_stmt(isid).kind
                            )
                            if case .def_decl(idd_i) = i_sk:
                                var idd = dm.files.asts[
                                    Int(iast_idx)
                                ].get_def_decl(idd_i)
                                var ia_v = dm.files.asts[
                                    Int(iast_idx)
                                ].view_params(idd.sig.args)
                                if (
                                    i < len(ia_v)
                                    and ia_v[i].type_expr.is_valid()
                                ):
                                    var it_u = dm.files.asts[
                                        Int(iast_idx)
                                    ].unwrap_parens(ia_v[i].type_expr)
                                    if it_u.is_valid():
                                        var it_k = (
                                            dm.files.asts[Int(iast_idx)]
                                            .get_expr(it_u)
                                            .kind
                                        )
                                        if case .attr_ref(ib_e, im_s, _) = it_k:
                                            var ibu = dm.files.asts[
                                                Int(iast_idx)
                                            ].unwrap_parens(ib_e)
                                            if ibu.is_valid():
                                                var ibk = (
                                                    dm.files.asts[Int(iast_idx)]
                                                    .get_expr(ibu)
                                                    .kind
                                                )
                                                if case .self_type_lit() = ibk:
                                                    ia_md_sym = im_s
                                                elif case .decl_ref(
                                                    ids_s, _
                                                ) = ibk:
                                                    if (
                                                        ids_s
                                                        == StringInterner.SYM_SELF_TYPE
                                                    ):
                                                        ia_md_sym = im_s
            if ta_md_sym == 0:
                if case .some(tref_a) = dm.decl_ast_ref.find(tr_fn):
                    var tfid = tref_a[0]
                    var tsid = tref_a[1]
                    if dm.files.has_file(tfid):
                        var tast_idx = dm.files.entries[Int(tfid.raw)].ast_idx
                        if tast_idx != 0xFFFF_FFFF:
                            var t_sk = (
                                dm.files.asts[Int(tast_idx)].get_stmt(tsid).kind
                            )
                            if case .def_decl(tdd_i) = t_sk:
                                var tdd = dm.files.asts[
                                    Int(tast_idx)
                                ].get_def_decl(tdd_i)
                                var ta_v = dm.files.asts[
                                    Int(tast_idx)
                                ].view_params(tdd.sig.args)
                                if (
                                    i < len(ta_v)
                                    and ta_v[i].type_expr.is_valid()
                                ):
                                    var tt_u = dm.files.asts[
                                        Int(tast_idx)
                                    ].unwrap_parens(ta_v[i].type_expr)
                                    if tt_u.is_valid():
                                        var tt_k = (
                                            dm.files.asts[Int(tast_idx)]
                                            .get_expr(tt_u)
                                            .kind
                                        )
                                        if case .attr_ref(tb_e, tm_s, _) = tt_k:
                                            var tbu = dm.files.asts[
                                                Int(tast_idx)
                                            ].unwrap_parens(tb_e)
                                            if tbu.is_valid():
                                                var tbk = (
                                                    dm.files.asts[Int(tast_idx)]
                                                    .get_expr(tbu)
                                                    .kind
                                                )
                                                if case .self_type_lit() = tbk:
                                                    ta_md_sym = tm_s
                                                elif case .decl_ref(
                                                    tds_s, _
                                                ) = tbk:
                                                    if (
                                                        tds_s
                                                        == StringInterner.SYM_SELF_TYPE
                                                    ):
                                                        ta_md_sym = tm_s
        if ia_md_sym != 0 and ia_md_sym == ta_md_sym:
            same_assoc_proj = True
        if same_assoc_proj:
            continue
        if sd_self_tid.is_valid() and sd_self_tid != target_tid:
            var sub_ta_s = _remap_trait_assoc_proj_to_struct_ov(
                _subst_witness_trait_type(
                    ta_raw_t,
                    self_map_s,
                    trait_decl,
                    tr_entry.parent_decl,
                    sd_self_tid,
                    dm,
                ),
                sd_self_tid,
                dm,
            )
            if solver.unify(dm, ia_t, sub_ta_s):
                continue
            var sub_ta_s_res = resolve_type_projection_sema(
                resolve_mojo_source_struct_type_projection(sub_ta_s, dm, diag),
                solver,
                dm,
                diag,
                use_site,
            )
            if (ia_res != ia_t or sub_ta_s_res != sub_ta_s) and solver.unify(
                dm, ia_res, sub_ta_s_res
            ):
                continue
        solver.eval_ctx.pop_assumption_scope(p_guard)
        return False
    solver.eval_ctx.pop_assumption_scope(p_guard)
    return True


def filter_struct_trait_method_candidates(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    target_tid: TypeId,
    raw_cands: List[Tuple[TraitRefId, DeclId]],
    use_site: FileSpan,
    direct_impls: List[DeclId] = List[DeclId](),
) -> List[DeclId]:
    """Filters trait member candidates inherited from conformed/ancestor traits:
    (1) drops an explicitly abstract `.mojo` trait method (`...` body) ONLY if a
        concrete candidate with a matching signature exists (or when direct struct
        overloads already exist);
    (2) prunes trait methods already overridden by a direct struct/extension
        method in `direct_impls` (keeping distinct overloads like `Weird.__ne__(Int)`
        alongside inherited `Equatable.__ne__(Self)`);
    (3) prunes ancestor trait methods overridden with matching signatures by a
        more-derived trait (`Derived(Base)` -> `Derived.foo`), keeping distinct
        overloads and non-`fn_decl` members intact."""
    var non_fns = List[DeclId]()
    var seen_decls = Set[DeclId]()
    var fn_cands = List[Tuple[TraitRefId, DeclId]]()
    var has_direct = len(direct_impls) > 0
    var sd_self_tid = TypeId.INVALID
    if has_direct:
        var ct_s = pre_align_param(target_tid, dm.arenas.types)
        if ct_s.is_valid() and Int(ct_s.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(sd_r, _) = dm.arenas.types.get(ct_s).kind:
                var sd_u = unwrap_import_decl_fast(dm, sd_r)
                if dm.arenas.decls.is_valid_id(
                    sd_u
                ) and dm.arenas.decls.has_signature(sd_u):
                    var s_st = pre_align_param(
                        dm.arenas.decls.get_signature(sd_u).type_id,
                        dm.arenas.types,
                    )
                    if s_st.is_valid() and Int(s_st.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(s_st).kind:
                            case .meta_type(si_in) | .generator_type(
                                _, si_in, _
                            ):
                                var sic = pre_align_param(
                                    si_in, dm.arenas.types
                                )
                                if sic.is_valid() and Int(sic.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .meta_type(
                                        si_in2
                                    ) = dm.arenas.types.get(sic).kind:
                                        sd_self_tid = si_in2
                                    else:
                                        sd_self_tid = sic
                            case _:
                                sd_self_tid = s_st
    for i in range(len(raw_cands)):
        var cand = raw_cands[i]
        var d = cand[1]
        if not dm.arenas.decls.is_valid_id(d) or d in seen_decls:
            continue
        seen_decls.add(d)
        if dm.arenas.decls.get_entry(d).kind == DeclKind.fn_decl:
            if has_direct:
                if dm.arenas.decls.get_entry(
                    d
                ).source_kind == DeclOriginSource.mojo_source and not _is_trait_method_default_impl(
                    dm, d
                ):
                    continue
                var overridden_by_direct = False
                for di in range(len(direct_impls)):
                    if _direct_fn_overrides_trait_fn(
                        dm,
                        diag,
                        solver,
                        direct_impls[di],
                        d,
                        cand[0],
                        target_tid,
                        sd_self_tid,
                        use_site,
                    ):
                        overridden_by_direct = True
                        break
                if overridden_by_direct:
                    continue
            fn_cands.append(cand)
        else:
            non_fns.append(d)

    var matcher = FnWitnessMatcher()
    var step1 = List[Tuple[TraitRefId, DeclId]]()
    if len(fn_cands) >= 2:
        var is_abs_flags = List[Bool](capacity=len(fn_cands))
        for i in range(len(fn_cands)):
            var fd = fn_cands[i][1]
            var is_abs = dm.arenas.decls.get_entry(
                fd
            ).source_kind == DeclOriginSource.mojo_source and not _is_trait_method_default_impl(
                dm, fd
            )
            is_abs_flags.append(is_abs)
        for i in range(len(fn_cands)):
            if not is_abs_flags[i]:
                step1.append(fn_cands[i])
                continue
            var t_abs = fn_cands[i][0]
            var hf_abs = fn_cands[i][1]
            var shadowed_by_concrete = False
            for j in range(len(fn_cands)):
                if i == j or is_abs_flags[j]:
                    continue
                var hf_conc = fn_cands[j][1]
                var mres = matcher.match_fn_witness(
                    hf_conc,
                    hf_abs,
                    target_tid,
                    t_abs,
                    solver.eval_ctx,
                    dm,
                    diag,
                    solver.m4,
                    use_site,
                )
                if mres[0] == FnWitnessMatchVerdict.matched:
                    shadowed_by_concrete = True
                    break
            if not shadowed_by_concrete:
                step1.append(fn_cands[i])
    else:
        for i in range(len(fn_cands)):
            step1.append(fn_cands[i])

    var out = List[DeclId](capacity=len(non_fns) + len(step1))
    for i in range(len(non_fns)):
        out.append(non_fns[i])
    if len(step1) <= 1:
        for i in range(len(step1)):
            out.append(step1[i][1])
        return out^

    var step1_abs = List[Bool](capacity=len(step1))
    for i in range(len(step1)):
        var fd_s1 = step1[i][1]
        step1_abs.append(
            dm.arenas.decls.get_entry(fd_s1).source_kind
            == DeclOriginSource.mojo_source
            and not _is_trait_method_default_impl(dm, fd_s1)
        )

    for i in range(len(step1)):
        var t_anc = step1[i][0]
        var hf_anc = step1[i][1]
        var is_overridden = False
        for j in range(len(step1)):
            if i == j:
                continue
            var t_der = step1[j][0]
            var hf_der = step1[j][1]
            if t_der == t_anc:
                continue
            if t_der.is_valid() and Int(t_der.raw) < Int(
                dm.arenas.traits.count()
            ):
                var der_ancs = dm.arenas.traits.snapshot_canonical_ancestors(
                    t_der
                )
                if t_anc in der_ancs:
                    var mres = matcher.match_fn_witness(
                        hf_der,
                        hf_anc,
                        target_tid,
                        t_anc,
                        solver.eval_ctx,
                        dm,
                        diag,
                        solver.m4,
                        use_site,
                    )
                    if mres[0] == FnWitnessMatchVerdict.matched:
                        is_overridden = True
                        break
            # T2-R3 #3a: deduplicate sibling abstract trait methods with
            # mutually matching signatures (e.g. `U: Abs1 & Abs2` calling `x.baz()`).
            if j < i and step1_abs[i] and step1_abs[j]:
                var m_ji = matcher.match_fn_witness(
                    hf_der,
                    hf_anc,
                    target_tid,
                    t_anc,
                    solver.eval_ctx,
                    dm,
                    diag,
                    solver.m4,
                    use_site,
                )
                if m_ji[0] == FnWitnessMatchVerdict.matched:
                    var m_ij = matcher.match_fn_witness(
                        hf_anc,
                        hf_der,
                        target_tid,
                        t_der,
                        solver.eval_ctx,
                        dm,
                        diag,
                        solver.m4,
                        use_site,
                    )
                    if m_ij[0] == FnWitnessMatchVerdict.matched:
                        is_overridden = True
                        break
        if not is_overridden:
            out.append(hf_anc)
    return out^


def collect_and_filter_trait_member_candidates(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    target_tid: TypeId,
    root_traits: List[TraitRefId],
    msym: UInt32,
    use_site: FileSpan,
) -> List[DeclId]:
    """Collects member candidates named `msym` across `root_traits` and all of
    their canonical ancestors, then filters shadowed abstract/ancestor overloads.
    """
    var tr_seen = Set[TraitRefId]()
    var tr_q = List[TraitRefId]()
    for ri in range(len(root_traits)):
        var tr_id = root_traits[ri]
        if not tr_id.is_valid():
            continue
        if tr_id not in tr_seen:
            tr_seen.add(tr_id)
            tr_q.append(tr_id)
        if Int(tr_id.raw) < Int(dm.arenas.traits.count()):
            var ancs = dm.arenas.traits.snapshot_canonical_ancestors(tr_id)
            for ai in range(len(ancs)):
                if ancs[ai].is_valid() and ancs[ai] not in tr_seen:
                    tr_seen.add(ancs[ai])
                    tr_q.append(ancs[ai])
    var raw_hits = List[Tuple[TraitRefId, DeclId]]()
    for ti in range(len(tr_q)):
        var tr_cur = tr_q[ti]
        if Int(tr_cur.raw) >= Int(dm.arenas.traits.count()):
            continue
        var td = dm.arenas.traits.get(tr_cur).decl
        if not dm.arenas.decls.is_valid_id(td):
            continue
        if not dm.arenas.decls.has_body(td) and not dm.active_decls.contains(
            td
        ):
            try:
                _ = dm.materialize_decl_body(diag, td, use_site)
            except:
                pass
        if dm.arenas.decls.has_signature(td):
            var tsig = dm.arenas.decls.get_signature(td).copy()
            if tsig.members_scope.is_valid():
                var thits = dm.arenas.scopes.lookup_local(
                    tsig.members_scope, msym
                )
                for hi in range(len(thits)):
                    raw_hits.append((tr_cur, thits[hi]))
    return filter_struct_trait_method_candidates(
        dm, diag, solver, target_tid, raw_hits, use_site
    )


def convert_tuple_type_to_tuple_struct(
    tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    """Converts a canonical `TypeKind.tuple_type` into `std.builtin.tuple.Tuple[*elems]`
    when the stdlib `Tuple` struct is available, so method lookup (`__contains__`,
    etc.) resolves against the real `Tuple` struct declaration."""
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid
    var tspan: SliceSpan
    if case .tuple_type(ts) = dm.arenas.types.get(ct).kind:
        tspan = ts
    else:
        return tid
    var tv = dm.arenas.types.type_slice_view(tspan)
    var etids = List[TypeId](capacity=len(tv))
    for i in range(len(tv)):
        etids.append(tv[i])
    var sd = lookup_std_or_prelude_struct("Tuple", solver, dm, diag, use_site)
    if not dm.arenas.decls.is_valid_id(sd) or not dm.arenas.decls.has_signature(
        sd
    ):
        return tid
    var tgp = dm.arenas.decls.get_param_specs(sd)
    var tgv = dm.arenas.types.fn_param_slice_view(tgp)
    if len(tgv) == 1 and (
        tgv[0].passing == PassingKind.variadic_vals
        or tgv[0].passing == PassingKind.variadic_types
    ):
        var elem_pes = List[ParamExprId](capacity=len(etids))
        for i in range(len(etids)):
            elem_pes.append(dm.arenas.param_exprs.make_type(etids[i]))
        var pl_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    tgv[0].type_id,
                    dm.arenas.param_exprs.push_args(ImmSpan(elem_pes)),
                )
            )
        )
        var t_params: List[ParamExprId] = [pl_pe]
        return dm.arenas.types.intern(
            TypeKind.struct_type(
                sd, dm.arenas.types.intern_param_slice(ImmSpan(t_params))
            )
        )
    if (
        len(tgv) == 2
        and tgv[0].passing == PassingKind.infer_only
        and (
            tgv[1].passing == PassingKind.variadic_vals
            or tgv[1].passing == PassingKind.variadic_types
        )
    ):
        var elem_pes = List[ParamExprId](capacity=len(etids))
        for i in range(len(etids)):
            elem_pes.append(dm.arenas.param_exprs.make_type(etids[i]))
        var ell_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.value(PValue.ellipsis_val())
        )
        var pl_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    tgv[1].type_id,
                    dm.arenas.param_exprs.push_args(ImmSpan(elem_pes)),
                )
            )
        )
        var t_params: List[ParamExprId] = [ell_pe, pl_pe]
        return dm.arenas.types.intern(
            TypeKind.struct_type(
                sd, dm.arenas.types.intern_param_slice(ImmSpan(t_params))
            )
        )
    return tid


def _lookup_type_methods_in_scope(
    receiver_tid: TypeId,
    method_sym: UInt32,
    scope: ScopeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> List[DeclId]:
    var out = List[DeclId]()
    var seen = Set[DeclId]()
    var eff_recv_tid = convert_tuple_type_to_tuple_struct(
        receiver_tid, solver, dm, diag, use_site
    )
    if case .some(st_tup) = _extract_struct_type_and_params(
        dm.arenas.types, eff_recv_tid
    ):
        var sd = st_tup[0]
        if not dm.arenas.decls.has_signature(sd):
            try:
                _ = solver.materialize_decl_sig(dm, diag, sd, use_site)
            except:
                pass
        if not dm.arenas.decls.has_body(sd) and not dm.active_decls.contains(
            sd
        ):
            try:
                _ = dm.materialize_decl_body(diag, sd, use_site)
            except:
                pass
        if dm.arenas.decls.has_signature(sd):
            var ssig = dm.arenas.decls.get_signature(sd).copy()
            if ssig.members_scope.is_valid():
                var hits = dm.arenas.scopes.lookup_local(
                    ssig.members_scope, method_sym
                )
                for i in range(len(hits)):
                    if hits[i] not in seen:
                        seen.add(hits[i])
                        out.append(hits[i])
        if scope.is_valid():
            var ext_decls = collect_lexical_extensions(
                dm, diag, scope, sd, method_sym
            )
            for ei in range(len(ext_decls)):
                if ext_decls[ei] not in seen:
                    seen.add(ext_decls[ei])
                    out.append(ext_decls[ei])
        # General trait default method lookup on conforming structs (e.g. `MutStage.__and__`, `Equatable.__ne__`).
        # Fast-path: probe trait `members_scope` for `method_sym` BEFORE checking conditional
        # conformance bounds, and skip conditional bound checking when direct overloads in `out`
        # already override all matching trait hits.
        var cids = dm.arenas.conformances.conformances_for_target(sd)
        if len(cids) > 0:
            var raw_uncond = List[Tuple[TraitRefId, DeclId]]()
            var raw_cond = List[Tuple[TraitRefId, DeclId, Bool]]()
            var tr_seen_u = Set[TraitRefId]()
            var tr_seen_c = Set[TraitRefId]()
            var any_cond_hit = False
            for ci in range(len(cids)):
                var crec = dm.arenas.conformances.get(cids[ci]).copy()
                if crec.is_erroneous or crec.spec.is_negated:
                    continue
                var tr = crec.spec.trait_ref
                if not tr.is_valid():
                    continue
                var is_cond = crec.spec.condition.is_valid()
                var cand_trs = List[TraitRefId]()
                if is_cond:
                    if tr not in tr_seen_c:
                        tr_seen_c.add(tr)
                        cand_trs.append(tr)
                        if Int(tr.raw) < Int(dm.arenas.traits.count()):
                            var ancs = (
                                dm.arenas.traits.snapshot_canonical_ancestors(
                                    tr
                                )
                            )
                            for ai in range(len(ancs)):
                                if (
                                    ancs[ai].is_valid()
                                    and ancs[ai] not in tr_seen_c
                                ):
                                    tr_seen_c.add(ancs[ai])
                                    cand_trs.append(ancs[ai])
                else:
                    if tr not in tr_seen_u:
                        tr_seen_u.add(tr)
                        cand_trs.append(tr)
                        if Int(tr.raw) < Int(dm.arenas.traits.count()):
                            var ancs = (
                                dm.arenas.traits.snapshot_canonical_ancestors(
                                    tr
                                )
                            )
                            for ai in range(len(ancs)):
                                if (
                                    ancs[ai].is_valid()
                                    and ancs[ai] not in tr_seen_u
                                ):
                                    tr_seen_u.add(ancs[ai])
                                    cand_trs.append(ancs[ai])
                var c_hits = List[Tuple[TraitRefId, DeclId]]()
                for ti in range(len(cand_trs)):
                    var ctr = cand_trs[ti]
                    if Int(ctr.raw) >= Int(dm.arenas.traits.count()):
                        continue
                    var td = dm.arenas.traits.get(ctr).decl
                    if not dm.arenas.decls.is_valid_id(td):
                        continue
                    if not dm.arenas.decls.has_signature(
                        td
                    ) and not dm.active_decls.contains(td):
                        try:
                            _ = solver.materialize_decl_sig(
                                dm, diag, td, use_site
                            )
                        except:
                            pass
                    if not dm.arenas.decls.has_body(
                        td
                    ) and not dm.active_decls.contains(td):
                        try:
                            _ = dm.materialize_decl_body(diag, td, use_site)
                        except:
                            pass
                    if dm.arenas.decls.has_signature(td):
                        var mscope = dm.arenas.decls.get_signature(
                            td
                        ).members_scope
                        if mscope.is_valid():
                            var thits = dm.arenas.scopes.lookup_local(
                                mscope, method_sym
                            )
                            for hi in range(len(thits)):
                                c_hits.append((ctr, thits[hi]))
                if len(c_hits) == 0:
                    continue
                if not is_cond:
                    for hi in range(len(c_hits)):
                        raw_uncond.append(c_hits[hi])
                else:
                    # Only check conditional conformance bound if at least one hit is not
                    # already overridden by direct struct/extension methods in `out`.
                    var unovr_hits = (
                        filter_struct_trait_method_candidates(
                            dm,
                            diag,
                            solver,
                            receiver_tid,
                            c_hits,
                            use_site,
                            out,
                        ) if len(out)
                        > 0 else List[DeclId]()
                    )
                    if len(out) == 0 or len(unovr_hits) > 0:
                        var tr_tid = dm.arenas.types.intern(
                            TypeKind.trait_type(tr)
                        )
                        var conf_ok = (
                            _check_concrete_type_conforms_to_trait_bound(
                                receiver_tid, tr_tid, solver, dm, diag, use_site
                            )
                        )
                        for hi in range(len(c_hits)):
                            if conf_ok[0]:
                                raw_uncond.append(c_hits[hi])
                            else:
                                raw_cond.append(
                                    (c_hits[hi][0], c_hits[hi][1], True)
                                )
                                any_cond_hit = True
            if len(raw_uncond) > 0:
                var filt_hits = filter_struct_trait_method_candidates(
                    dm, diag, solver, receiver_tid, raw_uncond, use_site, out
                )
                for hi in range(len(filt_hits)):
                    if filt_hits[hi] not in seen:
                        seen.add(filt_hits[hi])
                        out.append(filt_hits[hi])
            if any_cond_hit:
                var cond_raw_hits = List[Tuple[TraitRefId, DeclId]](
                    capacity=len(raw_cond)
                )
                for hi in range(len(raw_cond)):
                    cond_raw_hits.append((raw_cond[hi][0], raw_cond[hi][1]))
                var cond_filt = filter_struct_trait_method_candidates(
                    dm, diag, solver, receiver_tid, cond_raw_hits, use_site, out
                )
                for hi in range(len(cond_filt)):
                    if cond_filt[hi] not in seen:
                        seen.add(cond_filt[hi])
                        out.append(cond_filt[hi])
    else:
        if case .some(tmem) = lookup_trait_member(
            dm,
            diag,
            solver.eval_ctx,
            solver.m4,
            receiver_tid,
            method_sym,
            use_site,
        ):
            if tmem.member_decl not in seen:
                seen.add(tmem.member_decl)
                out.append(tmem.member_decl)
    return out^


def get_reflected_comparison_names(
    op: AstBinaryOp, mut interner: StringInterner
) -> Tuple[UInt32, UInt32]:
    """Maps comparison operators to `(forward_name, reflected_name)` (`05` §6.3).
    """
    match op:
        case .cmp_lt:
            return (interner.intern("__lt__"), interner.intern("__gt__"))
        case .cmp_le:
            return (interner.intern("__le__"), interner.intern("__ge__"))
        case .cmp_gt:
            return (interner.intern("__gt__"), interner.intern("__lt__"))
        case .cmp_ge:
            return (interner.intern("__ge__"), interner.intern("__le__"))
        case .cmp_eq:
            return (interner.intern("__eq__"), interner.intern("__eq__"))
        case .cmp_ne:
            return (interner.intern("__ne__"), interner.intern("__ne__"))
        case _:
            return (0, 0)


def _dtype_code_to_scalar_name(dt: UInt16) -> String:
    """Maps a KGEN `DType` code to its scalar Mojo type name."""
    if dt == 1:
        return String("Bool")
    if dt == 3:
        return String("Int")
    if dt == 4:
        return String("UInt")
    if dt == 134:
        return String("UInt8")
    if dt == 135:
        return String("Int8")
    if dt == 136:
        return String("UInt16")
    if dt == 137:
        return String("Int16")
    if dt == 138:
        return String("UInt32")
    if dt == 139:
        return String("Int32")
    if dt == 140:
        return String("UInt64")
    if dt == 141:
        return String("Int64")
    if dt == 142:
        return String("UInt128")
    if dt == 143:
        return String("Int128")
    if dt == 144:
        return String("UInt256")
    if dt == 145:
        return String("Int256")
    if dt == 79:
        return String("Float16")
    if dt == 80:
        return String("BFloat16")
    if dt == 81:
        return String("Float32")
    if dt == 82 or dt == 13:
        return String("Float64")
    return String("")


def _dtype_code_to_dtype_name(dt: UInt16) -> String:
    """Maps a KGEN `DType` code to its `DType.<name>` identifier."""
    if dt == 1:
        return String("bool")
    if dt == 3:
        return String("int")
    if dt == 4:
        return String("uint")
    if dt == 134:
        return String("uint8")
    if dt == 135:
        return String("int8")
    if dt == 136:
        return String("uint16")
    if dt == 137:
        return String("int16")
    if dt == 138:
        return String("uint32")
    if dt == 139:
        return String("int32")
    if dt == 140:
        return String("uint64")
    if dt == 141:
        return String("int64")
    if dt == 142:
        return String("uint128")
    if dt == 143:
        return String("int128")
    if dt == 144:
        return String("uint256")
    if dt == 145:
        return String("int256")
    if dt == 79:
        return String("float16")
    if dt == 80:
        return String("bfloat16")
    if dt == 81:
        return String("float32")
    if dt == 82 or dt == 13:
        return String("float64")
    return String("")


def _format_type_for_diag_rich(dm: DeclMaterializer, tid: TypeId) -> String:
    """Formats a `TypeId` for user-facing diagnostics, surfacing scalar aliases
    (`Float64`, `Float32`, `Int32`, ...), `Origin` mutability, and trait names.
    """
    var c = pre_align_param(tid, dm.arenas.types)
    if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
        return String("<invalid-type>")
    for _ in range(4):
        if case .ref_type(inner_r, _, _) = dm.arenas.types.get(c).kind:
            c = pre_align_param(inner_r, dm.arenas.types)
        elif case .meta_type(inner_m) = dm.arenas.types.get(c).kind:
            c = pre_align_param(inner_m, dm.arenas.types)
        else:
            break
        if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
            return String("<invalid-type>")
    match dm.arenas.types.get(c).kind:
        case .struct_type(d_raw, pspan):
            var d = unwrap_import_decl_fast(dm, d_raw)
            if dm.arenas.decls.is_valid_id(d):
                var dk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    d, dm.arenas.decls, dm.arenas.interner
                ) if dm.is_std_package_decl(d) else StdSymbolKind.none
                if StdSymbols.is_simd_or_scalar_kind(dk):
                    var pv = dm.arenas.types.param_slice_view(pspan)
                    if len(pv) >= 1:
                        var dt_opt = extract_dtype_from_pe(dm, pv[0])
                        var w_opt = extract_int_from_pe(dm, pv[1]) if len(
                            pv
                        ) >= 2 else Optional[Int64](Int64(1))
                        if case .some(dt) = dt_opt:
                            if dk == StdSymbolKind.scalar or (
                                Bool(w_opt) and w_opt.value() == 1
                            ):
                                var snm = _dtype_code_to_scalar_name(dt)
                                if snm != "":
                                    return snm
                            var dnm = _dtype_code_to_dtype_name(dt)
                            if dnm != "" and Bool(w_opt):
                                return String(
                                    "SIMD[DType.",
                                    dnm,
                                    ", ",
                                    String(w_opt.value()),
                                    "]",
                                )
                if dk == StdSymbolKind.origin:
                    if case .some(om) = extract_origin_mut_from_type(dm, c):
                        return String("MutOrigin") if om else String(
                            "ImmOrigin"
                        )
                return String(
                    dm.arenas.interner.resolve_ref(
                        dm.arenas.decls.get_entry(d).name_sym
                    )
                )
            return String("<struct>")
        case .simd_type(dt_e, w_e):
            var dt_opt = extract_dtype_from_pe(dm, dt_e)
            var w_opt = extract_int_from_pe(dm, w_e)
            if case .some(dt) = dt_opt:
                if Bool(w_opt) and w_opt.value() == 1:
                    var snm = _dtype_code_to_scalar_name(dt)
                    if snm != "":
                        return snm
                var dnm = _dtype_code_to_dtype_name(dt)
                if dnm != "" and Bool(w_opt):
                    return String(
                        "SIMD[DType.", dnm, ", ", String(w_opt.value()), "]"
                    )
            return String("SIMD")
        case .origin_type(m):
            if m == OriginMutability.mut():
                return String("MutOrigin")
            if m == OriginMutability.imm():
                return String("ImmOrigin")
            return String("Origin")
        case .pop_int_literal_type():
            return String("IntLiteral")
        case .pop_float_literal_type():
            return String("FloatLiteral")
        case .dtype_type():
            return String("DType")
        case .string_type():
            return String("String")
        case .mlir_index_type():
            return String("Int")
        case .mlir_opaque_type(osym):
            var os = String(dm.arenas.interner.resolve_ref(osym))
            if os == "f64":
                return String("Float64")
            if os == "f32":
                return String("Float32")
            if os == "f16":
                return String("Float16")
            if os == "bf16":
                return String("BFloat16")
            return os
        case _:
            return _type_name_for_diag(
                dm.arenas.types,
                dm.arenas.decls,
                dm.arenas.traits,
                dm.arenas.interner,
                c,
            )


def _format_arg_type_mismatch_reason(
    dm: DeclMaterializer, actual_tid: TypeId, expected_tid: TypeId
) -> String:
    var act = _format_type_for_diag_rich(dm, actual_tid)
    var exp = _format_type_for_diag_rich(dm, expected_tid)
    var act_ok = act != "" and act != "<type>" and act != "<invalid-type>"
    var exp_ok = exp != "" and exp != "<type>" and exp != "<invalid-type>"
    if act_ok and exp_ok:
        return String(
            "argument of type '",
            act,
            "' cannot be converted to expected type '",
            exp,
            "'",
        )
    if exp_ok:
        return String(
            "argument cannot be converted to expected type '", exp, "'"
        )
    return String("argument type mismatch")


def _format_trait_not_impl_reason(
    dm: DeclMaterializer, prefix: String, subject: String, trait_tid: TypeId
) -> String:
    var tr_nm = _format_type_for_diag_rich(dm, trait_tid)
    if tr_nm != "" and tr_nm != "<type>" and tr_nm != "<invalid-type>":
        return String(
            prefix,
            " '",
            subject,
            "' does not conform to required trait '",
            tr_nm,
            "'",
        )
    return String(prefix, " '", subject, "' does not conform to required trait")


def _format_param_expr_for_diag(
    dm: DeclMaterializer, pe: ParamExprId, depth: Int = 0
) -> String:
    if (
        depth > 6
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return String("")
    var cur = _unwrap_pe_for_bound(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return String("")
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .type_conforms_to_trait(t_pe, tref) | .is_refined_type(t_pe, tref):
            var lhs = _format_param_expr_for_diag(dm, t_pe, depth + 1)
            if lhs == "":
                lhs = String("_")
            var tnm = _trait_name(
                dm.arenas.traits,
                dm.arenas.decls,
                dm.arenas.interner,
                tref,
            )
            return String("conforms_to(", lhs, ", ", tnm, ")")
        case .param_op(op, args_sp, _):
            var args = dm.arenas.param_exprs._snapshot_args(args_sp)
            if op == ParamOpCode.logical_not and len(args) == 1:
                var inner = _format_param_expr_for_diag(dm, args[0], depth + 1)
                return String("not ", inner) if inner != "" else String("")
            if len(args) == 2:
                var l = _format_param_expr_for_diag(dm, args[0], depth + 1)
                var r = _format_param_expr_for_diag(dm, args[1], depth + 1)
                if l != "" and r != "":
                    if op == ParamOpCode.eq:
                        return String(l, " == ", r)
                    if op == ParamOpCode.ne:
                        return String(l, " != ", r)
                    if op == ParamOpCode.lt:
                        return String(l, " < ", r)
                    if op == ParamOpCode.le:
                        return String(l, " <= ", r)
                    if op == ParamOpCode.gt:
                        return String(l, " > ", r)
                    if op == ParamOpCode.ge:
                        return String(l, " >= ", r)
                    if op == ParamOpCode.logical_and:
                        return String(l, " and ", r)
                    if op == ParamOpCode.logical_or:
                        return String(l, " or ", r)
            return String("")
        case .type_param(tv, _):
            return _format_type_for_diag_rich(dm, tv)
        case .param_decl_ref(d_raw, _):
            var d = unwrap_import_decl_fast(dm, d_raw)
            if dm.arenas.decls.is_valid_id(d):
                return String(
                    dm.arenas.interner.resolve_ref(
                        dm.arenas.decls.get_entry(d).name_sym
                    )
                )
            return String("")
        case .value(pv):
            match pv:
                case .type_val(tv) | .singleton_val(tv):
                    return _format_type_for_diag_rich(dm, tv)
                case .int_val(iv, _):
                    return String(iv)
                case .bool_val(bv):
                    return String("True") if bv else String("False")
                case .dtype_val(dt):
                    var dnm = _dtype_code_to_dtype_name(dt)
                    return String("DType.", dnm) if dnm != "" else String(
                        "DType"
                    )
                case .string_val(sym):
                    return String("'", dm.arenas.interner.resolve_ref(sym), "'")
                case _:
                    return String("")
        case _:
            return String("")


def _format_constraint_summary_for_diag(
    dm: DeclMaterializer, cid: ConstraintId
) -> String:
    if not dm.arenas.constraints.is_valid_id(cid):
        return String("")
    var cnode = dm.arenas.constraints.get(cid)
    var prop_s = _format_param_expr_for_diag(dm, cnode.proposition)
    if prop_s != "" and prop_s != "False" and prop_s != "True":
        return prop_s
    return String("")


def _check_origin_param_mutability_escalation(
    bound_t: TypeId,
    resolved_pe: ParamExprId,
    raw_et: TypeId,
    mut dm: DeclMaterializer,
    mut eval_ctx: EvalContext,
) -> Optional[String]:
    """Enforces `07` §2.1 origin mutability direction on comptime parameters:
    rejects `ImmOrigin -> MutOrigin` escalation AND unproven parametric
    `Origin -> MutOrigin` escalation (B19e), while permitting
    `MutOrigin -> ImmOrigin` narrowing."""
    var req_mut = extract_origin_mut_from_type(dm, bound_t)
    if case .some(is_req_mut) = req_mut:
        if is_req_mut:
            var act_mut = extract_origin_mut_from_pe(dm, resolved_pe)
            if not act_mut and raw_et.is_valid():
                act_mut = extract_origin_mut_from_type(dm, raw_et)
            if case .some(is_act_mut) = act_mut:
                if not is_act_mut:
                    return Optional[String](
                        String(
                            "cannot pass 'ImmOrigin' value to parameter"
                            " expecting 'MutOrigin'"
                        )
                    )
            else:
                var par_o = is_parametric_origin_pe(dm, resolved_pe, raw_et)
                if par_o[0]:
                    var proven_mut = False
                    if par_o[1].is_valid():
                        if (
                            prove_bool_expr(
                                eval_ctx,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                PValue.symbolic_param_expr(par_o[1]),
                            )
                            == TriBool.yes
                        ):
                            proven_mut = True
                    if not proven_mut:
                        return Optional[String](
                            String(
                                "cannot pass parametric 'Origin' value to"
                                " parameter expecting 'MutOrigin'"
                            )
                        )
    return None


def check_generator_origin_mut_bounds_sema(
    g_pspecs: List[M3FnParamSpec],
    sub_exprs: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut eval_ctx: EvalContext,
) -> Optional[String]:
    """Checks `ImmOrigin -> MutOrigin` and unproven parametric
    `Origin -> MutOrigin` violations on generator alias parameter substitutions
    (`MutPointer`, `MutSpan`, `MutTileTensor`, etc.) in Phase 3 (`07` §2.1)."""
    var n = min(len(g_pspecs), len(sub_exprs))
    for pi in range(n):
        if not sub_exprs[pi].is_valid():
            continue
        var om = _check_origin_param_mutability_escalation(
            g_pspecs[pi].base.type_id,
            sub_exprs[pi],
            TypeId.INVALID,
            dm,
            eval_ctx,
        )
        if om:
            return om
    return None


def _is_nested_type_param_list_type_ov(
    tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Bool:
    """Returns True if `tid` (unwrapping `std.__MLIRType[...]`) resolves to
    `param_list_type(inner)` where `inner` is a trait/type/symbolic-trait bound
    (e.g. `_MLIR.KGENParamListType[Trait]` in `TypeList._concat`),
    distinguishing type-list packs from value packs."""
    if not tid.is_valid():
        return False
    var eff = resolve_type_projection_sema(tid, solver, dm, diag, call_span)
    var ct = pre_align_param(eff if eff.is_valid() else tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .struct_type(msd_raw, mpsp) = dm.arenas.types.get(ct).kind:
        var msd = unwrap_import_decl_fast(dm, msd_raw)
        if (
            dm.arenas.decls.is_valid_id(msd)
            and dm.is_std_package_decl(msd)
            and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                msd,
                dm.arenas.decls,
                dm.arenas.interner,
                StdSymbolKind.mlir_type_struct,
            )
            and not mpsp.is_empty()
        ):
            var mpv = dm.arenas.types.param_slice_view(mpsp)
            var inner_mt = extract_type_from_pe(dm, mpv[0])
            if inner_mt.is_valid():
                var eff2 = resolve_type_projection_sema(
                    inner_mt, solver, dm, diag, call_span
                )
                ct = pre_align_param(
                    eff2 if eff2.is_valid() else inner_mt, dm.arenas.types
                )
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .param_list_type(in2) = dm.arenas.types.get(ct).kind:
        var in2_v = in2
        var unw = _unwrap_bound_trait_target(in2_v, solver, dm, diag, call_span)
        return (
            unw[1].is_valid()
            or unw[2]
            or unw[0] == dm.arenas.types.type_type()
            or _is_symbolic_type_for_bound_cached(dm, in2_v, solver)
        )
    return False


def check_variadic_param_slot_bounds(
    pspec: M3FnParamSpec,
    bound_t: TypeId,
    q_trait: TypeId,
    resolved_pe: ParamExprId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    mut val_mismatches: List[Tuple[TypeId, TypeId, String]],
) -> Tuple[Bool, Bool, String, CandidateFailKind]:
    """Handles variadic type-pack (`*Ts: Trait`, `TypeList[Trait]`,
    `param_list_type(Trait)`) AND variadic value-pack (`*vals: T`,
    `ParameterList[T]`) parameter slots, strictly rejecting non-type values
    passed to `variadic_types`, concrete types passed to `variadic_vals`, AND
    element value type mismatches against `T` (`B19b`, `CHAL-BLOCK-6`, `R3-FIX-5`).

    Returns `(handled, ok, reason, fail_kind)` and appends all direct-unify
    value element mismatches `(actual_tid, expected_tid, err_msg)` into
    `val_mismatches` so callers verify implicit conversion across EVERY element.
    """
    var is_var_type_slot = (
        pspec.base.passing == PassingKind.variadic_types
        or pspec.passing_mode == ParamPassingMode.variadic_types
    )
    var is_var_val_slot = (
        pspec.base.passing == PassingKind.variadic_vals and not is_var_type_slot
    )
    var var_elem_bound_t = TypeId.INVALID
    if bound_t.is_valid() and Int(bound_t.raw) < Int(dm.arenas.types.count()):
        if case .param_list_type(pl_inner) = dm.arenas.types.get(bound_t).kind:
            var pl_inner_v = pl_inner
            var pl_unw = _unwrap_bound_trait_target(
                pl_inner_v, solver, dm, diag, call_span
            )
            var pl_is_type_pack = (
                pl_unw[1].is_valid()
                or pl_unw[2]
                or pl_unw[0] == dm.arenas.types.type_type()
            )
            if pl_is_type_pack:
                is_var_type_slot = True
                is_var_val_slot = False
                var_elem_bound_t = pl_inner_v
            elif _is_symbolic_type_for_bound_cached(dm, pl_inner_v, solver):
                is_var_type_slot = False
                is_var_val_slot = False
            elif _is_nested_type_param_list_type_ov(
                pl_inner_v, solver, dm, diag, call_span
            ):
                is_var_type_slot = True
                is_var_val_slot = False
                var_elem_bound_t = pl_inner_v
            elif not is_var_type_slot:
                is_var_type_slot = False
                is_var_val_slot = True
                var_elem_bound_t = pl_inner_v
        elif case .struct_type(tl_sd_raw, tl_pspan) = dm.arenas.types.get(
            bound_t
        ).kind:
            var tl_sd = unwrap_import_decl_fast(dm, tl_sd_raw)
            if dm.arenas.decls.is_valid_id(tl_sd) and dm.is_std_package_decl(
                tl_sd
            ):
                var tl_k = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    tl_sd, dm.arenas.decls, dm.arenas.interner
                )
                if tl_k == StdSymbolKind.type_list:
                    is_var_type_slot = True
                    is_var_val_slot = False
                    var al_tl = _align_struct_args_for_subst_ov(
                        tl_sd, tl_pspan, dm
                    )
                    if len(al_tl) > 0:
                        var tl_tr = extract_type_from_pe(dm, al_tl[0])
                        if tl_tr.is_valid():
                            var_elem_bound_t = tl_tr
                elif tl_k == StdSymbolKind.parameter_list:
                    var al_pl = _align_struct_args_for_subst_ov(
                        tl_sd, tl_pspan, dm
                    )
                    var pl_tr = TypeId.INVALID
                    if len(al_pl) > 0:
                        pl_tr = extract_type_from_pe(dm, al_pl[0])
                    elif not tl_pspan.is_empty():
                        pl_tr = extract_type_from_pe(
                            dm, dm.arenas.types.param_slice_view(tl_pspan)[0]
                        )
                    if _is_nested_type_param_list_type_ov(
                        pl_tr, solver, dm, diag, call_span
                    ):
                        is_var_type_slot = True
                        is_var_val_slot = False
                        var_elem_bound_t = pl_tr
                    else:
                        is_var_type_slot = False
                        is_var_val_slot = True
                        if pl_tr.is_valid():
                            var_elem_bound_t = pl_tr

    if is_var_type_slot:
        var v_q_trait = q_trait
        if var_elem_bound_t.is_valid():
            var v_unw = _unwrap_bound_trait_target(
                var_elem_bound_t, solver, dm, diag, call_span
            )
            v_q_trait = v_unw[1]
        var v_elems = _extract_variadic_type_list_elems(dm, resolved_pe)
        if len(v_elems) == 0 and _is_non_type_concrete_pval_pe(dm, resolved_pe):
            return (
                True,
                False,
                String("cannot pass value to variadic type parameter"),
                CandidateFailKind.arg_type_mismatch,
            )
        for vei in range(len(v_elems)):
            if _is_non_type_concrete_pval_pe(dm, v_elems[vei]):
                return (
                    True,
                    False,
                    String("cannot pass value to variadic type parameter"),
                    CandidateFailKind.arg_type_mismatch,
                )
            if v_q_trait.is_valid():
                var el_tid = _extract_concrete_type_from_pe(dm, v_elems[vei])
                if not el_tid.is_valid():
                    continue
                var el_chk = _check_concrete_type_conforms_to_trait_bound(
                    el_tid, v_q_trait, solver, dm, diag, call_span
                )
                if not el_chk[0]:
                    return (
                        True,
                        False,
                        el_chk[1],
                        CandidateFailKind.trait_bound,
                    )
        return (True, True, String(""), CandidateFailKind.other)

    if is_var_val_slot:
        var check_val_t = TypeId.INVALID
        var raw_val_is_symbolic = False
        var raw_val_t = (
            var_elem_bound_t if var_elem_bound_t.is_valid() else bound_t
        )
        if raw_val_t.is_valid():
            var eff_vt = resolve_type_projection_sema(
                raw_val_t, solver, dm, diag, call_span
            )
            var vt_c = pre_align_param(
                eff_vt if eff_vt.is_valid() else raw_val_t, dm.arenas.types
            )
            if vt_c.is_valid() and _is_symbolic_type_for_bound_cached(
                dm, vt_c, solver
            ):
                raw_val_is_symbolic = True
            elif vt_c.is_valid() and not _is_value_param_check_exempt_type(
                dm, vt_c
            ):
                check_val_t = vt_c
        if raw_val_is_symbolic:
            return (True, True, String(""), CandidateFailKind.other)
        var v_elems = _extract_variadic_type_list_elems(dm, resolved_pe)
        if len(v_elems) == 0:
            if _is_concrete_type_pval_pe(dm, resolved_pe):
                return (
                    True,
                    False,
                    String("cannot pass type to variadic value parameter"),
                    CandidateFailKind.arg_type_mismatch,
                )
            if check_val_t.is_valid():
                var single_vt = _infer_concrete_val_type_from_pe(
                    dm, resolved_pe
                )
                if single_vt.is_valid():
                    v_elems.append(resolved_pe)
        for vei in range(len(v_elems)):
            if _is_concrete_type_pval_pe(dm, v_elems[vei]):
                return (
                    True,
                    False,
                    String("cannot pass type to variadic value parameter"),
                    CandidateFailKind.arg_type_mismatch,
                )
        if check_val_t.is_valid():
            for vei in range(len(v_elems)):
                var el_vt = _infer_concrete_val_type_from_pe(dm, v_elems[vei])
                if not el_vt.is_valid():
                    continue
                var act_c = pre_align_param(el_vt, dm.arenas.types)
                if (
                    not act_c.is_valid()
                    or _is_symbolic_type_for_bound_cached(dm, act_c, solver)
                    or _is_value_param_check_exempt_type(dm, act_c)
                ):
                    continue
                var same_st_ok = False
                if case .struct_type(bsd_r, b_psp) = dm.arenas.types.get(
                    check_val_t
                ).kind:
                    var bsd_c = bsd_r
                    var b_psp_c = b_psp
                    if case .struct_type(asd_r, a_psp) = dm.arenas.types.get(
                        act_c
                    ).kind:
                        var asd_c = asd_r
                        var a_psp_c = a_psp
                        if unwrap_import_decl_fast(
                            dm, bsd_c
                        ) == unwrap_import_decl_fast(dm, asd_c):
                            same_st_ok = _same_struct_concrete_params_match(
                                a_psp_c, b_psp_c, solver, dm
                            )
                if (
                    not same_st_ok
                    and not _ov_mlir_prim_matches_bound(act_c, check_val_t, dm)
                    and not solver.unify(dm, act_c, check_val_t)
                ):
                    val_mismatches.append(
                        (
                            act_c,
                            check_val_t,
                            String(
                                "variadic parameter has element type '",
                                _type_name_for_diag(
                                    dm.arenas.types,
                                    dm.arenas.decls,
                                    dm.arenas.traits,
                                    dm.arenas.interner,
                                    check_val_t,
                                ),
                                "', but value has type '",
                                _type_name_for_diag(
                                    dm.arenas.types,
                                    dm.arenas.decls,
                                    dm.arenas.traits,
                                    dm.arenas.interner,
                                    act_c,
                                ),
                                "'",
                            ),
                        )
                    )
        if len(val_mismatches) > 0:
            return (
                True,
                False,
                val_mismatches[0][2],
                CandidateFailKind.arg_type_mismatch,
            )
        return (True, True, String(""), CandidateFailKind.other)

    return (False, True, String(""), CandidateFailKind.other)
