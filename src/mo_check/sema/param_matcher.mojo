"""Phase 3 ParamMatcher, ParamMatcherEnv, struct parameter slot alignment, and type projection resolution."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import (
    EvalContext,
    EvalOutcomeKind,
    WhereAssumptionSet,
    _type_is_symbolic_memo,
    _unwrap_builtin_dtype_scalar,
    _unwrap_builtin_int_scalar,
    unify_origins,
)
from mo_check.eval.comptime_cf import (
    resolve_mojo_source_alias_refs_in_pe,
    resolve_mojo_source_struct_type_projection,
)
from mo_check.eval.comptime_source_alias import (
    pe_is_variadic_pack_node,
    split_variadic_struct_pes_for_decl,
)
from mo_check.eval.propositions import (
    discharge_constraint_list,
    fold_proposition,
    prove_bool_expr,
)
from mo_check.eval.stage1_fold import (
    ApplyInlinerMemo,
    IndexParameterReplacer,
    ParamPassingMode,
    _expr_has_unbound_at_depth,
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
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
    mutability_subtypes_to,
)
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import (
    ConstraintArena,
    TraitRefArena,
)
from mo_check.ir.transform import (
    pe_contains_error,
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
    unwrap_import_decl_cached,
)
from mo_check.sema.solver_ctx import (
    SolverContext,
    _normalize_simd_param_expr_for_unify,
    are_fn_access_contracts_compatible,
    canonicalize_simd_type_for_unify,
    is_effectively_raising,
    opaque_mlir_types_compatible,
)
from mo_check.sema.traits import (
    check_trait_conformance_sema,
    emit_metatype_to_trait_conversion,
)
from .param_helpers import (
    BodyEqualityEdge,
    FnTypeMatchResult,
    NoOpImplicitConvertHook,
    ParamImplicitConvertHook,
    ParamInfSlot,
    ParamMatcherResult,
    ParamSlotState,
    UnifyOutcome,
    WherePartitionResult,
    _empty_struct_align_allowed,
    _extract_concrete_origin_id,
    _is_shadow_mlir_slot_of_ellipsis,
    _pe_has_any_slot_ref,
    _try_bind_ellipsis_origin_slot_for_align,
    align_member_alias_app_args,
    extract_dtype_from_pe,
    extract_member_alias_sig_fallback,
    extract_origin_mut_from_type,
    infer_struct_leading_origin_mut_pe,
    member_alias_has_own_params,
    resolve_alias_param_decl_pe_if_needed,
    subst_struct_member_alias_refs_in_type,
    unpack_type_proj_app_args,
    _align_concrete_pe_step,
    _align_concrete_struct_params_step,
    _align_mojoc_struct_param_lists,
    _bound_slot_pe_matches,
    _check_copyable_for_ref_decay,
    _check_slotless_nontype_pe_in_align,
    _check_struct_param_mut_compat,
    _collect_slot_deps_in_type,
    _compare_scalar_pes,
    _conventions_convertible_contravariant,
    _eval_pe_preserving_budget,
    _expand_variadic_fn_args_pair,
    _extract_tuple_pl_elems,
    _find_slot_idx_from_pe,
    _fn_convs_compatible_for_struct_compat,
    _fn_meta_compat_for_struct_compat,
    _fn_metadata_or_default,
    _is_origin_mut_struct_decl,
    _is_pos_passing_m5,
    _is_rigid_param_ref_pe,
    _is_tuple_decl_for_match,
    _list_has_only_imm_origin,
    _make_and_origin_noop,
    _pe_is_symbolic_pack_node,
    _pe_list_has_unpack,
    _rigid_slot_types_mismatch,
    _scan_fn_type_param_index_state,
    _snapshot_fn_params,
    _type_has_any_slot_ref,
    _type_has_unbound_slot_ref,
    normalize_default_error_type,
    _unpack_fn_or_generator_sig,
    _unwrap_closure_trait_fn_type,
    _unwrap_closure_trait_fn_type_or_synth,
    _unwrap_import_decl_for_param_inf,
    _unwrap_mlir_type_or_none,
    _unwrap_simd_length_pe,
    _unwrap_typelist_struct_val_pack,
    _unwrap_variadic_elem_type,
    can_zero_cost_convert_fn_types,
    canonical_param_list_val_elem_tid,
    classify_unsafe_ref_origin_conv,
    extract_bool_from_pe,
    extract_origin_id_from_pval,
    extract_origin_mut_from_pe,
    extract_struct_type_and_params,
    extract_tuple_elem_types_from_pe,
    extract_type_from_pe,
    graph_has_unbound_or_inferred_decl,
    has_free_param_ref_in_type,
    is_parametric_tuple_type,
    is_partial_lambda_fn_sig,
    is_std_none_or_none_struct_type,
    is_symbolic_or_deferred_type,
    is_symbolic_param_expr,
    is_tuple_struct_type,
    is_typelist_type,
    lookup_std_or_prelude_struct,
    normalize_singleton_origin_expr,
    normalize_singleton_origin_pval,
    normalize_variadic_struct_pspan_for_decl,
    origin_contains_unbound_or_inferred_decl,
    pre_align_param,
    safe_intern_pvalue,
    struct_param_specs_snap,
    subst_mojoc_base_type_params,
    unshift_fn_type_inner_type,
    unwrap_concrete_type_param,
    unwrap_import_decl_fast,
    unwrap_struct_generator_type,
    unwrap_upcast_downcast_pe,
)


struct ParamMatcherEnv(Movable):
    """Concrete unification & evaluation oracle used across ParamInf Stages 1-6.
    """

    var runtime_arg_types: List[Tuple[UInt32, TypeId]]
    var type_param_deps: Dict[TypeId, List[UInt32]]
    var default_param_deps: Dict[UInt32, List[UInt32]]
    var bound_slot_types: Dict[UInt32, Dict[UInt32, PValue]]
    var defaults: Dict[UInt32, PValue]
    var symbolic_defaults: Dict[UInt32, ParamExprId]
    var deferred_eval_values: Dict[ExprId, PValue]
    var slot_param_exprs: Dict[UInt32, ParamExprId]
    var implicit_param_decls: Dict[UInt32, DeclId]
    var body_equalities: List[BodyEqualityEdge]
    var where_constraints: List[ConstraintId]
    var implicit_decls: List[UInt32]
    var struct_field_extract_Cache: Dict[TypeId, List[ParamExprId]]

    def __init__(out self):
        self.runtime_arg_types = List[Tuple[UInt32, TypeId]]()
        self.type_param_deps = Dict[TypeId, List[UInt32]]()
        self.default_param_deps = Dict[UInt32, List[UInt32]]()
        self.bound_slot_types = Dict[UInt32, Dict[UInt32, PValue]]()
        self.defaults = Dict[UInt32, PValue]()
        self.symbolic_defaults = Dict[UInt32, ParamExprId]()
        self.deferred_eval_values = Dict[ExprId, PValue]()
        self.slot_param_exprs = Dict[UInt32, ParamExprId]()
        self.implicit_param_decls = Dict[UInt32, DeclId]()
        self.body_equalities = List[BodyEqualityEdge]()
        self.where_constraints = List[ConstraintId]()
        self.implicit_decls = List[UInt32]()
        self.struct_field_extract_Cache = Dict[TypeId, List[ParamExprId]]()

    def dependencies_resolved(
        self, type_id: TypeId, slots: ImmSpan[ParamInfSlot, _]
    ) -> Bool:
        if case .some(deps) = self.type_param_deps.find(type_id):
            for i in range(len(deps)):
                var dep_idx = Int(deps[i])
                if dep_idx < len(slots):
                    if not slots[dep_idx].value:
                        return False
        return True

    def dependencies_resolved_in_arena(
        self,
        type_id: TypeId,
        slots: ImmSpan[ParamInfSlot, _],
        type_arena: TypeArena,
        expr_store: ParamExprStore,
        origin_arena: OriginArena,
    ) -> Bool:
        if not self.dependencies_resolved(type_id, slots):
            return False
        if not type_id.is_valid() or Int(type_id.raw) >= Int(
            type_arena.count()
        ):
            return True
        var slot_by_decl = Dict[DeclId, Int]()
        for entry in self.implicit_param_decls.items():
            slot_by_decl[entry.value] = Int(entry.key)
        for entry in self.slot_param_exprs.items():
            var pe = entry.value
            if pe.is_valid() and Int(pe.raw) < len(expr_store.nodes):
                if case .param_decl_ref(pd, _) = expr_store.nodes[Int(pe.raw)]:
                    slot_by_decl[pd] = Int(entry.key)
        var t_deps = _collect_slot_deps_in_type(
            type_id,
            slot_by_decl,
            type_arena,
            expr_store,
            origin_arena,
        )
        for i in range(len(t_deps)):
            var dep_idx = Int(t_deps[i])
            if dep_idx < len(slots) and not slots[dep_idx].value:
                return False
        return True

    @staticmethod
    def _origin_contains_unbound_or_inferred_decl(
        origin_arena: OriginArena,
        expr_store: ParamExprStore,
        type_arena: TypeArena,
        start_oid: OriginId,
        slot_state: ParamSlotState,
    ) -> Bool:
        return origin_contains_unbound_or_inferred_decl(
            origin_arena, expr_store, type_arena, start_oid, slot_state
        )

    @staticmethod
    def _expr_has_unbound_or_inferred_decl(
        type_arena: TypeArena,
        expr_store: ParamExprStore,
        origin_arena: OriginArena,
        start_eid: ParamExprId,
        include_decl: Bool,
    ) -> Bool:
        return graph_has_unbound_or_inferred_decl(
            type_arena,
            expr_store,
            origin_arena,
            False,
            start_eid.raw,
            include_decl,
        )

    @staticmethod
    def _type_has_index_or_implicit_origin(
        type_arena: TypeArena,
        expr_store: ParamExprStore,
        origin_arena: OriginArena,
        start_tid: TypeId,
    ) -> Bool:
        return graph_has_unbound_or_inferred_decl(
            type_arena, expr_store, origin_arena, True, start_tid.raw, False
        )

    @staticmethod
    def _graph_has_unbound_or_inferred_decl(
        type_arena: TypeArena,
        expr_store: ParamExprStore,
        origin_arena: OriginArena,
        start_is_type: Bool,
        start_raw: UInt32,
        include_decl: Bool,
    ) -> Bool:
        return graph_has_unbound_or_inferred_decl(
            type_arena,
            expr_store,
            origin_arena,
            start_is_type,
            start_raw,
            include_decl,
        )

    @staticmethod
    def _slot_is_symbolic_or_unbound(
        slot: ParamInfSlot, expr_store: ParamExprStore
    ) -> Bool:
        if slot.has_symbolic_quote or slot.explicitly_unbound:
            return True
        if not slot.value:
            return True
        if case .some(pv) = slot.value:
            if case .symbolic_param_expr(eid) = pv:
                if eid.is_valid() and Int(eid.raw) < len(expr_store.nodes):
                    var node = expr_store.nodes[Int(eid.raw)]
                    if case .quote_node(_) = node:
                        return True
                    if case .param_index_ref(_, _, _) = node:
                        return True
                    if case .param_decl_ref(_, _) = node:
                        return slot.state == ParamSlotState.bound_inferred
        return False

    @staticmethod
    def _slot_is_symbolic_or_unbound(
        slot: ParamInfSlot,
        expr_store: ParamExprStore,
        type_arena: TypeArena,
        origin_arena: OriginArena,
    ) -> Bool:
        if slot.has_symbolic_quote or slot.explicitly_unbound or not slot.value:
            return True
        if case .some(pv) = slot.value:
            match pv:
                case .symbolic_param_expr(eid):
                    if eid.is_valid() and Int(eid.raw) < len(expr_store.nodes):
                        var node = expr_store.nodes[Int(eid.raw)]
                        if case .quote_node(_) = node:
                            return True
                        if case .param_index_ref(_, _, _) = node:
                            return True
                        if case .param_decl_ref(_, _) = node:
                            return slot.state == ParamSlotState.bound_inferred
                        if case .origin_eq(la, ra) = node:
                            return Self._origin_contains_unbound_or_inferred_decl(
                                origin_arena,
                                expr_store,
                                type_arena,
                                la,
                                slot.state,
                            ) or Self._origin_contains_unbound_or_inferred_decl(
                                origin_arena,
                                expr_store,
                                type_arena,
                                ra,
                                slot.state,
                            )
                case .origin_val(oid):
                    return Self._origin_contains_unbound_or_inferred_decl(
                        origin_arena, expr_store, type_arena, oid, slot.state
                    )
                case .origin_set_val(set_span):
                    var elems = origin_arena.snapshot_origin_set(set_span)
                    for i in range(len(elems)):
                        if case .parametric(e) = elems[i].mutability:
                            if Self._expr_has_unbound_or_inferred_decl(
                                type_arena,
                                expr_store,
                                origin_arena,
                                e,
                                slot.state == ParamSlotState.bound_inferred,
                            ):
                                return True
                        if Self._origin_contains_unbound_or_inferred_decl(
                            origin_arena,
                            expr_store,
                            type_arena,
                            elems[i].origin,
                            slot.state,
                        ):
                            return True
                case .ref_pack_val(elems_span, orig):
                    if Self._origin_contains_unbound_or_inferred_decl(
                        origin_arena, expr_store, type_arena, orig, slot.state
                    ):
                        return True
                    var args = expr_store._snapshot_args(elems_span)
                    for i in range(len(args)):
                        if Self._expr_has_unbound_or_inferred_decl(
                            type_arena,
                            expr_store,
                            origin_arena,
                            args[i],
                            slot.state == ParamSlotState.bound_inferred,
                        ):
                            return True
                case .type_val(tid):
                    if slot.state == ParamSlotState.bound_inferred:
                        var tm = Dict[TypeId, Bool]()
                        var em = Dict[ParamExprId, Bool]()
                        return _type_is_symbolic_memo(
                            type_arena,
                            expr_store,
                            True,
                            origin_arena,
                            tid,
                            tm,
                            em,
                        )
                    return Self._type_has_index_or_implicit_origin(
                        type_arena, expr_store, origin_arena, tid
                    )
                case _:
                    pass
        return False

    def match_type_into_slots(
        self,
        expected_type: TypeId,
        actual_type: TypeId,
        mut slots: List[ParamInfSlot],
    ) -> Bool:
        """Runs pre-populated or structural ParamMatcher into `slots` (MOCO-3300).
        """
        if not expected_type.is_valid() or not actual_type.is_valid():
            return False
        var made_binding = False
        if case .some(inferred) = self.bound_slot_types.find(actual_type.raw):
            for entry in inferred.items():
                var s_idx = Int(entry.key)
                if s_idx < len(slots) and not slots[s_idx].value:
                    slots[s_idx].value = entry.value
                    slots[s_idx].state = ParamSlotState.bound_inferred
                    made_binding = True
        return made_binding

    def match_type_into_slots_structural(
        self,
        expected_type: TypeId,
        actual_type: TypeId,
        mut slots: List[ParamInfSlot],
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        use_site: FileSpan = FileSpan.INVALID,
    ) -> Bool:
        """Runs full `ParamMatcher` structural unification from `actual_type` against `expected_type`.
        """
        var hook = NoOpImplicitConvertHook()
        var matcher = ParamMatcher()
        var before_bound = 0
        for i in range(len(slots)):
            if slots[i].value:
                before_bound += 1
        var _res = matcher.match_types_with_slots(
            actual_type,
            expected_type,
            slots,
            self,
            hook,
            solver,
            dm,
            diag,
            use_site,
            allow_implicit=False,
            is_speculative=True,
        )
        var after_bound = 0
        for i in range(len(slots)):
            if slots[i].value:
                after_bound += 1
        return after_bound > before_bound or self.match_type_into_slots(
            expected_type, actual_type, slots
        )

    def eval_deferred_explicit(
        self,
        expr_id: ExprId,
        resolved_spec_tid: TypeId,
        slots: ImmSpan[ParamInfSlot, _],
    ) -> Optional[PValue]:
        if not expr_id.is_valid() or not self.dependencies_resolved(
            resolved_spec_tid, slots
        ):
            return None
        if case .some(val) = self.deferred_eval_values.find(expr_id):
            return val
        return None

    def _eval_default_impl(
        self,
        mut diag: DiagnosticEngine,
        slot_idx: Int,
        slots: ImmSpan[ParamInfSlot, _],
        mut expr_store: ParamExprStore,
        has_arenas: Bool,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        allow_symbolic_quote: Bool,
    ) -> Optional[PValue]:
        if slots[slot_idx].explicitly_unbound:
            return None
        var type_deps_ok = True
        if case .some(t_deps) = self.type_param_deps.find(
            slots[slot_idx].spec.base.type_id
        ):
            for i in range(len(t_deps)):
                var dep_idx = Int(t_deps[i])
                if dep_idx < len(slots):
                    var dep_sym = Self._slot_is_symbolic_or_unbound(
                        slots[dep_idx], expr_store, type_arena, origin_arena
                    ) if has_arenas else Self._slot_is_symbolic_or_unbound(
                        slots[dep_idx], expr_store
                    )
                    if dep_sym:
                        type_deps_ok = False
                        break
        var def_deps_ok = True
        if case .some(def_deps) = self.default_param_deps.find(
            UInt32(slot_idx)
        ):
            for i in range(len(def_deps)):
                var dep_idx = Int(def_deps[i])
                if dep_idx < len(slots):
                    var dep_sym = Self._slot_is_symbolic_or_unbound(
                        slots[dep_idx], expr_store, type_arena, origin_arena
                    ) if has_arenas else Self._slot_is_symbolic_or_unbound(
                        slots[dep_idx], expr_store
                    )
                    if dep_sym:
                        def_deps_ok = False
                        break
        var sym_def_opt = self.symbolic_defaults.find(UInt32(slot_idx))
        if (
            not sym_def_opt
            and slots[slot_idx].spec.base.default_expr.is_valid()
        ):
            sym_def_opt = slots[slot_idx].spec.base.default_expr
        if not type_deps_ok or not def_deps_ok:
            if allow_symbolic_quote:
                if case .some(sym_default) = sym_def_opt:
                    var quoted = expr_store.intern(
                        ParamExprNode.quote_node(sym_default)
                    )
                    return PValue.symbolic_param_expr(quoted)
            return None
        if case .some(val) = self.defaults.find(UInt32(slot_idx)):
            return val
        if case .some(sym_default) = sym_def_opt:
            var bindings = List[ParamExprId](capacity=len(slots))
            var decl_map = Dict[DeclId, ParamExprId]()
            for j in range(len(slots)):
                if case .some(sv) = slots[j].value:
                    var pe = _pvalue_to_param_expr(expr_store, sv)
                    bindings.append(pe)
                    if case .some(pd) = self.implicit_param_decls.find(
                        UInt32(j)
                    ):
                        decl_map[pd] = pe
                else:
                    bindings.append(ParamExprId.INVALID)
            var replacer = IndexParameterReplacer.full(ImmSpan(bindings))
            var _sp_pm1 = diag.begin_spec_scope()
            var sub = replacer.replace_expr(
                sym_default,
                expr_store,
                type_arena,
                origin_arena,
                diag,
                FileSpan.INVALID,
            )
            diag.end_spec_scope_rollback(_sp_pm1)
            var trait_arena = TraitRefArena()
            var local_constraints = ConstraintArena()
            if len(decl_map) > 0:
                sub = subst_decl_refs_in_pe(
                    sub,
                    decl_map,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    local_constraints,
                    fold_ops=True,
                    unwrap_upcast=False,
                )
            if _expr_has_unbound_at_depth(
                sub,
                0,
                expr_store,
                type_arena,
                origin_arena,
                local_constraints,
            ):
                if allow_symbolic_quote:
                    return PValue.symbolic_param_expr(
                        expr_store.intern(ParamExprNode.quote_node(sym_default))
                    )
                return None
            var eval_ctx = EvalContext()
            var inliner = ApplyInlinerMemo()
            var _sp_pm2 = diag.begin_spec_scope()
            var ev = eval_param_expr_with_inliner(
                sub,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                FileSpan.INVALID,
            )
            diag.end_spec_scope_rollback(_sp_pm2)
            if ev.kind == EvalOutcomeKind.folded:
                return ev.value
            if allow_symbolic_quote:
                return PValue.symbolic_param_expr(
                    expr_store.intern(ParamExprNode.quote_node(sym_default))
                )
            return PValue.symbolic_param_expr(sub)
        return None

    def eval_default(
        self,
        mut diag: DiagnosticEngine,
        slot_idx: Int,
        slots: ImmSpan[ParamInfSlot, _],
        mut expr_store: ParamExprStore,
        allow_symbolic_quote: Bool = False,
    ) -> Optional[PValue]:
        var empty_types = TypeArena()
        var empty_origins = OriginArena(0, 0)
        return self._eval_default_impl(
            diag,
            slot_idx,
            slots,
            expr_store,
            False,
            empty_types,
            empty_origins,
            allow_symbolic_quote,
        )

    def eval_default(
        self,
        mut diag: DiagnosticEngine,
        slot_idx: Int,
        slots: ImmSpan[ParamInfSlot, _],
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        allow_symbolic_quote: Bool = False,
    ) -> Optional[PValue]:
        return self._eval_default_impl(
            diag,
            slot_idx,
            slots,
            expr_store,
            True,
            type_arena,
            origin_arena,
            allow_symbolic_quote,
        )

    def partition_where_constraints(
        self,
        mut diag: DiagnosticEngine,
        slots: ImmSpan[ParamInfSlot, _],
        mut assumptions: WhereAssumptionSet,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        allow_deferral: Bool,
        constraint_arena: ConstraintArena = ConstraintArena(),
    ) -> WherePartitionResult:
        var empty_origins = OriginArena(0, 0)
        return self._partition_where_constraints_impl(
            diag,
            False,
            empty_origins,
            slots,
            assumptions,
            expr_store,
            type_arena,
            constraint_arena,
            allow_deferral,
        )

    def partition_where_constraints(
        self,
        mut diag: DiagnosticEngine,
        slots: ImmSpan[ParamInfSlot, _],
        mut assumptions: WhereAssumptionSet,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        allow_deferral: Bool,
        constraint_arena: ConstraintArena = ConstraintArena(),
    ) -> WherePartitionResult:
        return self._partition_where_constraints_impl(
            diag,
            True,
            origin_arena,
            slots,
            assumptions,
            expr_store,
            type_arena,
            constraint_arena,
            allow_deferral,
        )

    def _partition_where_constraints_impl(
        self,
        mut diag: DiagnosticEngine,
        has_origin_arena: Bool,
        mut origin_arena: OriginArena,
        slots: ImmSpan[ParamInfSlot, _],
        mut assumptions: WhereAssumptionSet,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        constraint_arena: ConstraintArena,
        allow_deferral: Bool,
    ) -> WherePartitionResult:
        var unprovable = List[ConstraintId]()
        var deferred = List[ConstraintId]()
        if len(self.where_constraints) == 0:
            return WherePartitionResult(unprovable^, deferred^)

        var bindings = List[ParamExprId](capacity=len(slots))
        var is_local = List[Bool](capacity=len(slots))
        var has_unbound = False
        var decl_map = Dict[DeclId, ParamExprId]()
        for i in range(len(slots)):
            if case .some(pv) = slots[i].value:
                var pe = _pvalue_to_param_expr(expr_store, pv)
                bindings.append(pe)
                is_local.append(slots[i].has_symbolic_quote)
                if case .some(pd) = self.implicit_param_decls.find(UInt32(i)):
                    decl_map[pd] = pe
            else:
                bindings.append(ParamExprId.INVALID)
                is_local.append(False)
                has_unbound = True

        var repl = IndexParameterReplacer.partial_with_locals(
            ImmSpan(bindings), Dict[UInt16, ParamExprId]()
        ) if has_unbound else IndexParameterReplacer.full(ImmSpan(bindings))

        var eval_ctx = EvalContext()
        var trait_arena = TraitRefArena()
        var inliner = ApplyInlinerMemo()
        var mut_c_arena = ConstraintArena()

        # Copy caller assumptions into eval_ctx.assumptions cleanly
        eval_ctx.assumptions.eq_parent = assumptions.eq_parent.copy()
        eval_ctx.assumptions.negated_eq_pairs = (
            assumptions.negated_eq_pairs.copy()
        )
        eval_ctx.assumptions.trait_bounds = assumptions.trait_bounds.copy()
        eval_ctx.assumptions.negated_trait_bounds = (
            assumptions.negated_trait_bounds.copy()
        )
        eval_ctx.assumptions.declared_traits = (
            assumptions.declared_traits.copy()
        )
        eval_ctx.assumptions.declared_negated_traits = (
            assumptions.declared_negated_traits.copy()
        )
        eval_ctx.assumptions.int_facts = assumptions.int_facts.copy()
        eval_ctx.assumptions.raw_facts = assumptions.raw_facts.copy()
        eval_ctx.assumptions.negated_raw_facts = (
            assumptions.negated_raw_facts.copy()
        )
        eval_ctx.assumptions.slot_expr_bindings = (
            assumptions.slot_expr_bindings.copy()
        )
        eval_ctx.assumptions.fixed_values = assumptions.fixed_values.copy()
        eval_ctx.assumptions.assumed_origin_eqs = (
            assumptions.assumed_origin_eqs.copy()
        )
        var scope_guard = eval_ctx.push_assumption_scope()

        for ci in range(len(self.where_constraints)):
            var cid = self.where_constraints[ci]
            if not constraint_arena.is_valid_id(cid):
                # Without external ConstraintArena, treat unknown valid id conservatively
                if allow_deferral and has_unbound:
                    deferred.append(cid)
                else:
                    unprovable.append(cid)
                continue
            var cnode = constraint_arena.get(cid)
            var _sp_pm3 = diag.begin_spec_scope()
            var sub_prop = repl.replace_expr(
                cnode.proposition,
                expr_store,
                type_arena,
                origin_arena,
                mut_c_arena,
                diag,
                cnode.loc,
            )
            diag.end_spec_scope_rollback(_sp_pm3)
            if len(decl_map) > 0:
                sub_prop = subst_decl_refs_in_pe(
                    sub_prop,
                    decl_map,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    mut_c_arena,
                    fold_ops=True,
                    unwrap_upcast=False,
                )

            if pe_contains_error(
                sub_prop,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                constraint_arena,
            ):
                unprovable.append(cid)
                continue

            var _sp_pm4 = diag.begin_spec_scope()
            var f_res = fold_proposition(
                sub_prop,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                cnode.loc,
            )
            diag.end_spec_scope_rollback(_sp_pm4)
            if f_res[1].kind == EvalOutcomeKind.error_poisoned:
                unprovable.append(cid)
                continue
            var v = f_res[0]
            if v == TriBool.yes:
                eval_ctx.assumptions.push_cond_assumptions(
                    sub_prop, expr_store, trait_arena, invert=False
                )
                continue
            if v == TriBool.no:
                unprovable.append(cid)
                continue
            # TriBool.unknown
            if allow_deferral and (
                has_unbound
                or _expr_has_unbound_at_depth(
                    sub_prop,
                    0,
                    expr_store,
                    type_arena,
                    origin_arena,
                    constraint_arena,
                )
                or Self._expr_has_unbound_or_inferred_decl(
                    type_arena,
                    expr_store,
                    origin_arena,
                    sub_prop,
                    include_decl=True,
                )
            ):
                deferred.append(cid)
                eval_ctx.assumptions.push_cond_assumptions(
                    sub_prop, expr_store, trait_arena, invert=False
                )
            else:
                unprovable.append(cid)

        eval_ctx.pop_assumption_scope(scope_guard)
        return WherePartitionResult(unprovable=unprovable^, deferred=deferred^)


struct ParamMatcher(Copyable, Deinitable):
    """Unifies actual argument/parameter types and values against expected parameter specs.

    - Enforces `pre_align_param` (`canonical_id` unwrapping).
    - Keeps `ParamIndexType`/`ParamDeclType` rigid unless bound in active `ParamInfSlot`s
      or equal under `WhereAssumptionSet` (`MOCO-4355`).
    - Returns `UnifyOutcome.poisoned` on `ErrorType`/`ErrorPVal` (Rule E3).
    - Applies `SingletonOriginNormalizer` (`T2-E7`).
    - Queries `check_trait_conformance_sema` FIRST on speculative trials (never calls
      `emit_metatype_to_trait_conversion` on failing/unknown speculative paths!).
    - Preserves `VariadicPack` compatibility (`MOCO-5418`) and checks `NonmaterializableTarget`.
    """

    var _memo_bound_cnt: Int
    var _type_match_memo: Dict[UInt64, Bool]
    var _align_struct_memo: Dict[UInt64, Bool]
    var _fn_compat_memo: Dict[UInt64, UInt8]

    def __init__(out self):
        self._memo_bound_cnt = -1
        self._type_match_memo = Dict[UInt64, Bool]()
        self._align_struct_memo = Dict[UInt64, Bool]()
        self._fn_compat_memo = Dict[UInt64, UInt8]()

    def _sync_memo_epoch(
        mut self, slots: List[ParamInfSlot], reset: Bool = False
    ) -> Int:
        var bc = 0
        for i in range(len(slots)):
            if slots[i].state != ParamSlotState.unbound:
                bc += 1
        if reset or bc != self._memo_bound_cnt:
            self._type_match_memo.clear()
            self._align_struct_memo.clear()
            self._fn_compat_memo.clear()
            self._memo_bound_cnt = bc
        return bc

    def match_types_with_slots[
        C: ParamImplicitConvertHook
    ](
        mut self,
        actual_tid: TypeId,
        expected_tid: TypeId,
        mut slots: List[ParamInfSlot],
        env: ParamMatcherEnv,
        mut hook: C,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        use_site: FileSpan = FileSpan.INVALID,
        allow_implicit: Bool = True,
        is_speculative: Bool = True,
        pre_substituted_bound_slots: Bool = False,
    ) -> ParamMatcherResult:
        var a_can = pre_align_param(actual_tid, dm.arenas.types)
        var e_can = pre_align_param(expected_tid, dm.arenas.types)

        if not a_can.is_valid() or not e_can.is_valid():
            return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)
        if dm.arenas.types.is_error_type(a_can):
            if case .error_type(d) = dm.arenas.types.get(a_can).kind:
                return ParamMatcherResult(
                    UnifyOutcome.poisoned(d), 0, 0, 0, False
                )
        if dm.arenas.types.is_error_type(e_can):
            if case .error_type(d) = dm.arenas.types.get(e_can).kind:
                return ParamMatcherResult(
                    UnifyOutcome.poisoned(d), 0, 0, 0, False
                )

        # Build slot lookup maps (omit already-bound non-ellipsis slots when
        # `expected_tid` has already been pre-substituted with those bound
        # slots, so caller-scope rigid params sharing the same `DeclId` in
        # self-referential instantiations like `FusedSimd[Self, K3]` are not
        # re-matched as callee slots, while keeping wildcard `ellipsis_val`
        # slots that post-Stage-5 revalidation leaves unsubstituted).
        var slot_by_decl = Dict[DeclId, Int]()
        for entry in env.implicit_param_decls.items():
            var si_e = Int(entry.key)
            if (
                pre_substituted_bound_slots
                and si_e >= 0
                and si_e < len(slots)
                and slots[si_e].state != ParamSlotState.unbound
                and not slots[si_e].explicitly_unbound
                and slots[si_e].value.__bool__()
            ):
                var is_ell_sl = False
                match slots[si_e].value.value():
                    case .ellipsis_val():
                        is_ell_sl = True
                    case .symbolic_param_expr(spe_sl):
                        var su_sl = unwrap_upcast_downcast_pe(dm, spe_sl)
                        if su_sl.is_valid() and Int(su_sl.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(.ellipsis_val()) = (
                                dm.arenas.param_exprs.nodes[Int(su_sl.raw)]
                            ):
                                is_ell_sl = True
                    case _:
                        pass
                if not is_ell_sl:
                    continue
            slot_by_decl[entry.value] = si_e
        for entry in env.slot_param_exprs.items():
            var si_e = Int(entry.key)
            if (
                pre_substituted_bound_slots
                and si_e >= 0
                and si_e < len(slots)
                and slots[si_e].state != ParamSlotState.unbound
                and not slots[si_e].explicitly_unbound
                and slots[si_e].value.__bool__()
            ):
                var is_ell_sl2 = False
                match slots[si_e].value.value():
                    case .ellipsis_val():
                        is_ell_sl2 = True
                    case .symbolic_param_expr(spe_sl2):
                        var su_sl2 = unwrap_upcast_downcast_pe(dm, spe_sl2)
                        if su_sl2.is_valid() and Int(su_sl2.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(.ellipsis_val()) = (
                                dm.arenas.param_exprs.nodes[Int(su_sl2.raw)]
                            ):
                                is_ell_sl2 = True
                    case _:
                        pass
                if not is_ell_sl2:
                    continue
            var pe = entry.value
            if pe.is_valid() and Int(pe.raw) < len(dm.arenas.param_exprs.nodes):
                if case .param_decl_ref(pd, _) = dm.arenas.param_exprs.nodes[
                    Int(pe.raw)
                ]:
                    slot_by_decl[pd] = si_e

        return self._match_types_rec(
            a_can,
            e_can,
            slots,
            slot_by_decl,
            hook,
            solver,
            dm,
            diag,
            use_site,
            allow_implicit,
            is_speculative,
            depth=0,
        )

    def _bind_or_check_slot(
        self,
        slot_idx: Int,
        pv: PValue,
        mut slots: List[ParamInfSlot],
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
    ) -> UnifyOutcome:
        if slot_idx < 0 or slot_idx >= len(slots):
            return UnifyOutcome.failed()
        if slots[slot_idx].explicitly_unbound:
            return UnifyOutcome.failed()
        var norm_pv = normalize_singleton_origin_pval(
            pv, dm.arenas.types, dm.arenas.decls, dm.arenas.interner
        )
        if case .error_pval(d) = norm_pv:
            return UnifyOutcome.poisoned(d)
        if case .type_val(tv) = norm_pv:
            var tc = pre_align_param(tv, dm.arenas.types)
            if dm.arenas.types.is_error_type(tc):
                if case .error_type(d) = dm.arenas.types.get(tc).kind:
                    return UnifyOutcome.poisoned(d)
        if case .some(existing) = slots[slot_idx].value:
            var norm_ex = normalize_singleton_origin_pval(
                existing, dm.arenas.types, dm.arenas.decls, dm.arenas.interner
            )
            if norm_ex == norm_pv:
                return UnifyOutcome.unified()
            var ex_is_ell = False
            match norm_ex:
                case .ellipsis_val():
                    ex_is_ell = True
                case .symbolic_param_expr(spe_ex):
                    var su_ex = unwrap_upcast_downcast_pe(dm, spe_ex)
                    if su_ex.is_valid() and Int(su_ex.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(su_ex.raw)]
                        ):
                            ex_is_ell = True
                case _:
                    pass
            var pv_is_ell = False
            match norm_pv:
                case .ellipsis_val():
                    pv_is_ell = True
                case .symbolic_param_expr(spe_pv):
                    var su_pv = unwrap_upcast_downcast_pe(dm, spe_pv)
                    if su_pv.is_valid() and Int(su_pv.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(su_pv.raw)]
                        ):
                            pv_is_ell = True
                case _:
                    pass
            if ex_is_ell:
                if not pv_is_ell:
                    slots[slot_idx].value = norm_pv
                return UnifyOutcome.unified()
            if pv_is_ell:
                return UnifyOutcome.unified()
            if case .type_val(t_ex) = norm_ex:
                if case .type_val(t_new) = norm_pv:
                    if solver.unify(dm, t_ex, t_new):
                        return UnifyOutcome.unified()
                    if not is_symbolic_or_deferred_type(
                        dm, t_ex
                    ) and not is_symbolic_or_deferred_type(dm, t_new):
                        var it_o = _align_concrete_types_iter(
                            t_new,
                            t_ex,
                            solver,
                            dm,
                            diag,
                            FileSpan.INVALID,
                            False,
                            True,
                            False,
                            False,
                        )
                        if case .unified() = it_o:
                            return UnifyOutcome.unified()
                        if case .poisoned(_) = it_o:
                            return it_o
                    return UnifyOutcome.failed()
            if case .origin_val(o_ex) = norm_ex:
                if case .origin_val(o_new) = norm_pv:
                    if (
                        unify_origins(
                            solver.eval_ctx,
                            dm.arenas.origins,
                            dm.arenas.param_exprs,
                            o_ex,
                            o_new,
                        )
                        == TriBool.yes
                    ):
                        return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
            var pe_ex = _pvalue_to_param_expr(dm.arenas.param_exprs, norm_ex)
            var pe_new = _pvalue_to_param_expr(dm.arenas.param_exprs, norm_pv)
            if case .some(dx_pe) = extract_dtype_from_pe(dm, pe_ex):
                if case .some(dn_pe) = extract_dtype_from_pe(dm, pe_new):
                    if dx_pe == dn_pe:
                        return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
            var tx_pe = extract_type_from_pe(dm, pe_ex)
            var tn_pe = extract_type_from_pe(dm, pe_new)
            if tx_pe.is_valid() and tn_pe.is_valid():
                if solver.unify(dm, tx_pe, tn_pe):
                    return UnifyOutcome.unified()
            if solver.eval_ctx.assumptions.are_identical_under_assumptions(
                pe_ex, pe_new
            ):
                return UnifyOutcome.unified()
            return UnifyOutcome.failed()
        slots[slot_idx].value = norm_pv
        slots[slot_idx].state = ParamSlotState.bound_inferred
        return UnifyOutcome.unified()

    def _match_param_expr_into_slots(
        mut self,
        actual_pe: ParamExprId,
        expected_pe: ParamExprId,
        mut slots: List[ParamInfSlot],
        slot_by_decl: Dict[DeclId, Int],
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        use_site: FileSpan,
        depth: Int,
    ) -> UnifyOutcome:
        if depth > 64:
            return UnifyOutcome.failed()
        var a_pe = normalize_singleton_origin_expr(
            actual_pe,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.decls,
            dm.arenas.interner,
        )
        var e_pe = normalize_singleton_origin_expr(
            expected_pe,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.decls,
            dm.arenas.interner,
        )
        if not a_pe.is_valid() or not e_pe.is_valid():
            return UnifyOutcome.failed()
        if Int(a_pe.raw) >= len(dm.arenas.param_exprs.nodes) or Int(
            e_pe.raw
        ) >= len(dm.arenas.param_exprs.nodes):
            return UnifyOutcome.failed()

        var a_node = dm.arenas.param_exprs.nodes[Int(a_pe.raw)]
        var e_node = dm.arenas.param_exprs.nodes[Int(e_pe.raw)]

        if case .value(.ellipsis_val()) = e_node:
            return UnifyOutcome.unified()

        # Strip ParamExprNode.downcast/upcast wrapper on expected/actual when matching inner
        if case .downcast(inner_e, _) = e_node:
            return self._match_param_expr_into_slots(
                a_pe,
                inner_e,
                slots,
                slot_by_decl,
                solver,
                dm,
                diag,
                use_site,
                depth + 1,
            )
        if case .downcast(inner_a, _) = a_node:
            return self._match_param_expr_into_slots(
                inner_a,
                e_pe,
                slots,
                slot_by_decl,
                solver,
                dm,
                diag,
                use_site,
                depth + 1,
            )
        if case .upcast(inner_e, _) = e_node:
            return self._match_param_expr_into_slots(
                a_pe,
                inner_e,
                slots,
                slot_by_decl,
                solver,
                dm,
                diag,
                use_site,
                depth + 1,
            )
        if case .upcast(inner_a, _) = a_node:
            return self._match_param_expr_into_slots(
                inner_a,
                e_pe,
                slots,
                slot_by_decl,
                solver,
                dm,
                diag,
                use_site,
                depth + 1,
            )

        if case .value(.error_pval(d)) = a_node:
            return UnifyOutcome.poisoned(d)
        if case .value(.error_pval(d)) = e_node:
            return UnifyOutcome.poisoned(d)

        # If expected is an active ParamInf slot, bind actual into it
        var target_slot: Int = -1
        if case .param_index_ref(d, idx, _) = e_node:
            if d == 0:
                if Int(idx) < len(slots):
                    target_slot = Int(idx)
        elif case .param_decl_ref(pd, _) = e_node:
            if case .some(si) = slot_by_decl.find(pd):
                if si >= 0 and si < len(slots):
                    target_slot = si

        if target_slot >= 0:
            if slots[target_slot].state == ParamSlotState.unbound:
                var is_self_ref_pe = a_pe == e_pe
                if not is_self_ref_pe:
                    match a_node:
                        case .param_decl_ref(a_pd, _):
                            if case .some(a_si) = slot_by_decl.find(a_pd):
                                if a_si == target_slot:
                                    is_self_ref_pe = True
                        case .param_index_ref(a_d, a_idx, _):
                            if a_d == 0 and Int(a_idx) == target_slot:
                                is_self_ref_pe = True
                        case _:
                            pass
                if is_self_ref_pe:
                    return UnifyOutcome.unified()
            var a_pv: PValue
            if case .value(pv) = a_node:
                a_pv = pv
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
                if ev.kind == EvalOutcomeKind.error_poisoned:
                    if case .error_pval(d) = ev.value:
                        return UnifyOutcome.poisoned(d)
                    return UnifyOutcome.failed()
                a_pv = (
                    ev.value if ev.kind
                    == EvalOutcomeKind.folded else PValue.symbolic_param_expr(
                        a_pe
                    )
                )
            return self._bind_or_check_slot(
                target_slot, a_pv, slots, solver, dm, diag
            )

        if a_pe == e_pe:
            return UnifyOutcome.unified()
        if solver.eval_ctx.assumptions.are_identical_under_assumptions(
            a_pe, e_pe
        ):
            return UnifyOutcome.unified()

        var a_pl_opt = Optional[SliceSpan](None)
        if case .value(.param_list_val(_, spa)) = a_node:
            a_pl_opt = spa
        elif case .param_list_concat(spa, _) = a_node:
            a_pl_opt = spa
        var e_pl_opt = Optional[SliceSpan](None)
        if case .value(.param_list_val(_, spb)) = e_node:
            e_pl_opt = spb
        elif case .param_list_concat(spb, _) = e_node:
            e_pl_opt = spb
        if a_pl_opt and e_pl_opt:
            var la = dm.arenas.param_exprs._snapshot_args(a_pl_opt.value())
            var lb = dm.arenas.param_exprs._snapshot_args(e_pl_opt.value())
            if len(la) == len(lb):
                var pl_ok = True
                for pli in range(len(la)):
                    var plo = self._match_param_expr_into_slots(
                        la[pli],
                        lb[pli],
                        slots,
                        slot_by_decl,
                        solver,
                        dm,
                        diag,
                        use_site,
                        depth + 1,
                    )
                    if case .poisoned(pd) = plo:
                        return UnifyOutcome.poisoned(pd)
                    if case .failed() = plo:
                        pl_ok = False
                        break
                if pl_ok:
                    return UnifyOutcome.unified()
                return UnifyOutcome.failed()

        if case .value(va) = a_node:
            if case .value(vb) = e_node:
                if case .type_val(ta) = va:
                    if case .type_val(tb) = vb:
                        var ta_c = pre_align_param(ta, dm.arenas.types)
                        var tb_c = pre_align_param(tb, dm.arenas.types)
                        var hook = NoOpImplicitConvertHook()
                        if _unpack_fn_or_generator_sig(
                            dm.arenas.types, ta_c
                        ) and _unpack_fn_or_generator_sig(
                            dm.arenas.types, tb_c
                        ):
                            return UnifyOutcome.unified() if _fn_types_structurally_compatible_with_matcher[
                                NoOpImplicitConvertHook
                            ](
                                ta_c,
                                tb_c,
                                slots,
                                slot_by_decl,
                                self,
                                hook,
                                solver,
                                dm,
                                diag,
                                use_site,
                                depth + 1,
                                allow_conv_widen=False,
                                invariant=True,
                            ) else UnifyOutcome.failed()
                        var tres = self._match_types_rec(
                            ta_c,
                            tb_c,
                            slots,
                            slot_by_decl,
                            hook,
                            solver,
                            dm,
                            diag,
                            use_site,
                            allow_implicit=False,
                            is_speculative=True,
                            depth=depth + 1,
                        )
                        if (
                            tres.num_implicit_conversions > 0
                            or tres.num_mismatched_conventions > 0
                        ):
                            return UnifyOutcome.failed()
                        return tres.outcome
                if case .origin_val(oa) = va:
                    if case .origin_val(ob) = vb:
                        var uo = unify_origins(
                            solver.eval_ctx,
                            dm.arenas.origins,
                            dm.arenas.param_exprs,
                            oa,
                            ob,
                        )
                        if uo == TriBool.yes:
                            return UnifyOutcome.unified()
                        return UnifyOutcome.failed()
                if case .some(ia) = _unwrap_builtin_int_scalar(
                    va, dm.arenas.types, dm.arenas.param_exprs
                ):
                    if case .some(ib) = _unwrap_builtin_int_scalar(
                        vb, dm.arenas.types, dm.arenas.param_exprs
                    ):
                        return (
                            UnifyOutcome.unified() if ia
                            == ib else UnifyOutcome.failed()
                        )
                if case .some(da) = _unwrap_builtin_dtype_scalar(
                    va, dm.arenas.types, dm.arenas.param_exprs
                ):
                    if case .some(db) = _unwrap_builtin_dtype_scalar(
                        vb, dm.arenas.types, dm.arenas.param_exprs
                    ):
                        return (
                            UnifyOutcome.unified() if da
                            == db else UnifyOutcome.failed()
                        )
                if va == vb:
                    return UnifyOutcome.unified()
                return UnifyOutcome.failed()
        return UnifyOutcome.failed()

    def _match_origin_into_slots(
        mut self,
        actual_orig: OriginId,
        expected_orig: OriginId,
        mut slots: List[ParamInfSlot],
        slot_by_decl: Dict[DeclId, Int],
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
    ) -> UnifyOutcome:
        if not actual_orig.is_valid() or not expected_orig.is_valid():
            return UnifyOutcome.failed()
        var stripped_e = dm.arenas.origins.strip_mut_cast(expected_orig)
        var e_node = dm.arenas.origins.get(stripped_e)
        var target_slot: Int = -1
        if case .param_index_ref(d, idx, _) = e_node:
            if d == 0 and Int(idx) < len(slots):
                target_slot = Int(idx)
        elif case .param_decl_ref(pd, _) = e_node:
            if case .some(si) = slot_by_decl.find(pd):
                if si >= 0 and si < len(slots):
                    target_slot = si

        # Check mutability compatibility before binding
        var a_mut = dm.arenas.origins.mutability_of(actual_orig)
        var e_mut = dm.arenas.origins.mutability_of(expected_orig)
        if target_slot >= 0:
            # If expected mutability is parametric (e.g. `mut: Bool`), solve it too
            # (leaving `mut` unbound/symbolic when `a_mut` is bare polymorphic `Origin`!).
            if case .parametric(mut_pe) = e_mut:
                var resolved_mut_pv = Optional[PValue](None)
                if case .mut() = a_mut:
                    resolved_mut_pv = PValue.bool_val(True)
                elif case .imm() = a_mut:
                    resolved_mut_pv = PValue.bool_val(False)
                elif case .parametric(a_mpe) = a_mut:
                    if a_mpe.is_valid():
                        resolved_mut_pv = PValue.symbolic_param_expr(a_mpe)
                if case .some(mpv) = resolved_mut_pv:
                    if mut_pe.is_valid() and Int(mut_pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(mut_pe.raw)]:
                            case .param_index_ref(m_d, m_idx, _):
                                if m_d == 0 and Int(m_idx) < len(slots):
                                    _ = self._bind_or_check_slot(
                                        Int(m_idx),
                                        mpv,
                                        slots,
                                        solver,
                                        dm,
                                        diag,
                                    )
                            case .param_decl_ref(m_pd, _):
                                if case .some(m_si) = slot_by_decl.find(m_pd):
                                    if m_si >= 0 and m_si < len(slots):
                                        _ = self._bind_or_check_slot(
                                            m_si,
                                            mpv,
                                            slots,
                                            solver,
                                            dm,
                                            diag,
                                        )
                            case _:
                                pass
            elif (
                e_mut == OriginMutability.mut()
                and a_mut == OriginMutability.imm()
            ):
                return UnifyOutcome.failed()
            return self._bind_or_check_slot(
                target_slot,
                PValue.origin_val(actual_orig),
                slots,
                solver,
                dm,
                diag,
            )

        if e_mut == OriginMutability.mut() and a_mut == OriginMutability.imm():
            return UnifyOutcome.failed()
        if dm.arenas.origins.covers_readonly(expected_orig, actual_orig):
            return UnifyOutcome.unified()
        var uo = unify_origins(
            solver.eval_ctx,
            dm.arenas.origins,
            dm.arenas.param_exprs,
            expected_orig,
            actual_orig,
        )
        if uo == TriBool.yes:
            return UnifyOutcome.unified()
        return UnifyOutcome.failed()

    def _match_types_rec[
        C: ParamImplicitConvertHook
    ](
        mut self,
        a_tid: TypeId,
        e_tid: TypeId,
        mut slots: List[ParamInfSlot],
        slot_by_decl: Dict[DeclId, Int],
        mut hook: C,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        use_site: FileSpan,
        allow_implicit: Bool,
        is_speculative: Bool,
        depth: Int,
    ) -> ParamMatcherResult:
        if depth == 0:
            _ = self._sync_memo_epoch(slots, reset=True)
        if depth > 64:
            return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)
        var a_c0 = pre_align_param(a_tid, dm.arenas.types)
        var e_c0 = pre_align_param(e_tid, dm.arenas.types)
        var use_memo = (
            not allow_implicit
            and is_speculative
            and a_c0.is_valid()
            and e_c0.is_valid()
        )
        var bc_before = self._sync_memo_epoch(slots) if use_memo else -1
        var mk = (UInt64(a_c0.raw) << 32) | UInt64(e_c0.raw)
        if use_memo:
            if case .some(ok_m) = self._type_match_memo.find(mk):
                return ParamMatcherResult(
                    UnifyOutcome.unified() if ok_m else UnifyOutcome.failed(),
                    0,
                    0,
                    0,
                    False,
                )
        var res = self._match_types_rec_impl[C](
            a_tid,
            e_tid,
            slots,
            slot_by_decl,
            hook,
            solver,
            dm,
            diag,
            use_site,
            allow_implicit,
            is_speculative,
            depth,
        )
        if use_memo and self._sync_memo_epoch(slots) == bc_before:
            if case .unified() = res.outcome:
                if (
                    res.num_implicit_conversions == 0
                    and res.num_mismatched_conventions == 0
                    and res.num_param_bindings == 0
                    and not res.is_inconclusive
                ):
                    self._type_match_memo[mk] = True
            elif case .failed() = res.outcome:
                self._type_match_memo[mk] = False
        return res^

    def _match_types_rec_impl[
        C: ParamImplicitConvertHook
    ](
        mut self,
        a_tid: TypeId,
        e_tid: TypeId,
        mut slots: List[ParamInfSlot],
        slot_by_decl: Dict[DeclId, Int],
        mut hook: C,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        use_site: FileSpan,
        allow_implicit: Bool,
        is_speculative: Bool,
        depth: Int,
    ) -> ParamMatcherResult:
        if depth > 64:
            return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)
        var a_can = pre_align_param(a_tid, dm.arenas.types)
        var e_can = pre_align_param(e_tid, dm.arenas.types)
        if not a_can.is_valid() or not e_can.is_valid():
            return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)
        if dm.arenas.types.is_error_type(a_can):
            if case .error_type(d) = dm.arenas.types.get(a_can).kind:
                return ParamMatcherResult(
                    UnifyOutcome.poisoned(d), 0, 0, 0, False
                )
        if dm.arenas.types.is_error_type(e_can):
            if case .error_type(d) = dm.arenas.types.get(e_can).kind:
                return ParamMatcherResult(
                    UnifyOutcome.poisoned(d), 0, 0, 0, False
                )

        var a_kind = dm.arenas.types.get(a_can).kind
        var e_kind = dm.arenas.types.get(e_can).kind

        # 1. Rigid ParamIndexType / ParamDeclType slot binding (zero-Unknown!)
        var target_slot: Int = -1
        if case .param_index_type(d, idx) = e_kind:
            if d == 0 and Int(idx) < len(slots):
                target_slot = Int(idx)
        elif case .param_decl_type(pd) = e_kind:
            if case .some(si) = slot_by_decl.find(pd):
                if si >= 0 and si < len(slots):
                    target_slot = si

        if target_slot >= 0:
            # Nonmaterializable target check (`NonmaterializableTarget` blocked across MetaType)
            var nm_cost: UInt32 = 0
            var bind_tid = a_can
            var slot_keeps_literal = False
            if case .some(ex_pv) = slots[target_slot].value:
                if case .type_val(ex_tid) = ex_pv:
                    var ex_c = pre_align_param(ex_tid, dm.arenas.types)
                    if ex_c.is_valid() and Int(ex_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        var ex_k = dm.arenas.types.get(ex_c).kind
                        if case .pop_int_literal_type() = ex_k:
                            slot_keeps_literal = True
                        elif case .pop_float_literal_type() = ex_k:
                            slot_keeps_literal = True
                        elif case .struct_type(ex_sd_r, _) = ex_k:
                            var ex_sd = _unwrap_import_decl_for_param_inf(
                                dm, diag, solver, ex_sd_r, use_site
                            )
                            if ex_sd in dm.nonmaterializable_decls:
                                slot_keeps_literal = True
                            else:
                                var ex_k = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                                    ex_sd, dm.arenas.decls, dm.arenas.interner
                                )
                                if (
                                    ex_k == StdSymbolKind.int_literal
                                    or ex_k == StdSymbolKind.float_literal
                                    or ex_k == StdSymbolKind.string_literal
                                ):
                                    slot_keeps_literal = True
            var spec_c = pre_align_param(
                slots[target_slot].spec.base.type_id, dm.arenas.types
            )
            if spec_c.is_valid() and Int(spec_c.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(sp_sd, _) = dm.arenas.types.get(
                    spec_c
                ).kind:
                    if sp_sd in dm.nonmaterializable_decls:
                        slot_keeps_literal = True
            if case .struct_type(a_sd_r, _) = a_kind:
                var a_sd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, a_sd_r, use_site
                )
                var mat_name = String("")
                if case .some(nm_sym) = dm.nonmaterializable_decls.find(a_sd):
                    nm_cost = 1
                    mat_name = String(dm.arenas.interner.resolve_ref(nm_sym))
                elif case .some(nm_sym_r) = dm.nonmaterializable_decls.find(
                    a_sd_r
                ):
                    nm_cost = 1
                    mat_name = String(dm.arenas.interner.resolve_ref(nm_sym_r))
                else:
                    var a_k = (
                        dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                            a_sd, dm.arenas.decls, dm.arenas.interner
                        )
                    )
                    if a_k == StdSymbolKind.int_literal:
                        nm_cost = 1
                        mat_name = "Int"
                    elif a_k == StdSymbolKind.float_literal:
                        nm_cost = 1
                        mat_name = "Float64"
                    elif a_k == StdSymbolKind.string_literal:
                        nm_cost = 1
                        mat_name = "String"
                if mat_name != "" and not slot_keeps_literal:
                    var mat_t = Self._resolve_nm_target_type_by_name(
                        mat_name, solver, dm, diag, use_site
                    )
                    if mat_t.is_valid():
                        bind_tid = mat_t
            elif case .pop_int_literal_type() = a_kind:
                nm_cost = 1
                if not slot_keeps_literal:
                    bind_tid = Self._resolve_nm_target_type(
                        False, solver, dm, diag, use_site
                    )
            elif case .pop_float_literal_type() = a_kind:
                nm_cost = 1
                if not slot_keeps_literal:
                    bind_tid = Self._resolve_nm_target_type(
                        True, solver, dm, diag, use_site
                    )
            var b_out = self._bind_or_check_slot(
                target_slot, PValue.type_val(bind_tid), slots, solver, dm, diag
            )
            return ParamMatcherResult(b_out, nm_cost, 0, 1, False)

        # NonmaterializableTarget blocked across MetaType (`type_type`, `meta_type`)
        if case .meta_type(_) = e_kind:
            if case .pop_int_literal_type() = a_kind:
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)
            if case .pop_float_literal_type() = a_kind:
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)
            if case .struct_type(a_sd, _) = a_kind:
                if a_sd in dm.nonmaterializable_decls:
                    return ParamMatcherResult(
                        UnifyOutcome.failed(), 0, 0, 0, False
                    )

        # 2. Same or assumption-identical (MOCO-4355)
        if a_can == e_can:
            return ParamMatcherResult(UnifyOutcome.unified(), 0, 0, 0, False)
        if solver.eval_ctx.assumptions.has_assumptions():
            var pa = dm.arenas.param_exprs.make_type(a_can)
            var pb = dm.arenas.param_exprs.make_type(e_can)
            if solver.eval_ctx.assumptions.are_identical_under_assumptions(
                pa, pb
            ):
                return ParamMatcherResult(
                    UnifyOutcome.unified(), 0, 0, 0, False
                )

        # Rigid symbolic expected types never match arbitrary concrete types
        if case .param_index_type(_, _) = e_kind:
            return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)
        if case .param_decl_type(_) = e_kind:
            return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

        # 3. Trait / TraitIntersection / Some[Trait] target
        # Note: `Some[Trait]` in `.mojo` source may lower directly to `trait_type` or
        # `trait_intersection`, so ALL non-identical trait targets count +1
        # `num_param_bindings` (matching explicit `[I: Trait]` desugaring per `05` §6.1).
        var is_trait_target = False
        if case .trait_type(_) = e_kind:
            is_trait_target = True
        elif case .trait_intersection(_) = e_kind:
            is_trait_target = True
        elif case .some_trait(_) = e_kind:
            is_trait_target = True
        var trait_pbind: UInt32 = 1 if is_trait_target else 0
        if is_trait_target:
            # Special case: closure or `Some[<closure-trait>]` against `Some[def(...) -> ...]` or closure trait
            var fn_match_a = TypeId.INVALID
            if case .fn_type(_, _, _, _) = a_kind:
                fn_match_a = a_can
            elif case .generator_type(_, _, _) = a_kind:
                fn_match_a = a_can
            elif case .some(a_ct_fn) = _unwrap_closure_trait_fn_type(dm, a_can):
                fn_match_a = a_ct_fn
            if fn_match_a.is_valid():
                var fn_res = self._match_fn_types_into_slots[C](
                    fn_match_a,
                    e_can,
                    slots,
                    slot_by_decl,
                    hook,
                    solver,
                    dm,
                    diag,
                    allow_implicit,
                    is_speculative,
                    use_site,
                    depth + 1,
                )
                if fn_res.matched:
                    return ParamMatcherResult(
                        UnifyOutcome.unified(),
                        fn_res.num_implicit_conversions,
                        fn_res.num_mismatched_conventions,
                        fn_res.num_param_bindings,
                        fn_res.is_inconclusive,
                    )
            # CRITICAL: query check_trait_conformance_sema FIRST before emit_metatype_to_trait_conversion
            # so failing/unknown speculative trials NEVER leak committed diagnostics!
            var q_trait = e_can
            if case .some_trait(inner_tr) = e_kind:
                q_trait = inner_tr
            var qres = check_trait_conformance_sema(
                dm,
                diag,
                solver.eval_ctx,
                a_can,
                q_trait,
                use_site,
                collect_details=not is_speculative,
            )
            if qres.verdict == TriBool.yes:
                return ParamMatcherResult(
                    UnifyOutcome.unified(), 0, 0, trait_pbind, False
                )
            var q_trait_c = pre_align_param(q_trait, dm.arenas.types)
            var q_trait_kind = dm.arenas.types.get(q_trait_c).kind
            if qres.verdict == TriBool.unknown:
                if solver.deferred_ctx.can_declare_implicit:
                    var t_pe = dm.arenas.param_exprs.make_type(a_can)
                    if case .trait_type(tref) = q_trait_kind:
                        var prop = dm.arenas.param_exprs.intern(
                            ParamExprNode.type_conforms_to_trait(t_pe, tref)
                        )
                        var cid = dm.arenas.constraints.intern(
                            prop, 0, use_site
                        )
                        solver.deferred_ctx.push_constraint(cid, use_site)
                    elif case .trait_intersection(tspan) = q_trait_kind:
                        var tv = dm.arenas.types.trait_ref_slice_view(tspan)
                        var trefs = List[TraitRefId](capacity=len(tv))
                        for ti in range(len(tv)):
                            trefs.append(tv[ti])
                        for ti in range(len(trefs)):
                            var single_tid = dm.arenas.types.intern(
                                TypeKind.trait_type(trefs[ti])
                            )
                            var sub_q = check_trait_conformance_sema(
                                dm,
                                diag,
                                solver.eval_ctx,
                                a_can,
                                single_tid,
                                use_site,
                                collect_details=False,
                            )
                            if sub_q.verdict != TriBool.yes:
                                var prop = dm.arenas.param_exprs.intern(
                                    ParamExprNode.type_conforms_to_trait(
                                        t_pe, trefs[ti]
                                    )
                                )
                                var cid = dm.arenas.constraints.intern(
                                    prop, 0, use_site
                                )
                                solver.deferred_ctx.push_constraint(
                                    cid, use_site
                                )
                    return ParamMatcherResult(
                        UnifyOutcome.deferred(), 0, 0, trait_pbind, True
                    )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)
            if not is_speculative:
                var target_tref = TraitRefId.INVALID
                if case .trait_type(tref) = q_trait_kind:
                    target_tref = tref
                elif case .trait_intersection(tspan) = q_trait_kind:
                    var tv = dm.arenas.types.trait_ref_slice_view(tspan)
                    var trefs = List[TraitRefId](capacity=len(tv))
                    for ti in range(len(tv)):
                        trefs.append(tv[ti])
                    for ti in range(len(trefs)):
                        var single_tid = dm.arenas.types.intern(
                            TypeKind.trait_type(trefs[ti])
                        )
                        var sub_q = check_trait_conformance_sema(
                            dm,
                            diag,
                            solver.eval_ctx,
                            a_can,
                            single_tid,
                            use_site,
                            collect_details=False,
                        )
                        if sub_q.verdict == TriBool.no:
                            target_tref = trefs[ti]
                            break
                if target_tref.is_valid():
                    var before_caller = diag.total_count()
                    var before_dm = diag.total_count()
                    var mres = emit_metatype_to_trait_conversion(
                        dm,
                        diag,
                        solver.eval_ctx,
                        solver.deferred_ctx,
                        dm.arenas.param_exprs.make_type(a_can),
                        a_can,
                        target_tref,
                        False,
                        solver.deferred_ctx.can_declare_implicit,
                        use_site,
                    )
                    if mres.diag_id.is_valid():
                        var final_did = mres.diag_id
                        if (
                            diag.total_count() == before_caller
                            and diag.total_count() > before_dm
                            and diag.is_valid_id(mres.diag_id)
                        ):
                            var rec = diag.get_record(mres.diag_id).copy()
                            final_did = diag.emit(
                                rec.code,
                                rec.span,
                                rec.message,
                                rec.severity,
                                rec.custom_else_msg,
                            )
                            for ni in range(len(rec.notes)):
                                diag.add_note(
                                    final_did,
                                    rec.notes[ni].span,
                                    rec.notes[ni].message,
                                )
                        return ParamMatcherResult(
                            UnifyOutcome.poisoned(final_did), 0, 0, 0, False
                        )
            return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

        # Rigid symbolic actual types never match non-trait concrete targets
        if case .param_index_type(_, _) = a_kind:
            return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)
        if case .param_decl_type(_) = a_kind:
            return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

        # 4. Structural composite matching
        # Normalize `SIMD[dt, w]` / `Scalar[dt]` / `f64` <-> `simd_type(dt, w)` when both sides are SIMD-family
        var orig_a_can = a_can
        var orig_e_can = e_can
        var a_simd = canonicalize_simd_type_for_unify(dm, a_can)
        var e_simd = canonicalize_simd_type_for_unify(dm, e_can)
        if (a_simd != a_can or e_simd != e_can) and (
            a_simd.is_valid()
            and e_simd.is_valid()
            and Int(a_simd.raw) < Int(dm.arenas.types.count())
            and Int(e_simd.raw) < Int(dm.arenas.types.count())
        ):
            if case .simd_type(_, _) = dm.arenas.types.get(a_simd).kind:
                if case .simd_type(_, _) = dm.arenas.types.get(e_simd).kind:
                    a_can = a_simd
                    e_can = e_simd
                    a_kind = dm.arenas.types.get(a_can).kind
                    e_kind = dm.arenas.types.get(e_can).kind

        match (a_kind, e_kind):
            case (.struct_type(da, psa), .struct_type(de, pse)):
                var da_u = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, da, use_site
                )
                var de_u = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, de, use_site
                )
                if (
                    da_u == de_u
                    and not allow_implicit
                    and (
                        len(slots) == 0
                        or (
                            depth >= 48
                            and not _type_has_any_slot_ref(
                                dm, e_can, slots, slot_by_decl
                            )
                        )
                    )
                ):
                    var it_o = _align_concrete_types_iter(
                        a_can,
                        e_can,
                        solver,
                        dm,
                        diag,
                        use_site,
                        False,
                        True,
                        False,
                        False,
                    )
                    return ParamMatcherResult(it_o, 0, 0, 0, False)
                var pa_list = List[ParamExprId]()
                var pe_list = List[ParamExprId]()
                var is_both_tuple = da_u == de_u and _is_tuple_decl_for_match(
                    dm, diag, solver, da_u, use_site
                )
                var struct_arity_ok = False
                if is_both_tuple:
                    var tmp_a = _extract_tuple_pl_elems(dm, psa)
                    var tmp_e = _extract_tuple_pl_elems(dm, pse)
                    if len(tmp_a) == len(tmp_e):
                        pa_list = tmp_a^
                        pe_list = tmp_e^
                        struct_arity_ok = True
                if (
                    not struct_arity_ok
                    and da_u == de_u
                    and psa.count == pse.count
                ):
                    var pva = dm.arenas.types.param_slice_view(psa)
                    var pve = dm.arenas.types.param_slice_view(pse)
                    for i in range(len(pva)):
                        pa_list.append(pva[i])
                        pe_list.append(pve[i])
                    struct_arity_ok = True
                var has_unbound_slot = False
                for _si_u in range(len(slots)):
                    if slots[_si_u].state == ParamSlotState.unbound:
                        has_unbound_slot = True
                        break
                var exp_has_free_unbound = (
                    has_unbound_slot and has_free_param_ref_in_type(dm, e_can)
                )
                if not struct_arity_ok:
                    if (
                        da_u == de_u
                        and depth == 0
                        and psa.is_empty()
                        and not pse.is_empty()
                    ):
                        # Auto-parameterized bare generic value (`shape: Coord`)
                        # passed where `Coord[*element_types]` is expected: bind
                        # any referenced unbound slots to symbolic param decl refs.
                        var pve_bare = dm.arenas.types.param_slice_view(pse)
                        var bare_all_ok = True
                        for bpi in range(len(pve_bare)):
                            var bpe = unwrap_upcast_downcast_pe(
                                dm, pve_bare[bpi]
                            )
                            if not bpe.is_valid() or Int(bpe.raw) >= len(
                                dm.arenas.param_exprs.nodes
                            ):
                                continue
                            var b_slot = -1
                            match dm.arenas.param_exprs.nodes[Int(bpe.raw)]:
                                case .value(.ellipsis_val()):
                                    continue
                                case .param_index_ref(_, b_pi, _):
                                    if Int(b_pi) < len(slots):
                                        b_slot = Int(b_pi)
                                case .param_decl_ref(b_pd, _):
                                    if case .some(b_si) = slot_by_decl.find(
                                        b_pd
                                    ):
                                        b_slot = b_si
                                case _:
                                    bare_all_ok = False
                                    break
                            if (
                                b_slot >= 0
                                and slots[b_slot].state
                                == ParamSlotState.unbound
                            ):
                                slots[
                                    b_slot
                                ].value = PValue.symbolic_param_expr(
                                    dm.arenas.param_exprs.intern(
                                        ParamExprNode.param_decl_ref(
                                            DeclId.INVALID,
                                            slots[b_slot].spec.base.type_id,
                                        )
                                    )
                                )
                                slots[
                                    b_slot
                                ].state = ParamSlotState.bound_inferred
                        if bare_all_ok:
                            return ParamMatcherResult(
                                UnifyOutcome.unified(),
                                0,
                                0,
                                UInt32(pse.count),
                                False,
                            )
                    if (
                        da_u == de_u
                        and depth == 0
                        and pse.is_empty()
                        and not psa.is_empty()
                    ):
                        # Bare generic struct parameter (`base: SIMD`, `value: FloatLiteral`,
                        # `idx: IntLiteral`) accepts any concrete specialization `Struct[P0, ...]`
                        # with `+psa.count` param bindings (matching Mojo implicit generic desugaring).
                        return ParamMatcherResult(
                            UnifyOutcome.unified(),
                            0,
                            0,
                            UInt32(psa.count),
                            False,
                        )
                    if (
                        da_u == de_u
                        and depth < 8
                        and align_struct_param_slots[C](
                            a_can,
                            e_can,
                            slots,
                            slot_by_decl,
                            self,
                            hook,
                            solver,
                            dm,
                            diag,
                            use_site,
                            depth + 1,
                            allow_root_widen=(depth == 0 and allow_implicit),
                        )
                    ):
                        return ParamMatcherResult(
                            UnifyOutcome.unified(), 0, 0, 0, False
                        )
                    var exp_has_unbound_slot_for_imp = (
                        has_unbound_slot
                        and _type_has_unbound_slot_ref(
                            dm, e_can, slots, slot_by_decl
                        )
                    )
                    if (
                        allow_implicit
                        and dm.arenas.std_symbols.is_kind(
                            da_u, StdSymbolKind.bool_type
                        )
                        and dm.arenas.std_symbols.is_kind(
                            de_u, StdSymbolKind.simd
                        )
                        and pse.count >= 1
                    ):
                        var e_dt_pe_b = dm.arenas.types.param_slice_view(pse)[0]
                        if e_dt_pe_b.is_valid():
                            var e_dt_ub = unwrap_upcast_downcast_pe(
                                dm, e_dt_pe_b
                            )
                            var dt_slot_b = -1
                            if e_dt_ub.is_valid() and Int(e_dt_ub.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(e_dt_ub.raw)
                                ]:
                                    case .param_index_ref(_, dt_pi_b, _):
                                        if Int(dt_pi_b) < len(slots):
                                            dt_slot_b = Int(dt_pi_b)
                                    case .param_decl_ref(dt_pd_b, _):
                                        if case .some(dt_si_b) = (
                                            slot_by_decl.find(dt_pd_b)
                                        ):
                                            dt_slot_b = dt_si_b
                                    case _:
                                        pass
                            if (
                                dt_slot_b >= 0
                                and slots[dt_slot_b].state
                                == ParamSlotState.unbound
                            ):
                                slots[dt_slot_b].value = PValue.dtype_val(
                                    UInt16(1)
                                )
                                slots[
                                    dt_slot_b
                                ].state = ParamSlotState.bound_inferred
                                return ParamMatcherResult(
                                    UnifyOutcome.unified(), 1, 0, 1, False
                                )
                    if allow_implicit and not exp_has_unbound_slot_for_imp:
                        var imp = hook.can_implicitly_convert(
                            a_can, e_can, solver, dm, diag, use_site
                        )
                        if imp[0]:
                            return ParamMatcherResult(
                                UnifyOutcome.unified(),
                                imp[1],
                                0,
                                _count_wildcard_struct_params(
                                    dm, e_can, count_bare_generic=True
                                ),
                                False,
                            )
                    return ParamMatcherResult(
                        UnifyOutcome.failed(), 0, 0, 0, False
                    )
                for i in range(len(pa_list)):
                    var sub_o = self._match_param_expr_into_slots(
                        pa_list[i],
                        pe_list[i],
                        slots,
                        slot_by_decl,
                        solver,
                        dm,
                        diag,
                        use_site,
                        depth + 1,
                    )
                    if case .failed() = sub_o:
                        var pa_n = _normalize_simd_param_expr_for_unify(
                            dm, pa_list[i]
                        )
                        var pe_n = _normalize_simd_param_expr_for_unify(
                            dm, pe_list[i]
                        )
                        if pa_n != pa_list[i] or pe_n != pe_list[i]:
                            sub_o = self._match_param_expr_into_slots(
                                pa_n,
                                pe_n,
                                slots,
                                slot_by_decl,
                                solver,
                                dm,
                                diag,
                                use_site,
                                depth + 1,
                            )
                    match sub_o:
                        case .poisoned(d):
                            return ParamMatcherResult(
                                UnifyOutcome.poisoned(d), 0, 0, 0, False
                            )
                        case .failed():
                            if exp_has_free_unbound:
                                if depth < 8 and align_struct_param_slots[C](
                                    a_can,
                                    e_can,
                                    slots,
                                    slot_by_decl,
                                    self,
                                    hook,
                                    solver,
                                    dm,
                                    diag,
                                    use_site,
                                    depth + 1,
                                    allow_root_widen=(
                                        depth == 0 and allow_implicit
                                    ),
                                ):
                                    return ParamMatcherResult(
                                        UnifyOutcome.unified(), 0, 0, 0, False
                                    )
                                if allow_implicit:
                                    var e_wild_u = (
                                        _wildcard_unbound_slots_in_struct_type(
                                            dm, e_can, slots, slot_by_decl
                                        )
                                    )
                                    if e_wild_u.is_valid():
                                        var imp_u = hook.can_implicitly_convert(
                                            a_can,
                                            e_wild_u,
                                            solver,
                                            dm,
                                            diag,
                                            use_site,
                                        )
                                        var conv_t_u = (
                                            hook.last_converted_type()
                                        )
                                        if (
                                            imp_u[0]
                                            and conv_t_u.is_valid()
                                            and conv_t_u != a_can
                                            and conv_t_u != e_wild_u
                                        ):
                                            var saved_slots_u = slots.copy()
                                            var sub_u = self._match_types_rec(
                                                conv_t_u,
                                                e_can,
                                                slots,
                                                slot_by_decl,
                                                hook,
                                                solver,
                                                dm,
                                                diag,
                                                use_site,
                                                allow_implicit=False,
                                                is_speculative=is_speculative,
                                                depth=depth + 1,
                                            )
                                            if case .unified() = sub_u.outcome:
                                                return ParamMatcherResult(
                                                    UnifyOutcome.unified(),
                                                    imp_u[1]
                                                    + sub_u.num_implicit_conversions,
                                                    sub_u.num_param_bindings,
                                                    _count_wildcard_struct_params(
                                                        dm,
                                                        e_can,
                                                        count_bare_generic=True,
                                                    ),
                                                    False,
                                                )
                                            slots = saved_slots_u^
                                return ParamMatcherResult(
                                    UnifyOutcome.failed(), 0, 0, 0, False
                                )
                            if allow_implicit:
                                var imp = hook.can_implicitly_convert(
                                    a_can, e_can, solver, dm, diag, use_site
                                )
                                if imp[0]:
                                    return ParamMatcherResult(
                                        UnifyOutcome.unified(),
                                        imp[1],
                                        0,
                                        _count_wildcard_struct_params(
                                            dm, e_can, count_bare_generic=True
                                        ),
                                        False,
                                    )
                            if depth < 8 and align_struct_param_slots[C](
                                a_can,
                                e_can,
                                slots,
                                slot_by_decl,
                                self,
                                hook,
                                solver,
                                dm,
                                diag,
                                use_site,
                                depth + 1,
                                allow_root_widen=(
                                    depth == 0 and allow_implicit
                                ),
                            ):
                                return ParamMatcherResult(
                                    UnifyOutcome.unified(), 0, 0, 0, False
                                )
                            return ParamMatcherResult(
                                UnifyOutcome.failed(), 0, 0, 0, False
                            )
                        case _:
                            pass
                return ParamMatcherResult(
                    UnifyOutcome.unified(), 0, 0, 0, False
                )

            case (.simd_type(da, sa), .simd_type(de, se)):
                var has_unbound_simd = False
                for _si_s in range(len(slots)):
                    if slots[_si_s].state == ParamSlotState.unbound:
                        has_unbound_simd = True
                        break
                var r1 = self._match_param_expr_into_slots(
                    da,
                    de,
                    slots,
                    slot_by_decl,
                    solver,
                    dm,
                    diag,
                    use_site,
                    depth + 1,
                )
                if case .poisoned(d) = r1:
                    return ParamMatcherResult(
                        UnifyOutcome.poisoned(d), 0, 0, 0, False
                    )
                if case .failed() = r1:
                    var da_u = resolve_mojo_source_alias_refs_in_pe(
                        dm, diag, da
                    )
                    var de_u = resolve_mojo_source_alias_refs_in_pe(
                        dm, diag, de
                    )
                    if da_u != da or de_u != de:
                        r1 = self._match_param_expr_into_slots(
                            da_u,
                            de_u,
                            slots,
                            slot_by_decl,
                            solver,
                            dm,
                            diag,
                            use_site,
                            depth + 1,
                        )
                    if case .failed() = r1:
                        var da_n = _normalize_simd_param_expr_for_unify(
                            dm, da_u
                        )
                        var de_n = _normalize_simd_param_expr_for_unify(
                            dm, de_u
                        )
                        if da_n != da_u or de_n != de_u:
                            r1 = self._match_param_expr_into_slots(
                                da_n,
                                de_n,
                                slots,
                                slot_by_decl,
                                solver,
                                dm,
                                diag,
                                use_site,
                                depth + 1,
                            )
                if case .failed() = r1:
                    if has_unbound_simd and is_symbolic_param_expr(dm, de):
                        return ParamMatcherResult(
                            UnifyOutcome.deferred(), 0, 0, 0, True
                        )
                    if allow_implicit:
                        var imp = hook.can_implicitly_convert(
                            orig_a_can, orig_e_can, solver, dm, diag, use_site
                        )
                        if imp[0]:
                            return ParamMatcherResult(
                                UnifyOutcome.unified(), imp[1], 0, 0, False
                            )
                    return ParamMatcherResult(
                        UnifyOutcome.failed(), 0, 0, 0, False
                    )
                var r2 = self._match_param_expr_into_slots(
                    sa,
                    se,
                    slots,
                    slot_by_decl,
                    solver,
                    dm,
                    diag,
                    use_site,
                    depth + 1,
                )
                if case .failed() = r2:
                    var sa_u = _unwrap_simd_length_pe(
                        dm,
                        resolve_mojo_source_alias_refs_in_pe(
                            dm, diag, _unwrap_simd_length_pe(dm, sa)
                        ),
                    )
                    var se_u = _unwrap_simd_length_pe(
                        dm,
                        resolve_mojo_source_alias_refs_in_pe(
                            dm, diag, _unwrap_simd_length_pe(dm, se)
                        ),
                    )
                    if sa_u != sa or se_u != se:
                        r2 = self._match_param_expr_into_slots(
                            sa_u,
                            se_u,
                            slots,
                            slot_by_decl,
                            solver,
                            dm,
                            diag,
                            use_site,
                            depth + 1,
                        )
                    if case .failed() = r2:
                        var sa_n = _normalize_simd_param_expr_for_unify(
                            dm, sa_u
                        )
                        var se_n = _normalize_simd_param_expr_for_unify(
                            dm, se_u
                        )
                        if sa_n != sa_u or se_n != se_u:
                            r2 = self._match_param_expr_into_slots(
                                sa_n,
                                se_n,
                                slots,
                                slot_by_decl,
                                solver,
                                dm,
                                diag,
                                use_site,
                                depth + 1,
                            )
                if case .poisoned(d) = r2:
                    return ParamMatcherResult(
                        UnifyOutcome.poisoned(d), 0, 0, 0, False
                    )
                if case .failed() = r2:
                    if has_unbound_simd and is_symbolic_param_expr(dm, se):
                        return ParamMatcherResult(
                            UnifyOutcome.deferred(), 0, 0, 0, True
                        )
                    if allow_implicit:
                        var imp = hook.can_implicitly_convert(
                            orig_a_can, orig_e_can, solver, dm, diag, use_site
                        )
                        if imp[0]:
                            return ParamMatcherResult(
                                UnifyOutcome.unified(), imp[1], 0, 0, False
                            )
                    return ParamMatcherResult(
                        UnifyOutcome.failed(), 0, 0, 0, False
                    )
                var simd_auto_pbind: UInt32 = 0
                if orig_e_can.is_valid() and Int(orig_e_can.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .generator_type(gp_es, _, _) = dm.arenas.types.get(
                        orig_e_can
                    ).kind:
                        var a_is_gen = False
                        if orig_a_can.is_valid() and Int(orig_a_can.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .generator_type(_, _, _) = (
                                dm.arenas.types.get(orig_a_can).kind
                            ):
                                a_is_gen = True
                        if not a_is_gen:
                            simd_auto_pbind = (
                                gp_es.count if gp_es.count > 0 else UInt32(1)
                            )
                if simd_auto_pbind == 0 and len(slots) == 0:
                    var de_is_ell = False
                    if de.is_valid() and Int(de.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(de.raw)]
                        ):
                            de_is_ell = True
                    if not is_symbolic_param_expr(dm, da) and (
                        is_symbolic_param_expr(dm, de) or de_is_ell
                    ):
                        simd_auto_pbind += 1
                    var se_is_ell = False
                    if se.is_valid() and Int(se.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(se.raw)]
                        ):
                            se_is_ell = True
                    if not is_symbolic_param_expr(dm, sa) and (
                        is_symbolic_param_expr(dm, se) or se_is_ell
                    ):
                        simd_auto_pbind += 1
                return ParamMatcherResult(
                    UnifyOutcome.unified(), 0, 0, simd_auto_pbind, False
                )

            case (.pop_array_type(sa, ea), .pop_array_type(se, ee)):
                if not allow_implicit and (
                    len(slots) == 0
                    or (
                        depth >= 48
                        and not _type_has_any_slot_ref(
                            dm, ee, slots, slot_by_decl
                        )
                    )
                ):
                    var it_a = _align_concrete_types_iter(
                        ea,
                        ee,
                        solver,
                        dm,
                        diag,
                        use_site,
                        False,
                        True,
                        False,
                        False,
                    )
                    return ParamMatcherResult(it_a, 0, 0, 0, False)
                var em_arr = self._match_types_rec(
                    ea,
                    ee,
                    slots,
                    slot_by_decl,
                    hook,
                    solver,
                    dm,
                    diag,
                    use_site,
                    allow_implicit=False,
                    is_speculative=is_speculative,
                    depth=depth + 1,
                )
                if case .failed() = em_arr.outcome:
                    return em_arr^
                if sa.is_valid() and se.is_valid() and sa != se:
                    var sa_ell = False
                    var se_ell = False
                    if Int(sa.raw) < len(dm.arenas.param_exprs.nodes):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(sa.raw)]
                        ):
                            sa_ell = True
                    if Int(se.raw) < len(dm.arenas.param_exprs.nodes):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(se.raw)]
                        ):
                            se_ell = True
                    if not sa_ell and not se_ell:
                        var sm_arr = self._match_param_expr_into_slots(
                            sa,
                            se,
                            slots,
                            slot_by_decl,
                            solver,
                            dm,
                            diag,
                            use_site,
                            depth + 1,
                        )
                        if case .failed() = sm_arr:
                            return ParamMatcherResult(
                                UnifyOutcome.failed(), 0, 0, 0, False
                            )
                return em_arr^

            case (.pointer_type(ia, asa, ma), .pointer_type(ie, ase, me)):
                if asa != ase or ma != me:
                    return ParamMatcherResult(
                        UnifyOutcome.failed(), 0, 0, 0, False
                    )
                if not allow_implicit and (
                    len(slots) == 0
                    or (
                        depth >= 48
                        and not _type_has_any_slot_ref(
                            dm, ie, slots, slot_by_decl
                        )
                    )
                ):
                    var it_o = _align_concrete_types_iter(
                        ia,
                        ie,
                        solver,
                        dm,
                        diag,
                        use_site,
                        False,
                        True,
                        False,
                        False,
                    )
                    var it_failed = False
                    match it_o:
                        case .failed():
                            it_failed = True
                        case _:
                            pass
                    if not it_failed or depth >= 48:
                        return ParamMatcherResult(it_o, 0, 0, 0, False)
                return self._match_types_rec(
                    ia,
                    ie,
                    slots,
                    slot_by_decl,
                    hook,
                    solver,
                    dm,
                    diag,
                    use_site,
                    allow_implicit=False,
                    is_speculative=is_speculative,
                    depth=depth + 1,
                )

            case (.ref_type(ia, oa, asa), .ref_type(ie, oe, ase)):
                if asa != ase:
                    return ParamMatcherResult(
                        UnifyOutcome.failed(), 0, 0, 0, False
                    )
                var orig_o = self._match_origin_into_slots(
                    oa, oe, slots, slot_by_decl, solver, dm, diag
                )
                if case .failed() = orig_o:
                    var ukind = classify_unsafe_ref_origin_conv(
                        dm.arenas.origins, oa, oe
                    )
                    if ukind != 0:
                        if not is_speculative:
                            dm.unsafe_ref_conversions.append(
                                (oa, oe, use_site, ukind)
                            )
                    else:
                        return ParamMatcherResult(
                            UnifyOutcome.failed(), 0, 0, 0, False
                        )
                return self._match_types_rec(
                    ia,
                    ie,
                    slots,
                    slot_by_decl,
                    hook,
                    solver,
                    dm,
                    diag,
                    use_site,
                    allow_implicit=False,
                    is_speculative=is_speculative,
                    depth=depth + 1,
                )

            case (.ref_pack(pa, oa, asa), .ref_pack(pe, oe, ase)):
                # MOCO-5418: preserve VariadicPack compatibility + origin matching
                if asa != ase:
                    return ParamMatcherResult(
                        UnifyOutcome.failed(), 0, 0, 0, False
                    )
                var orig_o = self._match_origin_into_slots(
                    oa, oe, slots, slot_by_decl, solver, dm, diag
                )
                if case .failed() = orig_o:
                    var ukind = classify_unsafe_ref_origin_conv(
                        dm.arenas.origins, oa, oe
                    )
                    if ukind != 0:
                        if not is_speculative:
                            dm.unsafe_ref_conversions.append(
                                (oa, oe, use_site, ukind)
                            )
                    else:
                        return ParamMatcherResult(
                            UnifyOutcome.failed(), 0, 0, 0, False
                        )
                var p_o = self._match_param_expr_into_slots(
                    pa,
                    pe,
                    slots,
                    slot_by_decl,
                    solver,
                    dm,
                    diag,
                    use_site,
                    depth + 1,
                )
                return ParamMatcherResult(p_o, 0, 0, 0, False)

            case (.tuple_type(tsa), .struct_type(de, pse)):
                return self._match_tuple_and_struct_pair[C](
                    a_can,
                    e_can,
                    de,
                    tsa,
                    pse,
                    tuple_is_actual=True,
                    slots=slots,
                    slot_by_decl=slot_by_decl,
                    hook=hook,
                    solver=solver,
                    dm=dm,
                    diag=diag,
                    use_site=use_site,
                    allow_implicit=allow_implicit,
                    depth=depth,
                )

            case (.struct_type(da, psa), .tuple_type(tse)):
                return self._match_tuple_and_struct_pair[C](
                    a_can,
                    e_can,
                    da,
                    tse,
                    psa,
                    tuple_is_actual=False,
                    slots=slots,
                    slot_by_decl=slot_by_decl,
                    hook=hook,
                    solver=solver,
                    dm=dm,
                    diag=diag,
                    use_site=use_site,
                    allow_implicit=allow_implicit,
                    depth=depth,
                )

            case (.tuple_type(tsa), .tuple_type(tse)):
                if tsa.count != tse.count:
                    return ParamMatcherResult(
                        UnifyOutcome.failed(), 0, 0, 0, False
                    )
                if not allow_implicit and (
                    len(slots) == 0
                    or (
                        depth >= 48
                        and not _type_has_any_slot_ref(
                            dm, e_can, slots, slot_by_decl
                        )
                    )
                ):
                    var it_o = _align_concrete_types_iter(
                        a_can,
                        e_can,
                        solver,
                        dm,
                        diag,
                        use_site,
                        False,
                        True,
                        False,
                        False,
                    )
                    return ParamMatcherResult(it_o, 0, 0, 0, False)
                var tva = dm.arenas.types.type_slice_view(tsa)
                var tve = dm.arenas.types.type_slice_view(tse)
                var la = List[TypeId](capacity=len(tva))
                var le = List[TypeId](capacity=len(tve))
                for i in range(len(tva)):
                    la.append(tva[i])
                    le.append(tve[i])
                var total_imp: UInt32 = 0
                for i in range(len(la)):
                    var sub = self._match_types_rec(
                        la[i],
                        le[i],
                        slots,
                        slot_by_decl,
                        hook,
                        solver,
                        dm,
                        diag,
                        use_site,
                        allow_implicit=False,
                        is_speculative=is_speculative,
                        depth=depth + 1,
                    )
                    match sub.outcome:
                        case .poisoned(d):
                            return ParamMatcherResult(
                                UnifyOutcome.poisoned(d), 0, 0, 0, False
                            )
                        case .failed():
                            return ParamMatcherResult(
                                UnifyOutcome.failed(), 0, 0, 0, False
                            )
                        case _:
                            total_imp += sub.num_implicit_conversions
                return ParamMatcherResult(
                    UnifyOutcome.unified(), total_imp, 0, 0, False
                )

            case (.meta_type(ia), .meta_type(ie)):
                if not allow_implicit and (
                    len(slots) == 0
                    or (
                        depth >= 48
                        and not _type_has_any_slot_ref(
                            dm, ie, slots, slot_by_decl
                        )
                    )
                ):
                    var it_o = _align_concrete_types_iter(
                        ia,
                        ie,
                        solver,
                        dm,
                        diag,
                        use_site,
                        False,
                        True,
                        False,
                        False,
                    )
                    var it_failed = False
                    match it_o:
                        case .failed():
                            it_failed = True
                        case _:
                            pass
                    if not it_failed or depth >= 48:
                        return ParamMatcherResult(it_o, 0, 0, 0, False)
                return self._match_types_rec(
                    ia,
                    ie,
                    slots,
                    slot_by_decl,
                    hook,
                    solver,
                    dm,
                    diag,
                    use_site,
                    allow_implicit=False,
                    is_speculative=is_speculative,
                    depth=depth + 1,
                )

            case (.param_list_type(ia), .param_list_type(ie)):
                return self._match_types_rec(
                    ia,
                    ie,
                    slots,
                    slot_by_decl,
                    hook,
                    solver,
                    dm,
                    diag,
                    use_site,
                    allow_implicit=allow_implicit,
                    is_speculative=is_speculative,
                    depth=depth + 1,
                )

            case (.param_list_type(ia), .struct_type(sd_e_r, psp_e)):
                var sd_e_u = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, sd_e_r, use_site
                )
                if (
                    dm.arenas.std_symbols.is_kind(
                        sd_e_u, StdSymbolKind.type_list
                    )
                    and not psp_e.is_empty()
                ):
                    var e_tl_pv = dm.arenas.types.param_slice_view(psp_e)
                    var e_tr_pe = e_tl_pv[0]
                    var a_tr_pe = dm.arenas.param_exprs.make_type(ia)
                    var r_tl = self._match_param_expr_into_slots(
                        a_tr_pe,
                        e_tr_pe,
                        slots,
                        slot_by_decl,
                        solver,
                        dm,
                        diag,
                        use_site,
                        depth + 1,
                    )
                    if case .deferred() = r_tl:
                        return ParamMatcherResult(
                            UnifyOutcome.deferred(), 0, 0, 0, True
                        )
                    return ParamMatcherResult(r_tl, 0, 0, 0, False)
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (.struct_type(sd_a_r, psp_a), .param_list_type(ie)):
                var sd_a_u = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, sd_a_r, use_site
                )
                if (
                    dm.arenas.std_symbols.is_kind(
                        sd_a_u, StdSymbolKind.type_list
                    )
                    and not psp_a.is_empty()
                ):
                    var a_tl_pv = dm.arenas.types.param_slice_view(psp_a)
                    var a_tr_pe = a_tl_pv[0]
                    var e_tr_pe = dm.arenas.param_exprs.make_type(ie)
                    var r_tl = self._match_param_expr_into_slots(
                        a_tr_pe,
                        e_tr_pe,
                        slots,
                        slot_by_decl,
                        solver,
                        dm,
                        diag,
                        use_site,
                        depth + 1,
                    )
                    if case .deferred() = r_tl:
                        return ParamMatcherResult(
                            UnifyOutcome.deferred(), 0, 0, 0, True
                        )
                    return ParamMatcherResult(r_tl, 0, 0, 0, False)
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (
                .fn_type(_, _, _, _),
                .fn_type(_, _, _, _),
            ) | (
                .generator_type(_, _, _),
                .fn_type(_, _, _, _),
            ):
                var fm = self._match_fn_types_into_slots[C](
                    a_can,
                    e_can,
                    slots,
                    slot_by_decl,
                    hook,
                    solver,
                    dm,
                    diag,
                    allow_implicit,
                    is_speculative,
                    use_site,
                    depth + 1,
                )
                if not fm.matched:
                    return ParamMatcherResult(
                        UnifyOutcome.failed(), 0, 0, 0, False
                    )
                return ParamMatcherResult(
                    UnifyOutcome.unified(),
                    fm.num_implicit_conversions,
                    fm.num_mismatched_conventions,
                    fm.num_param_bindings,
                    fm.is_inconclusive,
                )

            case (
                .kgen_struct_type(ea, ma, aa, da),
                .kgen_struct_type(eb, mb, ab, db),
            ):
                if (
                    da != db
                    or ea.is_valid() != eb.is_valid()
                    or ma.is_valid() != mb.is_valid()
                    or aa.is_valid() != ab.is_valid()
                ):
                    return ParamMatcherResult(
                        UnifyOutcome.failed(), 0, 0, 0, False
                    )
                if ea.is_valid():
                    var o_e = self._match_param_expr_into_slots(
                        ea,
                        eb,
                        slots,
                        slot_by_decl,
                        solver,
                        dm,
                        diag,
                        use_site,
                        depth + 1,
                    )
                    if case .poisoned(pd) = o_e:
                        return ParamMatcherResult(
                            UnifyOutcome.poisoned(pd), 0, 0, 0, False
                        )
                    if case .failed() = o_e:
                        return ParamMatcherResult(
                            UnifyOutcome.failed(), 0, 0, 0, False
                        )
                if ma.is_valid():
                    var o_m = self._match_param_expr_into_slots(
                        ma,
                        mb,
                        slots,
                        slot_by_decl,
                        solver,
                        dm,
                        diag,
                        use_site,
                        depth + 1,
                    )
                    if case .poisoned(pd) = o_m:
                        return ParamMatcherResult(
                            UnifyOutcome.poisoned(pd), 0, 0, 0, False
                        )
                    if case .failed() = o_m:
                        return ParamMatcherResult(
                            UnifyOutcome.failed(), 0, 0, 0, False
                        )
                if aa.is_valid():
                    var o_a = self._match_param_expr_into_slots(
                        aa,
                        ab,
                        slots,
                        slot_by_decl,
                        solver,
                        dm,
                        diag,
                        use_site,
                        depth + 1,
                    )
                    if case .poisoned(pd) = o_a:
                        return ParamMatcherResult(
                            UnifyOutcome.poisoned(pd), 0, 0, 0, False
                        )
                    if case .failed() = o_a:
                        return ParamMatcherResult(
                            UnifyOutcome.failed(), 0, 0, 0, False
                        )
                return ParamMatcherResult(
                    UnifyOutcome.unified(), 0, 0, 0, False
                )

            case (.mlir_opaque_type(sa), .mlir_opaque_type(se)):
                var ss_a = dm.arenas.interner.resolve_ref(sa)
                var ss_e = dm.arenas.interner.resolve_ref(se)
                if opaque_mlir_types_compatible(ss_a, ss_e):
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (.simd_type(_, _), .mlir_opaque_type(se)):
                var ss_e = dm.arenas.interner.resolve_ref(se)
                if (
                    ss_e.startswith("!kgen.simd<")
                    or ss_e.startswith("!kgen.scalar<")
                    or ss_e.startswith("!pop.simd<")
                    or ss_e.startswith("!pop.scalar<")
                ):
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (.mlir_opaque_type(sa), .simd_type(_, _)):
                var ss_a = dm.arenas.interner.resolve_ref(sa)
                if (
                    ss_a.startswith("!kgen.simd<")
                    or ss_a.startswith("!kgen.scalar<")
                    or ss_a.startswith("!pop.simd<")
                    or ss_a.startswith("!pop.scalar<")
                ):
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (
                .mlir_opaque_type(sa_mp),
                .type_projection(eb_tp, emd_tp, _),
            ):
                var ss_mp = String(dm.arenas.interner.resolve_ref(sa_mp))
                if ss_mp.startswith("!kgen.pointer<") and ss_mp.endswith(">"):
                    var pi_mp = _extract_pointer_mlir_proj_info(
                        eb_tp, emd_tp, solver, dm, diag, use_site
                    )
                    if pi_mp[0] == 1 and pi_mp[1].is_valid():
                        var inner_mp = String(
                            ss_mp[byte = 14 : ss_mp.byte_length() - 1]
                        )
                        var depth_mp = 0
                        var comma_mp = -1
                        var in_bytes_mp = inner_mp.as_bytes()
                        for ci_mp in range(len(in_bytes_mp)):
                            var cb_mp = in_bytes_mp[ci_mp]
                            if cb_mp == UInt8(ord("<")):
                                depth_mp += 1
                            elif cb_mp == UInt8(ord(">")) and depth_mp > 0:
                                depth_mp -= 1
                            elif cb_mp == UInt8(ord(",")) and depth_mp == 0:
                                comma_mp = ci_mp
                                break
                        var elem_str_mp = String(
                            inner_mp[byte=0:comma_mp].strip()
                        ) if comma_mp >= 0 else String(inner_mp.strip())
                        var ia_mp = TypeId.INVALID
                        if elem_str_mp.startswith(
                            "scalar<"
                        ) and elem_str_mp.endswith(">"):
                            ia_mp = dm.arenas.types.intern(
                                TypeKind.mlir_opaque_type(
                                    dm.arenas.interner.intern(
                                        String("!pop.", elem_str_mp)
                                    )
                                )
                            )
                        elif elem_str_mp.byte_length() > 0:
                            ia_mp = dm.arenas.types.intern(
                                TypeKind.mlir_opaque_type(
                                    dm.arenas.interner.intern(elem_str_mp)
                                )
                            )
                        if ia_mp.is_valid() and pi_mp[2] >= 0:
                            var e_el_mp = _resolve_pointer_proj_elem_type(
                                pi_mp[3],
                                solver,
                                dm,
                                diag,
                                use_site,
                                allow_pe_match=ia_mp,
                            )
                            if e_el_mp[0]:
                                _bind_pointer_proj_ellipsis_slot(
                                    pi_mp[1],
                                    pi_mp[2],
                                    PValue.type_val(ia_mp),
                                    slots,
                                    slot_by_decl,
                                    dm,
                                    fallback_direct_idx=True,
                                )
                                return ParamMatcherResult(
                                    UnifyOutcome.unified(), 0, 0, 0, False
                                )
                            if e_el_mp[1].is_valid():
                                if e_el_mp[2]:
                                    return ParamMatcherResult(
                                        UnifyOutcome.unified(), 0, 0, 0, False
                                    )
                                return self._match_types_rec(
                                    ia_mp,
                                    e_el_mp[1],
                                    slots,
                                    slot_by_decl,
                                    hook,
                                    solver,
                                    dm,
                                    diag,
                                    use_site,
                                    allow_implicit=False,
                                    is_speculative=is_speculative,
                                    depth=depth + 1,
                                )
                        return ParamMatcherResult(
                            UnifyOutcome.unified(), 0, 0, 0, False
                        )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (
                .pointer_type(ia_tp, _, _),
                .type_projection(eb_tp, emd_tp, _),
            ):
                var pi_p = _extract_pointer_mlir_proj_info(
                    eb_tp, emd_tp, solver, dm, diag, use_site
                )
                if pi_p[0] == 1 and pi_p[1].is_valid():
                    if pi_p[2] >= 0:
                        var e_el_p = _resolve_pointer_proj_elem_type(
                            pi_p[3],
                            solver,
                            dm,
                            diag,
                            use_site,
                            allow_pe_match=ia_tp,
                        )
                        if e_el_p[0]:
                            _bind_pointer_proj_ellipsis_slot(
                                pi_p[1],
                                pi_p[2],
                                PValue.type_val(ia_tp),
                                slots,
                                slot_by_decl,
                                dm,
                                fallback_direct_idx=True,
                            )
                            return ParamMatcherResult(
                                UnifyOutcome.unified(), 0, 0, 0, False
                            )
                        if e_el_p[1].is_valid():
                            if e_el_p[2]:
                                return ParamMatcherResult(
                                    UnifyOutcome.unified(), 0, 0, 0, False
                                )
                            var r_ptp = self._match_types_rec(
                                ia_tp,
                                e_el_p[1],
                                slots,
                                slot_by_decl,
                                hook,
                                solver,
                                dm,
                                diag,
                                use_site,
                                allow_implicit=False,
                                is_speculative=is_speculative,
                                depth=depth + 1,
                            )
                            if case .failed() = r_ptp.outcome:
                                if _types_compat_with_proj_alias(
                                    a_can, e_can, solver, dm, diag, use_site
                                ):
                                    return ParamMatcherResult(
                                        UnifyOutcome.unified(), 0, 0, 0, False
                                    )
                            return r_ptp^
                    if _types_compat_with_proj_alias(
                        a_can, e_can, solver, dm, diag, use_site
                    ):
                        return ParamMatcherResult(
                            UnifyOutcome.unified(), 0, 0, 0, False
                        )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (
                .ref_type(ra_tp, ra_orig, _),
                .type_projection(eb_tp, emd_tp, _),
            ):
                var pi_r = _extract_pointer_mlir_proj_info(
                    eb_tp, emd_tp, solver, dm, diag, use_site
                )
                if pi_r[0] == 2 and pi_r[1].is_valid() and pi_r[2] >= 0:
                    var e_el_r = _resolve_pointer_proj_elem_type(
                        pi_r[3], solver, dm, diag, use_site
                    )
                    var r_sub = ParamMatcherResult(
                        UnifyOutcome.failed(), 0, 0, 0, False
                    )
                    if e_el_r[0]:
                        _bind_pointer_proj_ellipsis_slot(
                            pi_r[1],
                            pi_r[2],
                            PValue.type_val(ra_tp),
                            slots,
                            slot_by_decl,
                            dm,
                            fallback_direct_idx=True,
                        )
                        r_sub = ParamMatcherResult(
                            UnifyOutcome.unified(), 0, 0, 0, False
                        )
                    elif e_el_r[1].is_valid():
                        r_sub = self._match_types_rec(
                            ra_tp,
                            e_el_r[1],
                            slots,
                            slot_by_decl,
                            hook,
                            solver,
                            dm,
                            diag,
                            use_site,
                            allow_implicit=False,
                            is_speculative=is_speculative,
                            depth=depth + 1,
                        )
                        var rs_fail = False
                        match r_sub.outcome:
                            case .failed():
                                rs_fail = True
                            case _:
                                pass
                        if rs_fail and _types_compat_with_proj_alias(
                            a_can, e_can, solver, dm, diag, use_site
                        ):
                            r_sub = ParamMatcherResult(
                                UnifyOutcome.unified(), 0, 0, 0, False
                            )
                    if case .unified() = r_sub.outcome:
                        var eo_pe = pi_r[5]
                        if eo_pe.is_valid() and Int(eo_pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(eo_pe.raw)]:
                                case .value(.origin_val(eo_tp)):
                                    _ = self._match_origin_into_slots(
                                        ra_orig,
                                        eo_tp,
                                        slots,
                                        slot_by_decl,
                                        solver,
                                        dm,
                                        diag,
                                    )
                                case .value(.ellipsis_val()):
                                    if pi_r[4] >= 0 and ra_orig.is_valid():
                                        _bind_pointer_proj_ellipsis_slot(
                                            pi_r[1],
                                            pi_r[4],
                                            PValue.origin_val(ra_orig),
                                            slots,
                                            slot_by_decl,
                                            dm,
                                            fallback_direct_idx=False,
                                        )
                                case _:
                                    pass
                    return r_sub^
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (
                .type_projection(ab_tp, amd_tp, a_pe_tp),
                .type_projection(eb_tp, emd_tp, e_pe_tp),
            ):
                var pi_a = _extract_pointer_mlir_proj_info(
                    ab_tp, amd_tp, solver, dm, diag, use_site
                )
                var pi_e = _extract_pointer_mlir_proj_info(
                    eb_tp, emd_tp, solver, dm, diag, use_site
                )
                if pi_a[0] != 0 and pi_e[0] != 0:
                    if pi_a[0] != pi_e[0]:
                        return ParamMatcherResult(
                            UnifyOutcome.failed(), 0, 0, 0, False
                        )
                    if (
                        pi_a[0] == 1
                        and pi_a[1].is_valid()
                        and pi_a[1] == pi_e[1]
                        and pi_a[2] >= 0
                        and pi_e[2] >= 0
                    ):
                        if pi_a[3] == pi_e[3]:
                            return ParamMatcherResult(
                                UnifyOutcome.unified(), 0, 0, 0, False
                            )
                        var a_el_2 = _resolve_pointer_proj_elem_type(
                            pi_a[3], solver, dm, diag, use_site
                        )
                        var e_el_2 = _resolve_pointer_proj_elem_type(
                            pi_e[3], solver, dm, diag, use_site
                        )
                        if e_el_2[0]:
                            if a_el_2[1].is_valid():
                                _bind_pointer_proj_ellipsis_slot(
                                    pi_e[1],
                                    pi_e[2],
                                    PValue.type_val(a_el_2[1]),
                                    slots,
                                    slot_by_decl,
                                    dm,
                                    fallback_direct_idx=True,
                                )
                            return ParamMatcherResult(
                                UnifyOutcome.unified(), 0, 0, 0, False
                            )
                        if a_el_2[1].is_valid() and e_el_2[1].is_valid():
                            return self._match_types_rec(
                                a_el_2[1],
                                e_el_2[1],
                                slots,
                                slot_by_decl,
                                hook,
                                solver,
                                dm,
                                diag,
                                use_site,
                                allow_implicit=False,
                                is_speculative=is_speculative,
                                depth=depth + 1,
                            )
                    return self._match_types_rec(
                        ab_tp,
                        eb_tp,
                        slots,
                        slot_by_decl,
                        hook,
                        solver,
                        dm,
                        diag,
                        use_site,
                        allow_implicit=False,
                        is_speculative=is_speculative,
                        depth=depth + 1,
                    )
                if amd_tp.is_valid() and emd_tp.is_valid():
                    if solver.eval_ctx.assumptions.has_assumptions():
                        var pa_tp = dm.arenas.param_exprs.make_type(a_can)
                        var pe_tp = dm.arenas.param_exprs.make_type(e_can)
                        if solver.eval_ctx.assumptions.are_identical_under_assumptions(
                            pa_tp, pe_tp
                        ):
                            return ParamMatcherResult(
                                UnifyOutcome.unified(), 0, 0, 0, False
                            )
                    if amd_tp != emd_tp:
                        return ParamMatcherResult(
                            UnifyOutcome.failed(), 0, 0, 0, False
                        )
                    var base_tp_res = ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                    if not (ab_tp.is_valid() and ab_tp == eb_tp):
                        base_tp_res = self._match_types_rec(
                            ab_tp,
                            eb_tp,
                            slots,
                            slot_by_decl,
                            hook,
                            solver,
                            dm,
                            diag,
                            use_site,
                            allow_implicit=False,
                            is_speculative=is_speculative,
                            depth=depth + 1,
                        )
                        if case .failed() = base_tp_res.outcome:
                            return base_tp_res^
                        if case .poisoned(_) = base_tp_res.outcome:
                            return base_tp_res^
                    if (
                        a_pe_tp.is_valid()
                        and e_pe_tp.is_valid()
                        and a_pe_tp != e_pe_tp
                    ):
                        var pe_tp_u = self._match_param_expr_into_slots(
                            a_pe_tp,
                            e_pe_tp,
                            slots,
                            slot_by_decl,
                            solver,
                            dm,
                            diag,
                            use_site,
                            depth + 1,
                        )
                        if case .failed() = pe_tp_u:
                            return ParamMatcherResult(
                                UnifyOutcome.failed(), 0, 0, 0, False
                            )
                        if case .poisoned(pd_tp) = pe_tp_u:
                            return ParamMatcherResult(
                                UnifyOutcome.poisoned(pd_tp), 0, 0, 0, False
                            )
                    return base_tp_res^
                if (a_pe_tp.is_valid() and a_pe_tp == e_pe_tp) or solver.unify(
                    dm, a_can, e_can
                ):
                    if _proj_bases_distinct_rigid(dm, solver, ab_tp, eb_tp):
                        return ParamMatcherResult(
                            UnifyOutcome.failed(), 0, 0, 0, False
                        )
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                if a_pe_tp.is_valid() and e_pe_tp.is_valid():
                    var pe_u = self._match_param_expr_into_slots(
                        a_pe_tp,
                        e_pe_tp,
                        slots,
                        slot_by_decl,
                        solver,
                        dm,
                        diag,
                        use_site,
                        depth + 1,
                    )
                    if case .unified() = pe_u:
                        return ParamMatcherResult(
                            UnifyOutcome.unified(), 0, 0, 0, False
                        )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (
                .type_projection(ab_tp, amd_tp, _),
                .pointer_type(ie_tp, _, _),
            ):
                var pi_ap = _extract_pointer_mlir_proj_info(
                    ab_tp, amd_tp, solver, dm, diag, use_site
                )
                if pi_ap[0] == 1 and pi_ap[1].is_valid() and pi_ap[2] >= 0:
                    var a_el_p = _resolve_pointer_proj_elem_type(
                        pi_ap[3], solver, dm, diag, use_site
                    )
                    if a_el_p[1].is_valid():
                        return self._match_types_rec(
                            a_el_p[1],
                            ie_tp,
                            slots,
                            slot_by_decl,
                            hook,
                            solver,
                            dm,
                            diag,
                            use_site,
                            allow_implicit=False,
                            is_speculative=is_speculative,
                            depth=depth + 1,
                        )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (
                .type_projection(ab_tp, amd_tp, _),
                .ref_type(re_tp, re_orig, _),
            ):
                var pi_ar = _extract_pointer_mlir_proj_info(
                    ab_tp, amd_tp, solver, dm, diag, use_site
                )
                if pi_ar[0] == 2 and pi_ar[1].is_valid() and pi_ar[2] >= 0:
                    var a_el_r = _resolve_pointer_proj_elem_type(
                        pi_ar[3], solver, dm, diag, use_site
                    )
                    if a_el_r[1].is_valid():
                        var rf_res = self._match_types_rec(
                            a_el_r[1],
                            re_tp,
                            slots,
                            slot_by_decl,
                            hook,
                            solver,
                            dm,
                            diag,
                            use_site,
                            allow_implicit=False,
                            is_speculative=is_speculative,
                            depth=depth + 1,
                        )
                        var rf_unif = False
                        match rf_res.outcome:
                            case .unified():
                                rf_unif = True
                            case _:
                                pass
                        if (
                            rf_unif
                            and pi_ar[5].is_valid()
                            and Int(pi_ar[5].raw)
                            < len(dm.arenas.param_exprs.nodes)
                        ):
                            if case .value(.origin_val(ao_rf)) = (
                                dm.arenas.param_exprs.nodes[Int(pi_ar[5].raw)]
                            ):
                                _ = self._match_origin_into_slots(
                                    ao_rf,
                                    re_orig,
                                    slots,
                                    slot_by_decl,
                                    solver,
                                    dm,
                                    diag,
                                )
                        return rf_res^
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (.mlir_opaque_type(sa), .pointer_type(ie_pt, _, _)):
                var ss_pt = String(dm.arenas.interner.resolve_ref(sa))
                if ss_pt.startswith("!kgen.pointer<") and ss_pt.endswith(">"):
                    var inner_pt = String(
                        ss_pt[byte = 14 : ss_pt.byte_length() - 1]
                    )
                    var depth_pt = 0
                    var comma_pt = -1
                    var in_bytes_pt = inner_pt.as_bytes()
                    for ci_pt in range(len(in_bytes_pt)):
                        var cb_pt = in_bytes_pt[ci_pt]
                        if cb_pt == UInt8(ord("<")):
                            depth_pt += 1
                        elif cb_pt == UInt8(ord(">")) and depth_pt > 0:
                            depth_pt -= 1
                        elif cb_pt == UInt8(ord(",")) and depth_pt == 0:
                            comma_pt = ci_pt
                            break
                    var elem_str_pt = String(
                        inner_pt[byte=0:comma_pt].strip()
                    ) if comma_pt >= 0 else String(inner_pt.strip())
                    if elem_str_pt.byte_length() > 0:
                        var ia_pt = dm.arenas.types.intern(
                            TypeKind.mlir_opaque_type(
                                dm.arenas.interner.intern(
                                    String(
                                        "!pop.", elem_str_pt
                                    ) if elem_str_pt.startswith(
                                        "scalar<"
                                    ) else elem_str_pt
                                )
                            )
                        )
                        _ = self._match_types_rec(
                            ia_pt,
                            ie_pt,
                            slots,
                            slot_by_decl,
                            hook,
                            solver,
                            dm,
                            diag,
                            use_site,
                            allow_implicit=False,
                            is_speculative=is_speculative,
                            depth=depth + 1,
                        )
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (.pointer_type(_, _, _), .mlir_opaque_type(se)):
                if dm.arenas.interner.resolve_ref(se).startswith(
                    "!kgen.pointer<"
                ):
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (.mlir_opaque_type(sa), .ref_type(_, _, _)):
                if dm.arenas.interner.resolve_ref(sa).startswith("!lit.ref<"):
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (.ref_type(_, _, _), .mlir_opaque_type(se)):
                if dm.arenas.interner.resolve_ref(se).startswith("!lit.ref<"):
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (.mlir_opaque_type(sa), .pop_array_type(_, _)):
                if dm.arenas.interner.resolve_ref(sa).startswith("!pop.array<"):
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case (.pop_array_type(_, _), .mlir_opaque_type(se)):
                if dm.arenas.interner.resolve_ref(se).startswith("!pop.array<"):
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

            case _:
                if _unpack_fn_or_generator_sig(
                    dm.arenas.types, a_can
                ) and _unpack_fn_or_generator_sig(dm.arenas.types, e_can):
                    var fm = self._match_fn_types_into_slots[C](
                        a_can,
                        e_can,
                        slots,
                        slot_by_decl,
                        hook,
                        solver,
                        dm,
                        diag,
                        allow_implicit,
                        is_speculative,
                        use_site,
                        depth + 1,
                    )
                    if not fm.matched:
                        return ParamMatcherResult(
                            UnifyOutcome.failed(), 0, 0, 0, False
                        )
                    return ParamMatcherResult(
                        UnifyOutcome.unified(),
                        fm.num_implicit_conversions,
                        fm.num_mismatched_conventions,
                        fm.num_param_bindings,
                        fm.is_inconclusive,
                    )
                if (
                    a_can != e_can
                    and is_std_none_or_none_struct_type(dm, a_can)
                    and is_std_none_or_none_struct_type(dm, e_can)
                ):
                    # Exact `NoneType -> NoneType` (`0`) strictly beats
                    # `NoneType -> NoneType._mlir_type` (`!kgen.none`, `1`) in overload resolution
                    # (including inside `CallSyntax.implicit_convert` where `allow_implicit=False`,
                    # e.g. `Optional.__init__(NoneType)` vs `Optional.__init__(NoneType._mlir_type)`).
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 1, 0, 0, False
                    )
                # Primitive `!pop.float_literal` / `!pop.int_literal` unify with stdlib
                # bare/parameterized `FloatLiteral` / `IntLiteral` struct params (e.g.
                # `SIMD.__init__(out self, value: FloatLiteral, /)`).
                if case .struct_type(lit_de_r, _) = e_kind:
                    var lit_de = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, lit_de_r, use_site
                    )
                    var lit_k = dm.arenas.std_symbols.kind_of_decl(lit_de)
                    if (
                        a_kind == TypeKind.pop_float_literal_type()
                        and lit_k == StdSymbolKind.float_literal
                    ) or (
                        a_kind == TypeKind.pop_int_literal_type()
                        and lit_k == StdSymbolKind.int_literal
                    ):
                        return ParamMatcherResult(
                            UnifyOutcome.unified(), 0, 0, 1, False
                        )
                if solver.unify(dm, a_can, e_can):
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
                if depth < 8:
                    var a_ug = unwrap_struct_generator_type(dm, a_can)
                    var e_ug = unwrap_struct_generator_type(dm, e_can)
                    if (
                        a_ug != a_can or e_ug != e_can
                    ) and align_struct_param_slots[C](
                        a_ug,
                        e_ug,
                        slots,
                        slot_by_decl,
                        self,
                        hook,
                        solver,
                        dm,
                        diag,
                        use_site,
                        depth + 1,
                    ):
                        return ParamMatcherResult(
                            UnifyOutcome.unified(), 0, 0, 0, False
                        )
                if allow_implicit:
                    var imp = hook.can_implicitly_convert(
                        a_can, e_can, solver, dm, diag, use_site
                    )
                    if imp[0]:
                        return ParamMatcherResult(
                            UnifyOutcome.unified(), imp[1], 0, 0, False
                        )
                return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

    def _match_tuple_and_struct_pair[
        C: ParamImplicitConvertHook
    ](
        mut self,
        a_can: TypeId,
        e_can: TypeId,
        struct_decl: DeclId,
        tup_span: SliceSpan,
        struct_pspan: SliceSpan,
        tuple_is_actual: Bool,
        mut slots: List[ParamInfSlot],
        slot_by_decl: Dict[DeclId, Int],
        mut hook: C,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        use_site: FileSpan,
        allow_implicit: Bool,
        depth: Int,
    ) -> ParamMatcherResult:
        if _is_tuple_decl_for_match(dm, diag, solver, struct_decl, use_site):
            var tv = dm.arenas.types.type_slice_view(tup_span)
            var tv_snap = List[TypeId](capacity=len(tv))
            for i in range(len(tv)):
                tv_snap.append(tv[i])
            var tup_pes = List[ParamExprId](capacity=len(tv_snap))
            for i in range(len(tv_snap)):
                tup_pes.append(dm.arenas.param_exprs.make_type(tv_snap[i]))
            var st_pes = _extract_tuple_pl_elems(dm, struct_pspan)
            if len(tup_pes) == len(st_pes):
                var tup_m_ok = True
                for i in range(len(tup_pes)):
                    var sub_o = self._match_param_expr_into_slots(
                        tup_pes[i] if tuple_is_actual else st_pes[i],
                        st_pes[i] if tuple_is_actual else tup_pes[i],
                        slots,
                        slot_by_decl,
                        solver,
                        dm,
                        diag,
                        use_site,
                        depth + 1,
                    )
                    if case .poisoned(pd) = sub_o:
                        return ParamMatcherResult(
                            UnifyOutcome.poisoned(pd), 0, 0, 0, False
                        )
                    if case .failed() = sub_o:
                        tup_m_ok = False
                        break
                if tup_m_ok:
                    return ParamMatcherResult(
                        UnifyOutcome.unified(), 0, 0, 0, False
                    )
            if depth < 8 and align_struct_param_slots[C](
                a_can,
                e_can,
                slots,
                slot_by_decl,
                self,
                hook,
                solver,
                dm,
                diag,
                use_site,
                depth + 1,
            ):
                return ParamMatcherResult(
                    UnifyOutcome.unified(), 0, 0, 0, False
                )
        if allow_implicit:
            var imp = hook.can_implicitly_convert(
                a_can, e_can, solver, dm, diag, use_site
            )
            if imp[0]:
                return ParamMatcherResult(
                    UnifyOutcome.unified(), imp[1], 0, 0, False
                )
        return ParamMatcherResult(UnifyOutcome.failed(), 0, 0, 0, False)

    @staticmethod
    def _resolve_nm_target_type_by_name(
        target_name: String,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        use_site: FileSpan,
    ) -> TypeId:
        return resolve_struct_or_alias_type(
            target_name, solver, dm, diag, use_site
        )

    @staticmethod
    def _resolve_nm_target_type(
        is_float: Bool,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        use_site: FileSpan,
    ) -> TypeId:
        var res = Self._resolve_nm_target_type_by_name(
            String("Float64") if is_float else String("Int"),
            solver,
            dm,
            diag,
            use_site,
        )
        if res.is_valid():
            return res
        if is_float:
            return dm.arenas.types.intern(TypeKind.pop_float_literal_type())
        return dm.arenas.types.intern(TypeKind.mlir_index_type())

    def _match_fn_types_into_slots[
        C: ParamImplicitConvertHook
    ](
        mut self,
        a_can: TypeId,
        e_can: TypeId,
        mut slots: List[ParamInfSlot],
        slot_by_decl: Dict[DeclId, Int],
        mut hook: C,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        allow_implicit: Bool,
        is_speculative: Bool,
        use_site: FileSpan,
        depth: Int,
        allow_where_deferral: Bool = False,
    ) -> FnTypeMatchResult:
        var extra_param_bindings: UInt32 = 0
        var eff_expected_tid = e_can
        if case .some(ct_fn_t) = _unwrap_closure_trait_fn_type_or_synth(
            dm, e_can
        ):
            eff_expected_tid = ct_fn_t
            extra_param_bindings = 1

        var a_opt = _unpack_fn_or_generator_sig(dm.arenas.types, a_can)
        var e_opt = _unpack_fn_or_generator_sig(
            dm.arenas.types, eff_expected_tid
        )
        if not a_opt or not e_opt:
            return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)
        var a_tup = a_opt.value()
        var e_tup = e_opt.value()

        var a_meta = _fn_metadata_or_default(dm.arenas.types, a_tup[3])
        var e_meta = _fn_metadata_or_default(dm.arenas.types, e_tup[3])
        var is_partial_lam = is_partial_lambda_fn_sig(
            dm.arenas.types, a_tup[0], a_tup[1], a_tup[2], a_meta
        )
        if (
            (
                e_meta.is_thin
                and not a_meta.is_thin
                and extra_param_bindings == 0
            )
            or a_meta.is_comptime_only != e_meta.is_comptime_only
            or (
                not a_meta.effects_unresolved
                and a_meta.is_c_abi != e_meta.is_c_abi
            )
        ):
            return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)
        var a_args_acc = _snapshot_fn_params(dm.arenas.types, a_tup[1])
        var e_args_acc = _snapshot_fn_params(dm.arenas.types, e_tup[1])
        if not is_partial_lam and not are_fn_access_contracts_compatible(
            a_args_acc,
            a_meta,
            e_args_acc,
            e_meta,
            False,
            dm.arenas.types,
            dm.arenas.origins,
        ):
            return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)

        var a_async = (
            a_meta.is_async or solver.m4.async_side_table.is_type_async(a_can)
        )
        var e_async = (
            e_meta.is_async
            or solver.m4.async_side_table.is_type_async(
                pre_align_param(eff_expected_tid, dm.arenas.types)
            )
        )
        if not a_meta.effects_unresolved and a_async != e_async:
            return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)

        var num_imp: UInt32 = 0
        var num_conv_mismatch: UInt32 = 0
        var num_pbind: UInt32 = extra_param_bindings
        var inconclusive = False

        var a_raises = is_effectively_raising(a_meta, solver, dm)
        var e_raises = is_effectively_raising(e_meta, solver, dm)
        if a_meta.effects_unresolved:
            if e_raises:
                var never_tid = dm.arenas.types.intern(TypeKind.never_type())
                var e_err_raw = unshift_fn_type_inner_type(
                    e_meta.error_type, dm, diag, use_site
                ) if e_tup[0].is_empty() else e_meta.error_type
                var e_err_can = pre_align_param(e_err_raw, dm.arenas.types)
                if e_err_can.is_valid() and e_err_can != never_tid:
                    var err_sub = self._match_types_rec(
                        never_tid,
                        e_err_can,
                        slots,
                        slot_by_decl,
                        hook,
                        solver,
                        dm,
                        diag,
                        use_site,
                        allow_implicit=False,
                        is_speculative=True,
                        depth=depth + 1,
                    )
                    if case .unified() = err_sub.outcome:
                        num_pbind += err_sub.num_param_bindings
        elif a_raises and not e_raises:
            return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)
        elif not a_raises and e_raises:
            var never_tid = dm.arenas.types.intern(TypeKind.never_type())
            var e_err_raw = unshift_fn_type_inner_type(
                e_meta.error_type, dm, diag, use_site
            ) if e_tup[0].is_empty() else e_meta.error_type
            var e_err_can = pre_align_param(e_err_raw, dm.arenas.types)
            var is_free_sym_err = False
            if (
                len(slots) == 0
                and e_err_can.is_valid()
                and Int(e_err_can.raw) < Int(dm.arenas.types.count())
            ):
                match dm.arenas.types.get(e_err_can).kind:
                    case .param_index_type(_, _) | .param_decl_type(_):
                        is_free_sym_err = True
                    case _:
                        pass
            if e_err_can == never_tid or is_free_sym_err:
                pass
            else:
                var err_sub = self._match_types_rec(
                    never_tid,
                    e_err_can,
                    slots,
                    slot_by_decl,
                    hook,
                    solver,
                    dm,
                    diag,
                    use_site,
                    allow_implicit=False,
                    is_speculative=is_speculative,
                    depth=depth + 1,
                )
                if case .unified() = err_sub.outcome:
                    num_pbind += err_sub.num_param_bindings
                else:
                    num_imp += 1
        elif a_raises and e_raises:
            var e_err_both = unshift_fn_type_inner_type(
                e_meta.error_type, dm, diag, use_site
            ) if e_tup[0].is_empty() else e_meta.error_type
            var a_err_norm = normalize_default_error_type(
                a_meta.error_type, dm, diag
            )
            var e_err_norm = normalize_default_error_type(e_err_both, dm, diag)
            var err_sub = self._match_types_rec(
                a_err_norm,
                e_err_norm,
                slots,
                slot_by_decl,
                hook,
                solver,
                dm,
                diag,
                use_site,
                allow_implicit=False,
                is_speculative=is_speculative,
                depth=depth + 1,
            )
            match err_sub.outcome:
                case .failed() | .poisoned(_):
                    return FnTypeMatchResult(
                        False, 0, 0, 0, DiagId.INVALID, False
                    )
                case .deferred():
                    inconclusive = True
                case .unified():
                    pass
            num_pbind += err_sub.num_param_bindings

        var a_params = _snapshot_fn_params(dm.arenas.types, a_tup[0])
        var e_params = _snapshot_fn_params(dm.arenas.types, e_tup[0])
        var some_desugared_e_params = False
        var some_desugared_a_params = False
        var e_only_infer_params = len(e_params) > 0
        for ei_inf in range(len(e_params)):
            if (
                e_params[ei_inf].passing != PassingKind.infer_only
                and e_params[ei_inf].passing != PassingKind.implicit
            ):
                e_only_infer_params = False
                break
        if is_partial_lam:
            # Partially untyped lambda: match ONLY user-declared parameters
            # (skipping `PassingKind.implicit` auto-parameterized entries from `Param[_]`).
            var a_user_p = List[FnParamSpec]()
            for ai_u in range(len(a_params)):
                if a_params[ai_u].passing != PassingKind.implicit:
                    a_user_p.append(a_params[ai_u])
            var e_user_p = List[FnParamSpec]()
            for ei_u in range(len(e_params)):
                if e_params[ei_u].passing != PassingKind.implicit:
                    e_user_p.append(e_params[ei_u])
            if len(a_user_p) != len(e_user_p):
                return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)
            for pi_u in range(len(a_user_p)):
                var apk_u = a_user_p[pi_u].passing
                var epk_u = e_user_p[pi_u].passing
                var a_is_va_p = (
                    apk_u == PassingKind.variadic_types
                    or apk_u == PassingKind.variadic_vals
                )
                var e_is_va_p = (
                    epk_u == PassingKind.variadic_types
                    or epk_u == PassingKind.variadic_vals
                )
                if a_is_va_p != e_is_va_p:
                    return FnTypeMatchResult(
                        False, 0, 0, 0, DiagId.INVALID, False
                    )
                if epk_u == PassingKind.kw_only and (
                    apk_u != PassingKind.kw_only
                    or a_user_p[pi_u].name_sym != e_user_p[pi_u].name_sym
                ):
                    return FnTypeMatchResult(
                        False, 0, 0, 0, DiagId.INVALID, False
                    )
                if a_user_p[pi_u].type_id.is_valid():
                    if not solver.unify(
                        dm, a_user_p[pi_u].type_id, e_user_p[pi_u].type_id
                    ):
                        return FnTypeMatchResult(
                            False, 0, 0, 0, DiagId.INVALID, False
                        )
        elif len(a_params) != len(e_params):
            if len(a_params) == 0 and len(e_params) > 0:
                if e_only_infer_params:
                    pass
                else:
                    some_desugared_e_params = True
                    for ei_p in range(len(e_params)):
                        var epc = pre_align_param(
                            e_params[ei_p].type_id, dm.arenas.types
                        )
                        var ep_is_tr = False
                        if epc.is_valid() and Int(epc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(epc).kind:
                                case (
                                    .trait_type(_)
                                    | .trait_intersection(_)
                                    | .some_trait(_)
                                    | .type_type()
                                ):
                                    ep_is_tr = True
                                case _:
                                    pass
                        if not ep_is_tr:
                            some_desugared_e_params = False
                            break
            elif len(e_params) == 0 and len(a_params) > 0:
                some_desugared_a_params = True
                for ai_p in range(len(a_params)):
                    var apc = pre_align_param(
                        a_params[ai_p].type_id, dm.arenas.types
                    )
                    var ap_is_tr = False
                    if apc.is_valid() and Int(apc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(apc).kind:
                            case (
                                .trait_type(_)
                                | .trait_intersection(_)
                                | .some_trait(_)
                                | .type_type()
                            ):
                                ap_is_tr = True
                            case _:
                                pass
                    if not ap_is_tr:
                        some_desugared_a_params = False
                        break
            if (
                not some_desugared_e_params
                and not some_desugared_a_params
                and not (len(a_params) == 0 and e_only_infer_params)
            ):
                return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)
        else:
            for i in range(len(a_params)):
                var apk = a_params[i].passing
                var epk = e_params[i].passing
                var pk_p_ok = apk == epk or (
                    (
                        apk == PassingKind.infer_only
                        or apk == PassingKind.pos_or_kw
                        or apk == PassingKind.pos_only
                    )
                    and (
                        epk == PassingKind.infer_only
                        or epk == PassingKind.pos_or_kw
                        or epk == PassingKind.pos_only
                    )
                )
                if not pk_p_ok or not solver.unify(
                    dm, a_params[i].type_id, e_params[i].type_id
                ):
                    return FnTypeMatchResult(
                        False, 0, 0, 0, DiagId.INVALID, False
                    )

        var err_sym_fm = dm.arenas.interner.intern("__error__")
        var res_sym_fm = dm.arenas.interner.intern("__result__")
        var self_sym_fm = dm.arenas.interner.intern("self")
        var a_args_snap = _snapshot_fn_params(dm.arenas.types, a_tup[1])
        var e_args_snap = _snapshot_fn_params(dm.arenas.types, e_tup[1])
        var a_args_raw = List[FnParamSpec](capacity=len(a_args_snap))
        var a_out_ret_t = TypeId.INVALID
        var a_stripped_synth_out = False
        for ai_f in range(len(a_args_snap)):
            var sp_a = a_args_snap[ai_f]
            if sp_a.name_sym == err_sym_fm:
                a_stripped_synth_out = True
                continue
            if (
                sp_a.name_sym == res_sym_fm
                or (
                    sp_a.convention == ArgConvention.out
                    and sp_a.name_sym != self_sym_fm
                )
                or (
                    a_meta.named_out_arg_idx >= 0
                    and Int(ai_f) == Int(a_meta.named_out_arg_idx)
                    and sp_a.name_sym != self_sym_fm
                )
            ):
                a_stripped_synth_out = True
                if not a_out_ret_t.is_valid():
                    var aot_c = pre_align_param(sp_a.type_id, dm.arenas.types)
                    if aot_c.is_valid() and Int(aot_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(aot_in, _, _) = dm.arenas.types.get(
                            aot_c
                        ).kind:
                            a_out_ret_t = aot_in
                        else:
                            a_out_ret_t = aot_c
                continue
            a_args_raw.append(sp_a)
        var e_args_raw = List[FnParamSpec](capacity=len(e_args_snap))
        var e_out_ret_t = TypeId.INVALID
        var e_stripped_synth_out = False
        for ei_f in range(len(e_args_snap)):
            var sp_e = e_args_snap[ei_f]
            if sp_e.name_sym == err_sym_fm:
                e_stripped_synth_out = True
                continue
            if (
                sp_e.name_sym == res_sym_fm
                or (
                    sp_e.convention == ArgConvention.out
                    and sp_e.name_sym != self_sym_fm
                )
                or (
                    e_meta.named_out_arg_idx >= 0
                    and Int(ei_f) == Int(e_meta.named_out_arg_idx)
                    and sp_e.name_sym != self_sym_fm
                )
            ):
                e_stripped_synth_out = True
                if not e_out_ret_t.is_valid():
                    var eot_c = pre_align_param(sp_e.type_id, dm.arenas.types)
                    if eot_c.is_valid() and Int(eot_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(eot_in, _, _) = dm.arenas.types.get(
                            eot_c
                        ).kind:
                            e_out_ret_t = eot_in
                        else:
                            e_out_ret_t = eot_c
                continue
            e_args_raw.append(sp_e)
        var a_exp_res = _expand_heterogeneous_fn_param_specs(
            a_args_raw, dm, diag, solver, use_site
        )
        var e_exp_res = _expand_heterogeneous_fn_param_specs(
            e_args_raw, dm, diag, solver, use_site
        )
        var a_args = a_exp_res[0].copy()
        var e_args = e_exp_res[0].copy()
        var eff_a = a_args.copy()
        var eff_e = e_args.copy()
        var used_var_thunk = a_exp_res[1] or e_exp_res[1]
        if (
            not is_partial_lam
            and len(e_args) > 0
            and e_args[len(e_args) - 1].passing == PassingKind.variadic_vals
        ):
            var nv = len(e_args) - 1
            var all_pos = len(a_args) >= nv
            if all_pos:
                for j in range(nv, len(a_args)):
                    if not _is_pos_passing_m5(a_args[j].passing):
                        all_pos = False
                        break
            if all_pos and (
                len(a_args) != len(e_args)
                or (
                    len(a_args) == len(e_args)
                    and _is_pos_passing_m5(a_args[nv].passing)
                )
            ):
                var ve = e_args[nv]
                var ve_tid = _unwrap_variadic_elem_type(dm, ve.type_id)
                eff_e = List[FnParamSpec](capacity=len(a_args))
                for j in range(nv):
                    eff_e.append(e_args[j])
                for j in range(nv, len(a_args)):
                    eff_e.append(
                        FnParamSpec(
                            ve.name_sym,
                            ve_tid,
                            ve.convention,
                            a_args[j].passing,
                            False,
                            ParamExprId.INVALID,
                        )
                    )
                used_var_thunk = True
        elif (
            not is_partial_lam
            and len(a_args) > 0
            and a_args[len(a_args) - 1].passing == PassingKind.variadic_vals
        ):
            var nv = len(a_args) - 1
            var all_pos = len(e_args) >= nv
            if all_pos:
                for j in range(nv, len(e_args)):
                    if not _is_pos_passing_m5(e_args[j].passing):
                        all_pos = False
                        break
            if all_pos and (
                len(a_args) != len(e_args)
                or (
                    len(a_args) == len(e_args)
                    and _is_pos_passing_m5(e_args[nv].passing)
                )
            ):
                var va = a_args[nv]
                var va_tid = _unwrap_variadic_elem_type(dm, va.type_id)
                eff_a = List[FnParamSpec](capacity=len(e_args))
                for j in range(nv):
                    eff_a.append(a_args[j])
                for j in range(nv, len(e_args)):
                    eff_a.append(
                        FnParamSpec(
                            va.name_sym,
                            va_tid,
                            va.convention,
                            e_args[j].passing,
                            False,
                            ParamExprId.INVALID,
                        )
                    )
                used_var_thunk = True
        elif not is_partial_lam and _try_bind_heterogeneous_fn_variadic_pack(
            a_args,
            e_args,
            slots,
            slot_by_decl,
            solver,
            dm,
            diag,
            use_site,
            unshift_e_types=(len(e_params) == 0 or e_only_infer_params),
        ):
            var nv_h = len(e_args) - 1
            eff_a = List[FnParamSpec](capacity=nv_h)
            eff_e = List[FnParamSpec](capacity=nv_h)
            for j in range(nv_h):
                eff_a.append(a_args[j])
                eff_e.append(e_args[j])
            used_var_thunk = True

        if len(eff_a) != len(eff_e) or (
            not used_var_thunk
            and not a_stripped_synth_out
            and not e_stripped_synth_out
            and a_meta.arg_attrs_span.count != e_meta.arg_attrs_span.count
        ):
            return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)

        var empty_inner_slots = List[ParamInfSlot]()
        var allow_index_slots = len(e_params) == 0 or e_only_infer_params
        for i in range(len(eff_a)):
            var a_pk = eff_a[i].passing
            var e_pk = eff_e[i].passing
            var pk_ok = (
                a_pk == e_pk
                or (
                    a_pk == PassingKind.pos_or_kw
                    and e_pk == PassingKind.pos_only
                )
                or (
                    a_pk == PassingKind.pos_only
                    and e_pk == PassingKind.pos_or_kw
                    and eff_e[i].name_sym == 0
                )
                or (
                    is_partial_lam
                    and not eff_a[i].type_id.is_valid()
                    and a_pk == PassingKind.variadic_vals
                    and e_pk == PassingKind.variadic_types
                )
            )
            if not pk_ok or (
                a_pk == PassingKind.kw_only
                and eff_a[i].name_sym != eff_e[i].name_sym
            ):
                return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)
            var conv_res = _conventions_convertible_contravariant(
                eff_a[i].convention, eff_e[i].convention
            )
            if not conv_res[0]:
                return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)
            num_conv_mismatch += conv_res[1]
            if is_partial_lam and not eff_a[i].type_id.is_valid():
                continue
            var eff_a_arg_tid = eff_a[i].type_id
            if eff_a[i].convention != ArgConvention.ref_arg:
                var ac_arg = pre_align_param(eff_a_arg_tid, dm.arenas.types)
                if ac_arg.is_valid() and Int(ac_arg.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(a_in, _, _) = dm.arenas.types.get(
                        ac_arg
                    ).kind:
                        eff_a_arg_tid = a_in
            var eff_e_arg_tid = unshift_fn_type_inner_type(
                eff_e[i].type_id, dm, diag, use_site
            ) if allow_index_slots else eff_e[i].type_id
            if eff_e[i].convention != ArgConvention.ref_arg:
                var ec_arg = pre_align_param(eff_e_arg_tid, dm.arenas.types)
                if ec_arg.is_valid() and Int(ec_arg.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(e_in, _, _) = dm.arenas.types.get(
                        ec_arg
                    ).kind:
                        eff_e_arg_tid = e_in
            var some_param_arg_ok = False
            if some_desugared_e_params:
                var ec_sp = pre_align_param(eff_e_arg_tid, dm.arenas.types)
                if ec_sp.is_valid() and Int(ec_sp.raw) < Int(
                    dm.arenas.types.count()
                ):
                    var ep_idx_found = -1
                    match dm.arenas.types.get(ec_sp).kind:
                        case .param_index_type(0, ep_idx):
                            if Int(ep_idx) < len(e_params):
                                ep_idx_found = Int(ep_idx)
                        case .param_decl_type(ep_pd):
                            if dm.arenas.decls.is_valid_id(ep_pd):
                                var ep_nm = dm.arenas.decls.get_entry(
                                    ep_pd
                                ).name_sym
                                for epi_k in range(len(e_params)):
                                    if e_params[epi_k].name_sym == ep_nm:
                                        ep_idx_found = epi_k
                                        break
                        case _:
                            pass
                    if ep_idx_found >= 0:
                        var ep_bound = pre_align_param(
                            e_params[ep_idx_found].type_id, dm.arenas.types
                        )
                        var ac_sp = pre_align_param(
                            eff_a_arg_tid, dm.arenas.types
                        )
                        var ac_tr = ac_sp
                        if ac_sp.is_valid() and Int(ac_sp.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .some_trait(ac_in) = dm.arenas.types.get(
                                ac_sp
                            ).kind:
                                ac_tr = pre_align_param(ac_in, dm.arenas.types)
                        if (
                            ac_tr == ep_bound
                            or check_trait_conformance_sema(
                                dm,
                                diag,
                                solver.eval_ctx,
                                ep_bound,
                                ac_tr,
                                use_site,
                            ).verdict
                            == TriBool.yes
                        ):
                            some_param_arg_ok = True
            elif some_desugared_a_params:
                var ac_sp = pre_align_param(eff_a_arg_tid, dm.arenas.types)
                if ac_sp.is_valid() and Int(ac_sp.raw) < Int(
                    dm.arenas.types.count()
                ):
                    var ap_idx_found = -1
                    match dm.arenas.types.get(ac_sp).kind:
                        case .param_index_type(0, ap_idx):
                            if Int(ap_idx) < len(a_params):
                                ap_idx_found = Int(ap_idx)
                        case .param_decl_type(ap_pd):
                            if dm.arenas.decls.is_valid_id(ap_pd):
                                var ap_nm = dm.arenas.decls.get_entry(
                                    ap_pd
                                ).name_sym
                                for api_k in range(len(a_params)):
                                    if a_params[api_k].name_sym == ap_nm:
                                        ap_idx_found = api_k
                                        break
                        case _:
                            pass
                    if ap_idx_found >= 0:
                        var ap_bound = pre_align_param(
                            a_params[ap_idx_found].type_id, dm.arenas.types
                        )
                        var ec_sp = pre_align_param(
                            eff_e_arg_tid, dm.arenas.types
                        )
                        var ec_tr = ec_sp
                        if ec_sp.is_valid() and Int(ec_sp.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .some_trait(ec_in) = dm.arenas.types.get(
                                ec_sp
                            ).kind:
                                ec_tr = pre_align_param(ec_in, dm.arenas.types)
                        if (
                            ap_bound == ec_tr
                            or check_trait_conformance_sema(
                                dm,
                                diag,
                                solver.eval_ctx,
                                ec_tr,
                                ap_bound,
                                use_site,
                            ).verdict
                            == TriBool.yes
                        ):
                            some_param_arg_ok = True
            elif len(a_params) == len(e_params) and len(a_params) > 0:
                var ac_ae = pre_align_param(eff_a_arg_tid, dm.arenas.types)
                var ec_ae = pre_align_param(eff_e_arg_tid, dm.arenas.types)
                var ka_ae = -1
                var ke_ae = -1
                if ac_ae.is_valid() and Int(ac_ae.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(ac_ae).kind:
                        case .param_index_type(0, a_ix):
                            if Int(a_ix) < len(a_params):
                                ka_ae = Int(a_ix)
                        case .param_decl_type(a_pd):
                            if dm.arenas.decls.is_valid_id(a_pd):
                                var a_nm = dm.arenas.decls.get_entry(
                                    a_pd
                                ).name_sym
                                for ak in range(len(a_params)):
                                    if a_params[ak].name_sym == a_nm:
                                        ka_ae = ak
                                        break
                        case _:
                            pass
                if ec_ae.is_valid() and Int(ec_ae.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(ec_ae).kind:
                        case .param_index_type(0, e_ix):
                            if Int(e_ix) < len(e_params):
                                ke_ae = Int(e_ix)
                        case .param_decl_type(e_pd):
                            if dm.arenas.decls.is_valid_id(e_pd):
                                var e_nm = dm.arenas.decls.get_entry(
                                    e_pd
                                ).name_sym
                                for ek in range(len(e_params)):
                                    if e_params[ek].name_sym == e_nm:
                                        ke_ae = ek
                                        break
                        case _:
                            pass
                if ka_ae >= 0 and ka_ae == ke_ae:
                    some_param_arg_ok = True
            if some_param_arg_ok:
                continue
            var arg_sub = self._match_types_rec(
                eff_a_arg_tid,
                eff_e_arg_tid,
                slots if allow_index_slots else empty_inner_slots,
                slot_by_decl,
                hook,
                solver,
                dm,
                diag,
                use_site,
                allow_implicit=False,
                is_speculative=is_speculative,
                depth=depth + 1,
            )
            match arg_sub.outcome:
                case .failed() | .poisoned(_):
                    return FnTypeMatchResult(
                        False, 0, 0, 0, DiagId.INVALID, False
                    )
                case .deferred():
                    inconclusive = True
                case .unified():
                    pass
            num_pbind += arg_sub.num_param_bindings

        if (
            is_partial_lam
            and not a_tup[2].is_valid()
            and not a_out_ret_t.is_valid()
        ):
            pass
        else:
            var a_ret_src = a_tup[2]
            if a_out_ret_t.is_valid() and (
                not a_ret_src.is_valid()
                or is_std_none_or_none_struct_type(dm, a_ret_src)
            ):
                a_ret_src = a_out_ret_t
            var a_ret = pre_align_param(a_ret_src, dm.arenas.types)
            var e_ret_src = e_tup[2]
            if e_out_ret_t.is_valid() and (
                not e_ret_src.is_valid()
                or is_std_none_or_none_struct_type(dm, e_ret_src)
            ):
                e_ret_src = e_out_ret_t
            var e_ret_raw = unshift_fn_type_inner_type(
                e_ret_src, dm, diag, use_site
            ) if allow_index_slots else e_ret_src
            var e_ret = pre_align_param(e_ret_raw, dm.arenas.types)
            var a_ret_kind = dm.arenas.types.get(a_ret).kind
            var e_ret_kind = dm.arenas.types.get(e_ret).kind
            var ret_a_t = a_ret
            var ret_e_t = e_ret
            var ret_allow_imp = False if is_partial_lam else allow_implicit
            if case .ref_type(et_inner, e_orig, e_as) = e_ret_kind:
                if case .ref_type(at_inner, a_orig, a_as) = a_ret_kind:
                    if a_as != e_as:
                        return FnTypeMatchResult(
                            False, 0, 0, 0, DiagId.INVALID, False
                        )
                    var orig_o = self._match_origin_into_slots(
                        a_orig,
                        e_orig,
                        slots if allow_index_slots else empty_inner_slots,
                        slot_by_decl,
                        solver,
                        dm,
                        diag,
                    )
                    if case .failed() = orig_o:
                        var a_mut = dm.arenas.origins.mutability_of(a_orig)
                        var e_mut = dm.arenas.origins.mutability_of(e_orig)
                        if not mutability_subtypes_to(
                            a_mut, e_mut, _make_and_origin_noop
                        ):
                            return FnTypeMatchResult(
                                False, 0, 0, 0, DiagId.INVALID, False
                            )
                        if not dm.arenas.origins.covers_readonly(
                            e_orig, a_orig
                        ) and (
                            unify_origins(
                                solver.eval_ctx,
                                dm.arenas.origins,
                                dm.arenas.param_exprs,
                                e_orig,
                                a_orig,
                            )
                            != TriBool.yes
                        ):
                            var ukind_r = classify_unsafe_ref_origin_conv(
                                dm.arenas.origins, a_orig, e_orig
                            )
                            if ukind_r != 0:
                                if not is_speculative:
                                    dm.unsafe_ref_conversions.append(
                                        (a_orig, e_orig, use_site, ukind_r)
                                    )
                            else:
                                return FnTypeMatchResult(
                                    False, 0, 0, 0, DiagId.INVALID, False
                                )
                    ret_a_t = at_inner
                    ret_e_t = et_inner
                    ret_allow_imp = False
                else:
                    return FnTypeMatchResult(
                        False, 0, 0, 0, DiagId.INVALID, False
                    )
            elif case .ref_type(at_inner, _, _) = a_ret_kind:
                if not _check_copyable_for_ref_decay(
                    at_inner, solver, dm, diag, use_site
                ):
                    return FnTypeMatchResult(
                        False, 0, 0, 0, DiagId.INVALID, False
                    )
                ret_a_t = at_inner
            var ret_allow_slots = allow_index_slots
            if (
                not ret_allow_slots
                and ret_e_t.is_valid()
                and Int(ret_e_t.raw) < Int(dm.arenas.types.count())
            ):
                var ret_ec_s = pre_align_param(ret_e_t, dm.arenas.types)
                if ret_ec_s.is_valid() and Int(ret_ec_s.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .param_decl_type(ret_pd) = dm.arenas.types.get(
                        ret_ec_s
                    ).kind:
                        if ret_pd in slot_by_decl:
                            ret_allow_slots = True
            var ret_sub = self._match_types_rec(
                ret_a_t,
                ret_e_t,
                slots if ret_allow_slots else empty_inner_slots,
                slot_by_decl,
                hook,
                solver,
                dm,
                diag,
                use_site,
                allow_implicit=ret_allow_imp,
                is_speculative=is_speculative,
                depth=depth + 1,
            )
            match ret_sub.outcome:
                case .failed() | .poisoned(_):
                    return FnTypeMatchResult(
                        False, 0, 0, 0, DiagId.INVALID, False
                    )
                case .deferred():
                    inconclusive = True
                case .unified():
                    pass
            num_imp += ret_sub.num_implicit_conversions
            num_pbind += ret_sub.num_param_bindings

        if a_tup[5] and not a_tup[4].is_empty():
            var cids = List[ConstraintId]()
            var cv = dm.arenas.types.constraint_slice_view(a_tup[4])
            for ci in range(len(cv)):
                cids.append(cv[ci])
            var eff_defer = (
                allow_where_deferral or solver.deferred_ctx.can_declare_implicit
            )
            var spec_tok = solver.eval_ctx.begin_speculative_diags()
            var w_out = discharge_constraint_list(
                ImmSpan(cids),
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
                use_site,
                allow_deferral=eff_defer,
            )
            solver.eval_ctx.discard_speculative_diags(spec_tok, diag)
            solver.eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
            if w_out.verdict == TriBool.no:
                return FnTypeMatchResult(False, 0, 0, 0, DiagId.INVALID, False)
            if w_out.verdict == TriBool.unknown:
                if not eff_defer:
                    return FnTypeMatchResult(
                        False, 0, 0, 0, DiagId.INVALID, False
                    )
                inconclusive = True

        return FnTypeMatchResult(
            True,
            num_imp,
            num_conv_mismatch,
            num_pbind,
            DiagId.INVALID,
            inconclusive,
        )


def _count_wildcard_struct_params(
    dm: DeclMaterializer, tid: TypeId, count_bare_generic: Bool = False
) -> UInt32:
    """Counts unbound wildcard `_` (`ellipsis_val`) or (when `count_bare_generic`
    is True, e.g. implicit conversion targets) omitted generic struct parameters
    on `tid` so `OverloadFitness` Tier 4 prefers concrete overloads over
    wildcard-parametric ones (`Span[T, _]`, bare `StringSpan`)."""
    var c = pre_align_param(tid, dm.arenas.types)
    if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
        return 0
    if case .struct_type(sd_r, psp) = dm.arenas.types.get(c).kind:
        var pv = dm.arenas.types.param_slice_view(psp)
        if len(pv) > 0:
            var cnt: UInt32 = 0
            for i in range(len(pv)):
                var pe = pv[i]
                if pe.is_valid() and Int(pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.ellipsis_val()) = (
                        dm.arenas.param_exprs.nodes[Int(pe.raw)]
                    ):
                        cnt += 1
            return cnt
        if not count_bare_generic:
            return 0
        var sd = unwrap_import_decl_fast(dm, sd_r)
        if dm.arenas.decls.is_valid_id(sd):
            var ps = dm.arenas.decls.get_param_specs(sd)
            if not ps.is_empty():
                return UInt32(ps.count)
            if dm.arenas.decls.has_signature(sd):
                var pds = dm.arenas.decls.get_signature(sd).param_decls
                if not pds.is_empty():
                    return UInt32(pds.count)
    return 0


def _extract_pointer_mlir_proj_info(
    base_tid: TypeId,
    mem_decl: DeclId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> Tuple[Int, DeclId, Int, ParamExprId, Int, ParamExprId]:
    """Non-generic helper inspecting stdlib `Pointer._mlir_type` (kind=1) or
    `Pointer._mlir_lit_ref` (kind=2) type projections."""
    var md_u = _unwrap_import_decl_for_param_inf(
        dm, diag, solver, mem_decl, use_site
    )
    if not (dm.arenas.decls.is_valid_id(md_u) and dm.is_std_package_decl(md_u)):
        return (
            0,
            DeclId.INVALID,
            -1,
            ParamExprId.INVALID,
            -1,
            ParamExprId.INVALID,
        )
    var md_nm = dm.arenas.interner.resolve_ref(
        dm.arenas.decls.get_entry(md_u).name_sym
    )
    var kind = 1 if (
        md_nm == "_mlir_type" or md_nm == "_mlir_kgen_pointer_type"
    ) else (2 if md_nm == "_mlir_lit_ref" else 0)
    if kind == 0:
        return (
            0,
            DeclId.INVALID,
            -1,
            ParamExprId.INVALID,
            -1,
            ParamExprId.INVALID,
        )
    var bc = pre_align_param(
        unwrap_struct_generator_type(dm, base_tid), dm.arenas.types
    )
    if not (bc.is_valid() and Int(bc.raw) < Int(dm.arenas.types.count())):
        return (
            kind,
            DeclId.INVALID,
            -1,
            ParamExprId.INVALID,
            -1,
            ParamExprId.INVALID,
        )
    if case .struct_type(sd_raw, psp_raw) = dm.arenas.types.get(bc).kind:
        var sd_c = sd_raw
        var psp_c = psp_raw
        var sd_u = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, sd_c, use_site
        )
        if dm.arenas.std_symbols.is_kind(sd_u, StdSymbolKind.pointer):
            var pv = dm.arenas.types.param_slice_view(psp_c)
            var t_idx = -1
            var o_idx = -1
            var orig_pe = ParamExprId.INVALID
            if len(pv) >= 3:
                var p0_is_t = False
                if pv[0].is_valid() and Int(pv[0].raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(pv[0].raw)]:
                        case .value(.type_val(_)) | .type_param(_, _):
                            p0_is_t = True
                        case _:
                            pass
                t_idx = 0 if p0_is_t else 1
                o_idx = 1 if p0_is_t else 2
                orig_pe = pv[o_idx]
            elif len(pv) >= 1:
                t_idx = 0
                if len(pv) >= 2:
                    o_idx = 1
                    orig_pe = pv[1]
            var elem_pe = pv[t_idx] if t_idx >= 0 else ParamExprId.INVALID
            return (kind, sd_u, t_idx, elem_pe, o_idx, orig_pe)
    return (
        kind,
        DeclId.INVALID,
        -1,
        ParamExprId.INVALID,
        -1,
        ParamExprId.INVALID,
    )


def _resolve_pointer_proj_elem_type(
    elem_pe: ParamExprId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    allow_pe_match: TypeId = TypeId.INVALID,
) -> Tuple[Bool, TypeId, Bool]:
    """Resolves the `T` parameter expression of a `Pointer[T, ...]` projection.
    Returns `(is_ellipsis, elem_tid, matched_allow_pe)`."""
    if elem_pe.is_valid() and Int(elem_pe.raw) < len(
        dm.arenas.param_exprs.nodes
    ):
        if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
            Int(elem_pe.raw)
        ]:
            return (True, TypeId.INVALID, False)
    var el_t = extract_type_from_pe(dm, elem_pe)
    if (
        not el_t.is_valid()
        and elem_pe.is_valid()
        and Int(elem_pe.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        match dm.arenas.param_exprs.nodes[Int(elem_pe.raw)]:
            case .param_decl_ref(epd, _):
                el_t = dm.arenas.types.intern(TypeKind.param_decl_type(epd))
            case .param_index_ref(ed, ei, _):
                el_t = dm.arenas.types.intern(TypeKind.param_index_type(ed, ei))
            case _:
                pass
    if not el_t.is_valid() and elem_pe.is_valid():
        if allow_pe_match.is_valid():
            var ap_c = pre_align_param(allow_pe_match, dm.arenas.types)
            if ap_c.is_valid() and Int(ap_c.raw) < Int(dm.arenas.types.count()):
                if case .type_projection(_, _, a_ep) = dm.arenas.types.get(
                    ap_c
                ).kind:
                    if a_ep == elem_pe:
                        return (False, allow_pe_match, True)
        el_t = resolve_type_projection_sema(
            dm.arenas.types.intern(
                TypeKind.type_projection(
                    TypeId.INVALID, DeclId.INVALID, elem_pe
                )
            ),
            solver,
            dm,
            diag,
            use_site,
        )
    return (False, el_t, False)


def _bind_pointer_proj_ellipsis_slot(
    ptr_decl: DeclId,
    slot_idx_in_ptr: Int,
    val: PValue,
    mut slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    dm: DeclMaterializer,
    fallback_direct_idx: Bool,
):
    if not dm.arenas.decls.has_signature(ptr_decl):
        return
    var epds = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(ptr_decl).param_decls
    )
    var t_slot = -1
    if slot_idx_in_ptr >= 0 and slot_idx_in_ptr < len(epds):
        if case .some(si) = slot_by_decl.find(epds[slot_idx_in_ptr]):
            if si >= 0 and si < len(slots):
                t_slot = si
    if (
        t_slot < 0
        and fallback_direct_idx
        and slot_idx_in_ptr >= 0
        and slot_idx_in_ptr < len(slots)
        and slots[slot_idx_in_ptr].state == ParamSlotState.unbound
    ):
        t_slot = slot_idx_in_ptr
    if t_slot >= 0 and slots[t_slot].state == ParamSlotState.unbound:
        slots[t_slot].value = val
        slots[t_slot].state = ParamSlotState.bound_inferred


def resolve_struct_or_alias_type(
    name: String,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    var d = lookup_std_or_prelude_struct(name, solver, dm, diag, use_site)
    if not dm.arenas.decls.is_valid_id(d):
        return TypeId.INVALID
    var k = dm.arenas.decls.get_entry(d).kind
    if k == DeclKind.struct_decl:
        return dm.arenas.types.intern(TypeKind.struct_type(d, SliceSpan.EMPTY))
    if k == DeclKind.alias_decl:
        if not dm.arenas.decls.has_body(d) and not dm.active_decls.contains(d):
            try:
                _ = dm.materialize_decl_body(diag, d, use_site)
            except:
                pass
        if dm.arenas.decls.has_body(d):
            if case .some(cv) = dm.arenas.decls.get_body(d).comptime_value:
                if case .type_val(tv) = cv:
                    return resolve_type_projection_sema(
                        tv, solver, dm, diag, use_site
                    )
                elif case .symbolic_param_expr(spe) = cv:
                    var _sp_tmp_ev_diag3 = diag.begin_spec_scope()
                    var ev = eval_param_expr_with_inliner(
                        spe,
                        solver.eval_ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        solver.inliner,
                        diag,
                        use_site,
                        emit_div_zero_error=False,
                    )
                    diag.end_spec_scope_rollback(_sp_tmp_ev_diag3)
                    if ev.kind == EvalOutcomeKind.folded:
                        if case .type_val(tv) = ev.value:
                            return resolve_type_projection_sema(
                                tv, solver, dm, diag, use_site
                            )
                        elif case .singleton_val(tv) = ev.value:
                            return resolve_type_projection_sema(
                                tv, solver, dm, diag, use_site
                            )
        if not dm.arenas.decls.has_signature(
            d
        ) and not dm.active_decls.contains(d):
            try:
                _ = solver.materialize_decl_sig(dm, diag, d, use_site)
            except:
                pass
        if dm.arenas.decls.has_signature(d):
            var st = pre_align_param(
                dm.arenas.decls.get_signature(d).type_id, dm.arenas.types
            )
            if st.is_valid() and Int(st.raw) < Int(dm.arenas.types.count()):
                if case .meta_type(inner) = dm.arenas.types.get(st).kind:
                    var ic = pre_align_param(inner, dm.arenas.types)
                    if ic.is_valid() and Int(ic.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .type_type() = dm.arenas.types.get(ic).kind:
                            return TypeId.INVALID
                    return inner
        if dm.arenas.std_symbols.is_kind(
            d, StdSymbolKind.int_type
        ) or dm.arenas.std_symbols.is_kind(d, StdSymbolKind.float64):
            var simd_d = lookup_std_or_prelude_struct(
                "SIMD", solver, dm, diag, use_site
            )
            if (
                dm.arenas.decls.is_valid_id(simd_d)
                and dm.arenas.decls.get_entry(simd_d).kind
                == DeclKind.struct_decl
            ):
                var dt_code = UInt16(82) if dm.arenas.std_symbols.is_kind(
                    d, StdSymbolKind.float64
                ) else UInt16(3)
                var dt_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.dtype_val(dt_code))
                )
                var w1 = dm.arenas.param_exprs.make_int(
                    1, dm.arenas.types.intern(TypeKind.mlir_index_type())
                )
                var s_args: List[ParamExprId] = [dt_pe, w1]
                return dm.arenas.types.intern(
                    TypeKind.struct_type(
                        simd_d,
                        dm.arenas.types.intern_param_slice(ImmSpan(s_args)),
                    )
                )
    return TypeId.INVALID


def get_int_type_sema(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    var t = resolve_struct_or_alias_type("Int", solver, dm, diag, use_site)
    if t.is_valid():
        return t
    return dm.arenas.types.intern(TypeKind.mlir_index_type())


def _normalize_simd_or_index_type_sema(
    tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    if not tid.is_valid():
        return tid
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid
    match dm.arenas.types.get(ct).kind:
        case .simd_type(_, _):
            var canon = canonicalize_simd_type_for_unify(dm, ct)
            if canon.is_valid() and Int(canon.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .simd_type(dt_e, sz_e) = dm.arenas.types.get(
                    canon
                ).kind:
                    var dt_c = dt_e
                    var sz_c = sz_e
                    var simd_d = lookup_std_or_prelude_struct(
                        "SIMD", solver, dm, diag, use_site
                    )
                    if dm.arenas.decls.is_valid_id(simd_d):
                        var ps: List[ParamExprId] = [dt_c, sz_c]
                        return dm.arenas.types.intern(
                            TypeKind.struct_type(
                                simd_d,
                                dm.arenas.types.intern_param_slice(ImmSpan(ps)),
                            )
                        )
        case .mlir_index_type():
            var it = get_int_type_sema(solver, dm, diag, use_site)
            if it.is_valid():
                return it
        case _:
            pass
    return tid


def _resolve_struct_member_alias_type_sema(
    base_tid: TypeId,
    member_sym: UInt32,
    app_args: List[ParamExprId],
    has_app_args: Bool,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    depth: Int,
) -> TypeId:
    """Resolves a concrete struct's associated member `alias_decl` (e.g.
    `List[Int].IteratorType[origin]` -> `_ListIter[Int, origin]`, or
    `_ListIter[Int, origin].Element` -> `Int`) across `.mojoc` and `.mojo`."""
    if depth > 8 or not base_tid.is_valid() or member_sym == 0:
        return TypeId.INVALID
    var bt = pre_align_param(base_tid, dm.arenas.types)
    for _ in range(8):
        if not bt.is_valid() or Int(bt.raw) >= Int(dm.arenas.types.count()):
            return TypeId.INVALID
        match dm.arenas.types.get(bt).kind:
            case .ref_type(bi, _, _) | .meta_type(bi):
                bt = pre_align_param(bi, dm.arenas.types)
            case _:
                break
    if not bt.is_valid() or Int(bt.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    var sd_raw: DeclId
    var base_pspan: SliceSpan
    if case .struct_type(d, ps) = dm.arenas.types.get(bt).kind:
        sd_raw = d
        base_pspan = ps
    else:
        return TypeId.INVALID
    var sd = unwrap_import_decl_fast(dm, sd_raw)
    if not dm.arenas.decls.is_valid_id(sd):
        return TypeId.INVALID
    if not dm.arenas.decls.has_signature(sd) and not dm.active_decls.contains(
        sd
    ):
        try:
            _ = solver.materialize_decl_sig(dm, diag, sd, use_site)
        except:
            pass
    if not dm.arenas.decls.has_body(sd) and not dm.active_decls.contains(sd):
        try:
            _ = dm.materialize_decl_body(diag, sd, use_site)
        except:
            pass
    if not dm.arenas.decls.has_signature(sd):
        return TypeId.INVALID
    var ms = dm.arenas.decls.get_signature(sd).members_scope
    if not ms.is_valid():
        return TypeId.INVALID
    var hits = dm.arenas.scopes.lookup_local(ms, member_sym)
    var m_decl = DeclId.INVALID
    for hi in range(len(hits)):
        var hd = unwrap_import_decl_fast(dm, hits[hi])
        if (
            dm.arenas.decls.is_valid_id(hd)
            and dm.arenas.decls.get_entry(hd).kind == DeclKind.alias_decl
        ):
            m_decl = hd
            break
    if not dm.arenas.decls.is_valid_id(m_decl):
        return TypeId.INVALID
    if not dm.arenas.decls.has_signature(
        m_decl
    ) and not dm.active_decls.contains(m_decl):
        try:
            _ = solver.materialize_decl_sig(dm, diag, m_decl, use_site)
        except:
            pass
    if not dm.arenas.decls.has_body(m_decl) and not dm.active_decls.contains(
        m_decl
    ):
        try:
            _ = dm.materialize_decl_body(diag, m_decl, use_site)
        except:
            pass
    var raw_t = TypeId.INVALID
    var sig_fb = extract_member_alias_sig_fallback(dm, m_decl)
    var is_gen_alias = sig_fb[0]
    var sig_fallback_t = sig_fb[1]
    # Prefer `body.comptime_value` FIRST because aliases with trait annotations
    # (e.g. `comptime IteratorType[...]: Iterator = _ListIter[Self.T, ...]`)
    # store the concrete RHS in `comptime_value` (`type_val` or
    # `symbolic_param_expr`) while `signature.type_id` holds the trait annotation.
    if dm.arenas.decls.has_body(m_decl):
        if case .some(cv_m) = dm.arenas.decls.get_body(m_decl).comptime_value:
            match cv_m:
                case .type_val(tv_m) | .singleton_val(tv_m):
                    raw_t = tv_m
                case .symbolic_param_expr(sym_pe):
                    var u_sym = unwrap_upcast_downcast_pe(dm, sym_pe)
                    var ex_t = extract_type_from_pe(dm, u_sym)
                    if ex_t.is_valid():
                        raw_t = ex_t
                    elif u_sym.is_valid() and Int(u_sym.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(u_sym.raw)]:
                            case .param_decl_ref(pd_m, _):
                                raw_t = dm.arenas.types.intern(
                                    TypeKind.param_decl_type(pd_m)
                                )
                            case .param_index_ref(d_m, i_m, _):
                                raw_t = dm.arenas.types.intern(
                                    TypeKind.param_index_type(d_m, i_m)
                                )
                            case .value(.generator_val(gd_m, _)):
                                is_gen_alias = True
                                if dm.arenas.decls.has_signature(gd_m):
                                    var gd_t = pre_align_param(
                                        dm.arenas.decls.get_signature(
                                            gd_m
                                        ).type_id,
                                        dm.arenas.types,
                                    )
                                    if gd_t.is_valid() and Int(gd_t.raw) < Int(
                                        dm.arenas.types.count()
                                    ):
                                        if case .generator_type(
                                            _, gd_body, _
                                        ) = dm.arenas.types.get(gd_t).kind:
                                            raw_t = gd_body
                            case .get_witness(_, _, _, _) | .apply(
                                _, _, _
                            ) | .bind_params(_, _, _):
                                raw_t = dm.arenas.types.intern(
                                    TypeKind.type_projection(
                                        dm.arenas.types.type_type(),
                                        DeclId.INVALID,
                                        u_sym,
                                    )
                                )
                            case _:
                                pass
                case .generator_val(gd_m, _):
                    is_gen_alias = True
                    if dm.arenas.decls.has_signature(gd_m):
                        var gd_t = pre_align_param(
                            dm.arenas.decls.get_signature(gd_m).type_id,
                            dm.arenas.types,
                        )
                        if gd_t.is_valid() and Int(gd_t.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .generator_type(_, gd_body, _) = (
                                dm.arenas.types.get(gd_t).kind
                            ):
                                raw_t = gd_body
                case _:
                    pass
    if raw_t.is_valid() and Int(raw_t.raw) < Int(dm.arenas.types.count()):
        var rc_m = pre_align_param(raw_t, dm.arenas.types)
        if rc_m.is_valid() and Int(rc_m.raw) < Int(dm.arenas.types.count()):
            if case .meta_type(rm_in) = dm.arenas.types.get(rc_m).kind:
                raw_t = rm_in
    if not raw_t.is_valid() or raw_t == dm.arenas.types.type_type():
        if sig_fallback_t.is_valid() and Int(sig_fallback_t.raw) < Int(
            dm.arenas.types.count()
        ):
            var sfc = pre_align_param(sig_fallback_t, dm.arenas.types)
            var is_abstract_tr = False
            if sfc.is_valid() and Int(sfc.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(sfc).kind:
                    case (
                        .trait_type(_) | .trait_intersection(_) | .some_trait(_)
                    ):
                        is_abstract_tr = True
                    case _:
                        pass
            if not is_abstract_tr:
                raw_t = sig_fallback_t
    if not raw_t.is_valid() or raw_t == dm.arenas.types.type_type():
        return TypeId.INVALID

    var res_t = raw_t
    if (
        is_gen_alias or member_alias_has_own_params(dm, m_decl)
    ) and has_app_args:
        if len(app_args) > 0:
            var aligned_app = align_member_alias_app_args(dm, m_decl, app_args)
            var repl_a = IndexParameterReplacer.partial(ImmSpan(aligned_app))
            var _sp_ra = diag.begin_spec_scope()
            res_t = repl_a.replace_type(
                res_t,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                diag,
                use_site,
            )
            diag.end_spec_scope_rollback(_sp_ra)
            if dm.arenas.decls.has_signature(m_decl):
                var mpv_raw = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(m_decl).param_decls
                )
                var mpv = List[DeclId](capacity=len(mpv_raw))
                for mpi in range(len(mpv_raw)):
                    mpv.append(mpv_raw[mpi])
                if len(mpv) > 0:
                    var mdmap = Dict[DeclId, ParamExprId]()
                    var off = (
                        len(mpv) - len(app_args) if len(mpv)
                        > len(app_args) else 0
                    )
                    for ai in range(len(app_args)):
                        if off + ai < len(mpv):
                            mdmap[mpv[off + ai]] = app_args[ai]
                    if off > 0 and len(app_args) < len(mpv):
                        var m_sp = dm.arenas.decls.get_param_specs(m_decl)
                        var m_spv_raw = dm.arenas.types.fn_param_slice_view(
                            m_sp
                        )
                        var m_is_inf = List[Bool](capacity=len(m_spv_raw))
                        for msi in range(len(m_spv_raw)):
                            m_is_inf.append(
                                m_spv_raw[msi].passing == PassingKind.infer_only
                            )
                        if len(m_is_inf) == len(mpv):
                            for mi_a in range(off):
                                if m_is_inf[mi_a] and mpv[mi_a] not in mdmap:
                                    for oi_a in range(off, len(mpv)):
                                        if case .some(b_oa) = mdmap.find(
                                            mpv[oi_a]
                                        ):
                                            var boa_u = (
                                                unwrap_upcast_downcast_pe(
                                                    dm, b_oa
                                                )
                                            )
                                            if boa_u.is_valid() and Int(
                                                boa_u.raw
                                            ) < len(
                                                dm.arenas.param_exprs.nodes
                                            ):
                                                if case .value(ov_a) = (
                                                    dm.arenas.param_exprs.nodes[
                                                        Int(boa_u.raw)
                                                    ]
                                                ):
                                                    if case .some(oid_a) = (
                                                        extract_origin_id_from_pval(
                                                            ov_a, dm
                                                        )
                                                    ):
                                                        var om_a = dm.arenas.origins.mutability_of(
                                                            oid_a
                                                        )
                                                        if (
                                                            om_a
                                                            == OriginMutability.mut()
                                                        ):
                                                            mdmap[
                                                                mpv[mi_a]
                                                            ] = dm.arenas.param_exprs.make_bool(
                                                                True
                                                            )
                                                            break
                                                        elif (
                                                            om_a
                                                            == OriginMutability.imm()
                                                        ):
                                                            mdmap[
                                                                mpv[mi_a]
                                                            ] = dm.arenas.param_exprs.make_bool(
                                                                False
                                                            )
                                                            break
                                                        elif case .parametric(
                                                            mp_a
                                                        ) = om_a:
                                                            if mp_a.is_valid():
                                                                mdmap[
                                                                    mpv[mi_a]
                                                                ] = mp_a
                                                                break
                    if len(mdmap) > 0:
                        res_t = subst_decl_refs_in_type(
                            res_t,
                            mdmap,
                            dm.arenas.types,
                            dm.arenas.param_exprs,
                            dm.arenas.origins,
                            dm.arenas.traits,
                            dm.arenas.constraints,
                            fold_ops=True,
                            unwrap_upcast=False,
                        )
    res_t = subst_struct_member_alias_refs_in_type(res_t, sd, bt, m_decl, dm)
    res_t = subst_mojoc_base_type_params(res_t, bt, dm)
    var bv = dm.arenas.types.param_slice_view(base_pspan)
    var sd_n_p = Int(dm.arenas.decls.get_signature(sd).param_decls.count)
    if len(bv) > 0 and (sd_n_p == 0 or len(bv) >= sd_n_p):
        var bpes = List[ParamExprId](capacity=len(bv))
        for bi in range(len(bv)):
            bpes.append(unwrap_upcast_downcast_pe(dm, bv[bi]))
        var repl_b = IndexParameterReplacer.partial(ImmSpan(bpes))
        var _sp_rb = diag.begin_spec_scope()
        res_t = repl_b.replace_type(
            res_t,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            diag,
            use_site,
        )
        diag.end_spec_scope_rollback(_sp_rb)
    if res_t.is_valid() and res_t != base_tid:
        res_t = infer_struct_leading_origin_mut_pe(res_t, dm)
        return resolve_type_projection_sema(
            res_t, solver, dm, diag, use_site, depth + 1
        )
    return res_t


def resolve_witness_or_apply_type_pe(
    pe: ParamExprId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    depth: Int = 0,
) -> TypeId:
    """Resolves a type-producing `ParamExprId` through `get_witness` and
    `apply(get_witness(...), ...)` (e.g. `IterableType.IteratorType[...].Element`
    for concrete `IterableType = List[Int]` -> `Int`)."""
    if depth > 8 or not pe.is_valid():
        return TypeId.INVALID
    var u = unwrap_upcast_downcast_pe(dm, pe)
    if not u.is_valid() or Int(u.raw) >= len(dm.arenas.param_exprs.nodes):
        return TypeId.INVALID
    match dm.arenas.param_exprs.nodes[Int(u.raw)]:
        case .value(.type_val(tv)) | .value(.singleton_val(tv)) | .type_param(
            tv, _
        ):
            return resolve_type_projection_sema(
                tv, solver, dm, diag, use_site, depth + 1
            )
        case .get_witness(tv_pid, _, member_decl, _):
            if not dm.arenas.decls.is_valid_id(member_decl):
                return TypeId.INVALID
            var msym = dm.arenas.decls.get_entry(member_decl).name_sym
            var base_t = resolve_witness_or_apply_type_pe(
                tv_pid, solver, dm, diag, use_site, depth + 1
            )
            if not base_t.is_valid():
                return TypeId.INVALID
            return _resolve_struct_member_alias_type_sema(
                base_t,
                msym,
                List[ParamExprId](),
                False,
                solver,
                dm,
                diag,
                use_site,
                depth + 1,
            )
        case .apply(callee_pe, app_args_sp, _):
            var callee_u = unwrap_upcast_downcast_pe(dm, callee_pe)
            if not callee_u.is_valid() or Int(callee_u.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                return TypeId.INVALID
            var args_snap = dm.arenas.param_exprs._snapshot_args(app_args_sp)
            if case .get_witness(tv_pid, _, member_decl, _) = (
                dm.arenas.param_exprs.nodes[Int(callee_u.raw)]
            ):
                if not dm.arenas.decls.is_valid_id(member_decl):
                    return TypeId.INVALID
                var msym = dm.arenas.decls.get_entry(member_decl).name_sym
                var base_t = resolve_witness_or_apply_type_pe(
                    tv_pid, solver, dm, diag, use_site, depth + 1
                )
                if not base_t.is_valid():
                    return TypeId.INVALID
                return _resolve_struct_member_alias_type_sema(
                    base_t,
                    msym,
                    args_snap,
                    True,
                    solver,
                    dm,
                    diag,
                    use_site,
                    depth + 1,
                )
            return TypeId.INVALID
        case .bind_params(callee_pe, _, bvals_sp):
            var callee_u = unwrap_upcast_downcast_pe(dm, callee_pe)
            if not callee_u.is_valid() or Int(callee_u.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                return TypeId.INVALID
            var bvals_snap = dm.arenas.param_exprs._snapshot_args(bvals_sp)
            if case .get_witness(tv_pid, _, member_decl, _) = (
                dm.arenas.param_exprs.nodes[Int(callee_u.raw)]
            ):
                if not dm.arenas.decls.is_valid_id(member_decl):
                    return TypeId.INVALID
                var msym = dm.arenas.decls.get_entry(member_decl).name_sym
                var base_t = resolve_witness_or_apply_type_pe(
                    tv_pid, solver, dm, diag, use_site, depth + 1
                )
                if not base_t.is_valid():
                    return TypeId.INVALID
                return _resolve_struct_member_alias_type_sema(
                    base_t,
                    msym,
                    bvals_snap,
                    True,
                    solver,
                    dm,
                    diag,
                    use_site,
                    depth + 1,
                )
            return TypeId.INVALID
        case _:
            return TypeId.INVALID


def _resolve_type_elem_pe(
    pe: ParamExprId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    depth: Int,
    unwrap_free_type_param: Bool,
) -> Tuple[ParamExprId, Bool, Bool]:
    """Resolves a single type-bearing `ParamExprId` (`.type_val` / `.type_param` /
    `.get_witness` / `.apply(get_witness, ...)` / `.bind_params(get_witness, ...)`).
    Returns `(new_pe, changed, is_type_elem)`."""
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return (pe, False, False)
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.type_val(tv)):
            var tv_c = tv
            var rtv = resolve_type_projection_sema(
                tv_c, solver, dm, diag, use_site, depth + 1
            )
            if rtv.is_valid() and rtv != tv_c:
                return (dm.arenas.param_exprs.make_type(rtv), True, True)
            return (pe, False, True)
        case .type_param(tv, _):
            var tv_c = tv
            var rtv = resolve_type_projection_sema(
                tv_c, solver, dm, diag, use_site, depth + 1
            )
            if rtv.is_valid() and not has_free_param_ref_in_type(dm, rtv):
                return (dm.arenas.param_exprs.make_type(rtv), True, True)
            if unwrap_free_type_param and rtv.is_valid() and rtv != tv_c:
                return (
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.type_param(
                            rtv, dm.arenas.types.type_type()
                        )
                    ),
                    True,
                    True,
                )
            return (pe, False, True)
        case .get_witness(_, _, _, _) | .apply(_, _, _) | .bind_params(_, _, _):
            var wtv = resolve_witness_or_apply_type_pe(
                pe, solver, dm, diag, use_site, depth + 1
            )
            if wtv.is_valid() and not has_free_param_ref_in_type(dm, wtv):
                return (dm.arenas.param_exprs.make_type(wtv), True, True)
            return (pe, False, False)
        case _:
            return (pe, False, False)


def resolve_type_projection_sema(
    tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    depth: Int = 0,
) -> TypeId:
    """Resolves closed `TypeKind.type_projection` aliases, packs variadic struct
    param slices, and normalizes `simd_type` / `mlir_index_type`."""
    if depth > 8 or not tid.is_valid():
        return tid
    var norm = _normalize_simd_or_index_type_sema(
        tid, solver, dm, diag, use_site
    )
    if depth <= 4:
        var ms_norm = resolve_mojo_source_struct_type_projection(norm, dm, diag)
        if ms_norm.is_valid() and ms_norm != norm:
            norm = _normalize_simd_or_index_type_sema(
                ms_norm, solver, dm, diag, use_site
            )
    var ct = pre_align_param(norm, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return norm
    if case .struct_type(sd_c, pspan_c) = dm.arenas.types.get(ct).kind:
        var sd_copy = sd_c
        var pspan_copy = pspan_c
        var pv_view = dm.arenas.types.param_slice_view(pspan_copy)
        var pv = List[ParamExprId](capacity=len(pv_view))
        for pi in range(len(pv_view)):
            pv.append(pv_view[pi])
        var np = List[ParamExprId](capacity=len(pv))
        var p_changed = False
        for pi in range(len(pv)):
            var orig_pe = pv[pi]
            var dc_trefs = List[TraitRefId]()
            var pe = orig_pe
            var stripped_upcast = False
            var pe_hops = 0
            while (
                pe_hops < 8
                and pe.is_valid()
                and Int(pe.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                pe_hops += 1
                var pe_nk = dm.arenas.param_exprs.nodes[Int(pe.raw)]
                if case .downcast(dc_in, dc_tr) = pe_nk:
                    dc_trefs.append(dc_tr)
                    pe = dc_in
                elif case .upcast(uc_in, _) = pe_nk:
                    stripped_upcast = True
                    pe = uc_in
                elif case .value(.symbolic_param_expr(sp_in)) = pe_nk:
                    stripped_upcast = True
                    pe = sp_in
                elif case .param_op(opc_u, asp_u, _) = pe_nk:
                    if opc_u == ParamOpCode.rebind and asp_u.count == 1:
                        var ra_u = dm.arenas.param_exprs._snapshot_args(asp_u)
                        if len(ra_u) == 1 and ra_u[0].is_valid():
                            stripped_upcast = True
                            pe = ra_u[0]
                        else:
                            break
                    else:
                        break
                else:
                    break
            var new_pe = pe
            if stripped_upcast:
                p_changed = True
            var te_r = _resolve_type_elem_pe(
                pe,
                solver,
                dm,
                diag,
                use_site,
                depth,
                unwrap_free_type_param=True,
            )
            if te_r[2]:
                if te_r[1]:
                    new_pe = te_r[0]
                    p_changed = True
            elif pe.is_valid() and Int(pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                    case .value(.param_list_val(pl_t, pl_sp)):
                        var pl_t_c = pl_t
                        var pl_elems = dm.arenas.param_exprs._snapshot_args(
                            pl_sp
                        )
                        var pl_new = List[ParamExprId](capacity=len(pl_elems))
                        var pl_changed = False
                        var pl_has_type_elem = False
                        for pli in range(len(pl_elems)):
                            var epe = pl_elems[pli]
                            var er = _resolve_type_elem_pe(
                                epe,
                                solver,
                                dm,
                                diag,
                                use_site,
                                depth,
                                unwrap_free_type_param=False,
                            )
                            var nepe = er[0]
                            if er[2]:
                                pl_has_type_elem = True
                                if er[1]:
                                    pl_changed = True
                            elif epe.is_valid() and Int(epe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[Int(epe.raw)]:
                                    case (
                                        .struct_extract_named(_, _, _)
                                        | .param_op(_, _, _)
                                        | .param_decl_ref(_, _)
                                    ):
                                        var res_epe = resolve_mojo_source_alias_refs_in_pe(
                                            dm, diag, epe
                                        )
                                        if res_epe != epe:
                                            pl_changed = True
                                            var er2 = _resolve_type_elem_pe(
                                                res_epe,
                                                solver,
                                                dm,
                                                diag,
                                                use_site,
                                                depth,
                                                unwrap_free_type_param=False,
                                            )
                                            nepe = er2[0]
                                            if er2[2]:
                                                pl_has_type_elem = True
                                    case _:
                                        pass
                            pl_new.append(nepe)
                        var canon_pl_t = canonical_param_list_val_elem_tid(
                            pl_t_c, pl_has_type_elem, dm
                        )
                        if canon_pl_t != pl_t_c:
                            pl_t_c = canon_pl_t
                            pl_changed = True
                        if pl_changed:
                            new_pe = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.param_list_val(
                                        pl_t_c,
                                        dm.arenas.param_exprs.push_args(
                                            ImmSpan(pl_new)
                                        ),
                                    )
                                )
                            )
                            p_changed = True
                    case .value(_) | .param_index_ref(_, _, _):
                        pass
                    case .param_decl_ref(pdr_d, _):
                        var res_ad = resolve_alias_param_decl_pe_if_needed(
                            dm, diag, pe, pdr_d
                        )
                        if res_ad != pe:
                            new_pe = res_ad
                            p_changed = True
                    case _:
                        var did_extract_fold = False
                        var cur_pe_ev = pe
                        match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                            case (
                                .struct_extract_named(_, _, _)
                                | .param_op(_, _, _)
                                | .apply(_, _, _)
                            ):
                                var res_se = (
                                    resolve_mojo_source_alias_refs_in_pe(
                                        dm, diag, pe
                                    )
                                )
                                if res_se != pe:
                                    cur_pe_ev = res_se
                                    new_pe = res_se
                                    p_changed = True
                                    if res_se.is_valid() and Int(
                                        res_se.raw
                                    ) < len(dm.arenas.param_exprs.nodes):
                                        if case .value(_) = (
                                            dm.arenas.param_exprs.nodes[
                                                Int(res_se.raw)
                                            ]
                                        ):
                                            did_extract_fold = True
                            case _:
                                pass
                        if not did_extract_fold:
                            var pev = _eval_pe_preserving_budget(
                                cur_pe_ev, solver, dm, diag, use_site
                            )
                            if pev.kind == EvalOutcomeKind.folded:
                                match pev.value:
                                    case (
                                        .int_val(_, _)
                                        | .bool_val(_)
                                        | .dtype_val(_)
                                        | .string_val(_)
                                        | .type_val(_)
                                        | .singleton_val(_)
                                        | .struct_val(_, _)
                                        | .origin_val(_)
                                        | .param_list_val(_, _)
                                    ):
                                        new_pe = dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(pev.value)
                                        )
                                        p_changed = True
                                    case _:
                                        pass
            if len(dc_trefs) > 0:
                var wrapped_pe = new_pe
                for dci in range(len(dc_trefs) - 1, -1, -1):
                    wrapped_pe = dm.arenas.param_exprs.intern(
                        ParamExprNode.downcast(wrapped_pe, dc_trefs[dci])
                    )
                if wrapped_pe != orig_pe:
                    p_changed = True
                new_pe = wrapped_pe
            np.append(new_pe)
        var cur_sp = dm.arenas.types.intern_param_slice(
            ImmSpan(np)
        ) if p_changed else pspan_copy
        var packed_sp = normalize_variadic_struct_pspan_for_decl(
            sd_copy, cur_sp, dm
        )
        if packed_sp != pspan_copy:
            return dm.arenas.types.intern(
                TypeKind.struct_type(sd_copy, packed_sp)
            )
    if case .type_projection(base_t, member_d, pe) = dm.arenas.types.get(
        ct
    ).kind:
        var member_copy = member_d
        var pe_copy = pe
        var base_copy = base_t
        if not dm.arenas.decls.is_valid_id(member_copy) and pe_copy.is_valid():
            var bc = pre_align_param(base_copy, dm.arenas.types)
            var is_type_base = not bc.is_valid()
            if bc.is_valid() and Int(bc.raw) < Int(dm.arenas.types.count()):
                if case .type_type() = dm.arenas.types.get(bc).kind:
                    is_type_base = True
            if is_type_base:
                var ev = _eval_pe_preserving_budget(
                    pe_copy, solver, dm, diag, use_site
                )
                if ev.kind == EvalOutcomeKind.folded:
                    match ev.value:
                        case .type_val(tv) | .singleton_val(tv):
                            if tv.is_valid() and tv != norm:
                                return resolve_type_projection_sema(
                                    tv, solver, dm, diag, use_site, depth + 1
                                )
                        case _:
                            pass
                if Int(pe_copy.raw) < len(dm.arenas.param_exprs.nodes):
                    if case .type_param(
                        inner_tv, _
                    ) = dm.arenas.param_exprs.nodes[Int(pe_copy.raw)]:
                        if inner_tv.is_valid() and inner_tv != norm:
                            return resolve_type_projection_sema(
                                inner_tv, solver, dm, diag, use_site, depth + 1
                            )
                    elif case .param_op(
                        ParamOpCode.select, sel_asp0, _
                    ) = dm.arenas.param_exprs.nodes[Int(pe_copy.raw)]:
                        var sel_av0 = dm.arenas.param_exprs._snapshot_args(
                            sel_asp0
                        )
                        if len(sel_av0) == 3:
                            var sel_verd0 = prove_bool_expr(
                                solver.eval_ctx,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                PValue.symbolic_param_expr(sel_av0[0]),
                            )
                            var sel_pick0 = ParamExprId.INVALID
                            if sel_verd0 == TriBool.yes:
                                sel_pick0 = sel_av0[1]
                            elif sel_verd0 == TriBool.no:
                                sel_pick0 = sel_av0[2]
                            if sel_pick0.is_valid() and Int(
                                sel_pick0.raw
                            ) < len(dm.arenas.param_exprs.nodes):
                                var picked_t0 = extract_type_from_pe(
                                    dm, sel_pick0
                                )
                                if picked_t0.is_valid() and picked_t0 != norm:
                                    return resolve_type_projection_sema(
                                        picked_t0,
                                        solver,
                                        dm,
                                        diag,
                                        use_site,
                                        depth + 1,
                                    )
                var wt_pe = resolve_witness_or_apply_type_pe(
                    pe_copy, solver, dm, diag, use_site, depth + 1
                )
                if wt_pe.is_valid() and wt_pe != norm:
                    return wt_pe
        elif dm.arenas.decls.is_valid_id(member_copy):
            var orig_base = base_copy
            if base_copy.is_valid():
                var rb0 = resolve_mojo_source_struct_type_projection(
                    base_copy, dm, diag
                )
                if rb0.is_valid():
                    base_copy = rb0
                var rb1 = resolve_type_projection_sema(
                    base_copy, solver, dm, diag, use_site, depth + 1
                )
                if rb1.is_valid():
                    base_copy = rb1
            var eff_ct = (
                dm.arenas.types.intern(
                    TypeKind.type_projection(base_copy, member_copy, pe_copy)
                ) if base_copy
                != orig_base else ct
            )
            var me_p = dm.arenas.decls.get_entry(member_copy).copy()
            var cand_pdt = TypeId.INVALID
            var cand_from_select = False
            if me_p.kind == DeclKind.param_decl:
                cand_pdt = dm.arenas.types.intern(
                    TypeKind.param_decl_type(member_copy)
                )
            elif (
                me_p.kind == DeclKind.alias_decl
                and dm.arenas.decls.has_signature(member_copy)
            ):
                var msig_t = pre_align_param(
                    dm.arenas.decls.get_signature(member_copy).type_id,
                    dm.arenas.types,
                )
                if msig_t.is_valid() and Int(msig_t.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(msig_t).kind:
                        case (
                            .param_decl_type(_)
                            | .param_index_type(_, _)
                            | .simd_type(_, _)
                            | .pointer_type(_, _, _)
                            | .ref_type(_, _, _)
                            | .pop_array_type(_, _)
                            | .mlir_opaque_type(_)
                        ):
                            cand_pdt = msig_t
                        case .meta_type(mi_p):
                            var mic = pre_align_param(
                                resolve_type_projection_sema(
                                    mi_p, solver, dm, diag, use_site, depth + 1
                                ),
                                dm.arenas.types,
                            )
                            if mic.is_valid() and Int(mic.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(mic).kind:
                                    case (
                                        .param_decl_type(_)
                                        | .param_index_type(_, _)
                                        | .simd_type(_, _)
                                        | .pointer_type(_, _, _)
                                        | .ref_type(_, _, _)
                                        | .pop_array_type(_, _)
                                        | .mlir_opaque_type(_)
                                    ):
                                        cand_pdt = mic
                                    case _:
                                        pass
                        case .type_projection(_, md_p2, _):
                            if dm.arenas.decls.is_valid_id(md_p2) and (
                                dm.arenas.decls.get_entry(md_p2).kind
                                == DeclKind.param_decl
                            ):
                                cand_pdt = dm.arenas.types.intern(
                                    TypeKind.param_decl_type(md_p2)
                                )
                        case _:
                            pass
                if (
                    not cand_pdt.is_valid()
                    and not dm.arenas.decls.has_body(member_copy)
                    and not dm.active_decls.contains(member_copy)
                ):
                    try:
                        _ = dm.materialize_decl_body(
                            diag, member_copy, use_site
                        )
                    except:
                        pass
                if not cand_pdt.is_valid() and dm.arenas.decls.has_body(
                    member_copy
                ):
                    if case .some(body_pv_p) = (
                        dm.arenas.decls.get_body(member_copy).comptime_value
                    ):
                        if case .type_val(btv_p) = body_pv_p:
                            var btc_p = pre_align_param(btv_p, dm.arenas.types)
                            if btc_p.is_valid() and Int(btc_p.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(btc_p).kind:
                                    case (
                                        .param_decl_type(_)
                                        | .param_index_type(_, _)
                                        | .simd_type(_, _)
                                        | .pointer_type(_, _, _)
                                        | .ref_type(_, _, _)
                                        | .pop_array_type(_, _)
                                        | .mlir_opaque_type(_)
                                    ):
                                        cand_pdt = btc_p
                                    case _:
                                        pass
                        elif case .symbolic_param_expr(bspe_p) = body_pv_p:
                            if bspe_p.is_valid() and Int(bspe_p.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .param_op(
                                    ParamOpCode.select, sel_asp, _
                                ) = dm.arenas.param_exprs.nodes[
                                    Int(bspe_p.raw)
                                ]:
                                    var sel_av = (
                                        dm.arenas.param_exprs.args_view(sel_asp)
                                    )
                                    if len(sel_av) == 3:
                                        var sel_cond = sel_av[0]
                                        var sel_t = sel_av[1]
                                        var sel_f = sel_av[2]
                                        if sel_cond.is_valid() and Int(
                                            sel_cond.raw
                                        ) < len(dm.arenas.param_exprs.nodes):
                                            if case .param_index_ref(
                                                0, sc_idx, sc_tid
                                            ) = dm.arenas.param_exprs.nodes[
                                                Int(sel_cond.raw)
                                            ]:
                                                if dm.arenas.decls.is_valid_id(
                                                    me_p.parent_decl
                                                ) and dm.arenas.decls.has_signature(
                                                    me_p.parent_decl
                                                ):
                                                    var pds_sel = dm.arenas.decls.decl_ids_view(
                                                        dm.arenas.decls.get_signature(
                                                            me_p.parent_decl
                                                        ).param_decls
                                                    )
                                                    if Int(sc_idx) < len(
                                                        pds_sel
                                                    ):
                                                        sel_cond = dm.arenas.param_exprs.intern(
                                                            ParamExprNode.param_decl_ref(
                                                                pds_sel[
                                                                    Int(sc_idx)
                                                                ],
                                                                sc_tid,
                                                            )
                                                        )
                                        var sel_verd = prove_bool_expr(
                                            solver.eval_ctx,
                                            dm.arenas.types,
                                            dm.arenas.param_exprs,
                                            dm.arenas.origins,
                                            dm.arenas.traits,
                                            PValue.symbolic_param_expr(
                                                sel_cond
                                            ),
                                        )
                                        var sel_pick = ParamExprId.INVALID
                                        if sel_verd == TriBool.yes:
                                            sel_pick = sel_t
                                        elif sel_verd == TriBool.no:
                                            sel_pick = sel_f
                                        if sel_pick.is_valid() and Int(
                                            sel_pick.raw
                                        ) < len(dm.arenas.param_exprs.nodes):
                                            var sel_pd_p = DeclId.INVALID
                                            match dm.arenas.param_exprs.nodes[
                                                Int(sel_pick.raw)
                                            ]:
                                                case .value(.type_val(stv_p)):
                                                    cand_pdt = stv_p
                                                case .value(
                                                    .singleton_val(stv_p)
                                                ):
                                                    cand_pdt = stv_p
                                                case .type_param(stv_p, _):
                                                    cand_pdt = stv_p
                                                case .param_decl_ref(spd_p, _):
                                                    sel_pd_p = spd_p
                                                case .param_index_ref(
                                                    0, sp_idx_p, _
                                                ):
                                                    if dm.arenas.decls.is_valid_id(
                                                        me_p.parent_decl
                                                    ) and dm.arenas.decls.has_signature(
                                                        me_p.parent_decl
                                                    ):
                                                        var pds_sp = dm.arenas.decls.decl_ids_view(
                                                            dm.arenas.decls.get_signature(
                                                                me_p.parent_decl
                                                            ).param_decls
                                                        )
                                                        if Int(sp_idx_p) < len(
                                                            pds_sp
                                                        ):
                                                            sel_pd_p = pds_sp[
                                                                Int(sp_idx_p)
                                                            ]
                                                case _:
                                                    pass
                                            if dm.arenas.decls.is_valid_id(
                                                sel_pd_p
                                            ):
                                                cand_pdt = dm.arenas.types.intern(
                                                    TypeKind.param_decl_type(
                                                        sel_pd_p
                                                    )
                                                )
                                            if cand_pdt.is_valid():
                                                cand_from_select = True
            if cand_pdt.is_valid():
                var c_sub = subst_mojoc_base_type_params(
                    cand_pdt, base_copy, dm
                )
                var cand_is_mlir_op = False
                var cand_is_own_param = False
                if Int(cand_pdt.raw) < Int(dm.arenas.types.count()):
                    match dm.arenas.types.get(cand_pdt).kind:
                        case (
                            .mlir_opaque_type(_)
                            | .simd_type(_, _)
                            | .pointer_type(_, _, _)
                            | .ref_type(_, _, _)
                            | .pop_array_type(_, _)
                        ):
                            cand_is_mlir_op = True
                        case .param_decl_type(cp_pd):
                            if (
                                dm.arenas.decls.is_valid_id(cp_pd)
                                and dm.arenas.decls.is_valid_id(
                                    me_p.parent_decl
                                )
                                and dm.arenas.decls.get_entry(cp_pd).parent_decl
                                == me_p.parent_decl
                            ):
                                cand_is_own_param = True
                        case _:
                            pass
                if (
                    c_sub.is_valid()
                    and c_sub != norm
                    and (
                        c_sub != cand_pdt
                        or cand_is_mlir_op
                        or cand_from_select
                        or cand_is_own_param
                    )
                ):
                    return resolve_type_projection_sema(
                        c_sub, solver, dm, diag, use_site, depth + 1
                    )
            if (
                me_p.kind == DeclKind.alias_decl
                and me_p.source_kind == DeclOriginSource.mojo_source
            ):
                var ms_sub = resolve_mojo_source_struct_type_projection(
                    eff_ct, dm, diag, depth + 1
                )
                if (
                    ms_sub.is_valid()
                    and ms_sub != eff_ct
                    and ms_sub != ct
                    and ms_sub != norm
                ):
                    return resolve_type_projection_sema(
                        ms_sub, solver, dm, diag, use_site, depth + 1
                    )
            if me_p.kind == DeclKind.alias_decl and base_copy.is_valid():
                var proj_app = unpack_type_proj_app_args(dm, pe_copy)
                var conc_m = _resolve_struct_member_alias_type_sema(
                    base_copy,
                    me_p.name_sym,
                    proj_app,
                    len(proj_app) > 0,
                    solver,
                    dm,
                    diag,
                    use_site,
                    depth + 1,
                )
                if (
                    conc_m.is_valid()
                    and conc_m != eff_ct
                    and conc_m != ct
                    and conc_m != norm
                ):
                    return conc_m
            if eff_ct != ct:
                return eff_ct
    return norm


def _proj_bases_distinct_rigid(
    mut dm: DeclMaterializer,
    solver: SolverContext,
    ab: TypeId,
    eb: TypeId,
) -> Bool:
    """Returns True when `ab` and `eb` are distinct rigid generic type
    parameters (neither trait `Self`) not equated by active `where` assumptions.
    """
    var abc = pre_align_param(ab, dm.arenas.types)
    var ebc = pre_align_param(eb, dm.arenas.types)
    if (
        not abc.is_valid()
        or not ebc.is_valid()
        or abc == ebc
        or Int(abc.raw) >= Int(dm.arenas.types.count())
        or Int(ebc.raw) >= Int(dm.arenas.types.count())
    ):
        return False
    if case .param_decl_type(apd_r) = dm.arenas.types.get(abc).kind:
        var apd_c = apd_r
        if case .param_decl_type(epd_r) = dm.arenas.types.get(ebc).kind:
            var epd_c = epd_r
            var apd = unwrap_import_decl_fast(dm, apd_c)
            var epd = unwrap_import_decl_fast(dm, epd_c)
            if (
                not dm.arenas.decls.is_valid_id(apd)
                or not dm.arenas.decls.is_valid_id(epd)
                or apd == epd
                or dm.arenas.decls.get_entry(apd).kind != DeclKind.param_decl
                or dm.arenas.decls.get_entry(epd).kind != DeclKind.param_decl
            ):
                return False
            var anm = dm.arenas.decls.get_entry(apd).name_sym
            var enm = dm.arenas.decls.get_entry(epd).name_sym
            var anm_s = dm.arenas.interner.resolve_ref(anm)
            var enm_s = dm.arenas.interner.resolve_ref(enm)
            if (
                anm_s == "Self"
                or enm_s == "Self"
                or anm_s == "_Self"
                or enm_s == "_Self"
            ):
                return False
            if solver.eval_ctx.assumptions.has_assumptions():
                var pa = dm.arenas.param_exprs.make_type(abc)
                var pe = dm.arenas.param_exprs.make_type(ebc)
                if solver.eval_ctx.assumptions.are_identical_under_assumptions(
                    pa, pe
                ):
                    return False
                var ra = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(
                        apd, dm.arenas.types.type_type()
                    )
                )
                var re = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(
                        epd, dm.arenas.types.type_type()
                    )
                )
                if solver.eval_ctx.assumptions.are_identical_under_assumptions(
                    ra, re
                ):
                    return False
            return True
    return False


def _types_compat_with_proj_alias(
    at_c: TypeId,
    et_c: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    if not et_c.is_valid() or Int(et_c.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .type_projection(eb_p, emd_p, _) = dm.arenas.types.get(et_c).kind:
        var eb_p_c = eb_p
        var emd_p_c = emd_p
        if (
            at_c.is_valid()
            and Int(at_c.raw) < Int(dm.arenas.types.count())
            and dm.arenas.decls.is_valid_id(emd_p_c)
        ):
            if case .type_projection(
                ab_a_eq, emd_a_eq, _
            ) = dm.arenas.types.get(at_c).kind:
                var ab_a_eq_c = ab_a_eq
                var emd_a_eq_c = emd_a_eq
                if _proj_bases_distinct_rigid(dm, solver, ab_a_eq_c, eb_p_c):
                    return False
                if emd_a_eq_c == emd_p_c:
                    return True
        if (
            dm.arenas.decls.is_valid_id(emd_p_c)
            and dm.arenas.decls.get_entry(emd_p_c).kind == DeclKind.alias_decl
            and dm.arenas.decls.has_signature(emd_p_c)
        ):
            var em_sig = pre_align_param(
                dm.arenas.decls.get_signature(emd_p_c).type_id, dm.arenas.types
            )
            if em_sig.is_valid() and Int(em_sig.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .meta_type(em_in) = dm.arenas.types.get(em_sig).kind:
                    em_sig = em_in
            var em_sub = resolve_type_projection_sema(
                subst_mojoc_base_type_params(em_sig, eb_p_c, dm),
                solver,
                dm,
                diag,
                span,
            )
            if solver.unify(dm, at_c, em_sub):
                return True
            if at_c.is_valid() and Int(at_c.raw) < Int(dm.arenas.types.count()):
                var em_sub_c = pre_align_param(em_sub, dm.arenas.types)
                if case .type_projection(ab_a2, emd_a, _) = dm.arenas.types.get(
                    at_c
                ).kind:
                    var ab_a2_c = ab_a2
                    var emd_a_c = emd_a
                    if _proj_bases_distinct_rigid(dm, solver, ab_a2_c, eb_p_c):
                        return False
                    if (
                        dm.arenas.decls.is_valid_id(emd_a_c)
                        and em_sub_c == dm.arenas.types.type_type()
                    ):
                        var emd_a_sym = dm.arenas.decls.get_entry(
                            emd_a_c
                        ).name_sym
                        var emd_p_sym = dm.arenas.decls.get_entry(
                            emd_p_c
                        ).name_sym
                        if emd_a_sym == emd_p_sym:
                            return True
                    if em_sub_c.is_valid() and Int(em_sub_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .type_projection(_, emd_b, _) = (
                            dm.arenas.types.get(em_sub_c).kind
                        ):
                            if dm.arenas.decls.is_valid_id(emd_a_c) and (
                                emd_a_c == emd_b
                            ):
                                return True
    return False


def extract_heterogeneous_pack_elem_types(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    tid: TypeId,
    use_site: FileSpan,
) -> Optional[List[TypeId]]:
    """Extracts concrete element `TypeId`s `[T_0, T_1, ...]` from a heterogeneous
    variadic pack type (`*args: *IntPair`, `TypeList[...].values`, `VariadicPack`,
    `ref_pack`, or `type_projection(..., param_list_val)`)."""
    if not tid.is_valid():
        return None
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    var pack_pe = ParamExprId.INVALID
    var ct_kind = dm.arenas.types.get(ct).kind
    match ct_kind:
        case .type_projection(_, md, pe):
            var md_c = md
            var pe_c = pe
            if pe_c.is_valid():
                pack_pe = pe_c
            elif dm.arenas.decls.is_valid_id(md_c):
                var umd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, md_c, use_site
                )
                if dm.arenas.decls.is_valid_id(umd):
                    if not dm.arenas.decls.has_body(
                        umd
                    ) and not dm.active_decls.contains(umd):
                        try:
                            _ = dm.materialize_decl_body(diag, umd, use_site)
                        except:
                            pass
                    if dm.arenas.decls.has_body(umd):
                        if case .some(cv) = dm.arenas.decls.get_body(
                            umd
                        ).comptime_value:
                            pack_pe = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(cv)
                            )
        case .ref_pack(pe, _, _):
            pack_pe = pe
        case .struct_type(sd_raw, psp):
            var sd_raw_c = sd_raw
            var psp_c = psp
            var sd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, sd_raw_c, use_site
            )
            var sd_k = dm.arenas.std_symbols.kind_of_decl(sd)
            if (
                sd_k == StdSymbolKind.type_list
                or sd_k == StdSymbolKind.variadic_pack
            ):
                var pv = dm.arenas.types.param_slice_view(psp_c)
                for pi in range(len(pv) - 1, -1, -1):
                    var p_i = unwrap_upcast_downcast_pe(dm, pv[pi])
                    if p_i.is_valid() and Int(p_i.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.param_list_val(_, _)) = (
                            dm.arenas.param_exprs.nodes[Int(p_i.raw)]
                        ):
                            pack_pe = p_i
                            break
        case _:
            return None
    if not pack_pe.is_valid():
        return None
    var cur_pe = unwrap_upcast_downcast_pe(dm, pack_pe)
    if cur_pe.is_valid() and Int(cur_pe.raw) < len(dm.arenas.param_exprs.nodes):
        if case .param_decl_ref(pd_p, _) = dm.arenas.param_exprs.nodes[
            Int(cur_pe.raw)
        ]:
            var upd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, pd_p, use_site
            )
            if (
                dm.arenas.decls.is_valid_id(upd)
                and dm.arenas.decls.get_entry(upd).kind == DeclKind.alias_decl
            ):
                if not dm.arenas.decls.has_body(
                    upd
                ) and not dm.active_decls.contains(upd):
                    try:
                        _ = dm.materialize_decl_body(diag, upd, use_site)
                    except:
                        pass
                if dm.arenas.decls.has_body(upd):
                    if case .some(cv) = dm.arenas.decls.get_body(
                        upd
                    ).comptime_value:
                        cur_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.value(cv)
                        )
    var ev_pv: Optional[PValue] = None
    if cur_pe.is_valid() and Int(cur_pe.raw) < len(dm.arenas.param_exprs.nodes):
        if case .value(pv0) = dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]:
            ev_pv = pv0
    if not ev_pv:
        var pev = _eval_pe_preserving_budget(cur_pe, solver, dm, diag, use_site)
        if pev.kind == EvalOutcomeKind.folded:
            ev_pv = pev.value
    if not ev_pv:
        return None
    if case .param_list_val(_, elem_sp) = ev_pv.value():
        var elems = dm.arenas.param_exprs._snapshot_args(elem_sp)
        var out = List[TypeId](capacity=len(elems))
        for ei in range(len(elems)):
            var ep = unwrap_upcast_downcast_pe(dm, elems[ei])
            var etid = extract_type_from_pe(dm, ep)
            if not etid.is_valid():
                var eev = _eval_pe_preserving_budget(
                    ep, solver, dm, diag, use_site
                )
                if eev.kind == EvalOutcomeKind.folded:
                    match eev.value:
                        case .type_val(tv) | .singleton_val(tv):
                            etid = tv
                        case _:
                            pass
            if not etid.is_valid():
                return None
            out.append(
                resolve_type_projection_sema(etid, solver, dm, diag, use_site)
            )
        return Optional[List[TypeId]](out^)
    return None


def _try_bind_heterogeneous_fn_variadic_pack(
    a_args: List[FnParamSpec],
    e_args: List[FnParamSpec],
    mut slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    unshift_e_types: Bool = False,
) -> Bool:
    """Matches trailing positional `a_args[nv:]` against a heterogeneous
    variadic pack (`*args: *PyArgs` / `VariadicPack[...]`) at the tail of
    `e_args`, binding any referenced `TypeList` / `param_list` slot in `slots`.
    """
    if len(e_args) == 0:
        return False
    var nv = len(e_args) - 1
    var is_het_pack = e_args[nv].passing == PassingKind.variadic_types
    var vp_raw = unshift_fn_type_inner_type(
        e_args[nv].type_id, dm, diag, use_site
    ) if unshift_e_types else e_args[nv].type_id
    var vp_tid = pre_align_param(vp_raw, dm.arenas.types)
    if (
        not is_het_pack
        and vp_tid.is_valid()
        and Int(vp_tid.raw) < Int(dm.arenas.types.count())
    ):
        match dm.arenas.types.get(vp_tid).kind:
            case .ref_pack(_, _, _):
                is_het_pack = True
            case .struct_type(vsd_r, _):
                var vsdu = unwrap_import_decl_fast(dm, vsd_r)
                if dm.arenas.std_symbols.is_kind(
                    vsdu, StdSymbolKind.variadic_pack
                ):
                    is_het_pack = True
            case _:
                pass
    if not is_het_pack or len(a_args) < nv:
        return False
    for j in range(nv, len(a_args)):
        if not _is_pos_passing_m5(a_args[j].passing):
            return False
    var pack_slot_idx = -1
    var work_pes = List[ParamExprId]()
    if vp_tid.is_valid() and Int(vp_tid.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(vp_tid).kind:
            case .ref_pack(rpe, _, _):
                work_pes.append(rpe)
            case .struct_type(_, vp_pspan):
                var vp_v = dm.arenas.types.param_slice_view(vp_pspan)
                for vi in range(len(vp_v)):
                    work_pes.append(vp_v[vi])
            case _:
                pass
    var wi = 0
    while wi < len(work_pes) and wi < 32 and pack_slot_idx < 0:
        var cpe = unwrap_upcast_downcast_pe(dm, work_pes[wi])
        wi += 1
        if not cpe.is_valid() or Int(cpe.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            continue
        var cidx = _find_slot_idx_from_pe(cpe, slots, slot_by_decl, dm)
        if cidx >= 0 and cidx < len(slots):
            var st_c = pre_align_param(
                slots[cidx].spec.base.type_id, dm.arenas.types
            )
            var is_pl_slot = False
            if st_c.is_valid() and Int(st_c.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(st_c).kind:
                    case .param_list_type(_):
                        is_pl_slot = True
                    case .struct_type(sl_sd_r, _):
                        var sl_sdu = unwrap_import_decl_fast(dm, sl_sd_r)
                        if dm.arenas.std_symbols.is_kind(
                            sl_sdu, StdSymbolKind.type_list
                        ):
                            is_pl_slot = True
                    case _:
                        pass
            if is_pl_slot:
                pack_slot_idx = cidx
        if pack_slot_idx < 0:
            match dm.arenas.param_exprs.nodes[Int(cpe.raw)]:
                case .struct_extract(sfb, _, _) | .struct_extract_named(
                    sfb, _, _
                ):
                    work_pes.append(sfb)
                case .unpacked(ub):
                    work_pes.append(ub)
                case .value(.symbolic_param_expr(ispe)):
                    work_pes.append(ispe)
                case .apply(_, asp, _):
                    var av_p = dm.arenas.param_exprs._snapshot_args(asp)
                    for ai in range(len(av_p)):
                        work_pes.append(av_p[ai])
                case _:
                    pass
    if (
        pack_slot_idx >= 0
        and slots[pack_slot_idx].state == ParamSlotState.unbound
    ):
        var tail_pes = List[ParamExprId](capacity=len(a_args) - nv)
        for j in range(nv, len(a_args)):
            var aj_t = pre_align_param(a_args[j].type_id, dm.arenas.types)
            if aj_t.is_valid() and Int(aj_t.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(aj_in, _, _) = dm.arenas.types.get(aj_t).kind:
                    aj_t = pre_align_param(aj_in, dm.arenas.types)
            tail_pes.append(dm.arenas.param_exprs.make_type(aj_t))
        var pl_span = dm.arenas.param_exprs.push_args(ImmSpan(tail_pes))
        var pl_pv = PValue.param_list_val(dm.arenas.types.type_type(), pl_span)
        var sl_t = pre_align_param(
            slots[pack_slot_idx].spec.base.type_id, dm.arenas.types
        )
        var bind_pv = pl_pv
        if sl_t.is_valid() and Int(sl_t.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(tl_sd_r, tl_psp) = dm.arenas.types.get(
                sl_t
            ).kind:
                var tl_sd_c = tl_sd_r
                var tl_psp_c = tl_psp
                var tl_sdu = unwrap_import_decl_fast(dm, tl_sd_c)
                if dm.arenas.std_symbols.is_kind(
                    tl_sdu, StdSymbolKind.type_list
                ):
                    var tl_pv = dm.arenas.types.param_slice_view(tl_psp_c)
                    var new_tl_pes = List[ParamExprId]()
                    var pl_pe = dm.arenas.param_exprs.intern(
                        ParamExprNode.value(pl_pv)
                    )
                    if len(tl_pv) >= 1:
                        new_tl_pes.append(tl_pv[0])
                    new_tl_pes.append(pl_pe)
                    var new_tl_pspan = dm.arenas.types.intern_param_slice(
                        ImmSpan(new_tl_pes)
                    )
                    var new_tl_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(tl_sd_c, new_tl_pspan)
                    )
                    bind_pv = PValue.struct_val(new_tl_tid, SliceSpan.EMPTY)
        slots[pack_slot_idx].value = bind_pv
        slots[pack_slot_idx].state = ParamSlotState.bound_inferred
    _ = solver
    _ = diag
    _ = use_site
    return True


def _expand_heterogeneous_fn_param_specs(
    specs: List[FnParamSpec],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    use_site: FileSpan,
) -> Tuple[List[FnParamSpec], Bool]:
    var expanded = False
    var out = List[FnParamSpec](capacity=len(specs))
    for i in range(len(specs)):
        if specs[i].passing == PassingKind.variadic_types:
            if case .some(elems) = extract_heterogeneous_pack_elem_types(
                dm, diag, solver, specs[i].type_id, use_site
            ):
                expanded = True
                for ei in range(len(elems)):
                    out.append(
                        FnParamSpec(
                            specs[i].name_sym,
                            elems[ei],
                            specs[i].convention,
                            PassingKind.pos_or_kw,
                            False,
                            ParamExprId.INVALID,
                        )
                    )
                continue
        out.append(specs[i])
    return (out^, expanded)


def _extract_fn_sig_eff_args_for_compat(
    a_args_span: SliceSpan,
    e_args_span: SliceSpan,
    allow_widen: Bool,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Tuple[Bool, List[TypeId], List[TypeId], TypeId, TypeId]:
    var a_args_raw = _snapshot_fn_params(dm.arenas.types, a_args_span)
    var e_args_raw = _snapshot_fn_params(dm.arenas.types, e_args_span)
    var a_args = _expand_heterogeneous_fn_param_specs(
        a_args_raw, dm, diag, solver, span
    )[0].copy()
    var e_args = _expand_heterogeneous_fn_param_specs(
        e_args_raw, dm, diag, solver, span
    )[0].copy()
    var a_eff = List[TypeId]()
    var e_eff = List[TypeId]()
    var a_convs = List[ArgConvention]()
    var e_convs = List[ArgConvention]()
    var a_pass = List[PassingKind]()
    var e_pass = List[PassingKind]()
    var a_names = List[UInt32]()
    var e_names = List[UInt32]()
    var a_out_ret = TypeId.INVALID
    var e_out_ret = TypeId.INVALID
    var err_s = dm.arenas.interner.intern("__error__")
    var res_s = dm.arenas.interner.intern("__result__")
    for i in range(len(a_args)):
        if a_args[i].name_sym == err_s or a_args[i].name_sym == res_s:
            continue
        if a_args[i].convention == ArgConvention.out:
            if not a_out_ret.is_valid():
                a_out_ret = resolve_type_projection_sema(
                    a_args[i].type_id, solver, dm, diag, span
                )
            continue
        var at_i = resolve_type_projection_sema(
            a_args[i].type_id, solver, dm, diag, span
        )
        if a_args[i].convention != ArgConvention.ref_arg:
            var at_c = pre_align_param(at_i, dm.arenas.types)
            if at_c.is_valid() and Int(at_c.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(a_in, _, _) = dm.arenas.types.get(at_c).kind:
                    at_i = a_in
        a_eff.append(at_i)
        a_convs.append(a_args[i].convention)
        a_pass.append(a_args[i].passing)
        a_names.append(a_args[i].name_sym)
    for i in range(len(e_args)):
        if e_args[i].name_sym == err_s or e_args[i].name_sym == res_s:
            continue
        if e_args[i].convention == ArgConvention.out:
            if not e_out_ret.is_valid():
                e_out_ret = resolve_type_projection_sema(
                    e_args[i].type_id, solver, dm, diag, span
                )
            continue
        var et_i = resolve_type_projection_sema(
            e_args[i].type_id, solver, dm, diag, span
        )
        if e_args[i].convention != ArgConvention.ref_arg:
            var et_c = pre_align_param(et_i, dm.arenas.types)
            if et_c.is_valid() and Int(et_c.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(e_in, _, _) = dm.arenas.types.get(et_c).kind:
                    et_i = e_in
        e_eff.append(et_i)
        e_convs.append(e_args[i].convention)
        e_pass.append(e_args[i].passing)
        e_names.append(e_args[i].name_sym)
    _expand_variadic_fn_args_pair(
        dm,
        a_eff,
        a_convs,
        a_pass,
        a_names,
        e_eff,
        e_convs,
        e_pass,
        e_names,
    )
    if len(a_eff) != len(e_eff):
        return (
            False,
            List[TypeId](),
            List[TypeId](),
            TypeId.INVALID,
            TypeId.INVALID,
        )
    for i in range(len(a_eff)):
        var a_kw = a_pass[i] == PassingKind.kw_only
        var e_kw = e_pass[i] == PassingKind.kw_only
        if a_kw != e_kw:
            return (
                False,
                List[TypeId](),
                List[TypeId](),
                TypeId.INVALID,
                TypeId.INVALID,
            )
        if (
            a_kw
            and e_kw
            and a_names[i] != 0
            and e_names[i] != 0
            and a_names[i] != e_names[i]
        ):
            return (
                False,
                List[TypeId](),
                List[TypeId](),
                TypeId.INVALID,
                TypeId.INVALID,
            )
    if not _fn_convs_compatible_for_struct_compat(
        dm, a_eff, e_eff, a_convs, e_convs, allow_widen
    ):
        return (
            False,
            List[TypeId](),
            List[TypeId](),
            TypeId.INVALID,
            TypeId.INVALID,
        )
    return (True, a_eff^, e_eff^, a_out_ret, e_out_ret)


def _align_concrete_types_iter(
    a_root: TypeId,
    e_root: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    root_allow_conv_widen: Bool,
    root_invariant: Bool,
    root_is_fn: Bool,
    root_from_align_struct: Bool = False,
) -> UnifyOutcome:
    """Iterative O(|V|) DAG-memoized concrete structural type & `fn_type`
    alignment with O(1) C-stack depth and zero recursion-depth cutoff."""
    var t_work: List[Tuple[TypeId, TypeId, Bool, Bool, Bool]] = [
        (a_root, e_root, root_allow_conv_widen, root_invariant, True)
    ]
    var pe_work = List[Tuple[ParamExprId, ParamExprId, UInt8]]()
    var seen_t = Set[UInt64]()
    var seen_pe = Set[UInt64]()
    var empty_slots = List[ParamInfSlot]()

    while len(t_work) > 0 or len(pe_work) > 0:
        if len(t_work) > 0:
            var item = t_work.pop()
            var ac = pre_align_param(item[0], dm.arenas.types)
            var ec = pre_align_param(item[1], dm.arenas.types)
            var cur_widen = item[2]
            var cur_inv = item[3]
            var is_root = item[4]
            if (
                not ac.is_valid()
                or not ec.is_valid()
                or Int(ac.raw) >= Int(dm.arenas.types.count())
                or Int(ec.raw) >= Int(dm.arenas.types.count())
            ):
                return UnifyOutcome.failed()
            if dm.arenas.types.is_error_type(ac):
                if case .error_type(d) = dm.arenas.types.get(ac).kind:
                    return UnifyOutcome.poisoned(d)
            if dm.arenas.types.is_error_type(ec):
                if case .error_type(d) = dm.arenas.types.get(ec).kind:
                    return UnifyOutcome.poisoned(d)
            if case .type_projection(_, _, _) = dm.arenas.types.get(ac).kind:
                ac = pre_align_param(
                    resolve_type_projection_sema(ac, solver, dm, diag, span),
                    dm.arenas.types,
                )
            if case .type_projection(_, _, _) = dm.arenas.types.get(ec).kind:
                ec = pre_align_param(
                    resolve_type_projection_sema(ec, solver, dm, diag, span),
                    dm.arenas.types,
                )
            if (
                not ac.is_valid()
                or not ec.is_valid()
                or Int(ac.raw) >= Int(dm.arenas.types.count())
                or Int(ec.raw) >= Int(dm.arenas.types.count())
            ):
                return UnifyOutcome.failed()
            if dm.arenas.types.is_error_type(ac):
                if case .error_type(d) = dm.arenas.types.get(ac).kind:
                    return UnifyOutcome.poisoned(d)
            if dm.arenas.types.is_error_type(ec):
                if case .error_type(d) = dm.arenas.types.get(ec).kind:
                    return UnifyOutcome.poisoned(d)
            if ac == ec:
                if is_root and root_is_fn:
                    if not Bool(
                        _unpack_fn_or_generator_sig(dm.arenas.types, ac)
                    ):
                        return UnifyOutcome.failed()
                continue
            if cur_inv:
                var tk = (UInt64(ac.raw) << 32) | UInt64(ec.raw)
                if tk in seen_t:
                    continue
                seen_t.add(tk)
            if solver.eval_ctx.assumptions.has_assumptions():
                var pa_a = dm.arenas.param_exprs.make_type(ac)
                var pb_a = dm.arenas.param_exprs.make_type(ec)
                if solver.eval_ctx.assumptions.are_identical_under_assumptions(
                    pa_a, pb_a
                ):
                    continue
            if _types_compat_with_proj_alias(ac, ec, solver, dm, diag, span):
                continue

            var a_fn_opt = _unpack_fn_or_generator_sig(dm.arenas.types, ac)
            var e_fn_opt = _unpack_fn_or_generator_sig(dm.arenas.types, ec)
            if is_root and root_is_fn and (not a_fn_opt or not e_fn_opt):
                return UnifyOutcome.failed()
            if a_fn_opt and e_fn_opt:
                if (
                    not cur_inv
                    and cur_widen
                    and can_zero_cost_convert_fn_types(ac, ec, solver, dm, diag)
                ):
                    continue
                var at = a_fn_opt.value()
                var et = e_fn_opt.value()
                var meta_chk = _fn_meta_compat_for_struct_compat(
                    ac, ec, at[3], et[3], cur_inv, solver, dm, diag
                )
                if not meta_chk[0]:
                    return UnifyOutcome.failed()
                var a_meta_iter = _fn_metadata_or_default(
                    dm.arenas.types, at[3]
                )
                var e_meta_iter = _fn_metadata_or_default(
                    dm.arenas.types, et[3]
                )
                var a_args_iter = _snapshot_fn_params(dm.arenas.types, at[1])
                var e_args_iter = _snapshot_fn_params(dm.arenas.types, et[1])
                if not are_fn_access_contracts_compatible(
                    a_args_iter,
                    a_meta_iter,
                    e_args_iter,
                    e_meta_iter,
                    cur_inv,
                    dm.arenas.types,
                    dm.arenas.origins,
                ):
                    return UnifyOutcome.failed()
                if (
                    meta_chk[1].is_valid()
                    and meta_chk[2].is_valid()
                    and meta_chk[1] != meta_chk[2]
                ):
                    t_work.append(
                        (meta_chk[1], meta_chk[2], False, True, False)
                    )
                var eff = _extract_fn_sig_eff_args_for_compat(
                    at[1],
                    et[1],
                    cur_widen and not cur_inv,
                    solver,
                    dm,
                    diag,
                    span,
                )
                if not eff[0]:
                    return UnifyOutcome.failed()
                for i in range(len(eff[1])):
                    var at_c = pre_align_param(eff[1][i], dm.arenas.types)
                    var et_c = pre_align_param(eff[2][i], dm.arenas.types)
                    if at_c.is_valid() and Int(at_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(ai_in, _, _) = dm.arenas.types.get(
                            at_c
                        ).kind:
                            at_c = pre_align_param(ai_in, dm.arenas.types)
                    if et_c.is_valid() and Int(et_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(ei_in, _, _) = dm.arenas.types.get(
                            et_c
                        ).kind:
                            et_c = pre_align_param(ei_in, dm.arenas.types)
                    if at_c != et_c:
                        var contra_tr_ok = False
                        if (
                            cur_widen
                            and not cur_inv
                            and at_c.is_valid()
                            and Int(at_c.raw) < Int(dm.arenas.types.count())
                        ):
                            if case .trait_type(_) = dm.arenas.types.get(
                                at_c
                            ).kind:
                                if (
                                    check_trait_conformance_sema(
                                        dm,
                                        diag,
                                        solver.eval_ctx,
                                        et_c,
                                        at_c,
                                        span,
                                    ).verdict
                                    == TriBool.yes
                                ):
                                    contra_tr_ok = True
                        if not contra_tr_ok:
                            t_work.append((at_c, et_c, False, True, False))
                var a_ret = resolve_type_projection_sema(
                    at[2], solver, dm, diag, span
                )
                if eff[3].is_valid() and (
                    not a_ret.is_valid()
                    or is_std_none_or_none_struct_type(dm, a_ret)
                ):
                    a_ret = eff[3]
                var e_ret = resolve_type_projection_sema(
                    et[2], solver, dm, diag, span
                )
                if eff[4].is_valid() and (
                    not e_ret.is_valid()
                    or is_std_none_or_none_struct_type(dm, e_ret)
                ):
                    e_ret = eff[4]
                if a_ret != e_ret:
                    if not (
                        is_std_none_or_none_struct_type(dm, a_ret)
                        and is_std_none_or_none_struct_type(dm, e_ret)
                    ):
                        t_work.append((a_ret, e_ret, False, True, False))
                continue

            var ac_u = unwrap_struct_generator_type(dm, ac)
            var ec_u = unwrap_struct_generator_type(dm, ec)
            if is_root and root_from_align_struct:
                if ac_u.is_valid() and Int(ac_u.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(ac_in, _, _) = dm.arenas.types.get(
                        ac_u
                    ).kind:
                        ac_u = unwrap_struct_generator_type(dm, ac_in)
                if ec_u.is_valid() and Int(ec_u.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(ec_in, _, _) = dm.arenas.types.get(
                        ec_u
                    ).kind:
                        ec_u = unwrap_struct_generator_type(dm, ec_in)
            var a_sc = canonicalize_simd_type_for_unify(dm, ac_u)
            var e_sc = canonicalize_simd_type_for_unify(dm, ec_u)
            if (a_sc != ac_u or e_sc != ec_u) and (
                a_sc.is_valid()
                and e_sc.is_valid()
                and Int(a_sc.raw) < Int(dm.arenas.types.count())
                and Int(e_sc.raw) < Int(dm.arenas.types.count())
            ):
                if case .simd_type(_, _) = dm.arenas.types.get(a_sc).kind:
                    if case .simd_type(_, _) = dm.arenas.types.get(e_sc).kind:
                        ac_u = a_sc
                        ec_u = e_sc
            if (
                not ac_u.is_valid()
                or not ec_u.is_valid()
                or Int(ac_u.raw) >= Int(dm.arenas.types.count())
                or Int(ec_u.raw) >= Int(dm.arenas.types.count())
            ):
                return UnifyOutcome.failed()
            if ac_u == ec_u:
                continue
            if is_std_none_or_none_struct_type(
                dm, ac_u
            ) and is_std_none_or_none_struct_type(dm, ec_u):
                continue

            if is_parametric_tuple_type(dm, ac_u) and (
                is_parametric_tuple_type(dm, ec_u)
                or Bool(is_tuple_struct_type(dm, ec_u))
            ):
                continue
            if case .some(a_tels) = is_tuple_struct_type(dm, ac_u):
                if case .some(e_tels) = is_tuple_struct_type(dm, ec_u):
                    if len(a_tels) != len(e_tels):
                        return UnifyOutcome.failed()
                    for ti in range(len(a_tels)):
                        var at_r = a_tels[ti]
                        var bt_r = e_tels[ti]
                        if (
                            not at_r.is_valid()
                            or not bt_r.is_valid()
                            or at_r == dm.arenas.types.type_type()
                            or bt_r == dm.arenas.types.type_type()
                        ):
                            continue
                        if at_r != bt_r:
                            t_work.append((at_r, bt_r, False, True, False))
                    continue
                if is_parametric_tuple_type(dm, ec_u):
                    continue
                return UnifyOutcome.failed()
            if Bool(is_tuple_struct_type(dm, ec_u)):
                return UnifyOutcome.failed()

            var ak_u = dm.arenas.types.get(ac_u).kind
            var ek_u = dm.arenas.types.get(ec_u).kind
            match (ak_u, ek_u):
                case (.struct_type(sd_a, psp_a), .struct_type(sd_e, psp_e)):
                    if not _align_concrete_struct_params_step(
                        ac_u,
                        ec_u,
                        sd_a,
                        psp_a,
                        sd_e,
                        psp_e,
                        is_root,
                        cur_inv,
                        empty_slots,
                        pe_work,
                        solver,
                        dm,
                    ):
                        return UnifyOutcome.failed()
                case (.simd_type(da, sa), .simd_type(de, se)):
                    pe_work.append((da, de, UInt8(0)))
                    pe_work.append((sa, se, UInt8(0)))
                case (
                    .pointer_type(ia, aa, na),
                    .pointer_type(ie, ae, ne),
                ):
                    if aa != ae or na != ne:
                        return UnifyOutcome.failed()
                    t_work.append((ia, ie, False, True, False))
                case (.ref_type(ia, oa, aa), .ref_type(ie, oe, ae)):
                    if aa != ae:
                        return UnifyOutcome.failed()
                    var oa_m = dm.arenas.origins.mutability_of(oa)
                    var oe_m = dm.arenas.origins.mutability_of(oe)
                    if (
                        oe_m == OriginMutability.mut()
                        and oa_m == OriginMutability.imm()
                    ):
                        return UnifyOutcome.failed()
                    if not (
                        dm.arenas.origins.covers_readonly(oe, oa)
                        or unify_origins(
                            solver.eval_ctx,
                            dm.arenas.origins,
                            dm.arenas.param_exprs,
                            oe,
                            oa,
                        )
                        == TriBool.yes
                        or classify_unsafe_ref_origin_conv(
                            dm.arenas.origins, oa, oe
                        )
                        != 0
                    ):
                        return UnifyOutcome.failed()
                    t_work.append((ia, ie, False, True, False))
                case (.meta_type(ia), .meta_type(ie)) | (
                    .param_list_type(ia),
                    .param_list_type(ie),
                ):
                    t_work.append((ia, ie, False, True, False))
                case (.pop_array_type(sa, ea), .pop_array_type(se, ee)):
                    pe_work.append((sa, se, UInt8(0)))
                    t_work.append((ea, ee, False, True, False))
                case _:
                    if not is_root:
                        var au = _unwrap_mlir_type_or_none(dm, ac_u)
                        var eu = _unwrap_mlir_type_or_none(dm, ec_u)
                        if (
                            (au[0] != ac_u or eu[0] != ec_u)
                            and solver.unify(dm, au[0], eu[0])
                        ) or (au[1] and eu[1]):
                            continue
                    if solver.unify(dm, ac_u, ec_u):
                        continue
                    return UnifyOutcome.failed()
        else:
            var pe_o = _align_concrete_pe_step(
                pe_work.pop(), t_work, pe_work, seen_pe, solver, dm, diag
            )
            if case .unified() = pe_o:
                continue
            return pe_o
    return UnifyOutcome.unified()


def _fn_types_structurally_compatible_with_matcher[
    C: ParamImplicitConvertHook
](
    a_tid: TypeId,
    e_tid: TypeId,
    mut slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    mut matcher: ParamMatcher,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    depth: Int,
    allow_conv_widen: Bool = True,
    invariant: Bool = False,
) -> Bool:
    if depth == 0:
        _ = matcher._sync_memo_epoch(slots, reset=True)
    var use_iter = len(slots) == 0 or (
        depth >= 48
        and not _type_has_any_slot_ref(dm, e_tid, slots, slot_by_decl)
    )
    if not use_iter and depth > 64:
        return False
    var ac0 = pre_align_param(a_tid, dm.arenas.types)
    var ec0 = pre_align_param(e_tid, dm.arenas.types)
    var mode = UInt8(2) if invariant else (
        UInt8(0) if allow_conv_widen else UInt8(1)
    )
    var known_bit = UInt8(1) << (mode * UInt8(2))
    var val_bit = UInt8(2) << (mode * UInt8(2))
    var use_m = ac0.is_valid() and ec0.is_valid()
    var bc0 = matcher._sync_memo_epoch(slots) if use_m else -1
    var fk = (UInt64(ac0.raw) << 32) | UInt64(ec0.raw)
    if use_m:
        if case .some(bits) = matcher._fn_compat_memo.find(fk):
            if (bits & known_bit) != 0:
                return (bits & val_bit) != 0
    var ok: Bool
    if use_iter:
        var it_o = _align_concrete_types_iter(
            a_tid,
            e_tid,
            solver,
            dm,
            diag,
            span,
            root_allow_conv_widen=allow_conv_widen and not invariant,
            root_invariant=invariant,
            root_is_fn=True,
            root_from_align_struct=False,
        )
        if case .unified() = it_o:
            ok = True
        else:
            ok = False
    else:
        ok = _fn_types_structurally_compatible_impl[C](
            a_tid,
            e_tid,
            slots,
            slot_by_decl,
            matcher,
            hook,
            solver,
            dm,
            diag,
            span,
            depth,
            allow_conv_widen=allow_conv_widen and not invariant,
            invariant=invariant,
        )
    if use_m and matcher._sync_memo_epoch(slots) == bc0:
        var prev = matcher._fn_compat_memo.get(fk, UInt8(0))
        matcher._fn_compat_memo[fk] = (
            (prev & ~val_bit) | known_bit | (val_bit if ok else UInt8(0))
        )
    return ok


def _fn_types_structurally_compatible_impl[
    C: ParamImplicitConvertHook
](
    a_tid: TypeId,
    e_tid: TypeId,
    mut slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    mut matcher: ParamMatcher,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    depth: Int,
    allow_conv_widen: Bool,
    invariant: Bool,
) -> Bool:
    if (
        not invariant
        and allow_conv_widen
        and can_zero_cost_convert_fn_types(a_tid, e_tid, solver, dm, diag)
    ):
        return True
    var a_opt = _unpack_fn_or_generator_sig(dm.arenas.types, a_tid)
    var e_opt = _unpack_fn_or_generator_sig(dm.arenas.types, e_tid)
    if not a_opt or not e_opt:
        return False
    var at = a_opt.value()
    var et = e_opt.value()
    var meta_chk = _fn_meta_compat_for_struct_compat(
        a_tid, e_tid, at[3], et[3], invariant, solver, dm, diag
    )
    if not meta_chk[0]:
        return False
    var a_meta_sc = _fn_metadata_or_default(dm.arenas.types, at[3])
    var e_meta_sc = _fn_metadata_or_default(dm.arenas.types, et[3])
    var is_partial_sc = is_partial_lambda_fn_sig(
        dm.arenas.types, at[0], at[1], at[2], a_meta_sc
    )
    var a_args_sc = _snapshot_fn_params(dm.arenas.types, at[1])
    var e_args_sc = _snapshot_fn_params(dm.arenas.types, et[1])
    if not is_partial_sc and not are_fn_access_contracts_compatible(
        a_args_sc,
        a_meta_sc,
        e_args_sc,
        e_meta_sc,
        invariant,
        dm.arenas.types,
        dm.arenas.origins,
    ):
        return False
    if meta_chk[1].is_valid() and meta_chk[2].is_valid():
        var m_err_e = unshift_fn_type_inner_type(
            meta_chk[2], dm, diag, span
        ) if (len(slots) > 0 and et[0].is_empty()) else meta_chk[2]
        var err_matched = solver.unify(dm, meta_chk[1], m_err_e)
        if not err_matched and len(slots) > 0:
            var m_err = matcher._match_types_rec[C](
                meta_chk[1],
                m_err_e,
                slots,
                slot_by_decl,
                hook,
                solver,
                dm,
                diag,
                span,
                allow_implicit=False,
                is_speculative=True,
                depth=depth + 1,
            )
            if case .unified() = m_err.outcome:
                if (
                    m_err.num_implicit_conversions == 0
                    and m_err.num_mismatched_conventions == 0
                ):
                    err_matched = True
        if not err_matched and not align_struct_param_slots[C](
            meta_chk[1],
            m_err_e,
            slots,
            slot_by_decl,
            matcher,
            hook,
            solver,
            dm,
            diag,
            span,
            depth + 1,
        ):
            return False
    var eff = _extract_fn_sig_eff_args_for_compat(
        at[1], et[1], allow_conv_widen and not invariant, solver, dm, diag, span
    )
    if not eff[0]:
        return False
    var a_eff = eff[1].copy()
    var e_eff = eff[2].copy()
    for i in range(len(a_eff)):
        if is_partial_sc and not a_eff[i].is_valid():
            continue
        var e_arg_i = unshift_fn_type_inner_type(e_eff[i], dm, diag, span) if (
            len(slots) > 0 and et[0].is_empty()
        ) else e_eff[i]
        if solver.unify(dm, a_eff[i], e_arg_i):
            continue
        var at_c = pre_align_param(a_eff[i], dm.arenas.types)
        var et_c = pre_align_param(e_arg_i, dm.arenas.types)
        if at_c.is_valid() and Int(at_c.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(ai_in, _, _) = dm.arenas.types.get(at_c).kind:
                at_c = pre_align_param(ai_in, dm.arenas.types)
        if et_c.is_valid() and Int(et_c.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(ei_in, _, _) = dm.arenas.types.get(et_c).kind:
                et_c = pre_align_param(ei_in, dm.arenas.types)
        if solver.unify(dm, at_c, et_c):
            continue
        if _types_compat_with_proj_alias(at_c, et_c, solver, dm, diag, span):
            continue
        if (
            allow_conv_widen
            and not invariant
            and at_c.is_valid()
            and Int(at_c.raw) < Int(dm.arenas.types.count())
        ):
            if case .trait_type(_) = dm.arenas.types.get(at_c).kind:
                if (
                    check_trait_conformance_sema(
                        dm, diag, solver.eval_ctx, et_c, at_c, span
                    ).verdict
                    == TriBool.yes
                ):
                    continue
        if _unpack_fn_or_generator_sig(
            dm.arenas.types, at_c
        ) and _unpack_fn_or_generator_sig(dm.arenas.types, et_c):
            if not _fn_types_structurally_compatible_with_matcher[C](
                at_c,
                et_c,
                slots,
                slot_by_decl,
                matcher,
                hook,
                solver,
                dm,
                diag,
                span,
                depth + 1,
                allow_conv_widen=False,
                invariant=True,
            ):
                return False
            continue
        if len(slots) > 0:
            var m_arg = matcher._match_types_rec[C](
                at_c,
                et_c,
                slots,
                slot_by_decl,
                hook,
                solver,
                dm,
                diag,
                span,
                allow_implicit=False,
                is_speculative=True,
                depth=depth + 1,
            )
            if case .unified() = m_arg.outcome:
                if (
                    m_arg.num_implicit_conversions == 0
                    and m_arg.num_mismatched_conventions == 0
                ):
                    continue
        if not align_struct_param_slots[C](
            at_c,
            et_c,
            slots,
            slot_by_decl,
            matcher,
            hook,
            solver,
            dm,
            diag,
            span,
            depth + 1,
        ):
            return False
    if is_partial_sc and not at[2].is_valid():
        return True
    var a_ret = resolve_type_projection_sema(at[2], solver, dm, diag, span)
    if eff[3].is_valid() and (
        not a_ret.is_valid() or is_std_none_or_none_struct_type(dm, a_ret)
    ):
        a_ret = eff[3]
    var e_ret_in = et[2]
    if eff[4].is_valid() and (
        not e_ret_in.is_valid() or is_std_none_or_none_struct_type(dm, e_ret_in)
    ):
        e_ret_in = eff[4]
    var e_ret_raw = unshift_fn_type_inner_type(e_ret_in, dm, diag, span) if (
        len(slots) > 0 and et[0].is_empty()
    ) else e_ret_in
    var e_ret = resolve_type_projection_sema(e_ret_raw, solver, dm, diag, span)
    if solver.unify(dm, a_ret, e_ret):
        return True
    var ar_c = pre_align_param(a_ret, dm.arenas.types)
    var er_c = pre_align_param(e_ret, dm.arenas.types)
    if _types_compat_with_proj_alias(ar_c, er_c, solver, dm, diag, span):
        return True
    if _unpack_fn_or_generator_sig(
        dm.arenas.types, ar_c
    ) and _unpack_fn_or_generator_sig(dm.arenas.types, er_c):
        return _fn_types_structurally_compatible_with_matcher[C](
            ar_c,
            er_c,
            slots,
            slot_by_decl,
            matcher,
            hook,
            solver,
            dm,
            diag,
            span,
            depth + 1,
            allow_conv_widen=False,
            invariant=True,
        )
    if len(slots) > 0:
        var m_ret = matcher._match_types_rec[C](
            ar_c,
            er_c,
            slots,
            slot_by_decl,
            hook,
            solver,
            dm,
            diag,
            span,
            allow_implicit=False,
            is_speculative=True,
            depth=depth + 1,
        )
        if case .unified() = m_ret.outcome:
            if (
                m_ret.num_implicit_conversions == 0
                and m_ret.num_mismatched_conventions == 0
            ):
                return True
    if align_struct_param_slots[C](
        a_ret,
        e_ret,
        slots,
        slot_by_decl,
        matcher,
        hook,
        solver,
        dm,
        diag,
        span,
        depth + 1,
    ):
        return True
    return is_std_none_or_none_struct_type(
        dm, ar_c
    ) and is_std_none_or_none_struct_type(dm, er_c)


def fn_types_structurally_compatible(
    a_tid: TypeId,
    e_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    allow_conv_widen: Bool = True,
) -> Bool:
    var empty_sl = List[ParamInfSlot]()
    var empty_sbd = Dict[DeclId, Int]()
    var mt = ParamMatcher()
    var hk = NoOpImplicitConvertHook()
    var _sp_fn = diag.begin_spec_scope()
    var _fn_ok = _fn_types_structurally_compatible_with_matcher[
        NoOpImplicitConvertHook
    ](
        a_tid,
        e_tid,
        empty_sl,
        empty_sbd,
        mt,
        hk,
        solver,
        dm,
        diag,
        span,
        0,
        allow_conv_widen=allow_conv_widen,
        invariant=False,
    )
    diag.end_spec_scope_rollback(_sp_fn)
    return _fn_ok


def _match_aligned_type_pes[
    C: ParamImplicitConvertHook
](
    ae: ParamExprId,
    se: ParamExprId,
    mut slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    mut matcher: ParamMatcher,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int,
    try_mlir_unwrap: Bool,
) -> Bool:
    var a_ty = extract_type_from_pe(dm, ae)
    var s_ty = extract_type_from_pe(dm, se)
    if not a_ty.is_valid() or not s_ty.is_valid():
        return True
    var a_r = resolve_type_projection_sema(a_ty, solver, dm, diag, call_span)
    var s_r = resolve_type_projection_sema(s_ty, solver, dm, diag, call_span)
    if _unpack_fn_or_generator_sig(
        dm.arenas.types, a_r
    ) and _unpack_fn_or_generator_sig(dm.arenas.types, s_r):
        return _fn_types_structurally_compatible_with_matcher[C](
            a_r,
            s_r,
            slots,
            slot_by_decl,
            matcher,
            hook,
            solver,
            dm,
            diag,
            call_span,
            depth + 1,
            allow_conv_widen=False,
            invariant=True,
        )
    var sub_m = matcher._match_types_rec[C](
        a_r,
        s_r,
        slots,
        slot_by_decl,
        hook,
        solver,
        dm,
        diag,
        call_span,
        allow_implicit=False,
        is_speculative=True,
        depth=depth + 1,
    )
    match sub_m.outcome:
        case .failed() | .poisoned(_):
            if try_mlir_unwrap:
                var ar_c = pre_align_param(a_r, dm.arenas.types)
                var sr_c = pre_align_param(s_r, dm.arenas.types)
                var au = _unwrap_mlir_type_or_none(dm, ar_c)
                var su = _unwrap_mlir_type_or_none(dm, sr_c)
                if (
                    (au[0] != ar_c or su[0] != sr_c)
                    and solver.unify(dm, au[0], su[0])
                ) or (au[1] and su[1]):
                    return True
            return align_struct_param_slots[C](
                a_r,
                s_r,
                slots,
                slot_by_decl,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
                depth + 1,
            )
        case _:
            return (
                sub_m.num_implicit_conversions == 0
                and sub_m.num_mismatched_conventions == 0
            )


def _bind_slot_from_pe[
    C: ParamImplicitConvertHook
](
    mut slot: ParamInfSlot,
    ae: ParamExprId,
    mut matcher: ParamMatcher,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int,
) -> Bool:
    var ae_u = unwrap_upcast_downcast_pe(dm, ae)
    if slot.state != ParamSlotState.unbound:
        if case .some(ex_pv) = slot.value:
            var ex_pe = unwrap_upcast_downcast_pe(
                dm, _pvalue_to_param_expr(dm.arenas.param_exprs, ex_pv)
            )
            if ex_pe == ae_u:
                return True
            if case .some(ba) = extract_bool_from_pe(dm, ae_u):
                if case .some(be) = extract_bool_from_pe(dm, ex_pe):
                    if "mut" in dm.arenas.interner.resolve_ref(
                        slot.spec.base.name_sym
                    ):
                        return not (be and not ba)
                    return ba == be
            if case .some(sc_eq) = _compare_scalar_pes(
                dm, ae_u, ex_pe, skip_bool=True
            ):
                return sc_eq
            if case .some(bm) = _bound_slot_pe_matches(
                ae_u, ex_pe, ex_pv, depth, solver, dm
            ):
                return bm
            var ex_ty = extract_type_from_pe(dm, ex_pe)
            var ae_ty = extract_type_from_pe(dm, ae_u)
            if ex_ty.is_valid() and ae_ty.is_valid():
                var ex_r = resolve_type_projection_sema(
                    ex_ty, solver, dm, diag, call_span
                )
                var ae_r = resolve_type_projection_sema(
                    ae_ty, solver, dm, diag, call_span
                )
                if ex_r.is_valid() and ae_r.is_valid():
                    if solver.unify(dm, ae_r, ex_r):
                        return True
                    if not is_symbolic_or_deferred_type(
                        dm, ex_r
                    ) and not is_symbolic_or_deferred_type(dm, ae_r):
                        var ex_st = extract_struct_type_and_params(
                            dm.arenas.types,
                            unwrap_struct_generator_type(dm, ex_r),
                        )
                        var ae_st = extract_struct_type_and_params(
                            dm.arenas.types,
                            unwrap_struct_generator_type(dm, ae_r),
                        )
                        if (
                            ex_st
                            and ae_st
                            and ex_st.value()[0] == ae_st.value()[0]
                        ):
                            var empty_sl = List[ParamInfSlot]()
                            var empty_sbd = Dict[DeclId, Int]()
                            return align_struct_param_slots[C](
                                ae_r,
                                ex_r,
                                empty_sl,
                                empty_sbd,
                                matcher,
                                hook,
                                solver,
                                dm,
                                diag,
                                call_span,
                                depth + 1,
                            )
                        return False
                    if _rigid_slot_types_mismatch(dm, ae_r, ex_r, solver):
                        return False
        return True
    if ae_u.is_valid() and Int(ae_u.raw) < len(dm.arenas.param_exprs.nodes):
        if case .some(slot_req_mut) = extract_origin_mut_from_type(
            dm, slot.spec.base.type_id
        ):
            if slot_req_mut:
                var ae_oid_chk = _extract_concrete_origin_id(dm, ae_u)
                if ae_oid_chk.is_valid() and Int(ae_oid_chk.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    if (
                        dm.arenas.origins.mutability_of(ae_oid_chk)
                        != OriginMutability.mut()
                    ):
                        return False
        match dm.arenas.param_exprs.nodes[Int(ae_u.raw)]:
            case .value(pv_a):
                if case .ellipsis_val() = pv_a:
                    return True
                slot.value = pv_a
                slot.state = ParamSlotState.bound_inferred
                return True
            case .type_param(tv, _):
                slot.value = PValue.type_val(tv)
                slot.state = ParamSlotState.bound_inferred
                return True
            case _:
                pass
    slot.value = PValue.symbolic_param_expr(ae_u)
    slot.state = ParamSlotState.bound_inferred
    return True


def _match_tuple_elem_lists[
    C: ParamImplicitConvertHook
](
    a_tels: List[TypeId],
    b_tels: List[TypeId],
    mut slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    mut matcher: ParamMatcher,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int,
) -> Bool:
    if len(a_tels) != len(b_tels):
        return False
    for ti in range(len(a_tels)):
        var at_r = resolve_type_projection_sema(
            a_tels[ti], solver, dm, diag, call_span
        )
        var bt_r = resolve_type_projection_sema(
            b_tels[ti], solver, dm, diag, call_span
        )
        if (
            not bt_r.is_valid()
            or not at_r.is_valid()
            or bt_r == dm.arenas.types.type_type()
            or at_r == dm.arenas.types.type_type()
        ):
            continue
        if _unpack_fn_or_generator_sig(
            dm.arenas.types, at_r
        ) and _unpack_fn_or_generator_sig(dm.arenas.types, bt_r):
            if not _fn_types_structurally_compatible_with_matcher[C](
                at_r,
                bt_r,
                slots,
                slot_by_decl,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
                depth + 1,
                allow_conv_widen=False,
                invariant=True,
            ):
                return False
            continue
        var tm = matcher._match_types_rec[C](
            at_r,
            bt_r,
            slots,
            slot_by_decl,
            hook,
            solver,
            dm,
            diag,
            call_span,
            allow_implicit=False,
            is_speculative=True,
            depth=depth + 1,
        )
        match tm.outcome:
            case .failed() | .poisoned(_):
                if not align_struct_param_slots[C](
                    at_r,
                    bt_r,
                    slots,
                    slot_by_decl,
                    matcher,
                    hook,
                    solver,
                    dm,
                    diag,
                    call_span,
                    depth + 1,
                ):
                    return False
            case _:
                if (
                    tm.num_implicit_conversions > 0
                    or tm.num_mismatched_conventions > 0
                ):
                    return False
    return True


def _match_variadic_tuple_to_struct_slot(
    a_tels: List[TypeId],
    ec: TypeId,
    mut slots: List[ParamInfSlot],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    call_span: FileSpan,
) -> Bool:
    var est_opt = extract_struct_type_and_params(dm.arenas.types, ec)
    if not est_opt:
        return False
    var esd = unwrap_import_decl_fast(dm, est_opt.value()[0])
    if not dm.arenas.std_symbols.is_kind_or_unmounted_mock(
        esd, dm.arenas.decls, dm.arenas.interner, StdSymbolKind.tuple
    ):
        return False
    var epv = dm.arenas.types.param_slice_view(est_opt.value()[1])
    if len(epv) != 2:
        return False
    var e0u = unwrap_upcast_downcast_pe(dm, epv[0])
    if not e0u.is_valid() or Int(e0u.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[Int(e0u.raw)]:
        pass
    else:
        return False
    var e1u = unwrap_upcast_downcast_pe(dm, epv[1])
    if e1u.is_valid() and Int(e1u.raw) < len(dm.arenas.param_exprs.nodes):
        if case .value(.param_list_val(_, lsp1)) = dm.arenas.param_exprs.nodes[
            Int(e1u.raw)
        ]:
            var lvs1 = dm.arenas.param_exprs._snapshot_args(lsp1)
            if len(lvs1) == 1:
                e1u = unwrap_upcast_downcast_pe(dm, lvs1[0])
    if not e1u.is_valid() or Int(e1u.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    var target_pd = DeclId.INVALID
    var target_sym: UInt32 = 0
    match dm.arenas.param_exprs.nodes[Int(e1u.raw)]:
        case .param_decl_ref(pdr, _):
            target_pd = pdr
        case .struct_extract_named(_, mnm, _):
            target_sym = mnm
        case .type_param(tp_v, _) | .value(.type_val(tp_v)):
            var tp_c = pre_align_param(tp_v, dm.arenas.types)
            if tp_c.is_valid() and Int(tp_c.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(tp_c).kind:
                    case .param_decl_type(pdt_v):
                        target_pd = pdt_v
                    case .type_projection(_, ts_md, ts_pe):
                        if dm.arenas.decls.is_valid_id(ts_md):
                            target_pd = ts_md
                        elif ts_pe.is_valid() and Int(ts_pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .param_decl_ref(pdr2, _) = (
                                dm.arenas.param_exprs.nodes[Int(ts_pe.raw)]
                            ):
                                target_pd = pdr2
                    case _:
                        pass
        case _:
            return False
    if target_sym == 0 and dm.arenas.decls.is_valid_id(target_pd):
        target_sym = dm.arenas.decls.get_entry(target_pd).name_sym
    var pslot = -1
    for si in range(len(slots)):
        if target_sym != 0 and slots[si].spec.base.name_sym == target_sym:
            pslot = si
            break
    if pslot < 0:
        for si in range(len(slots)):
            if slots[si].spec.passing_mode == ParamPassingMode.variadic_types:
                pslot = si
                break
    if pslot < 0 or slots[pslot].state != ParamSlotState.unbound:
        return False
    var pack_pes = List[ParamExprId](capacity=len(a_tels))
    for i in range(len(a_tels)):
        pack_pes.append(
            dm.arenas.param_exprs.make_type(
                resolve_type_projection_sema(
                    a_tels[i], solver, dm, diag, call_span
                )
            )
        )
    slots[pslot].value = PValue.param_list_val(
        slots[pslot].spec.base.type_id,
        dm.arenas.param_exprs.push_args(ImmSpan(pack_pes)),
    )
    slots[pslot].state = ParamSlotState.bound_inferred
    return True


def _align_param_list_elem[
    C: ParamImplicitConvertHook
](
    ae_raw: ParamExprId,
    se_raw: ParamExprId,
    mut slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    mut matcher: ParamMatcher,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int = 0,
) -> Bool:
    if depth > 16:
        return False
    var ae = unwrap_upcast_downcast_pe(dm, ae_raw)
    var se = unwrap_upcast_downcast_pe(dm, se_raw)
    if (
        ae == se
        or not ae.is_valid()
        or not se.is_valid()
        or Int(ae.raw) >= len(dm.arenas.param_exprs.nodes)
        or Int(se.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return True
    var a_node = dm.arenas.param_exprs.nodes[Int(ae.raw)]
    var s_node = dm.arenas.param_exprs.nodes[Int(se.raw)]
    if case .value(.ellipsis_val()) = a_node:
        return True
    if case .value(.ellipsis_val()) = s_node:
        return True

    if case .unpacked(au_in) = a_node:
        return _align_param_list_elem[C](
            au_in,
            se,
            slots,
            slot_by_decl,
            matcher,
            hook,
            solver,
            dm,
            diag,
            call_span,
            depth + 1,
        )
    if case .unpacked(su_in) = s_node:
        return _align_param_list_elem[C](
            ae,
            su_in,
            slots,
            slot_by_decl,
            matcher,
            hook,
            solver,
            dm,
            diag,
            call_span,
            depth + 1,
        )
    var tl_a = _unwrap_typelist_struct_val_pack(dm, ae)
    var tl_s = _unwrap_typelist_struct_val_pack(dm, se)
    if tl_a[0] or tl_s[0]:
        if tl_a[0] and not tl_s[0]:
            var si_tl = _find_slot_idx_from_pe(se, slots, slot_by_decl, dm)
            if si_tl >= 0:
                if slots[si_tl].state == ParamSlotState.unbound:
                    _ = _bind_slot_from_pe[C](
                        slots[si_tl],
                        ae,
                        matcher,
                        hook,
                        solver,
                        dm,
                        diag,
                        call_span,
                        depth + 1,
                    )
                    return True
                elif case .some(bv_tl) = slots[si_tl].value:
                    return _align_param_list_elem[C](
                        ae,
                        _pvalue_to_param_expr(dm.arenas.param_exprs, bv_tl),
                        slots,
                        slot_by_decl,
                        matcher,
                        hook,
                        solver,
                        dm,
                        diag,
                        call_span,
                        depth + 1,
                    )
                return True
        if tl_a[0] and tl_s[0] and tl_a[1] != tl_s[1]:
            return False
        if tl_a[3] or tl_s[3]:
            return True
        if (tl_a[0] and tl_a[2].is_valid()) or (tl_s[0] and tl_s[2].is_valid()):
            return _align_param_list_elem[C](
                tl_a[2] if (tl_a[0] and tl_a[2].is_valid()) else ae,
                tl_s[2] if (tl_s[0] and tl_s[2].is_valid()) else se,
                slots,
                slot_by_decl,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
                depth + 1,
            )
    var a_has_pl = False
    var a_pl_sp = SliceSpan.EMPTY
    if case .value(.param_list_val(_, psa)) = a_node:
        a_has_pl = True
        a_pl_sp = psa
    elif case .param_list_concat(psa, _) = a_node:
        a_has_pl = True
        a_pl_sp = psa
    var s_has_pl = False
    var s_pl_sp = SliceSpan.EMPTY
    if case .value(.param_list_val(_, psb)) = s_node:
        s_has_pl = True
        s_pl_sp = psb
    elif case .param_list_concat(psb, _) = s_node:
        s_has_pl = True
        s_pl_sp = psb

    if a_has_pl and s_has_pl:
        var a_els = dm.arenas.param_exprs._snapshot_args(a_pl_sp)
        var b_els = dm.arenas.param_exprs._snapshot_args(s_pl_sp)
        if _pe_list_has_unpack(dm, a_els) or _pe_list_has_unpack(dm, b_els):
            if len(b_els) == 1:
                var bu0 = unwrap_upcast_downcast_pe(dm, b_els[0])
                if bu0.is_valid() and Int(bu0.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .unpacked(u_in) = dm.arenas.param_exprs.nodes[
                        Int(bu0.raw)
                    ]:
                        var si = _find_slot_idx_from_pe(
                            unwrap_upcast_downcast_pe(dm, u_in),
                            slots,
                            slot_by_decl,
                            dm,
                        )
                        if si >= 0:
                            return _bind_slot_from_pe[C](
                                slots[si],
                                ae,
                                matcher,
                                hook,
                                solver,
                                dm,
                                diag,
                                call_span,
                                depth + 1,
                            )
            return True
        if len(a_els) != len(b_els):
            return False
        for i in range(len(a_els)):
            if not _align_param_list_elem[C](
                a_els[i],
                b_els[i],
                slots,
                slot_by_decl,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
                depth + 1,
            ):
                return False
        return True

    if a_has_pl != s_has_pl:
        if a_has_pl:
            var si = _find_slot_idx_from_pe(se, slots, slot_by_decl, dm)
            if si >= 0:
                if slots[si].state == ParamSlotState.unbound:
                    _ = _bind_slot_from_pe[C](
                        slots[si],
                        ae,
                        matcher,
                        hook,
                        solver,
                        dm,
                        diag,
                        call_span,
                        depth + 1,
                    )
                elif case .some(bv) = slots[si].value:
                    return _align_param_list_elem[C](
                        ae,
                        _pvalue_to_param_expr(dm.arenas.param_exprs, bv),
                        slots,
                        slot_by_decl,
                        matcher,
                        hook,
                        solver,
                        dm,
                        diag,
                        call_span,
                        depth + 1,
                    )
                return True
            if _pe_is_symbolic_pack_node(s_node):
                return True
            var a_els = dm.arenas.param_exprs._snapshot_args(a_pl_sp)
            if len(a_els) != 1:
                return False
            return _align_param_list_elem[C](
                a_els[0],
                se,
                slots,
                slot_by_decl,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
                depth + 1,
            )
        if _pe_is_symbolic_pack_node(a_node):
            return True
        var b_els = dm.arenas.param_exprs._snapshot_args(s_pl_sp)
        if len(b_els) != 1:
            return False
        return _align_param_list_elem[C](
            ae,
            b_els[0],
            slots,
            slot_by_decl,
            matcher,
            hook,
            solver,
            dm,
            diag,
            call_span,
            depth + 1,
        )

    if case .some(sc_eq) = _compare_scalar_pes(dm, ae, se):
        return sc_eq

    var si_s = _find_slot_idx_from_pe(se, slots, slot_by_decl, dm)
    if si_s >= 0:
        if slots[si_s].state == ParamSlotState.unbound:
            _ = _bind_slot_from_pe[C](
                slots[si_s],
                ae,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
                depth + 1,
            )
            return True
        if case .some(bv) = slots[si_s].value:
            return _align_param_list_elem[C](
                ae,
                _pvalue_to_param_expr(dm.arenas.param_exprs, bv),
                slots,
                slot_by_decl,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
                depth + 1,
            )
        return True

    return _match_aligned_type_pes[C](
        ae,
        se,
        slots,
        slot_by_decl,
        matcher,
        hook,
        solver,
        dm,
        diag,
        call_span,
        depth,
        try_mlir_unwrap=False,
    )


def align_struct_param_slots[
    C: ParamImplicitConvertHook
](
    a_tid: TypeId,
    e_tid: TypeId,
    mut slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    mut matcher: ParamMatcher,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int = 0,
    allow_root_widen: Bool = False,
) -> Bool:
    if depth == 0:
        _ = matcher._sync_memo_epoch(slots, reset=True)
    var use_iter = len(slots) == 0 or (
        depth >= 48
        and not _type_has_any_slot_ref(dm, e_tid, slots, slot_by_decl)
    )
    if not use_iter and depth > 64:
        return False
    var ac0 = pre_align_param(a_tid, dm.arenas.types)
    var ec0 = pre_align_param(e_tid, dm.arenas.types)
    var use_m = ac0.is_valid() and ec0.is_valid() and not allow_root_widen
    var bc0 = matcher._sync_memo_epoch(slots) if use_m else -1
    var ak = (UInt64(ac0.raw) << 32) | UInt64(ec0.raw)
    if use_m:
        if case .some(ok_a) = matcher._align_struct_memo.find(ak):
            return ok_a
    var ok: Bool
    if use_iter:
        var it_o = _align_concrete_types_iter(
            a_tid,
            e_tid,
            solver,
            dm,
            diag,
            call_span,
            root_allow_conv_widen=False,
            root_invariant=not allow_root_widen,
            root_is_fn=False,
            root_from_align_struct=True,
        )
        if case .unified() = it_o:
            ok = True
        else:
            ok = False
    else:
        ok = _align_struct_param_slots_impl[C](
            a_tid,
            e_tid,
            slots,
            slot_by_decl,
            matcher,
            hook,
            solver,
            dm,
            diag,
            call_span,
            depth,
            allow_root_widen,
        )
    if use_m and matcher._sync_memo_epoch(slots) == bc0:
        matcher._align_struct_memo[ak] = ok
    return ok


def _align_struct_param_slots_impl[
    C: ParamImplicitConvertHook
](
    a_tid: TypeId,
    e_tid: TypeId,
    mut slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    mut matcher: ParamMatcher,
    mut hook: C,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    depth: Int = 0,
    allow_root_widen: Bool = False,
) -> Bool:
    """Canonical `.mojoc` vs `.mojo` struct parameter alignment handling
    `._mlir_origin`, leading `mut: Bool, //`, trailing `address_space`,
    `ParamExprNode.type_param`, `Tuple`/`Variant` variadic packs, and `SIMD`/`Scalar`/`f64`.
    """
    if depth > 64:
        return False
    var ac = unwrap_struct_generator_type(dm, a_tid)
    var ec = unwrap_struct_generator_type(dm, e_tid)
    var a_sc = canonicalize_simd_type_for_unify(dm, ac)
    var e_sc = canonicalize_simd_type_for_unify(dm, ec)
    if (a_sc != ac or e_sc != ec) and (
        a_sc.is_valid()
        and e_sc.is_valid()
        and Int(a_sc.raw) < Int(dm.arenas.types.count())
        and Int(e_sc.raw) < Int(dm.arenas.types.count())
    ):
        if case .simd_type(_, _) = dm.arenas.types.get(a_sc).kind:
            if case .simd_type(_, _) = dm.arenas.types.get(e_sc).kind:
                var mrs = matcher._match_types_rec[C](
                    a_sc,
                    e_sc,
                    slots,
                    slot_by_decl,
                    hook,
                    solver,
                    dm,
                    diag,
                    call_span,
                    allow_implicit=False,
                    is_speculative=True,
                    depth=depth + 1,
                )
                if case .unified() = mrs.outcome:
                    return True
    if ac.is_valid() and Int(ac.raw) < Int(dm.arenas.types.count()):
        if case .ref_type(ac_in, _, _) = dm.arenas.types.get(ac).kind:
            ac = unwrap_struct_generator_type(dm, ac_in)
    if ec.is_valid() and Int(ec.raw) < Int(dm.arenas.types.count()):
        if case .ref_type(ec_in, _, _) = dm.arenas.types.get(ec).kind:
            ec = unwrap_struct_generator_type(dm, ec_in)

    # Tuple / variadic Tuple alignment
    if is_parametric_tuple_type(dm, ac) and (
        is_parametric_tuple_type(dm, ec) or Bool(is_tuple_struct_type(dm, ec))
    ):
        return True
    if case .some(a_tels) = is_tuple_struct_type(dm, ac):
        var is_ec_var_tuple = is_parametric_tuple_type(dm, ec)
        if not is_ec_var_tuple and len(a_tels) > 0:
            if case .struct_type(ec_sd_r, ec_psp) = dm.arenas.types.get(
                ec
            ).kind:
                var ec_sd = unwrap_import_decl_fast(dm, ec_sd_r)
                if (
                    ec_psp.is_empty()
                    and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                        ec_sd,
                        dm.arenas.decls,
                        dm.arenas.interner,
                        StdSymbolKind.tuple,
                    )
                ):
                    for si_chk in range(len(slots)):
                        if (
                            slots[si_chk].spec.passing_mode
                            == ParamPassingMode.variadic_types
                        ):
                            is_ec_var_tuple = True
                            break
        if is_ec_var_tuple:
            var ec_target_slot = -1
            if case .struct_type(_, ec_psp_ref) = dm.arenas.types.get(ec).kind:
                var ec_pv_ref = dm.arenas.types.param_slice_view(ec_psp_ref)
                for epi_r in range(len(ec_pv_ref)):
                    var r_pe = unwrap_upcast_downcast_pe(dm, ec_pv_ref[epi_r])
                    if r_pe.is_valid() and Int(r_pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .unpacked(r_unp) = dm.arenas.param_exprs.nodes[
                            Int(r_pe.raw)
                        ]:
                            r_pe = unwrap_upcast_downcast_pe(dm, r_unp)
                    if r_pe.is_valid() and Int(r_pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(r_pe.raw)]:
                            case .param_index_ref(_, r_pi, _):
                                if Int(r_pi) < len(slots):
                                    ec_target_slot = Int(r_pi)
                                    break
                            case .param_decl_ref(r_pd, _):
                                if case .some(r_si) = slot_by_decl.find(r_pd):
                                    ec_target_slot = r_si
                                    break
                            case .value(.type_val(r_tv)) | .type_param(r_tv, _):
                                var r_tvc = pre_align_param(
                                    r_tv, dm.arenas.types
                                )
                                if r_tvc.is_valid() and Int(r_tvc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(r_tvc).kind:
                                        case .param_index_type(_, r_pi2):
                                            if Int(r_pi2) < len(slots):
                                                ec_target_slot = Int(r_pi2)
                                                break
                                        case .param_decl_type(r_pd2):
                                            if case .some(
                                                r_si2
                                            ) = slot_by_decl.find(r_pd2):
                                                ec_target_slot = r_si2
                                                break
                                        case _:
                                            pass
                            case _:
                                pass
            var bound_var = False
            var matched_already_bound = False
            for si in range(len(slots)):
                if ec_target_slot >= 0 and si != ec_target_slot:
                    continue
                if slots[
                    si
                ].spec.passing_mode == ParamPassingMode.variadic_types or (
                    slots[si].state == ParamSlotState.unbound
                    and is_typelist_type(dm, slots[si].spec.base.type_id)
                ):
                    if slots[si].state != ParamSlotState.unbound:
                        var ec_transformed_pe = ParamExprId.INVALID
                        if case .struct_type(_, ec_psp_t) = dm.arenas.types.get(
                            ec
                        ).kind:
                            var ec_pv_t = dm.arenas.types.param_slice_view(
                                ec_psp_t
                            )
                            for epi_t in range(len(ec_pv_t)):
                                var chk_pe = unwrap_upcast_downcast_pe(
                                    dm, ec_pv_t[epi_t]
                                )
                                if chk_pe.is_valid() and Int(chk_pe.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .unpacked(unp_e) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(chk_pe.raw)
                                        ]
                                    ):
                                        chk_pe = unwrap_upcast_downcast_pe(
                                            dm, unp_e
                                        )
                                if chk_pe.is_valid() and Int(chk_pe.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    match dm.arenas.param_exprs.nodes[
                                        Int(chk_pe.raw)
                                    ]:
                                        case (
                                            .apply(_, _, _)
                                            | .param_list_tabulate(_, _, _)
                                            | .param_list_reduce(_, _, _, _)
                                            | .param_op(_, _, _)
                                        ):
                                            ec_transformed_pe = chk_pe
                                            break
                                        case _:
                                            pass
                        var cmp_pe = ParamExprId.INVALID
                        if ec_transformed_pe.is_valid():
                            var ev_tr = _eval_pe_preserving_budget(
                                ec_transformed_pe, solver, dm, diag, call_span
                            )
                            if ev_tr.kind != EvalOutcomeKind.folded:
                                return False
                            cmp_pe = safe_intern_pvalue(
                                dm, diag, ev_tr.value, call_span
                            )
                        elif case .some(bv_var) = slots[si].value:
                            cmp_pe = safe_intern_pvalue(
                                dm, diag, bv_var, call_span
                            )
                        if cmp_pe.is_valid():
                            var b_tels = List[TypeId]()
                            var b_seen_plv = False
                            if extract_tuple_elem_types_from_pe(
                                dm, cmp_pe, b_tels, b_seen_plv
                            ):
                                if not _match_tuple_elem_lists[C](
                                    a_tels,
                                    b_tels,
                                    slots,
                                    slot_by_decl,
                                    matcher,
                                    hook,
                                    solver,
                                    dm,
                                    diag,
                                    call_span,
                                    depth,
                                ):
                                    return False
                                matched_already_bound = True
                                continue
                            if ec_transformed_pe.is_valid():
                                return False
                    var p_pes = List[ParamExprId](capacity=len(a_tels))
                    for ti in range(len(a_tels)):
                        p_pes.append(
                            dm.arenas.param_exprs.make_type(a_tels[ti])
                        )
                    slots[si].value = PValue.param_list_val(
                        slots[si].spec.base.type_id,
                        dm.arenas.param_exprs.push_args(ImmSpan(p_pes)),
                    )
                    slots[si].state = ParamSlotState.bound_inferred
                    bound_var = True
            if bound_var or matched_already_bound:
                return True
            if len(slots) == 0:
                if case .some(e_tels_c) = is_tuple_struct_type(dm, ec):
                    return _match_tuple_elem_lists[C](
                        a_tels,
                        e_tels_c,
                        slots,
                        slot_by_decl,
                        matcher,
                        hook,
                        solver,
                        dm,
                        diag,
                        call_span,
                        depth,
                    )
                return True
        if case .some(e_tels) = is_tuple_struct_type(dm, ec):
            return _match_tuple_elem_lists[C](
                a_tels,
                e_tels,
                slots,
                slot_by_decl,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
                depth,
            )
        return _match_variadic_tuple_to_struct_slot(
            a_tels, ec, slots, dm, diag, solver, call_span
        )

    # Same-struct parameter slice alignment
    var et_opt = extract_struct_type_and_params(dm.arenas.types, ac)
    var st_opt = extract_struct_type_and_params(dm.arenas.types, ec)
    if not et_opt or not st_opt:
        return False
    var et = et_opt.value()
    var st = st_opt.value()
    var sd_u = unwrap_import_decl_fast(dm, et[0])
    if sd_u != unwrap_import_decl_fast(dm, st[0]):
        return False
    var sm_pv = struct_param_specs_snap(dm, sd_u)

    var epv = dm.arenas.types.param_slice_view(et[1])
    var e_list = List[ParamExprId](capacity=len(epv))
    for epi in range(len(epv)):
        e_list.append(epv[epi])
    var spv = dm.arenas.types.param_slice_view(st[1])
    var s_list: List[ParamExprId]
    var s_raw_var = List[ParamExprId](capacity=len(spv))
    for spi in range(len(spv)):
        s_raw_var.append(spv[spi])
    var spl = split_variadic_struct_pes_for_decl(
        dm, sd_u, e_list, s_raw_var, keep_fixed_if_symbolic_tail=False
    )
    if spl[0]:
        if spl[3]:
            return False
        e_list = spl[1].copy()
        s_list = spl[2].copy()
    elif len(epv) == len(spv):
        s_list = s_raw_var^
    else:
        var al = _align_mojoc_struct_param_lists(
            e_list, s_raw_var, sm_pv, slots, dm
        )
        if not al[0]:
            return False
        s_list = al[1].copy()

    var n_align = min(len(e_list), len(s_list))
    if n_align == 0 and len(e_list) != len(s_list):
        if not _empty_struct_align_allowed(dm, e_list, s_list, sm_pv):
            return False

    var allow_mut_widen = (
        allow_root_widen
        and dm.arenas.decls.is_valid_id(sd_u)
        and dm.is_std_package_decl(sd_u)
        and _is_origin_mut_struct_decl(dm, sd_u, sm_pv)
    )

    for ki in range(n_align):
        var ae = unwrap_upcast_downcast_pe(dm, e_list[ki])
        var se = unwrap_upcast_downcast_pe(dm, s_list[ki])
        if ae != se:
            if case .some(sc_eq) = _compare_scalar_pes(
                dm, ae, se, skip_bool=allow_mut_widen
            ):
                if not sc_eq:
                    return False
        var ae_valid = ae.is_valid() and Int(ae.raw) < len(
            dm.arenas.param_exprs.nodes
        )
        var se_valid = se.is_valid() and Int(se.raw) < len(
            dm.arenas.param_exprs.nodes
        )
        if ae_valid:
            if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                Int(ae.raw)
            ]:
                if not _try_bind_ellipsis_origin_slot_for_align(
                    ki, se, e_list, sm_pv, sd_u, slots, slot_by_decl, dm
                ):
                    return False
                continue
        if se_valid:
            if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                Int(se.raw)
            ]:
                continue
        if _is_shadow_mlir_slot_of_ellipsis(dm, sm_pv, s_list, ki):
            continue
        var ae_is_pl = ae_valid and pe_is_variadic_pack_node(dm, ae)
        var se_is_pl = se_valid and pe_is_variadic_pack_node(dm, se)
        if ae_is_pl or se_is_pl:
            if not _align_param_list_elem[C](
                ae,
                se,
                slots,
                slot_by_decl,
                matcher,
                hook,
                solver,
                dm,
                diag,
                call_span,
                depth + 1,
            ):
                return False
            continue
        var bound_slot_k = False
        if se_valid:
            if not _check_struct_param_mut_compat(
                ae, se, e_list, allow_mut_widen, dm
            ):
                return False
            var si_k = _find_slot_idx_from_pe(se, slots, slot_by_decl, dm)
            if si_k >= 0:
                bound_slot_k = True
                if not _bind_slot_from_pe[C](
                    slots[si_k],
                    ae,
                    matcher,
                    hook,
                    solver,
                    dm,
                    diag,
                    call_span,
                    depth + 1,
                ):
                    return False
            elif case .value(pv_s) = dm.arenas.param_exprs.nodes[Int(se.raw)]:
                if case .origin_val(s_oid) = pv_s:
                    if s_oid.is_valid() and Int(s_oid.raw) < Int(
                        dm.arenas.origins.count()
                    ):
                        var osi = -1
                        match dm.arenas.origins.get(s_oid):
                            case .param_decl_ref(pd_o, _):
                                if case .some(si) = slot_by_decl.find(pd_o):
                                    osi = si
                            case .param_index_ref(_, pi_o, _):
                                if Int(pi_o) < len(slots):
                                    osi = Int(pi_o)
                            case _:
                                pass
                        if osi >= 0:
                            bound_slot_k = True
                            if not _bind_slot_from_pe[C](
                                slots[osi],
                                ae,
                                matcher,
                                hook,
                                solver,
                                dm,
                                diag,
                                call_span,
                                depth + 1,
                            ):
                                return False
        if not bound_slot_k and ae != se:
            var ae_has_ty = extract_type_from_pe(dm, ae).is_valid()
            var se_has_ty = extract_type_from_pe(dm, se).is_valid()
            var ae_is_orig_val = _extract_concrete_origin_id(dm, ae).is_valid()
            var se_is_orig_val = _extract_concrete_origin_id(dm, se).is_valid()
            var need_nontype_chk = (
                (not ae_has_ty and not se_has_ty)
                or ae_is_orig_val
                or se_is_orig_val
                or (ae_has_ty and _is_rigid_param_ref_pe(dm, se))
                or (se_has_ty and _is_rigid_param_ref_pe(dm, ae))
            )
            if need_nontype_chk and not _check_slotless_nontype_pe_in_align(
                ae,
                se,
                allow_mut_widen,
                slots,
                slot_by_decl,
                solver,
                dm,
                diag,
                allow_origin_widen=allow_root_widen,
            ):
                return False
            if (ae_is_orig_val or se_is_orig_val) and not _pe_has_any_slot_ref(
                dm, se, slots, slot_by_decl
            ):
                continue
        if not _match_aligned_type_pes[C](
            ae,
            se,
            slots,
            slot_by_decl,
            matcher,
            hook,
            solver,
            dm,
            diag,
            call_span,
            depth,
            try_mlir_unwrap=True,
        ):
            return False
    return True


def _wildcard_unbound_slots_in_struct_type(
    mut dm: DeclMaterializer,
    e_can: TypeId,
    slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
) -> TypeId:
    """Replaces unbound callee parameter slots in a struct type with `...`
    wildcards (and bound slots with their bound values) so single-step
    `@implicit` conversion can resolve constructors whose `out self` determines
    those slots (e.g. `TileTensor[mut=False, ...]`)."""
    if not e_can.is_valid() or Int(e_can.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    if case .struct_type(de_s, pse) = dm.arenas.types.get(e_can).kind:
        var de_s_c = de_s
        var pse_c = pse
        if pse_c.is_empty():
            return TypeId.INVALID
        var pv_raw = dm.arenas.types.param_slice_view(pse_c)
        var pv = List[ParamExprId](capacity=len(pv_raw))
        for pi_w in range(len(pv_raw)):
            pv.append(pv_raw[pi_w])
        var new_pes = List[ParamExprId](capacity=len(pv))
        var ell_pe = ParamExprId.INVALID
        var changed = False
        for i in range(len(pv)):
            var pe = pv[i]
            var repl = pe
            var direct_si = -1
            if pe.is_valid() and Int(pe.raw) < len(dm.arenas.param_exprs.nodes):
                match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                    case .param_index_ref(d_w, idx_w, _):
                        if d_w == 0 and Int(idx_w) < len(slots):
                            direct_si = Int(idx_w)
                    case .param_decl_ref(pd_w, _):
                        if case .some(si_w) = slot_by_decl.find(pd_w):
                            direct_si = si_w
                    case .type_param(tv_w, _) | .value(
                        .type_val(tv_w)
                    ) | .value(.singleton_val(tv_w)):
                        var tvc_w = pre_align_param(tv_w, dm.arenas.types)
                        if tvc_w.is_valid() and Int(tvc_w.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(tvc_w).kind:
                                case .param_index_type(dt_w, it_w):
                                    if dt_w == 0 and Int(it_w) < len(slots):
                                        direct_si = Int(it_w)
                                case .param_decl_type(pdt_w):
                                    if case .some(si_tw) = slot_by_decl.find(
                                        pdt_w
                                    ):
                                        direct_si = si_tw
                                case _:
                                    pass
                    case _:
                        pass
            if direct_si >= 0 and direct_si < len(slots):
                if (
                    slots[direct_si].state != ParamSlotState.unbound
                    and not slots[direct_si].explicitly_unbound
                    and slots[direct_si].value.__bool__()
                ):
                    repl = _pvalue_to_param_expr(
                        dm.arenas.param_exprs, slots[direct_si].value.value()
                    )
                    changed = True
                else:
                    if not ell_pe.is_valid():
                        ell_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.ellipsis_val())
                        )
                    repl = ell_pe
                    changed = True
            elif _pe_has_any_slot_ref(dm, pe, slots, slot_by_decl):
                if not ell_pe.is_valid():
                    ell_pe = dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.ellipsis_val())
                    )
                repl = ell_pe
                changed = True
            new_pes.append(repl)
        if not changed:
            return TypeId.INVALID
        var new_sp = dm.arenas.types.intern_param_slice(ImmSpan(new_pes))
        return dm.arenas.types.intern(TypeKind.struct_type(de_s_c, new_sp))
    return TypeId.INVALID
