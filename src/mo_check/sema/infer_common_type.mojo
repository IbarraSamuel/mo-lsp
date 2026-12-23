"""Phase 3 Inference common-type merging (find_common_type), comparison/capture/origin-mutability/where-diagnostic helpers."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine, is_spec_diag_id
from mo_check.eval.assumptions import (
    EvalOutcomeKind,
    prove_bool_expr,
)
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    _collect_ast_target_syms,
    _unwrap_import_decl,
    resolve_mojo_source_alias_refs_in_pe,
)
from mo_check.eval.comptime_core import (
    lookup_imported_submodule_in_scope_dm,
    resolve_module_exported_scope_dm,
)
from mo_check.eval.propositions import discharge_constraint_list
from mo_check.eval.stage1_fold import (
    IndexParameterReplacer,
    M3FnParamSpec,
    ParamPassingMode,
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
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import (
    OriginMutability,
    OriginSetElem,
)
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import ConformanceSpec
from mo_check.ir.transform import subst_decl_refs_in_type
from mo_check.ir.types import (
    ArgConvention,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.overload import (
    OverloadResolutionResult,
    OverloadResolver,
    _extract_struct_type_and_params,
    _lookup_type_methods_in_scope,
    _ov_is_imm_to_mut_span_or_ptr,
    _ov_is_incompatible_typelist_trait_conv,
    _ov_unwrap_dtype_pe,
    _ov_unwrap_int_pe,
    resolve_implicit_conversion,
    resolve_reflected_comparison,
    resolve_type_call,
)
from mo_check.sema.overload_bounds import (
    _specialize_gen_fn_sig_type,
    _unpack_struct_param_specs,
)
from mo_check.sema.param_helpers import extract_type_from_pe
from mo_check.sema.param_inf import (
    _fn_metadata_or_default,
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    assign_operands_to_pogs,
    extract_bool_from_pe,
    extract_origin_id_from_pval,
    get_bool_type_sema,
    get_int_type_sema,
    get_string_type_sema,
    is_mutable_lvalue_cvalue,
    is_nonmaterializable_literal_type,
    is_symbolic_or_deferred_type,
    lookup_std_or_prelude_struct,
    pre_align_param,
    resolve_type_projection_sema,
    safe_intern_pvalue,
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
    ValueCategory,
    _is_never_type_dm,
)
from mo_check.sema.traits import (
    check_trait_conformance_sema,
    merge_two_metatype_bounds,
)
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstCaptureConv,
    AstCaptureItem,
    AstMagicKind,
    FileAstArena,
)
from .infer_core import (
    ClosureCaptureInfo,
    InferCursor,
    InferHooks,
    _collect_fn_overload_siblings,
    _diag_type_name,
    _expr_contains_uvalue_candidate,
    _has_ast,
    _is_concrete_non_symbolic_target,
    _is_imm_capture_expr,
    _is_meta_type_val,
    _lookup_member_on_struct_or_trait,
    _materialize_cvalue,
    _p3_key,
    _record_expr,
    _type_contains_error,
    _wrap_overloads_as_uvalue,
    build_resolved_call_info,
    resolve_nonmaterializable_target,
)


def _is_concrete_op_struct_target(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """True strictly for concrete, non-symbolic `struct_type`s (excludes meta types,
    symbolic params, traits, error types, and raw MLIR primitives)."""
    if not tid.is_valid():
        return False
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .struct_type(sd, _) = dm.arenas.types.get(ct).kind:
        if not dm.arenas.decls.is_valid_id(sd):
            return False
        if dm.arenas.decls.get_entry(sd).is_erroneous:
            return False
        return not is_symbolic_or_deferred_type(dm, ct)
    return False


def _is_concrete_op_target(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """True for concrete, non-symbolic `struct_type`s and `fn_type`s (function values
    have no operator methods like `__add__`, `__neg__`, `__iadd__`, `__bool__`).
    """
    if _is_concrete_op_struct_target(tid, dm):
        return True
    if not tid.is_valid():
        return False
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .fn_type(_, _, _, _) = dm.arenas.types.get(ct).kind:
        return not _type_contains_error(ct, dm)
    return False


def _same_type_conforms_to_cmp_trait(
    t1: TypeId,
    t2: TypeId,
    op: AstBinaryOp,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    """True when both operands have the same struct/enum/union decl that conforms
    to `Equatable` (for `==`/`!=`, which Mojo 1.3 synthesizes) or `Comparable`
    (for `<`/`<=`/`>`/`>=`)."""
    var c1 = pre_align_param(t1, dm.arenas.types)
    var c2 = pre_align_param(t2, dm.arenas.types)
    if (
        not c1.is_valid()
        or not c2.is_valid()
        or Int(c1.raw) >= Int(dm.arenas.types.count())
        or Int(c2.raw) >= Int(dm.arenas.types.count())
    ):
        return False
    if case .struct_type(sd1, _) = dm.arenas.types.get(c1).kind:
        var sd1_c = sd1
        if case .struct_type(sd2, _) = dm.arenas.types.get(c2).kind:
            var sd2_c = sd2
            var u1 = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, sd1_c, span
            )
            var u2 = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, sd2_c, span
            )
            if not dm.arenas.decls.is_valid_id(u1) or u1 != u2:
                return False
            var is_eq_op = op == AstBinaryOp.cmp_eq or op == AstBinaryOp.cmp_ne
            if dm.arenas.decls.has_signature(u1):
                var c_v = dm.arenas.decls.conformance_specs_view(
                    dm.arenas.decls.get_signature(u1).conformances
                )
                var c_specs = List[ConformanceSpec](capacity=len(c_v))
                for ci in range(len(c_v)):
                    c_specs.append(c_v[ci])
                for ci in range(len(c_specs)):
                    if c_specs[ci].is_negated:
                        continue
                    var tr = c_specs[ci].trait_ref
                    var matches_cmp = False
                    if tr.is_valid() and Int(tr.raw) < Int(
                        dm.arenas.traits.count()
                    ):
                        var td = unwrap_import_decl_fast(
                            dm, dm.arenas.traits.get(tr).decl
                        )
                        if dm.arenas.decls.is_valid_id(td):
                            var tb = dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
                                td, dm.arenas.decls, dm.arenas.interner
                            )
                            if (
                                is_eq_op
                                and (
                                    tb
                                    & (
                                        StdSymbols.TRAIT_BIT_EQUATABLE
                                        | StdSymbols.TRAIT_BIT_COMPARABLE
                                        | StdSymbols.TRAIT_BIT_KEY_ELEMENT
                                    )
                                )
                                != 0
                            ):
                                matches_cmp = True
                            elif (
                                not is_eq_op
                                and (tb & StdSymbols.TRAIT_BIT_COMPARABLE) != 0
                            ):
                                matches_cmp = True
                        if not matches_cmp:
                            var ancs = (
                                dm.arenas.traits.snapshot_canonical_ancestors(
                                    tr
                                )
                            )
                            for ai in range(len(ancs)):
                                var atr = ancs[ai]
                                if atr.is_valid() and Int(atr.raw) < Int(
                                    dm.arenas.traits.count()
                                ):
                                    var atd = unwrap_import_decl_fast(
                                        dm, dm.arenas.traits.get(atr).decl
                                    )
                                    if dm.arenas.decls.is_valid_id(atd):
                                        var atb = dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
                                            atd,
                                            dm.arenas.decls,
                                            dm.arenas.interner,
                                        )
                                        if (
                                            is_eq_op
                                            and (
                                                atb
                                                & (
                                                    StdSymbols.TRAIT_BIT_EQUATABLE
                                                    | StdSymbols.TRAIT_BIT_COMPARABLE
                                                )
                                            )
                                            != 0
                                        ):
                                            matches_cmp = True
                                            break
                                        if (
                                            not is_eq_op
                                            and (
                                                atb
                                                & StdSymbols.TRAIT_BIT_COMPARABLE
                                            )
                                            != 0
                                        ):
                                            matches_cmp = True
                                            break
                    if matches_cmp:
                        if c_specs[ci].condition.is_valid():
                            var tr_tid = dm.arenas.types.intern(
                                TypeKind.trait_type(tr)
                            )
                            var qres = check_trait_conformance_sema(
                                dm,
                                diag,
                                solver.eval_ctx,
                                c1,
                                tr_tid,
                                span,
                                collect_details=True,
                            )
                            if qres.verdict == TriBool.yes or (
                                qres.verdict == TriBool.unknown
                                and qres.failing_constraints.is_empty()
                            ):
                                return True
                        else:
                            return True
            if (
                dm.arenas.decls.get_entry(u1).source_kind
                == DeclOriginSource.mojo_source
            ):
                if case .some(tref) = dm.decl_ast_ref.find(u1):
                    if dm.files.has_file(tref[0]):
                        var tai = dm.files.entries[Int(tref[0].raw)].ast_idx
                        if tai != 0xFFFF_FFFF and Int(tai) < len(dm.files.asts):
                            if case .type_decl(tdi) = (
                                dm.files.asts[Int(tai)].get_stmt(tref[1]).kind
                            ):
                                var td_n = dm.files.asts[
                                    Int(tai)
                                ].get_type_decl(tdi)
                                var cv_a = dm.files.asts[
                                    Int(tai)
                                ].view_conformances(td_n.conformances)
                                for ci in range(len(cv_a)):
                                    if (
                                        cv_a[ci].is_negated
                                        or cv_a[ci].where_cond.is_valid()
                                    ):
                                        continue
                                    var tu = dm.files.asts[
                                        Int(tai)
                                    ].unwrap_parens(cv_a[ci].trait_expr)
                                    if tu.is_valid():
                                        if case .decl_ref(tsym, _) = (
                                            dm.files.asts[Int(tai)]
                                            .get_expr(tu)
                                            .kind
                                        ):
                                            var tb_a = (
                                                StdSymbols.trait_bit_for_kind(
                                                    StdSymbols.classify_sym(
                                                        tsym, dm.arenas.interner
                                                    )[0]
                                                )
                                            )
                                            if (
                                                is_eq_op
                                                and (
                                                    tb_a
                                                    & (
                                                        StdSymbols.TRAIT_BIT_EQUATABLE
                                                        | StdSymbols.TRAIT_BIT_COMPARABLE
                                                        | StdSymbols.TRAIT_BIT_KEY_ELEMENT
                                                    )
                                                )
                                                != 0
                                            ):
                                                return True
                                            if (
                                                not is_eq_op
                                                and (
                                                    tb_a
                                                    & StdSymbols.TRAIT_BIT_COMPARABLE
                                                )
                                                != 0
                                            ):
                                                return True
    return False


def _try_resolve_or_diagnose_cmp_pair(
    op: AstBinaryOp,
    l_in: CValue,
    r_in: CValue,
    lhs_e: ExprId,
    rhs_e: ExprId,
    expr: ExprId,
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Tuple[Bool, CValue, DiagId]:
    """Resolves a comparison `(l_in op r_in)` including reflected & materialized literal
    forms; emits `"undefined-member"` / `"no-matching-overload"` when both operands are
    concrete non-symbolic struct types and no comparison overload exists."""
    var l_norm = l_in.copy()
    l_norm.type_id = resolve_type_projection_sema(
        l_in.type_id, solver, dm, diag, span
    )
    var r_norm = r_in.copy()
    r_norm.type_id = resolve_type_projection_sema(
        r_in.type_id, solver, dm, diag, span
    )
    var l_cvi = solver.m4.push_cvalue(l_norm.copy())
    var r_cvi = solver.m4.push_cvalue(r_norm.copy())
    var lhs_op = CallOperand(
        lhs_e, AnyValuePayload.cvalue_idx(l_cvi), 0, ArgUnpackStyle.positional
    )
    var rhs_op = CallOperand(
        rhs_e, AnyValuePayload.cvalue_idx(r_cvi), 0, ArgUnpackStyle.positional
    )
    var _sp_tmp_d = diag.begin_spec_scope()
    var res = resolve_reflected_comparison(
        op,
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
    diag.end_spec_scope_rollback(_sp_tmp_d)
    if res.success:
        if res.selected_decl.is_valid():
            var cmp_aes: List[ExprId] = [rhs_e]
            cursor.record_call_info(
                expr,
                build_resolved_call_info(
                    res.selected_decl,
                    TypeId.INVALID,
                    lhs_e,
                    cmp_aes,
                    res.value,
                    dm,
                ),
            )
        return (True, res.value.copy(), DiagId.INVALID)

    var cname = String("__eq__")
    var rcname = String("__eq__")
    if op == AstBinaryOp.cmp_lt:
        cname = "__lt__"
        rcname = "__gt__"
    elif op == AstBinaryOp.cmp_le:
        cname = "__le__"
        rcname = "__ge__"
    elif op == AstBinaryOp.cmp_gt:
        cname = "__gt__"
        rcname = "__lt__"
    elif op == AstBinaryOp.cmp_ge:
        cname = "__ge__"
        rcname = "__le__"
    elif op == AstBinaryOp.cmp_ne:
        cname = "__ne__"
        rcname = "__ne__"
    var csym = dm.arenas.interner.intern(cname)
    var rcsym = dm.arenas.interner.intern(rcname)

    var l_mat = _materialize_cvalue(l_norm, solver, dm, diag, span)
    var r_mat = _materialize_cvalue(r_norm, solver, dm, diag, span)
    l_mat.type_id = resolve_type_projection_sema(
        l_mat.type_id, solver, dm, diag, span
    )
    r_mat.type_id = resolve_type_projection_sema(
        r_mat.type_id, solver, dm, diag, span
    )
    if l_mat.type_id != l_norm.type_id or r_mat.type_id != r_norm.type_id:
        var lm_i = solver.m4.push_cvalue(l_mat.copy())
        var rm_i = solver.m4.push_cvalue(r_mat.copy())
        var lm_op = CallOperand(
            lhs_e,
            AnyValuePayload.cvalue_idx(lm_i),
            0,
            ArgUnpackStyle.positional,
        )
        var rm_op = CallOperand(
            rhs_e,
            AnyValuePayload.cvalue_idx(rm_i),
            0,
            ArgUnpackStyle.positional,
        )
        var _sp_tmp_d2 = diag.begin_spec_scope()
        var m_res1 = resolve_reflected_comparison(
            op,
            lm_op,
            rm_op,
            cursor.scope,
            solver,
            dm,
            diag,
            span,
            expr,
            is_speculative=True,
        )
        diag.end_spec_scope_rollback(_sp_tmp_d2)
        if m_res1.success:
            if m_res1.selected_decl.is_valid():
                var cmp_aes2: List[ExprId] = [rhs_e]
                cursor.record_call_info(
                    expr,
                    build_resolved_call_info(
                        m_res1.selected_decl,
                        TypeId.INVALID,
                        lhs_e,
                        cmp_aes2,
                        m_res1.value,
                        dm,
                    ),
                )
            return (True, m_res1.value.copy(), DiagId.INVALID)

    if _same_type_conforms_to_cmp_trait(
        l_mat.type_id, r_mat.type_id, op, solver, dm, diag, span
    ):
        var bt_e = get_bool_type_sema(solver, dm, diag, span)
        return (
            True,
            CValue(bt_e, OriginId.INVALID, ValueCategory.rvalue, False, None),
            DiagId.INVALID,
        )

    var fwd_c = _lookup_type_methods_in_scope(
        l_mat.type_id, csym, cursor.scope, solver, dm, diag, span
    )
    var rev_c = _lookup_type_methods_in_scope(
        r_mat.type_id, rcsym, cursor.scope, solver, dm, diag, span
    )
    if len(fwd_c) > 0 or len(rev_c) > 0:
        var _sp_pd = diag.begin_spec_scope()
        var probe_res = resolve_reflected_comparison(
            op,
            lhs_op,
            rhs_op,
            cursor.scope,
            solver,
            dm,
            diag,
            span,
            expr,
            is_speculative=False,
        )
        var has_where_cmp_diag = False
        for pdi in range(Int(_sp_pd), len(diag.spec_records)):
            if not diag.is_record_discarded(diag.spec_records[pdi].id) and (
                diag.spec_records[pdi].code == "unsatisfied-where"
                or diag.spec_records[pdi].code == "where-inconclusive"
            ):
                has_where_cmp_diag = True
                break
        diag.end_spec_scope_rollback(_sp_pd)
        _ = probe_res
        if has_where_cmp_diag:
            var emit_res = resolve_reflected_comparison(
                op,
                lhs_op,
                rhs_op,
                cursor.scope,
                solver,
                dm,
                diag,
                span,
                expr,
                is_speculative=False,
            )
            var did_cmp_w = emit_res.primary_diag
            if not did_cmp_w.is_valid():
                did_cmp_w = diag.emit(
                    "unsatisfied-where",
                    span,
                    String(
                        "invalid call to '", cname, "': violated constraint"
                    ),
                )
            return (
                False,
                CValue.poisoned(
                    dm.arenas.types.make_error_type(did_cmp_w), did_cmp_w
                ),
                did_cmp_w,
            )

    if _is_concrete_op_target(l_mat.type_id, dm) and _is_concrete_op_target(
        r_mat.type_id, dm
    ):
        var did_cmp: DiagId
        if len(fwd_c) == 0 and len(rev_c) == 0:
            did_cmp = diag.emit(
                "undefined-member",
                span,
                String(
                    "'",
                    _diag_type_name(dm, l_mat.type_id),
                    "' does not implement the '",
                    cname,
                    "' method",
                ),
            )
        else:
            did_cmp = diag.emit(
                "no-matching-overload",
                span,
                String(
                    "invalid operands of types '",
                    _diag_type_name(dm, l_mat.type_id),
                    "' and '",
                    _diag_type_name(dm, r_mat.type_id),
                    "' to '",
                    cname,
                    "'",
                ),
            )
        return (
            False,
            CValue.poisoned(dm.arenas.types.make_error_type(did_cmp), did_cmp),
            did_cmp,
        )

    var bt = get_bool_type_sema(solver, dm, diag, span)
    return (
        True,
        CValue(bt, OriginId.INVALID, ValueCategory.rvalue, False, None),
        DiagId.INVALID,
    )


def _can_implicitly_convert_flag(
    cv: CValue,
    target_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> Bool:
    if solver.unify(dm, cv.type_id, target_tid):
        return True
    var nm = resolve_nonmaterializable_target(
        solver, dm, diag, cv.type_id, use_site
    )
    if nm.is_valid() and solver.unify(dm, nm, target_tid):
        return True
    var imp = resolve_implicit_conversion(
        cv,
        target_tid,
        solver,
        dm,
        diag,
        use_site,
        is_speculative=True,
        allow_implicit_chaining=False,
    )
    return imp[0]


def _probe_merge_with_method(
    val: CValue,
    other_type: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> Optional[TypeId]:
    var ct = pre_align_param(val.type_id, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    var msym = dm.arenas.interner.intern("__merge_with__")
    var hits = _lookup_member_on_struct_or_trait(
        ct, msym, solver, dm, diag, use_site
    )
    var fn_hits = List[DeclId]()
    for i in range(len(hits)):
        var d = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, hits[i], use_site
        )
        if (
            dm.arenas.decls.is_valid_id(d)
            and dm.arenas.decls.get_entry(d).kind == DeclKind.fn_decl
        ):
            fn_hits.append(d)
    if len(fn_hits) == 0:
        return None
    var tok = solver.begin_trial(diag)
    var decl_span = solver.m4.push_decls(ImmSpan(fn_hits))
    var os = OverloadSet(
        ScopeId.INVALID,
        ExprId.INVALID,
        CallSyntax.method_call,
        msym,
        val.type_id,
        TypeId.INVALID,
        decl_span,
        False,
        DiagId.INVALID,
    )
    var other_pv = PValue.type_val(other_type)
    var p_cv_idx = solver.m4.push_cvalue(
        CValue(
            dm.arenas.types.make_meta_type(other_type),
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            Optional[PValue](other_pv),
        )
    )
    var p_ops: List[CallOperand] = [
        CallOperand(
            ExprId.INVALID,
            AnyValuePayload.cvalue_idx(p_cv_idx),
            dm.arenas.interner.intern("other_type"),
            ArgUnpackStyle.keyword,
        )
    ]
    # `CallSyntax.method_call` already supplies `self` via `os.self_result_type`;
    # `__merge_with__[other_type](self)` takes 0 explicit runtime arguments.
    var r_ops = List[CallOperand]()
    var resolver = OverloadResolver()
    var res = resolver.resolve_call(
        os,
        ImmSpan(p_ops),
        ImmSpan(r_ops),
        solver,
        dm,
        diag,
        use_site,
        is_speculative=True,
    )
    solver.rollback_trial(tok, diag)
    if res.success and res.value.type_id.is_valid():
        return res.value.type_id
    return None


def _is_type_kind_bound_tid(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var c = pre_align_param(tid, dm.arenas.types)
    if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(c).kind:
        case (
            .type_type()
            | .trait_type(_)
            | .trait_intersection(_)
            | .some_trait(_)
            | .meta_type(_)
        ):
            return True
        case _:
            return False


def _is_origin_kind_tid(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var c = pre_align_param(tid, dm.arenas.types)
    if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(c).kind:
        case .origin_type(_) | .origin_set_type():
            return True
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_fast(dm, sd_raw)
            if dm.arenas.decls.is_valid_id(sd):
                return StdSymbols.is_origin_kind(
                    dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                        sd, dm.arenas.decls, dm.arenas.interner
                    )
                )
            return False
        case _:
            return False


def _extract_rigid_type_param_from_pe(
    mut dm: DeclMaterializer, pe: ParamExprId
) -> TypeId:
    """Extracts a rigid type or concrete type argument from a struct `ParamExprId`.
    """
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return TypeId.INVALID
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.type_val(tv)) | .type_param(tv, _):
            return pre_align_param(tv, dm.arenas.types)
        case .param_decl_ref(pd, pt_r):
            var is_tp = _is_type_kind_bound_tid(dm, pt_r)
            if (
                not is_tp
                and dm.arenas.decls.is_valid_id(pd)
                and dm.arenas.decls.has_signature(pd)
            ):
                is_tp = _is_type_kind_bound_tid(
                    dm, dm.arenas.decls.get_signature(pd).type_id
                )
            if is_tp:
                return dm.arenas.types.intern(TypeKind.param_decl_type(pd))
        case .param_index_ref(d, idx, pt_r):
            if _is_type_kind_bound_tid(dm, pt_r):
                return dm.arenas.types.intern(TypeKind.param_index_type(d, idx))
        case _:
            pass
    return TypeId.INVALID


def _is_rigid_arith_param_op(op: ParamOpCode) -> Bool:
    return (
        op == ParamOpCode.add
        or op == ParamOpCode.add_no_wrap
        or op == ParamOpCode.sub
        or op == ParamOpCode.sub_no_wrap
        or op == ParamOpCode.mul
        or op == ParamOpCode.mul_no_wrap
        or op == ParamOpCode.div
        or op == ParamOpCode.div_s
        or op == ParamOpCode.div_u
        or op == ParamOpCode.floordiv
        or op == ParamOpCode.ceildiv
        or op == ParamOpCode.ceil_div_s
        or op == ParamOpCode.ceil_div_u
        or op == ParamOpCode.floor_div_s
        or op == ParamOpCode.mod
        or op == ParamOpCode.rem_s
        or op == ParamOpCode.rem_u
        or op == ParamOpCode.min
        or op == ParamOpCode.max
        or op == ParamOpCode.neg
        or op == ParamOpCode.shl
        or op == ParamOpCode.shr
        or op == ParamOpCode.bit_and
        or op == ParamOpCode.bit_or
        or op == ParamOpCode.bit_xor
    )


def _classify_rigid_value_param_pe(
    dm: DeclMaterializer,
    pe: ParamExprId,
    enc_decl: DeclId,
    enc_type: DeclId,
    depth: Int = 0,
) -> Tuple[Bool, Bool, DeclId]:
    """Classifies `pe` as `(is_rigid_val_param, is_concrete_val_lit, rigid_param_decl)`,
    restricting rigid params to parameters (and pure arithmetic expressions over them)
    owned by the current enclosing function/type (excluding foreign unsubstituted
    `.mojoc` struct params like `TileTensor.dtype`, type-kind params, origin/origin-set
    params, and complex symbolic projections like `a.dtype`).
    """
    if (
        depth > 8
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return (False, False, DeclId.INVALID)
    if _ov_unwrap_int_pe(dm, pe) or _ov_unwrap_dtype_pe(dm, pe):
        return (False, True, DeclId.INVALID)
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.bool_val(_)) | .value(.string_val(_)) | .value(
            .float_val(_, _)
        ):
            return (False, True, DeclId.INVALID)
        case .upcast(iu, _) | .downcast(iu, _) | .value(
            .symbolic_param_expr(iu)
        ):
            return _classify_rigid_value_param_pe(
                dm, iu, enc_decl, enc_type, depth + 1
            )
        case .param_op(op_c, args_sp, _):
            if not _is_rigid_arith_param_op(op_c) or args_sp.is_empty():
                return (False, False, DeclId.INVALID)
            var a_list = dm.arenas.param_exprs._snapshot_args(args_sp)
            var any_rigid = False
            for ai in range(len(a_list)):
                var sub_c = _classify_rigid_value_param_pe(
                    dm, a_list[ai], enc_decl, enc_type, depth + 1
                )
                if not sub_c[0] and not sub_c[1]:
                    return (False, False, DeclId.INVALID)
                if sub_c[0]:
                    any_rigid = True
            if any_rigid:
                return (True, False, DeclId.INVALID)
            return (False, True, DeclId.INVALID)
        case .param_decl_ref(pd, pt_r):
            if _is_type_kind_bound_tid(dm, pt_r) or _is_origin_kind_tid(
                dm, pt_r
            ):
                return (False, False, DeclId.INVALID)
            if not dm.arenas.decls.is_valid_id(pd):
                return (False, False, DeclId.INVALID)
            var p_par = dm.arenas.decls.get_entry(pd).parent_decl
            var owned_by_enc = (enc_decl.is_valid() and p_par == enc_decl) or (
                enc_type.is_valid() and p_par == enc_type
            )
            if not owned_by_enc:
                return (False, False, DeclId.INVALID)
            if dm.arenas.decls.has_signature(pd):
                var ps = dm.arenas.decls.get_signature(pd).type_id
                if _is_type_kind_bound_tid(dm, ps) or _is_origin_kind_tid(
                    dm, ps
                ):
                    return (False, False, DeclId.INVALID)
                var psc = pre_align_param(ps, dm.arenas.types)
                if psc.is_valid() and Int(psc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    return (True, False, pd)
            var ptc = pre_align_param(pt_r, dm.arenas.types)
            if ptc.is_valid() and Int(ptc.raw) < Int(dm.arenas.types.count()):
                return (True, False, pd)
            return (False, False, DeclId.INVALID)
        case .param_index_ref(p_depth, p_idx, pt_r):
            if _is_type_kind_bound_tid(dm, pt_r) or _is_origin_kind_tid(
                dm, pt_r
            ):
                return (False, False, DeclId.INVALID)
            var owner = DeclId.INVALID
            if p_depth == 0 and enc_decl.is_valid():
                owner = enc_decl
            elif p_depth == 1 and enc_type.is_valid():
                owner = enc_type
            if not dm.arenas.decls.is_valid_id(
                owner
            ) or not dm.arenas.decls.has_signature(owner):
                return (False, False, DeclId.INVALID)
            var pds = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(owner).param_decls
            )
            if Int(p_idx) >= len(pds):
                return (False, False, DeclId.INVALID)
            var pd_i = pds[Int(p_idx)]
            if dm.arenas.decls.has_signature(pd_i):
                var ps_i = dm.arenas.decls.get_signature(pd_i).type_id
                if _is_type_kind_bound_tid(dm, ps_i) or _is_origin_kind_tid(
                    dm, ps_i
                ):
                    return (False, False, DeclId.INVALID)
            var ptc = pre_align_param(pt_r, dm.arenas.types)
            if ptc.is_valid() and Int(ptc.raw) < Int(dm.arenas.types.count()):
                return (True, False, pd_i)
            return (False, False, DeclId.INVALID)
        case _:
            return (False, False, DeclId.INVALID)


def _concrete_value_pes_equal(
    dm: DeclMaterializer, pe1: ParamExprId, pe2: ParamExprId
) -> Bool:
    if pe1 == pe2:
        return True
    if case .some(i1) = _ov_unwrap_int_pe(dm, pe1):
        if case .some(i2) = _ov_unwrap_int_pe(dm, pe2):
            return i1 == i2
    if case .some(d1) = _ov_unwrap_dtype_pe(dm, pe1):
        if case .some(d2) = _ov_unwrap_dtype_pe(dm, pe2):
            return d1 == d2
    if (
        pe1.is_valid()
        and pe2.is_valid()
        and Int(pe1.raw) < len(dm.arenas.param_exprs.nodes)
        and Int(pe2.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        match dm.arenas.param_exprs.nodes[Int(pe1.raw)]:
            case .value(.bool_val(b1)):
                if case .value(.bool_val(b2)) = dm.arenas.param_exprs.nodes[
                    Int(pe2.raw)
                ]:
                    return b1 == b2
            case .value(.string_val(s1)):
                if case .value(.string_val(s2)) = dm.arenas.param_exprs.nodes[
                    Int(pe2.raw)
                ]:
                    return s1 == s2
            case .value(.float_val(f1, _)):
                if case .value(.float_val(f2, _)) = dm.arenas.param_exprs.nodes[
                    Int(pe2.raw)
                ]:
                    return f1 == f2
            case _:
                pass
    return False


def _try_match_tuple_type_to_tuple_struct(
    tup_tid: TypeId,
    st_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    """True when `tup_tid` is `TypeKind.tuple_type(E0, ..., Ek)` and `st_tid`
    is `std.builtin.tuple.Tuple[T0, ..., Tk]` with every `Ei` unifying with or
    implicitly converting to `Ti`."""
    var tc = pre_align_param(tup_tid, dm.arenas.types)
    var sc = pre_align_param(st_tid, dm.arenas.types)
    if (
        not tc.is_valid()
        or not sc.is_valid()
        or Int(tc.raw) >= Int(dm.arenas.types.count())
        or Int(sc.raw) >= Int(dm.arenas.types.count())
    ):
        return False
    var tspan: SliceSpan
    if case .tuple_type(ts) = dm.arenas.types.get(tc).kind:
        tspan = ts
    else:
        return False
    var st_pair = _extract_struct_type_and_params(dm.arenas.types, sc)
    if not st_pair:
        return False
    var sd_u = unwrap_import_decl_fast(dm, st_pair.value()[0])
    if (
        not dm.arenas.decls.is_valid_id(sd_u)
        or not dm.is_std_package_decl(sd_u)
        or not dm.arenas.std_symbols.is_kind_or_unmounted_mock(
            sd_u,
            dm.arenas.decls,
            dm.arenas.interner,
            StdSymbolKind.tuple,
        )
    ):
        return False
    var st_pv = dm.arenas.types.param_slice_view(st_pair.value()[1])
    var st_elems = List[TypeId]()
    for pi in range(len(st_pv)):
        var pe = st_pv[pi]
        if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
            continue
        match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
            case .value(.param_list_val(_, pl_sp)):
                var pl_av = dm.arenas.param_exprs._snapshot_args(pl_sp)
                for pli in range(len(pl_av)):
                    var ppe = pl_av[pli]
                    if ppe.is_valid() and Int(ppe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(ppe.raw)]:
                            case .value(.type_val(et)) | .value(
                                .singleton_val(et)
                            ) | .type_param(et, _):
                                st_elems.append(et)
                            case _:
                                return False
            case .value(.type_val(et)) | .value(
                .singleton_val(et)
            ) | .type_param(et, _):
                st_elems.append(et)
            case _:
                return False
    var tv = dm.arenas.types.type_slice_view(tspan)
    if len(tv) != len(st_elems):
        return False
    var tt_elems = List[TypeId](capacity=len(tv))
    for i in range(len(tv)):
        tt_elems.append(tv[i])
    for i in range(len(tt_elems)):
        if solver.unify(dm, tt_elems[i], st_elems[i]):
            continue
        var elem_cv = CValue(
            tt_elems[i], OriginId.INVALID, ValueCategory.rvalue, False, None
        )
        if not _can_implicitly_convert_flag(
            elem_cv, st_elems[i], solver, dm, diag, span
        ):
            return False
    return True


def find_common_type_with_diag(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    val1: CValue,
    val2: CValue,
    contextual_type: TypeId,
    span: FileSpan,
) -> Tuple[Optional[TypeId], DiagId]:
    """Exact 6-step `find_common_type` cascade (`05` §4.1:428-438)."""
    var t1 = val1.type_id
    var t2 = val2.type_id
    if dm.arenas.types.is_error_type(t1):
        var ed1 = DiagId.INVALID
        if case .error_type(d1) = dm.arenas.types.get(t1).kind:
            ed1 = d1
        if not ed1.is_valid():
            ed1 = diag.emit(
                "incompatible-conditional-branches",
                span,
                "incompatible conditional branch type",
            )
        return (None, ed1)
    if dm.arenas.types.is_error_type(t2):
        var ed2 = DiagId.INVALID
        if case .error_type(d2) = dm.arenas.types.get(t2).kind:
            ed2 = d2
        if not ed2.is_valid():
            ed2 = diag.emit(
                "incompatible-conditional-branches",
                span,
                "incompatible conditional branch type",
            )
        return (None, ed2)

    # Step 1: Canonical equality (`unify_types`)
    if solver.unify(dm, t1, t2):
        return (t1, DiagId.INVALID)

    # Step 2: First-level type expressions -> `merge_two_metatype_bounds`
    if _is_meta_type_val(dm, t1) and _is_meta_type_val(dm, t2):
        var merged = merge_two_metatype_bounds(
            dm, diag, solver.eval_ctx, solver.m4, t1, t2, span
        )
        if merged.is_valid() and not dm.arenas.types.is_error_type(merged):
            return (merged, DiagId.INVALID)

    # Step 2b: Origin-union merge for `Span` / `Pointer` / `StringSpan` / `StringSlice` (`__merge_with__`)
    var t1_c = pre_align_param(
        resolve_type_projection_sema(t1, solver, dm, diag, span),
        dm.arenas.types,
    )
    var t2_c = pre_align_param(
        resolve_type_projection_sema(t2, solver, dm, diag, span),
        dm.arenas.types,
    )
    if solver.deferred_ctx.can_declare_implicit:
        if (
            t1_c == dm.arenas.types.type_type()
            and t2_c != dm.arenas.types.type_type()
        ):
            return (t2_c, DiagId.INVALID)
        if (
            t2_c == dm.arenas.types.type_type()
            and t1_c != dm.arenas.types.type_type()
        ):
            return (t1_c, DiagId.INVALID)
    if case .some(st1) = _extract_struct_type_and_params(dm.arenas.types, t1_c):
        if case .some(st2) = _extract_struct_type_and_params(
            dm.arenas.types, t2_c
        ):
            var sd1_u = unwrap_import_decl_fast(dm, st1[0])
            var sd2_u = unwrap_import_decl_fast(dm, st2[0])
            if sd1_u == sd2_u and dm.arenas.decls.is_valid_id(sd1_u):
                var sd1_k = (
                    dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                        sd1_u, dm.arenas.decls, dm.arenas.interner
                    ) if dm.is_std_package_decl(sd1_u) else StdSymbolKind.none
                )
                if (
                    sd1_k == StdSymbolKind.span
                    or sd1_k == StdSymbolKind.pointer
                    or sd1_k == StdSymbolKind.string_span
                ):
                    var p1v = dm.arenas.types.param_slice_view(st1[1])
                    var p2v = dm.arenas.types.param_slice_view(st2[1])
                    var elem1 = TypeId.INVALID
                    var elem2 = TypeId.INVALID
                    for pi in range(len(p1v)):
                        var pe = unwrap_upcast_downcast_pe(dm, p1v[pi])
                        if pe.is_valid() and Int(pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                                case .value(.type_val(tv)) | .type_param(tv, _):
                                    elem1 = tv
                                    break
                                case _:
                                    pass
                    for pi in range(len(p2v)):
                        var pe = unwrap_upcast_downcast_pe(dm, p2v[pi])
                        if pe.is_valid() and Int(pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                                case .value(.type_val(tv)) | .type_param(tv, _):
                                    elem2 = tv
                                    break
                                case _:
                                    pass
                    var elems_match = (sd1_k == StdSymbolKind.string_span) or (
                        elem1.is_valid()
                        and elem2.is_valid()
                        and solver.unify(dm, elem1, elem2)
                    )
                    if elems_match:
                        var p1v_m = dm.arenas.types.param_slice_view(st1[1])
                        var p2v_m = dm.arenas.types.param_slice_view(st2[1])
                        var b1 = (
                            extract_bool_from_pe(dm, p1v_m[0]) if len(p1v_m)
                            > 0 else None
                        )
                        if not b1:
                            var f1_imm = False
                            var f1_mut = False
                            for pi1 in range(len(p1v_m)):
                                var pe1 = p1v_m[pi1]
                                if pe1.is_valid() and Int(pe1.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .value(
                                        pv1
                                    ) = dm.arenas.param_exprs.nodes[
                                        Int(pe1.raw)
                                    ]:
                                        if case .some(
                                            o1
                                        ) = extract_origin_id_from_pval(
                                            pv1, dm
                                        ):
                                            if o1.is_valid() and Int(
                                                o1.raw
                                            ) < Int(dm.arenas.origins.count()):
                                                var m1o = dm.arenas.origins.mutability_of(
                                                    o1
                                                )
                                                if (
                                                    m1o
                                                    == OriginMutability.imm()
                                                ):
                                                    f1_imm = True
                                                elif (
                                                    m1o
                                                    == OriginMutability.mut()
                                                ):
                                                    f1_mut = True
                            if f1_imm and not f1_mut:
                                b1 = False
                            elif f1_mut and not f1_imm:
                                b1 = True
                        var b2 = (
                            extract_bool_from_pe(dm, p2v_m[0]) if len(p2v_m)
                            > 0 else None
                        )
                        if not b2:
                            var f2_imm = False
                            var f2_mut = False
                            for pi2 in range(len(p2v_m)):
                                var pe2 = p2v_m[pi2]
                                if pe2.is_valid() and Int(pe2.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .value(
                                        pv2
                                    ) = dm.arenas.param_exprs.nodes[
                                        Int(pe2.raw)
                                    ]:
                                        if case .some(
                                            o2
                                        ) = extract_origin_id_from_pval(
                                            pv2, dm
                                        ):
                                            if o2.is_valid() and Int(
                                                o2.raw
                                            ) < Int(dm.arenas.origins.count()):
                                                var m2o = dm.arenas.origins.mutability_of(
                                                    o2
                                                )
                                                if (
                                                    m2o
                                                    == OriginMutability.imm()
                                                ):
                                                    f2_imm = True
                                                elif (
                                                    m2o
                                                    == OriginMutability.mut()
                                                ):
                                                    f2_mut = True
                            if f2_imm and not f2_mut:
                                b2 = False
                            elif f2_mut and not f2_imm:
                                b2 = True
                        if b1 and b2:
                            if b1.value() and not b2.value():
                                return (t2_c, DiagId.INVALID)
                            return (t1_c, DiagId.INVALID)
                        return (t1_c, DiagId.INVALID)
                elif solver.deferred_ctx.can_declare_implicit and (
                    is_symbolic_or_deferred_type(dm, t1_c)
                    or is_symbolic_or_deferred_type(dm, t2_c)
                ):
                    # Do NOT short-circuit when two same-struct types differ in a rigid
                    # type or value parameter (`List[T]` vs `List[Int]` / `List[U]`,
                    # `Fixed[N]` vs `Fixed[M]` / `Fixed[1]`, `SIMD[dt1, 1]` vs `SIMD[dt2, 1]`, T2-E10).
                    var has_rigid_param_conflict = False
                    var st_pspecs = dm.arenas.decls.get_param_specs(sd1_u)
                    if st_pspecs.is_empty() and dm.arenas.decls.has_signature(
                        sd1_u
                    ):
                        var st_sig_t = pre_align_param(
                            dm.arenas.decls.get_signature(sd1_u).type_id,
                            dm.arenas.types,
                        )
                        if st_sig_t.is_valid() and Int(st_sig_t.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .type_signature(ts_p) = dm.arenas.types.get(
                                st_sig_t
                            ).kind:
                                st_pspecs = ts_p
                    var st_is_origin_mut = sd1_k == StdSymbolKind.origin
                    var n_pchk = min(Int(st1[1].count), Int(st2[1].count))
                    var n_st_pspecs = Int(st_pspecs.count)
                    for pi_chk in range(n_pchk):
                        var pe1_c = unwrap_upcast_downcast_pe(
                            dm,
                            dm.arenas.types.param_slice_view(st1[1])[pi_chk],
                        )
                        var pe2_c = unwrap_upcast_downcast_pe(
                            dm,
                            dm.arenas.types.param_slice_view(st2[1])[pi_chk],
                        )
                        if pe1_c == pe2_c:
                            continue
                        var t1_el = _extract_rigid_type_param_from_pe(dm, pe1_c)
                        var t2_el = _extract_rigid_type_param_from_pe(dm, pe2_c)
                        if (
                            t1_el.is_valid()
                            and t2_el.is_valid()
                            and not solver.unify(dm, t1_el, t2_el)
                        ):
                            var t1_is_rigid_or_conc = False
                            var t2_is_rigid_or_conc = False
                            if Int(t1_el.raw) < Int(dm.arenas.types.count()):
                                match dm.arenas.types.get(t1_el).kind:
                                    case (
                                        .param_decl_type(_)
                                        | .param_index_type(_, _)
                                        | .struct_type(_, _)
                                        | .simd_type(_, _)
                                        | .tuple_type(_)
                                    ):
                                        t1_is_rigid_or_conc = True
                                    case _:
                                        pass
                            if Int(t2_el.raw) < Int(dm.arenas.types.count()):
                                match dm.arenas.types.get(t2_el).kind:
                                    case (
                                        .param_decl_type(_)
                                        | .param_index_type(_, _)
                                        | .struct_type(_, _)
                                        | .simd_type(_, _)
                                        | .tuple_type(_)
                                    ):
                                        t2_is_rigid_or_conc = True
                                    case _:
                                        pass
                            if t1_is_rigid_or_conc and t2_is_rigid_or_conc:
                                has_rigid_param_conflict = True
                                break
                        # Check rigid value-kind parameter conflicts (`Fixed[N]` vs `Fixed[M]` / `Fixed[1]`,
                        # `SIMD[dt1, 1]` vs `SIMD[dt2, 1]`), skipping Origin & mutability params.
                        if not st_is_origin_mut:
                            var slot_is_origin_or_mut = False
                            if pi_chk < n_st_pspecs:
                                var sp_chk = (
                                    dm.arenas.types.fn_param_slice_view(
                                        st_pspecs
                                    )[pi_chk]
                                )
                                var sp_nm = dm.arenas.interner.resolve_ref(
                                    sp_chk.name_sym
                                )
                                if (
                                    sp_nm == "mut"
                                    or sp_nm == "origin"
                                    or (
                                        sp_chk.passing == PassingKind.infer_only
                                        and "mut" in sp_nm
                                    )
                                    or _is_origin_kind_tid(dm, sp_chk.type_id)
                                ):
                                    slot_is_origin_or_mut = True
                            if not slot_is_origin_or_mut:
                                var vc1 = _classify_rigid_value_param_pe(
                                    dm,
                                    pe1_c,
                                    cursor.enclosing_decl,
                                    cursor.enclosing_type_decl,
                                )
                                var vc2 = _classify_rigid_value_param_pe(
                                    dm,
                                    pe2_c,
                                    cursor.enclosing_decl,
                                    cursor.enclosing_type_decl,
                                )
                                if (vc1[0] or vc1[1]) and (vc2[0] or vc2[1]):
                                    if (
                                        vc1[0]
                                        and vc2[0]
                                        and vc1[2].is_valid()
                                        and vc1[2] == vc2[2]
                                    ):
                                        continue
                                    if vc1[1] and vc2[1]:
                                        if _concrete_value_pes_equal(
                                            dm, pe1_c, pe2_c
                                        ):
                                            continue
                                    var proved_eq = False
                                    var eq_args: List[ParamExprId] = [
                                        pe1_c,
                                        pe2_c,
                                    ]
                                    var eq_pe = (
                                        dm.arenas.param_exprs.fold_param_op(
                                            ParamOpCode.eq,
                                            dm.arenas.param_exprs.push_args(
                                                ImmSpan(eq_args)
                                            ),
                                            dm.arenas.types.intern(
                                                TypeKind.mlir_int_type(1, False)
                                            ),
                                        )
                                    )
                                    if (
                                        prove_bool_expr(
                                            solver.eval_ctx,
                                            dm.arenas.types,
                                            dm.arenas.param_exprs,
                                            dm.arenas.origins,
                                            dm.arenas.traits,
                                            PValue.symbolic_param_expr(eq_pe),
                                        )
                                        == TriBool.yes
                                    ):
                                        proved_eq = True
                                    if not proved_eq:
                                        has_rigid_param_conflict = True
                                        break
                    if not has_rigid_param_conflict:
                        return (t1_c, DiagId.INVALID)

    # Step 3: `__merge_with__[other_type=...]`
    var m1 = _probe_merge_with_method(val1, t2, solver, dm, diag, span)
    var m2 = _probe_merge_with_method(val2, t1, solver, dm, diag, span)
    if m1 and m2:
        if solver.unify(dm, m1.value(), m2.value()):
            return (m1.value(), DiagId.INVALID)
        var did_m = diag.emit(
            "incompatible-conditional-branches",
            span,
            String(
                "conflicting '__merge_with__' results between '",
                _diag_type_name(dm, t1),
                "' and '",
                _diag_type_name(dm, t2),
                "'",
            ),
        )
        return (None, did_m)
    if m1:
        if _can_implicitly_convert_flag(
            val2, m1.value(), solver, dm, diag, span
        ):
            return (m1.value(), DiagId.INVALID)
        var did_m1 = diag.emit(
            "incompatible-conditional-branches",
            span,
            String(
                "value of type '",
                _diag_type_name(dm, t2),
                "' cannot convert to '__merge_with__' result '",
                _diag_type_name(dm, m1.value()),
                "'",
            ),
        )
        return (None, did_m1)
    if m2:
        if _can_implicitly_convert_flag(
            val1, m2.value(), solver, dm, diag, span
        ):
            return (m2.value(), DiagId.INVALID)
        var did_m2 = diag.emit(
            "incompatible-conditional-branches",
            span,
            String(
                "value of type '",
                _diag_type_name(dm, t1),
                "' cannot convert to '__merge_with__' result '",
                _diag_type_name(dm, m2.value()),
                "'",
            ),
        )
        return (None, did_m2)

    # Step 4: Contextual `expected_type`
    if contextual_type.is_valid():
        var ok1 = _can_implicitly_convert_flag(
            val1, contextual_type, solver, dm, diag, span
        )
        var ok2 = _can_implicitly_convert_flag(
            val2, contextual_type, solver, dm, diag, span
        )
        if ok1 and ok2:
            return (contextual_type, DiagId.INVALID)

    # P1-6: Unguided `IntLiteral` + `FloatLiteral` merge is ambiguous in Mojo 1.3
    var t1_is_intlit = False
    var t1_is_fltlit = False
    var t2_is_intlit = False
    var t2_is_fltlit = False
    if t1_c.is_valid() and Int(t1_c.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(t1_c).kind:
            case .pop_int_literal_type():
                t1_is_intlit = True
            case .pop_float_literal_type():
                t1_is_fltlit = True
            case .struct_type(sd1_r, _):
                var sd1 = unwrap_import_decl_fast(dm, sd1_r)
                if dm.arenas.decls.is_valid_id(sd1) and dm.is_std_package_decl(
                    sd1
                ):
                    var s1k = (
                        dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                            sd1, dm.arenas.decls, dm.arenas.interner
                        )
                    )
                    if s1k == StdSymbolKind.int_literal:
                        t1_is_intlit = True
                    elif s1k == StdSymbolKind.float_literal:
                        t1_is_fltlit = True
            case _:
                pass
    if t2_c.is_valid() and Int(t2_c.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(t2_c).kind:
            case .pop_int_literal_type():
                t2_is_intlit = True
            case .pop_float_literal_type():
                t2_is_fltlit = True
            case .struct_type(sd2_r, _):
                var sd2 = unwrap_import_decl_fast(dm, sd2_r)
                if dm.arenas.decls.is_valid_id(sd2) and dm.is_std_package_decl(
                    sd2
                ):
                    var s2k = (
                        dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                            sd2, dm.arenas.decls, dm.arenas.interner
                        )
                    )
                    if s2k == StdSymbolKind.int_literal:
                        t2_is_intlit = True
                    elif s2k == StdSymbolKind.float_literal:
                        t2_is_fltlit = True
            case _:
                pass
    if (t1_is_intlit and t2_is_fltlit) or (t1_is_fltlit and t2_is_intlit):
        var did_amb_lit = diag.emit(
            "incompatible-conditional-branches",
            span,
            String(
                "ambiguous merge: left value has type '",
                _diag_type_name(dm, t1),
                "' and right value has type '",
                _diag_type_name(dm, t2),
                "', and both convert to each other",
            ),
        )
        return (None, did_amb_lit)

    # Step 5: Asymmetric implicit conversion
    var c12 = _can_implicitly_convert_flag(val1, t2, solver, dm, diag, span)
    var c21 = _can_implicitly_convert_flag(val2, t1, solver, dm, diag, span)
    if c12 and not c21:
        return (t2, DiagId.INVALID)
    if c21 and not c12:
        return (t1, DiagId.INVALID)
    if c12 and c21:
        var did_amb = diag.emit(
            "incompatible-conditional-branches",
            span,
            String(
                "ambiguous conversion between '",
                _diag_type_name(dm, t1),
                "' and '",
                _diag_type_name(dm, t2),
                "'",
            ),
        )
        return (None, did_amb)

    # Step 6: Nonmaterializable target bridge
    var nm1 = resolve_nonmaterializable_target(solver, dm, diag, t1, span)
    var nm2 = resolve_nonmaterializable_target(solver, dm, diag, t2, span)
    if nm1.is_valid() and _can_implicitly_convert_flag(
        val2, nm1, solver, dm, diag, span
    ):
        return (nm1, DiagId.INVALID)
    if nm2.is_valid() and _can_implicitly_convert_flag(
        val1, nm2, solver, dm, diag, span
    ):
        return (nm2, DiagId.INVALID)

    # Step 6b: Tuple literal `tuple_type(E0, ...)` vs `std.Tuple[T0, ...]`
    if _try_match_tuple_type_to_tuple_struct(
        t2_c, t1_c, solver, dm, diag, span
    ):
        return (t1, DiagId.INVALID)
    if _try_match_tuple_type_to_tuple_struct(
        t1_c, t2_c, solver, dm, diag, span
    ):
        return (t2, DiagId.INVALID)

    # Failure
    var did_fail = diag.emit(
        "incompatible-conditional-branches",
        span,
        String(
            "value of type '",
            _diag_type_name(dm, t1),
            "' is not compatible with value of type '",
            _diag_type_name(dm, t2),
            "'",
        ),
    )
    return (None, did_fail)


def find_common_type(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    val1: CValue,
    val2: CValue,
    contextual_type: TypeId,
    span: FileSpan,
) -> Optional[TypeId]:
    """Exact 6-step `find_common_type` cascade (`05` §4.1:428-438)."""
    return find_common_type_with_diag(
        cursor, cf_ctx, solver, dm, diag, val1, val2, contextual_type, span
    )[0]


def _check_implicitly_copyable_type(
    tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TriBool:
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return TriBool.yes
    if is_nonmaterializable_literal_type(dm, ct):
        return TriBool.yes
    var ckind = dm.arenas.types.get(ct).kind
    match ckind:
        case (
            .mlir_int_type(_, _)
            | .mlir_index_type()
            | .none_type()
            | .never_type()
            | .meta_type(_)
            | .dtype_type()
            | .origin_type(_)
            | .pointer_type(_, _, _)
            | .fn_type(_, _, _, _)
        ):
            return TriBool.yes
        case .struct_type(sd_ic, psp_ic):
            var ic_decl = dm.arenas.std_symbols.primary_decl_for_kind(
                StdSymbolKind.implicitly_copyable
            )
            if not dm.arenas.decls.is_valid_id(ic_decl):
                ic_decl = lookup_std_or_prelude_struct(
                    StdSymbols.canonical_name(
                        StdSymbolKind.implicitly_copyable
                    ),
                    solver,
                    dm,
                    diag,
                    use_site,
                )
            if not dm.arenas.decls.is_valid_id(ic_decl):
                var ic_sym = dm.arenas.interner.intern(
                    StdSymbols.canonical_name(StdSymbolKind.implicitly_copyable)
                )
                var hits = dm.lookup_prelude_symbol(diag, ic_sym)
                if len(hits) == 0:
                    for di in range(Int(dm.arenas.decls.count())):
                        var d = DeclId(UInt32(di))
                        var e = dm.arenas.decls.get_entry(d).copy()
                        if (
                            e.name_sym == ic_sym
                            and e.kind == DeclKind.trait_decl
                        ):
                            ic_decl = d
                            break
                else:
                    ic_decl = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, hits[0], use_site
                    )
            if not dm.arenas.decls.is_valid_id(ic_decl):
                return TriBool.yes
            var ic_tr = dm.arenas.traits.intern_simple(ic_decl)
            var ic_tid = dm.arenas.types.intern(TypeKind.trait_type(ic_tr))
            var qres = check_trait_conformance_sema(
                dm, diag, solver.eval_ctx, ct, ic_tid, use_site
            )
            if (
                qres.verdict == TriBool.no
                and not psp_ic.is_empty()
                and is_symbolic_or_deferred_type(dm, ct)
                and dm.arenas.decls.is_valid_id(sd_ic)
                and dm.arenas.decls.get_entry(sd_ic).source_kind
                == DeclOriginSource.mojo_source
            ):
                if case .some(ic_ref) = dm.decl_ast_ref.find(sd_ic):
                    if dm.files.has_file(ic_ref[0]):
                        var ic_ai = dm.files.entries[Int(ic_ref[0].raw)].ast_idx
                        var ic_sk = (
                            dm.files.asts[Int(ic_ai)].get_stmt(ic_ref[1]).kind
                        )
                        if case .type_decl(ic_td_idx) = ic_sk:
                            var ic_tdecl = dm.files.asts[
                                Int(ic_ai)
                            ].get_type_decl(ic_td_idx)
                            var cview = dm.files.asts[
                                Int(ic_ai)
                            ].view_conformances(ic_tdecl.conformances)
                            for tri in range(len(cview)):
                                if (
                                    not cview[tri].is_negated
                                    and cview[tri].where_cond.is_valid()
                                ):
                                    var ctu = dm.files.asts[
                                        Int(ic_ai)
                                    ].unwrap_parens(cview[tri].trait_expr)
                                    if ctu.is_valid():
                                        var ctk = (
                                            dm.files.asts[Int(ic_ai)]
                                            .get_expr(ctu)
                                            .kind
                                        )
                                        if case .decl_ref(ctsym, _) = ctk:
                                            var ctk_s = StdSymbols.classify_sym(
                                                ctsym, dm.arenas.interner
                                            )[0]
                                            if (
                                                ctk_s
                                                == StdSymbolKind.implicitly_copyable
                                                or ctk_s
                                                == StdSymbolKind.trivial_register_passable
                                            ):
                                                return TriBool.unknown
            return qres.verdict
        case _:
            return TriBool.yes


def _is_trivially_copyable_and_deinitable_sema(
    tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    depth: Int = 0,
) -> Bool:
    """True when `tid` is known to be trivially copyable and trivially deinitable,
    making `global_constant[...]` eligible in `comptime-non-implicitly-copyable` hints
    (Mojo 1.3.0 `IREmitter.cpp:614-627`).
    """
    if depth > 6:
        return False
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .mlir_int_type(_, _)
            | .mlir_index_type()
            | .simd_type(_, _)
            | .none_type()
            | .never_type()
            | .dtype_type()
            | .origin_type(_)
            | .pointer_type(_, _, _)
        ):
            return True
        case .struct_type(sd_r, psp_r):
            var psp = psp_r
            var sd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, sd_r, use_site
            )
            if not dm.arenas.decls.is_valid_id(sd):
                return False
            # Must conform to `Copyable` and `Deinitable`.
            var copy_decl = lookup_std_or_prelude_struct(
                "Copyable", solver, dm, diag, use_site
            )
            if dm.arenas.decls.is_valid_id(copy_decl):
                var c_tr = dm.arenas.traits.intern_simple(copy_decl)
                var c_tid = dm.arenas.types.intern(TypeKind.trait_type(c_tr))
                if (
                    check_trait_conformance_sema(
                        dm, diag, solver.eval_ctx, ct, c_tid, use_site
                    ).verdict
                    != TriBool.yes
                ):
                    return False
            var deinit_decl = lookup_std_or_prelude_struct(
                "Deinitable", solver, dm, diag, use_site
            )
            if dm.arenas.decls.is_valid_id(deinit_decl):
                var d_tr = dm.arenas.traits.intern_simple(deinit_decl)
                var d_tid = dm.arenas.types.intern(TypeKind.trait_type(d_tr))
                if (
                    check_trait_conformance_sema(
                        dm, diag, solver.eval_ctx, ct, d_tid, use_site
                    ).verdict
                    != TriBool.yes
                ):
                    return False
            # Explicit `__unsafe_is_trivially_copyable` / `__unsafe_is_trivially_deinitable` overrides.
            if dm.arenas.decls.has_signature(sd):
                var ms = dm.arenas.decls.get_signature(sd).members_scope
                if ms.is_valid():
                    var copy_flag_sym = dm.arenas.interner.intern(
                        "__unsafe_is_trivially_copyable"
                    )
                    var deinit_flag_sym = dm.arenas.interner.intern(
                        "__unsafe_is_trivially_deinitable"
                    )
                    var exp_c_triv: Optional[Bool] = None
                    var exp_d_triv: Optional[Bool] = None
                    var chs = dm.arenas.scopes.lookup_local(ms, copy_flag_sym)
                    for hi in range(len(chs)):
                        var hd = chs[hi]
                        if dm.arenas.decls.is_valid_id(
                            hd
                        ) and dm.arenas.decls.has_body(hd):
                            if case .some(.bool_val(bv)) = (
                                dm.arenas.decls.get_body(hd).comptime_value
                            ):
                                exp_c_triv = bv
                                break
                    var dhs = dm.arenas.scopes.lookup_local(ms, deinit_flag_sym)
                    for hi in range(len(dhs)):
                        var hd = dhs[hi]
                        if dm.arenas.decls.is_valid_id(
                            hd
                        ) and dm.arenas.decls.has_body(hd):
                            if case .some(.bool_val(bv)) = (
                                dm.arenas.decls.get_body(hd).comptime_value
                            ):
                                exp_d_triv = bv
                                break
                    if exp_c_triv and not exp_c_triv.value():
                        return False
                    if exp_d_triv and not exp_d_triv.value():
                        return False
                    if (
                        exp_c_triv
                        and exp_c_triv.value()
                        and exp_d_triv
                        and exp_d_triv.value()
                    ):
                        return True
            if dm.is_std_package_decl(sd):
                var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    sd, dm.arenas.decls, dm.arenas.interner
                )
                if (
                    sk == StdSymbolKind.int_type
                    or sk == StdSymbolKind.uint_type
                    or sk == StdSymbolKind.bool_type
                    or StdSymbols.is_simd_or_scalar_kind(sk)
                    or sk == StdSymbolKind.dtype
                    or sk == StdSymbolKind.static_string
                    or sk == StdSymbolKind.string_span
                    or sk == StdSymbolKind.span
                    or sk == StdSymbolKind.pointer
                ):
                    return True
                if (
                    sk == StdSymbolKind.list
                    or sk == StdSymbolKind.dict
                    or sk == StdSymbolKind.set
                    or sk == StdSymbolKind.string
                    or sk == StdSymbolKind.deque
                    or sk == StdSymbolKind.owned_pointer
                    or sk == StdSymbolKind.arc_pointer
                ):
                    return False
                if sk == StdSymbolKind.array and not psp.is_empty():
                    var pv = dm.arenas.types.param_slice_view(psp)
                    if len(pv) >= 1:
                        var et = extract_type_from_pe(dm, pv[0])
                        if et.is_valid():
                            return _is_trivially_copyable_and_deinitable_sema(
                                et, solver, dm, diag, use_site, depth + 1
                            )
                    return False
            # User struct: check no custom `__deinit__`/`__del__` or copy ctor and check all fields.
            if not dm.arenas.decls.has_body(
                sd
            ) and not dm.active_decls.contains(sd):
                try:
                    _ = dm.materialize_decl_body(diag, sd, use_site)
                except:
                    pass
            if not dm.arenas.decls.has_body(sd):
                return False
            var chv = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_body(sd).child_decls
            )
            var field_tids = List[TypeId]()
            for ci in range(len(chv)):
                var cd = chv[ci]
                if not dm.arenas.decls.is_valid_id(cd):
                    continue
                var ce = dm.arenas.decls.get_entry(cd).copy()
                if ce.kind == DeclKind.fn_decl:
                    var fnm = dm.arenas.interner.resolve_ref(ce.name_sym)
                    if (
                        fnm == "__deinit__"
                        or fnm == "__del__"
                        or fnm == "__copyinit__"
                    ):
                        return False
                    if fnm == "__init__" and dm.arenas.decls.has_signature(cd):
                        var csig = dm.arenas.decls.get_signature(cd).type_id
                        if case .some(cunp) = _unpack_fn_or_generator_sig(
                            dm.arenas.types,
                            pre_align_param(csig, dm.arenas.types),
                        ):
                            var fargs = _snapshot_fn_params(
                                dm.arenas.types, cunp[1]
                            )
                            for fai in range(len(fargs)):
                                if (
                                    dm.arenas.interner.resolve_ref(
                                        fargs[fai].name_sym
                                    )
                                    == "copy"
                                ):
                                    return False
                elif ce.kind == DeclKind.field_decl:
                    if dm.arenas.decls.has_signature(cd):
                        field_tids.append(
                            dm.arenas.decls.get_signature(cd).type_id
                        )
            for fi in range(len(field_tids)):
                if not _is_trivially_copyable_and_deinitable_sema(
                    field_tids[fi], solver, dm, diag, use_site, depth + 1
                ):
                    return False
            return True
        case _:
            return False


def _emit_comptime_non_implicitly_copyable_diag(
    tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> DiagId:
    """Emits `comptime-non-implicitly-copyable` and attaches Mojo 1.3.0 `global_constant`
    note when `tid` is trivially copyable and trivially deinitable (`IREmitter.cpp:614`).
    """
    var did = diag.emit(
        "comptime-non-implicitly-copyable",
        span,
        String(
            "cannot implicitly materialize comptime value of type '",
            _diag_type_name(dm, tid),
            "' without 'ImplicitlyCopyable'; use 'materialize[...]'",
        ),
    )
    if _is_trivially_copyable_and_deinitable_sema(tid, solver, dm, diag, span):
        diag.add_note(
            did,
            span,
            (
                "or use 'global_constant' to materialize into global constant"
                " memory"
            ),
        )
    return did


def _collect_free_runtime_vars_in_expr(
    ast: FileAstArena,
    expr: ExprId,
    bound_syms: Set[UInt32],
    cursor: InferCursor,
    dm: DeclMaterializer,
    mut free_out: List[Tuple[UInt32, FileSpan]],
    mut seen_syms: Set[UInt32],
    depth: Int = 0,
):
    if depth > 64 or not expr.is_valid():
        return
    var node = ast.get_expr(expr)
    match node.kind:
        case .decl_ref(sym, _):
            var su: UInt32 = sym
            if su != 0 and su not in bound_syms and su not in seen_syms:
                if (
                    su in cursor.local_sym_decls
                    or su in cursor.local_sym_cvalues
                ):
                    var is_ct_local = False
                    if case .some(scv) = cursor.local_sym_cvalues.find(su):
                        if scv.is_comptime:
                            is_ct_local = True
                    elif case .some(sd) = cursor.local_sym_decls.find(su):
                        if case .some(dcv) = cursor.local_cvalues.find(sd):
                            if dcv.is_comptime:
                                is_ct_local = True
                        elif (
                            dm.arenas.decls.is_valid_id(sd)
                            and dm.arenas.decls.get_entry(sd).kind
                            == DeclKind.alias_decl
                        ):
                            is_ct_local = True
                    if not is_ct_local:
                        seen_syms.add(su)
                        free_out.append((su, node.span))
                else:
                    var hits = dm.arenas.scopes.lookup_lexical(cursor.scope, su)
                    if len(hits) > 0:
                        var d = hits[0]
                        if dm.arenas.decls.is_valid_id(d):
                            var e = dm.arenas.decls.get_entry(d).copy()
                            if (
                                e.kind == DeclKind.var_decl
                                and d in cursor.local_cvalues
                            ):
                                if case .some(dcv) = cursor.local_cvalues.find(
                                    d
                                ):
                                    if not dcv.is_comptime:
                                        seen_syms.add(su)
                                        free_out.append((su, node.span))
        case .paren(inner):
            _collect_free_runtime_vars_in_expr(
                ast,
                inner,
                bound_syms,
                cursor,
                dm,
                free_out,
                seen_syms,
                depth + 1,
            )
        case .unary_op(_, inner):
            _collect_free_runtime_vars_in_expr(
                ast,
                inner,
                bound_syms,
                cursor,
                dm,
                free_out,
                seen_syms,
                depth + 1,
            )
        case .binary_op(_, lhs, rhs):
            _collect_free_runtime_vars_in_expr(
                ast, lhs, bound_syms, cursor, dm, free_out, seen_syms, depth + 1
            )
            _collect_free_runtime_vars_in_expr(
                ast, rhs, bound_syms, cursor, dm, free_out, seen_syms, depth + 1
            )
        case .if_else(t_e, c_e, e_e):
            _collect_free_runtime_vars_in_expr(
                ast, c_e, bound_syms, cursor, dm, free_out, seen_syms, depth + 1
            )
            _collect_free_runtime_vars_in_expr(
                ast, t_e, bound_syms, cursor, dm, free_out, seen_syms, depth + 1
            )
            _collect_free_runtime_vars_in_expr(
                ast, e_e, bound_syms, cursor, dm, free_out, seen_syms, depth + 1
            )
        case .call(callee, args_span):
            _collect_free_runtime_vars_in_expr(
                ast,
                callee,
                bound_syms,
                cursor,
                dm,
                free_out,
                seen_syms,
                depth + 1,
            )
            var av = ast.view_call_args(args_span)
            for i in range(len(av)):
                _collect_free_runtime_vars_in_expr(
                    ast,
                    av[i].value,
                    bound_syms,
                    cursor,
                    dm,
                    free_out,
                    seen_syms,
                    depth + 1,
                )
        case .subscript(base, args_span):
            _collect_free_runtime_vars_in_expr(
                ast,
                base,
                bound_syms,
                cursor,
                dm,
                free_out,
                seen_syms,
                depth + 1,
            )
            var av = ast.view_call_args(args_span)
            for i in range(len(av)):
                _collect_free_runtime_vars_in_expr(
                    ast,
                    av[i].value,
                    bound_syms,
                    cursor,
                    dm,
                    free_out,
                    seen_syms,
                    depth + 1,
                )
        case .attr_ref(base, msym, _):
            var mname_cap = dm.arenas.interner.resolve_ref(msym)
            if (
                mname_cap == "dtype"
                or mname_cap == "length"
                or mname_cap == "size"
                or mname_cap == "element_type"
            ):
                var bu_cap = ast.unwrap_parens(base)
                if bu_cap.is_valid():
                    if case .decl_ref(bsym_cap, _) = ast.get_expr(bu_cap).kind:
                        if case .some(bcv_cap) = cursor.local_sym_cvalues.find(
                            bsym_cap
                        ):
                            var bt_cap = pre_align_param(
                                bcv_cap.type_id, dm.arenas.types
                            )
                            if bt_cap.is_valid() and Int(bt_cap.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                var is_ct_attr_base = False
                                if case .simd_type(_, _) = dm.arenas.types.get(
                                    bt_cap
                                ).kind:
                                    is_ct_attr_base = True
                                elif case .struct_type(
                                    bsd_cap, _
                                ) = dm.arenas.types.get(bt_cap).kind:
                                    var bsk_cap = (
                                        dm.arenas.std_symbols.kind_of_decl(
                                            unwrap_import_decl_fast(dm, bsd_cap)
                                        )
                                    )
                                    if (
                                        bsk_cap == StdSymbolKind.simd
                                        or bsk_cap == StdSymbolKind.scalar
                                        or bsk_cap == StdSymbolKind.array
                                        or bsk_cap == StdSymbolKind.span
                                    ):
                                        is_ct_attr_base = True
                                if is_ct_attr_base:
                                    return
            _collect_free_runtime_vars_in_expr(
                ast,
                base,
                bound_syms,
                cursor,
                dm,
                free_out,
                seen_syms,
                depth + 1,
            )
        case .tuple_lit(espan) | .list_lit(espan):
            var ev = ast.view_expr_ids(espan)
            for i in range(len(ev)):
                _collect_free_runtime_vars_in_expr(
                    ast,
                    ev[i],
                    bound_syms,
                    cursor,
                    dm,
                    free_out,
                    seen_syms,
                    depth + 1,
                )
        case .lambda_expr(lam_sig_idx, lam_body):
            var lsig = ast.get_fn_sig(lam_sig_idx)
            var lam_bound = bound_syms.copy()
            var lav = ast.view_params(lsig.args)
            for i in range(len(lav)):
                if lav[i].name_sym != 0:
                    lam_bound.add(lav[i].name_sym)
            var lcv = ast.view_captures(lsig.captures)
            for i in range(len(lcv)):
                var lcsym = lcv[i].name_sym
                if (
                    lcsym != 0
                    and lcsym not in bound_syms
                    and lcsym not in seen_syms
                    and (
                        lcsym in cursor.local_sym_decls
                        or lcsym in cursor.local_sym_cvalues
                    )
                ):
                    seen_syms.add(lcsym)
                    free_out.append((lcsym, lcv[i].span))
            _collect_free_runtime_vars_in_expr(
                ast,
                lam_body,
                lam_bound,
                cursor,
                dm,
                free_out,
                seen_syms,
                depth + 1,
            )
        case _:
            pass


def _collect_free_runtime_vars_in_stmts(
    ast: FileAstArena,
    stmts_span: SliceSpan,
    mut bound_syms: Set[UInt32],
    cursor: InferCursor,
    dm: DeclMaterializer,
    mut free_out: List[Tuple[UInt32, FileSpan]],
    mut seen_syms: Set[UInt32],
    depth: Int = 0,
):
    if depth > 64:
        return
    var sv = ast.view_stmt_ids(stmts_span)
    var stmts = List[StmtId](capacity=len(sv))
    for i in range(len(sv)):
        stmts.append(sv[i])
    for i in range(len(stmts)):
        var sk = ast.get_stmt(stmts[i]).kind
        match sk:
            case .var_decl(_, tgt, _, init_e, _):
                if init_e.is_valid():
                    _collect_free_runtime_vars_in_expr(
                        ast,
                        init_e,
                        bound_syms,
                        cursor,
                        dm,
                        free_out,
                        seen_syms,
                        depth + 1,
                    )
                var t_syms = List[Tuple[UInt32, FileSpan]]()
                _collect_ast_target_syms(ast, tgt, t_syms)
                for ti in range(len(t_syms)):
                    bound_syms.add(t_syms[ti][0])
            case .return_stmt(re) | .raise_stmt(re) | .expr_stmt(
                re
            ) | .del_stmt(re) | .yield_stmt(re):
                if re.is_valid():
                    _collect_free_runtime_vars_in_expr(
                        ast,
                        re,
                        bound_syms,
                        cursor,
                        dm,
                        free_out,
                        seen_syms,
                        depth + 1,
                    )
            case .if_stmt(arms_span, else_span, is_ct_if):
                var av = ast.view_if_arms(arms_span)
                for ai in range(len(av)):
                    if not is_ct_if:
                        var cv = ast.view_cond_clauses(av[ai].clauses)
                        for ci in range(len(cv)):
                            if cv[ci].expr.is_valid():
                                _collect_free_runtime_vars_in_expr(
                                    ast,
                                    cv[ci].expr,
                                    bound_syms,
                                    cursor,
                                    dm,
                                    free_out,
                                    seen_syms,
                                    depth + 1,
                                )
                    _collect_free_runtime_vars_in_stmts(
                        ast,
                        av[ai].body,
                        bound_syms,
                        cursor,
                        dm,
                        free_out,
                        seen_syms,
                        depth + 1,
                    )
                _collect_free_runtime_vars_in_stmts(
                    ast,
                    else_span,
                    bound_syms,
                    cursor,
                    dm,
                    free_out,
                    seen_syms,
                    depth + 1,
                )
            case .while_stmt(clauses_span, body_span, else_span):
                var cv = ast.view_cond_clauses(clauses_span)
                for ci in range(len(cv)):
                    if cv[ci].expr.is_valid():
                        _collect_free_runtime_vars_in_expr(
                            ast,
                            cv[ci].expr,
                            bound_syms,
                            cursor,
                            dm,
                            free_out,
                            seen_syms,
                            depth + 1,
                        )
                _collect_free_runtime_vars_in_stmts(
                    ast,
                    body_span,
                    bound_syms,
                    cursor,
                    dm,
                    free_out,
                    seen_syms,
                    depth + 1,
                )
                _collect_free_runtime_vars_in_stmts(
                    ast,
                    else_span,
                    bound_syms,
                    cursor,
                    dm,
                    free_out,
                    seen_syms,
                    depth + 1,
                )
            case .for_stmt(tgt, it_e, bspan, espan, _):
                _collect_free_runtime_vars_in_expr(
                    ast,
                    it_e,
                    bound_syms,
                    cursor,
                    dm,
                    free_out,
                    seen_syms,
                    depth + 1,
                )
                var f_syms = List[Tuple[UInt32, FileSpan]]()
                _collect_ast_target_syms(ast, tgt, f_syms)
                for fi in range(len(f_syms)):
                    bound_syms.add(f_syms[fi][0])
                _collect_free_runtime_vars_in_stmts(
                    ast,
                    bspan,
                    bound_syms,
                    cursor,
                    dm,
                    free_out,
                    seen_syms,
                    depth + 1,
                )
                _collect_free_runtime_vars_in_stmts(
                    ast,
                    espan,
                    bound_syms,
                    cursor,
                    dm,
                    free_out,
                    seen_syms,
                    depth + 1,
                )
            case .def_decl(sub_dd_idx):
                var sub_dd = ast.get_def_decl(sub_dd_idx)
                if sub_dd.name_sym != 0:
                    bound_syms.add(sub_dd.name_sym)
                var sub_bound = bound_syms.copy()
                var sav = ast.view_params(sub_dd.sig.args)
                for i in range(len(sav)):
                    if sav[i].name_sym != 0:
                        sub_bound.add(sav[i].name_sym)
                var scv = ast.view_captures(sub_dd.sig.captures)
                for i in range(len(scv)):
                    var scsym = scv[i].name_sym
                    if (
                        scsym != 0
                        and scsym not in bound_syms
                        and scsym not in seen_syms
                        and (
                            scsym in cursor.local_sym_decls
                            or scsym in cursor.local_sym_cvalues
                        )
                    ):
                        seen_syms.add(scsym)
                        free_out.append((scsym, scv[i].span))
                _collect_free_runtime_vars_in_stmts(
                    ast,
                    sub_dd.body,
                    sub_bound,
                    cursor,
                    dm,
                    free_out,
                    seen_syms,
                    depth + 1,
                )
            case .comptime_decl(cd_idx):
                var cd = ast.get_comptime_decl(cd_idx)
                if cd.name_sym != 0:
                    bound_syms.add(cd.name_sym)
            case _:
                pass


def _outer_binding_is_immutable_def(
    cursor: InferCursor, dm: DeclMaterializer, sym: UInt32
) -> Bool:
    """True when outer binding `sym` is immutable in `cursor` (respecting shadowing
    when `local_sym_decls` resolves to a newer mutable local `DeclId`).
    """
    if sym == 0:
        return False
    var outer_d = cursor.local_sym_decls.find(sym).or_else(DeclId.INVALID)
    if outer_d.is_valid():
        if (
            outer_d in cursor.immutable_locals
            or outer_d in cursor.imm_capture_decls
        ):
            return True
        if case .some(lcv) = cursor.local_cvalues.find(outer_d):
            return not is_mutable_lvalue_cvalue(dm, lcv)
    if sym in cursor.imm_capture_syms:
        return True
    if case .some(scv) = cursor.local_sym_cvalues.find(sym):
        return not is_mutable_lvalue_cvalue(dm, scv)
    return False


def _check_nested_def_captures(
    mut cursor: InferCursor,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    fn_decl: DeclId,
    dd_idx: UInt32,
    fn_scope: ScopeId,
    mut is_thin_out: Bool,
    mut cap_origins_out: SliceSpan,
) -> Optional[DiagId]:
    cap_origins_out = SliceSpan.EMPTY
    if not _has_ast(cursor, dm):
        return None
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var dd = ast.get_def_decl(dd_idx)
    var bound = Set[UInt32]()
    var pv = ast.view_params(dd.sig.params)
    for i in range(len(pv)):
        if pv[i].name_sym != 0:
            bound.add(pv[i].name_sym)
    var av = ast.view_params(dd.sig.args)
    for i in range(len(av)):
        if av[i].name_sym != 0:
            bound.add(av[i].name_sym)

    var cap_items = List[AstCaptureItem]()
    var cv = ast.view_captures(dd.sig.captures)
    for i in range(len(cv)):
        cap_items.append(cv[i])
        if cv[i].name_sym != 0:
            bound.add(cv[i].name_sym)

    var free_vars = List[Tuple[UInt32, FileSpan]]()
    var seen = Set[UInt32]()
    _collect_free_runtime_vars_in_stmts(
        ast, dd.body, bound, cursor, dm, free_vars, seen
    )

    if len(cap_items) == 0 and len(free_vars) == 0:
        is_thin_out = True
        return None

    is_thin_out = False
    if not dd.sig.has_capture_list and len(free_vars) > 0:
        var vname = String(dm.arenas.interner.resolve_ref(free_vars[0][0]))
        var did = diag.emit(
            "cannot-infer-capture-convention",
            free_vars[0][1] if free_vars[0][1].file.is_valid() else dd.span,
            String(
                "Could not infer capture convention of the captured value '",
                vname,
                "'",
            ),
        )
        return did

    # Validate explicit capture items & `{mut}` default capture on immutable outer bindings
    for ci in range(len(cap_items)):
        var cap = cap_items[ci]
        var wants_mut = cap.convention == AstCaptureConv.mut or (
            cap.convention == AstCaptureConv.unspecified
            and dd.sig.default_capture == AstCaptureConv.mut
        )
        if wants_mut and cap.name_sym != 0:
            if _outer_binding_is_immutable_def(cursor, dm, cap.name_sym):
                var cname = String(dm.arenas.interner.resolve_ref(cap.name_sym))
                return diag.emit(
                    "E-MUTATE-IMMUTABLE",
                    cap.span if cap.span.file.is_valid() else dd.span,
                    String(
                        "cannot capture '",
                        cname,
                        "' by mut because it is immutable",
                    ),
                )
    if dd.sig.default_capture == AstCaptureConv.mut:
        for fi in range(len(free_vars)):
            var fsym = free_vars[fi][0]
            if fsym != 0 and _outer_binding_is_immutable_def(cursor, dm, fsym):
                var cname = String(dm.arenas.interner.resolve_ref(fsym))
                return diag.emit(
                    "E-MUTATE-IMMUTABLE",
                    free_vars[fi][1] if free_vars[fi][
                        1
                    ].file.is_valid() else dd.span,
                    String(
                        "cannot capture '",
                        cname,
                        "' by mut because it is immutable",
                    ),
                )
    var cap_infos = List[ClosureCaptureInfo]()
    var cap_set_elems = List[OriginSetElem]()
    var seen_cap_syms = Set[UInt32]()
    for ci in range(len(cap_items)):
        var csym = cap_items[ci].name_sym
        if csym == 0 or csym in seen_cap_syms:
            continue
        seen_cap_syms.add(csym)
        var cd = cursor.local_sym_decls.find(csym).or_else(DeclId.INVALID)
        var c_tid = TypeId.INVALID
        var c_oid = OriginId.INVALID
        if cd.is_valid():
            if case .some(lcv_r) = cursor.local_cvalues.find(cd):
                c_tid = lcv_r.type_id
                c_oid = lcv_r.origin
        if not c_tid.is_valid():
            if case .some(scv_r) = cursor.local_sym_cvalues.find(csym):
                c_tid = scv_r.type_id
                c_oid = scv_r.origin
        var cc = cap_items[ci].convention
        var eff_conv = ArgConvention.imm
        if cc == AstCaptureConv.mut:
            eff_conv = ArgConvention.mut
        elif cc == AstCaptureConv.var_copy or cc == AstCaptureConv.var_move:
            eff_conv = ArgConvention.owned_var
        elif cc == AstCaptureConv.ref_cap:
            eff_conv = ArgConvention.ref_arg
        elif cc == AstCaptureConv.unspecified:
            if dd.sig.default_capture == AstCaptureConv.mut:
                eff_conv = ArgConvention.mut
            elif (
                dd.sig.default_capture == AstCaptureConv.var_copy
                or dd.sig.default_capture == AstCaptureConv.var_move
            ):
                eff_conv = ArgConvention.owned_var
            elif dd.sig.default_capture == AstCaptureConv.ref_cap:
                var c_is_mut = False
                if cd.is_valid():
                    if case .some(lcv_r) = cursor.local_cvalues.find(cd):
                        c_is_mut = (
                            is_mutable_lvalue_cvalue(dm, lcv_r)
                            and cd not in cursor.immutable_locals
                        )
                elif case .some(scv_r) = cursor.local_sym_cvalues.find(csym):
                    c_is_mut = is_mutable_lvalue_cvalue(dm, scv_r)
                if c_is_mut:
                    eff_conv = ArgConvention.mut
        if not c_oid.is_valid() and cd.is_valid():
            var cm_f = (
                OriginMutability.mut() if eff_conv == ArgConvention.mut
                or eff_conv
                == ArgConvention.owned_var else OriginMutability.imm()
            )
            c_oid = dm.arenas.origins.intern_param_decl_ref(cd, cm_f)
        cap_infos.append(
            ClosureCaptureInfo(
                cd, csym, eff_conv, c_oid, c_tid, cap_items[ci].span
            )
        )
        if c_oid.is_valid() and eff_conv != ArgConvention.owned_var:
            var om_c = (
                OriginMutability.mut() if eff_conv
                == ArgConvention.mut else OriginMutability.imm()
            )
            cap_set_elems.append(OriginSetElem(om_c, c_oid))
    for fi in range(len(free_vars)):
        var fsym = free_vars[fi][0]
        if fsym == 0 or fsym in seen_cap_syms:
            continue
        seen_cap_syms.add(fsym)
        var fd = cursor.local_sym_decls.find(fsym).or_else(DeclId.INVALID)
        var f_tid = TypeId.INVALID
        var f_oid = OriginId.INVALID
        var f_is_mut = False
        if fd.is_valid():
            if case .some(lcv_r) = cursor.local_cvalues.find(fd):
                f_tid = lcv_r.type_id
                f_oid = lcv_r.origin
                f_is_mut = (
                    is_mutable_lvalue_cvalue(dm, lcv_r)
                    and fd not in cursor.immutable_locals
                )
        if not f_tid.is_valid():
            if case .some(scv_r) = cursor.local_sym_cvalues.find(fsym):
                f_tid = scv_r.type_id
                f_oid = scv_r.origin
                f_is_mut = is_mutable_lvalue_cvalue(dm, scv_r)
        var f_conv = ArgConvention.imm
        if dd.sig.default_capture == AstCaptureConv.mut:
            f_conv = ArgConvention.mut
        elif (
            dd.sig.default_capture == AstCaptureConv.var_copy
            or dd.sig.default_capture == AstCaptureConv.var_move
        ):
            f_conv = ArgConvention.owned_var
        elif (
            dd.sig.default_capture == AstCaptureConv.unspecified
            or dd.sig.default_capture == AstCaptureConv.ref_cap
        ) and f_is_mut:
            f_conv = ArgConvention.mut
        if not f_oid.is_valid() and fd.is_valid():
            var fm_f = (
                OriginMutability.mut() if f_conv == ArgConvention.mut
                or f_conv == ArgConvention.owned_var else OriginMutability.imm()
            )
            f_oid = dm.arenas.origins.intern_param_decl_ref(fd, fm_f)
        cap_infos.append(
            ClosureCaptureInfo(fd, fsym, f_conv, f_oid, f_tid, free_vars[fi][1])
        )
        if f_oid.is_valid() and f_conv != ArgConvention.owned_var:
            var om_f = (
                OriginMutability.mut() if f_conv
                == ArgConvention.mut else OriginMutability.imm()
            )
            cap_set_elems.append(OriginSetElem(om_f, f_oid))
    if not cursor.in_uvalue_probe and fn_decl.is_valid() and len(cap_infos) > 0:
        cursor.typed_info.closure_captures[fn_decl] = cap_infos^
    if len(cap_set_elems) > 0:
        cap_origins_out = dm.arenas.origins.intern_origin_set_elems(
            cap_set_elems
        )
    _ = fn_scope
    return None


def _is_explicit_imm_origin_type(
    tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    depth: Int = 0,
) -> Bool:
    if depth > 8 or not tid.is_valid():
        return False
    var ct = pre_align_param(
        unwrap_struct_generator_type(dm, tid), dm.arenas.types
    )
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    var tk = dm.arenas.types.get(ct).kind
    match tk:
        case .origin_type(om):
            if om == OriginMutability.imm():
                return True
            if case .parametric(mpe) = om:
                return _is_explicit_imm_origin_pe(
                    mpe, solver, dm, diag, span, depth + 1
                )
        case .struct_type(osd_raw, opsp):
            var osd = _unwrap_import_decl(dm, diag, osd_raw, span)
            if dm.arenas.decls.is_valid_id(osd):
                var ok = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    osd, dm.arenas.decls, dm.arenas.interner
                )
                if (
                    StdSymbols.is_imm_origin_kind(ok)
                    or ok == StdSymbolKind.static_origin
                ):
                    return True
                if (
                    ok == StdSymbolKind.origin
                    or ok == StdSymbolKind.any_origin
                    or ok == StdSymbolKind.untracked_origin
                ):
                    var opv = dm.arenas.types.param_slice_view(opsp)
                    var op_pes = List[ParamExprId](capacity=len(opv))
                    for oi in range(len(opv)):
                        op_pes.append(opv[oi])
                    for oi in range(len(op_pes)):
                        if _is_explicit_imm_origin_pe(
                            op_pes[oi], solver, dm, diag, span, depth + 1
                        ):
                            return True
        case _:
            pass
    return False


def _is_explicit_imm_origin_pe(
    pe: ParamExprId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    depth: Int = 0,
) -> Bool:
    if (
        depth > 8
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return False
    var pn = dm.arenas.param_exprs.nodes[Int(pe.raw)]
    match pn:
        case .value(.bool_val(bv)):
            return not bv
        case .value(.origin_val(ov)):
            return (
                ov.is_valid()
                and Int(ov.raw) < Int(dm.arenas.origins.count())
                and dm.arenas.origins.mutability_of(ov)
                == OriginMutability.imm()
            )
        case .value(.type_val(tv)) | .value(.singleton_val(tv)):
            return _is_explicit_imm_origin_type(
                tv, solver, dm, diag, span, depth + 1
            )
        case .value(.symbolic_param_expr(spe)):
            return _is_explicit_imm_origin_pe(
                spe, solver, dm, diag, span, depth + 1
            )
        case .value(.struct_val(sv_t, fspan)):
            if _is_explicit_imm_origin_type(
                sv_t, solver, dm, diag, span, depth + 1
            ):
                return True
            var fargs = dm.arenas.param_exprs._snapshot_args(fspan)
            for fi in range(len(fargs)):
                if _is_explicit_imm_origin_pe(
                    fargs[fi], solver, dm, diag, span, depth + 1
                ):
                    return True
        case .param_decl_ref(opd_raw, opt):
            var opd = _unwrap_import_decl(dm, diag, opd_raw, span)
            var eff_opt = opt
            if dm.arenas.decls.is_valid_id(opd):
                var ok = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    opd, dm.arenas.decls, dm.arenas.interner
                )
                if (
                    StdSymbols.is_imm_origin_kind(ok)
                    or ok == StdSymbolKind.static_origin
                ):
                    return True
                if not eff_opt.is_valid() and dm.arenas.decls.has_signature(
                    opd
                ):
                    eff_opt = dm.arenas.decls.get_signature(opd).type_id
            return _is_explicit_imm_origin_type(
                eff_opt, solver, dm, diag, span, depth + 1
            )
        case .param_index_ref(_, _, pt):
            return _is_explicit_imm_origin_type(
                pt, solver, dm, diag, span, depth + 1
            )
        case _:
            pass
    var _sp_tmp_ev_diag4 = diag.begin_spec_scope()
    var ev = eval_param_expr_with_inliner(
        pe,
        solver.eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        solver.inliner,
        diag,
        span,
        emit_div_zero_error=False,
    )
    diag.end_spec_scope_rollback(_sp_tmp_ev_diag4)
    if ev.kind != EvalOutcomeKind.error_poisoned:
        match ev.value:
            case .bool_val(bv):
                return not bv
            case .int_val(iv, itid):
                if itid.is_valid() and Int(itid.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .mlir_int_type(bw, _) = dm.arenas.types.get(
                        itid
                    ).kind:
                        if bw == 1:
                            return iv == 0
            case .origin_val(ov):
                return (
                    ov.is_valid()
                    and Int(ov.raw) < Int(dm.arenas.origins.count())
                    and dm.arenas.origins.mutability_of(ov)
                    == OriginMutability.imm()
                )
            case .type_val(tv) | .singleton_val(tv):
                return _is_explicit_imm_origin_type(
                    tv, solver, dm, diag, span, depth + 1
                )
            case .struct_val(sv_t, fspan):
                if _is_explicit_imm_origin_type(
                    sv_t, solver, dm, diag, span, depth + 1
                ):
                    return True
                var fargs = dm.arenas.param_exprs._snapshot_args(fspan)
                for fi in range(len(fargs)):
                    if _is_explicit_imm_origin_pe(
                        fargs[fi], solver, dm, diag, span, depth + 1
                    ):
                        return True
            case _:
                pass
    return False


def _nested_fn_where_has_later_shadow(
    fd: DeclId,
    dm: DeclMaterializer,
) -> Bool:
    """True when a nested `def` has a `where` clause referencing a symbol that is
    re-declared later inside the same enclosing function body (`f_nested_where` /
    `f_nested_ct_after` / `c2_where_ok`), so Phase 4 must apply declaration-order scoping.
    """
    if not dm.arenas.decls.is_valid_id(fd):
        return False
    var fe = dm.arenas.decls.get_entry(fd).copy()
    if fe.source_kind != DeclOriginSource.mojo_source:
        return False
    if not dm.arenas.decls.is_valid_id(fe.parent_decl):
        return False
    if dm.arenas.decls.get_entry(fe.parent_decl).kind != DeclKind.fn_decl:
        return False
    if not fe.scope.is_valid():
        return False
    var fref_opt = dm.decl_ast_ref.find(fd)
    if not fref_opt:
        return False
    var fref = fref_opt.value()
    var fid = fref[0]
    var sid = fref[1]
    if not dm.files.has_file(fid):
        return False
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return False
    ref ast = dm.files.asts[Int(ast_idx)]
    var sk = ast.get_stmt(sid).kind
    var dd_idx: UInt32
    if case .def_decl(idx_d) = sk:
        dd_idx = idx_d
    else:
        return False
    var dd = ast.get_def_decl(dd_idx)
    var wv = ast.view_constraints(dd.sig.where_clauses)
    if len(wv) == 0:
        return False
    var stack = List[ExprId](capacity=len(wv) * 4)
    for wi in range(len(wv)):
        if wv[wi].condition.is_valid():
            stack.append(wv[wi].condition)
    var where_syms = List[UInt32]()
    var seen_syms = Set[UInt32]()
    while len(stack) > 0:
        var cur = stack.pop()
        if not cur.is_valid():
            continue
        var ck = ast.get_expr(cur).kind
        match ck:
            case .decl_ref(sym, _):
                var sym_u: UInt32 = sym
                if sym_u != 0 and sym_u not in seen_syms:
                    seen_syms.add(sym_u)
                    where_syms.append(sym_u)
            case .paren(inner) | .unary_op(_, inner):
                stack.append(inner)
            case .binary_op(_, lhs, rhs):
                stack.append(lhs)
                stack.append(rhs)
            case .attr_ref(base, _, _):
                stack.append(base)
            case .if_else(t_e, c_e, e_e):
                stack.append(t_e)
                stack.append(c_e)
                stack.append(e_e)
            case .call(callee, args_sp) | .subscript(callee, args_sp):
                stack.append(callee)
                var av = ast.view_call_args(args_sp)
                for ai in range(len(av)):
                    stack.append(av[ai].value)
            case .chained_cmp(sp, _) | .tuple_lit(sp) | .list_lit(sp):
                var ev = ast.view_expr_ids(sp)
                for ei in range(len(ev)):
                    stack.append(ev[ei])
            case _:
                pass
    if len(where_syms) == 0:
        return False
    var cur_sc = fe.scope
    var depth = 0
    while cur_sc.is_valid() and depth < 8:
        ref snode = dm.arenas.scopes.get_node(cur_sc)
        if snode.owner_decl != fe.parent_decl:
            break
        for si in range(len(where_syms)):
            var hits = dm.arenas.scopes.lookup_local(cur_sc, where_syms[si])
            for hi in range(len(hits)):
                var d = hits[hi]
                if d != fd and dm.arenas.decls.is_valid_id(d):
                    var de = dm.arenas.decls.get_entry(d).copy()
                    if (
                        de.span.file == fe.span.file
                        and de.span.start_byte > fe.span.start_byte
                    ):
                        return True
        cur_sc = snode.parent
        depth += 1
    return False


def _align_direct_call_where_diag(
    mut os: OverloadSet,
    explicit_param_operands: List[CallOperand],
    runtime_arg_operands: List[CallOperand],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut res: OverloadResolutionResult,
    call_span: FileSpan,
):
    """Aligns `CallSyntax.direct_call` `where` diagnostics (`test_driver_phase4.mojo` vs
    `test_m4b_param_overload.mojo`):
    - `CallSyntax.method_call` / `type_call` keep `"unsatisfied-where"` (`Holder26b`, `PositiveBox`)
    - `CallSyntax.direct_call` maps `"unsatisfied-where"` (and single-arity `where` failures
      like `ovr_bad.mojo`) to `"where-violated"` (`TriBool.no`) or `"where-inconclusive"`
      (`TriBool.unknown`).
    """
    var is_static_method_call = False
    if not res.success and os.syntax == CallSyntax.method_call:
        var sdv = os.fn_decls.view(ImmSpan(solver.m4.decl_pool))
        if len(sdv) == 1:
            var sfd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, sdv[0], call_span
            )
            if dm.arenas.decls.is_valid_id(
                sfd
            ) and dm.arenas.decls.has_signature(sfd):
                if case .some(st_u) = _unpack_fn_or_generator_sig(
                    dm.arenas.types,
                    pre_align_param(
                        dm.arenas.decls.get_signature(sfd).type_id,
                        dm.arenas.types,
                    ),
                ):
                    if dm.arenas.types.fn_metadata(st_u[3]).is_static:
                        is_static_method_call = True
    if res.success or (
        os.syntax != CallSyntax.direct_call and not is_static_method_call
    ):
        return
    if not diag.has_record(res.primary_diag) or is_spec_diag_id(
        res.primary_diag
    ):
        return
    var rec_code = diag.records[Int(res.primary_diag.raw)].code
    if (
        rec_code != "unsatisfied-where"
        and rec_code != "where-inconclusive"
        and rec_code != "no-matching-overload"
    ):
        return

    # If any call operand is already poisoned, `res.primary_diag` belongs to
    # the inner failing expression; never align or discard it during outer-call
    # `where` probing.
    for rai in range(len(runtime_arg_operands)):
        match runtime_arg_operands[rai].value:
            case .error_val(_):
                return
            case .cvalue_idx(rcvi):
                if Int(rcvi) < len(solver.m4.cvalues):
                    if dm.arenas.types.is_error_type(
                        solver.m4.cvalues[Int(rcvi)].type_id
                    ):
                        return
            case _:
                pass
    for pai in range(len(explicit_param_operands)):
        match explicit_param_operands[pai].value:
            case .error_val(_):
                return
            case .cvalue_idx(pcvi):
                if Int(pcvi) < len(solver.m4.cvalues):
                    if dm.arenas.types.is_error_type(
                        solver.m4.cvalues[Int(pcvi)].type_id
                    ):
                        return
            case _:
                pass

    var dv = os.fn_decls.view(ImmSpan(solver.m4.decl_pool))
    var cands = List[DeclId](capacity=len(dv))
    for i in range(len(dv)):
        cands.append(dv[i])
    if len(cands) == 0:
        return

    # Probe candidates to find whether a candidate failed strictly on `where`
    # and determine whether it was `TriBool.no` vs `TriBool.unknown`.
    var resolver = OverloadResolver()
    var found_where_only = False
    var found_inconclusive = False
    var failed_cid = ConstraintId.INVALID
    for ci in range(len(cands)):
        var fd = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, cands[ci], call_span
        )
        if not dm.arenas.decls.is_valid_id(fd):
            continue
        var _sp_sub = diag.begin_spec_scope()
        var tok = solver.begin_trial(diag)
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
        var sub_res = resolver.resolve_call(
            sub_os,
            ImmSpan(explicit_param_operands),
            ImmSpan(runtime_arg_operands),
            solver,
            dm,
            diag,
            call_span,
            is_speculative=False,
        )
        # Inspect speculative records emitted during this single-candidate check
        var sub_did = sub_res.primary_diag
        var is_sub_where = False
        if not sub_res.success and diag.has_record(sub_did):
            var sub_code = diag.get_record(sub_did).code
            if (
                sub_code == "unsatisfied-where"
                or sub_code == "where-inconclusive"
            ):
                is_sub_where = True
        solver.rollback_trial(tok, diag)
        diag.end_spec_scope_rollback(_sp_sub)
        if is_sub_where:
            found_where_only = True
            # Check if candidate's where failure is inconclusive via ParamInf/discharge
            if dm.arenas.decls.has_signature(fd):
                var fsig = dm.arenas.decls.get_signature(fd).copy()
                if case .some(sig_tup) = _unpack_fn_or_generator_sig(
                    dm.arenas.types, fsig.type_id
                ):
                    var raw_pspecs = _snapshot_fn_params(
                        dm.arenas.types, sig_tup[0]
                    )
                    var pspecs = List[M3FnParamSpec](capacity=len(raw_pspecs))
                    for pi in range(len(raw_pspecs)):
                        var fp = raw_pspecs[pi]
                        var pm = ParamPassingMode.from_passing_kind(fp.passing)
                        pspecs.append(M3FnParamSpec(fp, pm))
                    var p_assign = assign_operands_to_pogs(
                        ImmSpan(pspecs),
                        ImmSpan(explicit_param_operands),
                        solver.m4,
                        solver.eval_ctx,
                        diag,
                        dm.arenas.interner,
                        call_span,
                        is_param_list=True,
                        is_speculative=True,
                    )
                    var sub_exprs = List[ParamExprId](capacity=len(pspecs))
                    var all_vals = True
                    for pi in range(len(pspecs)):
                        if pi < len(p_assign.explicit_vals):
                            if case .some(pv) = p_assign.explicit_vals[pi]:
                                sub_exprs.append(
                                    safe_intern_pvalue(dm, diag, pv, call_span)
                                )
                                continue
                        all_vals = False
                    if all_vals and len(sub_exprs) == len(pspecs):
                        var wc = dm.arenas.decls.constraints_view(
                            fsig.where_constraints
                        )
                        var repl = IndexParameterReplacer.full(
                            ImmSpan(sub_exprs)
                        )
                        var subst_cids = List[ConstraintId](capacity=len(wc))
                        for wi in range(len(wc)):
                            if dm.arenas.constraints.is_valid_id(wc[wi]):
                                var cn = dm.arenas.constraints.get(wc[wi])
                                var sp = repl.replace_expr(
                                    cn.proposition,
                                    dm.arenas.param_exprs,
                                    dm.arenas.types,
                                    dm.arenas.origins,
                                    dm.arenas.constraints,
                                    diag,
                                    call_span,
                                )
                                subst_cids.append(
                                    dm.arenas.constraints.intern(
                                        sp, cn.else_message_sym, cn.loc
                                    )
                                )
                        var f_frame = solver.eval_ctx.push_frame()
                        if os.self_result_type.is_valid():
                            if case .some(st_al) = (
                                _extract_struct_type_and_params(
                                    dm.arenas.types, os.self_result_type
                                )
                            ):
                                var sd_al = st_al[0]
                                if dm.arenas.decls.is_valid_id(
                                    sd_al
                                ) and dm.arenas.decls.has_signature(sd_al):
                                    var spdecls_al = (
                                        dm.arenas.decls.decl_ids_view(
                                            dm.arenas.decls.get_signature(
                                                sd_al
                                            ).param_decls
                                        )
                                    )
                                    var spv_al = (
                                        dm.arenas.types.param_slice_view(
                                            st_al[1]
                                        )
                                    )
                                    for spi_b in range(
                                        min(len(spdecls_al), len(spv_al))
                                    ):
                                        var spe_b = spv_al[spi_b]
                                        if spe_b.is_valid() and Int(
                                            spe_b.raw
                                        ) < len(dm.arenas.param_exprs.nodes):
                                            if case .value(spv_val) = (
                                                dm.arenas.param_exprs.nodes[
                                                    Int(spe_b.raw)
                                                ]
                                            ):
                                                solver.eval_ctx.bind_decl(
                                                    spdecls_al[spi_b], spv_val
                                                )
                        var fpdecls_al = dm.arenas.decls.decl_ids_view(
                            fsig.param_decls
                        )
                        for pi_b in range(
                            min(len(fpdecls_al), len(p_assign.explicit_vals))
                        ):
                            if case .some(pv_b) = p_assign.explicit_vals[pi_b]:
                                solver.eval_ctx.bind_decl(
                                    fpdecls_al[pi_b], pv_b
                                )
                        for sci_r in range(len(subst_cids)):
                            var sc_id = subst_cids[sci_r]
                            if dm.arenas.constraints.is_valid_id(sc_id):
                                var sc_n = dm.arenas.constraints.get(sc_id)
                                var res_p = (
                                    resolve_mojo_source_alias_refs_in_pe(
                                        dm, diag, sc_n.proposition
                                    )
                                )
                                if res_p != sc_n.proposition:
                                    subst_cids[
                                        sci_r
                                    ] = dm.arenas.constraints.intern(
                                        res_p,
                                        sc_n.else_message_sym,
                                        sc_n.loc,
                                    )
                        var w_tok = solver.eval_ctx.begin_speculative_diags()
                        var w_out = discharge_constraint_list(
                            ImmSpan(subst_cids),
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
                            allow_deferral=False,
                        )
                        solver.eval_ctx.discard_speculative_diags(w_tok, diag)
                        solver.eval_ctx.end_speculative_diags(
                            w_tok, diag, commit=False
                        )
                        solver.eval_ctx.pop_frame(f_frame)
                        if w_out.verdict == TriBool.unknown:
                            found_inconclusive = True
                            failed_cid = w_out.failed_constraint
                        elif w_out.failed_constraint.is_valid():
                            failed_cid = w_out.failed_constraint
            break

    if not found_where_only:
        if len(cands) == 1 and rec_code == "no-matching-overload":
            var idx_m = Int(res.primary_diag.raw)
            for nti in range(len(diag.records[idx_m].notes)):
                var nmsg = diag.records[idx_m].notes[nti].message
                if "could not infer required generic parameter" in nmsg:
                    diag.records[idx_m].code = String("missing-required-param")
                    break
                elif "unexpected keyword argument" in nmsg:
                    diag.records[idx_m].code = String(
                        "unexpected-keyword-param"
                    )
                    break
        return

    var idx = Int(res.primary_diag.raw)
    if not found_inconclusive:
        for nti in range(len(diag.records[idx].notes)):
            if "could not be proven" in diag.records[idx].notes[nti].message:
                found_inconclusive = True
                break
    if found_inconclusive:
        for nti in range(len(diag.records[idx].notes)):
            if "evaluated to False" in diag.records[idx].notes[nti].message:
                found_inconclusive = False
                break
    if len(cands) == 1:
        var fd_sh = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, cands[0], call_span
        )
        if _nested_fn_where_has_later_shadow(
            fd_sh, dm
        ) and dm.arenas.decls.has_signature(fd_sh):
            diag.is_discarded[idx] = True
            diag.is_committed[idx] = False
            var ret_sh = dm.arenas.types.none_type()
            var fs_sh = dm.arenas.decls.get_signature(fd_sh).copy()
            if case .some(st_sh) = _unpack_fn_or_generator_sig(
                dm.arenas.types,
                pre_align_param(fs_sh.type_id, dm.arenas.types),
            ):
                if st_sh[2].is_valid():
                    ret_sh = st_sh[2]
            res.success = True
            res.selected_decl = fd_sh
            res.value = CValue(
                ret_sh, OriginId.INVALID, ValueCategory.rvalue, False, None
            )
            res.primary_diag = DiagId.INVALID
            return
    if found_inconclusive and len(cands) == 1:
        var fd0 = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, cands[0], call_span
        )
        if (
            dm.arenas.decls.is_valid_id(fd0)
            and dm.arenas.decls.get_entry(fd0).source_kind
            == DeclOriginSource.mojo_source
            and dm.arenas.decls.has_signature(fd0)
        ):
            var fs0 = dm.arenas.decls.get_signature(fd0).copy()
            var n_fp0 = len(dm.arenas.decls.decl_ids_view(fs0.param_decls))
            var n_exp0 = len(explicit_param_operands)
            var all_unlowered_def0 = False
            if n_fp0 > 0 and n_exp0 < n_fp0:
                var ps0_sp = dm.arenas.decls.get_param_specs(fd0)
                if ps0_sp.is_empty():
                    if case .some(st0_p) = _unpack_fn_or_generator_sig(
                        dm.arenas.types,
                        pre_align_param(fs0.type_id, dm.arenas.types),
                    ):
                        ps0_sp = st0_p[0]
                var ps0_v = dm.arenas.types.fn_param_slice_view(ps0_sp)
                if len(ps0_v) > n_exp0:
                    var every_def = True
                    var any_inv_def = False
                    for pi0 in range(n_exp0, len(ps0_v)):
                        if not ps0_v[pi0].has_default:
                            every_def = False
                            break
                        if not ps0_v[pi0].default_expr.is_valid():
                            any_inv_def = True
                    all_unlowered_def0 = every_def and any_inv_def
            if (n_fp0 == 0 and n_exp0 == 0) or all_unlowered_def0:
                diag.is_discarded[idx] = True
                diag.is_committed[idx] = False
                var ret0 = dm.arenas.types.none_type()
                if case .some(st0) = _unpack_fn_or_generator_sig(
                    dm.arenas.types,
                    pre_align_param(fs0.type_id, dm.arenas.types),
                ):
                    if st0[2].is_valid():
                        ret0 = st0[2]
                res.success = True
                res.selected_decl = fd0
                res.value = CValue(
                    ret0, OriginId.INVALID, ValueCategory.rvalue, False, None
                )
                res.primary_diag = DiagId.INVALID
                return
    if found_inconclusive:
        diag.records[idx].code = String("where-inconclusive")
        diag.records[idx].message = String(
            "lacking evidence to prove correctness"
        )
    else:
        diag.records[idx].code = String("where-violated")
        if dm.arenas.constraints.is_valid_id(failed_cid):
            var cn = dm.arenas.constraints.get(failed_cid)
            if cn.else_message_sym != 0:
                var cm = String(
                    dm.arenas.interner.resolve_ref(cn.else_message_sym)
                )
                diag.records[idx].custom_else_msg = Optional[String](cm)
                diag.records[idx].message = String(
                    "violated constraint(s): ", cm
                )


def _check_rvalue_mut_receiver(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    selected_decl: DeclId,
    rec_cv: CValue,
    call_expr: ExprId,
    call_span: FileSpan,
) -> Optional[DiagId]:
    """Checks `SGen().make_self_mut_ref()` when the callee requires `mut self` or `ref[mut] self`.
    """
    if not dm.arenas.decls.is_valid_id(selected_decl):
        return None
    if not dm.arenas.decls.has_signature(selected_decl):
        return None
    var fsig = dm.arenas.decls.get_signature(selected_decl).copy()
    var sig_tup_opt = _unpack_fn_or_generator_sig(dm.arenas.types, fsig.type_id)
    if not sig_tup_opt:
        return None
    var sig_tup = sig_tup_opt.value()
    if dm.arenas.types.fn_metadata(sig_tup[3]).is_static:
        return None
    var a_specs = _snapshot_fn_params(dm.arenas.types, sig_tup[1])
    if len(a_specs) == 0:
        return None
    var self_conv = a_specs[0].convention
    var needs_mut = self_conv == ArgConvention.mut
    if not needs_mut and self_conv == ArgConvention.ref_arg:
        var st = pre_align_param(a_specs[0].type_id, dm.arenas.types)
        if st.is_valid() and Int(st.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(_, roid, _) = dm.arenas.types.get(st).kind:
                if (
                    roid.is_valid()
                    and Int(roid.raw) < Int(dm.arenas.origins.count())
                    and dm.arenas.origins.mutability_of(roid)
                    == OriginMutability.mut()
                ):
                    needs_mut = True
    if not needs_mut:
        return None
    if rec_cv.category == ValueCategory.rvalue:
        var mname = String(
            dm.arenas.interner.resolve_ref(
                dm.arenas.decls.get_entry(selected_decl).name_sym
            )
        )
        var did = diag.emit(
            "E-MUTATE-IMMUTABLE",
            call_span,
            String("cannot call mutating method '", mname, "' on rvalue"),
        )
        if cursor.file_id.is_valid() and call_expr.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, call_expr))
        return did
    if not is_mutable_lvalue_cvalue(dm, rec_cv):
        var rec_e = ExprId.INVALID
        if call_expr.is_valid() and _has_ast(cursor, dm):
            ref ast_r = dm.files.asts[Int(cursor.ast_idx)]
            var cu_r = ast_r.unwrap_parens(call_expr)
            if cu_r.is_valid():
                if case .call(callee_r, _) = ast_r.get_expr(cu_r).kind:
                    var cal_u = ast_r.unwrap_parens(callee_r)
                    if cal_u.is_valid():
                        if case .subscript(sb_r, _) = ast_r.get_expr(
                            cal_u
                        ).kind:
                            cal_u = ast_r.unwrap_parens(sb_r)
                        if cal_u.is_valid():
                            if case .attr_ref(rb_r, _, _) = ast_r.get_expr(
                                cal_u
                            ).kind:
                                rec_e = rb_r
        var imm_cap_m = _is_imm_capture_expr(cursor, dm, rec_e)
        var did: DiagId
        if imm_cap_m[0] and imm_cap_m[1] != 0:
            var cnm_m = String(dm.arenas.interner.resolve_ref(imm_cap_m[1]))
            did = diag.emit(
                "E-MUTATE-IMMUTABLE",
                call_span,
                "cannot mutate immutable capture '" + cnm_m + "'",
            )
        else:
            var mname = String(
                dm.arenas.interner.resolve_ref(
                    dm.arenas.decls.get_entry(selected_decl).name_sym
                )
            )
            var m_code = String("cannot-mutate-immutable") if (
                rec_cv.is_comptime or rec_cv.category == ValueCategory.pvalue
            ) else String("E-MUTATE-IMMUTABLE")
            did = diag.emit(
                m_code,
                call_span,
                String(
                    "cannot call mutating method '",
                    mname,
                    "' on immutable value",
                ),
            )
        if cursor.file_id.is_valid() and call_expr.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, call_expr))
        return did
    _ = solver
    return None


def _validate_ref_origin_expr(
    cursor: InferCursor,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    orig_e: ExprId,
    scope: ScopeId,
    extra_allowed_syms: Set[UInt32],
    depth: Int = 0,
) -> Optional[DiagId]:
    """Validates `ref[...]` origin expressions so unknown origin identifiers
    (e.g. `ref[UnknownOriginXYZ]`) emit `"undeclared-identifier"` while preserving
    all valid Mojo 1.3 origin syntax (`mut`, `_`, `origin_of(...)`, `self`, params).
    """
    if depth > 12 or not orig_e.is_valid() or not _has_ast(cursor, dm):
        return None
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var u = ast.unwrap_parens(orig_e)
    if not u.is_valid():
        return None
    var node = ast.get_expr(u)
    match node.kind:
        case .decl_ref(sym, _):
            if sym == 0 or sym == StringInterner.SYM_WILDCARD:
                return None
            var nm = dm.arenas.interner.resolve_ref(sym)
            if (
                nm == "mut"
                or nm == "imm"
                or nm == "immut"
                or nm == "_"
                or nm == "Self"
                or nm == "self"
                or nm == "origin"
                or nm == "origin_of"
                or nm == "__origin_of"
                or StdSymbols.is_origin_kind(
                    StdSymbols.classify_sym(sym, dm.arenas.interner)[0]
                )
            ):
                return None
            if (
                sym in extra_allowed_syms
                or sym in cursor.local_sym_cvalues
                or sym in cursor.local_sym_decls
            ):
                return None
            if (
                scope.is_valid()
                and len(dm.arenas.scopes.lookup_lexical(scope, sym)) > 0
            ):
                return None
            if len(dm.lookup_prelude_symbol(diag, sym)) > 0:
                return None
            return diag.emit(
                "undeclared-identifier",
                node.span,
                String("use of unknown declaration '", nm, "'"),
            )
        case .tuple_lit(espan):
            var ev = ast.view_expr_ids(espan)
            var elems = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                elems.append(ev[i])
            for i in range(len(elems)):
                var err = _validate_ref_origin_expr(
                    cursor,
                    dm,
                    diag,
                    elems[i],
                    scope,
                    extra_allowed_syms,
                    depth + 1,
                )
                if err:
                    return err
            return None
        case .attr_ref(base_e, _, _):
            return _validate_ref_origin_expr(
                cursor,
                dm,
                diag,
                base_e,
                scope,
                extra_allowed_syms,
                depth + 1,
            )
        case .subscript(base_e, _):
            return _validate_ref_origin_expr(
                cursor,
                dm,
                diag,
                base_e,
                scope,
                extra_allowed_syms,
                depth + 1,
            )
        case .magic_call(mk, args_span):
            if mk == AstMagicKind.magic_origin_of:
                var av = ast.view_call_args(args_span)
                var avals = List[ExprId](capacity=len(av))
                for i in range(len(av)):
                    avals.append(av[i].value)
                for i in range(len(avals)):
                    var err = _validate_ref_origin_expr(
                        cursor,
                        dm,
                        diag,
                        avals[i],
                        scope,
                        extra_allowed_syms,
                        depth + 1,
                    )
                    if err:
                        return err
            return None
        case .call(callee_e, args_span):
            var callee_c = callee_e
            var av = ast.view_call_args(args_span)
            var avals = List[ExprId](capacity=len(av))
            for i in range(len(av)):
                avals.append(av[i].value)
            var err_c = _validate_ref_origin_expr(
                cursor,
                dm,
                diag,
                callee_c,
                scope,
                extra_allowed_syms,
                depth + 1,
            )
            if err_c:
                return err_c
            for i in range(len(avals)):
                var err = _validate_ref_origin_expr(
                    cursor,
                    dm,
                    diag,
                    avals[i],
                    scope,
                    extra_allowed_syms,
                    depth + 1,
                )
                if err:
                    return err
            return None
        case .binary_op(_, lhs_e, rhs_e):
            var err_l = _validate_ref_origin_expr(
                cursor,
                dm,
                diag,
                lhs_e,
                scope,
                extra_allowed_syms,
                depth + 1,
            )
            if err_l:
                return err_l
            return _validate_ref_origin_expr(
                cursor,
                dm,
                diag,
                rhs_e,
                scope,
                extra_allowed_syms,
                depth + 1,
            )
        case _:
            return None


def _extract_mut_from_origin_type(
    dm: DeclMaterializer, tid: TypeId, depth: Int = 0
) -> Optional[OriginMutability]:
    if depth > 4:
        return None
    var ptc = pre_align_param(tid, dm.arenas.types)
    if not ptc.is_valid() or Int(ptc.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(ptc).kind:
        case .origin_type(omut):
            return omut
        case .generator_type(_, body_tid, _):
            return _extract_mut_from_origin_type(dm, body_tid, depth + 1)
        case .meta_type(m_inner):
            return _extract_mut_from_origin_type(dm, m_inner, depth + 1)
        case .struct_type(osd_raw, op_sp):
            var osd = unwrap_import_decl_fast(dm, osd_raw)
            if dm.arenas.decls.is_valid_id(osd) and dm.is_std_package_decl(osd):
                var ok = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    osd, dm.arenas.decls, dm.arenas.interner
                )
                if StdSymbols.is_origin_kind(ok):
                    var op_v = dm.arenas.types.param_slice_view(op_sp)
                    if len(op_v) > 0:
                        var op0 = op_v[0]
                        if case .some(bv) = extract_bool_from_pe(dm, op0):
                            return (
                                OriginMutability.mut() if bv else OriginMutability.imm()
                            )
                        if op0.is_valid() and Int(op0.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            return OriginMutability.parametric(op0)
                    if StdSymbols.is_mut_origin_kind(ok):
                        return OriginMutability.mut()
                    if (
                        StdSymbols.is_imm_origin_kind(ok)
                        or ok == StdSymbolKind.static_origin
                    ):
                        return OriginMutability.imm()
                    return OriginMutability.parametric(ParamExprId.INVALID)
        case _:
            pass
    return None


def _infer_implicit_slot_param_expr(
    slot_spec: FnParamSpec,
    explicit_vals: List[Optional[PValue]],
    mut dm: DeclMaterializer,
) -> ParamExprId:
    """Infers implicit/`infer_only` `mut` or `._mlir_origin` slots on `Span`/`Pointer`/`ImmSpan`/`OpaquePointer`.
    """
    var gnm = dm.arenas.interner.resolve_ref(slot_spec.name_sym)
    if gnm == "mut":
        for oi in range(len(explicit_vals)):
            if case .some(opv) = explicit_vals[oi]:
                var ptid = TypeId.INVALID
                match opv:
                    case .origin_val(oid):
                        if oid.is_valid() and Int(oid.raw) < Int(
                            dm.arenas.origins.count()
                        ):
                            match dm.arenas.origins.mutability_of(oid):
                                case .mut():
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.bool_val(True)
                                        )
                                    )
                                case .imm():
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.bool_val(False)
                                        )
                                    )
                                case .parametric(mpid):
                                    if mpid.is_valid():
                                        return mpid
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.param_index_ref(
                                            0, 0, slot_spec.type_id
                                        )
                                    )
                    case .type_val(tv) | .struct_val(tv, _) | .singleton_val(
                        tv
                    ):
                        ptid = tv
                    case .symbolic_param_expr(spe):
                        if spe.is_valid() and Int(spe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                                case (
                                    .param_decl_ref(_, pt)
                                    | .param_index_ref(_, _, pt)
                                    | .type_param(pt, _)
                                    | .value(.type_val(pt))
                                    | .value(.struct_val(pt, _))
                                    | .value(.singleton_val(pt))
                                ):
                                    ptid = pt
                                case .value(.origin_val(oid2)):
                                    if oid2.is_valid() and Int(oid2.raw) < Int(
                                        dm.arenas.origins.count()
                                    ):
                                        match dm.arenas.origins.mutability_of(
                                            oid2
                                        ):
                                            case .mut():
                                                return dm.arenas.param_exprs.intern(
                                                    ParamExprNode.value(
                                                        PValue.bool_val(True)
                                                    )
                                                )
                                            case .imm():
                                                return dm.arenas.param_exprs.intern(
                                                    ParamExprNode.value(
                                                        PValue.bool_val(False)
                                                    )
                                                )
                                            case .parametric(mpid2):
                                                if mpid2.is_valid():
                                                    return mpid2
                                                return dm.arenas.param_exprs.intern(
                                                    ParamExprNode.param_index_ref(
                                                        0, 0, slot_spec.type_id
                                                    )
                                                )
                                case _:
                                    pass
                    case _:
                        pass
                if ptid.is_valid():
                    if case .some(omut) = _extract_mut_from_origin_type(
                        dm, ptid
                    ):
                        match omut:
                            case .mut():
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(PValue.bool_val(True))
                                )
                            case .imm():
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(PValue.bool_val(False))
                                )
                            case .parametric(mpid):
                                if mpid.is_valid():
                                    return mpid
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_index_ref(
                                        0, 0, slot_spec.type_id
                                    )
                                )
    elif "._mlir_origin" in gnm:
        for oi in range(len(explicit_vals)):
            if case .some(opv) = explicit_vals[oi]:
                match opv:
                    case .origin_val(oid):
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.origin_val(oid))
                        )
                    case .symbolic_param_expr(spe):
                        if spe.is_valid() and Int(spe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                                case .value(.origin_val(oid2)):
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.origin_val(oid2)
                                        )
                                    )
                                case .param_decl_ref(pd, ptid):
                                    if case .some(
                                        omut
                                    ) = _extract_mut_from_origin_type(dm, ptid):
                                        var oid = dm.arenas.origins.intern_param_decl_ref(
                                            pd, omut
                                        )
                                        return dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.origin_val(oid)
                                            )
                                        )
                                case .param_index_ref(d, ii, ptid):
                                    if case .some(
                                        omut
                                    ) = _extract_mut_from_origin_type(dm, ptid):
                                        var oid = dm.arenas.origins.intern_param_index_ref(
                                            d, ii, omut
                                        )
                                        return dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.origin_val(oid)
                                            )
                                        )
                                case _:
                                    pass
                    case .struct_val(ot, fspan):
                        var fv_s = dm.arenas.param_exprs.args_view(fspan)
                        for fi_s in range(len(fv_s)):
                            var fp_s = fv_s[fi_s]
                            if fp_s.is_valid() and Int(fp_s.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .value(.origin_val(f_oid)) = (
                                    dm.arenas.param_exprs.nodes[Int(fp_s.raw)]
                                ):
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.origin_val(f_oid)
                                        )
                                    )
                        if case .some(omut) = _extract_mut_from_origin_type(
                            dm, ot
                        ):
                            var otc = pre_align_param(ot, dm.arenas.types)
                            var oid = OriginId.INVALID
                            if case .struct_type(osd, _) = dm.arenas.types.get(
                                otc
                            ).kind:
                                var osn = dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(osd).name_sym
                                )
                                if "Any" in osn:
                                    oid = dm.arenas.origins.intern_any_origin(
                                        omut
                                    )
                                elif "Static" in osn:
                                    oid = dm.arenas.origins.imm_static_origin() if omut == OriginMutability.imm() else dm.arenas.origins.intern_static_origin(
                                        omut
                                    )
                                else:
                                    oid = dm.arenas.origins.intern_untracked_origin(
                                        omut
                                    )
                            if oid.is_valid():
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(PValue.origin_val(oid))
                                )
                    case .type_val(ot) | .singleton_val(ot):
                        if case .some(omut) = _extract_mut_from_origin_type(
                            dm, ot
                        ):
                            var otc = pre_align_param(ot, dm.arenas.types)
                            var oid = OriginId.INVALID
                            if case .struct_type(osd, _) = dm.arenas.types.get(
                                otc
                            ).kind:
                                var osn = dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(osd).name_sym
                                )
                                if "Any" in osn:
                                    oid = dm.arenas.origins.intern_any_origin(
                                        omut
                                    )
                                elif "Static" in osn:
                                    oid = dm.arenas.origins.imm_static_origin() if omut == OriginMutability.imm() else dm.arenas.origins.intern_static_origin(
                                        omut
                                    )
                                else:
                                    oid = dm.arenas.origins.intern_untracked_origin(
                                        omut
                                    )
                            if oid.is_valid():
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(PValue.origin_val(oid))
                                )
                    case _:
                        pass
    elif gnm == "address_space":
        var pt = pre_align_param(slot_spec.type_id, dm.arenas.types)
        if pt.is_valid() and Int(pt.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(psd_raw, _) = dm.arenas.types.get(pt).kind:
                var psd = unwrap_import_decl_fast(dm, psd_raw)
                if dm.arenas.decls.is_valid_id(
                    psd
                ) and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                    psd,
                    dm.arenas.decls,
                    dm.arenas.interner,
                    StdSymbolKind.address_space,
                ):
                    var z_pe = dm.arenas.param_exprs.make_int(
                        0,
                        dm.arenas.types.intern(TypeKind.mlir_index_type()),
                    )
                    var z_args: List[ParamExprId] = [z_pe]
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(
                            PValue.struct_val(
                                pt,
                                dm.arenas.param_exprs.push_args(
                                    ImmSpan(z_args)
                                ),
                            )
                        )
                    )
    return ParamExprId.INVALID


def _is_generator_type(types: TypeArena, tid: TypeId) -> Bool:
    var ct = pre_align_param(tid, types)
    if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
        return False
    if case .generator_type(_, _, _) = types.get(ct).kind:
        return True
    return False


def _make_origin_struct_or_ir_type(
    oid: OriginId,
    omut: OriginMutability,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    var orig_sd = lookup_std_or_prelude_struct("Origin", solver, dm, diag, span)
    if dm.arenas.decls.is_valid_id(orig_sd):
        var mut_pe: ParamExprId
        match omut:
            case .mut():
                mut_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.bool_val(True))
                )
            case .imm():
                mut_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.bool_val(False))
                )
            case .parametric(mpe):
                mut_pe = mpe
        var oid_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.value(PValue.origin_val(oid))
        )
        var ops: List[ParamExprId] = [mut_pe, oid_pe]
        return dm.arenas.types.intern(
            TypeKind.struct_type(
                orig_sd, dm.arenas.types.intern_param_slice(ImmSpan(ops))
            )
        )
    return dm.arenas.types.intern(TypeKind.origin_type(omut))


def _pvalue_type_id(
    pv: PValue,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    match pv:
        case .type_val(t):
            return dm.arenas.types.make_meta_type(t)
        case .singleton_val(t):
            return t
        case .int_val(_, it):
            return it if it.is_valid() else get_int_type_sema(
                solver, dm, diag, span
            )
        case .bool_val(_):
            return get_bool_type_sema(solver, dm, diag, span)
        case .float_val(fb, ft):
            if ft.is_valid():
                var ft_c = pre_align_param(ft, dm.arenas.types)
                if ft_c.is_valid() and Int(ft_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .pop_float_literal_type() = dm.arenas.types.get(
                        ft_c
                    ).kind:
                        var fld_p = lookup_std_or_prelude_struct(
                            "FloatLiteral", solver, dm, diag, span
                        )
                        if dm.arenas.decls.is_valid_id(fld_p):
                            var fpa_p = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.float_val(fb, ft_c))
                            )
                            var fps_p: List[ParamExprId] = [fpa_p]
                            return dm.arenas.types.intern(
                                TypeKind.struct_type(
                                    fld_p,
                                    dm.arenas.types.intern_param_slice(
                                        ImmSpan(fps_p)
                                    ),
                                )
                            )
                return ft
            var pop_fl_pv = dm.arenas.types.intern(
                TypeKind.pop_float_literal_type()
            )
            var fld_p2 = lookup_std_or_prelude_struct(
                "FloatLiteral", solver, dm, diag, span
            )
            if dm.arenas.decls.is_valid_id(fld_p2):
                var fpa_p2 = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.float_val(fb, pop_fl_pv))
                )
                var fps_p2: List[ParamExprId] = [fpa_p2]
                return dm.arenas.types.intern(
                    TypeKind.struct_type(
                        fld_p2,
                        dm.arenas.types.intern_param_slice(ImmSpan(fps_p2)),
                    )
                )
            return pop_fl_pv
        case .string_val(_):
            return get_string_type_sema(solver, dm, diag, span)
        case .none_val():
            return dm.arenas.types.none_type()
        case .origin_val(oid):
            var omut = (
                dm.arenas.origins.mutability_of(oid) if oid.is_valid()
                and Int(oid.raw)
                < Int(dm.arenas.origins.count()) else OriginMutability.imm()
            )
            return _make_origin_struct_or_ir_type(
                oid, omut, solver, dm, diag, span
            )
        case .enum_val(et, _, _):
            return et
        case .struct_val(st, _):
            return st
        case .param_list_val(pl_tid, _):
            if pl_tid.is_valid():
                return pl_tid
            return dm.arenas.types.type_type()
        case .error_pval(d):
            var ed = d if d.is_valid() else diag.emit(
                "comptime-eval-error", span, "invalid comptime error value"
            )
            return dm.arenas.types.make_error_type(ed)
        case .symbolic_param_expr(spe):
            if spe.is_valid() and Int(spe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var pt = TypeId.INVALID
                match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                    case .value(iv):
                        var iv_copy = iv
                        return _pvalue_type_id(iv_copy, solver, dm, diag, span)
                    case (
                        .param_index_ref(_, _, p_t)
                        | .param_decl_ref(_, p_t)
                        | .param_op(_, _, p_t)
                        | .apply(_, _, p_t)
                        | .struct_extract(_, _, p_t)
                        | .struct_extract_named(_, _, p_t)
                        | .get_witness(_, _, _, p_t)
                        | .param_list_concat(_, p_t)
                        | .param_list_get(_, _, p_t)
                        | .param_list_tabulate(_, _, p_t)
                        | .param_list_reduce(_, _, _, p_t)
                        | .reflect_query(_, _, _, _, p_t)
                    ):
                        pt = p_t
                    case _:
                        pass
                if pt.is_valid() and not dm.arenas.types.is_error_type(pt):
                    var rpt = resolve_type_projection_sema(
                        pt, solver, dm, diag, span
                    )
                    var rpt_c = pre_align_param(rpt, dm.arenas.types)
                    if rpt_c.is_valid() and Int(rpt_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .string_type() = dm.arenas.types.get(
                            rpt_c
                        ).kind:
                            return get_string_type_sema(solver, dm, diag, span)
                    return rpt
            return dm.arenas.types.type_type()
        case .generator_val(gd_raw, g_psp):
            var gd_u = unwrap_import_decl_fast(dm, gd_raw)
            if (
                dm.arenas.decls.is_valid_id(gd_u)
                and dm.arenas.decls.get_entry(gd_u).kind == DeclKind.fn_decl
            ):
                if not dm.arenas.decls.has_signature(
                    gd_u
                ) and not dm.active_decls.contains(gd_u):
                    try:
                        _ = dm.resolve_decl_signature(diag, gd_u, span)
                    except:
                        pass
                var spec_ft = _specialize_gen_fn_sig_type(
                    gd_u, g_psp, dm, diag, span
                )
                if spec_ft.is_valid():
                    return spec_ft
            return dm.arenas.types.type_type()
        case _:
            return dm.arenas.types.type_type()


def _pspan_has_ellipsis_wildcard(
    dm: DeclMaterializer, sd: DeclId, pspan: SliceSpan
) -> Bool:
    var gp_span = dm.arenas.decls.get_param_specs(
        sd
    ) if dm.arenas.decls.is_valid_id(sd) else SliceSpan.EMPTY
    var gp_v = dm.arenas.types.fn_param_slice_view(gp_span)
    var pv = dm.arenas.types.param_slice_view(pspan)
    if len(pv) == 0 and len(gp_v) > 0:
        return True
    var aligned_with_gp = len(pv) == len(gp_v)
    for i in range(len(pv)):
        if aligned_with_gp and i < len(gp_v):
            if gp_v[i].passing == PassingKind.infer_only:
                continue
            if (
                gp_v[i].has_default
                and gp_v[i].default_expr.is_valid()
                and pv[i] == gp_v[i].default_expr
            ):
                continue
            if gp_v[i].has_default and gp_v[i].passing == PassingKind.kw_only:
                var dpe = pv[i]
                if dpe.is_valid() and Int(dpe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.ellipsis_val()) = (
                        dm.arenas.param_exprs.nodes[Int(dpe.raw)]
                    ):
                        continue
        var pe = pv[i]
        if pe.is_valid() and Int(pe.raw) < len(dm.arenas.param_exprs.nodes):
            var cur = pe
            if case .upcast(iu, _) = dm.arenas.param_exprs.nodes[Int(cur.raw)]:
                cur = iu
            elif case .downcast(id_u, _) = dm.arenas.param_exprs.nodes[
                Int(cur.raw)
            ]:
                cur = id_u
            if cur.is_valid() and Int(cur.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
                    case .value(.ellipsis_val()):
                        return True
                    case .value(.param_list_val(_, pl_sp)):
                        if pl_sp.is_empty():
                            return True
                    case .param_list_concat(cl_sp, _):
                        if cl_sp.is_empty():
                            return True
                    case _:
                        pass
    return False


def _is_enum_or_union_unit_case_expr(
    cursor: InferCursor,
    dm: DeclMaterializer,
    expr: ExprId,
    tid: TypeId,
) -> Bool:
    if not _has_ast(cursor, dm) or not expr.is_valid():
        return False
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var u = ast.unwrap_parens(expr)
    if not u.is_valid():
        return False
    var msym: UInt32
    match ast.get_expr(u).kind:
        case .inferred_attr_ref(sym, _):
            msym = sym
        case .attr_ref(_, sym, _):
            msym = sym
        case _:
            return False
    var mnm = dm.arenas.interner.resolve_ref(msym)
    if mnm != "None" and mnm != "none":
        return False
    var ct = pre_align_param(tid, dm.arenas.types)
    if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(sd_raw, _) = dm.arenas.types.get(ct).kind:
            var sd = unwrap_import_decl_fast(dm, sd_raw)
            if dm.arenas.decls.is_valid_id(sd):
                if StdSymbols.is_optional_kind(
                    dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                        sd, dm.arenas.decls, dm.arenas.interner
                    )
                ):
                    return True
    return False


def _expr_is_unmaterialized_comptime_alias_ref(
    cursor: InferCursor,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    expr: ExprId,
    span: FileSpan,
) -> Bool:
    if not _has_ast(cursor, dm) or not expr.is_valid():
        return False
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var u = ast.unwrap_parens(expr)
    if not u.is_valid():
        return False
    if case .decl_ref(sym, _) = ast.get_expr(u).kind:
        var hits: List[DeclId]
        try:
            hits = dm.lookup_in_scope_with_wildcards(
                diag, cursor.scope, sym, span
            )
        except:
            hits = List[DeclId]()
        if len(hits) > 0:
            var d = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, hits[0], span
            )
            if (
                dm.arenas.decls.is_valid_id(d)
                and dm.arenas.decls.get_entry(d).kind == DeclKind.alias_decl
            ):
                return True
    return False


def _emit_type_mismatch_or_implicit_diag(
    cv: CValue,
    expected: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> DiagId:
    var src_name = _diag_type_name(dm, cv.type_id)
    var dst_name = _diag_type_name(dm, expected)
    # Check if expected is a struct that has a non-raising, non-@implicit constructor taking src
    var exp_ct = pre_align_param(expected, dm.arenas.types)
    var src_ct = pre_align_param(cv.type_id, dm.arenas.types)
    var meta_barrier = (
        _is_meta_type_val(dm, cv.type_id).__bool__()
        != _is_meta_type_val(dm, expected).__bool__()
    )
    if (
        not meta_barrier
        and exp_ct.is_valid()
        and Int(exp_ct.raw) < Int(dm.arenas.types.count())
        and not _ov_is_imm_to_mut_span_or_ptr(src_ct, exp_ct, solver, dm)
        and not _ov_is_incompatible_typelist_trait_conv(
            cv.type_id, expected, solver, dm, diag, span
        )
    ):
        if case .struct_type(sd_raw, _) = dm.arenas.types.get(exp_ct).kind:
            var sd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, sd_raw, span
            )
            if dm.arenas.decls.is_valid_id(sd):
                if not dm.arenas.decls.has_body(
                    sd
                ) and not dm.active_decls.contains(sd):
                    try:
                        _ = dm.materialize_decl_body(diag, sd, span)
                    except:
                        pass
                if dm.arenas.decls.has_signature(sd):
                    var ms = dm.arenas.decls.get_signature(sd).members_scope
                    if ms.is_valid():
                        var inits = dm.arenas.scopes.lookup_local(
                            ms, StringInterner.SYM_INIT
                        )
                        if len(inits) > 0:
                            var tok = solver.begin_trial(diag)
                            var empty_p = List[CallOperand]()
                            var cvi = solver.m4.push_cvalue(cv.copy())
                            var r_ops: List[CallOperand] = [
                                CallOperand(
                                    ExprId.INVALID,
                                    AnyValuePayload.cvalue_idx(cvi),
                                    0,
                                    ArgUnpackStyle.positional,
                                )
                            ]
                            var tc_res = resolve_type_call(
                                expected,
                                ImmSpan(empty_p),
                                ImmSpan(r_ops),
                                solver,
                                dm,
                                diag,
                                span,
                                is_speculative=True,
                            )
                            solver.rollback_trial(tok, diag)
                            var ctor_ok_for_cast = (
                                tc_res.success
                                and tc_res.metrics.num_implicit_conversions == 0
                            )
                            if (
                                ctor_ok_for_cast
                                and dm.arenas.decls.is_valid_id(
                                    tc_res.selected_decl
                                )
                                and dm.arenas.decls.has_signature(
                                    tc_res.selected_decl
                                )
                            ):
                                var ctor_ft = pre_align_param(
                                    dm.arenas.decls.get_signature(
                                        tc_res.selected_decl
                                    ).type_id,
                                    dm.arenas.types,
                                )
                                if case .some(ctor_u) = (
                                    _unpack_fn_or_generator_sig(
                                        dm.arenas.types, ctor_ft
                                    )
                                ):
                                    var ctor_fm = _fn_metadata_or_default(
                                        dm.arenas.types, ctor_u[3]
                                    )
                                    if ctor_fm.is_implicit:
                                        ctor_ok_for_cast = False
                                    if (
                                        ctor_fm.is_raising
                                        and not _is_never_type_dm(
                                            dm, ctor_fm.error_type
                                        )
                                    ):
                                        ctor_ok_for_cast = False
                            if ctor_ok_for_cast:
                                return diag.emit(
                                    "implicit-convert-disallowed",
                                    span,
                                    String(
                                        "cannot implicitly convert '",
                                        src_name,
                                        "' to '",
                                        dst_name,
                                        "': add an explicit cast",
                                    ),
                                )
    var did = diag.emit(
        "type-mismatch",
        span,
        String(
            "cannot implicitly convert '",
            src_name,
            "' value to '",
            dst_name,
            "'",
        ),
    )
    if exp_ct.is_valid() and Int(exp_ct.raw) < Int(dm.arenas.types.count()):
        if case .generator_type(_, g_body, _) = dm.arenas.types.get(
            exp_ct
        ).kind:
            var gb_st = unwrap_struct_generator_type(dm, g_body)
            if case .some(_) = _extract_struct_type_and_params(
                dm.arenas.types, gb_st
            ):
                diag.add_note(
                    did,
                    span,
                    (
                        "[compiler-limitation-partial-member-alias] Mojo 1.3"
                        " may silently override partial member aliases; write"
                        " explicit '[...]' specialization"
                    ),
                )
    return did


def resolve_module_exported_scope(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    base_mod_id: ModuleId,
    mod_d: DeclId,
    span: FileSpan,
) -> ScopeId:
    """Returns a module's own exported attributes scope (`init_scope`), NEVER
    walking up into `pkg_scope` or `top_level_scope`."""
    try:
        return resolve_module_exported_scope_dm(
            dm, diag, base_mod_id, mod_d, span
        )
    except:
        return ScopeId.INVALID


def try_resolve_module_child_attr(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    mod_id: ModuleId,
    msym: UInt32,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    """Resolves `pkg.sub` ONLY when `sub` is explicitly imported in the current
    lexical scope chain (via `import pkg.sub`) or explicitly re-exported as a
    module binding inside `pkg`'s own `init_scope` — NEVER leaking sibling
    submodules via `pkg_scope` or probing unimported files off disk."""
    var sub_res: Optional[Tuple[ModuleId, DeclId]]
    try:
        sub_res = lookup_imported_submodule_in_scope_dm(
            dm, diag, cursor.scope, mod_id, msym, span
        )
    except:
        return None
    if not sub_res:
        return None
    var eff_sub = sub_res.value()[0]
    var child_decl = sub_res.value()[1]
    var sub_mt = dm.arenas.types.intern(TypeKind.module_type(eff_sub))
    _record_expr(cursor, solver, expr, sub_mt)
    var cvi = solver.m4.push_cvalue(
        CValue(
            sub_mt,
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            Optional[PValue](PValue.generator_val(child_decl, SliceSpan.EMPTY)),
        )
    )
    return AnyValuePayload.cvalue_idx(cvi)


def resolve_module_attr_access(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_mod_id: ModuleId,
    base_cv: CValue,
    msym: UInt32,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    """Resolves `mod.attr` locally in `mod`'s exported `init_scope` (expanding
    only `init_scope`'s own wildcards, NEVER walking `parent_of` into
    `pkg_scope` / `top_level_scope`), then checks explicitly imported
    submodules in the caller's lexical scope via `try_resolve_module_child_attr`.
    """
    var mod_d = DeclId.INVALID
    if case .some(.generator_val(md_raw, _)) = base_cv.pval:
        mod_d = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, md_raw, span
        )
    var msc = resolve_module_exported_scope(dm, diag, base_mod_id, mod_d, span)
    if msc.is_valid():
        var mhits: List[DeclId]
        try:
            mhits = dm.lookup_local_with_wildcards(diag, msc, msym, span)
        except:
            mhits = dm.arenas.scopes.lookup_local(msc, msym)
        var mfn_hits = List[DeclId]()
        var mseen = Set[DeclId]()
        for mi in range(len(mhits)):
            var md_i = _collect_fn_overload_siblings(
                dm, diag, solver, mhits[mi], span, mfn_hits, mseen
            )
            if dm.arenas.decls.is_valid_id(md_i):
                var me_i = dm.arenas.decls.get_entry(md_i).copy()
                if (
                    me_i.kind == DeclKind.struct_decl
                    or me_i.kind == DeclKind.enum_decl
                    or me_i.kind == DeclKind.union_decl
                ):
                    cursor.record_attr_ref_decl(expr, md_i)
                    var mst = dm.arenas.types.intern(
                        TypeKind.struct_type(md_i, SliceSpan.EMPTY)
                    )
                    var mmt = dm.arenas.types.make_meta_type(mst)
                    _record_expr(cursor, solver, expr, mmt)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            mmt,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](PValue.type_val(mst)),
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)
                elif me_i.kind == DeclKind.trait_decl:
                    cursor.record_attr_ref_decl(expr, md_i)
                    var mtr = dm.arenas.traits.intern_simple(md_i)
                    var mtt = dm.arenas.types.intern(TypeKind.trait_type(mtr))
                    var mmt = dm.arenas.types.make_meta_type(mtt)
                    _record_expr(cursor, solver, expr, mmt)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            mmt,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](PValue.type_val(mtt)),
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)
                elif (
                    me_i.kind == DeclKind.module_decl
                    or me_i.kind == DeclKind.file_module_decl
                    or me_i.kind == DeclKind.package_decl
                ):
                    cursor.record_attr_ref_decl(expr, md_i)
                    var sub_mt = dm.arenas.types.intern(
                        TypeKind.module_type(me_i.owner_module)
                    )
                    _record_expr(cursor, solver, expr, sub_mt)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            sub_mt,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](
                                PValue.generator_val(md_i, SliceSpan.EMPTY)
                            ),
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)
                elif me_i.kind == DeclKind.alias_decl:
                    cursor.record_attr_ref_decl(expr, md_i)
                    if not dm.arenas.decls.has_signature(md_i):
                        try:
                            _ = solver.materialize_decl_sig(
                                dm, diag, md_i, span
                            )
                        except:
                            pass
                    var atid_m = dm.arenas.decls.get_signature(
                        md_i
                    ).type_id if dm.arenas.decls.has_signature(
                        md_i
                    ) else dm.arenas.types.type_type()
                    var apv_m = Optional[PValue](None)
                    if dm.arenas.decls.has_body(md_i):
                        apv_m = dm.arenas.decls.get_body(md_i).comptime_value
                    if not apv_m and _is_generator_type(
                        dm.arenas.types, atid_m
                    ):
                        apv_m = Optional[PValue](
                            PValue.generator_val(md_i, SliceSpan.EMPTY)
                        )
                    _record_expr(cursor, solver, expr, atid_m)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            atid_m,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            apv_m,
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)
        if len(mfn_hits) > 0:
            return _wrap_overloads_as_uvalue(
                solver,
                msc,
                expr,
                CallSyntax.direct_call,
                msym,
                TypeId.INVALID,
                TypeId.INVALID,
                mfn_hits,
            )
    return try_resolve_module_child_attr(
        cursor, solver, dm, diag, expr, base_mod_id, msym, span
    )


def _is_untyped_lambda_expr(ast: FileAstArena, expr: ExprId) -> Bool:
    """True when `expr` is a lambda with at least one unannotated runtime
    parameter (`lambda x: ...`), requiring callee `Some[def(...)]` context."""
    var u = ast.unwrap_parens(expr)
    if not u.is_valid():
        return False
    if case .lambda_expr(sig_idx, _) = ast.get_expr(u).kind:
        var sig = ast.get_fn_sig(sig_idx)
        var av = ast.view_params(sig.args)
        for ai in range(len(av)):
            if not av[ai].type_expr.is_valid():
                return True
    return False


def _is_deferred_if_else_uvalue_arg(ast: FileAstArena, expr: ExprId) -> Bool:
    """True when `expr` is an `if_else` ternary containing a contextual `.member` or
    initializer UValue candidate needing callee context before unguided synthesis.
    """
    var u = ast.unwrap_parens(expr)
    if not u.is_valid():
        return False
    if case .if_else(_, _, _) = ast.get_expr(u).kind:
        return _expr_contains_uvalue_candidate(ast, u)
    return False


def _is_direct_inferred_attr_expr(ast: FileAstArena, expr: ExprId) -> Bool:
    """True when `expr` is a direct contextual `.member` form (including chained
    `.a.b`, `.m(...)`, `.m[...]`) rather than a deferred `if_else` / lambda UValue.
    """
    var u = ast.unwrap_parens(expr)
    if not u.is_valid():
        return False
    match ast.get_expr(u).kind:
        case .if_else(_, _, _) | .lambda_expr(_, _):
            return False
        case _:
            return True


def extract_type_or_gen_param_specs(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    target_tid: TypeId,
    gen_gd: DeclId,
    span: FileSpan,
) -> List[FnParamSpec]:
    """Extracts explicit `[...]` parameter specs for either a parametric type
    alias `generator_type(gp_span, body, _)` (`GenAlias[dt: DType] = Box[dt]`)
    or an unspecialized struct type (`Box[dt: DType]`)."""
    var c_tid = pre_align_param(target_tid, dm.arenas.types)
    if c_tid.is_valid() and Int(c_tid.raw) < Int(dm.arenas.types.count()):
        if case .generator_type(gp_span, _, _) = dm.arenas.types.get(
            c_tid
        ).kind:
            if not gp_span.is_empty():
                return _snapshot_fn_params(dm.arenas.types, gp_span)
    if dm.arenas.decls.is_valid_id(gen_gd):
        if not dm.arenas.decls.has_signature(
            gen_gd
        ) and not dm.active_decls.contains(gen_gd):
            try:
                _ = solver.materialize_decl_sig(dm, diag, gen_gd, span)
            except:
                pass
        if dm.arenas.decls.has_signature(gen_gd):
            var gsig_t = pre_align_param(
                dm.arenas.decls.get_signature(gen_gd).type_id,
                dm.arenas.types,
            )
            if gsig_t.is_valid() and Int(gsig_t.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .generator_type(gp_span2, _, _) = dm.arenas.types.get(
                    gsig_t
                ).kind:
                    if not gp_span2.is_empty():
                        return _snapshot_fn_params(dm.arenas.types, gp_span2)
    var eff_t = target_tid
    if case .some(mt_in) = _is_meta_type_val(dm, eff_t):
        eff_t = mt_in
    eff_t = unwrap_struct_generator_type(dm, eff_t)
    if case .some(st_p) = _extract_struct_type_and_params(
        dm.arenas.types, eff_t
    ):
        var sd_p = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, st_p[0], span
        )
        if dm.arenas.decls.is_valid_id(sd_p):
            if not dm.arenas.decls.has_signature(
                sd_p
            ) and not dm.active_decls.contains(sd_p):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, sd_p, span)
                except:
                    pass
            var m3_specs = _unpack_struct_param_specs(dm, sd_p)
            if st_p[1].is_empty():
                var out = List[FnParamSpec](capacity=len(m3_specs))
                for i in range(len(m3_specs)):
                    out.append(m3_specs[i].base)
                return out^
            else:
                var bpv = dm.arenas.types.param_slice_view(st_p[1])
                var out = List[FnParamSpec]()
                for i in range(len(m3_specs)):
                    var is_hole = i >= len(bpv)
                    if not is_hole:
                        var bpe = bpv[i]
                        if not bpe.is_valid():
                            is_hole = True
                        elif Int(bpe.raw) < len(dm.arenas.param_exprs.nodes):
                            if case .value(.ellipsis_val()) = (
                                dm.arenas.param_exprs.nodes[Int(bpe.raw)]
                            ):
                                is_hole = True
                    if is_hole:
                        out.append(m3_specs[i].base)
                if len(out) > 0:
                    return out^
    return List[FnParamSpec]()


def probe_param_uvalues_against_specs(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    pspecs: List[FnParamSpec],
    mut explicit_param_ops: List[CallOperand],
    require_concrete_or_err: Bool,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    """Probes contextual `.member` / deferred `if_else` explicit `[...]`
    parameter operands against `pspecs`, resolving matching concrete slots in
    place and returning `error_val(valid_diag)` immediately on any failure."""
    var has_ast = _has_ast(cursor, dm)
    var pos_pslot = 0
    for pi in range(len(explicit_param_ops)):
        var op = explicit_param_ops[pi].copy()
        var needs_p = False
        var is_direct_p = False
        if case .uvalue(.inferred_base_attr_ref(_)) = op.value:
            needs_p = True
            if (
                has_ast
                and op.expr.is_valid()
                and not _is_direct_inferred_attr_expr(
                    dm.files.asts[Int(cursor.ast_idx)], op.expr
                )
            ):
                is_direct_p = False
            else:
                is_direct_p = True
        elif has_ast and op.expr.is_valid():
            if _expr_contains_uvalue_candidate(
                dm.files.asts[Int(cursor.ast_idx)], op.expr
            ):
                needs_p = True
        var target_pt = TypeId.INVALID
        if (
            op.unpack_style != ArgUnpackStyle.star_args
            and op.unpack_style != ArgUnpackStyle.star_star_kwargs
        ):
            if op.keyword_sym != 0:
                for si in range(len(pspecs)):
                    if pspecs[si].name_sym == op.keyword_sym:
                        target_pt = pspecs[si].type_id
                        break
            else:
                while pos_pslot < len(pspecs) and (
                    pspecs[pos_pslot].passing == PassingKind.infer_only
                    or pspecs[pos_pslot].passing == PassingKind.implicit
                ):
                    pos_pslot += 1
                if pos_pslot < len(pspecs):
                    var pk = pspecs[pos_pslot].passing
                    if (
                        pk != PassingKind.variadic_types
                        and pk != PassingKind.variadic_vals
                        and pk != PassingKind.kw_only
                    ):
                        target_pt = pspecs[pos_pslot].type_id
                        pos_pslot += 1
        if not needs_p:
            continue
        if target_pt.is_valid():
            target_pt = resolve_type_projection_sema(
                target_pt, solver, dm, diag, span
            )
        if target_pt.is_valid() and _is_concrete_non_symbolic_target(
            target_pt, dm
        ):
            var p_dest = ExprDest.for_type(
                ExprContext.param_arg,
                target_pt,
                dm.arenas.types.is_error_type(target_pt),
            )
            var cv = hooks.coerce_to_dest(
                cursor, cf_ctx, solver, dm, diag, op.value, op.expr, p_dest
            ) if is_direct_p else hooks.check(
                cursor, cf_ctx, solver, dm, diag, op.expr, p_dest
            )
            if dm.arenas.types.is_error_type(cv.type_id):
                var ped = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(cv.type_id).kind:
                    ped = d
                if not ped.is_valid():
                    ped = diag.emit(
                        "undefined-member",
                        span,
                        String(
                            "contextual member does not exist on type '",
                            _diag_type_name(dm, target_pt),
                            "'",
                        ),
                    )
                if cursor.file_id.is_valid():
                    cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
                return Optional[AnyValuePayload](AnyValuePayload.error_val(ped))
            var pcvi = solver.m4.push_cvalue(cv^)
            explicit_param_ops[pi].value = AnyValuePayload.cvalue_idx(pcvi)
        elif require_concrete_or_err:
            var u_dest = ExprDest.unguided(ExprContext.param_arg)
            var cv = hooks.coerce_to_dest(
                cursor, cf_ctx, solver, dm, diag, op.value, op.expr, u_dest
            ) if is_direct_p else hooks.check(
                cursor, cf_ctx, solver, dm, diag, op.expr, u_dest
            )
            if dm.arenas.types.is_error_type(cv.type_id):
                var ped = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(cv.type_id).kind:
                    ped = d
                if not ped.is_valid():
                    ped = diag.emit(
                        "inferred-member-no-context",
                        span,
                        (
                            "cannot resolve inferred member without a"
                            " contextual type"
                        ),
                    )
                if cursor.file_id.is_valid():
                    cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
                return Optional[AnyValuePayload](AnyValuePayload.error_val(ped))
            var pcvi = solver.m4.push_cvalue(cv^)
            explicit_param_ops[pi].value = AnyValuePayload.cvalue_idx(pcvi)
    return None


def subst_gen_decl_refs_in_type(
    tid: TypeId,
    gen_gd: DeclId,
    sub_exprs: List[ParamExprId],
    mut dm: DeclMaterializer,
) -> TypeId:
    """Substitutes `ParamDeclRef`s belonging to a parametric alias `gen_gd`
    with `sub_exprs` in `tid` (complementing `IndexParameterReplacer`)."""
    if not tid.is_valid() or not dm.arenas.decls.is_valid_id(gen_gd):
        return tid
    if not dm.arenas.decls.has_signature(gen_gd):
        return tid
    var pdecls_v = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(gen_gd).param_decls
    )
    if len(pdecls_v) == 0:
        return tid
    var dmap = Dict[DeclId, ParamExprId]()
    var n = min(len(pdecls_v), len(sub_exprs))
    for i in range(n):
        if pdecls_v[i].is_valid() and sub_exprs[i].is_valid():
            dmap[pdecls_v[i]] = sub_exprs[i]
    if len(dmap) == 0:
        return tid
    return subst_decl_refs_in_type(
        tid,
        dmap,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        fold_ops=True,
        unwrap_upcast=False,
    )
