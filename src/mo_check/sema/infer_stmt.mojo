"""Phase 3 Inference statement checking, pattern binding, for/with iteration inference, and declaration body checking."""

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
    EvalOutcomeKind,
    EvalResult,
    prove_bool_expr,
)
from mo_check.eval.comptime_core import _CT_LIST_BLOB_TAG, phase4_stmt_key
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    _collect_ast_target_syms,
    _is_uninstantiated_generic_fn,
    _unwrap_import_decl,
    eval_comptime_ast_expr,
    eval_comptime_for,
    eval_comptime_guard,
    eval_comptime_if,
    eval_comptime_match,
    resolve_mojo_source_alias_refs_in_pe,
)
from mo_check.eval.propositions import discharge_constraint_list
from mo_check.eval.sig_finalize import relower_comptime_cond_pe_eval
from mo_check.eval.stage1_fold import _pvalue_to_param_expr
from mo_check.ir.decls import (
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
    TypeConvention,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability, OriginSetElem
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.transform import pe_contains_error, subst_decl_refs_in_type
from mo_check.ir.types import (
    ArgConvention,
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.loader.param_scoping_checks import (
    check_bare_generic_struct_concrete,
    emit_unqualified_struct_param_diag,
    find_bare_decl_refs_in_expr,
    find_concrete_type_arg_refs_in_type_expr,
    is_unqualified_enclosing_struct_param,
)
from mo_check.sema.overload import (
    OverloadImplicitConvertHook,
    OverloadResolver,
    _extract_struct_type_and_params,
    _fn_type_fails_trait_bound,
    _substitute_type_with_struct_and_fn,
    check_type_param_bounds_deep,
    resolve_implicit_conversion,
)
from mo_check.sema.overload_bounds import (
    CandidateFailKind,
    _fold_where_conforms_to_sema,
)
from mo_check.sema.param_helpers import (
    extract_bool_from_pe,
    extract_origin_mut_from_type,
    extract_type_from_pe,
    is_mutable_lvalue_cvalue,
    is_nonmaterializable_literal_type,
    normalize_variadic_struct_pspan_for_decl,
    struct_param_specs_snap,
)
from mo_check.sema.param_inf import (
    ParamInfSlot,
    ParamMatcherEnv,
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    get_int_type_sema,
    is_origin_struct_type,
    is_parametric_tuple_type,
    is_std_none_or_none_struct_type,
    is_symbolic_or_deferred_type,
    is_tuple_struct_type,
    lookup_std_or_prelude_struct,
    pre_align_param,
    resolve_type_projection_sema,
    subst_mojoc_base_type_params,
    unwrap_import_decl_fast,
    unwrap_struct_generator_type,
    unwrap_upcast_downcast_pe,
)
from mo_check.sema.param_matcher import (
    ParamMatcher,
    classify_unsafe_ref_origin_conv,
    resolve_struct_or_alias_type,
)
from mo_check.sema.solver_ctx import (
    AnyValuePayload,
    ArgUnpackStyle,
    CValue,
    CallOperand,
    CallSyntax,
    DeferredObligation,
    ExprContext,
    ExprDest,
    ExprDestKind,
    InitializerSyntax,
    OverloadSet,
    PatternDeclKind,
    SolverContext,
    ValueCategory,
    _normalize_simd_param_expr_for_unify,
    is_effectively_raising,
)
from mo_check.sema.traits import (
    check_existential_usage,
    check_trait_conformance_sema,
)
from mo_check.syntax.ast import (
    AstArgConvention,
    AstArgUnpackStyle,
    AstBinaryOp,
    AstCallArg,
    AstComptimeDecl,
    AstDefDecl,
    AstCaptureConv,
    AstCaptureItem,
    AstCondClause,
    AstDictEntry,
    AstExceptClause,
    AstIfArm,
    AstMagicKind,
    AstMatchCase,
    AstParamSpec,
    AstUnaryOp,
    AstWithItem,
    ExceptClauseKind,
    ExprKind,
    FileAstArena,
)
from .infer_attr_sub import _ast_call_args_to_param_and_runtime
from .infer_common_type import (
    _check_implicitly_copyable_type,
    _check_nested_def_captures,
    _pvalue_type_id,
    _validate_ref_origin_expr,
)
from .infer_core import (
    ClosureCaptureInfo,
    FnLocalBindingInfo,
    InferControlFlow,
    InferCursor,
    RaisedErrorEntry,
    ResolvedTryInfo,
    ResolvedWithInfo,
    ResolvedWithItemInfo,
    TryRaiseSet,
    _apply_imm_capture_origin,
    _ast_expr_contains_type_of,
    _ast_expr_references_rt_arg_attr,
    _contains_inferred_attr_ref,
    _cvalue_mutability,
    _diag_type_name,
    _emit_or_dedup_bound_err_via_alias_ast,
    _expr_span,
    _find_existing_failed_alias_diag,
    _get_error_struct_type,
    _has_ast,
    _is_concrete_comptime_value_type,
    _is_explicit_comptime_value_type_ann,
    _is_concrete_non_symbolic_target,
    _is_meta_type_val,
    _is_nonfatal_ct_eval_fallback_code,
    _is_pure_int_literal_ast_expr,
    _lookup_member_on_struct_or_trait,
    _materialize_cvalue,
    _p3_key,
    _push_expr_cond_assumptions,
    _record_failed_alias_chain,
    _set_signature_preserving_resolvedness,
    _type_contains_error,
    _type_contains_error_cached,
    _unwrap_ref_cvalue,
    _update_decl_resolved_type,
    p3_stmt_key,
)
from .infer_expr import (
    make_infer_hooks,
    check,
    resolve_initializer_uvalue,
    synthesize,
)
from .infer_type_eval import (
    _ast_expr_contains_downcast,
    _ast_type_expr_has_non_self_attr_ref,
    _ast_type_expr_has_subscript_or_fn,
    _eval_type_expr,
    _make_enclosing_struct_self_type,
    _needs_ast_param_type_re_eval,
    _needs_ast_param_type_re_eval_cached,
    _normalize_decl_param_index_to_decl,
    _normalize_enclosing_param_index_to_decl,
)
from .infer_uvalue_assign import _find_var_decl_in_scope


def _ast_expr_has_nested_attr_subscript(
    ast: FileAstArena, expr_id: ExprId
) -> Bool:
    """Walks a bounded `.call` / `.attr_ref` / `.subscript` receiver spine to
    detect any nested `.subscript(.attr_ref(...), ...)` (e.g.
    `par.comptime_run[...]`, `reflect[Pair].field[0].name()`,
    `reflect[Pair].field[0].T`) (`R3-FIX-4`)."""
    var cur = expr_id
    var steps = 0
    while steps < 16 and cur.is_valid():
        steps += 1
        cur = ast.unwrap_parens(cur)
        if not cur.is_valid():
            return False
        var ck = ast.get_expr(cur).kind
        if case .subscript(sub_b, _) = ck:
            var sbu = ast.unwrap_parens(sub_b)
            if sbu.is_valid():
                if case .attr_ref(_, _, _) = ast.get_expr(sbu).kind:
                    return True
            cur = sub_b
        elif case .attr_ref(base_e, _, _) = ck:
            cur = base_e
        elif case .call(cal_e, _) = ck:
            cur = cal_e
        else:
            return False
    return False


def _resolve_list_pattern_elem_type(
    scrutinee_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    pat_scope: ScopeId,
) -> TypeId:
    """Resolves element type `T` for list patterns (`List[T]`, `Span[T, ...]`, `Array[T, N]`, etc.).
    """
    var ct = pre_align_param(scrutinee_tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return scrutinee_tid
    match dm.arenas.types.get(ct).kind:
        case .pop_array_type(_, elem_t):
            return elem_t
        case .struct_type(sd_r, psp_r):
            var psp = psp_r
            var sd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, sd_r, span
            )
            var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            if dm.arenas.decls.is_valid_id(sd):
                var pv = dm.arenas.types.param_slice_view(psp)
                if (
                    sk == StdSymbolKind.list
                    or sk == StdSymbolKind.array
                    or sk == StdSymbolKind.deque
                ) and len(pv) >= 1:
                    var et0 = extract_type_from_pe(dm, pv[0])
                    if et0.is_valid():
                        return et0
                elif StdSymbols.is_span_kind(sk):
                    for pi in range(len(pv)):
                        var eti = extract_type_from_pe(dm, pv[pi])
                        if eti.is_valid():
                            return eti
                # Fallback: inspect `__getitem__` return type on user sequences
                var gi_sym = dm.arenas.interner.intern("__getitem__")
                var ghits = _lookup_member_on_struct_or_trait(
                    scrutinee_tid, gi_sym, solver, dm, diag, span, pat_scope
                )
                for gi in range(len(ghits)):
                    var gd = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, ghits[gi], span
                    )
                    if (
                        dm.arenas.decls.is_valid_id(gd)
                        and dm.arenas.decls.get_entry(gd).kind
                        == DeclKind.fn_decl
                    ):
                        if not dm.arenas.decls.has_signature(gd):
                            try:
                                _ = solver.materialize_decl_sig(
                                    dm, diag, gd, span
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_signature(gd):
                            var gsig = dm.arenas.decls.get_signature(gd).type_id
                            if case .some(gfn) = _unpack_fn_or_generator_sig(
                                dm.arenas.types, gsig
                            ):
                                var rtid = gfn[2]
                                var rc = pre_align_param(rtid, dm.arenas.types)
                                if rc.is_valid() and Int(rc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .ref_type(inner_rt, _, _) = (
                                        dm.arenas.types.get(rc).kind
                                    ):
                                        rtid = inner_rt
                                rtid = _substitute_type_with_struct_and_fn(
                                    rtid,
                                    scrutinee_tid,
                                    sd,
                                    psp,
                                    DeclId.INVALID,
                                    List[ParamExprId](),
                                    dm,
                                    diag,
                                    span,
                                    fn_scope_resolved=False,
                                )
                                if rtid.is_valid():
                                    return rtid
        case _:
            pass
    return scrutinee_tid


def _bind_pattern_vars_from_scrutinee(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    pat_expr: ExprId,
    scrutinee_cv: CValue,
    pat_scope: ScopeId,
    stmt_id: StmtId,
    is_comptime_pat: Bool = False,
):
    if not _has_ast(cursor, dm) or not pat_expr.is_valid():
        return
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var u = ast.unwrap_parens(pat_expr)
    if not u.is_valid():
        return
    var pnode = ast.get_expr(u)
    match pnode.kind:
        case .decl_ref(sym, _):
            if sym != 0 and sym != StringInterner.SYM_WILDCARD:
                var vd = _find_var_decl_in_scope(
                    dm, pat_scope, sym, cursor.file_id, stmt_id
                )
                var bind_cv = scrutinee_cv.copy()
                if is_comptime_pat:
                    bind_cv.is_comptime = True
                    if (
                        not bind_cv.pval.__bool__()
                        and bind_cv.type_id.is_valid()
                        and not dm.arenas.types.is_error_type(bind_cv.type_id)
                        and not _is_meta_type_val(dm, bind_cv.type_id)
                        and pre_align_param(bind_cv.type_id, dm.arenas.types)
                        != dm.arenas.types.type_type()
                    ):
                        var pat_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(vd, bind_cv.type_id)
                        ) if dm.arenas.decls.is_valid_id(
                            vd
                        ) else dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(
                                DeclId.INVALID, bind_cv.type_id
                            )
                        )
                        var pat_pv = PValue.symbolic_param_expr(pat_pe)
                        bind_cv.pval = Optional[PValue](pat_pv)
                        solver.eval_ctx.bind_local(sym, pat_pv)
                if (
                    bind_cv.category == ValueCategory.lvalue
                    and dm.arenas.decls.is_valid_id(vd)
                    and not bind_cv.origin.is_valid()
                ):
                    bind_cv.origin = dm.arenas.origins.intern_param_decl_ref(
                        vd, OriginMutability.mut()
                    )
                cursor.record_expr_cvalue(u, bind_cv)
                if dm.arenas.decls.is_valid_id(vd):
                    _update_decl_resolved_type(dm, solver, vd, bind_cv.type_id)
                    cursor.record_expr_ref_decl(u, vd)
                    cursor.local_cvalues[vd] = bind_cv.copy()
                    cursor.local_sym_decls[sym] = vd
                cursor.local_sym_cvalues[sym] = bind_cv^
        case .unary_op(uop, inner):
            if (
                uop == AstUnaryOp.var_pat
                or uop == AstUnaryOp.ref_pat
                or uop == AstUnaryOp.unpack_star
            ):
                var inner_cv = scrutinee_cv.copy()
                if uop == AstUnaryOp.var_pat:
                    inner_cv.category = ValueCategory.lvalue
                _bind_pattern_vars_from_scrutinee(
                    cursor,
                    solver,
                    dm,
                    diag,
                    inner,
                    inner_cv,
                    pat_scope,
                    stmt_id,
                    is_comptime_pat,
                )
        case .call(callee, args_span):
            # `.Some(x)` or `Color.Ok(x)` pattern
            var cu = ast.unwrap_parens(callee)
            var case_sym = UInt32(0)
            var is_inferred_case = False
            if cu.is_valid():
                if case .inferred_attr_ref(msym, _) = ast.get_expr(cu).kind:
                    case_sym = msym
                    is_inferred_case = True
                elif case .attr_ref(_, msym, _) = ast.get_expr(cu).kind:
                    case_sym = msym
            var av = ast.view_call_args(args_span)
            var call_args_copy = List[AstCallArg](capacity=len(av))
            for ai in range(len(av)):
                call_args_copy.append(av[ai])
            var is_struct_call_pat = False
            var pat_struct_decl = DeclId.INVALID
            if case_sym == 0 and cu.is_valid():
                if case .decl_ref(csym_p, _) = ast.get_expr(cu).kind:
                    var chits = dm.arenas.scopes.lookup_lexical(
                        pat_scope, csym_p
                    )
                    for chi in range(len(chits)):
                        var cd = _unwrap_import_decl_for_param_inf(
                            dm, diag, solver, chits[chi], pnode.span
                        )
                        if (
                            dm.arenas.decls.is_valid_id(cd)
                            and dm.arenas.decls.get_entry(cd).kind
                            == DeclKind.struct_decl
                        ):
                            is_struct_call_pat = True
                            pat_struct_decl = cd
                            break
            if is_struct_call_pat:
                for ai in range(len(call_args_copy)):
                    if (
                        call_args_copy[ai].unpack_style
                        != AstArgUnpackStyle.keyword
                        or call_args_copy[ai].keyword_sym == 0
                    ):
                        _ = diag.emit(
                            "invalid-pattern",
                            call_args_copy[ai].span,
                            (
                                "struct patterns do not support positional or"
                                " unpacked arguments"
                            ),
                        )
                        return
                var st_al_c = pre_align_param(
                    scrutinee_cv.type_id, dm.arenas.types
                )
                var st_psp_c = SliceSpan.EMPTY
                if st_al_c.is_valid() and Int(st_al_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(_, psp_rc) = dm.arenas.types.get(
                        st_al_c
                    ).kind:
                        st_psp_c = psp_rc
                for ai in range(len(call_args_copy)):
                    var fsym_c = call_args_copy[ai].keyword_sym
                    var f_tid = scrutinee_cv.type_id
                    var fhits_c = _lookup_member_on_struct_or_trait(
                        scrutinee_cv.type_id,
                        fsym_c,
                        solver,
                        dm,
                        diag,
                        call_args_copy[ai].span,
                        pat_scope,
                    )
                    for fi in range(len(fhits_c)):
                        var fd_c = _unwrap_import_decl_for_param_inf(
                            dm,
                            diag,
                            solver,
                            fhits_c[fi],
                            call_args_copy[ai].span,
                        )
                        if (
                            dm.arenas.decls.is_valid_id(fd_c)
                            and dm.arenas.decls.get_entry(fd_c).kind
                            == DeclKind.field_decl
                        ):
                            if not dm.arenas.decls.has_signature(fd_c):
                                try:
                                    _ = solver.materialize_decl_sig(
                                        dm, diag, fd_c, call_args_copy[ai].span
                                    )
                                except:
                                    pass
                            if dm.arenas.decls.has_signature(fd_c):
                                var raw_ft_c = dm.arenas.decls.get_signature(
                                    fd_c
                                ).type_id
                                if dm.arenas.decls.is_valid_id(pat_struct_decl):
                                    raw_ft_c = (
                                        _substitute_type_with_struct_and_fn(
                                            raw_ft_c,
                                            scrutinee_cv.type_id,
                                            pat_struct_decl,
                                            st_psp_c,
                                            DeclId.INVALID,
                                            List[ParamExprId](),
                                            dm,
                                            diag,
                                            call_args_copy[ai].span,
                                            fn_scope_resolved=False,
                                        )
                                    )
                                if raw_ft_c.is_valid():
                                    f_tid = raw_ft_c
                                    break
                    var fcv_c = CValue(
                        f_tid,
                        scrutinee_cv.origin,
                        scrutinee_cv.category,
                        is_comptime_pat,
                        None,
                    )
                    _bind_pattern_vars_from_scrutinee(
                        cursor,
                        solver,
                        dm,
                        diag,
                        call_args_copy[ai].value,
                        fcv_c,
                        pat_scope,
                        stmt_id,
                        is_comptime_pat,
                    )
                return
            var arg_exprs = List[ExprId](capacity=len(call_args_copy))
            for ai in range(len(call_args_copy)):
                arg_exprs.append(call_args_copy[ai].value)
            var eff_scrut_tid = resolve_type_projection_sema(
                scrutinee_cv.type_id, solver, dm, diag, pnode.span
            )
            var payload_types = _resolve_enum_case_payload_types(
                eff_scrut_tid, case_sym, solver, dm, diag, pnode.span
            )
            if (
                is_inferred_case
                and case_sym != 0
                and len(payload_types) == 0
                and scrutinee_cv.type_id.is_valid()
                and not dm.arenas.types.is_error_type(scrutinee_cv.type_id)
                and not is_symbolic_or_deferred_type(dm, scrutinee_cv.type_id)
            ):
                var sc_al = pre_align_param(
                    scrutinee_cv.type_id, dm.arenas.types
                )
                if sc_al.is_valid() and Int(sc_al.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(sc_sd_r, _) = dm.arenas.types.get(
                        sc_al
                    ).kind:
                        var sc_sd = _unwrap_import_decl_for_param_inf(
                            dm, diag, solver, sc_sd_r, pnode.span
                        )
                        if dm.arenas.decls.is_valid_id(sc_sd):
                            var sc_k = dm.arenas.std_symbols.kind_of_decl(sc_sd)
                            var c_nm = dm.arenas.interner.resolve_ref(case_sym)
                            var c_is_some = (
                                case_sym == StringInterner.SYM_SOME_LOWER
                                or StdSymbols.classify_sym(
                                    case_sym, dm.arenas.interner
                                )[0]
                                == StdSymbolKind.some
                            )
                            var c_is_none = (
                                case_sym == StringInterner.SYM_NONE_LOWER
                                or c_nm == "None"
                            )
                            var is_std_opt_case = (
                                StdSymbols.is_optional_kind(sc_k)
                                and (c_is_some or c_is_none)
                            ) or (sc_k == StdSymbolKind.none_type and c_is_none)
                            if not is_std_opt_case:
                                var mhits_p = _lookup_member_on_struct_or_trait(
                                    scrutinee_cv.type_id,
                                    case_sym,
                                    solver,
                                    dm,
                                    diag,
                                    pnode.span,
                                    pat_scope,
                                )
                                if len(mhits_p) == 0:
                                    _ = diag.emit(
                                        "invalid-pattern",
                                        pnode.span,
                                        String(
                                            "cannot resolve inferred member '.",
                                            c_nm,
                                            "' on type '",
                                            _diag_type_name(
                                                dm, scrutinee_cv.type_id
                                            ),
                                            "'",
                                        ),
                                    )
            for ai in range(len(arg_exprs)):
                var pt = (
                    payload_types[ai] if ai
                    < len(payload_types) else scrutinee_cv.type_id
                )
                var pcv = CValue(
                    pt,
                    scrutinee_cv.origin,
                    scrutinee_cv.category,
                    is_comptime_pat,
                    None,
                )
                _bind_pattern_vars_from_scrutinee(
                    cursor,
                    solver,
                    dm,
                    diag,
                    arg_exprs[ai],
                    pcv,
                    pat_scope,
                    stmt_id,
                    is_comptime_pat,
                )
        case .tuple_lit(espan):
            var ev = ast.view_expr_ids(espan)
            var ev_list = List[ExprId](capacity=len(ev))
            for ti in range(len(ev)):
                ev_list.append(ev[ti])
            if case .some(tup_ts) = is_tuple_struct_type(
                dm, scrutinee_cv.type_id
            ):
                for ti in range(len(ev_list)):
                    var pt = (
                        tup_ts[ti] if ti < len(tup_ts) else scrutinee_cv.type_id
                    )
                    var pcv = CValue(
                        pt,
                        scrutinee_cv.origin,
                        scrutinee_cv.category,
                        is_comptime_pat,
                        None,
                    )
                    _bind_pattern_vars_from_scrutinee(
                        cursor,
                        solver,
                        dm,
                        diag,
                        ev_list[ti],
                        pcv,
                        pat_scope,
                        stmt_id,
                        is_comptime_pat,
                    )
            else:
                for ti in range(len(ev_list)):
                    _bind_pattern_vars_from_scrutinee(
                        cursor,
                        solver,
                        dm,
                        diag,
                        ev_list[ti],
                        scrutinee_cv,
                        pat_scope,
                        stmt_id,
                        is_comptime_pat,
                    )
        case .binary_op(bop, lhs, rhs):
            if bop == AstBinaryOp.bit_or or bop == AstBinaryOp.as_pat:
                _bind_pattern_vars_from_scrutinee(
                    cursor,
                    solver,
                    dm,
                    diag,
                    lhs,
                    scrutinee_cv,
                    pat_scope,
                    stmt_id,
                    is_comptime_pat,
                )
                _bind_pattern_vars_from_scrutinee(
                    cursor,
                    solver,
                    dm,
                    diag,
                    rhs,
                    scrutinee_cv,
                    pat_scope,
                    stmt_id,
                    is_comptime_pat,
                )
        case .list_lit(espan):
            var ev = ast.view_expr_ids(espan)
            var ev_list = List[ExprId](capacity=len(ev))
            for li in range(len(ev)):
                ev_list.append(ev[li])
            var elem_tid = _resolve_list_pattern_elem_type(
                scrutinee_cv.type_id, solver, dm, diag, pnode.span, pat_scope
            )
            var elem_cv = CValue(
                elem_tid,
                scrutinee_cv.origin,
                scrutinee_cv.category,
                is_comptime_pat,
                None,
            )
            for li in range(len(ev_list)):
                var sub_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                    ev_list[li]
                )
                var is_starred = False
                if sub_u.is_valid():
                    if case .unary_op(suop, _) = (
                        dm.files.asts[Int(cursor.ast_idx)].get_expr(sub_u).kind
                    ):
                        if suop == AstUnaryOp.unpack_star:
                            is_starred = True
                _bind_pattern_vars_from_scrutinee(
                    cursor,
                    solver,
                    dm,
                    diag,
                    ev_list[li],
                    scrutinee_cv if is_starred else elem_cv,
                    pat_scope,
                    stmt_id,
                    is_comptime_pat,
                )
        case .set_init_lit(entries_span):
            var dv = ast.view_dict_entries(entries_span)
            var entries = List[AstDictEntry](capacity=len(dv))
            var has_positional = False
            for di in range(len(dv)):
                entries.append(dv[di])
                if not dv[di].is_kw_field:
                    has_positional = True
            var st_aligned = pre_align_param(
                scrutinee_cv.type_id, dm.arenas.types
            )
            var st_sd = DeclId.INVALID
            var st_pspan = SliceSpan.EMPTY
            if st_aligned.is_valid() and Int(st_aligned.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(sd_r, psp_r) = dm.arenas.types.get(
                    st_aligned
                ).kind:
                    var sd_copy = sd_r
                    st_pspan = psp_r
                    st_sd = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, sd_copy, pnode.span
                    )
            if len(entries) > 0:
                var is_concrete_scrut = (
                    scrutinee_cv.type_id.is_valid()
                    and not dm.arenas.types.is_error_type(scrutinee_cv.type_id)
                    and not is_symbolic_or_deferred_type(
                        dm, scrutinee_cv.type_id
                    )
                )
                if is_concrete_scrut and (
                    not dm.arenas.decls.is_valid_id(st_sd)
                    or dm.arenas.decls.get_entry(st_sd).kind
                    != DeclKind.struct_decl
                ):
                    _ = diag.emit(
                        "invalid-pattern",
                        pnode.span,
                        String(
                            (
                                "initializer-list patterns require a struct"
                                " subject, got '"
                            ),
                            _diag_type_name(dm, scrutinee_cv.type_id),
                            "'",
                        ),
                    )
                    return
                if has_positional:
                    var field_names = List[String]()
                    if dm.arenas.decls.is_valid_id(st_sd):
                        if not dm.arenas.decls.has_body(
                            st_sd
                        ) and not dm.active_decls.contains(st_sd):
                            try:
                                _ = dm.materialize_decl_body(
                                    diag, st_sd, pnode.span
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_body(st_sd):
                            var chv = dm.arenas.decls.decl_ids_view(
                                dm.arenas.decls.get_body(st_sd).child_decls
                            )
                            for ci in range(len(chv)):
                                var cd = chv[ci]
                                if (
                                    dm.arenas.decls.is_valid_id(cd)
                                    and dm.arenas.decls.get_entry(cd).kind
                                    == DeclKind.field_decl
                                ):
                                    var fnm = String(
                                        dm.arenas.interner.resolve_ref(
                                            dm.arenas.decls.get_entry(
                                                cd
                                            ).name_sym
                                        )
                                    )
                                    if fnm.byte_length() > 0:
                                        field_names.append(fnm^)
                    var msg = String(
                        "initializer-list patterns require field names"
                    )
                    if len(field_names) > 0:
                        var sug = String("")
                        var lim = min(len(field_names), len(entries))
                        for si in range(lim):
                            if si > 0:
                                sug += ", "
                            sug += field_names[si] + "=..."
                        msg += "; use named field syntax like '{" + sug + "}'"
                    _ = diag.emit("invalid-pattern", pnode.span, msg)
                    return
            for di in range(len(entries)):
                if not entries[di].is_kw_field:
                    continue
                var ku = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                    entries[di].key
                )
                var field_tid = scrutinee_cv.type_id
                if ku.is_valid():
                    var kuk = (
                        dm.files.asts[Int(cursor.ast_idx)].get_expr(ku).kind
                    )
                    if case .decl_ref(fsym, _) = kuk:
                        var fhits = _lookup_member_on_struct_or_trait(
                            scrutinee_cv.type_id,
                            fsym,
                            solver,
                            dm,
                            diag,
                            entries[di].span,
                            pat_scope,
                        )
                        for fi in range(len(fhits)):
                            var fd = _unwrap_import_decl_for_param_inf(
                                dm, diag, solver, fhits[fi], entries[di].span
                            )
                            if (
                                dm.arenas.decls.is_valid_id(fd)
                                and dm.arenas.decls.get_entry(fd).kind
                                == DeclKind.field_decl
                            ):
                                if not dm.arenas.decls.has_signature(fd):
                                    try:
                                        _ = solver.materialize_decl_sig(
                                            dm, diag, fd, entries[di].span
                                        )
                                    except:
                                        pass
                                if dm.arenas.decls.has_signature(fd):
                                    var raw_ft = dm.arenas.decls.get_signature(
                                        fd
                                    ).type_id
                                    if dm.arenas.decls.is_valid_id(st_sd):
                                        raw_ft = (
                                            _substitute_type_with_struct_and_fn(
                                                raw_ft,
                                                scrutinee_cv.type_id,
                                                st_sd,
                                                st_pspan,
                                                DeclId.INVALID,
                                                List[ParamExprId](),
                                                dm,
                                                diag,
                                                entries[di].span,
                                                fn_scope_resolved=False,
                                            )
                                        )
                                    if raw_ft.is_valid():
                                        field_tid = raw_ft
                                        break
                var fcv = CValue(
                    field_tid,
                    scrutinee_cv.origin,
                    scrutinee_cv.category,
                    is_comptime_pat,
                    None,
                )
                _bind_pattern_vars_from_scrutinee(
                    cursor,
                    solver,
                    dm,
                    diag,
                    entries[di].value,
                    fcv,
                    pat_scope,
                    stmt_id,
                    is_comptime_pat,
                )
        case .inferred_attr_ref(msym_p, _):
            if (
                msym_p != 0
                and scrutinee_cv.type_id.is_valid()
                and not dm.arenas.types.is_error_type(scrutinee_cv.type_id)
                and not is_symbolic_or_deferred_type(dm, scrutinee_cv.type_id)
            ):
                var sc_al_i = pre_align_param(
                    scrutinee_cv.type_id, dm.arenas.types
                )
                if sc_al_i.is_valid() and Int(sc_al_i.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(sc_sd_ri, _) = dm.arenas.types.get(
                        sc_al_i
                    ).kind:
                        var sc_sdi = _unwrap_import_decl_for_param_inf(
                            dm, diag, solver, sc_sd_ri, pnode.span
                        )
                        if dm.arenas.decls.is_valid_id(sc_sdi):
                            var sc_ki = dm.arenas.std_symbols.kind_of_decl(
                                sc_sdi
                            )
                            var m_nmi = dm.arenas.interner.resolve_ref(msym_p)
                            var m_is_some = (
                                msym_p == StringInterner.SYM_SOME_LOWER
                                or StdSymbols.classify_sym(
                                    msym_p, dm.arenas.interner
                                )[0]
                                == StdSymbolKind.some
                            )
                            var m_is_none = (
                                msym_p == StringInterner.SYM_NONE_LOWER
                                or m_nmi == "None"
                            )
                            var is_std_opt_m = (
                                StdSymbols.is_optional_kind(sc_ki)
                                and (m_is_some or m_is_none)
                            ) or (
                                sc_ki == StdSymbolKind.none_type and m_is_none
                            )
                            if not is_std_opt_m:
                                var mhits_i = _lookup_member_on_struct_or_trait(
                                    scrutinee_cv.type_id,
                                    msym_p,
                                    solver,
                                    dm,
                                    diag,
                                    pnode.span,
                                    pat_scope,
                                )
                                if len(mhits_i) == 0:
                                    _ = diag.emit(
                                        "invalid-pattern",
                                        pnode.span,
                                        String(
                                            "cannot resolve inferred member '.",
                                            m_nmi,
                                            "' on type '",
                                            _diag_type_name(
                                                dm, scrutinee_cv.type_id
                                            ),
                                            "'",
                                        ),
                                    )
        case _:
            pass


def _resolve_enum_case_payload_types(
    scrutinee_tid: TypeId,
    case_sym: UInt32,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> List[TypeId]:
    var out = List[TypeId]()
    if case_sym == 0:
        return out^
    var ct = pre_align_param(scrutinee_tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return out^
    var ckind = dm.arenas.types.get(ct).kind
    if case .struct_type(sd_raw, pspan) = ckind:
        var sd = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, sd_raw, span
        )
        if not dm.arenas.decls.is_valid_id(sd):
            return out^
        var sd_k = dm.arenas.std_symbols.kind_of_decl(sd)
        # Fast path for stdlib `Optional[T]` / `OptionalReg[T]` `EnumLike` `.some(x)` / `.Some(x)`
        if StdSymbols.is_optional_kind(sd_k) and (
            case_sym == StringInterner.SYM_SOME_LOWER
            or StdSymbols.classify_sym(case_sym, dm.arenas.interner)[0]
            == StdSymbolKind.some
        ):
            var pv = dm.arenas.types.param_slice_view(pspan)
            if len(pv) > 0:
                var p0 = unwrap_upcast_downcast_pe(dm, pv[0])
                if p0.is_valid() and Int(p0.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(p0.raw)]:
                        case .value(v0):
                            if case .type_val(et) = v0:
                                out.append(et)
                                return out^
                        case .type_param(et, _):
                            out.append(et)
                            return out^
                        case .param_decl_ref(pd_et, _):
                            out.append(
                                dm.arenas.types.intern(
                                    TypeKind.param_decl_type(pd_et)
                                )
                            )
                            return out^
                        case .param_index_ref(d_et, i_et, _):
                            out.append(
                                dm.arenas.types.intern(
                                    TypeKind.param_index_type(d_et, i_et)
                                )
                            )
                            return out^
                        case _:
                            pass
        # Check `__enum` `enum_case_decl`
        if not dm.arenas.decls.has_body(sd) and not dm.active_decls.contains(
            sd
        ):
            try:
                _ = dm.materialize_decl_body(diag, sd, span)
            except:
                pass
        if not dm.arenas.decls.has_signature(sd):
            try:
                _ = solver.materialize_decl_sig(dm, diag, sd, span)
            except:
                pass
        if dm.arenas.decls.has_signature(sd):
            var ms = dm.arenas.decls.get_signature(sd).members_scope
            if ms.is_valid():
                var hits = dm.arenas.scopes.lookup_local(ms, case_sym)
                for i in range(len(hits)):
                    var hd = hits[i]
                    if (
                        dm.arenas.decls.is_valid_id(hd)
                        and dm.arenas.decls.get_entry(hd).kind
                        == DeclKind.enum_case_decl
                    ):
                        if not dm.arenas.decls.has_signature(hd):
                            try:
                                _ = solver.materialize_decl_sig(
                                    dm, diag, hd, span
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_signature(hd):
                            var ctid = dm.arenas.decls.get_signature(hd).type_id
                            ctid = _substitute_type_with_struct_and_fn(
                                ctid,
                                scrutinee_tid,
                                sd,
                                pspan,
                                DeclId.INVALID,
                                List[ParamExprId](),
                                dm,
                                diag,
                                span,
                                fn_scope_resolved=False,
                            )
                            if case .some(ts) = is_tuple_struct_type(dm, ctid):
                                return ts.copy()
                            var c_aligned = pre_align_param(
                                ctid, dm.arenas.types
                            )
                            if c_aligned.is_valid() and Int(
                                c_aligned.raw
                            ) < Int(dm.arenas.types.count()):
                                if case .tuple_type(
                                    ptspan
                                ) = dm.arenas.types.get(c_aligned).kind:
                                    var ptv = dm.arenas.types.type_slice_view(
                                        ptspan
                                    )
                                    for pi in range(len(ptv)):
                                        out.append(ptv[pi])
                                    return out^
                            out.append(ctid)
                            return out^
    return out^


def _poison_tuple_var_targets(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    target_e: ExprId,
    init_e: ExprId,
    sid: StmtId,
    did: DiagId,
):
    var t_syms = List[Tuple[UInt32, FileSpan]]()
    _collect_ast_target_syms(
        dm.files.asts[Int(cursor.ast_idx)], target_e, t_syms
    )
    for ti in range(len(t_syms)):
        var vd = _find_var_decl_in_scope(
            dm, cursor.scope, t_syms[ti][0], cursor.file_id, sid
        )
        if dm.arenas.decls.is_valid_id(vd):
            dm.arenas.decls.mark_erroneous(vd, did)
            solver.m4.decl_poisoned[vd] = did
    if cursor.file_id.is_valid():
        cursor.poisoned_exprs.add(_p3_key(cursor.file_id, init_e))


def _classify_tuple_pat_elem_mode(
    ast: FileAstArena, elem_e: ExprId, default_mode: UInt8
) -> UInt8:
    """Classifies one element of a tuple pattern (`#7767`):
    0 = borrow/imm bind, 1 = owned `var`, 2 = `ref`, 3 = wildcard/non-binding.
    """
    var cur = ast.unwrap_parens(elem_e)
    if not cur.is_valid():
        return 3
    match ast.get_expr(cur).kind:
        case .discard_lit():
            return 3
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.var_pat:
                return 1
            if uop == AstUnaryOp.ref_pat:
                return 2
            return _classify_tuple_pat_elem_mode(ast, inner, default_mode)
        case .decl_ref(sym, _):
            if sym == 0 or sym == StringInterner.SYM_WILDCARD:
                return 3
            return default_mode
        case _:
            return 3


def _check_mixed_ref_var_tuple_copyability(
    ast_idx: UInt32,
    pat_e: ExprId,
    rhs_tid: TypeId,
    rhs_is_rvalue_or_transfer: Bool,
    has_guard: Bool,
    default_mode: UInt8,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    fallback_span: FileSpan,
):
    """Enforces Mojo `#7767` (`d0c3ae51a1`): when destructuring or matching a
    tuple with mixed `ref`/borrow and owned `var` bindings (or a guarded arm /
    borrowed tuple subject), the aggregate tuple storage must remain alive, so
    every owned `var` element requires `ImplicitlyCopyable`."""
    if not pat_e.is_valid() or not rhs_tid.is_valid():
        return
    if Int(ast_idx) >= len(dm.files.asts):
        return
    var pu = dm.files.asts[Int(ast_idx)].unwrap_parens(pat_e)
    if not pu.is_valid():
        return
    if case .tuple_lit(espan) = dm.files.asts[Int(ast_idx)].get_expr(pu).kind:
        var tup_opt = is_tuple_struct_type(dm, rhs_tid)
        if not tup_opt:
            return
        var elem_tids = tup_opt.take()
        var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
        var sub_pats = List[ExprId](capacity=len(ev))
        for i in range(len(ev)):
            sub_pats.append(ev[i])
        if len(sub_pats) != len(elem_tids):
            return
        var modes = List[UInt8](capacity=len(sub_pats))
        var has_ref_or_borrow = False
        var has_var = False
        for i in range(len(sub_pats)):
            var m = _classify_tuple_pat_elem_mode(
                dm.files.asts[Int(ast_idx)], sub_pats[i], default_mode
            )
            modes.append(m)
            if m == 0 or m == 2:
                has_ref_or_borrow = True
            elif m == 1:
                has_var = True
        var cannot_split = (
            not rhs_is_rvalue_or_transfer or has_guard or has_ref_or_borrow
        )
        if cannot_split and has_var:
            for i in range(len(sub_pats)):
                if modes[i] == 1:
                    var etid = elem_tids[i]
                    if etid.is_valid() and not is_symbolic_or_deferred_type(
                        dm, etid
                    ):
                        var ic_sp = (
                            dm.files.asts[Int(ast_idx)]
                            .get_expr(sub_pats[i])
                            .span
                        )
                        if not ic_sp.file.is_valid():
                            ic_sp = fallback_span
                        if (
                            _check_implicitly_copyable_type(
                                etid, solver, dm, diag, ic_sp
                            )
                            == TriBool.no
                        ):
                            _ = diag.emit(
                                "E-NON-IMPLICITLY-COPYABLE",
                                ic_sp,
                                String(
                                    "value of type '",
                                    _diag_type_name(dm, etid),
                                    (
                                        "' cannot be implicitly copied, it does"
                                        " not conform to 'ImplicitlyCopyable'"
                                    ),
                                ),
                            )


def _bind_nested_tuple_var_pattern(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    pat_e: ExprId,
    rhs_tid: TypeId,
    root_target_e: ExprId,
    init_e: ExprId,
    sid: StmtId,
    stmt_span: FileSpan,
    is_ref_default: Bool = False,
    rhs_is_rvalue: Bool = True,
    depth: Int = 0,
) -> Bool:
    """Recursively destructures nested tuple `var (a, (b, c)) = rhs` and mixed
    `var a, ref b = rhs` in lockstep with nested `Tuple[...]` RHS types,
    validating arity at every nesting level and `#7767` copyability."""
    if not pat_e.is_valid():
        return True
    if depth > 16:
        var did_d = diag.emit(
            "depth-limit-exceeded",
            stmt_span,
            "nested tuple destructuring exceeds maximum recursion depth",
        )
        _poison_tuple_var_targets(
            cursor, solver, dm, root_target_e, init_e, sid, did_d
        )
        return False
    var pu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(pat_e)
    if not pu.is_valid():
        return True
    var pk = dm.files.asts[Int(cursor.ast_idx)].get_expr(pu).kind
    if case .unary_op(uop, inner) = pk:
        if uop == AstUnaryOp.var_pat:
            return _bind_nested_tuple_var_pattern(
                cursor,
                solver,
                dm,
                diag,
                inner,
                rhs_tid,
                root_target_e,
                init_e,
                sid,
                stmt_span,
                is_ref_default=False,
                rhs_is_rvalue=rhs_is_rvalue,
                depth=depth + 1,
            )
        elif uop == AstUnaryOp.ref_pat:
            return _bind_nested_tuple_var_pattern(
                cursor,
                solver,
                dm,
                diag,
                inner,
                rhs_tid,
                root_target_e,
                init_e,
                sid,
                stmt_span,
                is_ref_default=True,
                rhs_is_rvalue=rhs_is_rvalue,
                depth=depth + 1,
            )
    if case .tuple_lit(espan) = pk:
        var ev = dm.files.asts[Int(cursor.ast_idx)].view_expr_ids(espan)
        var sub_pats = List[ExprId](capacity=len(ev))
        for i in range(len(ev)):
            sub_pats.append(ev[i])
        if is_parametric_tuple_type(dm, rhs_tid):
            var did = diag.emit(
                "tuple-unpack-mismatch",
                stmt_span,
                String(
                    "cannot unpack value of parametric tuple type '",
                    _diag_type_name(dm, rhs_tid),
                    "' into ",
                    String(len(sub_pats)),
                    " values",
                ),
            )
            _poison_tuple_var_targets(
                cursor, solver, dm, root_target_e, init_e, sid, did
            )
            return False
        var rhs_elems_opt = is_tuple_struct_type(dm, rhs_tid)
        if not rhs_elems_opt:
            var did = diag.emit(
                "tuple-unpack-mismatch",
                stmt_span,
                String(
                    "cannot unpack non-tuple value of type '",
                    _diag_type_name(dm, rhs_tid),
                    "'",
                ),
            )
            _poison_tuple_var_targets(
                cursor, solver, dm, root_target_e, init_e, sid, did
            )
            return False
        var rhs_elem_types = rhs_elems_opt.take()
        if len(rhs_elem_types) != len(sub_pats):
            var did = diag.emit(
                "tuple-unpack-mismatch",
                stmt_span,
                String(
                    "cannot unpack tuple of size ",
                    String(len(rhs_elem_types)),
                    " into ",
                    String(len(sub_pats)),
                    " values",
                ),
            )
            _poison_tuple_var_targets(
                cursor, solver, dm, root_target_e, init_e, sid, did
            )
            return False
        # `#7767`: check mixed `ref`+`var` temporary tuple copyability!
        _check_mixed_ref_var_tuple_copyability(
            cursor.ast_idx,
            pu,
            rhs_tid,
            rhs_is_rvalue,
            False,
            UInt8(2) if is_ref_default else UInt8(1),
            solver,
            dm,
            diag,
            stmt_span,
        )
        for ti in range(len(sub_pats)):
            if not _bind_nested_tuple_var_pattern(
                cursor,
                solver,
                dm,
                diag,
                sub_pats[ti],
                rhs_elem_types[ti],
                root_target_e,
                init_e,
                sid,
                stmt_span,
                is_ref_default=is_ref_default,
                rhs_is_rvalue=rhs_is_rvalue,
                depth=depth + 1,
            ):
                return False
        return True
    if case .decl_ref(sym_i, _) = pk:
        var sym_val: UInt32 = sym_i
        if sym_val != 0 and sym_val != StringInterner.SYM_WILDCARD:
            var vd = _find_var_decl_in_scope(
                dm, cursor.scope, sym_val, cursor.file_id, sid
            )
            var var_mut = OriginMutability.imm() if is_ref_default else (
                OriginMutability.mut()
            )
            var var_cat = (
                ValueCategory.bvalue if is_ref_default else ValueCategory.lvalue
            )
            if dm.arenas.decls.is_valid_id(vd):
                _update_decl_resolved_type(dm, solver, vd, rhs_tid)
                var oid = dm.arenas.origins.intern_param_decl_ref(vd, var_mut)
                var tup_cv = CValue(
                    rhs_tid,
                    oid,
                    var_cat,
                    False,
                    None,
                )
                cursor.local_cvalues[vd] = tup_cv.copy()
                cursor.record_local_binding(
                    cursor.enclosing_decl,
                    FnLocalBindingInfo(
                        vd,
                        sym_val,
                        rhs_tid,
                        oid,
                        ArgConvention.ref_arg if is_ref_default else (
                            ArgConvention.owned_var
                        ),
                        False,
                        False,
                        is_ref_default,
                        is_ref_default,
                        stmt_span,
                    ),
                )
                cursor.local_sym_decls[sym_val] = vd
                cursor.local_sym_cvalues[sym_val] = tup_cv^
            else:
                cursor.local_sym_cvalues[sym_val] = CValue(
                    rhs_tid,
                    OriginId.INVALID,
                    var_cat,
                    False,
                    None,
                )
    return True


def _extract_var_address_space_decorator(
    decs_span: SliceSpan,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    stmt_span: FileSpan,
) -> ParamExprId:
    """Evaluates `@__address_space(...)` on a local `var` into a `ParamExprId`.
    """
    if decs_span.is_empty() or not _has_ast(cursor, dm):
        return ParamExprId.INVALID
    var dec_ids = List[ExprId]()
    var dv = dm.files.asts[Int(cursor.ast_idx)].view_expr_ids(decs_span)
    for di in range(len(dv)):
        dec_ids.append(dv[di])
    var arg_e = ExprId.INVALID
    for di in range(len(dec_ids)):
        var du = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(dec_ids[di])
        if not du.is_valid():
            continue
        if case .call(cal_e, args_sp) = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(du).kind
        ):
            var cu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(cal_e)
            if not cu.is_valid():
                continue
            if case .decl_ref(dsym, _) = (
                dm.files.asts[Int(cursor.ast_idx)].get_expr(cu).kind
            ):
                if (
                    dm.arenas.interner.resolve_ref(dsym) == "__address_space"
                    and args_sp.count == 1
                ):
                    var av = dm.files.asts[Int(cursor.ast_idx)].view_call_args(
                        args_sp
                    )
                    arg_e = av[0].value
                    break
    if not arg_e.is_valid():
        return ParamExprId.INVALID
    var as_sd = lookup_std_or_prelude_struct(
        StdSymbols.canonical_name(StdSymbolKind.address_space),
        solver,
        dm,
        diag,
        stmt_span,
    )
    if not dm.arenas.decls.is_valid_id(as_sd):
        return ParamExprId.INVALID
    var as_tid = dm.arenas.types.intern(
        TypeKind.struct_type(as_sd, SliceSpan.EMPTY)
    )
    var _sp_as = diag.begin_spec_scope()
    var as_tok = solver.begin_trial(diag)
    var as_cv = check(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        arg_e,
        ExprDest.for_type(ExprContext.value, as_tid, False),
    )
    solver.rollback_trial(as_tok, diag)
    diag.end_spec_scope_rollback(_sp_as)
    if case .some(as_pv) = as_cv.pval:
        if case .symbolic_param_expr(as_spe) = as_pv:
            return as_spe
        return dm.arenas.param_exprs.intern(ParamExprNode.value(as_pv))
    return ParamExprId.INVALID


def _check_var_decl_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
    decs_span: SliceSpan,
    target_e: ExprId,
    type_ann: ExprId,
    init_e: ExprId,
    is_ref: Bool,
    stmt_span: FileSpan,
) -> InferControlFlow:
    var ann_tid = TypeId.INVALID
    if type_ann.is_valid():
        ann_tid = _eval_type_expr(
            make_infer_hooks(),
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            type_ann,
            cursor.scope,
            require_concrete=not init_e.is_valid(),
        )
        if dm.arenas.types.is_error_type(ann_tid):
            if cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, type_ann))
                if init_e.is_valid():
                    cursor.poisoned_exprs.add(_p3_key(cursor.file_id, init_e))
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(ann_tid).kind:
                ed = d
            var t_syms = List[Tuple[UInt32, FileSpan]]()
            _collect_ast_target_syms(
                dm.files.asts[Int(cursor.ast_idx)], target_e, t_syms
            )
            for ti in range(len(t_syms)):
                var vd = _find_var_decl_in_scope(
                    dm, cursor.scope, t_syms[ti][0], cursor.file_id, sid
                )
                if dm.arenas.decls.is_valid_id(vd) and ed.is_valid():
                    dm.arenas.decls.mark_erroneous(vd, ed)
                    solver.m4.decl_poisoned[vd] = ed
            return InferControlFlow.normal
        # Reject `Some[Trait]` in `var` annotation (`T2-E11`)
        if not is_ref:
            if case .some(edid) = check_existential_usage(
                dm, diag, ann_tid, "variable annotation", stmt_span
            ):
                var t_syms = List[Tuple[UInt32, FileSpan]]()
                _collect_ast_target_syms(
                    dm.files.asts[Int(cursor.ast_idx)], target_e, t_syms
                )
                for ti in range(len(t_syms)):
                    var vd = _find_var_decl_in_scope(
                        dm, cursor.scope, t_syms[ti][0], cursor.file_id, sid
                    )
                    if dm.arenas.decls.is_valid_id(vd):
                        dm.arenas.decls.mark_erroneous(vd, edid)
                        solver.m4.decl_poisoned[vd] = edid
                if cursor.file_id.is_valid() and init_e.is_valid():
                    cursor.poisoned_exprs.add(_p3_key(cursor.file_id, init_e))
                return InferControlFlow.normal

    ref ast_tgt = dm.files.asts[Int(cursor.ast_idx)]
    var tu = ast_tgt.unwrap_parens(target_e)
    var is_tuple_tgt = False
    if tu.is_valid():
        if case .tuple_lit(_) = ast_tgt.get_expr(tu).kind:
            is_tuple_tgt = True

    # Tuple destructuring `var a, b = rhs` / `var (a, (b, c)) = rhs` (`05` §4.3, `T2-E4`, `P1-2`)
    if is_tuple_tgt and init_e.is_valid():
        var rhs_cv = check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            init_e,
            ExprDest.unguided(ExprContext.var_init),
        )
        if dm.arenas.types.is_error_type(rhs_cv.type_id):
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(rhs_cv.type_id).kind:
                ed = d
            if ed.is_valid():
                _poison_tuple_var_targets(
                    cursor, solver, dm, target_e, init_e, sid, ed
                )
            elif cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, init_e))
            return InferControlFlow.normal
        var rhs_is_rv_t = rhs_cv.category == ValueCategory.rvalue
        if init_e.is_valid():
            var init_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                init_e
            )
            if init_u.is_valid():
                if case .unary_op(uop_i, _) = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(init_u).kind
                ):
                    if uop_i == AstUnaryOp.transfer_caret:
                        rhs_is_rv_t = True
        _ = _bind_nested_tuple_var_pattern(
            cursor,
            solver,
            dm,
            diag,
            tu,
            rhs_cv.type_id,
            target_e,
            init_e,
            sid,
            stmt_span,
            is_ref_default=is_ref,
            rhs_is_rvalue=rhs_is_rv_t,
        )
        return InferControlFlow.normal

    # Single-target `var x [: T] [= init_e]` or `ref r [: T] = init_e`
    var target_sym = UInt32(0)
    var t_syms = List[Tuple[UInt32, FileSpan]]()
    _collect_ast_target_syms(
        dm.files.asts[Int(cursor.ast_idx)], target_e, t_syms
    )
    if len(t_syms) > 0:
        target_sym = t_syms[0][0]
    var var_decl = (
        _find_var_decl_in_scope(
            dm, cursor.scope, target_sym, cursor.file_id, sid
        ) if target_sym
        != 0
        and target_sym != StringInterner.SYM_WILDCARD else DeclId.INVALID
    )

    if init_e.is_valid():
        var dest_ctx = ExprContext.ref_init if is_ref else ExprContext.var_init
        var pat_kind = (
            PatternDeclKind.ref_decl if is_ref else PatternDeclKind.var_decl
        )
        var dest: ExprDest
        if ann_tid.is_valid():
            dest = ExprDest(
                dest_ctx, ExprDestKind.var_init_type(ann_tid), pat_kind
            )
        elif dm.arenas.decls.is_valid_id(var_decl):
            dest = ExprDest(
                dest_ctx, ExprDestKind.unresolved_decl(var_decl), pat_kind
            )
        else:
            dest = ExprDest(dest_ctx, ExprDestKind.null_dest(), pat_kind)
        var pushed_var_init_active = False
        if dm.arenas.decls.is_valid_id(
            var_decl
        ) and not dm.active_decls.contains(var_decl):
            dm.active_decls.push(var_decl, stmt_span)
            pushed_var_init_active = True
        var init_cv = check(cursor, cf_ctx, solver, dm, diag, init_e, dest)
        if pushed_var_init_active:
            dm.active_decls.pop(var_decl)
        if dm.arenas.types.is_error_type(init_cv.type_id):
            if cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, init_e))
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(init_cv.type_id).kind:
                ed = d
            if dm.arenas.decls.is_valid_id(var_decl) and ed.is_valid():
                dm.arenas.decls.mark_erroneous(var_decl, ed)
                solver.m4.decl_poisoned[var_decl] = ed
            return InferControlFlow.normal
        var final_tid = ann_tid if ann_tid.is_valid() else init_cv.type_id
        if ann_tid.is_valid() and init_cv.type_id.is_valid():
            var ann_st_c = pre_align_param(ann_tid, dm.arenas.types)
            if ann_st_c.is_valid() and Int(ann_st_c.raw) < Int(
                dm.arenas.types.count()
            ):
                var use_init_concrete = False
                if case .generator_type(_, _, _) = dm.arenas.types.get(
                    ann_st_c
                ).kind:
                    use_init_concrete = True
                elif case .struct_type(asd_r, apsp) = dm.arenas.types.get(
                    ann_st_c
                ).kind:
                    if apsp.is_empty():
                        if case .some(ist_p) = _extract_struct_type_and_params(
                            dm.arenas.types, init_cv.type_id
                        ):
                            if (
                                unwrap_import_decl_fast(dm, asd_r)
                                == unwrap_import_decl_fast(dm, ist_p[0])
                                and not ist_p[1].is_empty()
                            ):
                                use_init_concrete = True
                if use_init_concrete and not is_symbolic_or_deferred_type(
                    dm, init_cv.type_id
                ):
                    final_tid = init_cv.type_id
        if dm.arenas.decls.is_valid_id(var_decl):
            _update_decl_resolved_type(dm, solver, var_decl, final_tid)
            var var_mut = _cvalue_mutability(
                dm, init_cv
            ) if is_ref else OriginMutability.mut()
            var oid = init_cv.origin if (
                is_ref and init_cv.origin.is_valid()
            ) else dm.arenas.origins.intern_param_decl_ref(var_decl, var_mut)
            if is_ref and ann_tid.is_valid():
                var ann_c = pre_align_param(ann_tid, dm.arenas.types)
                if ann_c.is_valid() and Int(ann_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(_, ann_o, _) = dm.arenas.types.get(
                        ann_c
                    ).kind:
                        var from_o_v = init_cv.origin
                        if not from_o_v.is_valid() and (
                            init_cv.is_comptime
                            or init_cv.category == ValueCategory.pvalue
                        ):
                            from_o_v = dm.arenas.origins.intern_comptime_origin(
                                OriginMutability.imm()
                            )
                        var ukind_v = classify_unsafe_ref_origin_conv(
                            dm.arenas.origins, from_o_v, ann_o
                        )
                        if ukind_v != 0:
                            cursor.record_unsafe_ref_conv(
                                stmt_span, ukind_v, from_o_v, ann_o
                            )
                        if ann_o.is_valid():
                            oid = ann_o
            var vcat = init_cv.category if is_ref else ValueCategory.lvalue
            if (
                is_ref
                and oid.is_valid()
                and Int(oid.raw) < Int(dm.arenas.origins.count())
            ):
                var om_v = dm.arenas.origins.mutability_of(oid)
                if om_v == OriginMutability.imm():
                    vcat = ValueCategory.bvalue
                elif om_v == OriginMutability.mut():
                    vcat = ValueCategory.lvalue
            var v_cv = CValue(final_tid, oid, vcat, False, None)
            var var_as_pe = _extract_var_address_space_decorator(
                decs_span, cursor, cf_ctx, solver, dm, diag, stmt_span
            )
            if not var_as_pe.is_valid() and is_ref and init_e.is_valid():
                var init_u_as = dm.files.asts[
                    Int(cursor.ast_idx)
                ].unwrap_parens(init_e) if _has_ast(cursor, dm) else init_e
                if case .some(ias_pe) = solver.m4.expr_addr_space.find(
                    init_u_as
                ):
                    var_as_pe = ias_pe
            if var_as_pe.is_valid():
                solver.m4.decl_addr_space[var_decl] = var_as_pe
            cursor.local_cvalues[var_decl] = v_cv.copy()
            cursor.record_local_binding(
                cursor.enclosing_decl,
                FnLocalBindingInfo(
                    var_decl,
                    target_sym,
                    final_tid,
                    oid,
                    ArgConvention.ref_arg if is_ref else ArgConvention.owned_var,
                    False,
                    False,
                    is_ref,
                    is_ref and not is_mutable_lvalue_cvalue(dm, v_cv),
                    stmt_span,
                ),
            )
            if target_sym != 0 and target_sym != StringInterner.SYM_WILDCARD:
                cursor.local_sym_decls[target_sym] = var_decl
                cursor.local_sym_cvalues[target_sym] = v_cv^
        elif target_sym != 0 and target_sym != StringInterner.SYM_WILDCARD:
            var vcat = init_cv.category if is_ref else ValueCategory.lvalue
            cursor.local_sym_cvalues[target_sym] = CValue(
                final_tid,
                init_cv.origin if is_ref else OriginId.INVALID,
                vcat,
                False,
                None,
            )
    elif dm.arenas.decls.is_valid_id(var_decl):
        var final_tid = ann_tid if ann_tid.is_valid() else get_int_type_sema(
            solver, dm, diag, stmt_span
        )
        _update_decl_resolved_type(dm, solver, var_decl, final_tid)
        var oid = dm.arenas.origins.intern_param_decl_ref(
            var_decl, OriginMutability.mut()
        )
        var v_cv = CValue(final_tid, oid, ValueCategory.lvalue, False, None)
        var var_as_pe2 = _extract_var_address_space_decorator(
            decs_span, cursor, cf_ctx, solver, dm, diag, stmt_span
        )
        if var_as_pe2.is_valid():
            solver.m4.decl_addr_space[var_decl] = var_as_pe2
        cursor.local_cvalues[var_decl] = v_cv.copy()
        cursor.record_local_binding(
            cursor.enclosing_decl,
            FnLocalBindingInfo(
                var_decl,
                target_sym,
                final_tid,
                oid,
                ArgConvention.ref_arg if is_ref else ArgConvention.owned_var,
                False,
                False,
                is_ref,
                False,
                stmt_span,
            ),
        )
        if target_sym != 0 and target_sym != StringInterner.SYM_WILDCARD:
            cursor.local_sym_decls[target_sym] = var_decl
            cursor.local_sym_cvalues[target_sym] = v_cv^
    elif target_sym != 0 and target_sym != StringInterner.SYM_WILDCARD:
        var final_tid = ann_tid if ann_tid.is_valid() else get_int_type_sema(
            solver, dm, diag, stmt_span
        )
        cursor.local_sym_cvalues[target_sym] = CValue(
            final_tid, OriginId.INVALID, ValueCategory.lvalue, False, None
        )
    return InferControlFlow.normal


def check_block(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    stmts: List[StmtId],
    block_scope: ScopeId,
    is_comptime_block: Bool = False,
) -> InferControlFlow:
    var saved_scope = cursor.scope
    var saved_cvals = cursor.local_cvalues.copy()
    var saved_syms = cursor.local_sym_decls.copy()
    var saved_sym_cvals = cursor.local_sym_cvalues.copy()
    var saved_block_depth = cursor.block_depth
    cursor.scope = block_scope
    if not is_comptime_block:
        cursor.block_depth += 1
    var cf = InferControlFlow.normal
    for i in range(len(stmts)):
        if cursor.cancelled or cursor.cancel.is_cancelled():
            cursor.cancelled = True
            break
        var scf = check_stmt(cursor, cf_ctx, solver, dm, diag, stmts[i])
        if scf != InferControlFlow.normal:
            cf = scf
            if scf == InferControlFlow.comptime_pruned:
                break
    cursor.block_depth = saved_block_depth
    cursor.scope = saved_scope
    cursor.local_cvalues = saved_cvals^
    cursor.local_sym_decls = saved_syms^
    cursor.local_sym_cvalues = saved_sym_cvals^
    return cf


def _check_cond_clauses_and_bind_patterns(
    cls: List[AstCondClause],
    bind_scope: ScopeId,
    sid: StmtId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    for ci in range(len(cls)):
        if cls[ci].expr.is_valid():
            var cond_cv = check(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                cls[ci].expr,
                ExprDest.unguided(
                    ExprContext.pattern_scrutinee if cls[
                        ci
                    ].is_pattern else ExprContext.bool_condition
                ),
            )
            if cls[ci].is_pattern and cls[ci].pattern.is_valid():
                _bind_pattern_vars_from_scrutinee(
                    cursor,
                    solver,
                    dm,
                    diag,
                    cls[ci].pattern,
                    cond_cv,
                    bind_scope,
                    sid,
                )


def _lookup_nested_closure_decl_in_scope(
    cursor: InferCursor,
    dm: DeclMaterializer,
    sym: UInt32,
    exclude_decl: DeclId,
) -> DeclId:
    """Resolves a lexically enclosing nested `def` closure by symbol name when
    `local_sym_decls` does not hold function declarations."""
    if sym == 0 or not cursor.scope.is_valid():
        return DeclId.INVALID
    var lex_hits = dm.arenas.scopes.lookup_lexical(cursor.scope, sym)
    var fallback = DeclId.INVALID
    for i in range(len(lex_hits)):
        var d = lex_hits[i]
        if d == exclude_decl or not dm.arenas.decls.is_valid_id(d):
            continue
        var ent = dm.arenas.decls.get_entry(d).copy()
        if ent.kind != DeclKind.fn_decl:
            continue
        if d in cursor.typed_info.closure_captures:
            return d
        if (
            not fallback.is_valid()
            and dm.arenas.decls.is_valid_id(ent.parent_decl)
            and dm.arenas.decls.get_entry(ent.parent_decl).kind
            == DeclKind.fn_decl
        ):
            fallback = d
    return fallback


def _append_fn_decl_signature_captures(
    dm: DeclMaterializer,
    fn_d: DeclId,
    mut elems: List[OriginSetElem],
):
    if not dm.arenas.decls.is_valid_id(
        fn_d
    ) or not dm.arenas.decls.has_signature(fn_d):
        return
    var ft = pre_align_param(
        dm.arenas.decls.get_signature(fn_d).type_id, dm.arenas.types
    )
    if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
        return
    if case .generator_type(_, gb, _) = dm.arenas.types.get(ft).kind:
        ft = pre_align_param(gb, dm.arenas.types)
    if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
        return
    if case .fn_type(_, _, _, midx) = dm.arenas.types.get(ft).kind:
        if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
            var fm = dm.arenas.types.fn_metadata(midx)
            if not fm.capture_origins.is_empty():
                var els = dm.arenas.origins.snapshot_origin_set(
                    fm.capture_origins
                )
                for ei in range(len(els)):
                    elems.append(els[ei])


def _resolve_nested_fn_closure_captures(
    mut cursor: InferCursor,
    mut dm: DeclMaterializer,
    fn_decl: DeclId,
    mut cap_origins: SliceSpan,
):
    """Populates `captured_decl`/`origin`/`type_id` on `ClosureCaptureInfo`
    entries that capture an enclosing nested `def` closure (`def c2() {imm c1}`),
    and updates `cap_origins` with transitive capture origins."""
    if cursor.in_uvalue_probe or not dm.arenas.decls.is_valid_id(fn_decl):
        return
    var caps: List[ClosureCaptureInfo]
    if case .some(raw_caps_r) = cursor.typed_info.closure_captures.find(
        fn_decl
    ):
        caps = raw_caps_r.copy()
    else:
        return
    var any_fixed = False
    for ci in range(len(caps)):
        if not caps[ci].captured_decl.is_valid() and caps[ci].name_sym != 0:
            var cd_fn = _lookup_nested_closure_decl_in_scope(
                cursor, dm, caps[ci].name_sym, fn_decl
            )
            if cd_fn.is_valid():
                any_fixed = True
                var cm_f = (
                    OriginMutability.mut() if caps[ci].convention
                    == ArgConvention.mut
                    or caps[ci].convention
                    == ArgConvention.owned_var else OriginMutability.imm()
                )
                var c_oid = dm.arenas.origins.intern_param_decl_ref(cd_fn, cm_f)
                var c_tid = TypeId.INVALID
                if dm.arenas.decls.has_signature(cd_fn):
                    c_tid = dm.arenas.decls.get_signature(cd_fn).type_id
                caps[ci] = ClosureCaptureInfo(
                    cd_fn,
                    caps[ci].name_sym,
                    caps[ci].convention,
                    c_oid,
                    c_tid,
                    caps[ci].span,
                )
    if not any_fixed:
        return
    var cap_set_elems = List[OriginSetElem]()
    for ci in range(len(caps)):
        var cap = caps[ci].copy()
        if cap.origin.is_valid() and cap.convention != ArgConvention.owned_var:
            var om_c = (
                OriginMutability.mut() if cap.convention
                == ArgConvention.mut else OriginMutability.imm()
            )
            cap_set_elems.append(OriginSetElem(om_c, cap.origin))
        if (
            dm.arenas.decls.is_valid_id(cap.captured_decl)
            and dm.arenas.decls.get_entry(cap.captured_decl).kind
            == DeclKind.fn_decl
        ):
            _append_fn_decl_signature_captures(
                dm, cap.captured_decl, cap_set_elems
            )
    cursor.typed_info.closure_captures[fn_decl] = caps^
    if len(cap_set_elems) > 0:
        cap_origins = dm.arenas.origins.intern_origin_set_elems(cap_set_elems)


def _skolemize_wildcard_origin_param_type(
    tid: TypeId,
    fn_decl: DeclId,
    mut dm: DeclMaterializer,
) -> TypeId:
    """Synthesizes a distinct existential origin for each wildcard `_` origin
    parameter on a runtime function argument inside its body (`T4A-R3 #7b`),
    preserving the function's external signature for call sites."""
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return tid
    var tc = pre_align_param(tid, dm.arenas.types)
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return tid
    var kind = dm.arenas.types.get(tc).kind
    if case .ref_type(inner_t, roid, ras) = kind:
        var sk_in = _skolemize_wildcard_origin_param_type(inner_t, fn_decl, dm)
        if sk_in == inner_t:
            return tid
        return dm.arenas.types.intern(TypeKind.ref_type(sk_in, roid, ras))
    if case .struct_type(sd_r, pspan) = kind:
        var sd_u = unwrap_import_decl_fast(dm, sd_r)
        if (
            not dm.arenas.decls.is_valid_id(sd_u)
            or not dm.arenas.decls.has_signature(sd_u)
            or pspan.is_empty()
        ):
            return tid
        var sm_pv = struct_param_specs_snap(dm, sd_u)
        if len(sm_pv) == 0:
            return tid
        var pv_v = dm.arenas.types.param_slice_view(pspan)
        var pv = List[ParamExprId](capacity=len(pv_v))
        for i in range(len(pv_v)):
            pv.append(pv_v[i])
        var use_full_specs = len(pv) == len(sm_pv)
        var active_spec_indices = List[Int](capacity=len(sm_pv))
        if use_full_specs:
            for si in range(len(sm_pv)):
                active_spec_indices.append(si)
        else:
            for si in range(len(sm_pv)):
                if sm_pv[
                    si
                ].passing == PassingKind.infer_only and "._mlir_" in dm.arenas.interner.resolve_ref(
                    sm_pv[si].name_sym
                ):
                    continue
                active_spec_indices.append(si)
        if len(active_spec_indices) == 0:
            return tid
        var lead_spec = sm_pv[active_spec_indices[0]]
        var has_lead_mut = (
            lead_spec.passing == PassingKind.infer_only
            and "mut" in dm.arenas.interner.resolve_ref(lead_spec.name_sym)
        )
        var pv0_is_mut = False
        var lead_mut_opt = Optional[Bool](None)
        if has_lead_mut and len(pv) > 0:
            var pv0_u = unwrap_upcast_downcast_pe(dm, pv[0])
            if case .some(b0) = extract_bool_from_pe(dm, pv0_u):
                pv0_is_mut = True
                lead_mut_opt = b0
            elif len(pv) == len(active_spec_indices):
                pv0_is_mut = True
        var shared_synth = Dict[String, ParamExprId]()
        var changed = False
        var ai = 0
        while ai < len(active_spec_indices):
            var k = active_spec_indices[ai]
            var pt = pre_align_param(sm_pv[k].type_id, dm.arenas.types)
            var is_orig = False
            if pt.is_valid() and Int(pt.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(pt).kind:
                    case .origin_type(_) | .origin_set_type():
                        is_orig = True
                    case _:
                        is_orig = is_origin_struct_type(dm, pt)
            if is_orig:
                var eff_idx = ai if (not has_lead_mut or pv0_is_mut) else ai - 1
                if eff_idx >= 0 and eff_idx < len(pv):
                    var ape = unwrap_upcast_downcast_pe(dm, pv[eff_idx])
                    if ape.is_valid() and Int(ape.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(ape.raw)]
                        ):
                            var k_nm = String(
                                dm.arenas.interner.resolve_ref(
                                    sm_pv[k].name_sym
                                )
                            )
                            var base_nm = k_nm
                            if case .some(mlir_pos) = k_nm.find("._mlir_"):
                                base_nm = String(k_nm[byte=:mlir_pos])
                            if case .some(ex_pe) = shared_synth.get(base_nm):
                                pv[eff_idx] = ex_pe
                                changed = True
                            else:
                                var om_k = OriginMutability.parametric(
                                    ParamExprId.INVALID
                                )
                                if has_lead_mut:
                                    if lead_mut_opt:
                                        om_k = (
                                            OriginMutability.mut() if lead_mut_opt.value() else OriginMutability.imm()
                                        )
                                elif case .some(
                                    sp_m
                                ) = extract_origin_mut_from_type(
                                    dm, sm_pv[k].type_id
                                ):
                                    om_k = (
                                        OriginMutability.mut() if sp_m else OriginMutability.imm()
                                    )
                                var owner_mod = ModuleId.INVALID
                                var fn_span = FileSpan.INVALID
                                if dm.arenas.decls.is_valid_id(fn_decl):
                                    var fe = dm.arenas.decls.get_entry(
                                        fn_decl
                                    ).copy()
                                    owner_mod = fe.owner_module
                                    fn_span = fe.span
                                var w_sym = dm.arenas.interner.intern(
                                    "_wild_origin"
                                )
                                var synth_od = dm.arenas.decls.alloc_decl(
                                    DeclEntry(
                                        DeclKind.param_decl,
                                        DeclOriginSource.mojo_source,
                                        DeclResolvedness.signature,
                                        w_sym,
                                        fn_decl,
                                        owner_mod,
                                        ScopeId.INVALID,
                                        fn_span,
                                        False,
                                        DiagId.INVALID,
                                        DeclEntry.INVALID_ARENA_IDX,
                                        DeclEntry.INVALID_ARENA_IDX,
                                        0,
                                    )
                                )
                                var synth_ty = dm.arenas.types.intern(
                                    TypeKind.origin_type(om_k)
                                )
                                _ = dm.arenas.decls.set_signature(
                                    synth_od,
                                    DeclSignature(
                                        synth_od,
                                        synth_ty,
                                        SliceSpan.EMPTY,
                                        SliceSpan.EMPTY,
                                        SliceSpan.EMPTY,
                                        ScopeId.INVALID,
                                        False,
                                        TypeConvention.memory_only,
                                        0,
                                        False,
                                    ),
                                )
                                var synth_pe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_decl_ref(
                                        synth_od, synth_ty
                                    )
                                )
                                shared_synth[base_nm] = synth_pe
                                pv[eff_idx] = synth_pe
                                changed = True
            ai += 1
        if changed:
            return dm.arenas.types.intern(
                TypeKind.struct_type(
                    sd_r, dm.arenas.types.intern_param_slice(ImmSpan(pv))
                )
            )
    return tid


def _pe_references_enclosing_generic_param(
    pe: ParamExprId,
    dm: DeclMaterializer,
) -> Bool:
    """Iterative check: True iff `pe` contains an unresolved generic parameter
    reference (`param_decl_ref` / `param_index_ref` / symbolic type).
    """
    if not pe.is_valid():
        return False
    var work: List[ParamExprId] = [pe]
    var seen = Set[ParamExprId]()
    var steps = 0
    while len(work) > 0 and steps < 512:
        steps += 1
        var cur = work.pop()
        if (
            not cur.is_valid()
            or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes)
            or cur in seen
        ):
            continue
        seen.add(cur)
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .param_decl_ref(_, _) | .param_index_ref(_, _, _):
                return True
            case .value(.type_val(tid)) | .type_param(tid, _):
                if is_symbolic_or_deferred_type(dm, tid):
                    return True
            case .value(.symbolic_param_expr(inner)):
                work.append(inner)
            case .type_conforms_to_trait(tpe, _):
                work.append(tpe)
            case .param_op(_, args_sp, _):
                var av = dm.arenas.param_exprs._snapshot_args(args_sp)
                for i in range(len(av)):
                    work.append(av[i])
            case .apply(cal_pe, args_sp, _):
                work.append(cal_pe)
                var av = dm.arenas.param_exprs._snapshot_args(args_sp)
                for i in range(len(av)):
                    work.append(av[i])
            case .struct_extract(b, _, _) | .struct_extract_named(
                b, _, _
            ) | .upcast(b, _) | .downcast(b, _) | .unpacked(b):
                work.append(b)
            case .param_list_get(b, idx_pe, _):
                work.append(b)
                work.append(idx_pe)
            case _:
                pass
    return False


def discharge_deferred_obligations(
    start_idx: Int,
    is_body_exit: Bool,
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    """MOCO-5244 barrier discharge for `DeferredTypingContext.obligations`.

    - Barrier 1 (`is_body_exit=False`, statement boundary): re-proves each
      obligation under active assumptions. `yes` -> discharge; `no` -> emit
      `unsatisfied-where`; `unknown` -> retain ONLY if inside an uninstantiated
      generic referencing generic params, else emit `where-inconclusive`.
    - Barrier 2 (`is_body_exit=True`, fn/struct body exit): re-proves all
      surviving obligations against the enclosing decl's `WhereAssumptionSet`;
      any remaining `no` / `unknown` emits `unsatisfied-where` / `where-inconclusive`
      (zero silent drops).
    """
    if solver.m4.trial_depth > 0:
        return
    var eff_start = start_idx if start_idx >= 0 else 0
    var total = len(solver.deferred_ctx.obligations)
    if eff_start >= total:
        return

    var obs = List[DeferredObligation](capacity=total - eff_start)
    for i in range(eff_start, total):
        obs.append(solver.deferred_ctx.obligations[i])

    var kept = List[DeferredObligation]()
    var seen_obs = Set[Tuple[ConstraintId, FileSpan]]()

    for oi in range(len(obs)):
        var ob = obs[oi]
        if not dm.arenas.constraints.is_valid_id(ob.cid):
            continue
        var cnode = dm.arenas.constraints.get(ob.cid)
        var prop = cnode.proposition
        if not prop.is_valid():
            continue
        if pe_contains_error(
            prop,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
        ):
            continue
        var ob_span = ob.span if ob.span.file.is_valid() else cnode.loc
        var dedup_k = (ob.cid, ob_span)
        if dedup_k in seen_obs:
            continue
        seen_obs.add(dedup_k)

        var verdict = TriBool.unknown
        var is_trait_conf = False
        if Int(prop.raw) < len(dm.arenas.param_exprs.nodes):
            if case .type_conforms_to_trait(t_pe, tref) = (
                dm.arenas.param_exprs.nodes[Int(prop.raw)]
            ):
                is_trait_conf = True
                var target_tid = extract_type_from_pe(dm, t_pe)
                if not target_tid.is_valid() and Int(t_pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(t_pe.raw)]:
                        case .param_decl_ref(pd_t, _):
                            target_tid = dm.arenas.types.intern(
                                TypeKind.param_decl_type(pd_t)
                            )
                        case .param_index_ref(d_t, idx_t, _):
                            target_tid = dm.arenas.types.intern(
                                TypeKind.param_index_type(d_t, idx_t)
                            )
                        case _:
                            target_tid = dm.arenas.types.intern(
                                TypeKind.type_projection(
                                    TypeId.INVALID, DeclId.INVALID, t_pe
                                )
                            )
                if target_tid.is_valid() and tref.is_valid():
                    var tref_c = tref
                    var res_target = resolve_type_projection_sema(
                        target_tid, solver, dm, diag, ob_span
                    )
                    if res_target.is_valid():
                        target_tid = res_target
                    var tr_tid = dm.arenas.types.intern(
                        TypeKind.trait_type(tref_c)
                    )
                    var _sp_tc = diag.begin_spec_scope()
                    var qres = check_trait_conformance_sema(
                        dm,
                        diag,
                        solver.eval_ctx,
                        target_tid,
                        tr_tid,
                        ob_span,
                        collect_details=False,
                        enc_decl=cursor.enclosing_decl,
                    )
                    diag.end_spec_scope_rollback(_sp_tc)
                    verdict = qres.verdict

        if not is_trait_conf:
            var norm_ob_p = _normalize_where_conforms_to_param_decls(
                prop,
                cursor.enclosing_decl,
                cursor.enclosing_type_decl,
                dm,
                diag,
            )
            var folded_p = _fold_where_conforms_to_sema(
                resolve_mojo_source_alias_refs_in_pe(dm, diag, norm_ob_p),
                solver,
                dm,
                diag,
                ob_span,
            )
            var eff_cid = (
                dm.arenas.constraints.intern(
                    folded_p, cnode.else_message_sym, cnode.loc
                ) if folded_p
                != prop else ob.cid
            )
            var one_c: List[ConstraintId] = [eff_cid]
            var _sp_dc = diag.begin_spec_scope()
            var _ct_dc = solver.eval_ctx.begin_speculative_diags()
            var w_res = discharge_constraint_list(
                ImmSpan(one_c),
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
                ob_span,
                allow_deferral=False,
            )
            solver.eval_ctx.discard_speculative_diags(_ct_dc, diag)
            solver.eval_ctx.end_speculative_diags(_ct_dc, diag, commit=False)
            diag.end_spec_scope_rollback(_sp_dc)
            verdict = w_res.verdict

        if verdict == TriBool.yes:
            continue

        var custom_msg = Optional[String](None)
        if cnode.else_message_sym != 0:
            custom_msg = String(
                dm.arenas.interner.resolve_ref(cnode.else_message_sym)
            )

        if verdict == TriBool.no:
            var did = diag.emit(
                "unsatisfied-where",
                ob_span,
                String("constraint failed: where clause is not satisfied"),
                DiagnosticSeverity.error,
                custom_msg,
            )
            if cnode.loc.file.is_valid() and cnode.loc != ob_span:
                diag.add_note(did, cnode.loc, "constraint declared here")
            continue

        # verdict == TriBool.unknown
        if not is_body_exit:
            if (
                cursor.in_uninstantiated_generic
                and _pe_references_enclosing_generic_param(prop, dm)
            ):
                kept.append(ob)
                continue
        var did_u = diag.emit(
            "where-inconclusive",
            ob_span,
            String(
                "constraint failed: unable to prove deferred constraint at"
                " scope exit"
            ),
            DiagnosticSeverity.error,
            custom_msg,
        )
        if cnode.loc.file.is_valid() and cnode.loc != ob_span:
            diag.add_note(did_u, cnode.loc, "constraint declared here")

    solver.deferred_ctx.replace_obligations_from(eff_start, ImmSpan(kept))


def check_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    var def_mark = len(solver.deferred_ctx.obligations)
    var cf = _check_stmt_body(cursor, cf_ctx, solver, dm, diag, sid)
    if len(solver.deferred_ctx.obligations) > def_mark:
        discharge_deferred_obligations(
            def_mark,
            is_body_exit=False,
            cursor=cursor,
            solver=solver,
            dm=dm,
            diag=diag,
        )
    return cf


@inline(.never)
def _check_import_stmt(
    mut cursor: InferCursor,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    var snode = dm.files.asts[Int(cursor.ast_idx)].get_stmt(sid)
    if cursor.block_depth > 0:
        _ = diag.emit(
            "invalid-import-placement",
            snode.span,
            (
                "'import' statements must be at module or function"
                " scope; move this to a valid location"
            ),
        )
    return InferControlFlow.normal


@inline(.never)
def _check_var_decl_from_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    var snode = dm.files.asts[Int(cursor.ast_idx)].get_stmt(sid)
    if case .var_decl(
        decs_span, target_e, type_ann, init_e, is_ref
    ) = snode.kind:
        return _check_var_decl_stmt(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            sid,
            decs_span,
            target_e,
            type_ann,
            init_e,
            is_ref,
            snode.span,
        )
    return InferControlFlow.normal


@inline(.never)
def _check_expr_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    var snode = dm.files.asts[Int(cursor.ast_idx)].get_stmt(sid)
    if case .expr_stmt(e) = snode.kind:
        if e.is_valid():
            var cv = check(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                e,
                ExprDest.unguided(ExprContext.value),
            )
            if (
                dm.arenas.types.is_error_type(cv.type_id)
                and cursor.file_id.is_valid()
            ):
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, e))
        return InferControlFlow.normal
    return InferControlFlow.normal


@inline(.never)
def _check_return_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    var snode = dm.files.asts[Int(cursor.ast_idx)].get_stmt(sid)
    if case .return_stmt(ret_e) = snode.kind:
        if ret_e.is_valid():
            var eff_ret_t = cursor.expected_return_type
            if (
                eff_ret_t == dm.arenas.types.none_type()
                and dm.arenas.decls.is_valid_id(cursor.enclosing_decl)
                and dm.arenas.interner.resolve_ref(
                    dm.arenas.decls.get_entry(cursor.enclosing_decl).name_sym
                )
                == "__init__"
            ):
                if case .some(self_cv_r) = cursor.local_sym_cvalues.find(
                    StringInterner.SYM_SELF
                ):
                    if (
                        self_cv_r.type_id.is_valid()
                        and not dm.arenas.types.is_error_type(self_cv_r.type_id)
                    ):
                        eff_ret_t = self_cv_r.type_id
            var ret_dest = ExprDest.for_type(
                ExprContext.return_value,
                eff_ret_t,
                eff_ret_t.is_valid()
                and dm.arenas.types.is_error_type(eff_ret_t),
            )
            var rcv = check(cursor, cf_ctx, solver, dm, diag, ret_e, ret_dest)
            if (
                dm.arenas.types.is_error_type(rcv.type_id)
                and cursor.file_id.is_valid()
            ):
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, ret_e))
        return InferControlFlow.returned
    return InferControlFlow.returned


@inline(.never)
def _check_raise_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    var snode = dm.files.asts[Int(cursor.ast_idx)].get_stmt(sid)
    if case .raise_stmt(exc_e) = snode.kind:
        if exc_e.is_valid():
            var err_t = cursor.expected_error_type
            if err_t.is_valid():
                var ec = pre_align_param(err_t, dm.arenas.types)
                if ec.is_valid() and Int(ec.raw) < Int(dm.arenas.types.count()):
                    match dm.arenas.types.get(ec).kind:
                        case (
                            .type_type()
                            | .non_struct_type()
                            | .mlir_opaque_type(_)
                            | .mlir_deferred_type(_)
                            | .none_type()
                            | .never_type()
                        ):
                            err_t = _get_error_struct_type(
                                solver, dm, diag, snode.span
                            )
                        case _:
                            pass
            var e_dest = ExprDest.for_type(
                ExprContext.value,
                err_t,
                err_t.is_valid() and dm.arenas.types.is_error_type(err_t),
            ) if err_t.is_valid() else ExprDest.unguided(ExprContext.value)
            var ecv = check(cursor, cf_ctx, solver, dm, diag, exc_e, e_dest)
            if (
                cursor.in_try_block
                and ecv.type_id.is_valid()
                and not dm.arenas.types.is_error_type(ecv.type_id)
            ):
                cursor.try_raise_set.add_canonical(
                    ecv.type_id, snode.span, exc_e, dm.arenas.types
                )
            if (
                dm.arenas.types.is_error_type(ecv.type_id)
                and cursor.file_id.is_valid()
            ):
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, exc_e))
        elif (
            cursor.in_except_block
            and cursor.active_except_error_type.is_valid()
        ):
            # `#7819`: preserve exact re-thrown error type on bare `raise`
            if cursor.in_try_block:
                cursor.try_raise_set.add_canonical(
                    cursor.active_except_error_type,
                    snode.span,
                    ExprId.INVALID,
                    dm.arenas.types,
                )
            elif cursor.fn_raises and cursor.expected_error_type.is_valid():
                if not _try_error_matches_target(
                    cursor.active_except_error_type,
                    cursor.expected_error_type,
                    solver,
                    dm,
                    diag,
                    snode.span,
                ):
                    _ = diag.emit(
                        "E-UNHANDLED-RAISES",
                        snode.span,
                        String(
                            "cannot re-raise error of type '",
                            _diag_type_name(
                                dm, cursor.active_except_error_type
                            ),
                            "' in function declaring 'raises ",
                            _diag_type_name(dm, cursor.expected_error_type),
                            "'",
                        ),
                    )
        return InferControlFlow.diverged
    return InferControlFlow.diverged


@inline(.never)
def _check_assert_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var snode = ast.get_stmt(sid)
    if case .assert_stmt(cond_e, msg_e, is_ct) = snode.kind:
        if is_ct and cond_e.is_valid():
            var conj_work = List[ExprId]()
            conj_work.append(cond_e)
            var cf_pairs = List[Tuple[ExprId, ExprId, Bool]]()
            var conj_idx = 0
            while conj_idx < len(conj_work) and conj_idx < 32:
                var cur_c = ast.unwrap_parens(conj_work[conj_idx])
                conj_idx += 1
                if not cur_c.is_valid():
                    continue
                var ck_a = ast.get_expr(cur_c).kind
                if case .binary_op(bop_a, lhs_a, rhs_a) = ck_a:
                    if bop_a == AstBinaryOp.bool_and:
                        if lhs_a.is_valid():
                            conj_work.append(lhs_a)
                        if rhs_a.is_valid():
                            conj_work.append(rhs_a)
                        continue
                var is_neg_cf = False
                var chk_cf_e = cur_c
                if case .unary_op(uop_a, inner_a) = ck_a:
                    if uop_a == AstUnaryOp.bool_not and inner_a.is_valid():
                        var in_u = ast.unwrap_parens(inner_a)
                        if in_u.is_valid():
                            is_neg_cf = True
                            chk_cf_e = in_u
                var ck_chk = ast.get_expr(chk_cf_e).kind
                var c_args_sp = SliceSpan.EMPTY
                var is_cf_call = False
                if case .magic_call(mk_a, msp_a) = ck_chk:
                    if mk_a == AstMagicKind.magic_conforms_to:
                        is_cf_call = True
                        c_args_sp = msp_a
                elif case .call(ce_a, csp_a) = ck_chk:
                    var ceu_a = ast.unwrap_parens(ce_a)
                    if ceu_a.is_valid():
                        if case .decl_ref(csym_a, _) = ast.get_expr(ceu_a).kind:
                            if (
                                dm.arenas.interner.resolve_ref(csym_a)
                                == "conforms_to"
                            ):
                                is_cf_call = True
                                c_args_sp = csp_a
                if is_cf_call:
                    var cf_args = _ast_call_args_to_param_and_runtime(
                        ast, c_args_sp
                    )
                    if len(cf_args) == 2:
                        cf_pairs.append(
                            (cf_args[0].value, cf_args[1].value, is_neg_cf)
                        )
            for cpi in range(len(cf_pairs)):
                var cf_is_neg = cf_pairs[cpi][2]
                var _sp_a_diag = diag.begin_spec_scope()
                var a_tok = solver.begin_trial(diag)
                var sub_t = _eval_type_expr(
                    make_infer_hooks(),
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    cf_pairs[cpi][0],
                    cursor.scope,
                )
                var tr_t = _eval_type_expr(
                    make_infer_hooks(),
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    cf_pairs[cpi][1],
                    cursor.scope,
                )
                solver.rollback_trial(a_tok, diag)
                diag.end_spec_scope_rollback(_sp_a_diag)
                if (
                    sub_t.is_valid()
                    and tr_t.is_valid()
                    and not dm.arenas.types.is_error_type(sub_t)
                    and not dm.arenas.types.is_error_type(tr_t)
                ):
                    var sub_c = pre_align_param(sub_t, dm.arenas.types)
                    var sub_pe = dm.arenas.param_exprs.make_type(sub_c)
                    var tr_c = pre_align_param(tr_t, dm.arenas.types)
                    var assert_cf_failed = False
                    var sub_is_some_existential = False
                    if sub_c.is_valid() and Int(sub_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(sub_c).kind:
                            case .some_trait(_):
                                sub_is_some_existential = True
                            case .generator_type(_, gb_st, _):
                                var gbc_st = pre_align_param(
                                    gb_st, dm.arenas.types
                                )
                                if gbc_st.is_valid() and Int(gbc_st.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(gbc_st).kind:
                                        case (
                                            .some_trait(_)
                                            | .trait_type(_)
                                            | .trait_intersection(_)
                                        ):
                                            sub_is_some_existential = True
                                        case _:
                                            pass
                            case _:
                                pass
                    if not is_symbolic_or_deferred_type(dm, sub_c):
                        var q_ca = check_trait_conformance_sema(
                            dm,
                            diag,
                            solver.eval_ctx,
                            sub_c,
                            tr_c,
                            snode.span,
                        )
                        if (
                            not cf_is_neg
                            and not sub_is_some_existential
                            and q_ca.verdict == TriBool.no
                        ):
                            _ = diag.emit(
                                "comptime-assert-failed",
                                snode.span,
                                String(
                                    "constraint failed: '",
                                    _diag_type_name(dm, sub_c),
                                    "' does not conform to '",
                                    _diag_type_name(dm, tr_c),
                                    "'",
                                ),
                            )
                            assert_cf_failed = True
                        elif cf_is_neg and q_ca.verdict == TriBool.yes:
                            _ = diag.emit(
                                "comptime-assert-failed",
                                snode.span,
                                String(
                                    "constraint failed: '",
                                    _diag_type_name(dm, sub_c),
                                    "' conforms to '",
                                    _diag_type_name(dm, tr_c),
                                    "'",
                                ),
                            )
                            assert_cf_failed = True
                    if (
                        not cf_is_neg
                        and not assert_cf_failed
                        and tr_c.is_valid()
                        and Int(tr_c.raw) < Int(dm.arenas.types.count())
                    ):
                        match dm.arenas.types.get(tr_c).kind:
                            case .trait_type(tr_ref):
                                solver.eval_ctx.assumptions.add_trait_bound(
                                    sub_pe, tr_ref
                                )
                            case .trait_intersection(tr_sp):
                                var trv = dm.arenas.types.trait_ref_slice_view(
                                    tr_sp
                                )
                                for tri in range(len(trv)):
                                    solver.eval_ctx.assumptions.add_trait_bound(
                                        sub_pe, trv[tri]
                                    )
                            case _:
                                pass
            _push_expr_cond_assumptions(
                cursor, cf_ctx, solver, dm, diag, cond_e, invert=False
            )
            _push_lowered_where_cond_assumptions(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                cond_e,
                snode.span,
                invert=False,
            )
            var _sp_ca_p = diag.begin_spec_scope()
            var ca_tok_p = solver.eval_ctx.begin_speculative_diags()
            var ca_er = eval_comptime_ast_expr(
                cursor.file_id,
                cursor.ast_idx,
                cond_e,
                cursor.scope,
                dm,
                diag,
                solver.eval_ctx,
                cf_ctx,
                require_comptime=True,
                is_unevaluated=True,
            )
            solver.eval_ctx.discard_speculative_diags(ca_tok_p, diag)
            solver.eval_ctx.end_speculative_diags(ca_tok_p, diag, commit=False)
            diag.end_spec_scope_rollback(_sp_ca_p)
            if ca_er.kind != EvalOutcomeKind.error_poisoned:
                var ca_v = prove_bool_expr(
                    solver.eval_ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    ca_er.value,
                )
                if ca_v == TriBool.no:
                    return InferControlFlow.comptime_pruned
        if not is_ct:
            if cond_e.is_valid():
                _ = check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    cond_e,
                    ExprDest.unguided(ExprContext.bool_condition),
                )
            if msg_e.is_valid():
                _ = check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    msg_e,
                    ExprDest.unguided(ExprContext.value),
                )
        return InferControlFlow.normal
    return InferControlFlow.normal


@inline(.never)
def _check_del_yield(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    var snode = dm.files.asts[Int(cursor.ast_idx)].get_stmt(sid)
    match snode.kind:
        case .del_stmt(e) | .yield_stmt(e):
            if e.is_valid():
                _ = check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    e,
                    ExprDest.unguided(ExprContext.value),
                )
            return InferControlFlow.normal
        case _:
            return InferControlFlow.normal


@inline(.never)
def _check_ct_decl_prechecks(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cd: AstComptimeDecl,
    stmt_span: FileSpan,
) -> Bool:
    if cursor.enclosing_type_decl.is_valid() and cd.init_expr.is_valid():
        var cd_param_syms = Set[UInt32]()
        if not cd.params.is_empty():
            var cd_pv = dm.files.asts[Int(cursor.ast_idx)].view_params(
                cd.params
            )
            for cpi in range(len(cd_pv)):
                if cd_pv[cpi].name_sym != 0:
                    cd_param_syms.add(cd_pv[cpi].name_sym)
        var cd_bare_refs = find_bare_decl_refs_in_expr(
            dm.files.asts[Int(cursor.ast_idx)], cd.init_expr
        )
        for cbri in range(len(cd_bare_refs)):
            var cbsym = cd_bare_refs[cbri][0]
            var cbspan = cd_bare_refs[cbri][1]
            if (
                cbsym in cd_param_syms
                or cbsym in cursor.local_sym_cvalues
                or cbsym in cursor.local_sym_decls
            ):
                continue
            var cd_own_param_syms = Set[UInt32]()
            if not cd.params.is_empty():
                var cd_pv = dm.files.asts[Int(cursor.ast_idx)].view_params(
                    cd.params
                )
                for cpi in range(len(cd_pv)):
                    if cd_pv[cpi].name_sym != 0:
                        cd_own_param_syms.add(cd_pv[cpi].name_sym)
            if cbsym in cd_own_param_syms:
                continue
            var cbhits = dm.arenas.scopes.lookup_lexical(cursor.scope, cbsym)
            if len(cbhits) > 0:
                var cbtd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, cbhits[0], cbspan
                )
                var unq_hdr_cd = (
                    cursor.enclosing_type_decl if dm.arenas.decls.is_valid_id(
                        cursor.enclosing_type_decl
                    )
                    and dm.arenas.decls.get_entry(
                        cursor.enclosing_type_decl
                    ).kind
                    == DeclKind.extension_decl else cursor.enclosing_decl
                )
                if dm.arenas.decls.is_valid_id(
                    cbtd
                ) and is_unqualified_enclosing_struct_param(
                    dm.arenas, cbtd, unq_hdr_cd
                ):
                    var udid_cd = emit_unqualified_struct_param_diag(
                        dm.arenas, diag, cbtd, cbspan
                    )
                    if cd.name_sym != 0:
                        var cd_hits = dm.arenas.scopes.lookup_local(
                            cursor.scope, cd.name_sym
                        )
                        for chi in range(len(cd_hits)):
                            if dm.arenas.decls.is_valid_id(cd_hits[chi]):
                                dm.arenas.decls.mark_erroneous(
                                    cd_hits[chi], udid_cd
                                )
                                solver.m4.decl_poisoned[cd_hits[chi]] = udid_cd
                    return True
    if cd.init_expr.is_valid() and cd.params.is_empty():
        var conc_refs_cd = find_concrete_type_arg_refs_in_type_expr(
            dm.files.asts[Int(cursor.ast_idx)], cd.init_expr, False
        )
        for cri_cd in range(len(conc_refs_cd)):
            var csym_cd = conc_refs_cd[cri_cd][0]
            var cspan_cd = conc_refs_cd[cri_cd][1]
            if (
                csym_cd in cursor.local_sym_cvalues
                or csym_cd in cursor.local_sym_decls
            ):
                continue
            var chits_cd = List[DeclId]()
            try:
                chits_cd = dm.lookup_in_scope_with_wildcards(
                    diag, cursor.scope, csym_cd, cspan_cd
                )
            except:
                pass
            if len(chits_cd) == 0:
                chits_cd = dm.lookup_prelude_symbol(diag, csym_cd)
            if len(chits_cd) > 0:
                var ctd_cd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, chits_cd[0], cspan_cd
                )
                if dm.arenas.decls.is_valid_id(ctd_cd):
                    if not dm.arenas.decls.has_signature(ctd_cd):
                        try:
                            _ = solver.materialize_decl_sig(
                                dm, diag, ctd_cd, cspan_cd
                            )
                        except:
                            pass
                    if case .some(nc_did_cd) = (
                        check_bare_generic_struct_concrete(
                            dm.arenas, diag, ctd_cd, csym_cd, cspan_cd
                        )
                    ):
                        if cd.name_sym != 0:
                            var cd_h2 = dm.arenas.scopes.lookup_local(
                                cursor.scope, cd.name_sym
                            )
                            for chi2 in range(len(cd_h2)):
                                if dm.arenas.decls.is_valid_id(cd_h2[chi2]):
                                    dm.arenas.decls.mark_erroneous(
                                        cd_h2[chi2], nc_did_cd
                                    )
                                    solver.m4.decl_poisoned[
                                        cd_h2[chi2]
                                    ] = nc_did_cd
                        return True
    if (
        cd.type_ann.is_valid()
        and cd.init_expr.is_valid()
        and cd.params.is_empty()
    ):
        _check_comptime_decl_type_ann(
            cd.type_ann,
            cd.init_expr,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            stmt_span,
        )
    return False


@inline(.never)
def _check_ct_decl_eval_and_infer_lit_type(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cd: AstComptimeDecl,
    stmt_span: FileSpan,
    mut diag_before_ct: Int,
    mut prev_opq_ct: UInt64,
    mut ct_spec_emitted_fatal: Bool,
    mut got_ct_cv: Bool,
    mut ct_atid: TypeId,
    mut ct_pval: Optional[PValue],
) -> EvalResult:
    diag_before_ct = diag.committed_error_count()
    var dm_diag_total_before_ct = diag.total_count()
    prev_opq_ct = cf_ctx.exec.next_opaque_fallback_id
    var ct_tok = solver.eval_ctx.begin_speculative_diags()
    var ev = eval_comptime_ast_expr(
        cursor.file_id,
        cursor.ast_idx,
        cd.init_expr,
        cursor.scope,
        dm,
        diag,
        solver.eval_ctx,
        cf_ctx,
        require_comptime=True,
    )
    solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
    solver.eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
    ct_spec_emitted_fatal = False
    var cdi_dm = dm_diag_total_before_ct
    while cdi_dm < len(diag.records):
        if (
            diag.is_committed[cdi_dm]
            and not diag.is_discarded[cdi_dm]
            and diag.records[cdi_dm].severity == DiagnosticSeverity.error
            and not _is_nonfatal_ct_eval_fallback_code(
                diag.records[cdi_dm].code
            )
        ):
            ct_spec_emitted_fatal = True
            break
        cdi_dm += 1
    got_ct_cv = False
    ct_atid = TypeId.INVALID
    ct_pval = Optional[PValue](None)
    if ev.kind != EvalOutcomeKind.error_poisoned:
        solver.eval_ctx.bind_local(cd.name_sym, ev.value)
        ct_atid = _pvalue_type_id(ev.value, solver, dm, diag, stmt_span)
        if not cd.type_ann.is_valid():
            if case .int_val(_, _) = ev.value:
                if _is_pure_int_literal_ast_expr(
                    cursor.ast_idx,
                    cd.init_expr,
                    cursor.scope,
                    cursor,
                    dm,
                ):
                    ct_atid = dm.arenas.types.intern(
                        TypeKind.pop_int_literal_type()
                    )
            elif case .float_val(_, _) = ev.value:
                var fl_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                    cd.init_expr
                )
                var is_lit_float = False
                if fl_u.is_valid():
                    match dm.files.asts[Int(cursor.ast_idx)].get_expr(
                        fl_u
                    ).kind:
                        case .float_lit(_) | .unary_op(_, _) | .binary_op(
                            _, _, _
                        ):
                            is_lit_float = True
                        case _:
                            pass
                if is_lit_float:
                    ct_atid = dm.arenas.types.intern(
                        TypeKind.pop_float_literal_type()
                    )
            elif case .string_val(ssym_ct) = ev.value:
                var sl_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                    cd.init_expr
                )
                if sl_u.is_valid():
                    if case .string_lit(_, _) = (
                        dm.files.asts[Int(cursor.ast_idx)].get_expr(sl_u).kind
                    ):
                        var sl_decl = lookup_std_or_prelude_struct(
                            "StringLiteral",
                            solver,
                            dm,
                            diag,
                            stmt_span,
                        )
                        if dm.arenas.decls.is_valid_id(sl_decl):
                            var sl_pe = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.string_val(ssym_ct))
                            )
                            var sl_ps: List[ParamExprId] = [sl_pe]
                            ct_atid = dm.arenas.types.intern(
                                TypeKind.struct_type(
                                    sl_decl,
                                    dm.arenas.types.intern_param_slice(
                                        ImmSpan(sl_ps)
                                    ),
                                )
                            )
        ct_pval = Optional[PValue](ev.value)
        got_ct_cv = True
    return ev^


@inline(.never)
def _check_ct_decl_check_anytype_placeholder(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cd: AstComptimeDecl,
    stmt_span: FileSpan,
    ct_pval: Optional[PValue],
) -> Tuple[Bool, Bool]:
    var is_ev_type = False
    var ev_type_is_anytype_placeholder = False
    if case .some(epv) = ct_pval:
        match epv:
            case .type_val(tv_e):
                is_ev_type = True
                if (
                    pre_align_param(tv_e, dm.arenas.types)
                    == dm.arenas.types.type_type()
                ):
                    var init_u_any = dm.files.asts[
                        Int(cursor.ast_idx)
                    ].unwrap_parens(cd.init_expr)
                    var is_lit_anytype = False
                    if init_u_any.is_valid():
                        if case .decl_ref(asym_any_r, _) = (
                            dm.files.asts[Int(cursor.ast_idx)]
                            .get_expr(init_u_any)
                            .kind
                        ):
                            var asym_any: UInt32 = asym_any_r
                            if (
                                StdSymbols.classify_sym(
                                    asym_any,
                                    dm.arenas.interner,
                                )[0]
                                == StdSymbolKind.any_type
                                and asym_any not in cursor.local_sym_cvalues
                                and asym_any not in cursor.local_sym_decls
                            ):
                                var ahits_any = dm.arenas.scopes.lookup_lexical(
                                    cursor.scope, asym_any
                                )
                                var is_user_shadow_any = False
                                for ahi in range(len(ahits_any)):
                                    var ad_any = (
                                        _unwrap_import_decl_for_param_inf(
                                            dm,
                                            diag,
                                            solver,
                                            ahits_any[ahi],
                                            stmt_span,
                                        )
                                    )
                                    if dm.arenas.decls.is_valid_id(
                                        ad_any
                                    ) and not dm.is_std_package_decl(ad_any):
                                        is_user_shadow_any = True
                                        break
                                if not is_user_shadow_any:
                                    if len(ahits_any) > 0:
                                        is_lit_anytype = True
                                    elif dm.pg.disable_prebuilt_packages:
                                        is_lit_anytype = True
                                    else:
                                        var phits_any = (
                                            dm.lookup_prelude_symbol(
                                                diag, asym_any
                                            )
                                        )
                                        for phi in range(len(phits_any)):
                                            var pd_any = _unwrap_import_decl_for_param_inf(
                                                dm,
                                                diag,
                                                solver,
                                                phits_any[phi],
                                                stmt_span,
                                            )
                                            if dm.arenas.decls.is_valid_id(
                                                pd_any
                                            ) and dm.is_std_package_decl(
                                                pd_any
                                            ):
                                                is_lit_anytype = True
                                                break
                    if not is_lit_anytype:
                        ev_type_is_anytype_placeholder = True
            case _:
                pass
    return (is_ev_type, ev_type_is_anytype_placeholder)


@inline(.never)
def _retag_ct_list_blob(
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    dm: DeclMaterializer,
    cd: AstComptimeDecl,
    ct_atid: TypeId,
    mr_raw_ct: UInt32,
    mut ct_pval: Optional[PValue],
):
    if (mr_raw_ct & _CT_LIST_BLOB_TAG) != 0:
        var lidx_ct = Int(mr_raw_ct & UInt32(0x3FFF_FFFF))
        var retag_mr = PValue.mem_ref_val(mr_raw_ct, ct_atid)
        ct_pval = Optional[PValue](retag_mr)
        solver.eval_ctx.bind_local(cd.name_sym, retag_mr)
        var ct_can = pre_align_param(ct_atid, dm.arenas.types)
        if ct_can.is_valid() and Int(ct_can.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(lst_sd_r, lst_psp) = dm.arenas.types.get(
                ct_can
            ).kind:
                var lst_sd = unwrap_import_decl_fast(dm, lst_sd_r)
                if (
                    dm.arenas.decls.is_valid_id(lst_sd)
                    and dm.is_std_package_decl(lst_sd)
                    and not lst_psp.is_empty()
                ):
                    var lst_k = dm.arenas.std_symbols.kind_of_decl(lst_sd)
                    if (
                        lst_k == StdSymbolKind.list
                        or lst_k == StdSymbolKind.array
                    ):
                        var lst_p0 = dm.arenas.types.param_slice_view(lst_psp)[
                            0
                        ]
                        var el_t_ct = extract_type_from_pe(dm, lst_p0)
                        if (
                            el_t_ct.is_valid()
                            and not dm.arenas.types.is_error_type(el_t_ct)
                        ):
                            if lidx_ct < len(cf_ctx.exec.ct_list_elem_types):
                                cf_ctx.exec.ct_list_elem_types[
                                    lidx_ct
                                ] = el_t_ct
                            if lidx_ct < len(cf_ctx.exec.ct_lists):
                                for li_r in range(
                                    len(cf_ctx.exec.ct_lists[lidx_ct])
                                ):
                                    match cf_ctx.exec.ct_lists[lidx_ct][li_r]:
                                        case .float_val(
                                            fb_r,
                                            _,
                                        ):
                                            cf_ctx.exec.ct_lists[lidx_ct][
                                                li_r
                                            ] = PValue.float_val(
                                                fb_r,
                                                el_t_ct,
                                            )
                                        case .int_val(
                                            iv_r,
                                            _,
                                        ):
                                            cf_ctx.exec.ct_lists[lidx_ct][
                                                li_r
                                            ] = PValue.int_val(
                                                iv_r,
                                                el_t_ct,
                                            )
                                        case _:
                                            pass


@inline(.never)
def _retag_ct_select_pe(
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    cd: AstComptimeDecl,
    ct_atid: TypeId,
    sel_spe_ct: ParamExprId,
    mut ct_pval: Optional[PValue],
):
    if sel_spe_ct.is_valid() and Int(sel_spe_ct.raw) < len(
        dm.arenas.param_exprs.nodes
    ):
        if case .param_op(
            ParamOpCode.select, sel_sp_ct, _
        ) = dm.arenas.param_exprs.nodes[Int(sel_spe_ct.raw)]:
            var sel_a_ct = dm.arenas.param_exprs._snapshot_args(sel_sp_ct)
            if len(sel_a_ct) == 3:
                var el_t_sel = TypeId.INVALID
                var ct_can_s = pre_align_param(ct_atid, dm.arenas.types)
                if ct_can_s.is_valid() and Int(ct_can_s.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(
                        lst_sd_s, lst_psp_s
                    ) = dm.arenas.types.get(ct_can_s).kind:
                        var lst_sdu = unwrap_import_decl_fast(dm, lst_sd_s)
                        var lst_ks = dm.arenas.std_symbols.kind_of_decl(lst_sdu)
                        if not lst_psp_s.is_empty() and (
                            lst_ks == StdSymbolKind.list
                            or lst_ks == StdSymbolKind.array
                        ):
                            var lp0 = dm.arenas.types.param_slice_view(
                                lst_psp_s
                            )[0]
                            var et_s = extract_type_from_pe(dm, lp0)
                            if (
                                et_s.is_valid()
                                and not dm.arenas.types.is_error_type(et_s)
                            ):
                                el_t_sel = et_s
                var new_sel_a = List[ParamExprId](capacity=3)
                new_sel_a.append(sel_a_ct[0])
                for bi_s in range(1, 3):
                    var bpe_s = sel_a_ct[bi_s]
                    if bpe_s.is_valid() and Int(bpe_s.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(
                            .mem_ref_val(mr_b, _)
                        ) = dm.arenas.param_exprs.nodes[Int(bpe_s.raw)]:
                            if (mr_b & _CT_LIST_BLOB_TAG) != 0:
                                var li_b = Int(mr_b & UInt32(0x3FFF_FFFF))
                                if el_t_sel.is_valid():
                                    if li_b < len(
                                        cf_ctx.exec.ct_list_elem_types
                                    ):
                                        cf_ctx.exec.ct_list_elem_types[
                                            li_b
                                        ] = el_t_sel
                                    if li_b < len(cf_ctx.exec.ct_lists):
                                        for lir in range(
                                            len(cf_ctx.exec.ct_lists[li_b])
                                        ):
                                            match cf_ctx.exec.ct_lists[li_b][
                                                lir
                                            ]:
                                                case .float_val(
                                                    fbr,
                                                    _,
                                                ):
                                                    cf_ctx.exec.ct_lists[li_b][
                                                        lir
                                                    ] = PValue.float_val(
                                                        fbr,
                                                        el_t_sel,
                                                    )
                                                case .int_val(
                                                    ivr,
                                                    _,
                                                ):
                                                    cf_ctx.exec.ct_lists[li_b][
                                                        lir
                                                    ] = PValue.int_val(
                                                        ivr,
                                                        el_t_sel,
                                                    )
                                                case _:
                                                    pass
                                bpe_s = dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.mem_ref_val(
                                            mr_b,
                                            ct_atid,
                                        )
                                    )
                                )
                        elif case .value(
                            .param_list_val(_, pl_sp_b)
                        ) = dm.arenas.param_exprs.nodes[Int(bpe_s.raw)]:
                            var new_pl_sp = pl_sp_b
                            if el_t_sel.is_valid():
                                var pl_el_snap = (
                                    dm.arenas.param_exprs._snapshot_args(
                                        pl_sp_b
                                    )
                                )
                                var pl_new_els = List[ParamExprId](
                                    capacity=len(pl_el_snap)
                                )
                                for ple_i in range(len(pl_el_snap)):
                                    var ple_id = pl_el_snap[ple_i]
                                    if ple_id.is_valid() and Int(
                                        ple_id.raw
                                    ) < len(dm.arenas.param_exprs.nodes):
                                        match dm.arenas.param_exprs.nodes[
                                            Int(ple_id.raw)
                                        ]:
                                            case .value(
                                                .float_val(
                                                    fbr_p,
                                                    _,
                                                )
                                            ):
                                                ple_id = dm.arenas.param_exprs.intern(
                                                    ParamExprNode.value(
                                                        PValue.float_val(
                                                            fbr_p,
                                                            el_t_sel,
                                                        )
                                                    )
                                                )
                                            case .value(
                                                .int_val(
                                                    ivr_p,
                                                    _,
                                                )
                                            ):
                                                ple_id = dm.arenas.param_exprs.intern(
                                                    ParamExprNode.value(
                                                        PValue.int_val(
                                                            ivr_p,
                                                            el_t_sel,
                                                        )
                                                    )
                                                )
                                            case _:
                                                pass
                                    pl_new_els.append(ple_id)
                                new_pl_sp = dm.arenas.param_exprs.push_args(
                                    ImmSpan(pl_new_els)
                                )
                            bpe_s = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.param_list_val(
                                        ct_atid,
                                        new_pl_sp,
                                    )
                                )
                            )
                    new_sel_a.append(bpe_s)
                var retag_sel_pe = dm.arenas.param_exprs.fold_param_op(
                    ParamOpCode.select,
                    dm.arenas.param_exprs.push_args(ImmSpan(new_sel_a)),
                    ct_atid,
                )
                var retag_sel_pv = PValue.symbolic_param_expr(retag_sel_pe)
                ct_pval = Optional[PValue](retag_sel_pv)
                solver.eval_ctx.bind_local(cd.name_sym, retag_sel_pv)


@inline(.never)
def _check_ct_decl_retag_type_ann(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cd: AstComptimeDecl,
    stmt_span: FileSpan,
    is_ev_type: Bool,
    mut ct_atid: TypeId,
    mut ct_pval: Optional[PValue],
):
    if cd.type_ann.is_valid():
        var _sp_ca_d = diag.begin_spec_scope()
        var ca_st = solver.eval_ctx.begin_speculative_diags()
        var ca_t = _eval_type_expr(
            make_infer_hooks(),
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            cd.type_ann,
            cursor.scope,
        )
        solver.eval_ctx.discard_speculative_diags(ca_st, diag)
        solver.eval_ctx.end_speculative_diags(ca_st, diag, commit=False)
        diag.end_spec_scope_rollback(_sp_ca_d)
        if (
            ca_t.is_valid()
            and not dm.arenas.types.is_error_type(ca_t)
            and _is_explicit_comptime_value_type_ann(dm, diag, ca_t)
        ):
            ct_atid = resolve_type_projection_sema(
                ca_t, solver, dm, diag, stmt_span
            )
            if not is_ev_type:
                if case .some(.param_list_val(_, pl_sp_ct)) = (ct_pval):
                    var retag_pv = PValue.param_list_val(ct_atid, pl_sp_ct)
                    ct_pval = Optional[PValue](retag_pv)
                    solver.eval_ctx.bind_local(cd.name_sym, retag_pv)
                elif case .some(.mem_ref_val(mr_raw_ct, _)) = (ct_pval):
                    _retag_ct_list_blob(
                        cf_ctx, solver, dm, cd, ct_atid, mr_raw_ct, ct_pval
                    )
                elif case .some(.symbolic_param_expr(sel_spe_ct)) = ct_pval:
                    _retag_ct_select_pe(
                        cf_ctx, solver, dm, cd, ct_atid, sel_spe_ct, ct_pval
                    )


@inline(.never)
def _check_ct_decl_needs_synth_pre(
    cursor: InferCursor,
    cf_ctx: ComptimeCFContext,
    mut dm: DeclMaterializer,
    cd: AstComptimeDecl,
    ev: EvalResult,
    prev_opq_ct: UInt64,
    is_ev_type: Bool,
    ev_type_is_anytype_placeholder: Bool,
    ct_atid: TypeId,
    ct_pval: Optional[PValue],
    mut need_synth_ct: Bool,
    mut ctc: TypeId,
    mut is_call_expr_ct: Bool,
    mut cd_u: ExprId,
):
    ctc = pre_align_param(ct_atid, dm.arenas.types)
    var is_none_lit_ct = False
    is_call_expr_ct = False
    cd_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(cd.init_expr)
    if cd_u.is_valid():
        var cd_uk = dm.files.asts[Int(cursor.ast_idx)].get_expr(cd_u).kind
        if case .none_lit() = cd_uk:
            is_none_lit_ct = True
        elif case .call(_, _) = cd_uk:
            is_call_expr_ct = True
    var is_opaque_call_ev = False
    if (
        is_call_expr_ct
        and cf_ctx.exec.next_opaque_fallback_id != prev_opq_ct
        and not cd.type_ann.is_valid()
    ):
        if case .symbolic_param_expr(opq_spe) = ev.value:
            if opq_spe.is_valid() and Int(opq_spe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .quote_node(_) = (
                    dm.arenas.param_exprs.nodes[Int(opq_spe.raw)]
                ):
                    is_opaque_call_ev = True
    if ev_type_is_anytype_placeholder or (
        not is_ev_type
        and (
            not ctc.is_valid()
            or dm.arenas.types.is_error_type(ctc)
            or ctc == dm.arenas.types.type_type()
            or (ctc == dm.arenas.types.none_type() and not is_none_lit_ct)
            or is_opaque_call_ev
        )
    ):
        need_synth_ct = True
    if not need_synth_ct:
        var chk_proj_t = ctc
        if case .some(.type_val(tv_ct)) = ct_pval:
            chk_proj_t = pre_align_param(tv_ct, dm.arenas.types)
        if chk_proj_t.is_valid() and Int(chk_proj_t.raw) < Int(
            dm.arenas.types.count()
        ):
            match dm.arenas.types.get(chk_proj_t).kind:
                case .type_projection(_, md_ct, _):
                    if not dm.arenas.decls.is_valid_id(md_ct):
                        need_synth_ct = True
                case .struct_type(_, ct_psp):
                    var ct_pv = dm.arenas.types.param_slice_view(ct_psp)
                    for ct_pi in range(len(ct_pv)):
                        var ct_pe = ct_pv[ct_pi]
                        if ct_pe.is_valid() and Int(ct_pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .reflect_query(
                                _, _, _, _, _
                            ) = dm.arenas.param_exprs.nodes[Int(ct_pe.raw)]:
                                need_synth_ct = True
                                break
                case _:
                    pass


@inline(.never)
def _check_ct_decl_needs_synth_post(
    cursor: InferCursor,
    mut dm: DeclMaterializer,
    cd: AstComptimeDecl,
    is_ev_type: Bool,
    ct_pval: Optional[PValue],
    is_call_expr_ct: Bool,
    cd_u: ExprId,
    mut ctc: TypeId,
    mut need_synth_ct: Bool,
    mut concrete_attr_sub_chk: Bool,
):
    if not need_synth_ct:
        if case .some(.symbolic_param_expr(ct_spe)) = (ct_pval):
            var is_cast_spe = False
            if ct_spe.is_valid() and Int(ct_spe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(ct_spe.raw)]:
                    case .param_op(
                        ParamOpCode.bit_or | ParamOpCode.bit_and,
                        _,
                        _,
                    ):
                        need_synth_ct = True
                    case .param_op(ParamOpCode.select, _, _):
                        var is_sub_cd = False
                        if cd_u.is_valid():
                            if case .subscript(_, _) = (
                                dm.files.asts[Int(cursor.ast_idx)]
                                .get_expr(cd_u)
                                .kind
                            ):
                                is_sub_cd = True
                        if (
                            not is_sub_cd
                            and ctc.is_valid()
                            and not dm.arenas.types.is_error_type(ctc)
                            and ctc != dm.arenas.types.type_type()
                            and ctc != dm.arenas.types.non_struct_type()
                        ):
                            is_cast_spe = True
                    case .downcast(_, _) | .upcast(_, _):
                        is_cast_spe = True
                    case _:
                        pass
            if (
                not need_synth_ct
                and not is_cast_spe
                and cd_u.is_valid()
                and not _ast_expr_contains_downcast(
                    dm.files.asts[Int(cursor.ast_idx)],
                    dm,
                    cd_u,
                )
            ):
                match dm.files.asts[Int(cursor.ast_idx)].get_expr(cd_u).kind:
                    case (.subscript(_, _) | .binary_op(_, _, _)):
                        if not cd.type_ann.is_valid():
                            need_synth_ct = True
                    case .call(_, _):
                        if not cd.type_ann.is_valid():
                            need_synth_ct = True
                            if _ast_expr_has_nested_attr_subscript(
                                dm.files.asts[Int(cursor.ast_idx)],
                                cd_u,
                            ):
                                concrete_attr_sub_chk = True
                    case _:
                        pass
        elif is_call_expr_ct and not is_ev_type and not cd.type_ann.is_valid():
            if case .some(.struct_val(sv_tid_ct, _)) = (ct_pval):
                var is_std_plist_ct = False
                var sv_c_ct = pre_align_param(sv_tid_ct, dm.arenas.types)
                if sv_c_ct.is_valid() and Int(sv_c_ct.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(sv_sd_ct, _) = (
                        dm.arenas.types.get(sv_c_ct).kind
                    ):
                        var sv_sdu_ct = unwrap_import_decl_fast(dm, sv_sd_ct)
                        var sv_k_ct = dm.arenas.std_symbols.kind_of_decl(
                            sv_sdu_ct
                        )
                        if (
                            sv_k_ct == StdSymbolKind.parameter_list
                            or sv_k_ct == StdSymbolKind.type_list
                        ):
                            is_std_plist_ct = True
                if not is_std_plist_ct and is_symbolic_or_deferred_type(
                    dm, sv_tid_ct
                ):
                    need_synth_ct = True
                    if cd_u.is_valid() and _ast_expr_has_nested_attr_subscript(
                        dm.files.asts[Int(cursor.ast_idx)],
                        cd_u,
                    ):
                        concrete_attr_sub_chk = True
    if not need_synth_ct and ctc == dm.arenas.types.non_struct_type():
        need_synth_ct = True
    if not need_synth_ct and cd_u.is_valid() and not cd.type_ann.is_valid():
        if case .subscript(_, _) = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(cd_u).kind
        ):
            var chk_pdt = ctc
            if case .some(.type_val(tv_pd)) = ct_pval:
                chk_pdt = pre_align_param(tv_pd, dm.arenas.types)
            if chk_pdt.is_valid() and Int(chk_pdt.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .param_decl_type(sub_pd) = (
                    dm.arenas.types.get(chk_pdt).kind
                ):
                    if dm.arenas.decls.is_valid_id(
                        sub_pd
                    ) and dm.arenas.decls.has_signature(sub_pd):
                        var sp_t = pre_align_param(
                            dm.arenas.decls.get_signature(sub_pd).type_id,
                            dm.arenas.types,
                        )
                        if sp_t.is_valid() and Int(sp_t.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(_, _) = (
                                dm.arenas.types.get(sp_t).kind
                            ):
                                need_synth_ct = True
    if (
        not need_synth_ct
        and cd_u.is_valid()
        and not _ast_expr_contains_downcast(
            dm.files.asts[Int(cursor.ast_idx)],
            dm,
            cd_u,
        )
    ):
        var is_call_u_ct = False
        if case .call(_, _) = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(cd_u).kind
        ):
            is_call_u_ct = True
        if is_call_u_ct or _ast_expr_has_nested_attr_subscript(
            dm.files.asts[Int(cursor.ast_idx)],
            cd_u,
        ):
            need_synth_ct = True
            if _ast_expr_has_nested_attr_subscript(
                dm.files.asts[Int(cursor.ast_idx)],
                cd_u,
            ):
                concrete_attr_sub_chk = True
        elif not cd.type_ann.is_valid():
            if case .some(.string_val(_)) = ct_pval:
                if case .attr_ref(_, _, _) = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(cd_u).kind
                ):
                    need_synth_ct = True


@inline(.never)
def _check_ct_decl_synth_fallback(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cd: AstComptimeDecl,
    stmt_span: FileSpan,
    diag_before_ct: Int,
    ct_spec_emitted_fatal: Bool,
    need_synth_ct: Bool,
    concrete_attr_sub_chk: Bool,
    mut got_ct_cv: Bool,
    mut ct_atid: TypeId,
    mut ct_pval: Optional[PValue],
):
    if need_synth_ct:
        var _sp_sd = diag.begin_spec_scope()
        var s_tok = solver.begin_trial(diag)
        var prev_ct_f = cursor.in_comptime_context
        var prev_rt_f = cursor.has_runtime_builder
        cursor.in_comptime_context = True
        cursor.has_runtime_builder = False
        var sav = synthesize(cursor, cf_ctx, solver, dm, diag, cd.init_expr)
        cursor.in_comptime_context = prev_ct_f
        cursor.has_runtime_builder = prev_rt_f
        var synth_t = TypeId.INVALID
        var synth_pv = Optional[PValue](None)
        var ct_synth_failed_did = DiagId.INVALID
        var fwd_ct_err = Optional[Tuple[String, FileSpan, String]](None)
        if case .cvalue_idx(scvi) = sav:
            if Int(scvi) < len(solver.m4.cvalues):
                var scv_i = solver.m4.cvalues[Int(scvi)].copy()
                if (
                    scv_i.type_id.is_valid()
                    and not dm.arenas.types.is_error_type(scv_i.type_id)
                    and scv_i.type_id != dm.arenas.types.type_type()
                ):
                    synth_t = scv_i.type_id
                    synth_pv = scv_i.pval
            # R1-GAP-7a: reject raising calls (including `.mojoc` raising ctors
            # like `comptime x = Int("bad")`) inside local comptime initializers.
            var cd_u_r = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                cd.init_expr
            )
            if (
                not ct_spec_emitted_fatal
                and diag.committed_error_count() == diag_before_ct
                and not (
                    dm.arenas.decls.is_valid_id(cursor.enclosing_decl)
                    and dm.is_std_package_decl(cursor.enclosing_decl)
                )
                and cd_u_r.is_valid()
            ):
                var ci_ct_opt = cursor.typed_info.call_info.find(
                    _p3_key(cursor.file_id, cd_u_r)
                )
                if not ci_ct_opt and cd_u_r != cd.init_expr:
                    ci_ct_opt = cursor.typed_info.call_info.find(
                        _p3_key(cursor.file_id, cd.init_expr)
                    )
                if case .some(ci_ct) = ci_ct_opt:
                    if ci_ct.is_raising and not solver.unify_is_never(
                        dm, ci_ct.error_type
                    ):
                        fwd_ct_err = (
                            String("comptime-raising-call"),
                            dm.files.asts[Int(cursor.ast_idx)]
                            .get_expr(cd.init_expr)
                            .span,
                            String(
                                "cannot call raising function"
                                " in comptime initializer"
                            ),
                        )
        elif case .error_val(_) = sav:
            var sdi = Int(_sp_sd)
            while sdi < len(diag.spec_records):
                if (
                    not diag.is_record_discarded(diag.spec_records[sdi].id)
                    and diag.spec_records[sdi].severity
                    == DiagnosticSeverity.error
                ):
                    var scode = diag.spec_records[sdi].code
                    if scode == "reflect-missing-field" or (
                        not ct_spec_emitted_fatal
                        and diag.committed_error_count() == diag_before_ct
                        and (
                            scode == "where-violated"
                            or scode == "unsatisfied-where"
                            or scode == "type-mismatch"
                            or scode == "trait-not-implemented"
                            or scode == "invalid-param-value"
                            or (not got_ct_cv and scode == "undefined-member")
                            or (
                                got_ct_cv
                                and not concrete_attr_sub_chk
                                and scode == "no-matching-overload"
                            )
                        )
                    ):
                        fwd_ct_err = (
                            scode,
                            diag.spec_records[sdi].span,
                            diag.spec_records[sdi].message,
                        )
                        break
                sdi += 1
        solver.rollback_trial(s_tok, diag)
        diag.end_spec_scope_rollback(_sp_sd)
        if case .some(fce) = fwd_ct_err:
            ct_synth_failed_did = diag.emit(fce[0], fce[1], fce[2])
        if ct_synth_failed_did.is_valid():
            got_ct_cv = False
            var err_ct_tid = dm.arenas.types.make_error_type(
                ct_synth_failed_did
            )
            var err_ct_cv = CValue(
                err_ct_tid,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](PValue.error_pval(ct_synth_failed_did)),
            )
            cursor.local_sym_cvalues[cd.name_sym] = err_ct_cv.copy()
            var err_hits = dm.arenas.scopes.lookup_local(
                cursor.scope, cd.name_sym
            )
            for ehi in range(len(err_hits)):
                var ead = err_hits[ehi]
                if dm.arenas.decls.is_valid_id(ead):
                    dm.arenas.decls.mark_erroneous(ead, ct_synth_failed_did)
                    solver.m4.decl_poisoned[ead] = ct_synth_failed_did
                    cursor.local_cvalues[ead] = err_ct_cv.copy()
                    cursor.local_sym_decls[cd.name_sym] = ead
        elif synth_t.is_valid():
            ct_atid = synth_t
            var overwrite_pv = not ct_pval
            if not overwrite_pv:
                if case .some(.symbolic_param_expr(_)) = (ct_pval):
                    overwrite_pv = True
                elif case .some(.type_val(old_tv)) = ct_pval:
                    if (
                        pre_align_param(old_tv, dm.arenas.types)
                        == dm.arenas.types.type_type()
                    ):
                        overwrite_pv = True
            if overwrite_pv and synth_pv.__bool__():
                ct_pval = synth_pv
                if case .some(spv_b) = synth_pv:
                    solver.eval_ctx.bind_local(cd.name_sym, spv_b)
            got_ct_cv = True


@inline(.never)
def _check_ct_decl_named(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cd: AstComptimeDecl,
    stmt_span: FileSpan,
):
    var diag_before_ct = 0
    var prev_opq_ct = UInt64(0)
    var ct_spec_emitted_fatal = False
    var got_ct_cv = False
    var ct_atid = TypeId.INVALID
    var ct_pval = Optional[PValue](None)
    var ev = _check_ct_decl_eval_and_infer_lit_type(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        cd,
        stmt_span,
        diag_before_ct,
        prev_opq_ct,
        ct_spec_emitted_fatal,
        got_ct_cv,
        ct_atid,
        ct_pval,
    )
    var need_synth_ct = not got_ct_cv
    var concrete_attr_sub_chk = False
    if got_ct_cv:
        var any_res = _check_ct_decl_check_anytype_placeholder(
            cursor, solver, dm, diag, cd, stmt_span, ct_pval
        )
        var is_ev_type = any_res[0]
        var ev_type_is_anytype_placeholder = any_res[1]
        _check_ct_decl_retag_type_ann(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            cd,
            stmt_span,
            is_ev_type,
            ct_atid,
            ct_pval,
        )
        var ctc = TypeId.INVALID
        var is_call_expr_ct = False
        var cd_u = ExprId.INVALID
        _check_ct_decl_needs_synth_pre(
            cursor,
            cf_ctx,
            dm,
            cd,
            ev,
            prev_opq_ct,
            is_ev_type,
            ev_type_is_anytype_placeholder,
            ct_atid,
            ct_pval,
            need_synth_ct,
            ctc,
            is_call_expr_ct,
            cd_u,
        )
        _check_ct_decl_needs_synth_post(
            cursor,
            dm,
            cd,
            is_ev_type,
            ct_pval,
            is_call_expr_ct,
            cd_u,
            ctc,
            need_synth_ct,
            concrete_attr_sub_chk,
        )
    _check_ct_decl_synth_fallback(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        cd,
        stmt_span,
        diag_before_ct,
        ct_spec_emitted_fatal,
        need_synth_ct,
        concrete_attr_sub_chk,
        got_ct_cv,
        ct_atid,
        ct_pval,
    )
    if got_ct_cv:
        var ct_atid_can_v = pre_align_param(ct_atid, dm.arenas.types)
        var ct_atid_is_trait_bound = False
        if ct_atid_can_v.is_valid() and Int(ct_atid_can_v.raw) < Int(
            dm.arenas.types.count()
        ):
            match dm.arenas.types.get(ct_atid_can_v).kind:
                case (.trait_type(_) | .trait_intersection(_) | .some_trait(_)):
                    ct_atid_is_trait_bound = True
                case _:
                    pass
        if (
            ct_atid.is_valid()
            and not dm.arenas.types.is_error_type(ct_atid)
            and not _is_meta_type_val(dm, ct_atid)
            and not ct_atid_is_trait_bound
            and ct_atid_can_v != dm.arenas.types.type_type()
        ):
            var ct_pv_is_type_like = False
            if case .some(.type_val(_)) = ct_pval:
                ct_pv_is_type_like = True
            elif case .some(.singleton_val(_)) = ct_pval:
                ct_pv_is_type_like = True
            elif case .some(.symbolic_param_expr(ct_opq_spe)) = ct_pval:
                if (
                    ct_opq_spe.is_valid()
                    and Int(ct_opq_spe.raw) < len(dm.arenas.param_exprs.nodes)
                    and not cf_ctx.exec.runtime_expr_types.find(ct_opq_spe)
                ):
                    if case .quote_node(_) = dm.arenas.param_exprs.nodes[
                        Int(ct_opq_spe.raw)
                    ]:
                        cf_ctx.exec.runtime_expr_types[ct_opq_spe] = (
                            False,
                            pre_align_param(ct_atid, dm.arenas.types),
                            False,
                        )
            if ct_pv_is_type_like:
                var sym_ad = DeclId.INVALID
                var sym_hits = dm.arenas.scopes.lookup_local(
                    cursor.scope, cd.name_sym
                )
                for shi in range(len(sym_hits)):
                    if (
                        dm.arenas.decls.is_valid_id(sym_hits[shi])
                        and dm.arenas.decls.get_entry(sym_hits[shi]).kind
                        == DeclKind.alias_decl
                    ):
                        sym_ad = sym_hits[shi]
                        break
                var rep_ct_pv = PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(sym_ad, ct_atid)
                    )
                )
                ct_pval = Optional[PValue](rep_ct_pv)
                solver.eval_ctx.bind_local(cd.name_sym, rep_ct_pv)
        var a_cv = CValue(
            ct_atid,
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            ct_pval,
        )
        cursor.local_sym_cvalues[cd.name_sym] = a_cv.copy()
        var hits = dm.arenas.scopes.lookup_local(cursor.scope, cd.name_sym)
        for hi in range(len(hits)):
            var ad = hits[hi]
            if (
                dm.arenas.decls.is_valid_id(ad)
                and dm.arenas.decls.get_entry(ad).kind == DeclKind.alias_decl
            ):
                _update_decl_resolved_type(dm, solver, ad, ct_atid)
                cursor.local_cvalues[ad] = a_cv.copy()
                cursor.local_sym_decls[cd.name_sym] = ad
                if case .some(ct_pv_eq) = ct_pval:
                    solver.eval_ctx.bind_decl(ad, ct_pv_eq)
                    var ct_val_pe = _pvalue_to_param_expr(
                        dm.arenas.param_exprs, ct_pv_eq
                    )
                    if ct_val_pe.is_valid():
                        var ad_pe_t = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(ad, ct_atid)
                        )
                        var ad_pe_ty = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(
                                ad, dm.arenas.types.type_type()
                            )
                        )
                        solver.eval_ctx.assumptions.union_eq(ad_pe_t, ct_val_pe)
                        solver.eval_ctx.assumptions.union_eq(
                            ad_pe_ty, ct_val_pe
                        )
                break


@inline(.never)
def _check_ct_decl_tuple_destructure(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cd: AstComptimeDecl,
    stmt_span: FileSpan,
):
    # Local comptime tuple destructuring (`comptime C, D = (1, 2)`)
    var ct_tok_d = solver.eval_ctx.begin_speculative_diags()
    var ev_d = eval_comptime_ast_expr(
        cursor.file_id,
        cursor.ast_idx,
        cd.init_expr,
        cursor.scope,
        dm,
        diag,
        solver.eval_ctx,
        cf_ctx,
        require_comptime=True,
    )
    solver.eval_ctx.discard_speculative_diags(ct_tok_d, diag)
    solver.eval_ctx.end_speculative_diags(ct_tok_d, diag, commit=False)
    if ev_d.kind != EvalOutcomeKind.error_poisoned:
        var work_u = List[Tuple[ExprId, PValue]]()
        work_u.append((cd.target_expr, ev_d.value))
        while len(work_u) > 0:
            var item_u = work_u.pop()
            var te_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                item_u[0]
            )
            if not te_u.is_valid():
                continue
            var tk_u = dm.files.asts[Int(cursor.ast_idx)].get_expr(te_u).kind
            if case .decl_ref(dsym, _) = tk_u:
                if dsym != 0 and dsym != StringInterner.SYM_WILDCARD:
                    var dpv = item_u[1]
                    solver.eval_ctx.bind_local(dsym, dpv)
                    var dtid = _pvalue_type_id(dpv, solver, dm, diag, stmt_span)
                    var d_cv = CValue(
                        dtid,
                        OriginId.INVALID,
                        ValueCategory.pvalue,
                        True,
                        Optional[PValue](dpv),
                    )
                    cursor.local_sym_cvalues[dsym] = d_cv.copy()
                    var dhits = dm.arenas.scopes.lookup_local(
                        cursor.scope, dsym
                    )
                    for dhi in range(len(dhits)):
                        var dad = dhits[dhi]
                        if (
                            dm.arenas.decls.is_valid_id(dad)
                            and dm.arenas.decls.get_entry(dad).kind
                            == DeclKind.alias_decl
                        ):
                            _update_decl_resolved_type(dm, solver, dad, dtid)
                            cursor.local_cvalues[dad] = d_cv.copy()
                            cursor.local_sym_decls[dsym] = dad
                            break
            elif case .tuple_lit(tsp) = tk_u:
                var telms_v = dm.files.asts[Int(cursor.ast_idx)].view_expr_ids(
                    tsp
                )
                var telms = List[ExprId](capacity=len(telms_v))
                for ti in range(len(telms_v)):
                    telms.append(telms_v[ti])
                var r_pes = List[ParamExprId]()
                match item_u[1]:
                    case .param_list_val(_, r_sp) | .struct_val(_, r_sp):
                        r_pes = dm.arenas.param_exprs._snapshot_args(r_sp)
                    case _:
                        pass
                if len(telms) == len(r_pes):
                    for ti in range(len(telms) - 1, -1, -1):
                        var rpe = r_pes[ti]
                        var rpv = PValue.symbolic_param_expr(rpe)
                        if rpe.is_valid() and Int(rpe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(vpv) = (
                                dm.arenas.param_exprs.nodes[Int(rpe.raw)]
                            ):
                                rpv = vpv
                        work_u.append((telms[ti], rpv))


@inline(.never)
def _check_ct_decl(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    var snode = dm.files.asts[Int(cursor.ast_idx)].get_stmt(sid)
    if case .comptime_decl(cd_idx) = snode.kind:
        var cd = dm.files.asts[Int(cursor.ast_idx)].get_comptime_decl(cd_idx)
        if _check_ct_decl_prechecks(
            cursor, cf_ctx, solver, dm, diag, cd, snode.span
        ):
            return InferControlFlow.normal
        if (
            (cd.name_sym != 0 or cd.target_expr.is_valid())
            and cd.init_expr.is_valid()
            and cd.params.is_empty()
        ):
            var saved_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
            var saved_rt_types = cf_ctx.exec.runtime_arg_types.copy()
            for kv in cursor.local_sym_cvalues.items():
                var lsym_k = kv.key
                ref lcv_v = kv.value
                if (
                    not lcv_v.is_comptime
                    and lsym_k != 0
                    and lsym_k != StringInterner.SYM_WILDCARD
                    and lcv_v.type_id.is_valid()
                ):
                    cf_ctx.exec.runtime_arg_syms.add(lsym_k)
                    cf_ctx.exec.runtime_arg_types[lsym_k] = lcv_v.type_id
            if cd.name_sym != 0:
                _check_ct_decl_named(
                    cursor, cf_ctx, solver, dm, diag, cd, snode.span
                )
            else:
                _check_ct_decl_tuple_destructure(
                    cursor, cf_ctx, solver, dm, diag, cd, snode.span
                )
            cf_ctx.exec.runtime_arg_syms = saved_rt_syms^
            cf_ctx.exec.runtime_arg_types = saved_rt_types^
    return InferControlFlow.normal


@inline(.never)
def _check_def_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var snode = ast.get_stmt(sid)
    if case .def_decl(dd_idx) = snode.kind:
        var dd = ast.get_def_decl(dd_idx)
        var fn_decl = DeclId.INVALID
        if dd.name_sym != 0:
            var hits = dm.arenas.scopes.lookup_local(cursor.scope, dd.name_sym)
            for hi in range(len(hits)):
                if case .some(aref) = dm.decl_ast_ref.find(hits[hi]):
                    if aref[0] == cursor.file_id and aref[1] == sid:
                        fn_decl = hits[hi]
                        break
        if dm.arenas.decls.is_valid_id(fn_decl):
            var is_thin = True
            var cap_origins = SliceSpan.EMPTY
            if case .some(cap_err) = _check_nested_def_captures(
                cursor,
                dm,
                diag,
                fn_decl,
                dd_idx,
                cursor.scope,
                is_thin,
                cap_origins,
            ):
                dm.arenas.decls.mark_erroneous(fn_decl, cap_err)
                solver.m4.decl_poisoned[fn_decl] = cap_err
                return InferControlFlow.normal
            _resolve_nested_fn_closure_captures(
                cursor, dm, fn_decl, cap_origins
            )
            if not dm.arenas.decls.has_signature(fn_decl):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, fn_decl, dd.span)
                except:
                    pass
            if dm.arenas.decls.is_valid_id(
                cursor.enclosing_type_decl
            ) and dm.arenas.decls.has_signature(fn_decl):
                var nf_sig = dm.arenas.decls.get_signature(fn_decl).copy()
                if nf_sig.param_decls.is_empty() and nf_sig.type_id.is_valid():
                    var nf_t1 = _normalize_decl_param_index_to_decl(
                        nf_sig.type_id,
                        cursor.enclosing_type_decl,
                        dm,
                        target_depth=0,
                    )
                    var nf_t2 = _normalize_decl_param_index_to_decl(
                        nf_t1,
                        cursor.enclosing_type_decl,
                        dm,
                        target_depth=1,
                    )
                    if nf_t2 != nf_sig.type_id:
                        _set_signature_preserving_resolvedness(
                            dm,
                            fn_decl,
                            DeclSignature(
                                fn_decl,
                                nf_t2,
                                nf_sig.param_decls,
                                nf_sig.where_constraints,
                                nf_sig.conformances,
                                nf_sig.members_scope,
                                nf_sig.is_public,
                                nf_sig.type_convention,
                                nf_sig.linear_error_msg_sym,
                                nf_sig.allow_legacy_any_origin_fields,
                            ),
                        )
            if dd.sig.return_type.is_valid() and dm.arenas.decls.has_signature(
                fn_decl
            ):
                var pre_ftid = dm.arenas.decls.get_signature(fn_decl).type_id
                if pre_ftid.is_valid() and Int(pre_ftid.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .fn_type(
                        pre_ps_r, pre_aspan_r, pre_rt_r, pre_midx_r
                    ) = dm.arenas.types.get(pre_ftid).kind:
                        var pre_ps = pre_ps_r
                        var pre_aspan = pre_aspan_r
                        var pre_rt = pre_rt_r
                        var pre_midx = pre_midx_r
                        var pre_rt_c = pre_align_param(pre_rt, dm.arenas.types)
                        var is_bare_simd_rt = False
                        if pre_rt_c.is_valid() and Int(pre_rt_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(ps_sd, ps_psp) = (
                                dm.arenas.types.get(pre_rt_c).kind
                            ):
                                if (
                                    ps_psp.is_empty()
                                    and dm.arenas.std_symbols.is_kind(
                                        unwrap_import_decl_fast(dm, ps_sd),
                                        StdSymbolKind.simd,
                                    )
                                ):
                                    is_bare_simd_rt = True
                        if is_bare_simd_rt:
                            var _sp_rt = diag.begin_spec_scope()
                            var rt_tok = (
                                solver.eval_ctx.begin_speculative_diags()
                            )
                            var rt_er = eval_comptime_ast_expr(
                                cursor.file_id,
                                cursor.ast_idx,
                                dd.sig.return_type,
                                cursor.scope,
                                dm,
                                diag,
                                solver.eval_ctx,
                                cf_ctx,
                                require_comptime=False,
                                is_unevaluated=True,
                            )
                            solver.eval_ctx.discard_speculative_diags(
                                rt_tok, diag
                            )
                            solver.eval_ctx.end_speculative_diags(
                                rt_tok, diag, commit=False
                            )
                            diag.end_spec_scope_rollback(_sp_rt)
                            if rt_er.kind != EvalOutcomeKind.error_poisoned:
                                if case .type_val(new_rt_tv) = rt_er.value:
                                    if (
                                        new_rt_tv.is_valid()
                                        and not dm.arenas.types.is_error_type(
                                            new_rt_tv
                                        )
                                        and new_rt_tv
                                        != dm.arenas.types.type_type()
                                    ):
                                        var new_pre_ft = dm.arenas.types.intern(
                                            TypeKind.fn_type(
                                                pre_ps,
                                                pre_aspan,
                                                new_rt_tv,
                                                pre_midx,
                                            )
                                        )
                                        var pre_sig = (
                                            dm.arenas.decls.get_signature(
                                                fn_decl
                                            ).copy()
                                        )
                                        _set_signature_preserving_resolvedness(
                                            dm,
                                            fn_decl,
                                            DeclSignature(
                                                fn_decl,
                                                new_pre_ft,
                                                pre_sig.param_decls,
                                                pre_sig.where_constraints,
                                                pre_sig.conformances,
                                                pre_sig.members_scope,
                                                pre_sig.is_public,
                                                pre_sig.type_convention,
                                                pre_sig.linear_error_msg_sym,
                                                pre_sig.allow_legacy_any_origin_fields,
                                            ),
                                        )
                                elif case .singleton_val(
                                    new_rt_tv2
                                ) = rt_er.value:
                                    if (
                                        new_rt_tv2.is_valid()
                                        and not dm.arenas.types.is_error_type(
                                            new_rt_tv2
                                        )
                                        and new_rt_tv2
                                        != dm.arenas.types.type_type()
                                    ):
                                        var new_pre_ft2 = (
                                            dm.arenas.types.intern(
                                                TypeKind.fn_type(
                                                    pre_ps,
                                                    pre_aspan,
                                                    new_rt_tv2,
                                                    pre_midx,
                                                )
                                            )
                                        )
                                        var pre_sig2 = (
                                            dm.arenas.decls.get_signature(
                                                fn_decl
                                            ).copy()
                                        )
                                        _set_signature_preserving_resolvedness(
                                            dm,
                                            fn_decl,
                                            DeclSignature(
                                                fn_decl,
                                                new_pre_ft2,
                                                pre_sig2.param_decls,
                                                pre_sig2.where_constraints,
                                                pre_sig2.conformances,
                                                pre_sig2.members_scope,
                                                pre_sig2.is_public,
                                                pre_sig2.type_convention,
                                                pre_sig2.linear_error_msg_sym,
                                                pre_sig2.allow_legacy_any_origin_fields,
                                            ),
                                        )
            check_decl_body(fn_decl, cursor, cf_ctx, solver, dm, diag)
            if dm.arenas.decls.has_signature(fn_decl):
                var ftid = dm.arenas.decls.get_signature(fn_decl).type_id
                if ftid.is_valid() and Int(ftid.raw) < Int(
                    dm.arenas.types.count()
                ):
                    var fkind = dm.arenas.types.get(ftid).kind
                    if case .fn_type(ps, aspan, rt, midx) = fkind:
                        var old_m = dm.arenas.types.fn_metadata(midx)
                        if (
                            old_m.is_thin != is_thin
                            or old_m.capture_origins != cap_origins
                        ):
                            var new_m = old_m
                            new_m.is_thin = is_thin
                            new_m.capture_origins = cap_origins
                            var new_midx = dm.arenas.types.intern_fn_metadata(
                                new_m
                            )
                            var new_ft = dm.arenas.types.intern(
                                TypeKind.fn_type(ps, aspan, rt, new_midx)
                            )
                            var old_sig = dm.arenas.decls.get_signature(
                                fn_decl
                            ).copy()
                            _set_signature_preserving_resolvedness(
                                dm,
                                fn_decl,
                                DeclSignature(
                                    fn_decl,
                                    new_ft,
                                    old_sig.param_decls,
                                    old_sig.where_constraints,
                                    old_sig.conformances,
                                    old_sig.members_scope,
                                    old_sig.is_public,
                                    old_sig.type_convention,
                                    old_sig.linear_error_msg_sym,
                                    old_sig.allow_legacy_any_origin_fields,
                                ),
                            )
        return InferControlFlow.normal
    return InferControlFlow.normal


@inline(.never)
def _ct_if_arm_is_none_false(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    stmt_span: FileSpan,
    cls_ct: List[AstCondClause],
) -> Bool:
    var ct_none_false = False
    if (
        len(cls_ct) == 1
        and not cls_ct[0].is_pattern
        and cls_ct[0].expr.is_valid()
    ):
        var ce_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
            cls_ct[0].expr
        )
        if ce_u.is_valid():
            if case .decl_ref(csym_n, _) = (
                dm.files.asts[Int(cursor.ast_idx)].get_expr(ce_u).kind
            ):
                if case .some(lcv_n) = (cursor.local_sym_cvalues.find(csym_n)):
                    if is_std_none_or_none_struct_type(dm, lcv_n.type_id):
                        ct_none_false = True
                    elif case .some(.none_val()) = lcv_n.pval:
                        ct_none_false = True
                if not ct_none_false:
                    var nhits = dm.arenas.scopes.lookup_lexical(
                        cursor.scope, csym_n
                    )
                    if len(nhits) > 0:
                        var nd_ct = _unwrap_import_decl_for_param_inf(
                            dm,
                            diag,
                            solver,
                            nhits[0],
                            stmt_span,
                        )
                        if dm.arenas.decls.is_valid_id(nd_ct):
                            if dm.arenas.decls.has_body(nd_ct):
                                if case .some(.none_val()) = (
                                    dm.arenas.decls.get_body(
                                        nd_ct
                                    ).comptime_value
                                ):
                                    ct_none_false = True
                            if (
                                not ct_none_false
                                and dm.arenas.decls.has_signature(nd_ct)
                            ):
                                if is_std_none_or_none_struct_type(
                                    dm,
                                    dm.arenas.decls.get_signature(
                                        nd_ct
                                    ).type_id,
                                ):
                                    ct_none_false = True
                            if not ct_none_false:
                                if case .some(nref) = (
                                    dm.decl_ast_ref.find(nd_ct)
                                ):
                                    if dm.files.has_file(nref[0]):
                                        var nai = dm.files.entries[
                                            Int(nref[0].raw)
                                        ].ast_idx
                                        if nai != 0xFFFF_FFFF and Int(
                                            nai
                                        ) < len(dm.files.asts):
                                            if case .comptime_decl(ncd_i) = (
                                                dm.files.asts[Int(nai)]
                                                .get_stmt(nref[1])
                                                .kind
                                            ):
                                                var ncd = dm.files.asts[
                                                    Int(nai)
                                                ].get_comptime_decl(ncd_i)
                                                if ncd.init_expr.is_valid():
                                                    var nie_u = dm.files.asts[
                                                        Int(nai)
                                                    ].unwrap_parens(
                                                        ncd.init_expr
                                                    )
                                                    if nie_u.is_valid():
                                                        if case .none_lit() = (
                                                            dm.files.asts[
                                                                Int(nai)
                                                            ]
                                                            .get_expr(nie_u)
                                                            .kind
                                                        ):
                                                            ct_none_false = True
    return ct_none_false


@inline(.never)
def _check_comptime_if_arm_body(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
    stmt_span: FileSpan,
    arms: List[AstIfArm],
    arm_scopes: List[ScopeId],
    cls_ct: List[AstCondClause],
    ai: Int,
):
    var bview = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(arms[ai].body)
    var bs = List[StmtId](capacity=len(bview))
    for bi in range(len(bview)):
        bs.append(bview[bi])
    var ascp = arm_scopes[ai] if ai < len(arm_scopes) else cursor.scope
    var saved_scope_ct = cursor.scope
    var saved_cvals_ct = cursor.local_cvalues.copy()
    var saved_syms_ct = cursor.local_sym_decls.copy()
    var saved_sym_cvals_ct = cursor.local_sym_cvalues.copy()
    cursor.scope = ascp
    var g = solver.eval_ctx.push_assumption_scope()
    var arm_pat_frame_depth = solver.eval_ctx.push_frame()
    for ci in range(len(cls_ct)):
        if cls_ct[ci].expr.is_valid():
            if cls_ct[ci].is_pattern and cls_ct[ci].pattern.is_valid():
                var cond_cv_ct = check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    cls_ct[ci].expr,
                    ExprDest.unguided(ExprContext.pattern_scrutinee),
                )
                _bind_pattern_vars_from_scrutinee(
                    cursor,
                    solver,
                    dm,
                    diag,
                    cls_ct[ci].pattern,
                    cond_cv_ct,
                    ascp,
                    sid,
                    is_comptime_pat=True,
                )
            elif ci == 0:
                _push_expr_cond_assumptions(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    cls_ct[ci].expr,
                    invert=False,
                )
                _push_lowered_where_cond_assumptions(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    cls_ct[ci].expr,
                    stmt_span,
                    invert=False,
                )
    var pat_frame_depth = -1
    if case .some(arm_binds) = (
        cf_ctx.exec.comptime_if_arm_pat_binds.find(
            (phase4_stmt_key(cursor.file_id, sid), ai)
        )
    ):
        pat_frame_depth = solver.eval_ctx.push_frame()
        for pbi in range(len(arm_binds)):
            var pb_sym = arm_binds[pbi][0]
            var pb_pv = arm_binds[pbi][1]
            var pb_is_concrete = True
            match pb_pv:
                case (
                    .symbolic_param_expr(_) | .error_pval(_) | .ellipsis_val()
                ):
                    pb_is_concrete = False
                case _:
                    pass
            if not pb_is_concrete:
                continue
            solver.eval_ctx.bind_local(pb_sym, pb_pv)
            var pb_tid = TypeId.INVALID
            if case .some(existing_cv) = (
                cursor.local_sym_cvalues.find(pb_sym)
            ):
                if (
                    existing_cv.type_id.is_valid()
                    and not dm.arenas.types.is_error_type(existing_cv.type_id)
                    and existing_cv.type_id != dm.arenas.types.type_type()
                ):
                    pb_tid = existing_cv.type_id
            if not pb_tid.is_valid():
                pb_tid = _pvalue_type_id(pb_pv, solver, dm, diag, stmt_span)
            if pb_tid.is_valid():
                var pb_cv = CValue(
                    pb_tid,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](pb_pv),
                )
                cursor.local_sym_cvalues[pb_sym] = pb_cv.copy()
                if case .some(pb_vd) = (cursor.local_sym_decls.find(pb_sym)):
                    cursor.local_cvalues[pb_vd] = pb_cv.copy()
    _ = check_block(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        bs,
        ascp,
        is_comptime_block=True,
    )
    if pat_frame_depth >= 0:
        solver.eval_ctx.pop_frame(pat_frame_depth)
    solver.eval_ctx.pop_frame(arm_pat_frame_depth)
    solver.eval_ctx.pop_assumption_scope(g)
    cursor.scope = saved_scope_ct
    cursor.local_cvalues = saved_cvals_ct^
    cursor.local_sym_decls = saved_syms_ct^
    cursor.local_sym_cvalues = saved_sym_cvals_ct^


@inline(.never)
def _check_comptime_if_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
    stmt_span: FileSpan,
    arms_span: SliceSpan,
    else_span: SliceSpan,
    arms: List[AstIfArm],
    arm_scopes: List[ScopeId],
) -> InferControlFlow:
    var ct_tok = solver.eval_ctx.begin_speculative_diags()
    _ = eval_comptime_if(
        cursor.file_id,
        cursor.ast_idx,
        sid,
        arms_span,
        else_span,
        cursor.scope,
        arm_scopes,
        dm,
        diag,
        solver.eval_ctx,
        cf_ctx,
        in_fn_body=True,
        promote_to_parent=False,
        interpret_runtime=False,
        require_comptime=True,
    )
    solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
    solver.eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
    # Check ONLY live/taken arms (or symbolic arms with refined assumptions)
    var pruned_arms = Set[Int]()
    if case .some(plist) = cf_ctx.summary.pruned_stmt_arms.find(
        phase4_stmt_key(cursor.file_id, sid)
    ):
        for pi in range(len(plist)):
            pruned_arms.add(plist[pi])
    for ai in range(len(arms)):
        if ai in pruned_arms:
            continue
        var cview_ct = dm.files.asts[Int(cursor.ast_idx)].view_cond_clauses(
            arms[ai].clauses
        )
        var cls_ct = List[AstCondClause](capacity=len(cview_ct))
        for ci in range(len(cview_ct)):
            cls_ct.append(cview_ct[ci])
        if _ct_if_arm_is_none_false(
            cursor, solver, dm, diag, stmt_span, cls_ct
        ):
            pruned_arms.add(ai)
            continue
        _check_comptime_if_arm_body(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            sid,
            stmt_span,
            arms,
            arm_scopes,
            cls_ct,
            ai,
        )
    var eview = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(else_span)
    if len(eview) > 0:
        if not (len(arms) in pruned_arms):
            var es = List[StmtId](capacity=len(eview))
            for ei in range(len(eview)):
                es.append(eview[ei])
            var escp = (
                arm_scopes[len(arms)] if len(arms)
                < len(arm_scopes) else cursor.scope
            )
            var eg_ct = solver.eval_ctx.push_assumption_scope()
            for pai in range(len(arms)):
                var p_cv = dm.files.asts[Int(cursor.ast_idx)].view_cond_clauses(
                    arms[pai].clauses
                )
                if len(p_cv) == 1:
                    var p_pat = p_cv[0].pattern
                    var p_expr = p_cv[0].expr
                    if not p_pat.is_valid() and p_expr.is_valid():
                        _push_expr_cond_assumptions(
                            cursor,
                            cf_ctx,
                            solver,
                            dm,
                            diag,
                            p_expr,
                            invert=True,
                        )
                        _push_lowered_where_cond_assumptions(
                            cursor,
                            cf_ctx,
                            solver,
                            dm,
                            diag,
                            p_expr,
                            stmt_span,
                            invert=True,
                        )
            _ = check_block(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                es,
                escp,
                is_comptime_block=True,
            )
            solver.eval_ctx.pop_assumption_scope(eg_ct)
    return InferControlFlow.normal


@inline(.never)
def _check_runtime_if_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
    else_span: SliceSpan,
    arms: List[AstIfArm],
    arm_scopes: List[ScopeId],
) -> InferControlFlow:
    for ai in range(len(arms)):
        var ascp = arm_scopes[ai] if ai < len(arm_scopes) else cursor.scope
        var cview = dm.files.asts[Int(cursor.ast_idx)].view_cond_clauses(
            arms[ai].clauses
        )
        var cls = List[AstCondClause](capacity=len(cview))
        for ci in range(len(cview)):
            cls.append(cview[ci])
        var bview = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(
            arms[ai].body
        )
        var bs = List[StmtId](capacity=len(bview))
        for bi in range(len(bview)):
            bs.append(bview[bi])
        var saved_scope = cursor.scope
        var saved_cvals = cursor.local_cvalues.copy()
        var saved_syms = cursor.local_sym_decls.copy()
        var saved_sym_cvals = cursor.local_sym_cvalues.copy()
        cursor.scope = ascp
        _check_cond_clauses_and_bind_patterns(
            cls, ascp, sid, cursor, cf_ctx, solver, dm, diag
        )
        _ = check_block(cursor, cf_ctx, solver, dm, diag, bs, ascp)
        cursor.scope = saved_scope
        cursor.local_cvalues = saved_cvals^
        cursor.local_sym_decls = saved_syms^
        cursor.local_sym_cvalues = saved_sym_cvals^
    var eview = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(else_span)
    if len(eview) > 0:
        var es = List[StmtId](capacity=len(eview))
        for ei in range(len(eview)):
            es.append(eview[ei])
        var escp = (
            arm_scopes[len(arms)] if len(arms)
            < len(arm_scopes) else cursor.scope
        )
        _ = check_block(cursor, cf_ctx, solver, dm, diag, es, escp)
    return InferControlFlow.normal


@inline(.never)
def _check_if_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var snode = ast.get_stmt(sid)
    if case .if_stmt(arms_span, else_span, is_ct) = snode.kind:
        var arm_scopes = (
            dm.stmt_scope_map.find((cursor.file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var av = ast.view_if_arms(arms_span)
        var arms = List[AstIfArm](capacity=len(av))
        for ai in range(len(av)):
            arms.append(av[ai])
        if is_ct:
            return _check_comptime_if_stmt(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                sid,
                snode.span,
                arms_span,
                else_span,
                arms,
                arm_scopes,
            )
        return _check_runtime_if_stmt(
            cursor, cf_ctx, solver, dm, diag, sid, else_span, arms, arm_scopes
        )
    return InferControlFlow.normal


@inline(.never)
def _check_guard_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var snode = ast.get_stmt(sid)
    if case .guard_stmt(clauses_span, else_span, is_ct) = snode.kind:
        var g_scopes = (
            dm.stmt_scope_map.find((cursor.file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var cview = ast.view_cond_clauses(clauses_span)
        var cls = List[AstCondClause](capacity=len(cview))
        for ci in range(len(cview)):
            cls.append(cview[ci])
        if is_ct:
            if cursor.enclosing_type_decl.is_valid():
                for ci_ug in range(len(cls)):
                    if cls[ci_ug].expr.is_valid():
                        var ug_refs = find_bare_decl_refs_in_expr(
                            dm.files.asts[Int(cursor.ast_idx)],
                            cls[ci_ug].expr,
                        )
                        for ugi in range(len(ug_refs)):
                            var ugsym = ug_refs[ugi][0]
                            var ugsp = ug_refs[ugi][1]
                            if (
                                ugsym in cursor.local_sym_cvalues
                                or ugsym in cursor.local_sym_decls
                            ):
                                continue
                            var ughits = dm.arenas.scopes.lookup_lexical(
                                cursor.scope, ugsym
                            )
                            if len(ughits) > 0:
                                var ugtd = _unwrap_import_decl_for_param_inf(
                                    dm, diag, solver, ughits[0], ugsp
                                )
                                var unq_hdr_g = (
                                    cursor.enclosing_type_decl if dm.arenas.decls.is_valid_id(
                                        cursor.enclosing_type_decl
                                    )
                                    and dm.arenas.decls.get_entry(
                                        cursor.enclosing_type_decl
                                    ).kind
                                    == DeclKind.extension_decl else cursor.enclosing_decl
                                )
                                if dm.arenas.decls.is_valid_id(
                                    ugtd
                                ) and is_unqualified_enclosing_struct_param(
                                    dm.arenas, ugtd, unq_hdr_g
                                ):
                                    _ = emit_unqualified_struct_param_diag(
                                        dm.arenas, diag, ugtd, ugsp
                                    )
                                    return InferControlFlow.normal
            var ct_tok = solver.eval_ctx.begin_speculative_diags()
            var escp = g_scopes[0] if len(g_scopes) > 0 else cursor.scope
            _ = eval_comptime_guard(
                cursor.file_id,
                cursor.ast_idx,
                sid,
                clauses_span,
                else_span,
                cursor.scope,
                escp,
                dm,
                diag,
                solver.eval_ctx,
                cf_ctx,
                in_fn_body=True,
                interpret_runtime=False,
            )
            solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
            solver.eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
            var g_verdict = cf_ctx.summary.comptime_guard_verdicts.find(
                phase4_stmt_key(cursor.file_id, sid)
            ).or_else(TriBool.unknown)
            if g_verdict == TriBool.no:
                var eview_ct = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(
                    else_span
                )
                if len(eview_ct) > 0:
                    var es_ct = List[StmtId](capacity=len(eview_ct))
                    for ei in range(len(eview_ct)):
                        es_ct.append(eview_ct[ei])
                    _ = check_block(
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        es_ct,
                        escp,
                        is_comptime_block=True,
                    )
                return InferControlFlow.comptime_pruned
            var has_pat_clause_ct = False
            for ci_g in range(len(cls)):
                if cls[ci_g].pattern.is_valid():
                    has_pat_clause_ct = True
                    break
            if has_pat_clause_ct:
                _check_cond_clauses_and_bind_patterns(
                    cls,
                    cursor.scope,
                    sid,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                )
            return InferControlFlow.normal
        _check_cond_clauses_and_bind_patterns(
            cls, cursor.scope, sid, cursor, cf_ctx, solver, dm, diag
        )
        var eview = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(else_span)
        if len(eview) > 0:
            var es = List[StmtId](capacity=len(eview))
            for ei in range(len(eview)):
                es.append(eview[ei])
            var escp = g_scopes[0] if len(g_scopes) > 0 else cursor.scope
            _ = check_block(cursor, cf_ctx, solver, dm, diag, es, escp)
        return InferControlFlow.normal
    return InferControlFlow.normal


@inline(.never)
def _check_match_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var snode = ast.get_stmt(sid)
    if case .match_stmt(subj_e, cases_span, is_ct) = snode.kind:
        var case_scopes = (
            dm.stmt_scope_map.find((cursor.file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        if is_ct:
            if cursor.enclosing_type_decl.is_valid() and subj_e.is_valid():
                var um_refs = find_bare_decl_refs_in_expr(
                    dm.files.asts[Int(cursor.ast_idx)], subj_e
                )
                for umi in range(len(um_refs)):
                    var umsym = um_refs[umi][0]
                    var umsp = um_refs[umi][1]
                    if (
                        umsym in cursor.local_sym_cvalues
                        or umsym in cursor.local_sym_decls
                    ):
                        continue
                    var umhits = dm.arenas.scopes.lookup_lexical(
                        cursor.scope, umsym
                    )
                    if len(umhits) > 0:
                        var umtd = _unwrap_import_decl_for_param_inf(
                            dm, diag, solver, umhits[0], umsp
                        )
                        var unq_hdr_m = (
                            cursor.enclosing_type_decl if dm.arenas.decls.is_valid_id(
                                cursor.enclosing_type_decl
                            )
                            and dm.arenas.decls.get_entry(
                                cursor.enclosing_type_decl
                            ).kind
                            == DeclKind.extension_decl else cursor.enclosing_decl
                        )
                        if dm.arenas.decls.is_valid_id(
                            umtd
                        ) and is_unqualified_enclosing_struct_param(
                            dm.arenas, umtd, unq_hdr_m
                        ):
                            _ = emit_unqualified_struct_param_diag(
                                dm.arenas, diag, umtd, umsp
                            )
                            return InferControlFlow.normal
            var ct_tok = solver.eval_ctx.begin_speculative_diags()
            _ = eval_comptime_match(
                cursor.file_id,
                cursor.ast_idx,
                sid,
                subj_e,
                cases_span,
                cursor.scope,
                case_scopes,
                dm,
                diag,
                solver.eval_ctx,
                cf_ctx,
                in_fn_body=True,
                promote_to_parent=False,
                interpret_runtime=False,
                require_comptime=True,
            )
            solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
            solver.eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
            return InferControlFlow.normal
        var subj_cv = check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            subj_e,
            ExprDest.unguided(ExprContext.pattern_scrutinee),
        )
        var mcview = dm.files.asts[Int(cursor.ast_idx)].view_match_cases(
            cases_span
        )
        var cases = List[AstMatchCase](capacity=len(mcview))
        for ci in range(len(mcview)):
            cases.append(mcview[ci])
        var subj_is_rv = subj_cv.category == ValueCategory.rvalue
        if subj_e.is_valid():
            var subj_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                subj_e
            )
            if subj_u.is_valid():
                if case .unary_op(uop_m, _) = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(subj_u).kind
                ):
                    if uop_m == AstUnaryOp.transfer_caret:
                        subj_is_rv = True
        for ci in range(len(cases)):
            var cscp = (
                case_scopes[ci] if ci < len(case_scopes) else cursor.scope
            )
            var saved_scope = cursor.scope
            var saved_cvals = cursor.local_cvalues.copy()
            var saved_syms = cursor.local_sym_decls.copy()
            var saved_sym_cvals = cursor.local_sym_cvalues.copy()
            cursor.scope = cscp
            if cases[ci].pattern.is_valid():
                _check_mixed_ref_var_tuple_copyability(
                    cursor.ast_idx,
                    cases[ci].pattern,
                    subj_cv.type_id,
                    subj_is_rv,
                    cases[ci].guard_expr.is_valid(),
                    UInt8(0),
                    solver,
                    dm,
                    diag,
                    cases[ci].span,
                )
                _bind_pattern_vars_from_scrutinee(
                    cursor,
                    solver,
                    dm,
                    diag,
                    cases[ci].pattern,
                    subj_cv,
                    cscp,
                    sid,
                )
            if cases[ci].guard_expr.is_valid():
                _ = check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    cases[ci].guard_expr,
                    ExprDest.unguided(ExprContext.bool_condition),
                )
            var bview = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(
                cases[ci].body
            )
            var bs = List[StmtId](capacity=len(bview))
            for bi in range(len(bview)):
                bs.append(bview[bi])
            _ = check_block(cursor, cf_ctx, solver, dm, diag, bs, cscp)
            cursor.scope = saved_scope
            cursor.local_cvalues = saved_cvals^
            cursor.local_sym_decls = saved_syms^
            cursor.local_sym_cvalues = saved_sym_cvals^
        return InferControlFlow.normal
    return InferControlFlow.normal


@inline(.never)
def _check_comptime_for_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
    stmt_span: FileSpan,
    tgt: ExprId,
    it_e: ExprId,
    bspan: SliceSpan,
    espan: SliceSpan,
    lscp: ScopeId,
    escp: ScopeId,
) -> InferControlFlow:
    if cursor.enclosing_type_decl.is_valid() and it_e.is_valid():
        var uf_refs = find_bare_decl_refs_in_expr(
            dm.files.asts[Int(cursor.ast_idx)], it_e
        )
        for ufi in range(len(uf_refs)):
            var ufsym = uf_refs[ufi][0]
            var ufsp = uf_refs[ufi][1]
            if (
                ufsym in cursor.local_sym_cvalues
                or ufsym in cursor.local_sym_decls
            ):
                continue
            var ufhits = dm.arenas.scopes.lookup_lexical(cursor.scope, ufsym)
            if len(ufhits) > 0:
                var uftd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, ufhits[0], ufsp
                )
                var unq_hdr_f = (
                    cursor.enclosing_type_decl if dm.arenas.decls.is_valid_id(
                        cursor.enclosing_type_decl
                    )
                    and dm.arenas.decls.get_entry(
                        cursor.enclosing_type_decl
                    ).kind
                    == DeclKind.extension_decl else cursor.enclosing_decl
                )
                if dm.arenas.decls.is_valid_id(
                    uftd
                ) and is_unqualified_enclosing_struct_param(
                    dm.arenas, uftd, unq_hdr_f
                ):
                    _ = emit_unqualified_struct_param_diag(
                        dm.arenas, diag, uftd, ufsp
                    )
                    return InferControlFlow.normal
    var ct_tok = solver.eval_ctx.begin_speculative_diags()
    _ = eval_comptime_for(
        cursor.file_id,
        cursor.ast_idx,
        sid,
        tgt,
        it_e,
        bspan,
        espan,
        cursor.scope,
        lscp,
        dm,
        diag,
        solver.eval_ctx,
        cf_ctx,
        in_fn_body=True,
        interpret_runtime=False,
        else_scope=escp,
    )
    solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
    solver.eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
    # Phase 3 type-checking for concrete non-empty `comptime for _ in range(...)` bodies
    var ct_trips = cf_ctx.summary.comptime_for_trip_counts.find(
        phase4_stmt_key(cursor.file_id, sid)
    ).or_else(0)
    if ct_trips == 0 and cursor.in_try_block:
        cursor.try_has_unchecked_comptime = True
    if ct_trips > 0 and it_e.is_valid():
        var is_range_ct = False
        var start_val: Int64 = 0
        var it_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(it_e)
        if it_u.is_valid():
            var rc_cal_c = ExprId.INVALID
            var rc_args_c = SliceSpan.EMPTY
            if case .call(rc_cal, rc_args) = (
                dm.files.asts[Int(cursor.ast_idx)].get_expr(it_u).kind
            ):
                rc_cal_c = rc_cal
                rc_args_c = rc_args
            if rc_cal_c.is_valid():
                var rcu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                    rc_cal_c
                )
                var rsym_c = UInt32(0)
                if rcu.is_valid():
                    if case .decl_ref(rsym, _) = (
                        dm.files.asts[Int(cursor.ast_idx)].get_expr(rcu).kind
                    ):
                        rsym_c = rsym
                if (
                    rsym_c != 0
                    and dm.arenas.interner.resolve_ref(rsym_c) == "range"
                    and rsym_c not in cursor.local_sym_cvalues
                    and rsym_c not in cursor.local_sym_decls
                ):
                    var rhits = dm.arenas.scopes.lookup_lexical(
                        cursor.scope, rsym_c
                    )
                    var is_std_range = False
                    if len(rhits) > 0:
                        var has_std_r = False
                        var has_non_std_r = False
                        for rhi in range(len(rhits)):
                            var rd = _unwrap_import_decl_for_param_inf(
                                dm,
                                diag,
                                solver,
                                rhits[rhi],
                                stmt_span,
                            )
                            if dm.arenas.decls.is_valid_id(rd):
                                if dm.is_std_package_decl(rd):
                                    has_std_r = True
                                else:
                                    has_non_std_r = True
                        is_std_range = has_std_r and not has_non_std_r
                    else:
                        var rphits = dm.lookup_prelude_symbol(diag, rsym_c)
                        if len(rphits) > 0:
                            for rhi in range(len(rphits)):
                                var rd = _unwrap_import_decl_for_param_inf(
                                    dm,
                                    diag,
                                    solver,
                                    rphits[rhi],
                                    stmt_span,
                                )
                                if dm.arenas.decls.is_valid_id(
                                    rd
                                ) and dm.is_std_package_decl(rd):
                                    is_std_range = True
                                    break
                        elif dm.pg.disable_prebuilt_packages:
                            is_std_range = True
                    if is_std_range:
                        is_range_ct = True
                        var st_arg = ExprId.INVALID
                        var r_av = dm.files.asts[
                            Int(cursor.ast_idx)
                        ].view_call_args(rc_args_c)
                        if len(r_av) >= 2:
                            st_arg = r_av[0].value
                        if st_arg.is_valid():
                            var st_tok = (
                                solver.eval_ctx.begin_speculative_diags()
                            )
                            var st_ev = eval_comptime_ast_expr(
                                cursor.file_id,
                                cursor.ast_idx,
                                st_arg,
                                cursor.scope,
                                dm,
                                diag,
                                solver.eval_ctx,
                                cf_ctx,
                                require_comptime=True,
                            )
                            solver.eval_ctx.discard_speculative_diags(
                                st_tok, diag
                            )
                            solver.eval_ctx.end_speculative_diags(
                                st_tok, diag, commit=False
                            )
                            if st_ev.kind != EvalOutcomeKind.error_poisoned:
                                if case .int_val(sv, _) = st_ev.value:
                                    start_val = sv
        if is_range_ct:
            var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
            if dm.arenas.std_symbols.numeric.int_tid.is_valid():
                int_tid = dm.arenas.std_symbols.numeric.int_tid
            else:
                var int_sym = dm.arenas.interner.intern(
                    StdSymbols.canonical_name(StdSymbolKind.int_type)
                )
                var int_hits = dm.lookup_prelude_symbol(diag, int_sym)
                for ihi in range(len(int_hits)):
                    var ihd = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, int_hits[ihi], stmt_span
                    )
                    if (
                        dm.arenas.decls.is_valid_id(ihd)
                        and dm.arenas.decls.get_entry(ihd).kind
                        == DeclKind.struct_decl
                    ):
                        int_tid = dm.arenas.types.intern(
                            TypeKind.struct_type(ihd, SliceSpan.EMPTY)
                        )
                        break
            var init_pv = PValue.int_val(start_val, int_tid)
            var elem_cv_ct = CValue(
                int_tid,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](init_pv),
            )
            var saved_scope_cf = cursor.scope
            var saved_cvals_cf = cursor.local_cvalues.copy()
            var saved_syms_cf = cursor.local_sym_decls.copy()
            var saved_sym_cvals_cf = cursor.local_sym_cvalues.copy()
            var fdepth_cf = solver.eval_ctx.push_frame()
            cursor.scope = lscp
            _bind_pattern_vars_from_scrutinee(
                cursor,
                solver,
                dm,
                diag,
                tgt,
                elem_cv_ct,
                lscp,
                sid,
                is_comptime_pat=True,
            )
            var t_syms_cf = List[Tuple[UInt32, FileSpan]]()
            _collect_ast_target_syms(
                dm.files.asts[Int(cursor.ast_idx)], tgt, t_syms_cf
            )
            for tsi in range(len(t_syms_cf)):
                if (
                    t_syms_cf[tsi][0] != 0
                    and t_syms_cf[tsi][0] != StringInterner.SYM_WILDCARD
                ):
                    solver.eval_ctx.bind_local(t_syms_cf[tsi][0], init_pv)
            var bv_ct = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(bspan)
            var bs_ct = List[StmtId](capacity=len(bv_ct))
            for bi in range(len(bv_ct)):
                bs_ct.append(bv_ct[bi])
            _ = check_block(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                bs_ct,
                lscp,
                is_comptime_block=True,
            )
            solver.eval_ctx.pop_frame(fdepth_cf)
            cursor.scope = saved_scope_cf
            cursor.local_cvalues = saved_cvals_cf^
            cursor.local_sym_decls = saved_syms_cf^
            cursor.local_sym_cvalues = saved_sym_cvals_cf^
    return InferControlFlow.normal


@inline(.never)
def _check_runtime_for_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
    stmt_span: FileSpan,
    tgt: ExprId,
    it_e: ExprId,
    bspan: SliceSpan,
    espan: SliceSpan,
    lscp: ScopeId,
    escp: ScopeId,
) -> InferControlFlow:
    var it_cv = check(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        it_e,
        ExprDest.unguided(ExprContext.value),
    )
    var elem_cv = _infer_for_loop_element_cvalue(
        cursor, cf_ctx, solver, dm, diag, it_cv, stmt_span
    )
    var saved_scope = cursor.scope
    var saved_cvals = cursor.local_cvalues.copy()
    var saved_syms = cursor.local_sym_decls.copy()
    var saved_sym_cvals = cursor.local_sym_cvalues.copy()
    cursor.scope = lscp
    _check_mixed_ref_var_tuple_copyability(
        cursor.ast_idx,
        tgt,
        elem_cv.type_id,
        elem_cv.category == ValueCategory.rvalue,
        False,
        UInt8(0),
        solver,
        dm,
        diag,
        stmt_span,
    )
    _bind_pattern_vars_from_scrutinee(
        cursor, solver, dm, diag, tgt, elem_cv, lscp, sid
    )
    var bv = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(bspan)
    var bs = List[StmtId](capacity=len(bv))
    for bi in range(len(bv)):
        bs.append(bv[bi])
    _ = check_block(cursor, cf_ctx, solver, dm, diag, bs, lscp)
    cursor.scope = saved_scope
    cursor.local_cvalues = saved_cvals^
    cursor.local_sym_decls = saved_syms^
    cursor.local_sym_cvalues = saved_sym_cvals^
    var ev = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(espan)
    if len(ev) > 0:
        var es = List[StmtId](capacity=len(ev))
        for ei in range(len(ev)):
            es.append(ev[ei])
        _ = check_block(cursor, cf_ctx, solver, dm, diag, es, escp)
    return InferControlFlow.normal


@inline(.never)
def _check_for_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    var snode = dm.files.asts[Int(cursor.ast_idx)].get_stmt(sid)
    if case .for_stmt(tgt, it_e, bspan, espan, is_ct) = snode.kind:
        var f_scopes = (
            dm.stmt_scope_map.find((cursor.file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var lscp = f_scopes[0] if len(f_scopes) > 0 else cursor.scope
        var escp = f_scopes[1] if len(f_scopes) > 1 else cursor.scope
        if is_ct:
            return _check_comptime_for_stmt(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                sid,
                snode.span,
                tgt,
                it_e,
                bspan,
                espan,
                lscp,
                escp,
            )
        return _check_runtime_for_stmt(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            sid,
            snode.span,
            tgt,
            it_e,
            bspan,
            espan,
            lscp,
            escp,
        )
    return InferControlFlow.normal


@inline(.never)
def _check_while_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var snode = ast.get_stmt(sid)
    if case .while_stmt(clauses_span, body_span, else_span) = snode.kind:
        var w_scopes = (
            dm.stmt_scope_map.find((cursor.file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var lscp = w_scopes[0] if len(w_scopes) > 0 else cursor.scope
        var escp = w_scopes[1] if len(w_scopes) > 1 else cursor.scope
        var cview = ast.view_cond_clauses(clauses_span)
        var c_list = List[AstCondClause](capacity=len(cview))
        for ci in range(len(cview)):
            c_list.append(cview[ci])
        for ci in range(len(c_list)):
            if c_list[ci].expr.is_valid():
                var ccv = check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    c_list[ci].expr,
                    ExprDest.unguided(
                        ExprContext.pattern_scrutinee if c_list[
                            ci
                        ].is_pattern else ExprContext.bool_condition
                    ),
                )
                if c_list[ci].is_pattern and c_list[ci].pattern.is_valid():
                    _bind_pattern_vars_from_scrutinee(
                        cursor,
                        solver,
                        dm,
                        diag,
                        c_list[ci].pattern,
                        ccv,
                        lscp,
                        sid,
                    )
        var bv = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(body_span)
        var bs = List[StmtId](capacity=len(bv))
        for bi in range(len(bv)):
            bs.append(bv[bi])
        _ = check_block(cursor, cf_ctx, solver, dm, diag, bs, lscp)
        var ev = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(else_span)
        if len(ev) > 0:
            var es = List[StmtId](capacity=len(ev))
            for ei in range(len(ev)):
                es.append(ev[ei])
            _ = check_block(cursor, cf_ctx, solver, dm, diag, es, escp)
        return InferControlFlow.normal
    return InferControlFlow.normal


@inline(.never)
def _check_try_no_except(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    bs: List[StmtId],
    tscp: ScopeId,
    t_scopes: List[ScopeId],
    else_span: SliceSpan,
    finally_span: SliceSpan,
    saved_in_try: Bool,
    var saved_try_raise_set: TryRaiseSet,
) -> InferControlFlow:
    # `#7819`: `try ... finally:` with NO `except` clauses preserves
    # every distinct raised error type individually into enclosing
    # `try` or enclosing `raises E` (never unifying to `Error` and
    # never emitting synthetic `Error` if the body cannot raise).
    if saved_in_try:
        cursor.in_try_block = True
        cursor.try_raise_set = TryRaiseSet()
        _ = check_block(cursor, cf_ctx, solver, dm, diag, bs, tscp)
        var inner_raises = cursor.try_raise_set.copy()
        cursor.in_try_block = saved_in_try
        cursor.try_raise_set = saved_try_raise_set^
        for iri in range(len(inner_raises.entries)):
            var ire = inner_raises.entries[iri].copy()
            cursor.try_raise_set.add_raw(ire.type_id, ire.span, ire.expr_id)
    else:
        _ = check_block(cursor, cf_ctx, solver, dm, diag, bs, tscp)
    var ev0 = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(else_span)
    if len(ev0) > 0:
        var es0 = List[StmtId](capacity=len(ev0))
        for ei in range(len(ev0)):
            es0.append(ev0[ei])
        var escp0 = t_scopes[1] if 1 < len(t_scopes) else cursor.scope
        _ = check_block(cursor, cf_ctx, solver, dm, diag, es0, escp0)
    var fv0 = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(finally_span)
    if len(fv0) > 0:
        var fs0 = List[StmtId](capacity=len(fv0))
        for fi in range(len(fv0)):
            fs0.append(fv0[fi])
        var fscp0 = (
            t_scopes[len(t_scopes) - 1] if len(t_scopes) > 1 else cursor.scope
        )
        _ = check_block(cursor, cf_ctx, solver, dm, diag, fs0, fscp0)
    return InferControlFlow.normal


@inline(.never)
def _check_try_single_except_clause(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
    exs: List[AstExceptClause],
    t_scopes: List[ScopeId],
    xi: Int,
    default_err_t: TypeId,
    try_had_poison: Bool,
    try_had_unchecked_ct: Bool,
    mut pending: List[RaisedErrorEntry],
    mut h_is_typed: List[Bool],
    mut h_matched_types: List[List[TypeId]],
    mut h_bound_types: List[TypeId],
    mut h_reachable: List[Bool],
    mut emitted_unify_err: Bool,
):
    var ex_c = exs[xi]
    var xscp = t_scopes[1 + xi] if (1 + xi) < len(t_scopes) else cursor.scope
    var saved_scope = cursor.scope
    var saved_cvals = cursor.local_cvalues.copy()
    var saved_syms = cursor.local_sym_decls.copy()
    var saved_sym_cvals = cursor.local_sym_cvalues.copy()
    var saved_in_exc = cursor.in_except_block
    var saved_act_exc = cursor.active_except_error_type
    cursor.scope = xscp

    var is_typed_ex: Bool
    var has_bind_ex: Bool
    var exc_tid = TypeId.INVALID
    var exc_t_is_err = False
    match ex_c.kind:
        case .catch_all_bare:
            is_typed_ex = False
            has_bind_ex = False
        case .catch_all_bind:
            is_typed_ex = False
            has_bind_ex = ex_c.target_expr.is_valid()
        case .typed:
            is_typed_ex = True
            has_bind_ex = ex_c.target_expr.is_valid()
            if ex_c.type_expr.is_valid():
                exc_tid = _eval_type_expr(
                    make_infer_hooks(),
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    ex_c.type_expr,
                    saved_scope,
                )
                if dm.arenas.types.is_error_type(exc_tid):
                    exc_t_is_err = True
        case .legacy_ident:
            var leg_tid = _resolve_legacy_except_type(
                ex_c.target_expr,
                saved_scope,
                cursor,
                solver,
                dm,
                diag,
                ex_c.span,
            )
            if leg_tid.is_valid():
                is_typed_ex = True
                has_bind_ex = False
                exc_tid = leg_tid
                # Remove speculative var_decl from `xscp` so the
                # error type name resolves normally in the handler body.
                var lu_ex = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                    ex_c.target_expr
                )
                if lu_ex.is_valid():
                    if case .decl_ref(esym_u, _) = (
                        dm.files.asts[Int(cursor.ast_idx)].get_expr(lu_ex).kind
                    ):
                        var spec_vd = _find_var_decl_in_scope(
                            dm, xscp, esym_u, cursor.file_id, sid
                        )
                        if dm.arenas.decls.is_valid_id(spec_vd):
                            dm.arenas.scopes.unbind_decl(xscp, esym_u, spec_vd)
            else:
                is_typed_ex = False
                has_bind_ex = ex_c.target_expr.is_valid()

    var matched = List[RaisedErrorEntry]()
    var bound_tid: TypeId
    if is_typed_ex:
        if exc_tid.is_valid() and not exc_t_is_err:
            var next_pending = List[RaisedErrorEntry]()
            for pi in range(len(pending)):
                if _try_error_matches_target(
                    pending[pi].type_id,
                    exc_tid,
                    solver,
                    dm,
                    diag,
                    ex_c.span,
                ):
                    matched.append(pending[pi].copy())
                else:
                    next_pending.append(pending[pi].copy())
            pending = next_pending^
            bound_tid = exc_tid
        else:
            bound_tid = exc_tid
    else:
        matched = pending.copy()
        pending = List[RaisedErrorEntry]()
        if len(matched) == 0:
            bound_tid = default_err_t
        elif len(matched) == 1:
            bound_tid = matched[0].type_id
        else:
            var common_found = TypeId.INVALID
            for ci_t in range(len(matched)):
                var cand_t = matched[ci_t].type_id
                var all_to_cand = True
                for cj_t in range(len(matched)):
                    if not _try_error_matches_target(
                        matched[cj_t].type_id,
                        cand_t,
                        solver,
                        dm,
                        diag,
                        ex_c.span,
                    ):
                        all_to_cand = False
                        break
                if all_to_cand:
                    common_found = cand_t
                    break
            if common_found.is_valid():
                bound_tid = common_found
            else:
                var all_to_err = True
                for cj_t in range(len(matched)):
                    if not _try_error_matches_target(
                        matched[cj_t].type_id,
                        default_err_t,
                        solver,
                        dm,
                        diag,
                        ex_c.span,
                    ):
                        all_to_err = False
                        break
                if all_to_err:
                    bound_tid = default_err_t
                else:
                    _ = diag.emit(
                        "E-TRY-ERROR-UNIFY",
                        ex_c.span,
                        "cannot find a unified error type",
                    )
                    emitted_unify_err = True
                    bound_tid = default_err_t

    var is_reach = len(matched) > 0
    if (
        not is_reach
        and not try_had_poison
        and not try_had_unchecked_ct
        and not exc_t_is_err
        and (is_typed_ex or len(exs) > 1)
    ):
        _ = diag.emit(
            "W-UNREACHABLE-EXCEPT",
            ex_c.span,
            "unreachable 'except' clause",
            DiagnosticSeverity.warning,
        )

    h_is_typed.append(is_typed_ex)
    var m_tids = List[TypeId](capacity=len(matched))
    for mi in range(len(matched)):
        m_tids.append(matched[mi].type_id)
    h_matched_types.append(m_tids^)
    h_bound_types.append(bound_tid)
    h_reachable.append(is_reach or try_had_unchecked_ct or len(exs) == 1)

    if has_bind_ex and ex_c.target_expr.is_valid():
        var err_cv = CValue(
            bound_tid,
            OriginId.INVALID,
            ValueCategory.lvalue,
            False,
            None,
        )
        _bind_pattern_vars_from_scrutinee(
            cursor,
            solver,
            dm,
            diag,
            ex_c.target_expr,
            err_cv,
            xscp,
            sid,
        )

    cursor.in_except_block = True
    cursor.active_except_error_type = bound_tid
    var xbv = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(ex_c.body)
    var xbs = List[StmtId](capacity=len(xbv))
    for bi in range(len(xbv)):
        xbs.append(xbv[bi])
    _ = check_block(cursor, cf_ctx, solver, dm, diag, xbs, xscp)
    cursor.in_except_block = saved_in_exc
    cursor.active_except_error_type = saved_act_exc
    cursor.scope = saved_scope
    cursor.local_cvalues = saved_cvals^
    cursor.local_sym_decls = saved_syms^
    cursor.local_sym_cvalues = saved_sym_cvals^


@inline(.never)
def _check_try_unhandled_and_tail(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
    stmt_span: FileSpan,
    default_err_t: TypeId,
    exs: List[AstExceptClause],
    t_scopes: List[ScopeId],
    else_span: SliceSpan,
    finally_span: SliceSpan,
    try_had_poison: Bool,
    pending: List[RaisedErrorEntry],
    var h_is_typed: List[Bool],
    var h_matched_types: List[List[TypeId]],
    var h_bound_types: List[TypeId],
    var h_reachable: List[Bool],
    emitted_unify_err: Bool,
) -> InferControlFlow:
    var unhandled_tids = List[TypeId](capacity=len(pending))
    for ui in range(len(pending)):
        unhandled_tids.append(pending[ui].type_id)
    if len(pending) > 0 and not try_had_poison:
        if cursor.in_try_block:
            # Propagate escaping unhandled error types to enclosing `try`
            for ui in range(len(pending)):
                cursor.try_raise_set.add_canonical(
                    pending[ui].type_id,
                    pending[ui].span,
                    pending[ui].expr_id,
                    dm.arenas.types,
                )
        elif cursor.fn_raises:
            var fn_err_t = (
                cursor.expected_error_type if cursor.expected_error_type.is_valid() else default_err_t
            )
            var bad_esc = List[TypeId]()
            for ui in range(len(pending)):
                if not _try_error_matches_target(
                    pending[ui].type_id,
                    fn_err_t,
                    solver,
                    dm,
                    diag,
                    pending[ui]
                    .span if pending[ui]
                    .span.file.is_valid() else stmt_span,
                ):
                    bad_esc.append(pending[ui].type_id)
            if len(bad_esc) > 0:
                var msg_u = String(
                    "unhandled error types in try body incompatible"
                    " with enclosing 'raises "
                )
                msg_u += _diag_type_name(dm, fn_err_t) + "': "
                for ui in range(len(bad_esc)):
                    if ui > 0:
                        msg_u += ", "
                    msg_u += "'" + _diag_type_name(dm, bad_esc[ui]) + "'"
                _ = diag.emit("E-UNHANDLED-RAISES", stmt_span, msg_u)
        else:
            var msg_u = String("unhandled error types in try body: ")
            for ui in range(len(pending)):
                if ui > 0:
                    msg_u += ", "
                msg_u += "'" + _diag_type_name(dm, pending[ui].type_id) + "'"
            _ = diag.emit("E-UNHANDLED-RAISES", stmt_span, msg_u)

    if cursor.file_id.is_valid() and not cursor.in_uvalue_probe:
        var tkey = p3_stmt_key(cursor.file_id, sid)
        cursor.typed_info.resolved_try_info[tkey] = ResolvedTryInfo(
            tkey,
            h_is_typed^,
            h_matched_types^,
            h_bound_types^,
            h_reachable^,
            unhandled_tids^,
            emitted_unify_err,
        )

    var ev = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(else_span)
    if len(ev) > 0:
        var es = List[StmtId](capacity=len(ev))
        for ei in range(len(ev)):
            es.append(ev[ei])
        var escp = (
            t_scopes[1 + len(exs)] if (1 + len(exs))
            < len(t_scopes) else cursor.scope
        )
        _ = check_block(cursor, cf_ctx, solver, dm, diag, es, escp)
    var fv = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(finally_span)
    if len(fv) > 0:
        var fs = List[StmtId](capacity=len(fv))
        for fi in range(len(fv)):
            fs.append(fv[fi])
        _ = check_block(cursor, cf_ctx, solver, dm, diag, fs, cursor.scope)
    return InferControlFlow.normal


@inline(.never)
def _check_try_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    var snode = dm.files.asts[Int(cursor.ast_idx)].get_stmt(sid)
    if case .try_stmt(body_span, excepts_span, else_span, finally_span) = (
        snode.kind
    ):
        var t_scopes = (
            dm.stmt_scope_map.find((cursor.file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var tscp = t_scopes[0] if len(t_scopes) > 0 else cursor.scope
        var bv = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(body_span)
        var bs = List[StmtId](capacity=len(bv))
        for bi in range(len(bv)):
            bs.append(bv[bi])
        var xview = dm.files.asts[Int(cursor.ast_idx)].view_excepts(
            excepts_span
        )
        var exs = List[AstExceptClause](capacity=len(xview))
        for xi in range(len(xview)):
            exs.append(xview[xi])
        var saved_try_err_t = cursor.expected_error_type
        var saved_in_try = cursor.in_try_block
        var saved_try_raise_set = cursor.try_raise_set.copy()
        var saved_try_unchecked_ct = cursor.try_has_unchecked_comptime
        if len(exs) == 0:
            return _check_try_no_except(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                bs,
                tscp,
                t_scopes,
                else_span,
                finally_span,
                saved_in_try,
                saved_try_raise_set^,
            )
        # `try ... except ... [else ...] [finally ...]`
        var prev_poison_n = len(cursor.poisoned_exprs)
        cursor.expected_error_type = TypeId.INVALID
        cursor.in_try_block = True
        cursor.try_raise_set = TryRaiseSet()
        cursor.try_has_unchecked_comptime = False
        _ = check_block(cursor, cf_ctx, solver, dm, diag, bs, tscp)
        var collected_raise_set = cursor.try_raise_set.copy()
        var try_had_poison = len(cursor.poisoned_exprs) > prev_poison_n
        var try_had_unchecked_ct = cursor.try_has_unchecked_comptime
        cursor.expected_error_type = saved_try_err_t
        cursor.in_try_block = saved_in_try
        cursor.try_raise_set = saved_try_raise_set^
        cursor.try_has_unchecked_comptime = saved_try_unchecked_ct

        var default_err_t = _get_error_struct_type(solver, dm, diag, snode.span)
        var pending = List[RaisedErrorEntry]()
        for tei in range(len(collected_raise_set.entries)):
            var ent = collected_raise_set.entries[tei].copy()
            var raw_te = ent.type_id
            if not raw_te.is_valid():
                raw_te = default_err_t
            var c_te = pre_align_param(raw_te, dm.arenas.types)
            if (
                not c_te.is_valid()
                or Int(c_te.raw) >= Int(dm.arenas.types.count())
                or dm.arenas.types.is_error_type(c_te)
            ):
                continue
            match dm.arenas.types.get(c_te).kind:
                case .never_type() | .none_type():
                    continue
                case _:
                    pass
            var already_in = False
            for pi in range(len(pending)):
                if solver.unify(dm, pending[pi].type_id, c_te):
                    already_in = True
                    break
            if not already_in:
                pending.append(RaisedErrorEntry(c_te, ent.span, ent.expr_id))

        var h_is_typed = List[Bool](capacity=len(exs))
        var h_matched_types = List[List[TypeId]](capacity=len(exs))
        var h_bound_types = List[TypeId](capacity=len(exs))
        var h_reachable = List[Bool](capacity=len(exs))
        var emitted_unify_err = False
        for xi in range(len(exs)):
            _check_try_single_except_clause(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                sid,
                exs,
                t_scopes,
                xi,
                default_err_t,
                try_had_poison,
                try_had_unchecked_ct,
                pending,
                h_is_typed,
                h_matched_types,
                h_bound_types,
                h_reachable,
                emitted_unify_err,
            )
        return _check_try_unhandled_and_tail(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            sid,
            snode.span,
            default_err_t,
            exs,
            t_scopes,
            else_span,
            finally_span,
            try_had_poison,
            pending,
            h_is_typed^,
            h_matched_types^,
            h_bound_types^,
            h_reachable^,
            emitted_unify_err,
        )
    return InferControlFlow.normal


@inline(.never)
def _check_with_stmt(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var snode = ast.get_stmt(sid)
    if case .with_stmt(items_span, body_span) = snode.kind:
        var w_scopes = (
            dm.stmt_scope_map.find((cursor.file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var wscp = w_scopes[0] if len(w_scopes) > 0 else cursor.scope
        var iv = ast.view_with_items(items_span)
        var items = List[AstWithItem](capacity=len(iv))
        for ii in range(len(iv)):
            items.append(iv[ii])
        var saved_scope = cursor.scope
        var saved_cvals = cursor.local_cvalues.copy()
        var saved_syms = cursor.local_sym_decls.copy()
        var saved_sym_cvals = cursor.local_sym_cvalues.copy()
        var saved_with_err_t = cursor.expected_error_type
        var in_raising_with_ctx = cursor.in_try_block or cursor.fn_raises
        cursor.scope = wscp
        var with_item_infos = List[ResolvedWithItemInfo](capacity=len(items))
        var with_body_err_override = TypeId.INVALID
        for ii in range(len(items)):
            var item_sp = (
                items[ii]
                .span if items[ii]
                .span.file.is_valid() else (snode.span)
            )
            var ctx_cv = check(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                items[ii].context_expr,
                ExprDest.unguided(ExprContext.value),
            )
            var ctx_is_lval = (
                ctx_cv.category == ValueCategory.lvalue
                or ctx_cv.category == ValueCategory.bvalue
            )
            if items[ii].context_expr.is_valid():
                var cu_w = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                    items[ii].context_expr
                )
                if cu_w.is_valid():
                    if case .unary_op(uop_w, _) = (
                        dm.files.asts[Int(cursor.ast_idx)].get_expr(cu_w).kind
                    ):
                        if uop_w == AstUnaryOp.transfer_caret:
                            ctx_is_lval = False
            var we_res = _check_with_item_enter_and_exit(
                cursor,
                solver,
                dm,
                diag,
                ctx_cv,
                ctx_is_lval,
                in_raising_with_ctx,
                item_sp,
            )
            var enter_cv = we_res[0].copy()
            var enter_decl = we_res[1]
            var has_exit = we_res[2]
            var exit_decl = we_res[3]
            var exit_self_conv = we_res[4]
            var exit_err_decl = we_res[5]
            var exit_err_self_conv = we_res[6]
            var exit_err_param_t = we_res[7]
            if exit_err_param_t.is_valid():
                with_body_err_override = exit_err_param_t
            if items[ii].target_expr.is_valid():
                if enter_cv.category == ValueCategory.rvalue:
                    enter_cv.category = ValueCategory.lvalue
                    enter_cv.origin = OriginId.INVALID
                _bind_pattern_vars_from_scrutinee(
                    cursor,
                    solver,
                    dm,
                    diag,
                    items[ii].target_expr,
                    enter_cv,
                    wscp,
                    sid,
                )
            with_item_infos.append(
                ResolvedWithItemInfo(
                    items[ii].context_expr,
                    items[ii].target_expr,
                    ctx_is_lval,
                    enter_decl,
                    enter_cv.type_id,
                    has_exit,
                    exit_decl,
                    exit_self_conv,
                    exit_err_decl,
                    exit_err_self_conv,
                )
            )
        if cursor.file_id.is_valid() and not cursor.in_uvalue_probe:
            var wkey = p3_stmt_key(cursor.file_id, sid)
            cursor.typed_info.resolved_with_info[wkey] = ResolvedWithInfo(
                wkey, with_item_infos^
            )
        if in_raising_with_ctx and with_body_err_override.is_valid():
            cursor.expected_error_type = with_body_err_override
        var bv = dm.files.asts[Int(cursor.ast_idx)].view_stmt_ids(body_span)
        var bs = List[StmtId](capacity=len(bv))
        for bi in range(len(bv)):
            bs.append(bv[bi])
        _ = check_block(cursor, cf_ctx, solver, dm, diag, bs, wscp)
        cursor.expected_error_type = saved_with_err_t
        cursor.scope = saved_scope
        cursor.local_cvalues = saved_cvals^
        cursor.local_sym_decls = saved_syms^
        cursor.local_sym_cvalues = saved_sym_cvals^
        return InferControlFlow.normal
    return InferControlFlow.normal


def _check_stmt_body(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sid: StmtId,
) -> InferControlFlow:
    if cursor.cancelled or cursor.cancel.is_cancelled():
        cursor.cancelled = True
        return InferControlFlow.normal
    if not _has_ast(cursor, dm) or not sid.is_valid():
        return InferControlFlow.normal
    cursor.record_stmt_scope(sid, cursor.scope)
    if not cursor.in_comptime_context:
        solver.eval_ctx.budget.steps_used = 0
    var snode = dm.files.asts[Int(cursor.ast_idx)].get_stmt(sid)
    match snode.kind:
        case (
            .error_stmt(_)
            | .pass_stmt()
            | .ellipsis_stmt()
            | .mlir_region_decl(_, _, _)
            | .global_stmt(_)
            | .nonlocal_stmt(_)
            | .enum_case_decl(_, _, _, _)
            | .break_stmt()
            | .continue_stmt()
            | .type_decl(_)
        ):
            return InferControlFlow.normal
        case .import_stmt(_, _, _):
            return _check_import_stmt(cursor, dm, diag, sid)
        case .var_decl(_, _, _, _, _):
            return _check_var_decl_from_stmt(
                cursor, cf_ctx, solver, dm, diag, sid
            )
        case .expr_stmt(_):
            return _check_expr_stmt(cursor, cf_ctx, solver, dm, diag, sid)
        case .return_stmt(_):
            return _check_return_stmt(cursor, cf_ctx, solver, dm, diag, sid)
        case .raise_stmt(_):
            return _check_raise_stmt(cursor, cf_ctx, solver, dm, diag, sid)
        case .assert_stmt(_, _, _):
            return _check_assert_stmt(cursor, cf_ctx, solver, dm, diag, sid)
        case .del_stmt(_) | .yield_stmt(_):
            return _check_del_yield(cursor, cf_ctx, solver, dm, diag, sid)
        case .comptime_decl(_):
            return _check_ct_decl(cursor, cf_ctx, solver, dm, diag, sid)
        case .def_decl(_):
            return _check_def_stmt(cursor, cf_ctx, solver, dm, diag, sid)
        case .if_stmt(_, _, _):
            return _check_if_stmt(cursor, cf_ctx, solver, dm, diag, sid)
        case .guard_stmt(_, _, _):
            return _check_guard_stmt(cursor, cf_ctx, solver, dm, diag, sid)
        case .match_stmt(_, _, _):
            return _check_match_stmt(cursor, cf_ctx, solver, dm, diag, sid)
        case .for_stmt(_, _, _, _, _):
            return _check_for_stmt(cursor, cf_ctx, solver, dm, diag, sid)
        case .while_stmt(_, _, _):
            return _check_while_stmt(cursor, cf_ctx, solver, dm, diag, sid)
        case .try_stmt(_, _, _, _):
            return _check_try_stmt(cursor, cf_ctx, solver, dm, diag, sid)
        case .with_stmt(_, _):
            return _check_with_stmt(cursor, cf_ctx, solver, dm, diag, sid)


def _resolve_source_iterable_concrete_iterator_type(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    it_tid: TypeId,
    iter_decl: DeclId,
    span: FileSpan,
) -> TypeId:
    """When a `.mojo` source `__iter__` returns `Self.IteratorType[...]` whose
    Phase-2 signature carries the `: Iterator` trait annotation (e.g.
    `comptime IteratorType[...]: Iterator = Self` on `_ZeroStartingRange`,
    `_ListIter`, `_SetIter`, `_SpanIter`), resolves the concrete RHS type."""
    var it_c = pre_align_param(it_tid, dm.arenas.types)
    if not it_c.is_valid() or Int(it_c.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    var it_sd_raw: DeclId
    if case .struct_type(sd_r, _) = dm.arenas.types.get(it_c).kind:
        it_sd_raw = sd_r
    else:
        return TypeId.INVALID
    var it_sd = _unwrap_import_decl_for_param_inf(
        dm, diag, solver, it_sd_raw, span
    )
    if not dm.arenas.decls.is_valid_id(
        it_sd
    ) or not dm.arenas.decls.has_signature(it_sd):
        return TypeId.INVALID
    var ms = dm.arenas.decls.get_signature(it_sd).members_scope
    if not ms.is_valid():
        return TypeId.INVALID
    var is_owned_iter = False
    if dm.arenas.decls.is_valid_id(iter_decl) and dm.arenas.decls.has_signature(
        iter_decl
    ):
        var ift = pre_align_param(
            dm.arenas.decls.get_signature(iter_decl).type_id, dm.arenas.types
        )
        if case .some(iu) = _unpack_fn_or_generator_sig(dm.arenas.types, ift):
            var iargs = _snapshot_fn_params(dm.arenas.types, iu[1])
            if len(iargs) > 0 and (
                iargs[0].convention == ArgConvention.owned_var
                or iargs[0].convention == ArgConvention.deinit_arg
            ):
                is_owned_iter = True
    var alias_sym = dm.arenas.interner.intern(
        "IteratorOwnedType" if is_owned_iter else "IteratorType"
    )
    var hits = dm.arenas.scopes.lookup_local(ms, alias_sym)
    var alias_d = DeclId.INVALID
    for hi in range(len(hits)):
        var hd = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, hits[hi], span
        )
        if (
            dm.arenas.decls.is_valid_id(hd)
            and dm.arenas.decls.get_entry(hd).kind == DeclKind.alias_decl
            and dm.arenas.decls.get_entry(hd).source_kind
            == DeclOriginSource.mojo_source
        ):
            alias_d = hd
            break
    if not dm.arenas.decls.is_valid_id(alias_d):
        return TypeId.INVALID
    var aref_opt = dm.decl_ast_ref.find(alias_d)
    if not aref_opt:
        return TypeId.INVALID
    var afid = aref_opt.value()[0]
    var asid = aref_opt.value()[1]
    if not dm.files.has_file(afid):
        return TypeId.INVALID
    var aai = dm.files.entries[Int(afid.raw)].ast_idx
    if aai == 0xFFFF_FFFF or Int(aai) >= len(dm.files.asts):
        return TypeId.INVALID
    var init_e = ExprId.INVALID
    if case .comptime_decl(cd_i) = dm.files.asts[Int(aai)].get_stmt(asid).kind:
        init_e = dm.files.asts[Int(aai)].get_comptime_decl(cd_i).init_expr
    if not init_e.is_valid():
        return TypeId.INVALID
    var init_u = dm.files.asts[Int(aai)].unwrap_parens(init_e)
    if init_u.is_valid():
        var ik = dm.files.asts[Int(aai)].get_expr(init_u).kind
        if ik == ExprKind.self_type_lit() or ik == ExprKind.decl_ref(
            StringInterner.SYM_SELF_TYPE, False
        ):
            return it_c
    if not dm.arenas.decls.has_signature(
        alias_d
    ) and not dm.active_decls.contains(alias_d):
        try:
            _ = solver.materialize_decl_sig(dm, diag, alias_d, span)
        except:
            pass
    var alias_sc = dm.arenas.decls.get_entry(alias_d).scope
    if dm.arenas.decls.has_signature(alias_d):
        var ams = dm.arenas.decls.get_signature(alias_d).members_scope
        if ams.is_valid():
            alias_sc = ams
    var saved_fid = cursor.file_id
    var saved_ai = cursor.ast_idx
    var saved_sc = cursor.scope
    var saved_enc_t = cursor.enclosing_type_decl
    var saved_uninst = cursor.in_uninstantiated_generic
    var saved_can_imp = solver.deferred_ctx.can_declare_implicit
    var saved_self_ov = cf_ctx.exec.self_override_type
    var saved_self_ov_sc = cf_ctx.exec.self_override_match_scope
    var saved_sym_decls = cursor.local_sym_decls.copy()
    var saved_sym_cvals = cursor.local_sym_cvalues.copy()
    cursor.local_sym_decls = Dict[UInt32, DeclId]()
    cursor.local_sym_cvalues = Dict[UInt32, CValue]()
    cursor.file_id = afid
    cursor.ast_idx = aai
    cursor.scope = alias_sc
    cursor.enclosing_type_decl = it_sd
    cursor.in_uninstantiated_generic = True
    solver.deferred_ctx.can_declare_implicit = True
    cf_ctx.exec.self_override_type = it_c
    cf_ctx.exec.self_override_match_scope = alias_sc
    var tok_it = solver.begin_trial(diag)
    var _sp_tmp_d = diag.begin_spec_scope()
    var cand_t = _eval_type_expr(
        make_infer_hooks(), cursor, cf_ctx, solver, dm, diag, init_e, alias_sc
    )
    diag.end_spec_scope_rollback(_sp_tmp_d)
    solver.rollback_trial(tok_it, diag)
    cf_ctx.exec.self_override_type = saved_self_ov
    cf_ctx.exec.self_override_match_scope = saved_self_ov_sc
    cursor.local_sym_decls = saved_sym_decls^
    cursor.local_sym_cvalues = saved_sym_cvals^
    cursor.file_id = saved_fid
    cursor.ast_idx = saved_ai
    cursor.scope = saved_sc
    cursor.enclosing_type_decl = saved_enc_t
    cursor.in_uninstantiated_generic = saved_uninst
    solver.deferred_ctx.can_declare_implicit = saved_can_imp
    if not cand_t.is_valid() or dm.arenas.types.is_error_type(cand_t):
        return TypeId.INVALID
    var sub_t = resolve_type_projection_sema(
        subst_mojoc_base_type_params(cand_t, it_c, dm),
        solver,
        dm,
        diag,
        span,
    )
    var sub_c = pre_align_param(sub_t, dm.arenas.types)
    if not sub_c.is_valid() or Int(sub_c.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    match dm.arenas.types.get(sub_c).kind:
        case .struct_type(_, _):
            return sub_c
        case _:
            return TypeId.INVALID


def _infer_for_loop_element_cvalue(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    it_cv: CValue,
    span: FileSpan,
) -> CValue:
    if dm.arenas.types.is_error_type(it_cv.type_id):
        return it_cv.copy()
    var iter_sym = dm.arenas.interner.intern("__iter__")
    var hits = _lookup_member_on_struct_or_trait(
        it_cv.type_id, iter_sym, solver, dm, diag, span, cursor.scope
    )
    if len(hits) > 0:
        var tok = solver.begin_trial(diag)
        var os = OverloadSet(
            cursor.scope,
            ExprId.INVALID,
            CallSyntax.method_call,
            iter_sym,
            it_cv.type_id,
            TypeId.INVALID,
            solver.m4.push_decls(ImmSpan(hits)),
            False,
            DiagId.INVALID,
        )
        var empty_p = List[CallOperand]()
        var empty_r = List[CallOperand]()
        var resolver = OverloadResolver()
        var it_rec = Optional[CValue](it_cv.copy())
        var i_res = resolver.resolve_call(
            os,
            ImmSpan(empty_p),
            ImmSpan(empty_r),
            solver,
            dm,
            diag,
            span,
            is_speculative=True,
            rec_cv=it_rec,
        )
        solver.rollback_trial(tok, diag)
        if not i_res.success:
            var dir_it_i = solver.m4.push_cvalue(it_cv.copy())
            var dir_it_ops: List[CallOperand] = [
                CallOperand(
                    ExprId.INVALID,
                    AnyValuePayload.cvalue_idx(dir_it_i),
                    0,
                    ArgUnpackStyle.positional,
                )
            ]
            var os_dir = os.copy()
            os_dir.syntax = CallSyntax.direct_call
            var tok_dir = solver.begin_trial(diag)
            var i_dir_res = resolver.resolve_call(
                os_dir,
                ImmSpan(empty_p),
                ImmSpan(dir_it_ops),
                solver,
                dm,
                diag,
                span,
                is_speculative=True,
                rec_cv=it_rec,
            )
            solver.rollback_trial(tok_dir, diag)
            if i_dir_res.success:
                i_res = i_dir_res.copy()
        if i_res.success:
            var iter_cv = _unwrap_ref_cvalue(
                i_res.value, dm, diag, solver, Optional[CValue](it_cv.copy())
            )
            iter_cv.type_id = subst_mojoc_base_type_params(
                resolve_type_projection_sema(
                    subst_mojoc_base_type_params(
                        iter_cv.type_id, it_cv.type_id, dm
                    ),
                    solver,
                    dm,
                    diag,
                    span,
                ),
                it_cv.type_id,
                dm,
            )
            var ic_chk = pre_align_param(iter_cv.type_id, dm.arenas.types)
            var needs_concrete_iter = not ic_chk.is_valid()
            if ic_chk.is_valid() and Int(ic_chk.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(ic_chk).kind:
                    case (
                        .trait_type(_)
                        | .trait_intersection(_)
                        | .some_trait(_)
                        | .type_type()
                    ):
                        needs_concrete_iter = True
                    case _:
                        pass
            if needs_concrete_iter:
                var conc_it = _resolve_source_iterable_concrete_iterator_type(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    it_cv.type_id,
                    i_res.selected_decl,
                    span,
                )
                if conc_it.is_valid():
                    iter_cv.type_id = conc_it
            # Mojo `for`-loop desugaring binds the iterator to a mutable local
            # (`var __it = iterable.__iter__()`) before calling `__next__(mut self)`.
            iter_cv.category = ValueCategory.lvalue
            var next_sym = dm.arenas.interner.intern("__next__")
            var n_hits = _lookup_member_on_struct_or_trait(
                iter_cv.type_id, next_sym, solver, dm, diag, span, cursor.scope
            )
            if len(n_hits) > 0:
                var tok2 = solver.begin_trial(diag)
                var nos = OverloadSet(
                    cursor.scope,
                    ExprId.INVALID,
                    CallSyntax.method_call,
                    next_sym,
                    iter_cv.type_id,
                    TypeId.INVALID,
                    solver.m4.push_decls(ImmSpan(n_hits)),
                    False,
                    DiagId.INVALID,
                )
                var iter_rec = Optional[CValue](iter_cv.copy())
                var n_res = resolver.resolve_call(
                    nos,
                    ImmSpan(empty_p),
                    ImmSpan(empty_r),
                    solver,
                    dm,
                    diag,
                    span,
                    is_speculative=True,
                    rec_cv=iter_rec,
                )
                solver.rollback_trial(tok2, diag)
                if not n_res.success:
                    var dir_n_i = solver.m4.push_cvalue(iter_cv.copy())
                    var dir_n_ops: List[CallOperand] = [
                        CallOperand(
                            ExprId.INVALID,
                            AnyValuePayload.cvalue_idx(dir_n_i),
                            0,
                            ArgUnpackStyle.positional,
                        )
                    ]
                    var nos_dir = nos.copy()
                    nos_dir.syntax = CallSyntax.direct_call
                    var tok2_dir = solver.begin_trial(diag)
                    var n_dir_res = resolver.resolve_call(
                        nos_dir,
                        ImmSpan(empty_p),
                        ImmSpan(dir_n_ops),
                        solver,
                        dm,
                        diag,
                        span,
                        is_speculative=True,
                        rec_cv=iter_rec,
                    )
                    solver.rollback_trial(tok2_dir, diag)
                    if n_dir_res.success:
                        n_res = n_dir_res.copy()
                if n_res.success:
                    var elem_out = _unwrap_ref_cvalue(
                        n_res.value,
                        dm,
                        diag,
                        solver,
                        Optional[CValue](iter_cv.copy()),
                    )
                    elem_out.type_id = subst_mojoc_base_type_params(
                        resolve_type_projection_sema(
                            subst_mojoc_base_type_params(
                                elem_out.type_id, iter_cv.type_id, dm
                            ),
                            solver,
                            dm,
                            diag,
                            span,
                        ),
                        iter_cv.type_id,
                        dm,
                    )
                    return elem_out^
    if _is_concrete_non_symbolic_target(it_cv.type_id, dm):
        var did = diag.emit(
            "not-iterable",
            span,
            String(
                "type '",
                _diag_type_name(dm, it_cv.type_id),
                "' is not iterable",
            ),
        )
        return CValue(
            dm.arenas.types.make_error_type(did),
            OriginId.INVALID,
            ValueCategory.rvalue,
            False,
            None,
        )
    var int_t = get_int_type_sema(solver, dm, diag, span)
    return CValue(int_t, OriginId.INVALID, ValueCategory.lvalue, False, None)


def _try_error_matches_target(
    src_tid: TypeId,
    dst_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    """True when `src_tid` matches `dst_tid` via exact unification OR a 1-hop
    `@implicit` conversion (including `Writable`/`ErrorConversionTrait -> Error`).
    """
    if not src_tid.is_valid() or not dst_tid.is_valid():
        return False
    var sc = pre_align_param(src_tid, dm.arenas.types)
    var dc = pre_align_param(dst_tid, dm.arenas.types)
    if sc == dc or solver.unify(dm, sc, dc):
        return True
    # Origin-aware structural compatibility (e.g. `BorrowedErr[ImmutOrigin(x)]`
    # matching `BorrowedErr[origin_of(x)]`).
    var _sp_m = diag.begin_spec_scope()
    var m_tok = solver.begin_trial(diag)
    var m_slots = List[ParamInfSlot]()
    var m_matcher = ParamMatcher()
    var m_hook = OverloadImplicitConvertHook(
        allow_chaining=False, check_body_asserts=False
    )
    var m_res = m_matcher.match_types_with_slots(
        sc,
        dc,
        m_slots,
        ParamMatcherEnv(),
        m_hook,
        solver,
        dm,
        diag,
        span,
        allow_implicit=False,
        is_speculative=True,
    )
    solver.rollback_trial(m_tok, diag)
    diag.end_spec_scope_rollback(_sp_m)
    if case .unified() = m_res.outcome:
        return True
    # Check if `dst_tid` is stdlib `Error`: Writable / ErrorConversionTrait / String* convert!
    var dst_is_std_error = False
    if dc.is_valid() and Int(dc.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(dsd_r, _) = dm.arenas.types.get(dc).kind:
            var dsd = unwrap_import_decl_fast(dm, dsd_r)
            if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                dsd,
                dm.arenas.decls,
                dm.arenas.interner,
                StdSymbolKind.error,
            ):
                dst_is_std_error = True
    if dst_is_std_error:
        for tnm in ["Writable", "ErrorConversionTrait"]:
            var tr_d = lookup_std_or_prelude_struct(tnm, solver, dm, diag, span)
            if dm.arenas.decls.is_valid_id(tr_d):
                var tr_ref = dm.arenas.traits.intern_simple(tr_d)
                var tr_tid = dm.arenas.types.intern(TypeKind.trait_type(tr_ref))
                if (
                    check_trait_conformance_sema(
                        dm, diag, solver.eval_ctx, sc, tr_tid, span
                    ).verdict
                    == TriBool.yes
                ):
                    return True
    # General 1-hop `@implicit` conversion check (speculative rollback)
    var _sp = diag.begin_spec_scope()
    var tok = solver.begin_trial(diag)
    var src_cv = CValue(sc, OriginId.INVALID, ValueCategory.rvalue, False, None)
    var conv = resolve_implicit_conversion(
        src_cv, dc, solver, dm, diag, span, is_speculative=True
    )
    solver.rollback_trial(tok, diag)
    diag.end_spec_scope_rollback(_sp)
    return conv[0]


def _resolve_legacy_except_type(
    target_expr: ExprId,
    saved_scope: ScopeId,
    cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    """Resolves a single identifier `except X:` (`ExceptClauseKind.legacy_ident`)
    to a concrete error type iff `X` unambiguously names a type (`struct`,
    `enum`, `union`, type alias, or `Type`-bounded parameter); otherwise returns
    `TypeId.INVALID` so `except e:` remains a legacy catch-all binding."""
    if not target_expr.is_valid() or not _has_ast(cursor, dm):
        return TypeId.INVALID
    var ex_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(target_expr)
    if not ex_u.is_valid():
        return TypeId.INVALID
    var ex_sym = UInt32(0)
    if case .decl_ref(es_v, _) = (
        dm.files.asts[Int(cursor.ast_idx)].get_expr(ex_u).kind
    ):
        ex_sym = es_v
    if ex_sym == 0:
        return TypeId.INVALID
    var ex_hits = dm.arenas.scopes.lookup_lexical(saved_scope, ex_sym)
    if len(ex_hits) == 0:
        ex_hits = dm.lookup_prelude_symbol(diag, ex_sym)
    var found_tid = TypeId.INVALID
    for ehi in range(len(ex_hits)):
        var ed = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, ex_hits[ehi], span
        )
        if not dm.arenas.decls.is_valid_id(ed):
            continue
        var ek = dm.arenas.decls.get_entry(ed).kind
        if (
            ek == DeclKind.struct_decl
            or ek == DeclKind.enum_decl
            or ek == DeclKind.union_decl
        ):
            if not dm.arenas.decls.has_signature(
                ed
            ) and not dm.active_decls.contains(ed):
                try:
                    _ = dm.resolve_decl_signature(diag, ed, span)
                except:
                    pass
            if (
                dm.arenas.decls.has_signature(ed)
                and dm.arenas.decls.get_signature(ed).param_decls.is_empty()
            ):
                var cand_t = dm.arenas.types.intern(
                    TypeKind.struct_type(ed, SliceSpan.EMPTY)
                )
                if found_tid.is_valid() and found_tid != cand_t:
                    return TypeId.INVALID
                found_tid = cand_t
        elif ek == DeclKind.param_decl:
            if dm.arenas.decls.has_signature(ed):
                var pbt = pre_align_param(
                    dm.arenas.decls.get_signature(ed).type_id, dm.arenas.types
                )
                var is_type_param = False
                if pbt.is_valid() and Int(pbt.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(pbt).kind:
                        case (
                            .type_type()
                            | .trait_type(_)
                            | .trait_intersection(_)
                            | .some_trait(_)
                        ):
                            is_type_param = True
                        case _:
                            pass
                if is_type_param:
                    var cand_p = dm.arenas.types.intern(
                        TypeKind.param_decl_type(ed)
                    )
                    if found_tid.is_valid() and found_tid != cand_p:
                        return TypeId.INVALID
                    found_tid = cand_p
        elif ek == DeclKind.alias_decl:
            if not dm.arenas.decls.has_signature(
                ed
            ) and not dm.active_decls.contains(ed):
                try:
                    _ = dm.resolve_decl_signature(diag, ed, span)
                except:
                    pass
            if dm.arenas.decls.has_signature(ed):
                var at_r = pre_align_param(
                    dm.arenas.decls.get_signature(ed).type_id, dm.arenas.types
                )
                if at_r.is_valid() and Int(at_r.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(m_in) = dm.arenas.types.get(at_r).kind:
                        if found_tid.is_valid() and found_tid != m_in:
                            return TypeId.INVALID
                        found_tid = m_in
        else:
            # Non-type binding in scope (e.g. `var e = ...`): legacy binding!
            return TypeId.INVALID
    return found_tid


def _with_self_conv_of_decl(fd: DeclId, dm: DeclMaterializer) -> ArgConvention:
    if not dm.arenas.decls.is_valid_id(fd) or not dm.arenas.decls.has_signature(
        fd
    ):
        return ArgConvention.imm
    var ft = dm.arenas.decls.get_signature(fd).type_id
    if case .some(tup) = _unpack_fn_or_generator_sig(dm.arenas.types, ft):
        var args = _snapshot_fn_params(dm.arenas.types, tup[1])
        if len(args) > 0:
            return args[0].convention
    return ArgConvention.imm


def _with_receiver_accepts_conv(
    ctx_cv: CValue,
    ctx_is_lval: Bool,
    self_conv: ArgConvention,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    if not ctx_is_lval:
        # Owned `$CONTEXTMGR` temp supports `imm`, `mut`, `var`, `deinit`, `ref`!
        return True
    if self_conv == ArgConvention.imm or self_conv == ArgConvention.ref_arg:
        return True
    if self_conv == ArgConvention.mut:
        return is_mutable_lvalue_cvalue(dm, ctx_cv)
    if (
        self_conv == ArgConvention.owned_var
        or self_conv == ArgConvention.deinit_arg
    ):
        # Mutable lvalue can be consumed on last use; immutable borrow requires ImplicitlyCopyable.
        if is_mutable_lvalue_cvalue(dm, ctx_cv):
            return True
        return (
            _check_implicitly_copyable_type(
                ctx_cv.type_id, solver, dm, diag, span
            )
            != TriBool.no
        )
    return True


def _with_exit_ret_is_boolable(
    ret_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    if not ret_tid.is_valid() or dm.arenas.types.is_error_type(ret_tid):
        return True
    if is_symbolic_or_deferred_type(dm, ret_tid):
        return True
    var rc = pre_align_param(ret_tid, dm.arenas.types)
    if not rc.is_valid() or Int(rc.raw) >= Int(dm.arenas.types.count()):
        return True
    if is_std_none_or_none_struct_type(dm, rc):
        return False
    match dm.arenas.types.get(rc).kind:
        case .mlir_int_type(1, _) | .simd_type(_, _):
            return True
        case .struct_type(sd_r, _):
            var sd = unwrap_import_decl_fast(dm, sd_r)
            var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            if sk == StdSymbolKind.bool_type or sk == StdSymbolKind.simd:
                return True
            var bool_sym = dm.arenas.interner.intern("__bool__")
            var mb_sym = dm.arenas.interner.intern("__mlir_bool__")
            if (
                len(
                    _lookup_member_on_struct_or_trait(
                        rc, bool_sym, solver, dm, diag, span
                    )
                )
                > 0
                or len(
                    _lookup_member_on_struct_or_trait(
                        rc, mb_sym, solver, dm, diag, span
                    )
                )
                > 0
            ):
                return True
            var btr_d = lookup_std_or_prelude_struct(
                "Boolable", solver, dm, diag, span
            )
            if dm.arenas.decls.is_valid_id(btr_d):
                var btr_tid = dm.arenas.types.intern(
                    TypeKind.trait_type(dm.arenas.traits.intern_simple(btr_d))
                )
                if (
                    check_trait_conformance_sema(
                        dm, diag, solver.eval_ctx, rc, btr_tid, span
                    ).verdict
                    == TriBool.yes
                ):
                    return True
            return False
        case _:
            return True


def _check_with_item_enter_and_exit(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ctx_cv: CValue,
    ctx_is_lval: Bool,
    in_raising_ctx: Bool,
    span: FileSpan,
) -> Tuple[
    CValue,
    DeclId,
    Bool,
    DeclId,
    ArgConvention,
    DeclId,
    ArgConvention,
    TypeId,
]:
    """Validates one `with expr [as x]:` context manager (`ParserStmts.cpp:4167-4588`):
    - Borrows lvalue context managers in place (no copy check on non-Copyable managers)
    - Rejects consuming `var`/`deinit` `__enter__` when `__exit__` is also defined
    - Validates 0-arg `__exit__(self)` and 1-arg `__exit__(self, err: E) -> Bool`
      (accepting `imm`/`mut`/`var`/`deinit`/`ref` self)."""
    if dm.arenas.types.is_error_type(ctx_cv.type_id):
        return (
            ctx_cv.copy(),
            DeclId.INVALID,
            False,
            DeclId.INVALID,
            ArgConvention.imm,
            DeclId.INVALID,
            ArgConvention.imm,
            TypeId.INVALID,
        )
    var exit_sym = dm.arenas.interner.intern("__exit__")
    var exit_hits = _lookup_member_on_struct_or_trait(
        ctx_cv.type_id, exit_sym, solver, dm, diag, span
    )
    var has_exit = len(exit_hits) > 0

    var enter_sym = dm.arenas.interner.intern("__enter__")
    var enter_hits = _lookup_member_on_struct_or_trait(
        ctx_cv.type_id, enter_sym, solver, dm, diag, span
    )
    var enter_cv = CValue(
        ctx_cv.type_id, OriginId.INVALID, ValueCategory.lvalue, False, None
    )
    var enter_decl = DeclId.INVALID
    var enter_ok = False
    if len(enter_hits) > 0:
        # An rvalue context manager materializes an owned mutable `$CONTEXTMGR`
        # slot so `def __enter__(mut self)` and `def __enter__(var self)` both work.
        var enter_rec = ctx_cv.copy()
        if not ctx_is_lval:
            enter_rec.category = ValueCategory.lvalue
        var tok = solver.begin_trial(diag)
        var os = OverloadSet(
            cursor.scope,
            ExprId.INVALID,
            CallSyntax.method_call,
            enter_sym,
            ctx_cv.type_id,
            TypeId.INVALID,
            solver.m4.push_decls(ImmSpan(enter_hits)),
            False,
            DiagId.INVALID,
        )
        var empty_p = List[CallOperand]()
        var empty_r = List[CallOperand]()
        var resolver = OverloadResolver()
        var res = resolver.resolve_call(
            os,
            ImmSpan(empty_p),
            ImmSpan(empty_r),
            solver,
            dm,
            diag,
            span,
            is_speculative=True,
            rec_cv=Optional[CValue](enter_rec.copy()),
        )
        solver.rollback_trial(tok, diag)
        if res.success:
            enter_ok = True
            enter_decl = res.selected_decl
            enter_cv = _unwrap_ref_cvalue(
                res.value, dm, diag, solver, Optional[CValue](ctx_cv.copy())
            )
            var enter_conv = _with_self_conv_of_decl(enter_decl, dm)
            if has_exit and (
                enter_conv == ArgConvention.owned_var
                or enter_conv == ArgConvention.deinit_arg
            ):
                _ = diag.emit(
                    "E-WITH-CONSUMING-ENTER-AND-EXIT",
                    span,
                    String(
                        "context manager of type '",
                        _diag_type_name(dm, ctx_cv.type_id),
                        (
                            "' defines a consuming __enter__ method as well as"
                            " an __exit__ method; either remove 'var' from its"
                            " '__enter__' method or remove the '__exit__'"
                            " method"
                        ),
                    ),
                )
            # Propagate raising `__enter__` into enclosing `try`
            if (
                cursor.in_try_block
                and dm.arenas.decls.is_valid_id(enter_decl)
                and dm.arenas.decls.has_signature(enter_decl)
            ):
                if case .some(etup) = _unpack_fn_or_generator_sig(
                    dm.arenas.types,
                    dm.arenas.decls.get_signature(enter_decl).type_id,
                ):
                    var emeta = dm.arenas.types.fn_metadata(etup[3])
                    if is_effectively_raising(emeta, solver, dm):
                        cursor.try_raise_set.add_raw(
                            emeta.error_type, span, ExprId.INVALID
                        )

    if not enter_ok:
        if _is_concrete_non_symbolic_target(ctx_cv.type_id, dm):
            var did = diag.emit(
                "not-context-manager",
                span,
                String(
                    "type '",
                    _diag_type_name(dm, ctx_cv.type_id),
                    "' does not implement context manager '__enter__'",
                ),
            )
            enter_cv = CValue(
                dm.arenas.types.make_error_type(did),
                OriginId.INVALID,
                ValueCategory.rvalue,
                False,
                None,
            )
        return (
            enter_cv^,
            DeclId.INVALID,
            False,
            DeclId.INVALID,
            ArgConvention.imm,
            DeclId.INVALID,
            ArgConvention.imm,
            TypeId.INVALID,
        )

    var exit_decl = DeclId.INVALID
    var exit_self_conv = ArgConvention.imm
    var exit_err_decl = DeclId.INVALID
    var exit_err_self_conv = ArgConvention.imm
    var exit_err_param_t = TypeId.INVALID

    if has_exit and _is_concrete_non_symbolic_target(ctx_cv.type_id, dm):
        var err_sym_w = dm.arenas.interner.intern("__error__")
        var res_sym_w = dm.arenas.interner.intern("__result__")
        var found_0arg = False
        var found_1arg = False
        var bad_1arg_ret = TypeId.INVALID
        var saw_bad_1arg_ret = False
        for ei in range(len(exit_hits)):
            var ed = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, exit_hits[ei], span
            )
            if not dm.arenas.decls.is_valid_id(ed):
                continue
            if not dm.arenas.decls.has_signature(
                ed
            ) and not dm.active_decls.contains(ed):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, ed, span)
                except:
                    continue
            if not dm.arenas.decls.has_signature(ed):
                continue
            var esig_t = dm.arenas.decls.get_signature(ed).type_id
            var eup = _unpack_fn_or_generator_sig(dm.arenas.types, esig_t)
            if not eup:
                continue
            var etup = eup.value()
            var raw_args = _snapshot_fn_params(dm.arenas.types, etup[1])
            var u_args = List[FnParamSpec]()
            for ai in range(len(raw_args)):
                if (
                    raw_args[ai].name_sym == err_sym_w
                    or raw_args[ai].name_sym == res_sym_w
                ):
                    continue
                u_args.append(raw_args[ai])
            if len(u_args) == 0:
                continue
            var sconv = u_args[0].convention
            var req_extra = 0
            var max_extra = len(u_args) - 1
            for ai in range(1, len(u_args)):
                if not u_args[ai].has_default:
                    req_extra += 1
            if req_extra == 0:
                if _with_receiver_accepts_conv(
                    ctx_cv, ctx_is_lval, sconv, solver, dm, diag, span
                ):
                    found_0arg = True
                    exit_decl = ed
                    exit_self_conv = sconv
                    var emeta0 = dm.arenas.types.fn_metadata(etup[3])
                    if cursor.in_try_block and is_effectively_raising(
                        emeta0, solver, dm
                    ):
                        cursor.try_raise_set.add_raw(
                            emeta0.error_type, span, ExprId.INVALID
                        )
            if req_extra <= 1 and max_extra >= 1:
                if _with_receiver_accepts_conv(
                    ctx_cv, ctx_is_lval, sconv, solver, dm, diag, span
                ):
                    var ret_t1 = etup[2]
                    if _with_exit_ret_is_boolable(
                        ret_t1, solver, dm, diag, span
                    ):
                        found_1arg = True
                        exit_err_decl = ed
                        exit_err_self_conv = sconv
                        var earg_t = u_args[1].type_id
                        if (
                            earg_t.is_valid()
                            and not is_symbolic_or_deferred_type(dm, earg_t)
                        ):
                            exit_err_param_t = earg_t
                    else:
                        saw_bad_1arg_ret = True
                        bad_1arg_ret = ret_t1
        if not found_0arg:
            _ = diag.emit(
                "invalid-with-exit",
                span,
                String(
                    "context manager of type '",
                    _diag_type_name(dm, ctx_cv.type_id),
                    (
                        "' has invalid '__exit__' signature: expected a"
                        " 0-argument '__exit__(self)' method"
                    ),
                ),
            )
        if in_raising_ctx and not found_1arg and saw_bad_1arg_ret:
            _ = diag.emit(
                "invalid-with-exit",
                span,
                String(
                    (
                        "context manager '__exit__' error handler must return a"
                        " 'Bool'-convertible type, got '"
                    ),
                    _diag_type_name(dm, bad_1arg_ret),
                    "'",
                ),
            )

    return (
        enter_cv^,
        enter_decl,
        has_exit,
        exit_decl,
        exit_self_conv,
        exit_err_decl,
        exit_err_self_conv,
        exit_err_param_t,
    )


def _check_comptime_decl_type_ann(
    type_ann: ExprId,
    init_expr: ExprId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
):
    """Validates typed `comptime X: T = expr` when both `T` and `expr` resolve
    to concrete non-symbolic value types."""
    if not type_ann.is_valid() or not init_expr.is_valid():
        return
    var _sp_ann = diag.begin_spec_scope()
    var ann_st = solver.eval_ctx.begin_speculative_diags()
    var ann_t = _eval_type_expr(
        make_infer_hooks(),
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        type_ann,
        cursor.scope,
        require_concrete=True,
    )
    var ann_errs = List[Tuple[String, FileSpan, String]]()
    var ann_has_err = _type_contains_error(ann_t, dm)
    for r_i in range(Int(_sp_ann), len(diag.spec_records)):
        if (
            not diag.is_record_discarded(diag.spec_records[r_i].id)
            and diag.spec_records[r_i].severity == DiagnosticSeverity.error
            and (
                diag.spec_records[r_i].code == "recursive-decl-cycle"
                or (
                    ann_has_err
                    and (
                        diag.spec_records[r_i].code == "undeclared-identifier"
                        or diag.spec_records[r_i].code
                        == "trait-not-implemented"
                        or diag.spec_records[r_i].code == "invalid-param-value"
                        or diag.spec_records[r_i].code == "unsatisfied-where"
                        or diag.spec_records[r_i].code == "where-violated"
                        or diag.spec_records[r_i].code
                        == "closure-trait-composition"
                        or diag.spec_records[r_i].code
                        == "invalid-trait-composition"
                        or diag.spec_records[r_i].code
                        == "inferred-member-in-type-annotation"
                        or diag.spec_records[r_i].code == "param-not-concrete"
                        or diag.spec_records[r_i].code
                        == "param-unqualified-struct"
                        or diag.spec_records[r_i].code
                        == "param-pos-after-ellipsis"
                        or (
                            diag.spec_records[r_i].code == "type-mismatch"
                            and "MutOrigin" in diag.spec_records[r_i].message
                        )
                    )
                )
            )
        ):
            ann_errs.append(
                (
                    diag.spec_records[r_i].code,
                    diag.spec_records[r_i].span,
                    diag.spec_records[r_i].message,
                )
            )
    solver.eval_ctx.discard_speculative_diags(ann_st, diag)
    solver.eval_ctx.end_speculative_diags(ann_st, diag, commit=False)
    diag.end_spec_scope_rollback(_sp_ann)
    for ae_i in range(len(ann_errs)):
        _ = diag.emit(ann_errs[ae_i][0], ann_errs[ae_i][1], ann_errs[ae_i][2])
    if not ann_t.is_valid() or dm.arenas.types.is_error_type(ann_t):
        return
    var ann_r = resolve_type_projection_sema(ann_t, solver, dm, diag, span)
    var ann_c = pre_align_param(ann_r, dm.arenas.types)
    var ann_is_trait_bound = False
    if ann_c.is_valid() and Int(ann_c.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(ann_c).kind:
            case .trait_type(_) | .trait_intersection(_):
                ann_is_trait_bound = True
            case _:
                pass
    var ann_is_concrete_val = _is_concrete_comptime_value_type(dm, diag, ann_r)
    if not ann_is_concrete_val and not ann_is_trait_bound:
        return
    var _sp_tmp_init_d = diag.begin_spec_scope()
    var init_st = solver.eval_ctx.begin_speculative_diags()
    var saved_ct = cursor.in_comptime_context
    cursor.in_comptime_context = True
    var init_av = synthesize(cursor, cf_ctx, solver, dm, diag, init_expr)
    diag.end_spec_scope_rollback(_sp_tmp_init_d)
    cursor.in_comptime_context = saved_ct
    var got_cv = False
    var icv = CValue(
        TypeId.INVALID,
        OriginId.INVALID,
        ValueCategory.pvalue,
        True,
        None,
    )
    var got_init_lit = False
    var init_lit_syn = InitializerSyntax.list_lit
    if case .cvalue_idx(cvi) = init_av:
        if Int(cvi) < len(solver.m4.cvalues):
            icv = solver.m4.cvalues[Int(cvi)].copy()
            got_cv = True
    elif case .uvalue(uv_i) = init_av:
        if case .initializer_lit(syn_u, _) = uv_i:
            got_init_lit = True
            init_lit_syn = syn_u
    solver.eval_ctx.discard_speculative_diags(init_st, diag)
    solver.eval_ctx.end_speculative_diags(init_st, diag, commit=False)
    if got_init_lit:
        if ann_is_trait_bound:
            _ = diag.emit(
                "type-mismatch",
                span,
                String(
                    "cannot implicitly convert initializer literal to '",
                    _diag_type_name(dm, ann_r),
                    "'",
                ),
            )
            return
        if ann_is_concrete_val:
            var saved_ct_lit = cursor.in_comptime_context
            cursor.in_comptime_context = True
            _ = resolve_initializer_uvalue(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                init_expr,
                init_lit_syn,
                ExprDest.for_type(
                    ExprContext.value,
                    ann_r,
                    dm.arenas.types.is_error_type(ann_r),
                ),
            )
            cursor.in_comptime_context = saved_ct_lit
        return
    if not got_cv or not icv.type_id.is_valid():
        return
    var init_r = resolve_type_projection_sema(
        icv.type_id, solver, dm, diag, span
    )
    var init_meta_inner = _is_meta_type_val(dm, init_r)
    if not init_meta_inner:
        if case .some(.type_val(tv_i)) = icv.pval:
            init_meta_inner = Optional[TypeId](
                resolve_type_projection_sema(tv_i, solver, dm, diag, span)
            )
    if ann_is_trait_bound:
        if case .some(bound_ty) = init_meta_inner:
            var bt_r = resolve_type_projection_sema(
                bound_ty, solver, dm, diag, span
            )
            if not is_symbolic_or_deferred_type(dm, bt_r):
                var bt_c = pre_align_param(bt_r, dm.arenas.types)
                if bt_c.is_valid() and Int(bt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .fn_type(_, _, _, _) = dm.arenas.types.get(
                        bt_c
                    ).kind:
                        if _fn_type_fails_trait_bound(dm, ann_r):
                            _ = diag.emit(
                                "trait-not-implemented",
                                span,
                                String(
                                    "cannot bind function type to trait '",
                                    _diag_type_name(dm, ann_r),
                                    "'",
                                ),
                            )
                        return
                var q_ct = check_trait_conformance_sema(
                    dm, diag, solver.eval_ctx, bt_r, ann_r, span
                )
                if q_ct.verdict == TriBool.no:
                    _ = diag.emit(
                        "trait-not-implemented",
                        span,
                        String(
                            "cannot bind type '",
                            _diag_type_name(dm, bt_r),
                            "' to trait '",
                            _diag_type_name(dm, ann_r),
                            "'",
                        ),
                    )
            return
        if _is_concrete_comptime_value_type(dm, diag, init_r):
            _ = diag.emit(
                "type-mismatch",
                span,
                String(
                    "cannot implicitly convert '",
                    _diag_type_name(dm, init_r),
                    "' value to '",
                    _diag_type_name(dm, ann_r),
                    "'",
                ),
            )
        return
    if case .some(mt_val) = init_meta_inner:
        _ = diag.emit(
            "type-mismatch",
            span,
            String(
                "cannot implicitly convert '",
                _diag_type_name(dm, mt_val),
                "' type as a value to an instance of '",
                _diag_type_name(dm, ann_r),
                "'",
            ),
        )
        return
    if not _is_concrete_comptime_value_type(dm, diag, init_r):
        return
    icv.type_id = init_r
    var imat = _materialize_cvalue(icv, solver, dm, diag, span)
    imat.type_id = resolve_type_projection_sema(
        imat.type_id, solver, dm, diag, span
    )
    if solver.unify(dm, init_r, ann_r) or solver.unify(dm, imat.type_id, ann_r):
        return
    var _sp_tmp_imp_d = diag.begin_spec_scope()
    var imp = resolve_implicit_conversion(
        icv,
        ann_r,
        solver,
        dm,
        diag,
        span,
        is_speculative=True,
    )
    diag.end_spec_scope_rollback(_sp_tmp_imp_d)
    if imp[0]:
        return
    if imat.type_id != init_r:
        var _sp_tmp_imp_d2 = diag.begin_spec_scope()
        var imp2 = resolve_implicit_conversion(
            imat,
            ann_r,
            solver,
            dm,
            diag,
            span,
            is_speculative=True,
        )
        diag.end_spec_scope_rollback(_sp_tmp_imp_d2)
        if imp2[0]:
            return
    _ = diag.emit(
        "type-mismatch",
        span,
        String(
            "cannot implicitly convert '",
            _diag_type_name(dm, init_r),
            "' value to '",
            _diag_type_name(dm, ann_r),
            "'",
        ),
    )


def _check_mojo_source_alias_decl_type_ann(
    alias_decl: DeclId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    if not dm.arenas.decls.is_valid_id(alias_decl):
        return
    var entry = dm.arenas.decls.get_entry(alias_decl).copy()
    if (
        entry.is_erroneous
        or entry.kind != DeclKind.alias_decl
        or entry.source_kind != DeclOriginSource.mojo_source
    ):
        return
    var ref_opt = dm.decl_ast_ref.find(alias_decl)
    if not ref_opt:
        return
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return
    var sk_ad = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
    if case .comptime_decl(cd_idx) = sk_ad:
        var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
        if (
            not cd.type_ann.is_valid()
            or not cd.init_expr.is_valid()
            or not cd.params.is_empty()
        ):
            return
        var saved_fid = cursor.file_id
        var saved_ast = cursor.ast_idx
        var saved_scope = cursor.scope
        var saved_enc = cursor.enclosing_decl
        var saved_enc_type = cursor.enclosing_type_decl
        var saved_ct = cursor.in_comptime_context
        var enc_type = DeclId.INVALID
        if dm.arenas.decls.is_valid_id(entry.parent_decl):
            var pd = _unwrap_import_decl(
                dm, diag, entry.parent_decl, entry.span
            )
            if dm.arenas.decls.is_valid_id(pd):
                var pk = dm.arenas.decls.get_entry(pd).kind
                if (
                    pk == DeclKind.struct_decl
                    or pk == DeclKind.enum_decl
                    or pk == DeclKind.union_decl
                    or pk == DeclKind.trait_decl
                    or pk == DeclKind.extension_decl
                ):
                    enc_type = pd
        cursor.file_id = fid
        cursor.ast_idx = ast_idx
        cursor.scope = entry.scope
        if dm.arenas.decls.is_valid_id(
            enc_type
        ) and dm.arenas.decls.has_signature(enc_type):
            var es = dm.arenas.decls.get_signature(enc_type).members_scope
            if es.is_valid():
                cursor.scope = es
        cursor.enclosing_decl = alias_decl
        cursor.enclosing_type_decl = enc_type
        cursor.in_comptime_context = True
        _check_comptime_decl_type_ann(
            cd.type_ann,
            cd.init_expr,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            entry.span,
        )
        cursor.file_id = saved_fid
        cursor.ast_idx = saved_ast
        cursor.scope = saved_scope
        cursor.enclosing_decl = saved_enc
        cursor.enclosing_type_decl = saved_enc_type
        cursor.in_comptime_context = saved_ct


def _resolve_indexed_param_decl_for_where(
    depth: UInt16,
    idx: UInt16,
    d0_decl: DeclId,
    d1_decl: DeclId,
    dm: DeclMaterializer,
) -> DeclId:
    var owner = d0_decl if depth == 0 else (
        d1_decl if depth == 1 else DeclId.INVALID
    )
    if not dm.arenas.decls.is_valid_id(
        owner
    ) or not dm.arenas.decls.has_signature(owner):
        return DeclId.INVALID
    var pv = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(owner).param_decls
    )
    if Int(idx) < len(pv):
        return pv[Int(idx)]
    return DeclId.INVALID


def _normalize_where_conforms_to_param_decls(
    prop: ParamExprId,
    d0_decl: DeclId,
    d1_decl: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    depth: Int = 0,
) -> ParamExprId:
    """Rewrites De Bruijn `param_index_ref` / `param_index_type` inside
    `type_conforms_to_trait` propositions into exact `param_decl_ref` /
    `param_decl_type` using `d0_decl` (depth 0) and `d1_decl` (depth 1) so
    struct-param and method-param assumptions never collide."""
    if (
        depth > 32
        or not prop.is_valid()
        or Int(prop.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return prop
    match dm.arenas.param_exprs.nodes[Int(prop.raw)]:
        case .type_conforms_to_trait(te, tr):
            var te_c = te
            var tr_c = tr
            var new_te = te_c
            if te_c.is_valid() and Int(te_c.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(te_c.raw)]:
                    case .param_decl_ref(pd_dr, _):
                        var pd_u = unwrap_import_decl_fast(dm, pd_dr)
                        if dm.arenas.decls.is_valid_id(pd_u):
                            var pd_ue = dm.arenas.decls.get_entry(pd_u).copy()
                            if pd_ue.kind == DeclKind.param_decl:
                                var pd_tid_dr = dm.arenas.types.intern(
                                    TypeKind.param_decl_type(pd_u)
                                )
                                new_te = dm.arenas.param_exprs.make_type(
                                    pd_tid_dr
                                )
                            elif pd_ue.kind == DeclKind.alias_decl:
                                var al_tp_dr = dm.arenas.types.intern(
                                    TypeKind.type_projection(
                                        TypeId.INVALID,
                                        pd_u,
                                        ParamExprId.INVALID,
                                    )
                                )
                                var al_p_dr = dm.arenas.param_exprs.intern(
                                    ParamExprNode.type_conforms_to_trait(
                                        dm.arenas.param_exprs.make_type(
                                            al_tp_dr
                                        ),
                                        tr_c,
                                    )
                                )
                                var al_norm_dr = (
                                    _normalize_where_conforms_to_param_decls(
                                        al_p_dr,
                                        d0_decl,
                                        d1_decl,
                                        dm,
                                        diag,
                                        depth + 1,
                                    )
                                )
                                if al_norm_dr != al_p_dr and Int(
                                    al_norm_dr.raw
                                ) < len(dm.arenas.param_exprs.nodes):
                                    if case .type_conforms_to_trait(
                                        al_nte, _
                                    ) = dm.arenas.param_exprs.nodes[
                                        Int(al_norm_dr.raw)
                                    ]:
                                        new_te = al_nte
                    case .param_index_ref(d, idx, _):
                        var pd = _resolve_indexed_param_decl_for_where(
                            d, idx, d0_decl, d1_decl, dm
                        )
                        if dm.arenas.decls.is_valid_id(pd):
                            var pd_tid_ir = dm.arenas.types.intern(
                                TypeKind.param_decl_type(pd)
                            )
                            new_te = dm.arenas.param_exprs.make_type(pd_tid_ir)
                    case .struct_extract_named(_, _, _):
                        var norm_se_c = (
                            _normalize_where_conforms_to_param_decls(
                                te_c, d0_decl, d1_decl, dm, diag, depth + 1
                            )
                        )
                        if norm_se_c != te_c:
                            new_te = norm_se_c
                    case .value(.type_val(tv)) | .type_param(tv, _):
                        var tc = dm.arenas.types.resolve_canonical(tv)
                        if tc.is_valid() and Int(tc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(tc).kind:
                                case .param_index_type(d2, idx2):
                                    var pd2 = (
                                        _resolve_indexed_param_decl_for_where(
                                            d2, idx2, d0_decl, d1_decl, dm
                                        )
                                    )
                                    if dm.arenas.decls.is_valid_id(pd2):
                                        var pd_tid = dm.arenas.types.intern(
                                            TypeKind.param_decl_type(pd2)
                                        )
                                        new_te = (
                                            dm.arenas.param_exprs.make_type(
                                                pd_tid
                                            )
                                        )
                                case .type_projection(_, tp_md_r, tp_arg):
                                    var tp_md = unwrap_import_decl_fast(
                                        dm, tp_md_r
                                    )
                                    var resolved_from_str = False
                                    if (
                                        not dm.arenas.decls.is_valid_id(tp_md)
                                        and tp_arg.is_valid()
                                        and Int(tp_arg.raw)
                                        < len(dm.arenas.param_exprs.nodes)
                                        and dm.arenas.decls.is_valid_id(d1_decl)
                                        and dm.arenas.decls.has_signature(
                                            d1_decl
                                        )
                                    ):
                                        if case .value(.string_val(tp_msym)) = (
                                            dm.arenas.param_exprs.nodes[
                                                Int(tp_arg.raw)
                                            ]
                                        ):
                                            var d1_sig_tp = (
                                                dm.arenas.decls.get_signature(
                                                    d1_decl
                                                ).copy()
                                            )
                                            var d1_pds_tp = (
                                                dm.arenas.decls.decl_ids_view(
                                                    d1_sig_tp.param_decls
                                                )
                                            )
                                            for tpi_w in range(len(d1_pds_tp)):
                                                if (
                                                    dm.arenas.decls.is_valid_id(
                                                        d1_pds_tp[tpi_w]
                                                    )
                                                    and dm.arenas.decls.get_entry(
                                                        d1_pds_tp[tpi_w]
                                                    ).name_sym
                                                    == tp_msym
                                                ):
                                                    tp_md = d1_pds_tp[tpi_w]
                                                    resolved_from_str = True
                                                    break
                                            if (
                                                not resolved_from_str
                                                and d1_sig_tp.members_scope.is_valid()
                                            ):
                                                var mhits_tp = dm.arenas.scopes.lookup_local(
                                                    d1_sig_tp.members_scope,
                                                    tp_msym,
                                                )
                                                if len(mhits_tp) > 0:
                                                    tp_md = (
                                                        unwrap_import_decl_fast(
                                                            dm, mhits_tp[0]
                                                        )
                                                    )
                                                    resolved_from_str = True
                                    if (
                                        not tp_arg.is_valid()
                                        or resolved_from_str
                                    ) and dm.arenas.decls.is_valid_id(tp_md):
                                        var tp_me = dm.arenas.decls.get_entry(
                                            tp_md
                                        ).copy()
                                        if (
                                            tp_me.kind == DeclKind.alias_decl
                                            and not dm.arenas.decls.has_signature(
                                                tp_md
                                            )
                                            and not dm.active_decls.contains(
                                                tp_md
                                            )
                                        ):
                                            try:
                                                _ = dm.resolve_decl_signature(
                                                    diag, tp_md, tp_me.span
                                                )
                                            except:
                                                pass
                                        if tp_me.kind == DeclKind.param_decl:
                                            var pd_tid2 = (
                                                dm.arenas.types.intern(
                                                    TypeKind.param_decl_type(
                                                        tp_md
                                                    )
                                                )
                                            )
                                            new_te = (
                                                dm.arenas.param_exprs.make_type(
                                                    pd_tid2
                                                )
                                            )
                                        elif (
                                            tp_me.kind == DeclKind.alias_decl
                                            and dm.arenas.decls.has_signature(
                                                tp_md
                                            )
                                        ):
                                            var at_r = dm.arenas.types.resolve_canonical(
                                                dm.arenas.decls.get_signature(
                                                    tp_md
                                                ).type_id
                                            )
                                            if at_r.is_valid() and Int(
                                                at_r.raw
                                            ) < Int(dm.arenas.types.count()):
                                                if case .meta_type(am_in) = (
                                                    dm.arenas.types.get(
                                                        at_r
                                                    ).kind
                                                ):
                                                    at_r = dm.arenas.types.resolve_canonical(
                                                        am_in
                                                    )
                                            if (
                                                not at_r.is_valid()
                                                or at_r
                                                == dm.arenas.types.type_type()
                                            ) and dm.arenas.decls.has_body(
                                                tp_md
                                            ):
                                                if case .some(al_cv_w) = (
                                                    dm.arenas.decls.get_body(
                                                        tp_md
                                                    ).comptime_value
                                                ):
                                                    match al_cv_w:
                                                        case (
                                                            .type_val(al_bt_w)
                                                            | .singleton_val(
                                                                al_bt_w
                                                            )
                                                        ):
                                                            var al_bt_c = dm.arenas.types.resolve_canonical(
                                                                al_bt_w
                                                            )
                                                            if (
                                                                al_bt_c.is_valid()
                                                                and al_bt_c
                                                                != dm.arenas.types.type_type()
                                                            ):
                                                                at_r = al_bt_c
                                                        case _:
                                                            pass
                                            if (
                                                (
                                                    not at_r.is_valid()
                                                    or at_r
                                                    == dm.arenas.types.type_type()
                                                )
                                                and tp_me.source_kind
                                                == DeclOriginSource.mojo_source
                                                and dm.arenas.decls.is_valid_id(
                                                    d1_decl
                                                )
                                                and dm.arenas.decls.has_signature(
                                                    d1_decl
                                                )
                                            ):
                                                if case .some(al_ref_w) = (
                                                    dm.decl_ast_ref.find(tp_md)
                                                ):
                                                    if dm.files.has_file(
                                                        al_ref_w[0]
                                                    ):
                                                        var al_ai_w = (
                                                            dm.files.entries[
                                                                Int(
                                                                    al_ref_w[
                                                                        0
                                                                    ].raw
                                                                )
                                                            ].ast_idx
                                                        )
                                                        if (
                                                            al_ai_w
                                                            != 0xFFFF_FFFF
                                                            and Int(al_ai_w)
                                                            < len(dm.files.asts)
                                                        ):
                                                            if case .comptime_decl(
                                                                al_cdi_w
                                                            ) = (
                                                                dm.files.asts[
                                                                    Int(al_ai_w)
                                                                ]
                                                                .get_stmt(
                                                                    al_ref_w[1]
                                                                )
                                                                .kind
                                                            ):
                                                                var al_ie_w = (
                                                                    dm.files.asts[
                                                                        Int(
                                                                            al_ai_w
                                                                        )
                                                                    ]
                                                                    .get_comptime_decl(
                                                                        al_cdi_w
                                                                    )
                                                                    .init_expr
                                                                )
                                                                if (
                                                                    al_ie_w.is_valid()
                                                                ):
                                                                    var al_iu_w = dm.files.asts[
                                                                        Int(
                                                                            al_ai_w
                                                                        )
                                                                    ].unwrap_parens(
                                                                        al_ie_w
                                                                    )
                                                                    if (
                                                                        al_iu_w.is_valid()
                                                                    ):
                                                                        var target_psym_w: UInt32 = (
                                                                            0
                                                                        )
                                                                        match dm.files.asts[
                                                                            Int(
                                                                                al_ai_w
                                                                            )
                                                                        ].get_expr(
                                                                            al_iu_w
                                                                        ).kind:
                                                                            case .attr_ref(
                                                                                _,
                                                                                ams_w,
                                                                                _,
                                                                            ):
                                                                                target_psym_w = ams_w
                                                                            case .decl_ref(
                                                                                drs_w,
                                                                                _,
                                                                            ):
                                                                                target_psym_w = drs_w
                                                                            case _:
                                                                                pass
                                                                        if (
                                                                            target_psym_w
                                                                            != 0
                                                                        ):
                                                                            var d1_pds_w = dm.arenas.decls.decl_ids_view(
                                                                                dm.arenas.decls.get_signature(
                                                                                    d1_decl
                                                                                ).param_decls
                                                                            )
                                                                            var found_dpd_w = (
                                                                                DeclId.INVALID
                                                                            )
                                                                            for dp_i in range(
                                                                                len(
                                                                                    d1_pds_w
                                                                                )
                                                                            ):
                                                                                var dpd_w = d1_pds_w[
                                                                                    dp_i
                                                                                ]
                                                                                if (
                                                                                    dm.arenas.decls.is_valid_id(
                                                                                        dpd_w
                                                                                    )
                                                                                    and dm.arenas.decls.get_entry(
                                                                                        dpd_w
                                                                                    ).name_sym
                                                                                    == target_psym_w
                                                                                ):
                                                                                    found_dpd_w = dpd_w
                                                                                    break
                                                                            if dm.arenas.decls.is_valid_id(
                                                                                found_dpd_w
                                                                            ):
                                                                                at_r = dm.arenas.types.intern(
                                                                                    TypeKind.param_decl_type(
                                                                                        found_dpd_w
                                                                                    )
                                                                                )
                                            if (
                                                at_r.is_valid()
                                                and at_r
                                                != dm.arenas.types.type_type()
                                                and Int(at_r.raw)
                                                < Int(dm.arenas.types.count())
                                            ):
                                                if case .type_projection(
                                                    _, amd2, amd2_pe
                                                ) = dm.arenas.types.get(
                                                    at_r
                                                ).kind:
                                                    var amd2_u = (
                                                        unwrap_import_decl_fast(
                                                            dm, amd2
                                                        )
                                                    )
                                                    if (
                                                        dm.arenas.decls.is_valid_id(
                                                            amd2_u
                                                        )
                                                        and dm.arenas.decls.get_entry(
                                                            amd2_u
                                                        ).kind
                                                        == DeclKind.param_decl
                                                    ):
                                                        at_r = dm.arenas.types.intern(
                                                            TypeKind.param_decl_type(
                                                                amd2_u
                                                            )
                                                        )
                                                    elif (
                                                        not dm.arenas.decls.is_valid_id(
                                                            amd2_u
                                                        )
                                                        and amd2_pe.is_valid()
                                                        and Int(amd2_pe.raw)
                                                        < len(
                                                            dm.arenas.param_exprs.nodes
                                                        )
                                                        and dm.arenas.decls.is_valid_id(
                                                            d1_decl
                                                        )
                                                        and dm.arenas.decls.has_signature(
                                                            d1_decl
                                                        )
                                                    ):
                                                        if case .value(
                                                            .string_val(
                                                                amd2_msym
                                                            )
                                                        ) = dm.arenas.param_exprs.nodes[
                                                            Int(amd2_pe.raw)
                                                        ]:
                                                            var d1_pds_a2 = dm.arenas.decls.decl_ids_view(
                                                                dm.arenas.decls.get_signature(
                                                                    d1_decl
                                                                ).param_decls
                                                            )
                                                            for a2i in range(
                                                                len(d1_pds_a2)
                                                            ):
                                                                if (
                                                                    dm.arenas.decls.is_valid_id(
                                                                        d1_pds_a2[
                                                                            a2i
                                                                        ]
                                                                    )
                                                                    and dm.arenas.decls.get_entry(
                                                                        d1_pds_a2[
                                                                            a2i
                                                                        ]
                                                                    ).name_sym
                                                                    == amd2_msym
                                                                ):
                                                                    at_r = dm.arenas.types.intern(
                                                                        TypeKind.param_decl_type(
                                                                            d1_pds_a2[
                                                                                a2i
                                                                            ]
                                                                        )
                                                                    )
                                                                    break
                                                elif case .param_index_type(
                                                    ad3, aidx3
                                                ) = dm.arenas.types.get(
                                                    at_r
                                                ).kind:
                                                    var apd3 = _resolve_indexed_param_decl_for_where(
                                                        ad3,
                                                        aidx3,
                                                        d1_decl,
                                                        DeclId.INVALID,
                                                        dm,
                                                    )
                                                    if dm.arenas.decls.is_valid_id(
                                                        apd3
                                                    ):
                                                        at_r = dm.arenas.types.intern(
                                                            TypeKind.param_decl_type(
                                                                apd3
                                                            )
                                                        )
                                                if (
                                                    at_r != tc
                                                    and at_r
                                                    != dm.arenas.types.type_type()
                                                ):
                                                    new_te = dm.arenas.param_exprs.make_type(
                                                        at_r
                                                    )
                                case .struct_type(st_sd, st_psp):
                                    var st_sd_v = st_sd
                                    var st_psp_v = st_psp
                                    if not st_psp_v.is_empty():
                                        var st_pv = (
                                            dm.arenas.types.param_slice_view(
                                                st_psp_v
                                            )
                                        )
                                        var st_snap = List[ParamExprId](
                                            capacity=len(st_pv)
                                        )
                                        for sti in range(len(st_pv)):
                                            st_snap.append(st_pv[sti])
                                        var st_args = List[ParamExprId](
                                            capacity=len(st_snap)
                                        )
                                        var st_changed = False
                                        for sti in range(len(st_snap)):
                                            var cur_sp = st_snap[sti]
                                            var n_sp = _normalize_where_conforms_to_param_decls(
                                                cur_sp,
                                                d0_decl,
                                                d1_decl,
                                                dm,
                                                diag,
                                                depth + 1,
                                            )
                                            if n_sp != cur_sp:
                                                st_changed = True
                                            st_args.append(n_sp)
                                        var raw_st_sp = (
                                            dm.arenas.types.intern_param_slice(
                                                ImmSpan(st_args)
                                            ) if st_changed else st_psp_v
                                        )
                                        var pack_st_sp = normalize_variadic_struct_pspan_for_decl(
                                            st_sd_v, raw_st_sp, dm
                                        )
                                        if st_changed or pack_st_sp != st_psp_v:
                                            var n_st = dm.arenas.types.intern(
                                                TypeKind.struct_type(
                                                    st_sd_v,
                                                    pack_st_sp,
                                                )
                                            )
                                            new_te = (
                                                dm.arenas.param_exprs.make_type(
                                                    n_st
                                                )
                                            )
                                case _:
                                    pass
                    case _:
                        pass
            if new_te != te_c:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.type_conforms_to_trait(new_te, tr_c)
                )
            return prop
        case .unpacked(unp_in):
            var unp_in_c = unp_in
            var n_unp = _normalize_where_conforms_to_param_decls(
                unp_in_c, d0_decl, d1_decl, dm, diag, depth + 1
            )
            if n_unp != unp_in_c:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.unpacked(n_unp)
                )
            return prop
        case .value(.type_val(tv_w)):
            var tv_wc = pre_align_param(tv_w, dm.arenas.types)
            if tv_wc.is_valid() and Int(tv_wc.raw) < Int(
                dm.arenas.types.count()
            ):
                var tv_tp_md = DeclId.INVALID
                var tv_has_pi = False
                var tv_pi_d: UInt16 = 0
                var tv_pi_i: UInt16 = 0
                match dm.arenas.types.get(tv_wc).kind:
                    case .type_projection(_, tp_md_w, _):
                        tv_tp_md = tp_md_w
                    case .param_index_type(pi_d_w, pi_i_w):
                        tv_has_pi = True
                        tv_pi_d = pi_d_w
                        tv_pi_i = pi_i_w
                    case _:
                        pass
                if tv_tp_md.is_valid():
                    var tp_md_wu = unwrap_import_decl_fast(dm, tv_tp_md)
                    if (
                        dm.arenas.decls.is_valid_id(tp_md_wu)
                        and dm.arenas.decls.get_entry(tp_md_wu).kind
                        == DeclKind.param_decl
                    ):
                        var pd_t_w = dm.arenas.types.type_type()
                        if dm.arenas.decls.has_signature(tp_md_wu):
                            var st_w = dm.arenas.decls.get_signature(
                                tp_md_wu
                            ).type_id
                            if st_w.is_valid():
                                pd_t_w = st_w
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(tp_md_wu, pd_t_w)
                        )
                elif tv_has_pi:
                    var pd_pi_w = _resolve_indexed_param_decl_for_where(
                        tv_pi_d, tv_pi_i, d0_decl, d1_decl, dm
                    )
                    if dm.arenas.decls.is_valid_id(pd_pi_w):
                        var pd_t_w2 = dm.arenas.types.type_type()
                        if dm.arenas.decls.has_signature(pd_pi_w):
                            var st_w2 = dm.arenas.decls.get_signature(
                                pd_pi_w
                            ).type_id
                            if st_w2.is_valid():
                                pd_t_w2 = st_w2
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(pd_pi_w, pd_t_w2)
                        )
            return prop
        case .value(.symbolic_param_expr(spe_in)):
            var spe_in_c = spe_in
            var n_spe = _normalize_where_conforms_to_param_decls(
                spe_in_c, d0_decl, d1_decl, dm, diag, depth + 1
            )
            if n_spe != spe_in_c:
                return n_spe
            return prop
        case .struct_extract_named(sen_in, sen_sym, sen_rt):
            var sen_in_v = sen_in
            var sen_sym_v = sen_sym
            var sen_rt_v = sen_rt
            var sen_is_self_d1 = False
            var sen_param_pd = DeclId.INVALID
            if not sen_in_v.is_valid():
                sen_is_self_d1 = True
            elif Int(sen_in_v.raw) < len(dm.arenas.param_exprs.nodes):
                match dm.arenas.param_exprs.nodes[Int(sen_in_v.raw)]:
                    case .param_decl_ref(spd_s, _):
                        var spd_su = unwrap_import_decl_fast(dm, spd_s)
                        if dm.arenas.decls.is_valid_id(spd_su):
                            var spd_se = dm.arenas.decls.get_entry(
                                spd_su
                            ).copy()
                            if (
                                spd_su == d1_decl
                                or spd_se.name_sym
                                == StringInterner.SYM_SELF_TYPE
                            ):
                                sen_is_self_d1 = True
                            elif spd_se.kind == DeclKind.param_decl:
                                sen_param_pd = spd_su
                    case .value(.type_val(stv_s)) | .type_param(stv_s, _):
                        var stv_c = dm.arenas.types.resolve_canonical(stv_s)
                        if stv_c.is_valid() and Int(stv_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(stv_c).kind:
                                case .struct_type(ssd_s, _):
                                    if (
                                        unwrap_import_decl_fast(dm, ssd_s)
                                        == d1_decl
                                    ):
                                        sen_is_self_d1 = True
                                case .trait_type(str_s):
                                    if str_s.is_valid() and Int(
                                        str_s.raw
                                    ) < len(dm.arenas.traits._nodes):
                                        if (
                                            unwrap_import_decl_fast(
                                                dm,
                                                dm.arenas.traits.get(
                                                    str_s
                                                ).decl,
                                            )
                                            == d1_decl
                                        ):
                                            sen_is_self_d1 = True
                                case .param_decl_type(spdt_s):
                                    var spdt_u = unwrap_import_decl_fast(
                                        dm, spdt_s
                                    )
                                    if dm.arenas.decls.is_valid_id(spdt_u):
                                        if (
                                            dm.arenas.decls.get_entry(
                                                spdt_u
                                            ).name_sym
                                            == StringInterner.SYM_SELF_TYPE
                                        ):
                                            sen_is_self_d1 = True
                                        else:
                                            sen_param_pd = spdt_u
                                case _:
                                    pass
                    case _:
                        pass
            if (
                sen_is_self_d1
                and dm.arenas.decls.is_valid_id(d1_decl)
                and dm.arenas.decls.has_signature(d1_decl)
                and sen_sym_v != 0
            ):
                var d1_sig_sen = dm.arenas.decls.get_signature(d1_decl).copy()
                var d1_pds = dm.arenas.decls.decl_ids_view(
                    d1_sig_sen.param_decls
                )
                for pdi in range(len(d1_pds)):
                    if (
                        dm.arenas.decls.is_valid_id(d1_pds[pdi])
                        and dm.arenas.decls.get_entry(d1_pds[pdi]).name_sym
                        == sen_sym_v
                    ):
                        var pd_d_s = d1_pds[pdi]
                        var pd_t_s = dm.arenas.types.type_type()
                        if dm.arenas.decls.has_signature(pd_d_s):
                            var st_p = dm.arenas.decls.get_signature(
                                pd_d_s
                            ).type_id
                            if st_p.is_valid():
                                pd_t_s = st_p
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(pd_d_s, pd_t_s)
                        )
                var found_md_sen = DeclId.INVALID
                var tr_bfs_s: List[DeclId] = [d1_decl]
                var tr_seen_s = Set[DeclId]()
                var tr_bi = 0
                while tr_bi < len(tr_bfs_s) and tr_bi < 16:
                    var cur_td_s = unwrap_import_decl_fast(dm, tr_bfs_s[tr_bi])
                    tr_bi += 1
                    if not dm.arenas.decls.is_valid_id(cur_td_s) or (
                        cur_td_s in tr_seen_s
                    ):
                        continue
                    tr_seen_s.add(cur_td_s)
                    if not dm.arenas.decls.has_signature(cur_td_s):
                        continue
                    var csig_s = dm.arenas.decls.get_signature(cur_td_s).copy()
                    if csig_s.members_scope.is_valid():
                        var mhits_sen = dm.arenas.scopes.lookup_local(
                            csig_s.members_scope, sen_sym_v
                        )
                        if len(mhits_sen) > 0:
                            var md_c = unwrap_import_decl_fast(dm, mhits_sen[0])
                            if (
                                dm.arenas.decls.is_valid_id(md_c)
                                and dm.arenas.decls.get_entry(md_c).kind
                                == DeclKind.alias_decl
                            ):
                                found_md_sen = md_c
                                break
                    var cconfs_s = dm.arenas.decls.conformance_specs_view(
                        csig_s.conformances
                    )
                    for cci in range(len(cconfs_s)):
                        var cctr = cconfs_s[cci].trait_ref
                        if cctr.is_valid() and Int(cctr.raw) < len(
                            dm.arenas.traits._nodes
                        ):
                            tr_bfs_s.append(dm.arenas.traits.get(cctr).decl)
                if dm.arenas.decls.is_valid_id(found_md_sen):
                    var tp_sen = dm.arenas.types.intern(
                        TypeKind.type_projection(
                            TypeId.INVALID,
                            found_md_sen,
                            ParamExprId.INVALID,
                        )
                    )
                    var tp_sen_pe = dm.arenas.param_exprs.make_type(tp_sen)
                    var norm_al_p = _normalize_where_conforms_to_param_decls(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.type_conforms_to_trait(
                                tp_sen_pe,
                                TraitRefId.INVALID,
                            )
                        ),
                        d0_decl,
                        d1_decl,
                        dm,
                        diag,
                        depth + 1,
                    )
                    if norm_al_p.is_valid() and Int(norm_al_p.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .type_conforms_to_trait(
                            al_nte_s, _
                        ) = dm.arenas.param_exprs.nodes[Int(norm_al_p.raw)]:
                            var al_nte_sc = al_nte_s
                            if al_nte_sc != tp_sen_pe:
                                return al_nte_sc
                    return tp_sen_pe
            elif dm.arenas.decls.is_valid_id(sen_param_pd) and sen_sym_v != 0:
                if dm.arenas.decls.has_signature(sen_param_pd):
                    var pbt_s = dm.arenas.types.resolve_canonical(
                        dm.arenas.decls.get_signature(sen_param_pd).type_id
                    )
                    var p_tr_q = List[DeclId]()
                    if pbt_s.is_valid() and Int(pbt_s.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(pbt_s).kind:
                            case .trait_type(ptr_s):
                                if ptr_s.is_valid() and Int(ptr_s.raw) < len(
                                    dm.arenas.traits._nodes
                                ):
                                    p_tr_q.append(
                                        dm.arenas.traits.get(ptr_s).decl
                                    )
                            case .trait_intersection(ptsp_s):
                                var ptv = dm.arenas.types.trait_ref_slice_view(
                                    ptsp_s
                                )
                                for pti in range(len(ptv)):
                                    if ptv[pti].is_valid() and Int(
                                        ptv[pti].raw
                                    ) < len(dm.arenas.traits._nodes):
                                        p_tr_q.append(
                                            dm.arenas.traits.get(ptv[pti]).decl
                                        )
                            case _:
                                pass
                    var p_seen = Set[DeclId]()
                    var p_qi = 0
                    while p_qi < len(p_tr_q) and p_qi < 16:
                        var cur_ptd = unwrap_import_decl_fast(dm, p_tr_q[p_qi])
                        p_qi += 1
                        if not dm.arenas.decls.is_valid_id(cur_ptd) or (
                            cur_ptd in p_seen
                        ):
                            continue
                        p_seen.add(cur_ptd)
                        if not dm.arenas.decls.has_signature(cur_ptd):
                            continue
                        var ptsig = dm.arenas.decls.get_signature(
                            cur_ptd
                        ).copy()
                        if ptsig.members_scope.is_valid():
                            var phits = dm.arenas.scopes.lookup_local(
                                ptsig.members_scope, sen_sym_v
                            )
                            if len(phits) > 0:
                                var pmd = unwrap_import_decl_fast(dm, phits[0])
                                if (
                                    dm.arenas.decls.is_valid_id(pmd)
                                    and dm.arenas.decls.get_entry(pmd).kind
                                    == DeclKind.alias_decl
                                ):
                                    var pbase_t = dm.arenas.types.intern(
                                        TypeKind.param_decl_type(sen_param_pd)
                                    )
                                    return dm.arenas.param_exprs.make_type(
                                        dm.arenas.types.intern(
                                            TypeKind.type_projection(
                                                pbase_t,
                                                pmd,
                                                ParamExprId.INVALID,
                                            )
                                        )
                                    )
                        var ptconfs = dm.arenas.decls.conformance_specs_view(
                            ptsig.conformances
                        )
                        for pci in range(len(ptconfs)):
                            var pctr = ptconfs[pci].trait_ref
                            if pctr.is_valid() and Int(pctr.raw) < len(
                                dm.arenas.traits._nodes
                            ):
                                p_tr_q.append(dm.arenas.traits.get(pctr).decl)
            var n_sen_in = _normalize_where_conforms_to_param_decls(
                sen_in_v, d0_decl, d1_decl, dm, diag, depth + 1
            )
            if n_sen_in != sen_in_v:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.struct_extract_named(
                        n_sen_in, sen_sym_v, sen_rt_v
                    )
                )
            return prop
        case .struct_extract(se_in, se_idx, se_rt):
            var se_in_v = se_in
            var se_idx_v = se_idx
            var se_rt_v = se_rt
            var n_se_in = _normalize_where_conforms_to_param_decls(
                se_in_v, d0_decl, d1_decl, dm, diag, depth + 1
            )
            if n_se_in.is_valid() and Int(n_se_in.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.struct_val(_, se_sv_sp)) = (
                    dm.arenas.param_exprs.nodes[Int(n_se_in.raw)]
                ):
                    var se_sv_v = dm.arenas.param_exprs.args_view(se_sv_sp)
                    if Int(se_idx_v) < len(se_sv_v):
                        return se_sv_v[Int(se_idx_v)]
            if n_se_in != se_in_v:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.struct_extract(n_se_in, se_idx_v, se_rt_v)
                )
            return prop
        case .param_list_size(pls_in):
            var pls_in_v = pls_in
            var n_pls = _normalize_where_conforms_to_param_decls(
                pls_in_v, d0_decl, d1_decl, dm, diag, depth + 1
            )
            if n_pls.is_valid() and Int(n_pls.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .unpacked(u_pls) = dm.arenas.param_exprs.nodes[
                    Int(n_pls.raw)
                ]:
                    n_pls = u_pls
            if n_pls != pls_in_v:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.param_list_size(n_pls)
                )
            return prop
        case .param_list_get(plg_b, plg_i, plg_rt):
            var plg_b_v = plg_b
            var plg_i_v = plg_i
            var plg_rt_v = plg_rt
            var n_plg_b = _normalize_where_conforms_to_param_decls(
                plg_b_v, d0_decl, d1_decl, dm, diag, depth + 1
            )
            var n_plg_i = _normalize_where_conforms_to_param_decls(
                plg_i_v, d0_decl, d1_decl, dm, diag, depth + 1
            )
            if n_plg_b != plg_b_v or n_plg_i != plg_i_v:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.param_list_get(n_plg_b, n_plg_i, plg_rt_v)
                )
            return prop
        case .param_list_concat(plc_sp, plc_rt):
            var plc_rt_v = plc_rt
            var plc_els = dm.arenas.param_exprs._snapshot_args(plc_sp)
            var n_plc = List[ParamExprId](capacity=len(plc_els))
            var plc_ch = False
            for pi_c in range(len(plc_els)):
                var np_c = _normalize_where_conforms_to_param_decls(
                    plc_els[pi_c], d0_decl, d1_decl, dm, diag, depth + 1
                )
                if np_c.is_valid() and Int(np_c.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .unpacked(unp_plc) = dm.arenas.param_exprs.nodes[
                        Int(np_c.raw)
                    ]:
                        np_c = unp_plc
                if np_c != plc_els[pi_c]:
                    plc_ch = True
                n_plc.append(np_c)
            if len(n_plc) == 1:
                return n_plc[0]
            var canon_plc_rt = dm.arenas.types.type_type()
            if plc_ch or plc_rt_v != canon_plc_rt:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.param_list_concat(
                        dm.arenas.param_exprs.push_args(ImmSpan(n_plc)),
                        canon_plc_rt,
                    )
                )
            return prop
        case .value(.struct_val(sv_t, sv_sp)):
            var sv_t_v = sv_t
            var sv_els = dm.arenas.param_exprs._snapshot_args(sv_sp)
            var n_sv = List[ParamExprId](capacity=len(sv_els))
            var sv_ch = False
            for svi in range(len(sv_els)):
                var nse = _normalize_where_conforms_to_param_decls(
                    sv_els[svi], d0_decl, d1_decl, dm, diag, depth + 1
                )
                if nse != sv_els[svi]:
                    sv_ch = True
                n_sv.append(nse)
            if sv_ch:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(
                        PValue.struct_val(
                            sv_t_v,
                            dm.arenas.param_exprs.push_args(ImmSpan(n_sv)),
                        )
                    )
                )
            return prop
        case .value(.param_list_val(pl_et, pl_sp)):
            var pl_et_v = pl_et
            var pl_els = dm.arenas.param_exprs._snapshot_args(pl_sp)
            var n_els = List[ParamExprId](capacity=len(pl_els))
            var pl_ch = False
            for pli in range(len(pl_els)):
                var ne = _normalize_where_conforms_to_param_decls(
                    pl_els[pli], d0_decl, d1_decl, dm, diag, depth + 1
                )
                if ne != pl_els[pli]:
                    pl_ch = True
                n_els.append(ne)
            if (
                len(n_els) == 1
                and n_els[0].is_valid()
                and Int(n_els[0].raw) < len(dm.arenas.param_exprs.nodes)
            ):
                match dm.arenas.param_exprs.nodes[Int(n_els[0].raw)]:
                    case .unpacked(unp_pl0):
                        return unp_pl0
                    case .param_decl_ref(pd_pl0, pt_pl0):
                        var pd_pl0u = unwrap_import_decl_fast(dm, pd_pl0)
                        var is_v_pl0 = pd_pl0u in dm.variadic_param_decls
                        if not is_v_pl0 and pt_pl0.is_valid():
                            var pt_pl0c = dm.arenas.types.resolve_canonical(
                                pt_pl0
                            )
                            if pt_pl0c.is_valid() and Int(pt_pl0c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .param_list_type(_) = (
                                    dm.arenas.types.get(pt_pl0c).kind
                                ):
                                    is_v_pl0 = True
                        if is_v_pl0:
                            return n_els[0]
                    case .value(.type_val(tv_pl0)) | .type_param(tv_pl0, _):
                        var tv_pl0c = dm.arenas.types.resolve_canonical(tv_pl0)
                        if tv_pl0c.is_valid() and Int(tv_pl0c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .param_decl_type(pdt_pl0) = (
                                dm.arenas.types.get(tv_pl0c).kind
                            ):
                                var pdt_pl0u = unwrap_import_decl_fast(
                                    dm, pdt_pl0
                                )
                                if pdt_pl0u in dm.variadic_param_decls:
                                    var pdt_t0 = dm.arenas.decls.get_signature(
                                        pdt_pl0u
                                    ).type_id if dm.arenas.decls.has_signature(
                                        pdt_pl0u
                                    ) else dm.arenas.types.type_type()
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.param_decl_ref(
                                            pdt_pl0u, pdt_t0
                                        )
                                    )
                    case _:
                        pass
            var canon_pl_et = dm.arenas.types.type_type()
            if pl_ch or pl_et_v != canon_pl_et:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(
                        PValue.param_list_val(
                            canon_pl_et,
                            dm.arenas.param_exprs.push_args(ImmSpan(n_els)),
                        )
                    )
                )
            return prop
        case .param_decl_ref(pd_ref, ty_ref):
            var pd_u = unwrap_import_decl_fast(dm, pd_ref)
            if dm.arenas.decls.is_valid_id(
                pd_u
            ) and dm.arenas.decls.has_signature(pd_u):
                var sig_t_r = dm.arenas.decls.get_signature(pd_u).type_id
                if sig_t_r.is_valid() and (pd_u != pd_ref or sig_t_r != ty_ref):
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(pd_u, sig_t_r)
                    )
            return prop
        case .param_index_ref(d, idx, ty):
            var pd = _resolve_indexed_param_decl_for_where(
                d, idx, d0_decl, d1_decl, dm
            )
            if dm.arenas.decls.is_valid_id(pd):
                var pd_ty = ty
                if dm.arenas.decls.has_signature(pd):
                    var sig_t = dm.arenas.decls.get_signature(pd).type_id
                    if sig_t.is_valid():
                        pd_ty = sig_t
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(pd, pd_ty)
                )
            return prop
        case .value(.type_val(tv)) | .type_param(tv, _):
            var tc = dm.arenas.types.resolve_canonical(tv)
            if tc.is_valid() and Int(tc.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(tc).kind:
                    case .param_index_type(d2, idx2):
                        var pd2 = _resolve_indexed_param_decl_for_where(
                            d2, idx2, d0_decl, d1_decl, dm
                        )
                        if dm.arenas.decls.is_valid_id(pd2):
                            var pd_tid = dm.arenas.types.intern(
                                TypeKind.param_decl_type(pd2)
                            )
                            return dm.arenas.param_exprs.make_type(pd_tid)
                    case .type_projection(tp_base2, tp_md2_r, tp_arg2):
                        var tp_base2_v = tp_base2
                        var tp_md2 = unwrap_import_decl_fast(dm, tp_md2_r)
                        var tp_arg2_v = tp_arg2
                        if (
                            not dm.arenas.decls.is_valid_id(tp_md2)
                            and tp_arg2_v.is_valid()
                            and Int(tp_arg2_v.raw)
                            < len(dm.arenas.param_exprs.nodes)
                        ):
                            if case .value(.string_val(msym_tp2)) = (
                                dm.arenas.param_exprs.nodes[Int(tp_arg2_v.raw)]
                            ):
                                var tp_tr_q = List[DeclId]()
                                var tp_b_chk = dm.arenas.types.resolve_canonical(
                                    tp_base2_v
                                ) if tp_base2_v.is_valid() else TypeId.INVALID
                                if (
                                    not tp_b_chk.is_valid()
                                    and dm.arenas.decls.is_valid_id(d1_decl)
                                ):
                                    tp_tr_q.append(d1_decl)
                                elif tp_b_chk.is_valid() and Int(
                                    tp_b_chk.raw
                                ) < Int(dm.arenas.types.count()):
                                    match dm.arenas.types.get(tp_b_chk).kind:
                                        case .struct_type(tpsd2, _):
                                            tp_tr_q.append(tpsd2)
                                        case .trait_type(tptr2):
                                            if tptr2.is_valid() and Int(
                                                tptr2.raw
                                            ) < len(dm.arenas.traits._nodes):
                                                tp_tr_q.append(
                                                    dm.arenas.traits.get(
                                                        tptr2
                                                    ).decl
                                                )
                                        case .param_decl_type(tppd2):
                                            var tppd2_u = (
                                                unwrap_import_decl_fast(
                                                    dm, tppd2
                                                )
                                            )
                                            if dm.arenas.decls.is_valid_id(
                                                tppd2_u
                                            ):
                                                if dm.arenas.decls.get_entry(
                                                    tppd2_u
                                                ).name_sym == StringInterner.SYM_SELF_TYPE and dm.arenas.decls.is_valid_id(
                                                    d1_decl
                                                ):
                                                    tp_tr_q.append(d1_decl)
                                                elif dm.arenas.decls.has_signature(
                                                    tppd2_u
                                                ):
                                                    var tpp_bt = dm.arenas.types.resolve_canonical(
                                                        dm.arenas.decls.get_signature(
                                                            tppd2_u
                                                        ).type_id
                                                    )
                                                    if tpp_bt.is_valid() and Int(
                                                        tpp_bt.raw
                                                    ) < Int(
                                                        dm.arenas.types.count()
                                                    ):
                                                        match dm.arenas.types.get(
                                                            tpp_bt
                                                        ).kind:
                                                            case .trait_type(
                                                                tptr3
                                                            ):
                                                                if tptr3.is_valid() and Int(
                                                                    tptr3.raw
                                                                ) < len(
                                                                    dm.arenas.traits._nodes
                                                                ):
                                                                    tp_tr_q.append(
                                                                        dm.arenas.traits.get(
                                                                            tptr3
                                                                        ).decl
                                                                    )
                                                            case .trait_intersection(
                                                                tptsp3
                                                            ):
                                                                var tptv3 = dm.arenas.types.trait_ref_slice_view(
                                                                    tptsp3
                                                                )
                                                                for (
                                                                    tpi3
                                                                ) in range(
                                                                    len(tptv3)
                                                                ):
                                                                    if tptv3[
                                                                        tpi3
                                                                    ].is_valid() and Int(
                                                                        tptv3[
                                                                            tpi3
                                                                        ].raw
                                                                    ) < len(
                                                                        dm.arenas.traits._nodes
                                                                    ):
                                                                        tp_tr_q.append(
                                                                            dm.arenas.traits.get(
                                                                                tptv3[
                                                                                    tpi3
                                                                                ]
                                                                            ).decl
                                                                        )
                                                            case _:
                                                                pass
                                        case _:
                                            pass
                                var tp_seen2 = Set[DeclId]()
                                var tp_qi2 = 0
                                while tp_qi2 < len(tp_tr_q) and tp_qi2 < 16:
                                    var cur_tpd = unwrap_import_decl_fast(
                                        dm, tp_tr_q[tp_qi2]
                                    )
                                    tp_qi2 += 1
                                    if not dm.arenas.decls.is_valid_id(
                                        cur_tpd
                                    ) or (cur_tpd in tp_seen2):
                                        continue
                                    tp_seen2.add(cur_tpd)
                                    if not dm.arenas.decls.has_signature(
                                        cur_tpd
                                    ):
                                        continue
                                    var ctsig2 = dm.arenas.decls.get_signature(
                                        cur_tpd
                                    ).copy()
                                    if ctsig2.members_scope.is_valid():
                                        var cthits2 = (
                                            dm.arenas.scopes.lookup_local(
                                                ctsig2.members_scope, msym_tp2
                                            )
                                        )
                                        if len(cthits2) > 0:
                                            var ctmd2 = unwrap_import_decl_fast(
                                                dm, cthits2[0]
                                            )
                                            if (
                                                dm.arenas.decls.is_valid_id(
                                                    ctmd2
                                                )
                                                and dm.arenas.decls.get_entry(
                                                    ctmd2
                                                ).kind
                                                == DeclKind.alias_decl
                                            ):
                                                tp_md2 = ctmd2
                                                tp_arg2_v = ParamExprId.INVALID
                                                break
                                    var ctconfs2 = (
                                        dm.arenas.decls.conformance_specs_view(
                                            ctsig2.conformances
                                        )
                                    )
                                    for ctci2 in range(len(ctconfs2)):
                                        var cttr2 = ctconfs2[ctci2].trait_ref
                                        if cttr2.is_valid() and Int(
                                            cttr2.raw
                                        ) < len(dm.arenas.traits._nodes):
                                            tp_tr_q.append(
                                                dm.arenas.traits.get(cttr2).decl
                                            )
                        if (
                            not tp_arg2_v.is_valid()
                            and dm.arenas.decls.is_valid_id(tp_md2)
                        ):
                            var tp_me2 = dm.arenas.decls.get_entry(
                                tp_md2
                            ).copy()
                            if tp_me2.kind == DeclKind.param_decl:
                                var pd_tid3 = dm.arenas.types.intern(
                                    TypeKind.param_decl_type(tp_md2)
                                )
                                return dm.arenas.param_exprs.make_type(pd_tid3)
                            if tp_me2.kind == DeclKind.alias_decl:
                                var base_is_self_d1 = not tp_base2_v.is_valid()
                                if (
                                    not base_is_self_d1
                                    and dm.arenas.decls.is_valid_id(d1_decl)
                                ):
                                    var tbc2 = (
                                        dm.arenas.types.resolve_canonical(
                                            tp_base2_v
                                        )
                                    )
                                    if tbc2.is_valid() and Int(tbc2.raw) < Int(
                                        dm.arenas.types.count()
                                    ):
                                        match dm.arenas.types.get(tbc2).kind:
                                            case .struct_type(bsd2, _):
                                                if (
                                                    unwrap_import_decl_fast(
                                                        dm, bsd2
                                                    )
                                                    == d1_decl
                                                ):
                                                    base_is_self_d1 = True
                                            case .trait_type(btr2):
                                                if btr2.is_valid() and Int(
                                                    btr2.raw
                                                ) < len(
                                                    dm.arenas.traits._nodes
                                                ):
                                                    var btr2_d = unwrap_import_decl_fast(
                                                        dm,
                                                        dm.arenas.traits.get(
                                                            btr2
                                                        ).decl,
                                                    )
                                                    if btr2_d == d1_decl:
                                                        base_is_self_d1 = True
                                                    elif (
                                                        dm.arenas.decls.is_valid_id(
                                                            btr2_d
                                                        )
                                                        and dm.arenas.decls.is_valid_id(
                                                            d1_decl
                                                        )
                                                        and dm.arenas.decls.get_entry(
                                                            d1_decl
                                                        ).kind
                                                        == DeclKind.trait_decl
                                                    ):
                                                        var anc_q: List[
                                                            DeclId
                                                        ] = [d1_decl]
                                                        var anc_seen = Set[
                                                            DeclId
                                                        ]()
                                                        var anc_i = 0
                                                        while (
                                                            anc_i < len(anc_q)
                                                            and anc_i < 16
                                                        ):
                                                            var cur_anc = unwrap_import_decl_fast(
                                                                dm, anc_q[anc_i]
                                                            )
                                                            anc_i += 1
                                                            if (
                                                                cur_anc
                                                                == btr2_d
                                                            ):
                                                                base_is_self_d1 = (
                                                                    True
                                                                )
                                                                break
                                                            if not dm.arenas.decls.is_valid_id(
                                                                cur_anc
                                                            ) or (
                                                                cur_anc
                                                                in anc_seen
                                                            ):
                                                                continue
                                                            anc_seen.add(
                                                                cur_anc
                                                            )
                                                            if not dm.arenas.decls.has_signature(
                                                                cur_anc
                                                            ):
                                                                continue
                                                            var acs = dm.arenas.decls.conformance_specs_view(
                                                                dm.arenas.decls.get_signature(
                                                                    cur_anc
                                                                ).conformances
                                                            )
                                                            for aci in range(
                                                                len(acs)
                                                            ):
                                                                var actr = acs[
                                                                    aci
                                                                ].trait_ref
                                                                if actr.is_valid() and Int(
                                                                    actr.raw
                                                                ) < len(
                                                                    dm.arenas.traits._nodes
                                                                ):
                                                                    anc_q.append(
                                                                        dm.arenas.traits.get(
                                                                            actr
                                                                        ).decl
                                                                    )
                                            case .param_decl_type(bpdt2):
                                                var bpdt2_u = (
                                                    unwrap_import_decl_fast(
                                                        dm, bpdt2
                                                    )
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    bpdt2_u
                                                ):
                                                    if (
                                                        dm.arenas.decls.get_entry(
                                                            bpdt2_u
                                                        ).name_sym
                                                        == StringInterner.SYM_SELF_TYPE
                                                    ):
                                                        base_is_self_d1 = True
                                            case .param_index_type(
                                                bpi_d2, bpi_i2
                                            ):
                                                var bpd_r = _resolve_indexed_param_decl_for_where(
                                                    bpi_d2,
                                                    bpi_i2,
                                                    d0_decl,
                                                    d1_decl,
                                                    dm,
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    bpd_r
                                                ):
                                                    return dm.arenas.param_exprs.make_type(
                                                        dm.arenas.types.intern(
                                                            TypeKind.type_projection(
                                                                dm.arenas.types.intern(
                                                                    TypeKind.param_decl_type(
                                                                        bpd_r
                                                                    )
                                                                ),
                                                                tp_md2,
                                                                ParamExprId.INVALID,
                                                            )
                                                        )
                                                    )
                                            case _:
                                                pass
                                if base_is_self_d1:
                                    var eff_md2 = tp_md2
                                    if (
                                        dm.arenas.decls.is_valid_id(d1_decl)
                                        and dm.arenas.decls.has_signature(
                                            d1_decl
                                        )
                                        and unwrap_import_decl_fast(
                                            dm, tp_me2.parent_decl
                                        )
                                        != d1_decl
                                    ):
                                        var d1_ms2 = (
                                            dm.arenas.decls.get_signature(
                                                d1_decl
                                            ).members_scope
                                        )
                                        if (
                                            d1_ms2.is_valid()
                                            and tp_me2.name_sym != 0
                                        ):
                                            var own_h2 = (
                                                dm.arenas.scopes.lookup_local(
                                                    d1_ms2, tp_me2.name_sym
                                                )
                                            )
                                            if len(own_h2) > 0:
                                                var own_md2 = (
                                                    unwrap_import_decl_fast(
                                                        dm, own_h2[0]
                                                    )
                                                )
                                                if (
                                                    dm.arenas.decls.is_valid_id(
                                                        own_md2
                                                    )
                                                    and dm.arenas.decls.get_entry(
                                                        own_md2
                                                    ).kind
                                                    == DeclKind.alias_decl
                                                ):
                                                    eff_md2 = own_md2
                                    var canon_tp2 = dm.arenas.types.intern(
                                        TypeKind.type_projection(
                                            TypeId.INVALID,
                                            eff_md2,
                                            ParamExprId.INVALID,
                                        )
                                    )
                                    var canon_pe2 = (
                                        dm.arenas.param_exprs.make_type(
                                            canon_tp2
                                        )
                                    )
                                    var norm_tp_c = _normalize_where_conforms_to_param_decls(
                                        dm.arenas.param_exprs.intern(
                                            ParamExprNode.type_conforms_to_trait(
                                                canon_pe2,
                                                TraitRefId.INVALID,
                                            )
                                        ),
                                        d0_decl,
                                        d1_decl,
                                        dm,
                                        diag,
                                        depth + 1,
                                    )
                                    if norm_tp_c.is_valid() and Int(
                                        norm_tp_c.raw
                                    ) < len(dm.arenas.param_exprs.nodes):
                                        if case .type_conforms_to_trait(
                                            nt_te2, _
                                        ) = dm.arenas.param_exprs.nodes[
                                            Int(norm_tp_c.raw)
                                        ]:
                                            var nt_te2c = nt_te2
                                            if nt_te2c != canon_pe2:
                                                return nt_te2c
                                    if canon_tp2 != tc:
                                        return canon_pe2
                                elif tp_arg2_v != tp_arg2:
                                    return dm.arenas.param_exprs.make_type(
                                        dm.arenas.types.intern(
                                            TypeKind.type_projection(
                                                tp_base2_v,
                                                tp_md2,
                                                ParamExprId.INVALID,
                                            )
                                        )
                                    )
                    case _:
                        pass
            return prop
        case .param_identical(asp):
            var args = dm.arenas.param_exprs._snapshot_args(asp)
            var nargs = List[ParamExprId](capacity=len(args))
            var changed = False
            for i in range(len(args)):
                var na = _normalize_where_conforms_to_param_decls(
                    args[i], d0_decl, d1_decl, dm, diag, depth + 1
                )
                if na != args[i]:
                    changed = True
                nargs.append(na)
            if changed:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.param_identical(
                        dm.arenas.param_exprs.push_args(ImmSpan(nargs))
                    )
                )
            return prop
        case .param_op(opc, asp, rtid):
            var opc_c = opc
            var rtid_c = rtid
            var args = dm.arenas.param_exprs._snapshot_args(asp)
            var nargs = List[ParamExprId](capacity=len(args))
            var changed = False
            for i in range(len(args)):
                var na = _normalize_where_conforms_to_param_decls(
                    args[i], d0_decl, d1_decl, dm, diag, depth + 1
                )
                if na != args[i]:
                    changed = True
                nargs.append(na)
            if changed:
                return dm.arenas.param_exprs.fold_param_op(
                    opc_c,
                    dm.arenas.param_exprs.push_args(ImmSpan(nargs)),
                    rtid_c,
                )
            return prop
        case .apply(app_c, app_sp, app_rt):
            var app_c_v = app_c
            var app_rt_v = app_rt
            var a_args = dm.arenas.param_exprs._snapshot_args(app_sp)
            var n_cal = _normalize_where_conforms_to_param_decls(
                app_c_v, d0_decl, d1_decl, dm, diag, depth + 1
            )
            var n_aargs = List[ParamExprId](capacity=len(a_args))
            var a_ch = n_cal != app_c_v
            for i in range(len(a_args)):
                var na = _normalize_where_conforms_to_param_decls(
                    a_args[i], d0_decl, d1_decl, dm, diag, depth + 1
                )
                if na.is_valid() and Int(na.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .unpacked(unp_aa) = dm.arenas.param_exprs.nodes[
                        Int(na.raw)
                    ]:
                        var unp_aa_v = unp_aa
                        if unp_aa_v.is_valid() and Int(unp_aa_v.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[
                                Int(unp_aa_v.raw)
                            ]:
                                case .param_decl_ref(up_pd, _):
                                    if up_pd in dm.variadic_param_decls:
                                        na = unp_aa_v
                                case .apply(_, _, _) | .param_list_concat(_, _):
                                    na = unp_aa_v
                                case _:
                                    pass
                if na.is_valid() and Int(na.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.struct_val(sv_tl_t, _)) = (
                        dm.arenas.param_exprs.nodes[Int(na.raw)]
                    ):
                        var sv_tl_c = dm.arenas.types.resolve_canonical(sv_tl_t)
                        if sv_tl_c.is_valid() and Int(sv_tl_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(tl_sd_r, tl_psp) = (
                                dm.arenas.types.get(sv_tl_c).kind
                            ):
                                var tl_sd = unwrap_import_decl_fast(dm, tl_sd_r)
                                if dm.arenas.std_symbols.is_kind(
                                    tl_sd, StdSymbolKind.type_list
                                ):
                                    var tlv = dm.arenas.types.param_slice_view(
                                        tl_psp
                                    )
                                    if len(tlv) >= 2 and tlv[1].is_valid():
                                        na = _normalize_where_conforms_to_param_decls(
                                            tlv[1],
                                            d0_decl,
                                            d1_decl,
                                            dm,
                                            diag,
                                            depth + 1,
                                        )
                if na.is_valid() and Int(na.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .param_decl_ref(apd_n, apt_n) = (
                        dm.arenas.param_exprs.nodes[Int(na.raw)]
                    ):
                        var apd_u = unwrap_import_decl_fast(dm, apd_n)
                        if (
                            dm.arenas.decls.is_valid_id(apd_u)
                            and dm.arenas.decls.get_entry(apd_u).kind
                            == DeclKind.param_decl
                        ):
                            var apt_c = dm.arenas.types.resolve_canonical(
                                apt_n
                            ) if apt_n.is_valid() else TypeId.INVALID
                            if (
                                not apt_c.is_valid()
                                and dm.arenas.decls.has_signature(apd_u)
                            ):
                                apt_c = dm.arenas.types.resolve_canonical(
                                    dm.arenas.decls.get_signature(apd_u).type_id
                                )
                            var is_tp_a = not apt_c.is_valid()
                            if apt_c.is_valid() and Int(apt_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(apt_c).kind:
                                    case (
                                        .type_type()
                                        | .trait_type(_)
                                        | .trait_intersection(_)
                                        | .some_trait(_)
                                        | .meta_type(_)
                                    ):
                                        is_tp_a = True
                                    case _:
                                        pass
                            if is_tp_a:
                                na = dm.arenas.param_exprs.make_type(
                                    dm.arenas.types.intern(
                                        TypeKind.param_decl_type(apd_u)
                                    )
                                )
                if na != a_args[i]:
                    a_ch = True
                n_aargs.append(na)
            var canon_app_rt = dm.arenas.types.type_type()
            if a_ch or app_rt_v != canon_app_rt:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.apply(
                        n_cal,
                        dm.arenas.param_exprs.push_args(ImmSpan(n_aargs)),
                        canon_app_rt,
                    )
                )
            return prop
        case .upcast(uc_in, uc_t):
            var uc_in_v = uc_in
            var uc_t_v = uc_t
            var n_uc = _normalize_where_conforms_to_param_decls(
                uc_in_v, d0_decl, d1_decl, dm, diag, depth + 1
            )
            if n_uc != uc_in_v:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.upcast(n_uc, uc_t_v)
                )
            return prop
        case .downcast(dc_in, _):
            return _normalize_where_conforms_to_param_decls(
                dc_in, d0_decl, d1_decl, dm, diag, depth + 1
            )
        case _:
            return prop


def _push_lowered_where_cond_assumptions(
    cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cond_e: ExprId,
    span: FileSpan,
    invert: Bool = False,
):
    """Lowers `cond_e` via `DeclMaterializer._lower_ast_to_param_expr` (and
    AST-evaluated fallback for local comptime bindings / parametric alias
    predicates) and normalizes param refs identically to `where` clauses so
    `comptime assert` and `comptime if` conditions match callee `where`
    obligations directly."""
    if not _has_ast(cursor, dm) or not cond_e.is_valid():
        return
    if dm.arenas.decls.is_valid_id(cursor.enclosing_decl):
        _bridge_type_param_decl_refs_in_assumptions(
            cursor.enclosing_decl, solver, dm, diag
        )
    if dm.arenas.decls.is_valid_id(cursor.enclosing_type_decl):
        _bridge_type_param_decl_refs_in_assumptions(
            cursor.enclosing_type_decl, solver, dm, diag
        )
    var _sp_la = diag.begin_spec_scope()
    var l_pe = relower_comptime_cond_pe_eval(
        cond_e,
        cursor.file_id,
        cursor.ast_idx,
        cursor.enclosing_decl,
        cursor.enclosing_type_decl,
        cursor.scope,
        dm,
        diag,
        cf_ctx,
        solver.eval_ctx,
        span,
    )
    if not l_pe.is_valid():
        try:
            var lr = dm._lower_ast_to_param_expr(
                diag,
                cursor.file_id,
                cursor.ast_idx,
                cond_e,
                cursor.scope,
                span,
            )
            if not lr[1] and lr[0].is_valid():
                l_pe = lr[0]
        except:
            pass
    diag.end_spec_scope_rollback(_sp_la)
    if l_pe.is_valid():
        var norm_p = resolve_mojo_source_alias_refs_in_pe(
            dm,
            diag,
            _normalize_where_conforms_to_param_decls(
                l_pe,
                cursor.enclosing_decl,
                cursor.enclosing_type_decl,
                dm,
                diag,
            ),
        )
        if norm_p.is_valid():
            solver.eval_ctx.assumptions.push_cond_assumptions(
                norm_p,
                dm.arenas.param_exprs,
                dm.arenas.traits,
                invert=invert,
            )

    # Also handle `comptime assert Alias[args...]` (e.g. `_IsValidTomlUnion[E]`,
    # `AllSameStageInput[TypeList.of[...]]`) and `Self.O == Other.I` when args
    # reference local `comptime` decls or inherited trait associated types.
    var cu_l = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(cond_e)
    if not cu_l.is_valid():
        return
    var ck_l = dm.files.asts[Int(cursor.ast_idx)].get_expr(cu_l).kind
    if case .subscript(sub_b, sub_sp) = ck_l:
        var sub_bu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(sub_b)
        var al_d = DeclId.INVALID
        if sub_bu.is_valid():
            if case .decl_ref(sub_sym, _) = (
                dm.files.asts[Int(cursor.ast_idx)].get_expr(sub_bu).kind
            ):
                var _sp_al = diag.begin_spec_scope()
                var ahits = List[DeclId]()
                try:
                    ahits = dm.lookup_in_scope_with_wildcards(
                        diag, cursor.scope, sub_sym, span
                    )
                except:
                    pass
                diag.end_spec_scope_rollback(_sp_al)
                if len(ahits) > 0:
                    var cand_al = unwrap_import_decl_fast(dm, ahits[0])
                    if (
                        dm.arenas.decls.is_valid_id(cand_al)
                        and dm.arenas.decls.get_entry(cand_al).kind
                        == DeclKind.alias_decl
                    ):
                        al_d = cand_al
        if dm.arenas.decls.is_valid_id(al_d):
            var av_l = dm.files.asts[Int(cursor.ast_idx)].view_call_args(sub_sp)
            var a_exprs = List[ExprId](capacity=len(av_l))
            for ai in range(len(av_l)):
                a_exprs.append(av_l[ai].value)
            var arg_pes = List[ParamExprId](capacity=len(a_exprs))
            var all_a_ok = len(a_exprs) > 0
            for ai in range(len(a_exprs)):
                var ct_tok_a = solver.eval_ctx.begin_speculative_diags()
                var a_er = eval_comptime_ast_expr(
                    cursor.file_id,
                    cursor.ast_idx,
                    a_exprs[ai],
                    cursor.scope,
                    dm,
                    diag,
                    solver.eval_ctx,
                    cf_ctx,
                    require_comptime=False,
                )
                solver.eval_ctx.discard_speculative_diags(ct_tok_a, diag)
                solver.eval_ctx.end_speculative_diags(
                    ct_tok_a, diag, commit=False
                )
                if a_er.kind == EvalOutcomeKind.error_poisoned:
                    all_a_ok = False
                    break
                var ape = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, a_er.value
                )
                if not ape.is_valid():
                    all_a_ok = False
                    break
                arg_pes.append(ape)
            if all_a_ok:
                var al_tid = dm.arenas.decls.get_signature(
                    al_d
                ).type_id if dm.arenas.decls.has_signature(
                    al_d
                ) else dm.arenas.types.type_type()
                var app_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.apply(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(al_d, al_tid)
                        ),
                        dm.arenas.param_exprs.push_args(ImmSpan(arg_pes)),
                        dm.arenas.types.type_type(),
                    )
                )
                var norm_app = resolve_mojo_source_alias_refs_in_pe(
                    dm,
                    diag,
                    _normalize_where_conforms_to_param_decls(
                        app_pe,
                        cursor.enclosing_decl,
                        cursor.enclosing_type_decl,
                        dm,
                        diag,
                    ),
                )
                if norm_app.is_valid():
                    solver.eval_ctx.assumptions.push_cond_assumptions(
                        norm_app,
                        dm.arenas.param_exprs,
                        dm.arenas.traits,
                        invert=invert,
                    )
    elif case .binary_op(bop_l, lhs_l, rhs_l) = ck_l:
        if bop_l == AstBinaryOp.cmp_eq or bop_l == AstBinaryOp.cmp_ne:
            var ct_tok_l = solver.eval_ctx.begin_speculative_diags()
            var l_er = eval_comptime_ast_expr(
                cursor.file_id,
                cursor.ast_idx,
                lhs_l,
                cursor.scope,
                dm,
                diag,
                solver.eval_ctx,
                cf_ctx,
                require_comptime=False,
            )
            var r_er = eval_comptime_ast_expr(
                cursor.file_id,
                cursor.ast_idx,
                rhs_l,
                cursor.scope,
                dm,
                diag,
                solver.eval_ctx,
                cf_ctx,
                require_comptime=False,
            )
            solver.eval_ctx.discard_speculative_diags(ct_tok_l, diag)
            solver.eval_ctx.end_speculative_diags(ct_tok_l, diag, commit=False)
            if (
                l_er.kind != EvalOutcomeKind.error_poisoned
                and r_er.kind != EvalOutcomeKind.error_poisoned
            ):
                var l_ev_pe = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, l_er.value
                )
                var r_ev_pe = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, r_er.value
                )
                if l_ev_pe.is_valid() and r_ev_pe.is_valid():
                    var eq_args: List[ParamExprId] = [l_ev_pe, r_ev_pe]
                    var bool_tid_b = dm.arenas.types.intern(
                        TypeKind.mlir_int_type(1, False)
                    )
                    var raw_cmp = dm.arenas.param_exprs.fold_param_op(
                        ParamOpCode.eq if bop_l
                        == AstBinaryOp.cmp_eq else ParamOpCode.ne,
                        dm.arenas.param_exprs.push_args(ImmSpan(eq_args)),
                        bool_tid_b,
                    )
                    var norm_cmp = resolve_mojo_source_alias_refs_in_pe(
                        dm,
                        diag,
                        _normalize_where_conforms_to_param_decls(
                            raw_cmp,
                            cursor.enclosing_decl,
                            cursor.enclosing_type_decl,
                            dm,
                            diag,
                        ),
                    )
                    if norm_cmp.is_valid():
                        solver.eval_ctx.assumptions.push_cond_assumptions(
                            norm_cmp,
                            dm.arenas.param_exprs,
                            dm.arenas.traits,
                            invert=invert,
                        )
                    if raw_cmp.is_valid() and raw_cmp != norm_cmp:
                        var skip_raw = False
                        if Int(l_ev_pe.raw) < len(dm.arenas.param_exprs.nodes):
                            if case .value(.ellipsis_val()) = (
                                dm.arenas.param_exprs.nodes[Int(l_ev_pe.raw)]
                            ):
                                skip_raw = True
                        if Int(r_ev_pe.raw) < len(dm.arenas.param_exprs.nodes):
                            if case .value(.ellipsis_val()) = (
                                dm.arenas.param_exprs.nodes[Int(r_ev_pe.raw)]
                            ):
                                skip_raw = True
                        if not skip_raw:
                            solver.eval_ctx.assumptions.push_cond_assumptions(
                                raw_cmp,
                                dm.arenas.param_exprs,
                                dm.arenas.traits,
                                invert=invert,
                            )


def _pe_nominal_struct_decl_ba(dm: DeclMaterializer, pe: ParamExprId) -> DeclId:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return DeclId.INVALID
    var tid: TypeId
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.type_val(tv)) | .value(.singleton_val(tv)) | .type_param(
            tv, _
        ):
            tid = dm.arenas.types.resolve_canonical(tv)
        case _:
            return DeclId.INVALID
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return DeclId.INVALID
    if case .struct_type(sd_r, _) = dm.arenas.types.get(tid).kind:
        return unwrap_import_decl_fast(dm, sd_r)
    return DeclId.INVALID


def _safe_union_alias_eq_ba(
    mut solver: SolverContext,
    dm: DeclMaterializer,
    lhs_tp: ParamExprId,
    cand_pe: ParamExprId,
    mut bridged_struct_decl: DeclId,
):
    if not cand_pe.is_valid() or cand_pe == lhs_tp:
        return
    var cand_sd = _pe_nominal_struct_decl_ba(dm, cand_pe)
    if cand_sd.is_valid():
        if bridged_struct_decl.is_valid() and bridged_struct_decl != cand_sd:
            return
        bridged_struct_decl = cand_sd
    solver.eval_ctx.assumptions.union_eq(lhs_tp, cand_pe)


def _bridge_type_param_decl_refs_in_assumptions(
    owner_decl: DeclId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    """Unions `param_decl_ref(pd, ...)` with `type_val(param_decl_type(pd))`
    for type parameters of `owner_decl` and bridges 0-param struct type aliases
    (`comptime I = Self.T1.I`) with their definitions so `where` assumptions
    match substituted callee constraints and AST comptime evaluation."""
    if not dm.arenas.decls.is_valid_id(
        owner_decl
    ) or not dm.arenas.decls.has_signature(owner_decl):
        return
    var pdecls_v = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(owner_decl).param_decls
    )
    var pdecls = List[DeclId](capacity=len(pdecls_v))
    for pi in range(len(pdecls_v)):
        pdecls.append(pdecls_v[pi])
    var tt = dm.arenas.types.type_type()
    for pi in range(len(pdecls)):
        var pd = pdecls[pi]
        if not dm.arenas.decls.is_valid_id(
            pd
        ) or not dm.arenas.decls.has_signature(pd):
            continue
        var pt = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(pd).type_id
        )
        var is_type_p = not pt.is_valid()
        if pt.is_valid() and Int(pt.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(pt).kind:
                case (
                    .type_type()
                    | .trait_type(_)
                    | .trait_intersection(_)
                    | .some_trait(_)
                    | .meta_type(_)
                ):
                    is_type_p = True
                case _:
                    pass
        if not is_type_p:
            continue
        var pd_tid = dm.arenas.types.intern(TypeKind.param_decl_type(pd))
        var pe_tv = dm.arenas.param_exprs.make_type(pd_tid)
        var pe_ref_tt = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(pd, tt)
        )
        solver.eval_ctx.assumptions.union_eq(pe_ref_tt, pe_tv)
        if pt.is_valid() and pt != tt:
            var pe_ref_sig = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(pd, pt)
            )
            solver.eval_ctx.assumptions.union_eq(pe_ref_sig, pe_tv)
    var oe = dm.arenas.decls.get_entry(owner_decl).copy()
    if (
        oe.kind == DeclKind.struct_decl
        and oe.source_kind == DeclOriginSource.mojo_source
        and dm.arenas.decls.has_body(owner_decl)
    ):
        var ch_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(owner_decl).child_decls
        )
        var ch_snap = List[DeclId](capacity=len(ch_v))
        for ci in range(len(ch_v)):
            ch_snap.append(ch_v[ci])
        for ci in range(len(ch_snap)):
            var md = unwrap_import_decl_fast(dm, ch_snap[ci])
            if not dm.arenas.decls.is_valid_id(md):
                continue
            var me = dm.arenas.decls.get_entry(md).copy()
            if (
                me.kind != DeclKind.alias_decl
                or me.source_kind != DeclOriginSource.mojo_source
                or me.is_erroneous
            ):
                continue
            if case .some(mref) = dm.decl_ast_ref.find(md):
                var mfid = mref[0]
                var msid = mref[1]
                if not dm.files.has_file(mfid):
                    continue
                var mai = dm.files.entries[Int(mfid.raw)].ast_idx
                if mai == 0xFFFF_FFFF or Int(mai) >= len(dm.files.asts):
                    continue
                if case .comptime_decl(mcdi) = (
                    dm.files.asts[Int(mai)].get_stmt(msid).kind
                ):
                    var mcd = dm.files.asts[Int(mai)].get_comptime_decl(mcdi)
                    if (
                        mcd.params.is_empty()
                        and mcd.init_expr.is_valid()
                        and not mcd.type_ann.is_valid()
                    ):
                        var lhs_tp = dm.arenas.param_exprs.make_type(
                            dm.arenas.types.intern(
                                TypeKind.type_projection(
                                    TypeId.INVALID,
                                    md,
                                    ParamExprId.INVALID,
                                )
                            )
                        )
                        var pdr_md_tt = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(md, tt)
                        )
                        if pdr_md_tt != lhs_tp:
                            solver.eval_ctx.assumptions.union_eq(
                                lhs_tp, pdr_md_tt
                            )
                        var bridged_sd_ba = DeclId.INVALID
                        var self_st_ba = _make_enclosing_struct_self_type(
                            dm, owner_decl
                        )
                        if self_st_ba.is_valid():
                            var self_tp_ba = dm.arenas.param_exprs.make_type(
                                dm.arenas.types.intern(
                                    TypeKind.type_projection(
                                        self_st_ba,
                                        md,
                                        ParamExprId.INVALID,
                                    )
                                )
                            )
                            if self_tp_ba != lhs_tp:
                                solver.eval_ctx.assumptions.union_eq(
                                    self_tp_ba, lhs_tp
                                )
                            var eval_self_tp = (
                                resolve_mojo_source_alias_refs_in_pe(
                                    dm, diag, self_tp_ba
                                )
                            )
                            if (
                                eval_self_tp.is_valid()
                                and eval_self_tp != lhs_tp
                            ):
                                _safe_union_alias_eq_ba(
                                    solver,
                                    dm,
                                    lhs_tp,
                                    eval_self_tp,
                                    bridged_sd_ba,
                                )
                                var norm_eval_self = (
                                    _normalize_where_conforms_to_param_decls(
                                        eval_self_tp,
                                        owner_decl,
                                        owner_decl,
                                        dm,
                                        diag,
                                    )
                                )
                                if (
                                    norm_eval_self.is_valid()
                                    and norm_eval_self != eval_self_tp
                                    and norm_eval_self != lhs_tp
                                ):
                                    _safe_union_alias_eq_ba(
                                        solver,
                                        dm,
                                        lhs_tp,
                                        norm_eval_self,
                                        bridged_sd_ba,
                                    )
                            if me.name_sym != 0:
                                var sen_ba = dm.arenas.param_exprs.intern(
                                    ParamExprNode.struct_extract_named(
                                        dm.arenas.param_exprs.make_type(
                                            self_st_ba
                                        ),
                                        me.name_sym,
                                        tt,
                                    )
                                )
                                if sen_ba != lhs_tp:
                                    solver.eval_ctx.assumptions.union_eq(
                                        lhs_tp, sen_ba
                                    )
                                var eval_sen_ba = (
                                    resolve_mojo_source_alias_refs_in_pe(
                                        dm, diag, sen_ba
                                    )
                                )
                                if (
                                    eval_sen_ba.is_valid()
                                    and eval_sen_ba != lhs_tp
                                ):
                                    _safe_union_alias_eq_ba(
                                        solver,
                                        dm,
                                        lhs_tp,
                                        eval_sen_ba,
                                        bridged_sd_ba,
                                    )
                        var _sp_ba = diag.begin_spec_scope()
                        var rhs_pe = ParamExprId.INVALID
                        try:
                            var lr_ba = dm._lower_ast_to_param_expr(
                                diag,
                                mfid,
                                mai,
                                mcd.init_expr,
                                me.scope,
                                me.span,
                            )
                            if not lr_ba[1] and lr_ba[0].is_valid():
                                rhs_pe = lr_ba[0]
                        except:
                            pass
                        diag.end_spec_scope_rollback(_sp_ba)
                        if rhs_pe.is_valid():
                            var norm_rhs = resolve_mojo_source_alias_refs_in_pe(
                                dm,
                                diag,
                                _normalize_where_conforms_to_param_decls(
                                    rhs_pe,
                                    owner_decl,
                                    owner_decl,
                                    dm,
                                    diag,
                                ),
                            )
                            if norm_rhs.is_valid() and norm_rhs != lhs_tp:
                                _safe_union_alias_eq_ba(
                                    solver,
                                    dm,
                                    lhs_tp,
                                    norm_rhs,
                                    bridged_sd_ba,
                                )
                        if dm.arenas.decls.has_signature(md):
                            var msig_raw = dm.arenas.types.resolve_canonical(
                                dm.arenas.decls.get_signature(md).type_id
                            )
                            var msig_t = TypeId.INVALID
                            if msig_raw.is_valid() and Int(msig_raw.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .meta_type(msig_in) = (
                                    dm.arenas.types.get(msig_raw).kind
                                ):
                                    msig_t = dm.arenas.types.resolve_canonical(
                                        msig_in
                                    )
                            if (
                                msig_t.is_valid()
                                and msig_t != tt
                                and not dm.arenas.types.is_error_type(msig_t)
                            ):
                                var msig_pe = dm.arenas.param_exprs.make_type(
                                    msig_t
                                )
                                var norm_msig = resolve_mojo_source_alias_refs_in_pe(
                                    dm,
                                    diag,
                                    _normalize_where_conforms_to_param_decls(
                                        msig_pe,
                                        owner_decl,
                                        owner_decl,
                                        dm,
                                        diag,
                                    ),
                                )
                                if norm_msig.is_valid() and norm_msig != lhs_tp:
                                    _safe_union_alias_eq_ba(
                                        solver,
                                        dm,
                                        lhs_tp,
                                        norm_msig,
                                        bridged_sd_ba,
                                    )


@inline(.never)
def _check_fn_body_setup_nested_imm_caps(
    fn_decl: DeclId,
    is_nested_fn: Bool,
    ast_idx: UInt32,
    dd: AstDefDecl,
    mut cursor: InferCursor,
    mut dm: DeclMaterializer,
):
    if is_nested_fn:
        var seen_imm_cap_syms = Set[UInt32]()
        if case .some(clist_ref) = cursor.typed_info.closure_captures.find(
            fn_decl
        ):
            var clist_snap = clist_ref.copy()
            for ci in range(len(clist_snap)):
                var cap_c = clist_snap[ci].copy()
                var is_imm_cap = cap_c.convention == ArgConvention.imm or (
                    cap_c.convention == ArgConvention.ref_arg
                    and cap_c.origin.is_valid()
                    and Int(cap_c.origin.raw) < Int(dm.arenas.origins.count())
                    and dm.arenas.origins.mutability_of(cap_c.origin)
                    == OriginMutability.imm()
                )
                if is_imm_cap:
                    _apply_imm_capture_origin(
                        cursor, dm, cap_c.captured_decl, cap_c.name_sym
                    )
                    if cap_c.name_sym != 0:
                        seen_imm_cap_syms.add(cap_c.name_sym)
        var cap_view_b = dm.files.asts[Int(ast_idx)].view_captures(
            dd.sig.captures
        )
        var cap_snap_b = List[AstCaptureItem](capacity=len(cap_view_b))
        for ci in range(len(cap_view_b)):
            cap_snap_b.append(cap_view_b[ci])
        for ci in range(len(cap_snap_b)):
            var csym_b = cap_snap_b[ci].name_sym
            if csym_b == 0 or csym_b in seen_imm_cap_syms:
                continue
            var cc_b = cap_snap_b[ci].convention
            var is_imm_b = (
                cc_b == AstCaptureConv.imm
                or cc_b == AstCaptureConv.read_deprecated
                or (
                    cc_b == AstCaptureConv.unspecified
                    and (
                        dd.sig.default_capture == AstCaptureConv.imm
                        or dd.sig.default_capture
                        == AstCaptureConv.read_deprecated
                    )
                )
            )
            if is_imm_b:
                var cd_b = cursor.local_sym_decls.find(csym_b).or_else(
                    DeclId.INVALID
                )
                _apply_imm_capture_origin(cursor, dm, cd_b, csym_b)
                seen_imm_cap_syms.add(csym_b)


@inline(.never)
def _check_fn_body_resolve_enclosing_type(
    entry: DeclEntry,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> DeclId:
    var enc_type = DeclId.INVALID
    var walk_p_b = entry.parent_decl
    for _ in range(16):
        if not dm.arenas.decls.is_valid_id(walk_p_b):
            break
        var pd = _unwrap_import_decl(dm, diag, walk_p_b, entry.span)
        if not dm.arenas.decls.is_valid_id(pd):
            break
        var pk = dm.arenas.decls.get_entry(pd).kind
        if (
            pk == DeclKind.struct_decl
            or pk == DeclKind.enum_decl
            or pk == DeclKind.union_decl
            or pk == DeclKind.trait_decl
            or pk == DeclKind.extension_decl
        ):
            enc_type = pd
            break
        walk_p_b = dm.arenas.decls.get_entry(pd).parent_decl
    return enc_type


@inline(.never)
def _check_fn_body_init_ret_and_err_types(
    entry: DeclEntry,
    sig_tup_opt: Optional[
        Tuple[SliceSpan, SliceSpan, TypeId, UInt32, SliceSpan, Bool]
    ],
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    if sig_tup_opt:
        var sig_tup = sig_tup_opt.value()
        var fn_meta = dm.arenas.types.fn_metadata(sig_tup[3])
        cursor.expected_return_type = resolve_type_projection_sema(
            sig_tup[2], solver, dm, diag, entry.span
        )
        var rtc0 = pre_align_param(cursor.expected_return_type, dm.arenas.types)
        if rtc0.is_valid() and Int(rtc0.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(rt_in0, _, _) = dm.arenas.types.get(rtc0).kind:
                cursor.expected_return_type = resolve_type_projection_sema(
                    rt_in0, solver, dm, diag, entry.span
                )
        cursor.fn_raises = is_effectively_raising(fn_meta, solver, dm)
        var err_ty = fn_meta.error_type
        var err_ok = False
        if err_ty.is_valid():
            var ec = pre_align_param(err_ty, dm.arenas.types)
            if ec.is_valid() and Int(ec.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(ec).kind:
                    case (
                        .type_type()
                        | .non_struct_type()
                        | .mlir_opaque_type(_)
                        | .mlir_deferred_type(_)
                        | .none_type()
                        | .never_type()
                    ):
                        err_ok = False
                    case _:
                        err_ok = True
        cursor.expected_error_type = (
            err_ty if err_ok else _get_error_struct_type(
                solver, dm, diag, entry.span
            )
        )


@inline(.never)
def _check_fn_body_install_fn_where_assumptions(
    fn_decl: DeclId,
    enc_type: DeclId,
    ast_idx: UInt32,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    var fn_where_chain = List[DeclId]()
    var cur_wf = fn_decl
    for _ in range(8):
        if not dm.arenas.decls.is_valid_id(cur_wf):
            break
        var cur_wfe = dm.arenas.decls.get_entry(cur_wf).copy()
        if cur_wfe.kind != DeclKind.fn_decl:
            break
        fn_where_chain.append(cur_wf)
        cur_wf = cur_wfe.parent_decl
    var any_fn_wc = False
    for fci in range(len(fn_where_chain)):
        var wfd = fn_where_chain[fci]
        if not dm.arenas.decls.has_signature(wfd):
            continue
        var wfsig = dm.arenas.decls.get_signature(wfd).copy()
        var wc = dm.arenas.decls.constraints_view(wfsig.where_constraints)
        var wc_snap = List[ConstraintId](capacity=len(wc))
        for wi in range(len(wc)):
            wc_snap.append(wc[wi])
        if len(wc_snap) > 0:
            _bridge_type_param_decl_refs_in_assumptions(wfd, solver, dm, diag)
            if not any_fn_wc and dm.arenas.decls.is_valid_id(enc_type):
                _bridge_type_param_decl_refs_in_assumptions(
                    enc_type, solver, dm, diag
                )
            any_fn_wc = True
        for wi in range(len(wc_snap)):
            if dm.arenas.constraints.is_valid_id(wc_snap[wi]):
                var cn = dm.arenas.constraints.get(wc_snap[wi])
                var norm_prop = resolve_mojo_source_alias_refs_in_pe(
                    dm,
                    diag,
                    _normalize_where_conforms_to_param_decls(
                        cn.proposition, wfd, enc_type, dm, diag
                    ),
                )
                solver.eval_ctx.assumptions.push_cond_assumptions(
                    norm_prop,
                    dm.arenas.param_exprs,
                    dm.arenas.traits,
                    invert=False,
                )
                # Also expand `mojo_source` boolean member aliases referenced in
                # `where` clauses (e.g. `where Self._is_generic_as` where
                # `comptime _is_generic_as = Self.address_space == .generic`)
                # so assumptions hold both for the alias symbol and its definition.
                var exp_work: List[ParamExprId] = [norm_prop]
                var ew_i = 0
                while ew_i < len(exp_work) and ew_i < 16:
                    var ew_p = exp_work[ew_i]
                    ew_i += 1
                    if not ew_p.is_valid() or Int(ew_p.raw) >= len(
                        dm.arenas.param_exprs.nodes
                    ):
                        continue
                    match dm.arenas.param_exprs.nodes[Int(ew_p.raw)]:
                        case .param_op(ew_op, ew_sp, _):
                            if ew_op == ParamOpCode.logical_and:
                                var ew_args = (
                                    dm.arenas.param_exprs._snapshot_args(ew_sp)
                                )
                                for eai in range(len(ew_args)):
                                    exp_work.append(ew_args[eai])
                        case .param_decl_ref(ew_ad_r, _):
                            var ew_ad = unwrap_import_decl_fast(dm, ew_ad_r)
                            if dm.arenas.decls.is_valid_id(ew_ad):
                                var ew_ent = dm.arenas.decls.get_entry(
                                    ew_ad
                                ).copy()
                                if (
                                    ew_ent.kind == DeclKind.alias_decl
                                    and ew_ent.source_kind
                                    == DeclOriginSource.mojo_source
                                    and not ew_ent.is_erroneous
                                ):
                                    if case .some(ew_ref) = (
                                        dm.decl_ast_ref.find(ew_ad)
                                    ):
                                        var ew_fid = ew_ref[0]
                                        var ew_sid = ew_ref[1]
                                        if dm.files.has_file(ew_fid):
                                            var ew_ai = dm.files.entries[
                                                Int(ew_fid.raw)
                                            ].ast_idx
                                            if ew_ai != 0xFFFF_FFFF and Int(
                                                ew_ai
                                            ) < len(dm.files.asts):
                                                var ew_sk = (
                                                    dm.files.asts[Int(ew_ai)]
                                                    .get_stmt(ew_sid)
                                                    .kind
                                                )
                                                if case .comptime_decl(
                                                    ew_cdi
                                                ) = ew_sk:
                                                    var ew_cd = dm.files.asts[
                                                        Int(ew_ai)
                                                    ].get_comptime_decl(ew_cdi)
                                                    if (
                                                        ew_cd.params.is_empty()
                                                        and ew_cd.init_expr.is_valid()
                                                    ):
                                                        var _sp_ew = (
                                                            diag.begin_spec_scope()
                                                        )
                                                        try:
                                                            var ew_low = dm._lower_ast_to_param_expr(
                                                                diag,
                                                                ew_fid,
                                                                ew_ai,
                                                                ew_cd.init_expr,
                                                                ew_ent.scope,
                                                                ew_ent.span,
                                                            )
                                                            if (
                                                                not ew_low[1]
                                                                and ew_low[
                                                                    0
                                                                ].is_valid()
                                                                and ew_low[0]
                                                                != ew_p
                                                            ):
                                                                var ew_res = resolve_mojo_source_alias_refs_in_pe(
                                                                    dm,
                                                                    diag,
                                                                    _normalize_where_conforms_to_param_decls(
                                                                        ew_low[
                                                                            0
                                                                        ],
                                                                        wfd,
                                                                        enc_type,
                                                                        dm,
                                                                        diag,
                                                                    ),
                                                                )
                                                                solver.eval_ctx.assumptions.push_cond_assumptions(
                                                                    ew_res,
                                                                    dm.arenas.param_exprs,
                                                                    dm.arenas.traits,
                                                                    invert=False,
                                                                )
                                                        except:
                                                            pass
                                                        diag.end_spec_scope_rollback(
                                                            _sp_ew
                                                        )
                        case _:
                            pass


@inline(.never)
def _check_fn_body_install_enc_type_where_and_aliases(
    fn_decl: DeclId,
    entry: DeclEntry,
    enc_type: DeclId,
    ast_idx: UInt32,
    dd: AstDefDecl,
    fn_scope: ScopeId,
    sig_tup_opt: Optional[
        Tuple[SliceSpan, SliceSpan, TypeId, UInt32, SliceSpan, Bool]
    ],
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    if dm.arenas.decls.is_valid_id(enc_type) and dm.arenas.decls.has_signature(
        enc_type
    ):
        var esig = dm.arenas.decls.get_signature(enc_type).copy()
        var ewc = dm.arenas.decls.constraints_view(esig.where_constraints)
        var ewc_snap = List[ConstraintId](capacity=len(ewc))
        for wi in range(len(ewc)):
            ewc_snap.append(ewc[wi])
        if len(ewc_snap) > 0:
            _bridge_type_param_decl_refs_in_assumptions(
                enc_type, solver, dm, diag
            )
        for wi in range(len(ewc_snap)):
            if dm.arenas.constraints.is_valid_id(ewc_snap[wi]):
                var cn = dm.arenas.constraints.get(ewc_snap[wi])
                var norm_eprop = resolve_mojo_source_alias_refs_in_pe(
                    dm,
                    diag,
                    _normalize_where_conforms_to_param_decls(
                        cn.proposition,
                        enc_type,
                        DeclId.INVALID,
                        dm,
                        diag,
                    ),
                )
                solver.eval_ctx.assumptions.push_cond_assumptions(
                    norm_eprop,
                    dm.arenas.param_exprs,
                    dm.arenas.traits,
                    invert=False,
                )
        # Also bridge non-parametric `mojo_source` member alias equalities
        # (e.g. `comptime dtype: DType = Self.K1.dtype`) into assumptions so
        # `SIMD[Self.dtype, width]` unifies with `SIMD[Self.K1.dtype, width]`.
        # Gate strictly on generic structs with `where` constraints so we
        # never invalidate the global conformance cache on ordinary structs.
        if (
            len(ewc_snap) > 0
            and not esig.param_decls.is_empty()
            and dm.arenas.decls.get_entry(enc_type).source_kind
            == DeclOriginSource.mojo_source
            and esig.members_scope.is_valid()
            and Int(esig.members_scope.raw) < len(dm.arenas.scopes._scopes)
        ):
            var ma_decls = List[DeclId]()
            for ma_b in dm.arenas.scopes._scopes[
                Int(esig.members_scope.raw)
            ].bindings.values():
                for mbi in range(len(ma_b)):
                    ma_decls.append(ma_b[mbi])
            for mai in range(len(ma_decls)):
                var mad = unwrap_import_decl_fast(dm, ma_decls[mai])
                if not dm.arenas.decls.is_valid_id(mad):
                    continue
                var mae = dm.arenas.decls.get_entry(mad).copy()
                if (
                    mae.kind != DeclKind.alias_decl
                    or mae.source_kind != DeclOriginSource.mojo_source
                    or mae.is_erroneous
                ):
                    continue
                if case .some(ma_ref) = dm.decl_ast_ref.find(mad):
                    var ma_fid = ma_ref[0]
                    var ma_sid = ma_ref[1]
                    if dm.files.has_file(ma_fid):
                        var ma_ai = dm.files.entries[Int(ma_fid.raw)].ast_idx
                        if ma_ai != 0xFFFF_FFFF and Int(ma_ai) < len(
                            dm.files.asts
                        ):
                            if case .comptime_decl(ma_cdi) = (
                                dm.files.asts[Int(ma_ai)].get_stmt(ma_sid).kind
                            ):
                                var ma_cd = dm.files.asts[
                                    Int(ma_ai)
                                ].get_comptime_decl(ma_cdi)
                                if (
                                    ma_cd.params.is_empty()
                                    and ma_cd.init_expr.is_valid()
                                ):
                                    var _sp_ma = diag.begin_spec_scope()
                                    try:
                                        var ma_low = (
                                            dm._lower_ast_to_param_expr(
                                                diag,
                                                ma_fid,
                                                ma_ai,
                                                ma_cd.init_expr,
                                                mae.scope,
                                                mae.span,
                                            )
                                        )
                                        if (
                                            not ma_low[1]
                                            and ma_low[0].is_valid()
                                        ):
                                            var ma_rhs = resolve_mojo_source_alias_refs_in_pe(
                                                dm,
                                                diag,
                                                _normalize_where_conforms_to_param_decls(
                                                    ma_low[0],
                                                    enc_type,
                                                    DeclId.INVALID,
                                                    dm,
                                                    diag,
                                                ),
                                            )
                                            var ma_ty = dm.arenas.decls.get_signature(
                                                mad
                                            ).type_id if dm.arenas.decls.has_signature(
                                                mad
                                            ) else dm.arenas.types.type_type()
                                            var ma_lhs = dm.arenas.param_exprs.intern(
                                                ParamExprNode.param_decl_ref(
                                                    mad, ma_ty
                                                )
                                            )
                                            if ma_lhs != ma_rhs:
                                                solver.eval_ctx.assumptions.union_eq(
                                                    ma_lhs, ma_rhs
                                                )
                                            var ma_rhs_n = _normalize_simd_param_expr_for_unify(
                                                dm, ma_rhs
                                            )
                                            if (
                                                ma_rhs_n != ma_rhs
                                                and ma_lhs != ma_rhs_n
                                            ):
                                                solver.eval_ctx.assumptions.union_eq(
                                                    ma_lhs, ma_rhs_n
                                                )
                                    except:
                                        pass
                                    diag.end_spec_scope_rollback(_sp_ma)
    if sig_tup_opt:
        var fn_meta_post_w = dm.arenas.types.fn_metadata(sig_tup_opt.value()[3])
        cursor.fn_raises = is_effectively_raising(fn_meta_post_w, solver, dm)
    if (
        not entry.is_erroneous
        and dd.sig.error_type.is_valid()
        and cursor.expected_error_type.is_valid()
        and not _type_contains_error_cached(
            cursor.expected_error_type, dm, solver
        )
    ):
        var err_bnd = check_type_param_bounds_deep(
            cursor.expected_error_type,
            solver,
            dm,
            diag,
            _expr_span(cursor, dm, dd.sig.error_type),
            enc_decl=fn_decl,
            enc_type=enc_type,
        )
        if not err_bnd[0]:
            var err_bnd_code = (
                "type-mismatch" if err_bnd[2]
                == CandidateFailKind.arg_type_mismatch else "trait-not-implemented"
            )
            _emit_or_dedup_bound_err_via_alias_ast(
                cursor.file_id,
                cursor.ast_idx,
                dd.sig.error_type,
                fn_scope,
                err_bnd[1],
                _expr_span(cursor, dm, dd.sig.error_type),
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                fallback_code=err_bnd_code,
            )


@inline(.never)
def _check_fn_body_eval_generic_params(
    ast_idx: UInt32,
    dd: AstDefDecl,
    fn_scope: ScopeId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> List[AstParamSpec]:
    var ast_param_view = dm.files.asts[Int(ast_idx)].view_params(dd.sig.params)
    var ast_params_snap = List[AstParamSpec](capacity=len(ast_param_view))
    for api in range(len(ast_param_view)):
        ast_params_snap.append(ast_param_view[api])
    for api in range(len(ast_params_snap)):
        var ap_spec = ast_params_snap[api]
        if ap_spec.type_expr.is_valid():
            var _sp_gp = diag.begin_spec_scope()
            var gp_t = _eval_type_expr(
                make_infer_hooks(),
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                ap_spec.type_expr,
                fn_scope,
            )
            var gp_errs = List[Tuple[String, FileSpan, String]]()
            if _type_contains_error(gp_t, dm):
                for r_i in range(Int(_sp_gp), len(diag.spec_records)):
                    if (
                        not diag.is_record_discarded(diag.spec_records[r_i].id)
                        and diag.spec_records[r_i].severity
                        == DiagnosticSeverity.error
                        and (
                            diag.spec_records[r_i].code
                            == "undeclared-identifier"
                            or diag.spec_records[r_i].code
                            == "closure-trait-composition"
                            or diag.spec_records[r_i].code
                            == "invalid-trait-composition"
                            or diag.spec_records[r_i].code
                            == "trait-composition-alias-conflict"
                            or diag.spec_records[r_i].code
                            == "inferred-member-in-type-annotation"
                            or diag.spec_records[r_i].code
                            == "param-unbound-member-alias"
                        )
                    ):
                        gp_errs.append(
                            (
                                diag.spec_records[r_i].code,
                                diag.spec_records[r_i].span,
                                diag.spec_records[r_i].message,
                            )
                        )
            diag.end_spec_scope_rollback(_sp_gp)
            for gpi in range(len(gp_errs)):
                _ = diag.emit(gp_errs[gpi][0], gp_errs[gpi][1], gp_errs[gpi][2])
            if ap_spec.name_sym != 0:
                var ap_tu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                    ap_spec.type_expr
                )
                if ap_tu.is_valid():
                    var ap_kind = (
                        dm.files.asts[Int(ast_idx)].get_expr(ap_tu).kind
                    )
                    if case .fn_type(_) = ap_kind:
                        if gp_t.is_valid() and not _type_contains_error(
                            gp_t, dm
                        ):
                            var fcv = CValue(
                                gp_t,
                                OriginId.INVALID,
                                ValueCategory.pvalue,
                                True,
                                None,
                            )
                            cursor.local_sym_cvalues[
                                ap_spec.name_sym
                            ] = fcv.copy()
                            var phits = dm.arenas.scopes.lookup_local(
                                fn_scope, ap_spec.name_sym
                            )
                            if len(phits) > 0 and dm.arenas.decls.is_valid_id(
                                phits[0]
                            ):
                                cursor.local_cvalues[phits[0]] = fcv^
                                cursor.local_sym_decls[
                                    ap_spec.name_sym
                                ] = phits[0]
    return ast_params_snap^


@inline(.never)
def _check_fn_body_prebind_runtime_args(
    ast_idx: UInt32,
    dd: AstDefDecl,
    fn_scope: ScopeId,
    sig_tup_opt: Optional[
        Tuple[SliceSpan, SliceSpan, TypeId, UInt32, SliceSpan, Bool]
    ],
    ast_params_snap: List[AstParamSpec],
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut a_specs: List[FnParamSpec],
    mut ast_args_snap: List[AstParamSpec],
):
    a_specs = _snapshot_fn_params(
        dm.arenas.types, sig_tup_opt.value()[1]
    ) if sig_tup_opt else List[FnParamSpec]()
    var ast_arg_view = dm.files.asts[Int(ast_idx)].view_params(dd.sig.args)
    ast_args_snap = List[AstParamSpec](capacity=len(ast_arg_view))
    var fn_sig_allowed_syms = Set[UInt32]()
    for api in range(len(ast_params_snap)):
        if ast_params_snap[api].name_sym != 0:
            fn_sig_allowed_syms.add(ast_params_snap[api].name_sym)
    for aai in range(len(ast_arg_view)):
        ast_args_snap.append(ast_arg_view[aai])
        var asym_pre = ast_arg_view[aai].name_sym
        if asym_pre != 0:
            fn_sig_allowed_syms.add(asym_pre)
            if asym_pre != StringInterner.SYM_WILDCARD:
                cf_ctx.exec.runtime_arg_syms.add(asym_pre)
                var pre_arg_tid = TypeId.INVALID
                for asi_p in range(len(a_specs)):
                    if a_specs[asi_p].name_sym == asym_pre:
                        pre_arg_tid = a_specs[asi_p].type_id
                        break
                if pre_arg_tid.is_valid():
                    cf_ctx.exec.runtime_arg_types[asym_pre] = pre_arg_tid
                    if asym_pre not in cursor.local_sym_cvalues:
                        cursor.local_sym_cvalues[asym_pre] = CValue(
                            pre_arg_tid,
                            OriginId.INVALID,
                            ValueCategory.bvalue,
                            False,
                            None,
                        )
    for aai in range(len(ast_args_snap)):
        if ast_args_snap[aai].ref_origin_expr.is_valid():
            _ = _validate_ref_origin_expr(
                cursor,
                dm,
                diag,
                ast_args_snap[aai].ref_origin_expr,
                fn_scope,
                fn_sig_allowed_syms,
            )


@inline(.never)
def _fn_arg_reeval_and_bound_check(
    fn_decl: DeclId,
    entry: DeclEntry,
    is_nested_fn: Bool,
    enc_type: DeclId,
    ast_idx: UInt32,
    fn_scope: ScopeId,
    ai: Int,
    spec: FnParamSpec,
    matched_ast_te: ExprId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eff_tid: TypeId,
    mut nested_repaired_args: List[FnParamSpec],
    mut nested_sig_changed: Bool,
):
    var arg_needs_sig_repair = _needs_ast_param_type_re_eval_cached(
        eff_tid, dm, solver
    )
    var arg_needs_bound_check_only = False
    if (
        not arg_needs_sig_repair
        and matched_ast_te.is_valid()
        and (
            _ast_type_expr_has_subscript_or_fn(
                dm.files.asts[Int(ast_idx)], matched_ast_te
            )
            or _ast_type_expr_has_non_self_attr_ref(
                dm.files.asts[Int(ast_idx)], matched_ast_te
            )
        )
    ):
        arg_needs_bound_check_only = True
    var arg_is_fn_type_ast = False
    if matched_ast_te.is_valid():
        var m_tu = dm.files.asts[Int(ast_idx)].unwrap_parens(matched_ast_te)
        if m_tu.is_valid():
            var m_tk = dm.files.asts[Int(ast_idx)].get_expr(m_tu).kind
            if case .fn_type(_) = m_tk:
                arg_is_fn_type_ast = True
    if (
        not arg_needs_sig_repair
        and spec.name_sym == StringInterner.SYM_SELF
        and spec.convention == ArgConvention.out
        and matched_ast_te.is_valid()
    ):
        arg_needs_sig_repair = True
    if arg_needs_sig_repair or arg_needs_bound_check_only:
        if matched_ast_te.is_valid():
            var _sp_pt = diag.begin_spec_scope()
            var pt_tok = solver.begin_trial(diag)
            var ast_pt = _eval_type_expr(
                make_infer_hooks(),
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                matched_ast_te,
                fn_scope,
            )
            var pt_failed_chain = (
                cf_ctx.recursion.last_failed_alias_chain.copy()
            )
            var pt_errs = List[Tuple[String, FileSpan, String]]()
            if not entry.is_erroneous and _type_contains_error(ast_pt, dm):
                for r_i in range(Int(_sp_pt), len(diag.spec_records)):
                    if (
                        not diag.is_record_discarded(diag.spec_records[r_i].id)
                        and diag.spec_records[r_i].severity
                        == DiagnosticSeverity.error
                        and (
                            diag.spec_records[r_i].code
                            == "trait-not-implemented"
                            or diag.spec_records[r_i].code
                            == "invalid-param-value"
                            or diag.spec_records[r_i].code
                            == "unsatisfied-where"
                            or diag.spec_records[r_i].code == "where-violated"
                            or diag.spec_records[r_i].code
                            == "param-unbound-member-alias"
                            or (
                                diag.spec_records[r_i].code == "type-mismatch"
                                and "MutOrigin"
                                in diag.spec_records[r_i].message
                            )
                            or (
                                len(pt_failed_chain) > 0
                                and not _is_nonfatal_ct_eval_fallback_code(
                                    diag.spec_records[r_i].code
                                )
                            )
                            or (
                                (arg_needs_sig_repair or arg_is_fn_type_ast)
                                and (
                                    diag.spec_records[r_i].code
                                    == "undeclared-identifier"
                                    or diag.spec_records[r_i].code
                                    == "closure-trait-composition"
                                    or diag.spec_records[r_i].code
                                    == "invalid-trait-composition"
                                    or diag.spec_records[r_i].code
                                    == "trait-composition-alias-conflict"
                                    or (
                                        not cursor.in_uninstantiated_generic
                                        and diag.spec_records[r_i].code
                                        == "undefined-member"
                                    )
                                )
                            )
                        )
                    ):
                        pt_errs.append(
                            (
                                diag.spec_records[r_i].code,
                                diag.spec_records[r_i].span,
                                diag.spec_records[r_i].message,
                            )
                        )
            solver.rollback_trial(pt_tok, diag)
            diag.end_spec_scope_rollback(_sp_pt)
            if len(pt_errs) > 0:
                var prev_pt_did = _find_existing_failed_alias_diag(
                    cursor, DeclId.INVALID, pt_failed_chain
                )
                if prev_pt_did.is_valid():
                    _record_failed_alias_chain(
                        cursor,
                        DeclId.INVALID,
                        pt_failed_chain,
                        prev_pt_did,
                    )
                    eff_tid = dm.arenas.types.make_error_type(prev_pt_did)
                else:
                    for pe_i in range(len(pt_errs)):
                        var perr_id = diag.emit(
                            pt_errs[pe_i][0],
                            pt_errs[pe_i][1],
                            pt_errs[pe_i][2],
                        )
                        if pe_i == 0 and len(pt_failed_chain) > 0:
                            _record_failed_alias_chain(
                                cursor,
                                DeclId.INVALID,
                                pt_failed_chain,
                                perr_id,
                            )
                        eff_tid = dm.arenas.types.make_error_type(perr_id)
            if (
                (
                    arg_needs_sig_repair
                    or (is_nested_fn and arg_needs_bound_check_only)
                )
                and ast_pt.is_valid()
                and not _type_contains_error(ast_pt, dm)
                and not _needs_ast_param_type_re_eval(ast_pt, dm)
            ):
                eff_tid = resolve_type_projection_sema(
                    ast_pt, solver, dm, diag, entry.span
                )
                if (
                    is_nested_fn
                    and ai < len(nested_repaired_args)
                    and eff_tid != spec.type_id
                ):
                    nested_repaired_args[ai].type_id = eff_tid
                    nested_sig_changed = True
    eff_tid = unwrap_struct_generator_type(
        dm,
        _normalize_enclosing_param_index_to_decl(
            _normalize_decl_param_index_to_decl(
                eff_tid, fn_decl, dm, target_depth=0
            ),
            enc_type,
            dm,
        ),
    )
    if is_nested_fn:
        var enc_walk_n = entry.parent_decl
        var enc_depth_n: UInt16 = 1
        for _ in range(8):
            if not dm.arenas.decls.is_valid_id(enc_walk_n):
                break
            var ew_u = _unwrap_import_decl(dm, diag, enc_walk_n, entry.span)
            if not dm.arenas.decls.is_valid_id(ew_u):
                break
            var ew_k = dm.arenas.decls.get_entry(ew_u).kind
            if ew_k == DeclKind.fn_decl:
                eff_tid = _normalize_decl_param_index_to_decl(
                    eff_tid, ew_u, dm, target_depth=enc_depth_n
                )
                enc_depth_n += 1
            elif (
                ew_k == DeclKind.struct_decl
                or ew_k == DeclKind.enum_decl
                or ew_k == DeclKind.union_decl
                or ew_k == DeclKind.trait_decl
                or ew_k == DeclKind.extension_decl
            ):
                eff_tid = _normalize_decl_param_index_to_decl(
                    eff_tid, ew_u, dm, target_depth=enc_depth_n
                )
                break
            else:
                break
            enc_walk_n = dm.arenas.decls.get_entry(ew_u).parent_decl
        if (
            ai < len(nested_repaired_args)
            and eff_tid.is_valid()
            and not _type_contains_error(eff_tid, dm)
            and eff_tid != spec.type_id
        ):
            nested_repaired_args[ai].type_id = eff_tid
            nested_sig_changed = True
    if not entry.is_erroneous and not _type_contains_error_cached(
        eff_tid, dm, solver
    ):
        var p_bnd = check_type_param_bounds_deep(
            eff_tid,
            solver,
            dm,
            diag,
            entry.span,
            enc_decl=fn_decl,
            enc_type=enc_type,
        )
        if not p_bnd[0]:
            var p_bnd_code = (
                "type-mismatch" if p_bnd[2]
                == CandidateFailKind.arg_type_mismatch else "trait-not-implemented"
            )
            _emit_or_dedup_bound_err_via_alias_ast(
                cursor.file_id,
                cursor.ast_idx,
                matched_ast_te,
                fn_scope,
                p_bnd[1],
                entry.span,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                fallback_code=p_bnd_code,
            )


@inline(.never)
def _fn_arg_compute_origin_and_cat(
    fn_decl: DeclId,
    entry: DeclEntry,
    ast_idx: UInt32,
    ai: Int,
    spec: FnParamSpec,
    p_decl: DeclId,
    matched_ref_orig_e: ExprId,
    enc_self_tid: TypeId,
    fn_is_static: Bool,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eff_tid: TypeId,
    mut eff_oid: OriginId,
    mut eff_cat: ValueCategory,
    mut resolved_arg_tid: TypeId,
):
    if (
        ai == 0
        and not fn_is_static
        and spec.name_sym == StringInterner.SYM_SELF
        and enc_self_tid.is_valid()
    ):
        var ec_tid = pre_align_param(eff_tid, dm.arenas.types)
        if ec_tid.is_valid() and Int(ec_tid.raw) < Int(dm.arenas.types.count()):
            if case .type_type() = dm.arenas.types.get(ec_tid).kind:
                eff_tid = enc_self_tid
            elif case .ref_type(r_in, r_o, r_a) = dm.arenas.types.get(
                ec_tid
            ).kind:
                var r_o_copy = r_o
                var r_a_copy = r_a
                var r_in_c = pre_align_param(r_in, dm.arenas.types)
                if r_in_c.is_valid() and Int(r_in_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .type_type() = dm.arenas.types.get(r_in_c).kind:
                        eff_tid = dm.arenas.types.intern(
                            TypeKind.ref_type(enc_self_tid, r_o_copy, r_a_copy)
                        )
    eff_oid = OriginId.INVALID
    if spec.convention == ArgConvention.ref_arg:
        var ct = pre_align_param(eff_tid, dm.arenas.types)
        if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(inner, roid, _) = dm.arenas.types.get(ct).kind:
                eff_tid = inner
                eff_oid = roid
        if not eff_oid.is_valid():
            if case .some(aro) = dm.arg_ref_origins.find((fn_decl, UInt32(ai))):
                eff_oid = aro
        var ref_orig_is_wild = False
        if matched_ref_orig_e.is_valid():
            var mro_u = dm.files.asts[Int(ast_idx)].unwrap_parens(
                matched_ref_orig_e
            )
            if mro_u.is_valid():
                match dm.files.asts[Int(ast_idx)].get_expr(mro_u).kind:
                    case .discard_lit():
                        ref_orig_is_wild = True
                    case .decl_ref(ws_r, _):
                        if ws_r == StringInterner.SYM_WILDCARD:
                            ref_orig_is_wild = True
                    case _:
                        pass
        if not matched_ref_orig_e.is_valid() or ref_orig_is_wild:
            var is_untr = not eff_oid.is_valid() or Int(eff_oid.raw) >= Int(
                dm.arenas.origins.count()
            )
            if not is_untr:
                var st_o = dm.arenas.origins.strip_mut_cast(eff_oid)
                if case .untracked_origin(_) = dm.arenas.origins.get(st_o):
                    is_untr = True
            if is_untr:
                var o_anchor = p_decl if dm.arenas.decls.is_valid_id(
                    p_decl
                ) else fn_decl
                eff_oid = dm.arenas.origins.intern_param_decl_ref(
                    o_anchor,
                    OriginMutability.parametric(
                        ParamExprId.INVALID
                    ) if ref_orig_is_wild else OriginMutability.imm(),
                )
        if (
            eff_oid.is_valid()
            and Int(eff_oid.raw) < Int(dm.arenas.origins.count())
            and dm.arenas.origins.mutability_of(eff_oid)
            == OriginMutability.mut()
        ):
            eff_cat = ValueCategory.lvalue
        else:
            eff_cat = ValueCategory.bvalue
    elif (
        spec.convention == ArgConvention.mut
        or spec.convention == ArgConvention.owned_var
        or spec.convention == ArgConvention.out
        or spec.convention == ArgConvention.deinit_arg
    ):
        var o_anchor = p_decl if dm.arenas.decls.is_valid_id(
            p_decl
        ) else fn_decl
        eff_oid = dm.arenas.origins.intern_param_decl_ref(
            o_anchor, OriginMutability.mut()
        )
        eff_cat = ValueCategory.lvalue
    else:
        # `imm` / `read`: explicitly immutable origin!
        var o_anchor = p_decl if dm.arenas.decls.is_valid_id(
            p_decl
        ) else fn_decl
        eff_oid = dm.arenas.origins.intern_param_decl_ref(
            o_anchor, OriginMutability.imm()
        )
        eff_cat = ValueCategory.bvalue
    resolved_arg_tid = resolve_type_projection_sema(
        eff_tid, solver, dm, diag, entry.span
    )


@inline(.never)
def _fn_arg_wrap_variadic_list(
    entry: DeclEntry,
    spec: FnParamSpec,
    eff_oid: OriginId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut resolved_arg_tid: TypeId,
):
    if spec.passing == PassingKind.variadic_vals:
        var vl_raw = resolve_struct_or_alias_type(
            "VariadicList", solver, dm, diag, entry.span
        )
        if vl_raw.is_valid():
            var vl_c = pre_align_param(
                unwrap_struct_generator_type(dm, vl_raw),
                dm.arenas.types,
            )
            if vl_c.is_valid() and Int(vl_c.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(vl_sd_raw, vl_orig_psp) = (
                    dm.arenas.types.get(vl_c).kind
                ):
                    var vl_orig_psp_c = vl_orig_psp
                    var vl_sd = unwrap_import_decl_fast(dm, vl_sd_raw)
                    if dm.arenas.decls.is_valid_id(
                        vl_sd
                    ) and dm.is_std_package_decl(vl_sd):
                        if not dm.arenas.decls.has_signature(vl_sd):
                            try:
                                _ = solver.materialize_decl_sig(
                                    dm, diag, vl_sd, entry.span
                                )
                            except:
                                pass
                    if (
                        dm.arenas.decls.is_valid_id(vl_sd)
                        and dm.is_std_package_decl(vl_sd)
                        and dm.arenas.decls.has_signature(vl_sd)
                    ):
                        var vl_gp_sp = dm.arenas.decls.get_param_specs(vl_sd)
                        if vl_gp_sp.is_empty():
                            var vl_st = pre_align_param(
                                dm.arenas.decls.get_signature(vl_sd).type_id,
                                dm.arenas.types,
                            )
                            if vl_st.is_valid() and Int(vl_st.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(vl_st).kind:
                                    case .type_signature(
                                        ps_v
                                    ) | .generator_type(ps_v, _, _):
                                        vl_gp_sp = ps_v
                                    case _:
                                        pass
                        var vl_gps = _snapshot_fn_params(
                            dm.arenas.types, vl_gp_sp
                        )
                        var vl_orig_pv = dm.arenas.types.param_slice_view(
                            vl_orig_psp_c
                        )
                        if len(vl_gps) > 0:
                            var elt_is_mut = (
                                spec.convention == ArgConvention.mut
                                or spec.convention == ArgConvention.owned_var
                            )
                            var vl_pes = List[ParamExprId](capacity=len(vl_gps))
                            var vl_all_ok = True
                            for vpi in range(len(vl_gps)):
                                var vp_pe = ParamExprId.INVALID
                                var vp_sym = vl_gps[vpi].name_sym
                                if vp_sym != 0:
                                    var vpnm = dm.arenas.interner.resolve_ref(
                                        vp_sym
                                    )
                                    if (
                                        vpnm == "elt_is_mutable"
                                        or vpnm == "is_mutable"
                                    ):
                                        vp_pe = dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.bool_val(elt_is_mut)
                                            )
                                        )
                                    elif (
                                        vpnm == "origin"
                                        or vpnm.startswith("origin.")
                                        or "._mlir_origin" in vpnm
                                    ):
                                        vp_pe = dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.origin_val(eff_oid)
                                            )
                                        )
                                    elif (
                                        vpnm == "element_type"
                                        or vpnm == "elt_type"
                                        or vpnm == "T"
                                    ):
                                        vp_pe = dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.type_val(
                                                    resolved_arg_tid
                                                )
                                            )
                                        )
                                    elif vpnm == "is_owned":
                                        vp_pe = dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.bool_val(
                                                    spec.convention
                                                    == ArgConvention.owned_var
                                                )
                                            )
                                        )
                                if (
                                    not vp_pe.is_valid()
                                    and vl_gps[vpi].has_default
                                    and vl_gps[vpi].default_expr.is_valid()
                                ):
                                    vp_pe = vl_gps[vpi].default_expr
                                if not vp_pe.is_valid() and vpi < len(
                                    vl_orig_pv
                                ):
                                    vp_pe = vl_orig_pv[vpi]
                                if not vp_pe.is_valid():
                                    vl_all_ok = False
                                    break
                                vl_pes.append(vp_pe)
                            if vl_all_ok:
                                resolved_arg_tid = dm.arenas.types.intern(
                                    TypeKind.struct_type(
                                        vl_sd,
                                        dm.arenas.types.intern_param_slice(
                                            ImmSpan(vl_pes)
                                        ),
                                    )
                                )


@inline(.never)
def _fn_arg_vpack_extract_ts_and_trait(
    entry: DeclEntry,
    arg_ct_vp: TypeId,
    resolved_arg_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Tuple[TypeId, ParamExprId]:
    var elem_trait_tid = dm.arenas.types.type_type()
    var ts_pe = ParamExprId.INVALID
    if arg_ct_vp.is_valid() and Int(arg_ct_vp.raw) < Int(
        dm.arenas.types.count()
    ):
        var arg_k_vp = dm.arenas.types.get(arg_ct_vp).kind
        match arg_k_vp:
            case .param_decl_type(ts_pd):
                ts_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(
                        ts_pd,
                        dm.arenas.types.type_type(),
                    )
                )
                if dm.arenas.decls.is_valid_id(
                    ts_pd
                ) and dm.arenas.decls.has_signature(ts_pd):
                    var tst = pre_align_param(
                        dm.arenas.decls.get_signature(ts_pd).type_id,
                        dm.arenas.types,
                    )
                    if tst.is_valid() and not dm.arenas.types.is_error_type(
                        tst
                    ):
                        var tst_eff = tst
                        if Int(tst.raw) < Int(dm.arenas.types.count()):
                            if case .param_list_type(
                                pl_el_vp
                            ) = dm.arenas.types.get(tst).kind:
                                if pl_el_vp.is_valid():
                                    tst_eff = pl_el_vp
                        elem_trait_tid = tst_eff
            case .param_index_type(ts_d, ts_i):
                ts_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_index_ref(
                        ts_d,
                        ts_i,
                        dm.arenas.types.type_type(),
                    )
                )
            case .param_list_type(pl_in):
                if pl_in.is_valid():
                    elem_trait_tid = pl_in
                ts_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.type_val(resolved_arg_tid))
                )
            case .struct_type(tl_sd_r, tl_psp):
                var tl_sd = unwrap_import_decl_fast(dm, tl_sd_r)
                if dm.arenas.std_symbols.is_kind(
                    tl_sd,
                    StdSymbolKind.type_list,
                ):
                    var tlpv = dm.arenas.types.param_slice_view(tl_psp)
                    if len(tlpv) >= 2:
                        var t0_pe = tlpv[0]
                        if t0_pe.is_valid() and Int(t0_pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(
                                .type_val(et_t)
                            ) = dm.arenas.param_exprs.nodes[Int(t0_pe.raw)]:
                                if et_t.is_valid():
                                    elem_trait_tid = et_t
                        ts_pe = tlpv[1]
                    elif len(tlpv) == 1:
                        ts_pe = tlpv[0]
            case _:
                ts_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.type_val(resolved_arg_tid))
                )
    if elem_trait_tid == dm.arenas.types.type_type():
        var any_t = resolve_struct_or_alias_type(
            "AnyType",
            solver,
            dm,
            diag,
            entry.span,
        )
        if any_t.is_valid():
            elem_trait_tid = any_t
    return (elem_trait_tid, ts_pe)


@inline(.never)
def _fn_arg_wrap_variadic_pack(
    entry: DeclEntry,
    spec: FnParamSpec,
    eff_oid: OriginId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut resolved_arg_tid: TypeId,
):
    if spec.passing == PassingKind.variadic_types:
        var already_vpack = False
        var arg_ct_vp = pre_align_param(resolved_arg_tid, dm.arenas.types)
        if arg_ct_vp.is_valid() and Int(arg_ct_vp.raw) < Int(
            dm.arenas.types.count()
        ):
            if case .struct_type(a_vsd_r, _) = dm.arenas.types.get(
                arg_ct_vp
            ).kind:
                var a_vsd = unwrap_import_decl_fast(dm, a_vsd_r)
                if dm.arenas.std_symbols.is_kind(
                    a_vsd, StdSymbolKind.variadic_pack
                ):
                    already_vpack = True
        if not already_vpack:
            var vp_raw = resolve_struct_or_alias_type(
                "VariadicPack", solver, dm, diag, entry.span
            )
            if vp_raw.is_valid():
                var vp_c = pre_align_param(
                    unwrap_struct_generator_type(dm, vp_raw),
                    dm.arenas.types,
                )
                if vp_c.is_valid() and Int(vp_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(vp_sd_raw, vp_orig_psp) = (
                        dm.arenas.types.get(vp_c).kind
                    ):
                        var vp_orig_psp_c = vp_orig_psp
                        var vp_sd = unwrap_import_decl_fast(dm, vp_sd_raw)
                        if dm.arenas.decls.is_valid_id(
                            vp_sd
                        ) and dm.is_std_package_decl(vp_sd):
                            if not dm.arenas.decls.has_signature(vp_sd):
                                try:
                                    _ = solver.materialize_decl_sig(
                                        dm, diag, vp_sd, entry.span
                                    )
                                except:
                                    pass
                        if (
                            dm.arenas.decls.is_valid_id(vp_sd)
                            and dm.is_std_package_decl(vp_sd)
                            and dm.arenas.decls.has_signature(vp_sd)
                        ):
                            var vp_gp_sp = dm.arenas.decls.get_param_specs(
                                vp_sd
                            )
                            if vp_gp_sp.is_empty():
                                var vp_st = pre_align_param(
                                    dm.arenas.decls.get_signature(
                                        vp_sd
                                    ).type_id,
                                    dm.arenas.types,
                                )
                                if vp_st.is_valid() and Int(vp_st.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(vp_st).kind:
                                        case .type_signature(
                                            ps_vp
                                        ) | .generator_type(ps_vp, _, _):
                                            vp_gp_sp = ps_vp
                                        case _:
                                            pass
                            var vp_gps = _snapshot_fn_params(
                                dm.arenas.types, vp_gp_sp
                            )
                            if len(vp_gps) > 0:
                                var vp_elt_mut = (
                                    spec.convention == ArgConvention.mut
                                    or spec.convention
                                    == ArgConvention.owned_var
                                )
                                var vp_ext = _fn_arg_vpack_extract_ts_and_trait(
                                    entry,
                                    arg_ct_vp,
                                    resolved_arg_tid,
                                    solver,
                                    dm,
                                    diag,
                                )
                                var elem_trait_tid = vp_ext[0]
                                var ts_pe = vp_ext[1]
                                var vp_orig_pv = (
                                    dm.arenas.types.param_slice_view(
                                        vp_orig_psp_c
                                    )
                                )
                                var vp_pes = List[ParamExprId](
                                    capacity=len(vp_gps)
                                )
                                var vp_all_ok = True
                                for vpi in range(len(vp_gps)):
                                    var vp_pe = ParamExprId.INVALID
                                    var vp_sym = vp_gps[vpi].name_sym
                                    if vp_sym != 0:
                                        var vpnm = (
                                            dm.arenas.interner.resolve_ref(
                                                vp_sym
                                            )
                                        )
                                        if (
                                            vpnm == "elt_is_mutable"
                                            or vpnm == "is_mutable"
                                        ):
                                            vp_pe = (
                                                dm.arenas.param_exprs.intern(
                                                    ParamExprNode.value(
                                                        PValue.bool_val(
                                                            vp_elt_mut
                                                        )
                                                    )
                                                )
                                            )
                                        elif (
                                            vpnm == "origin"
                                            or vpnm.startswith("origin.")
                                            or "._mlir_origin" in vpnm
                                        ):
                                            vp_pe = (
                                                dm.arenas.param_exprs.intern(
                                                    ParamExprNode.value(
                                                        PValue.origin_val(
                                                            eff_oid
                                                        )
                                                    )
                                                )
                                            )
                                        elif (
                                            vpnm == "element_trait"
                                            or vpnm == "elt_trait"
                                        ):
                                            vp_pe = (
                                                dm.arenas.param_exprs.intern(
                                                    ParamExprNode.value(
                                                        PValue.type_val(
                                                            elem_trait_tid
                                                        )
                                                    )
                                                )
                                            )
                                        elif vpnm == "is_owned":
                                            vp_pe = dm.arenas.param_exprs.intern(
                                                ParamExprNode.value(
                                                    PValue.bool_val(
                                                        spec.convention
                                                        == ArgConvention.owned_var
                                                    )
                                                )
                                            )
                                        elif (
                                            vpnm == "Ts"
                                            or vpnm.startswith("Ts.")
                                            or vpnm == "element_types"
                                            or vpnm == "elt_types"
                                        ):
                                            vp_pe = ts_pe
                                    if (
                                        not vp_pe.is_valid()
                                        and vp_gps[vpi].passing
                                        == PassingKind.variadic_types
                                    ):
                                        vp_pe = ts_pe
                                    if (
                                        not vp_pe.is_valid()
                                        and vp_gps[vpi].has_default
                                        and vp_gps[vpi].default_expr.is_valid()
                                    ):
                                        vp_pe = vp_gps[vpi].default_expr
                                    if not vp_pe.is_valid() and vpi < len(
                                        vp_orig_pv
                                    ):
                                        vp_pe = vp_orig_pv[vpi]
                                    if not vp_pe.is_valid():
                                        vp_all_ok = False
                                        break
                                    vp_pes.append(vp_pe)
                                if vp_all_ok:
                                    resolved_arg_tid = dm.arenas.types.intern(
                                        TypeKind.struct_type(
                                            vp_sd,
                                            dm.arenas.types.intern_param_slice(
                                                ImmSpan(vp_pes)
                                            ),
                                        )
                                    )


@inline(.never)
def _fn_arg_expand_empty_generic_struct(
    fn_decl: DeclId,
    entry: DeclEntry,
    bg_sd: DeclId,
    bg_pspecs: List[FnParamSpec],
    matched_arg_span: FileSpan,
    mut dm: DeclMaterializer,
    mut resolved_arg_tid: TypeId,
    mut bg_orig_to_syn: Dict[DeclId, ParamExprId],
    mut bg_orig_ambig: Set[DeclId],
    mut fn_had_bg_syn_arg: Bool,
):
    var bg_safe = len(bg_pspecs) > 0
    for bgi in range(len(bg_pspecs)):
        var bpk = bg_pspecs[bgi].passing
        if (
            bpk == PassingKind.variadic_types
            or bpk == PassingKind.variadic_vals
            or bpk == PassingKind.infer_only
        ):
            bg_safe = False
            break
        var bpt = pre_align_param(
            bg_pspecs[bgi].type_id,
            dm.arenas.types,
        )
        if bpt.is_valid() and Int(bpt.raw) < Int(dm.arenas.types.count()):
            var is_orig_bpt = False
            match dm.arenas.types.get(bpt).kind:
                case (.origin_type(_) | .origin_set_type()):
                    is_orig_bpt = True
                case _:
                    if is_origin_struct_type(dm, bpt):
                        is_orig_bpt = True
            if is_orig_bpt:
                bg_safe = False
                break
    if bg_safe:
        var bg_pes = List[ParamExprId](capacity=len(bg_pspecs))
        for bgi in range(len(bg_pspecs)):
            var b_sp = bg_pspecs[bgi]
            var syn_pd = dm.arenas.decls.alloc_decl(
                DeclEntry(
                    DeclKind.param_decl,
                    DeclOriginSource.mojo_source,
                    DeclResolvedness.signature,
                    b_sp.name_sym,
                    fn_decl,
                    entry.owner_module,
                    ScopeId.INVALID,
                    matched_arg_span,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            _ = dm.arenas.decls.set_signature(
                syn_pd,
                DeclSignature(
                    syn_pd,
                    b_sp.type_id,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    ScopeId.INVALID,
                    False,
                    TypeConvention.memory_only,
                    0,
                    False,
                ),
            )
            bg_pes.append(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(syn_pd, b_sp.type_id)
                )
            )
        resolved_arg_tid = dm.arenas.types.intern(
            TypeKind.struct_type(
                bg_sd,
                dm.arenas.types.intern_param_slice(ImmSpan(bg_pes)),
            )
        )
        fn_had_bg_syn_arg = True


@inline(.never)
def _fn_arg_expand_ellipsis_generic_struct(
    fn_decl: DeclId,
    entry: DeclEntry,
    bg_sd: DeclId,
    bg_pspan_c: SliceSpan,
    bg_pspecs: List[FnParamSpec],
    matched_arg_span: FileSpan,
    cursor: InferCursor,
    mut dm: DeclMaterializer,
    mut resolved_arg_tid: TypeId,
    mut bg_orig_to_syn: Dict[DeclId, ParamExprId],
    mut bg_orig_ambig: Set[DeclId],
    mut fn_had_bg_syn_arg: Bool,
):
    var bg_pv_cur = dm.arenas.types.param_slice_view(bg_pspan_c)
    var bg_pds_formal = List[DeclId]()
    if dm.arenas.decls.has_signature(bg_sd):
        var bg_pds_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(bg_sd).param_decls
        )
        for bpdi in range(len(bg_pds_v)):
            bg_pds_formal.append(bg_pds_v[bpdi])
    var bg_pes_h = List[ParamExprId](capacity=len(bg_pv_cur))
    var bg_changed = False
    var syn_mut_pe_h = ParamExprId.INVALID
    var conc_mut_flag_h = 0
    for msi_h in range(min(len(bg_pv_cur), len(bg_pspecs))):
        if dm.arenas.interner.resolve_ref(bg_pspecs[msi_h].name_sym) == "mut":
            var mpe_h = bg_pv_cur[msi_h]
            if mpe_h.is_valid() and Int(mpe_h.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.bool_val(mb_h)) = dm.arenas.param_exprs.nodes[
                    Int(mpe_h.raw)
                ]:
                    conc_mut_flag_h = 1 if mb_h else -1
            break
    for bgi in range(len(bg_pv_cur)):
        var cur_bpe = bg_pv_cur[bgi]
        var is_ell_i = False
        if cur_bpe.is_valid() and Int(cur_bpe.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                Int(cur_bpe.raw)
            ]:
                is_ell_i = True
        if is_ell_i and bgi < len(bg_pspecs):
            var b_sp = bg_pspecs[bgi]
            var bpt = pre_align_param(
                b_sp.type_id,
                dm.arenas.types,
            )
            var is_orig_h = False
            var is_orig_set_h = False
            var is_type_h = False
            if bpt.is_valid() and Int(bpt.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(bpt).kind:
                    case .origin_type(_):
                        is_orig_h = True
                    case .origin_set_type():
                        is_orig_set_h = True
                    case (
                        .type_type()
                        | .trait_type(_)
                        | .trait_intersection(_)
                        | .some_trait(_)
                    ):
                        is_type_h = True
                    case _:
                        if is_origin_struct_type(dm, bpt):
                            is_orig_h = True
            var is_self_enc_mut_ell = (
                b_sp.passing == PassingKind.infer_only
                and bg_sd == cursor.enclosing_type_decl
                and dm.arenas.interner.resolve_ref(b_sp.name_sym) == "mut"
            )
            if (
                is_orig_set_h
                or (is_orig_h and not syn_mut_pe_h.is_valid())
                or (
                    b_sp.passing == PassingKind.infer_only
                    and not is_self_enc_mut_ell
                )
            ):
                bg_pes_h.append(cur_bpe)
                continue
            var syn_pd = dm.arenas.decls.alloc_decl(
                DeclEntry(
                    DeclKind.param_decl,
                    DeclOriginSource.mojo_source,
                    DeclResolvedness.signature,
                    b_sp.name_sym,
                    fn_decl,
                    entry.owner_module,
                    ScopeId.INVALID,
                    matched_arg_span,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            _ = dm.arenas.decls.set_signature(
                syn_pd,
                DeclSignature(
                    syn_pd,
                    b_sp.type_id,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    ScopeId.INVALID,
                    False,
                    TypeConvention.memory_only,
                    0,
                    False,
                ),
            )
            var syn_pe_rec: ParamExprId
            if is_orig_h:
                var syn_om_h = OriginMutability.parametric(syn_mut_pe_h)
                if conc_mut_flag_h > 0:
                    syn_om_h = OriginMutability.mut()
                elif conc_mut_flag_h < 0:
                    syn_om_h = OriginMutability.imm()
                var syn_oid_h = dm.arenas.origins.intern_param_decl_ref(
                    syn_pd, syn_om_h
                )
                syn_pe_rec = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.origin_val(syn_oid_h))
                )
                bg_pes_h.append(syn_pe_rec)
            elif is_type_h:
                var syn_tid = dm.arenas.types.intern(
                    TypeKind.param_decl_type(syn_pd)
                )
                syn_pe_rec = dm.arenas.param_exprs.make_type(syn_tid)
                bg_pes_h.append(syn_pe_rec)
            else:
                syn_pe_rec = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(
                        syn_pd,
                        b_sp.type_id,
                    )
                )
                if is_self_enc_mut_ell:
                    syn_mut_pe_h = syn_pe_rec
                bg_pes_h.append(syn_pe_rec)
            if (
                bgi < len(bg_pds_formal)
                and dm.arenas.decls.is_valid_id(bg_pds_formal[bgi])
                and syn_pe_rec.is_valid()
            ):
                var fpd_h = bg_pds_formal[bgi]
                if fpd_h in bg_orig_to_syn or fpd_h in bg_orig_ambig:
                    bg_orig_ambig.add(fpd_h)
                    _ = bg_orig_to_syn.pop(
                        fpd_h,
                        ParamExprId.INVALID,
                    )
                else:
                    bg_orig_to_syn[fpd_h] = syn_pe_rec
            bg_changed = True
        else:
            bg_pes_h.append(cur_bpe)
    if bg_changed:
        resolved_arg_tid = dm.arenas.types.intern(
            TypeKind.struct_type(
                bg_sd,
                dm.arenas.types.intern_param_slice(ImmSpan(bg_pes_h)),
            )
        )
        fn_had_bg_syn_arg = True


@inline(.never)
def _fn_arg_expand_bare_generic_struct(
    fn_decl: DeclId,
    entry: DeclEntry,
    matched_arg_span: FileSpan,
    cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut resolved_arg_tid: TypeId,
    mut bg_orig_to_syn: Dict[DeclId, ParamExprId],
    mut bg_orig_ambig: Set[DeclId],
    mut fn_had_bg_syn_arg: Bool,
):
    # Bare generic struct arg (e.g. `def f(x: SIMD, out res: type_of(x)): res = {}`):
    # bind fresh implicit symbolic `param_decl_ref`s so `x` and `type_of(x)` carry
    # concrete symbolic `SIMD[x_dtype, x_length]` instead of bare `SIMD[]`.
    var rt_can_bg = pre_align_param(resolved_arg_tid, dm.arenas.types)
    if rt_can_bg.is_valid() and Int(rt_can_bg.raw) < Int(
        dm.arenas.types.count()
    ):
        if case .struct_type(bg_sd_r, bg_pspan) = (
            dm.arenas.types.get(rt_can_bg).kind
        ):
            var bg_sd_rc = bg_sd_r
            var bg_pspan_c = bg_pspan
            var bg_has_ell = False
            if not bg_pspan_c.is_empty():
                var bg_pv_chk = dm.arenas.types.param_slice_view(bg_pspan_c)
                for bgc_i in range(len(bg_pv_chk)):
                    var bgc_pe = bg_pv_chk[bgc_i]
                    if bgc_pe.is_valid() and Int(bgc_pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(bgc_pe.raw)]
                        ):
                            bg_has_ell = True
                            break
            if bg_pspan_c.is_empty() or bg_has_ell:
                var bg_sd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, bg_sd_rc, entry.span
                )
                if (
                    dm.arenas.decls.is_valid_id(bg_sd)
                    and dm.arenas.decls.get_entry(bg_sd).kind
                    == DeclKind.struct_decl
                ):
                    if not dm.arenas.decls.has_signature(
                        bg_sd
                    ) and not dm.active_decls.contains(bg_sd):
                        try:
                            _ = solver.materialize_decl_sig(
                                dm, diag, bg_sd, entry.span
                            )
                        except:
                            pass
                    var bg_ps_sp = dm.arenas.decls.get_param_specs(bg_sd)
                    if bg_ps_sp.is_empty() and dm.arenas.decls.has_signature(
                        bg_sd
                    ):
                        var bg_st = pre_align_param(
                            dm.arenas.decls.get_signature(bg_sd).type_id,
                            dm.arenas.types,
                        )
                        if bg_st.is_valid() and Int(bg_st.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .type_signature(bg_ts) = (
                                dm.arenas.types.get(bg_st).kind
                            ):
                                bg_ps_sp = bg_ts
                    if not bg_ps_sp.is_empty():
                        var bg_pspecs = _snapshot_fn_params(
                            dm.arenas.types, bg_ps_sp
                        )
                        if bg_pspan_c.is_empty():
                            _fn_arg_expand_empty_generic_struct(
                                fn_decl,
                                entry,
                                bg_sd,
                                bg_pspecs,
                                matched_arg_span,
                                dm,
                                resolved_arg_tid,
                                bg_orig_to_syn,
                                bg_orig_ambig,
                                fn_had_bg_syn_arg,
                            )
                        elif bg_has_ell:
                            _fn_arg_expand_ellipsis_generic_struct(
                                fn_decl,
                                entry,
                                bg_sd,
                                bg_pspan_c,
                                bg_pspecs,
                                matched_arg_span,
                                cursor,
                                dm,
                                resolved_arg_tid,
                                bg_orig_to_syn,
                                bg_orig_ambig,
                                fn_had_bg_syn_arg,
                            )


@inline(.never)
def _fn_arg_finalize_binding(
    fn_decl: DeclId,
    spec: FnParamSpec,
    p_decl: DeclId,
    resolved_arg_tid: TypeId,
    eff_oid: OriginId,
    eff_cat: ValueCategory,
    matched_is_named_out: Bool,
    matched_arg_span: FileSpan,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut dm: DeclMaterializer,
    mut fn_had_skolemized_wild_origin: Bool,
    mut fn_own_bound_syms: Set[UInt32],
):
    if spec.name_sym != 0:
        var is_vp_arg_s = spec.passing == PassingKind.variadic_types
        if not is_vp_arg_s and resolved_arg_tid.is_valid():
            var vp_c_chk = pre_align_param(resolved_arg_tid, dm.arenas.types)
            if vp_c_chk.is_valid() and Int(vp_c_chk.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(vp_c_chk).kind:
                    case .ref_pack(_, _, _):
                        is_vp_arg_s = True
                    case .struct_type(vp_sd_chk_r, _):
                        var vp_sd_chk = unwrap_import_decl_fast(dm, vp_sd_chk_r)
                        if dm.arenas.std_symbols.is_kind(
                            vp_sd_chk, StdSymbolKind.variadic_pack
                        ):
                            is_vp_arg_s = True
                    case _:
                        pass
        if (
            not is_vp_arg_s
            and spec.name_sym == StringInterner.SYM_SELF
            and dm.arenas.decls.is_valid_id(fn_decl)
        ):
            var fn_pd_vp = dm.arenas.decls.get_entry(fn_decl).parent_decl
            if dm.arenas.std_symbols.is_kind(
                fn_pd_vp, StdSymbolKind.variadic_pack
            ):
                is_vp_arg_s = True
        if is_vp_arg_s:
            cf_ctx.exec.variadic_pack_syms.add(spec.name_sym)
    var body_arg_tid = _skolemize_wildcard_origin_param_type(
        resolved_arg_tid, fn_decl, dm
    )
    if body_arg_tid != resolved_arg_tid:
        fn_had_skolemized_wild_origin = True
    var arg_cv = CValue(
        body_arg_tid,
        eff_oid,
        eff_cat,
        False,
        None,
    )
    cursor.local_sym_cvalues[spec.name_sym] = arg_cv.copy()
    if spec.name_sym != 0:
        cf_ctx.exec.runtime_arg_syms.add(spec.name_sym)
    cf_ctx.exec.runtime_arg_types[spec.name_sym] = arg_cv.type_id
    fn_own_bound_syms.add(spec.name_sym)
    cursor.record_local_binding(
        fn_decl,
        FnLocalBindingInfo(
            p_decl,
            spec.name_sym,
            arg_cv.type_id,
            eff_oid,
            spec.convention,
            True,
            matched_is_named_out,
            spec.convention == ArgConvention.ref_arg,
            eff_cat != ValueCategory.lvalue,
            matched_arg_span,
        ),
    )
    if dm.arenas.decls.is_valid_id(p_decl):
        cursor.local_cvalues[p_decl] = arg_cv^
        cursor.local_sym_decls[spec.name_sym] = p_decl
    else:
        _ = cursor.local_sym_decls.pop(spec.name_sym, DeclId.INVALID)


@inline(.never)
def _check_fn_body_bind_single_arg(
    fn_decl: DeclId,
    entry: DeclEntry,
    is_nested_fn: Bool,
    enc_type: DeclId,
    ast_idx: UInt32,
    fn_scope: ScopeId,
    enc_self_tid: TypeId,
    fn_is_static: Bool,
    a_specs: List[FnParamSpec],
    ast_args_snap: List[AstParamSpec],
    ai: Int,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut nested_repaired_args: List[FnParamSpec],
    mut nested_sig_changed: Bool,
    mut bg_orig_to_syn: Dict[DeclId, ParamExprId],
    mut bg_orig_ambig: Set[DeclId],
    mut fn_had_bg_syn_arg: Bool,
    mut fn_had_skolemized_wild_origin: Bool,
    mut fn_own_bound_syms: Set[UInt32],
):
    var spec = a_specs[ai]
    if spec.name_sym == 0:
        return
    var hits = dm.arenas.scopes.lookup_local(fn_scope, spec.name_sym)
    var p_decl = hits[0] if len(hits) > 0 else dm.fn_arg_decls.find(
        (fn_decl, spec.name_sym)
    ).or_else(DeclId.INVALID)
    var eff_tid = spec.type_id
    var matched_ast_te = ExprId.INVALID
    var matched_ref_orig_e = ExprId.INVALID
    var matched_is_named_out = spec.convention == ArgConvention.out
    var matched_arg_span = entry.span
    if ai < len(ast_args_snap) and ast_args_snap[ai].name_sym == spec.name_sym:
        matched_ast_te = ast_args_snap[ai].type_expr
        matched_ref_orig_e = ast_args_snap[ai].ref_origin_expr
        matched_is_named_out = (
            ast_args_snap[ai].convention == AstArgConvention.out
        )
        matched_arg_span = ast_args_snap[ai].span
    else:
        for aai in range(len(ast_args_snap)):
            if ast_args_snap[aai].name_sym == spec.name_sym:
                matched_ast_te = ast_args_snap[aai].type_expr
                matched_ref_orig_e = ast_args_snap[aai].ref_origin_expr
                matched_is_named_out = (
                    ast_args_snap[aai].convention == AstArgConvention.out
                )
                matched_arg_span = ast_args_snap[aai].span
                break
    _fn_arg_reeval_and_bound_check(
        fn_decl,
        entry,
        is_nested_fn,
        enc_type,
        ast_idx,
        fn_scope,
        ai,
        spec,
        matched_ast_te,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        eff_tid,
        nested_repaired_args,
        nested_sig_changed,
    )
    var eff_oid = OriginId.INVALID
    var eff_cat = ValueCategory.bvalue
    var resolved_arg_tid = TypeId.INVALID
    _fn_arg_compute_origin_and_cat(
        fn_decl,
        entry,
        ast_idx,
        ai,
        spec,
        p_decl,
        matched_ref_orig_e,
        enc_self_tid,
        fn_is_static,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        eff_tid,
        eff_oid,
        eff_cat,
        resolved_arg_tid,
    )
    if spec.passing == PassingKind.variadic_vals:
        _fn_arg_wrap_variadic_list(
            entry, spec, eff_oid, solver, dm, diag, resolved_arg_tid
        )
    elif spec.passing == PassingKind.variadic_types:
        _fn_arg_wrap_variadic_pack(
            entry, spec, eff_oid, solver, dm, diag, resolved_arg_tid
        )
    _fn_arg_expand_bare_generic_struct(
        fn_decl,
        entry,
        matched_arg_span,
        cursor,
        solver,
        dm,
        diag,
        resolved_arg_tid,
        bg_orig_to_syn,
        bg_orig_ambig,
        fn_had_bg_syn_arg,
    )
    _fn_arg_finalize_binding(
        fn_decl,
        spec,
        p_decl,
        resolved_arg_tid,
        eff_oid,
        eff_cat,
        matched_is_named_out,
        matched_arg_span,
        cursor,
        cf_ctx,
        dm,
        fn_had_skolemized_wild_origin,
        fn_own_bound_syms,
    )


@inline(.never)
def _check_fn_body_update_nested_sig_and_out_args(
    fn_decl: DeclId,
    entry: DeclEntry,
    is_nested_fn: Bool,
    ast_idx: UInt32,
    fn_scope: ScopeId,
    enc_self_tid: TypeId,
    nested_sig_changed: Bool,
    nested_repaired_args: List[FnParamSpec],
    bg_orig_to_syn: Dict[DeclId, ParamExprId],
    ast_args_snap: List[AstParamSpec],
    fn_own_bound_syms: Set[UInt32],
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    if (
        is_nested_fn
        and nested_sig_changed
        and dm.arenas.decls.has_signature(fn_decl)
    ):
        var nsig = dm.arenas.decls.get_signature(fn_decl).copy()
        var nst = pre_align_param(nsig.type_id, dm.arenas.types)
        if nst.is_valid() and Int(nst.raw) < Int(dm.arenas.types.count()):
            if case .fn_type(np_sp, _, nret, nmeta) = (
                dm.arenas.types.get(nst).kind
            ):
                var np_sp_v = np_sp
                var nret_v = nret
                var nmeta_v = nmeta
                var new_ft = dm.arenas.types.intern(
                    TypeKind.fn_type(
                        np_sp_v,
                        dm.arenas.types.intern_fn_param_slice(
                            ImmSpan(nested_repaired_args)
                        ),
                        nret_v,
                        nmeta_v,
                    )
                )
                nsig.type_id = new_ft
                _set_signature_preserving_resolvedness(dm, fn_decl, nsig^)
            elif case .generator_type(ngp, nbody_t, nenv_sp) = (
                dm.arenas.types.get(nst).kind
            ):
                var ngp_v = ngp
                var nenv_v = nenv_sp
                var nbc = pre_align_param(nbody_t, dm.arenas.types)
                if nbc.is_valid() and Int(nbc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .fn_type(np_sp2, _, nret2, nmeta2) = (
                        dm.arenas.types.get(nbc).kind
                    ):
                        var np_sp2_v = np_sp2
                        var nret2_v = nret2
                        var nmeta2_v = nmeta2
                        var new_inner_ft = dm.arenas.types.intern(
                            TypeKind.fn_type(
                                np_sp2_v,
                                dm.arenas.types.intern_fn_param_slice(
                                    ImmSpan(nested_repaired_args)
                                ),
                                nret2_v,
                                nmeta2_v,
                            )
                        )
                        nsig.type_id = dm.arenas.types.intern(
                            TypeKind.generator_type(ngp_v, new_inner_ft, nenv_v)
                        )
                        _set_signature_preserving_resolvedness(
                            dm, fn_decl, nsig^
                        )
    if len(bg_orig_to_syn) > 0 and cursor.expected_return_type.is_valid():
        cursor.expected_return_type = subst_decl_refs_in_type(
            cursor.expected_return_type,
            bg_orig_to_syn,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            fold_ops=False,
            unwrap_upcast=False,
        )
    for aai in range(len(ast_args_snap)):
        var as_p = ast_args_snap[aai]
        if (
            as_p.convention == AstArgConvention.out
            and as_p.name_sym != 0
            and (
                as_p.name_sym not in cursor.local_sym_cvalues
                or (is_nested_fn and as_p.name_sym not in fn_own_bound_syms)
            )
        ):
            var out_is_type_of = False
            if as_p.type_expr.is_valid():
                var ot_u = dm.files.asts[Int(ast_idx)].unwrap_parens(
                    as_p.type_expr
                )
                if ot_u.is_valid():
                    var ot_k = dm.files.asts[Int(ast_idx)].get_expr(ot_u).kind
                    if case .magic_call(ot_mk, _) = ot_k:
                        if ot_mk == AstMagicKind.magic_type_of:
                            out_is_type_of = True
                    elif case .call(ot_ce, _) = ot_k:
                        var ot_cu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            ot_ce
                        )
                        if ot_cu.is_valid():
                            if case .decl_ref(ot_sym, _) = (
                                dm.files.asts[Int(ast_idx)].get_expr(ot_cu).kind
                            ):
                                if is_builtin_type_of_callee(
                                    dm.arenas,
                                    dm.pg,
                                    dm.import_resolved_target,
                                    cursor.scope,
                                    ot_sym,
                                ):
                                    out_is_type_of = True
            var out_t = enc_self_tid if (
                as_p.name_sym == StringInterner.SYM_SELF
                and enc_self_tid.is_valid()
                and not is_nested_fn
            ) else cursor.expected_return_type
            var out_needs_reeval = (
                out_is_type_of
                or (
                    as_p.name_sym == StringInterner.SYM_SELF
                    and as_p.type_expr.is_valid()
                )
                or (
                    as_p.name_sym != StringInterner.SYM_SELF
                    and as_p.type_expr.is_valid()
                    and _ast_type_expr_has_subscript_or_fn(
                        dm.files.asts[Int(ast_idx)], as_p.type_expr
                    )
                )
            )
            if (
                not out_t.is_valid() or out_needs_reeval
            ) and as_p.type_expr.is_valid():
                var _sp_ot_diag = diag.begin_spec_scope()
                var ot_tok = solver.begin_trial(diag)
                var ev_ot = _eval_type_expr(
                    make_infer_hooks(),
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    as_p.type_expr,
                    fn_scope,
                )
                solver.rollback_trial(ot_tok, diag)
                diag.end_spec_scope_rollback(_sp_ot_diag)
                if (
                    ev_ot.is_valid()
                    and not dm.arenas.types.is_error_type(ev_ot)
                    and ev_ot != dm.arenas.types.type_type()
                ):
                    out_t = ev_ot
                    if (
                        out_needs_reeval
                        and as_p.name_sym != StringInterner.SYM_SELF
                    ):
                        cursor.expected_return_type = out_t
            if out_t.is_valid():
                var ohits = dm.arenas.scopes.lookup_local(
                    fn_scope, as_p.name_sym
                )
                var o_decl = ohits[0] if len(
                    ohits
                ) > 0 else dm.fn_arg_decls.find(
                    (fn_decl, as_p.name_sym)
                ).or_else(
                    DeclId.INVALID
                )
                var o_anc = o_decl if dm.arenas.decls.is_valid_id(
                    o_decl
                ) else fn_decl
                var out_oid = dm.arenas.origins.intern_param_decl_ref(
                    o_anc, OriginMutability.mut()
                )
                var out_cv_p = CValue(
                    resolve_type_projection_sema(
                        out_t, solver, dm, diag, entry.span
                    ),
                    out_oid,
                    ValueCategory.lvalue,
                    False,
                    None,
                )
                cursor.local_sym_cvalues[as_p.name_sym] = out_cv_p.copy()
                cursor.record_local_binding(
                    fn_decl,
                    FnLocalBindingInfo(
                        o_decl,
                        as_p.name_sym,
                        out_cv_p.type_id,
                        out_oid,
                        ArgConvention.out,
                        True,
                        True,
                        False,
                        False,
                        as_p.span,
                    ),
                )
                if dm.arenas.decls.is_valid_id(o_decl):
                    cursor.local_cvalues[o_decl] = out_cv_p^
                    cursor.local_sym_decls[as_p.name_sym] = o_decl


@inline(.never)
def _fn_body_reeval_return_type_subscript(
    ast_idx: UInt32,
    dd: AstDefDecl,
    fn_scope: ScopeId,
    fn_had_bg_syn_arg: Bool,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    if _ast_type_expr_has_subscript_or_fn(
        dm.files.asts[Int(ast_idx)], dd.sig.return_type
    ):
        var saved_rt_syms_r = cf_ctx.exec.runtime_arg_syms.copy()
        var saved_rt_types_r = cf_ctx.exec.runtime_arg_types.copy()
        var rt_arg_syms_ret = Set[UInt32]()
        for lsc_e in cursor.local_sym_cvalues.items():
            if not lsc_e.value.is_comptime and lsc_e.value.type_id.is_valid():
                rt_arg_syms_ret.add(lsc_e.key)
                cf_ctx.exec.runtime_arg_syms.add(lsc_e.key)
                cf_ctx.exec.runtime_arg_types[lsc_e.key] = lsc_e.value.type_id
        var _sp_rt2 = diag.begin_spec_scope()
        var rt_st2 = solver.eval_ctx.begin_speculative_diags()
        var ast_rt2 = _eval_type_expr(
            make_infer_hooks(),
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            dd.sig.return_type,
            fn_scope,
        )
        cf_ctx.exec.runtime_arg_syms = saved_rt_syms_r^
        cf_ctx.exec.runtime_arg_types = saved_rt_types_r^
        var rt_failed_chain = cf_ctx.recursion.last_failed_alias_chain.copy()
        var rt_errs2 = List[Tuple[String, FileSpan, String]]()
        if _type_contains_error(ast_rt2, dm):
            for r_i in range(Int(_sp_rt2), len(diag.spec_records)):
                if (
                    not diag.is_record_discarded(diag.spec_records[r_i].id)
                    and diag.spec_records[r_i].severity
                    == DiagnosticSeverity.error
                    and (
                        diag.spec_records[r_i].code == "trait-not-implemented"
                        or diag.spec_records[r_i].code == "invalid-param-value"
                        or diag.spec_records[r_i].code == "unsatisfied-where"
                        or diag.spec_records[r_i].code == "where-violated"
                        or (
                            diag.spec_records[r_i].code == "type-mismatch"
                            and "MutOrigin" in diag.spec_records[r_i].message
                        )
                        or (
                            len(rt_failed_chain) > 0
                            and not _is_nonfatal_ct_eval_fallback_code(
                                diag.spec_records[r_i].code
                            )
                        )
                    )
                ):
                    rt_errs2.append(
                        (
                            diag.spec_records[r_i].code,
                            diag.spec_records[r_i].span,
                            diag.spec_records[r_i].message,
                        )
                    )
        solver.eval_ctx.discard_speculative_diags(rt_st2, diag)
        solver.eval_ctx.end_speculative_diags(rt_st2, diag, commit=False)
        diag.end_spec_scope_rollback(_sp_rt2)
        if len(rt_errs2) > 0:
            var prev_rt_did = _find_existing_failed_alias_diag(
                cursor, DeclId.INVALID, rt_failed_chain
            )
            if prev_rt_did.is_valid():
                _record_failed_alias_chain(
                    cursor,
                    DeclId.INVALID,
                    rt_failed_chain,
                    prev_rt_did,
                )
                cursor.expected_return_type = dm.arenas.types.make_error_type(
                    prev_rt_did
                )
            else:
                for re_i in range(len(rt_errs2)):
                    var rerr_id = diag.emit(
                        rt_errs2[re_i][0],
                        rt_errs2[re_i][1],
                        rt_errs2[re_i][2],
                    )
                    if re_i == 0 and len(rt_failed_chain) > 0:
                        _record_failed_alias_chain(
                            cursor,
                            DeclId.INVALID,
                            rt_failed_chain,
                            rerr_id,
                        )
                    cursor.expected_return_type = (
                        dm.arenas.types.make_error_type(rerr_id)
                    )
        elif (
            ast_rt2.is_valid()
            and not _type_contains_error(ast_rt2, dm)
            and ast_rt2 != dm.arenas.types.type_type()
            and ast_rt2 != dm.arenas.types.non_struct_type()
            and (
                ast_rt2 != dm.arenas.types.none_type()
                or not cursor.expected_return_type.is_valid()
                or cursor.expected_return_type == dm.arenas.types.type_type()
                or cursor.expected_return_type
                == dm.arenas.types.non_struct_type()
                or cursor.expected_return_type == dm.arenas.types.none_type()
            )
        ):
            var rt_is_type_of_or_placeholder = (
                not cursor.expected_return_type.is_valid()
                or cursor.expected_return_type == dm.arenas.types.type_type()
                or cursor.expected_return_type
                == dm.arenas.types.non_struct_type()
                or cursor.expected_return_type == dm.arenas.types.none_type()
            )
            if not rt_is_type_of_or_placeholder:
                if _ast_expr_contains_type_of(
                    dm.files.asts[Int(ast_idx)],
                    dm,
                    dd.sig.return_type,
                    0,
                    cursor.scope,
                ):
                    rt_is_type_of_or_placeholder = True
                elif fn_had_bg_syn_arg or _ast_expr_references_rt_arg_attr(
                    dm.files.asts[Int(ast_idx)],
                    dd.sig.return_type,
                    rt_arg_syms_ret,
                ):
                    var cur_rt_is_ref = False
                    var ast_rt_is_ref = False
                    var crt_c = pre_align_param(
                        cursor.expected_return_type, dm.arenas.types
                    )
                    if crt_c.is_valid() and Int(crt_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(_, _, _) = (
                            dm.arenas.types.get(crt_c).kind
                        ):
                            cur_rt_is_ref = True
                    var art_c = pre_align_param(ast_rt2, dm.arenas.types)
                    if art_c.is_valid() and Int(art_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(_, _, _) = (
                            dm.arenas.types.get(art_c).kind
                        ):
                            ast_rt_is_ref = True
                    if not cur_rt_is_ref or ast_rt_is_ref:
                        rt_is_type_of_or_placeholder = True
            if rt_is_type_of_or_placeholder:
                cursor.expected_return_type = ast_rt2


@inline(.never)
def _fn_body_check_return_bounds_and_val(
    fn_decl: DeclId,
    enc_type: DeclId,
    ast_idx: UInt32,
    dd: AstDefDecl,
    fn_scope: ScopeId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    if (
        cursor.expected_return_type.is_valid()
        and not _type_contains_error_cached(
            cursor.expected_return_type, dm, solver
        )
    ):
        var r_bnd = check_type_param_bounds_deep(
            cursor.expected_return_type,
            solver,
            dm,
            diag,
            _expr_span(cursor, dm, dd.sig.return_type),
            enc_decl=fn_decl,
            enc_type=enc_type,
        )
        if (
            not r_bnd[0]
            and dm.arenas.decls.is_valid_id(enc_type)
            and (
                dm.arenas.decls.get_entry(enc_type).kind == DeclKind.trait_decl
            )
        ):
            # `decl_bridge` may erase trait-associated comptime values
            # (`Self.dtype` in `SIMD[Self.dtype, ...]`) to their value
            # type (`DType`); re-evaluate via AST before reporting.
            var _sp_tr_rb_d = diag.begin_spec_scope()
            var tr_rb_st = solver.eval_ctx.begin_speculative_diags()
            var tr_rb_t = _eval_type_expr(
                make_infer_hooks(),
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                dd.sig.return_type,
                fn_scope,
            )
            solver.eval_ctx.discard_speculative_diags(tr_rb_st, diag)
            solver.eval_ctx.end_speculative_diags(tr_rb_st, diag, commit=False)
            diag.end_spec_scope_rollback(_sp_tr_rb_d)
            if tr_rb_t.is_valid() and not _type_contains_error(tr_rb_t, dm):
                r_bnd = check_type_param_bounds_deep(
                    tr_rb_t,
                    solver,
                    dm,
                    diag,
                    _expr_span(cursor, dm, dd.sig.return_type),
                )
        if not r_bnd[0]:
            var r_bnd_code = (
                "type-mismatch" if r_bnd[2]
                == CandidateFailKind.arg_type_mismatch else "trait-not-implemented"
            )
            _emit_or_dedup_bound_err_via_alias_ast(
                cursor.file_id,
                cursor.ast_idx,
                dd.sig.return_type,
                fn_scope,
                r_bnd[1],
                _expr_span(cursor, dm, dd.sig.return_type),
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                fallback_code=r_bnd_code,
            )
    var need_ret_val_chk = (
        not cursor.expected_return_type.is_valid()
        or _needs_ast_param_type_re_eval_cached(
            cursor.expected_return_type, dm, solver
        )
    )
    if not need_ret_val_chk:
        var rtu_chk = dm.files.asts[Int(ast_idx)].unwrap_parens(
            dd.sig.return_type
        )
        if rtu_chk.is_valid():
            if case .binary_op(AstBinaryOp.type_pat, _, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(rtu_chk).kind
            ):
                need_ret_val_chk = True
    if need_ret_val_chk:
        var _sp_rvc = diag.begin_spec_scope()
        var rt_ev = _eval_type_expr(
            make_infer_hooks(),
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            dd.sig.return_type,
            fn_scope,
        )
        var rvc_errs = List[Tuple[String, FileSpan, String]]()
        if _type_contains_error(rt_ev, dm):
            for r_i in range(Int(_sp_rvc), len(diag.spec_records)):
                if (
                    not diag.is_record_discarded(diag.spec_records[r_i].id)
                    and diag.spec_records[r_i].severity
                    == DiagnosticSeverity.error
                    and (
                        diag.spec_records[r_i].code == "undeclared-identifier"
                        or diag.spec_records[r_i].code
                        == "closure-trait-composition"
                        or diag.spec_records[r_i].code
                        == "invalid-trait-composition"
                        or diag.spec_records[r_i].code
                        == "trait-composition-alias-conflict"
                        or diag.spec_records[r_i].code
                        == "inferred-member-in-type-annotation"
                        or (
                            not cursor.in_uninstantiated_generic
                            and diag.spec_records[r_i].code
                            == "undefined-member"
                        )
                    )
                ):
                    rvc_errs.append(
                        (
                            diag.spec_records[r_i].code,
                            diag.spec_records[r_i].span,
                            diag.spec_records[r_i].message,
                        )
                    )
        diag.end_spec_scope_rollback(_sp_rvc)
        for rvi in range(len(rvc_errs)):
            _ = diag.emit(
                rvc_errs[rvi][0],
                rvc_errs[rvi][1],
                rvc_errs[rvi][2],
            )


@inline(.never)
def _check_fn_body_bind_signature(
    fn_decl: DeclId,
    entry: DeclEntry,
    is_nested_fn: Bool,
    enc_type: DeclId,
    ast_idx: UInt32,
    dd: AstDefDecl,
    fn_scope: ScopeId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut fn_had_skolemized_wild_origin: Bool,
):
    var fsig = dm.arenas.decls.get_signature(fn_decl).copy()
    var sig_tup_opt = _unpack_fn_or_generator_sig(dm.arenas.types, fsig.type_id)
    _check_fn_body_init_ret_and_err_types(
        entry, sig_tup_opt, cursor, solver, dm, diag
    )
    _check_fn_body_install_fn_where_assumptions(
        fn_decl, enc_type, ast_idx, solver, dm, diag
    )
    _check_fn_body_install_enc_type_where_and_aliases(
        fn_decl,
        entry,
        enc_type,
        ast_idx,
        dd,
        fn_scope,
        sig_tup_opt,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
    )
    var enc_self_tid = TypeId.INVALID
    if dm.arenas.decls.is_valid_id(enc_type):
        if not dm.arenas.decls.has_signature(enc_type):
            try:
                _ = solver.materialize_decl_sig(dm, diag, enc_type, entry.span)
            except:
                pass
        enc_self_tid = _make_enclosing_struct_self_type(dm, enc_type)
    var fn_is_static = dm.arenas.types.fn_metadata(
        sig_tup_opt.value()[3]
    ).is_static if sig_tup_opt else False
    var ast_params_snap = _check_fn_body_eval_generic_params(
        ast_idx, dd, fn_scope, cursor, cf_ctx, solver, dm, diag
    )
    var a_specs = List[FnParamSpec]()
    var ast_args_snap = List[AstParamSpec]()
    _check_fn_body_prebind_runtime_args(
        ast_idx,
        dd,
        fn_scope,
        sig_tup_opt,
        ast_params_snap,
        cursor,
        cf_ctx,
        dm,
        diag,
        a_specs,
        ast_args_snap,
    )
    var fn_own_bound_syms = Set[UInt32]()
    var nested_sig_changed = False
    var fn_had_bg_syn_arg = False
    var bg_orig_to_syn = Dict[DeclId, ParamExprId]()
    var bg_orig_ambig = Set[DeclId]()
    var nested_repaired_args = a_specs.copy()
    for ai in range(len(a_specs)):
        _check_fn_body_bind_single_arg(
            fn_decl,
            entry,
            is_nested_fn,
            enc_type,
            ast_idx,
            fn_scope,
            enc_self_tid,
            fn_is_static,
            a_specs,
            ast_args_snap,
            ai,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            nested_repaired_args,
            nested_sig_changed,
            bg_orig_to_syn,
            bg_orig_ambig,
            fn_had_bg_syn_arg,
            fn_had_skolemized_wild_origin,
            fn_own_bound_syms,
        )
    _check_fn_body_update_nested_sig_and_out_args(
        fn_decl,
        entry,
        is_nested_fn,
        ast_idx,
        fn_scope,
        enc_self_tid,
        nested_sig_changed,
        nested_repaired_args,
        bg_orig_to_syn,
        ast_args_snap,
        fn_own_bound_syms,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
    )
    if dd.sig.return_type.is_valid() and not entry.is_erroneous:
        _fn_body_reeval_return_type_subscript(
            ast_idx,
            dd,
            fn_scope,
            fn_had_bg_syn_arg,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
        )
        _fn_body_check_return_bounds_and_val(
            fn_decl,
            enc_type,
            ast_idx,
            dd,
            fn_scope,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
        )


@inline(.never)
def _check_fn_body_finalize_ret_and_named_out(
    fn_decl: DeclId,
    entry: DeclEntry,
    enc_type: DeclId,
    ast_idx: UInt32,
    dd: AstDefDecl,
    fn_scope: ScopeId,
    fn_had_skolemized_wild_origin: Bool,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    var chk_ps = dm.files.asts[Int(ast_idx)].view_params(dd.sig.params)
    var chk_p_spans = List[Tuple[ExprId, FileSpan]](capacity=len(chk_ps))
    for cpi in range(len(chk_ps)):
        if chk_ps[cpi].type_expr.is_valid():
            chk_p_spans.append((chk_ps[cpi].type_expr, chk_ps[cpi].span))
    var chk_as = dm.files.asts[Int(ast_idx)].view_params(dd.sig.args)
    var chk_a_spans = List[Tuple[ExprId, FileSpan]](capacity=len(chk_as))
    for cai in range(len(chk_as)):
        if chk_as[cai].type_expr.is_valid():
            chk_a_spans.append((chk_as[cai].type_expr, chk_as[cai].span))
    for cpi in range(len(chk_p_spans)):
        if _contains_inferred_attr_ref(
            dm.files.asts[Int(ast_idx)], chk_p_spans[cpi][0]
        ):
            _ = diag.emit(
                "inferred-member-in-type-annotation",
                chk_p_spans[cpi][1],
                "cannot resolve inferred member in type annotation",
            )
    for cai in range(len(chk_a_spans)):
        if _contains_inferred_attr_ref(
            dm.files.asts[Int(ast_idx)], chk_a_spans[cai][0]
        ):
            _ = diag.emit(
                "inferred-member-in-type-annotation",
                chk_a_spans[cai][1],
                "cannot resolve inferred member in type annotation",
            )
    if dd.sig.return_type.is_valid() and _contains_inferred_attr_ref(
        dm.files.asts[Int(ast_idx)], dd.sig.return_type
    ):
        _ = diag.emit(
            "inferred-member-in-type-annotation",
            _expr_span(cursor, dm, dd.sig.return_type),
            "cannot resolve inferred member in type annotation",
        )

    var ast_ret_e = dd.sig.return_type
    if ast_ret_e.is_valid():
        var _sp_rt = diag.begin_spec_scope()
        var rt_tok = solver.begin_trial(diag)
        var ast_rt = _eval_type_expr(
            make_infer_hooks(),
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_ret_e,
            fn_scope,
        )
        var rt_errs = List[Tuple[String, FileSpan, String]]()
        if not entry.is_erroneous and _type_contains_error(ast_rt, dm):
            var allow_rt_undef = not cursor.in_uninstantiated_generic and (
                not cursor.expected_return_type.is_valid()
                or cursor.expected_return_type == dm.arenas.types.none_type()
                or _needs_ast_param_type_re_eval(
                    cursor.expected_return_type, dm
                )
            )
            for r_i in range(Int(_sp_rt), len(diag.spec_records)):
                if (
                    not diag.is_record_discarded(diag.spec_records[r_i].id)
                    and diag.spec_records[r_i].severity
                    == DiagnosticSeverity.error
                    and (
                        diag.spec_records[r_i].code
                        == "param-unbound-member-alias"
                        or (
                            allow_rt_undef
                            and (
                                diag.spec_records[r_i].code
                                == "undeclared-identifier"
                                or diag.spec_records[r_i].code
                                == "undefined-member"
                            )
                        )
                    )
                ):
                    rt_errs.append(
                        (
                            diag.spec_records[r_i].code,
                            diag.spec_records[r_i].span,
                            diag.spec_records[r_i].message,
                        )
                    )
        solver.rollback_trial(rt_tok, diag)
        diag.end_spec_scope_rollback(_sp_rt)
        for re_i in range(len(rt_errs)):
            var rerr_id = diag.emit(
                rt_errs[re_i][0], rt_errs[re_i][1], rt_errs[re_i][2]
            )
            if rerr_id.is_valid():
                cursor.expected_return_type = dm.arenas.types.make_error_type(
                    rerr_id
                )
        if ast_rt.is_valid() and not dm.arenas.types.is_error_type(ast_rt):
            var res_ast_rt = resolve_type_projection_sema(
                ast_rt, solver, dm, diag, entry.span
            )
            var cur_rt = cursor.expected_return_type
            var should_replace_rt = False
            if (
                not cur_rt.is_valid()
                or dm.arenas.types.is_error_type(cur_rt)
                or cur_rt == dm.arenas.types.none_type()
                or _needs_ast_param_type_re_eval(cur_rt, dm)
            ) and not _needs_ast_param_type_re_eval(res_ast_rt, dm):
                should_replace_rt = True
            elif case .some(at_tup) = _extract_struct_type_and_params(
                dm.arenas.types, res_ast_rt
            ):
                if case .some(ct_tup) = _extract_struct_type_and_params(
                    dm.arenas.types, cur_rt
                ):
                    var at_u = unwrap_import_decl_fast(dm, at_tup[0])
                    var ct_u = unwrap_import_decl_fast(dm, ct_tup[0])
                    if at_u == ct_u:
                        var rt_k = dm.arenas.std_symbols.kind_of_decl(at_u)
                        if (
                            rt_k == StdSymbolKind.span
                            or rt_k == StdSymbolKind.string_span
                            or rt_k == StdSymbolKind.pointer
                            or rt_k == StdSymbolKind.unsafe_pointer
                            or rt_k == StdSymbolKind.mut_span
                            or rt_k == StdSymbolKind.mut_pointer
                        ) and (
                            fn_had_skolemized_wild_origin
                            or not is_symbolic_or_deferred_type(dm, res_ast_rt)
                            or is_symbolic_or_deferred_type(dm, cur_rt)
                        ):
                            should_replace_rt = True
            if should_replace_rt:
                var eff_ret = res_ast_rt
                var rtc = pre_align_param(eff_ret, dm.arenas.types)
                if rtc.is_valid() and Int(rtc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(rt_in, _, _) = dm.arenas.types.get(
                        rtc
                    ).kind:
                        eff_ret = resolve_type_projection_sema(
                            rt_in, solver, dm, diag, entry.span
                        )
                cursor.expected_return_type = (
                    _normalize_enclosing_param_index_to_decl(
                        eff_ret, enc_type, dm
                    )
                )
        var rtc_sig = pre_align_param(
            cursor.expected_return_type, dm.arenas.types
        )
        if rtc_sig.is_valid() and Int(rtc_sig.raw) < Int(
            dm.arenas.types.count()
        ):
            if case .ref_type(rt_in_sig, _, _) = dm.arenas.types.get(
                rtc_sig
            ).kind:
                cursor.expected_return_type = (
                    _normalize_enclosing_param_index_to_decl(
                        resolve_type_projection_sema(
                            rt_in_sig, solver, dm, diag, entry.span
                        ),
                        enc_type,
                        dm,
                    )
                )
    cursor.expected_return_type = _normalize_enclosing_param_index_to_decl(
        cursor.expected_return_type, enc_type, dm
    )
    var rtc_fin = pre_align_param(cursor.expected_return_type, dm.arenas.types)
    if rtc_fin.is_valid() and Int(rtc_fin.raw) < Int(dm.arenas.types.count()):
        if case .ref_type(rt_in_fin, _, _) = dm.arenas.types.get(rtc_fin).kind:
            cursor.expected_return_type = (
                _normalize_enclosing_param_index_to_decl(
                    resolve_type_projection_sema(
                        rt_in_fin, solver, dm, diag, entry.span
                    ),
                    enc_type,
                    dm,
                )
            )
    var out_ast_v = dm.files.asts[Int(ast_idx)].view_params(dd.sig.args)
    var out_ast_snap = List[AstParamSpec](capacity=len(out_ast_v))
    for oai in range(len(out_ast_v)):
        out_ast_snap.append(out_ast_v[oai])
    for aai in range(len(out_ast_snap)):
        var aag = out_ast_snap[aai]
        if (
            aag.convention == AstArgConvention.out
            and aag.name_sym != 0
            and aag.name_sym != StringInterner.SYM_SELF
            and aag.name_sym not in cursor.local_sym_cvalues
        ):
            var out_t = cursor.expected_return_type
            if (
                not out_t.is_valid()
                or out_t == dm.arenas.types.none_type()
                or _needs_ast_param_type_re_eval(out_t, dm)
            ) and aag.type_expr.is_valid():
                var _sp_ot_diag = diag.begin_spec_scope()
                var ot_tok = solver.begin_trial(diag)
                var ev_ot = _eval_type_expr(
                    make_infer_hooks(),
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    aag.type_expr,
                    fn_scope,
                )
                solver.rollback_trial(ot_tok, diag)
                diag.end_spec_scope_rollback(_sp_ot_diag)
                if ev_ot.is_valid() and not dm.arenas.types.is_error_type(
                    ev_ot
                ):
                    out_t = _normalize_enclosing_param_index_to_decl(
                        resolve_type_projection_sema(
                            ev_ot, solver, dm, diag, entry.span
                        ),
                        enc_type,
                        dm,
                    )
            var out_o = dm.arenas.origins.intern_param_decl_ref(
                fn_decl, OriginMutability.mut()
            )
            cursor.local_sym_cvalues[aag.name_sym] = CValue(
                out_t, out_o, ValueCategory.lvalue, False, None
            )


@inline(.never)
def _check_fn_body_bridge_enc_aliases_and_ast_where(
    fn_decl: DeclId,
    entry: DeclEntry,
    enc_type: DeclId,
    ast_idx: UInt32,
    dd: AstDefDecl,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    # Bridge 0-param struct type aliases (e.g. `comptime O = Tuple[*Self.ResElems]`,
    # `comptime I = Self.fns[0].I`) with their live AST-evaluated PValue so
    # `Self.O == Other.I` matches `type_projection(Self, O)` and AST comptime
    # evaluation inside `where` predicates (`AllPipeable`, `AllSameInput`).
    if (
        dm.arenas.decls.is_valid_id(enc_type)
        and dm.arenas.decls.get_entry(enc_type).kind == DeclKind.struct_decl
        and dm.arenas.decls.get_entry(enc_type).source_kind
        == DeclOriginSource.mojo_source
        and dm.arenas.decls.has_body(enc_type)
    ):
        var ch_ev_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(enc_type).child_decls
        )
        var ch_ev_snap = List[DeclId](capacity=len(ch_ev_v))
        for cei in range(len(ch_ev_v)):
            ch_ev_snap.append(ch_ev_v[cei])
        for cei in range(len(ch_ev_snap)):
            var md_ev = unwrap_import_decl_fast(dm, ch_ev_snap[cei])
            if not dm.arenas.decls.is_valid_id(md_ev):
                continue
            var me_ev = dm.arenas.decls.get_entry(md_ev).copy()
            if (
                me_ev.kind != DeclKind.alias_decl
                or me_ev.source_kind != DeclOriginSource.mojo_source
                or me_ev.is_erroneous
            ):
                continue
            if case .some(mref_ev) = dm.decl_ast_ref.find(md_ev):
                var mfid_ev = mref_ev[0]
                var msid_ev = mref_ev[1]
                if not dm.files.has_file(mfid_ev):
                    continue
                var mai_ev = dm.files.entries[Int(mfid_ev.raw)].ast_idx
                if mai_ev == 0xFFFF_FFFF or Int(mai_ev) >= len(dm.files.asts):
                    continue
                if case .comptime_decl(mcdi_ev) = (
                    dm.files.asts[Int(mai_ev)].get_stmt(msid_ev).kind
                ):
                    var mcd_ev = dm.files.asts[Int(mai_ev)].get_comptime_decl(
                        mcdi_ev
                    )
                    if (
                        mcd_ev.params.is_empty()
                        and mcd_ev.init_expr.is_valid()
                        and not mcd_ev.type_ann.is_valid()
                    ):
                        var ct_tok_ev = (
                            solver.eval_ctx.begin_speculative_diags()
                        )
                        var ev_al_r = eval_comptime_ast_expr(
                            mfid_ev,
                            mai_ev,
                            mcd_ev.init_expr,
                            me_ev.scope,
                            dm,
                            diag,
                            solver.eval_ctx,
                            cf_ctx,
                            require_comptime=False,
                        )
                        solver.eval_ctx.discard_speculative_diags(
                            ct_tok_ev, diag
                        )
                        solver.eval_ctx.end_speculative_diags(
                            ct_tok_ev, diag, commit=False
                        )
                        if ev_al_r.kind != EvalOutcomeKind.error_poisoned:
                            var ok_ev_v = True
                            match ev_al_r.value:
                                case .none_val() | .ellipsis_val():
                                    ok_ev_v = False
                                case .type_val(et_v):
                                    if dm.arenas.types.is_error_type(et_v):
                                        ok_ev_v = False
                                case _:
                                    pass
                            if ok_ev_v:
                                var raw_ev_pe = _pvalue_to_param_expr(
                                    dm.arenas.param_exprs, ev_al_r.value
                                )
                                if raw_ev_pe.is_valid():
                                    var lhs_tp_ev = (
                                        dm.arenas.param_exprs.make_type(
                                            dm.arenas.types.intern(
                                                TypeKind.type_projection(
                                                    TypeId.INVALID,
                                                    md_ev,
                                                    ParamExprId.INVALID,
                                                )
                                            )
                                        )
                                    )
                                    if raw_ev_pe != lhs_tp_ev:
                                        solver.eval_ctx.assumptions.union_eq(
                                            lhs_tp_ev, raw_ev_pe
                                        )
                                    var norm_ev_pe = resolve_mojo_source_alias_refs_in_pe(
                                        dm,
                                        diag,
                                        _normalize_where_conforms_to_param_decls(
                                            raw_ev_pe,
                                            fn_decl,
                                            enc_type,
                                            dm,
                                            diag,
                                        ),
                                    )
                                    if (
                                        norm_ev_pe.is_valid()
                                        and norm_ev_pe != lhs_tp_ev
                                    ):
                                        solver.eval_ctx.assumptions.union_eq(
                                            lhs_tp_ev, norm_ev_pe
                                        )

    # Also push AST-evaluated conjuncts of enclosing `where` clauses now that
    # `Self` and generic params are live-bound in `solver.eval_ctx` so local
    # `comptime Res = Struct[*_concat[...]]` matches `where Pred[_concat[...]]`.
    var ast_wc_v = dm.files.asts[Int(ast_idx)].view_constraints(
        dd.sig.where_clauses
    )
    if len(ast_wc_v) > 0:
        var wc_work = List[ExprId](capacity=len(ast_wc_v))
        for awi in range(len(ast_wc_v)):
            if ast_wc_v[awi].condition.is_valid():
                wc_work.append(ast_wc_v[awi].condition)
        var wc_wi = 0
        while wc_wi < len(wc_work) and wc_wi < 32:
            var wc_cu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                wc_work[wc_wi]
            )
            wc_wi += 1
            if not wc_cu.is_valid():
                continue
            if case .binary_op(wc_bop, wc_l, wc_r) = (
                dm.files.asts[Int(ast_idx)].get_expr(wc_cu).kind
            ):
                if wc_bop == AstBinaryOp.bool_and:
                    if wc_l.is_valid():
                        wc_work.append(wc_l)
                    if wc_r.is_valid():
                        wc_work.append(wc_r)
                    continue
            _push_lowered_where_cond_assumptions(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                wc_cu,
                entry.span,
                invert=False,
            )


@inline(.never)
def _check_def_decl_body_impl(
    fn_decl: DeclId,
    entry: DeclEntry,
    is_nested_fn: Bool,
    fid: FileId,
    ast_idx: UInt32,
    dd_idx: UInt32,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
    var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(dd.body)
    var bstmts = List[StmtId](capacity=len(bview))
    for i in range(len(bview)):
        bstmts.append(bview[i])
    var fn_scope = dm.arenas.decls.get_signature(
        fn_decl
    ).members_scope if dm.arenas.decls.has_signature(fn_decl) else entry.scope
    var saved_fid = cursor.file_id
    var saved_ast = cursor.ast_idx
    var saved_scope = cursor.scope
    var saved_enc = cursor.enclosing_decl
    var saved_enc_type = cursor.enclosing_type_decl
    var saved_ret = cursor.expected_return_type
    var saved_err = cursor.expected_error_type
    var saved_raises = cursor.fn_raises
    var saved_uninst = cursor.in_uninstantiated_generic
    var saved_can_imp = solver.deferred_ctx.can_declare_implicit
    var saved_cvals = cursor.local_cvalues.copy()
    var saved_syms = cursor.local_sym_decls.copy()
    var saved_sym_cvals = cursor.local_sym_cvalues.copy()
    var saved_imm_cap_decls = cursor.imm_capture_decls.copy()
    var saved_imm_cap_syms = cursor.imm_capture_syms.copy()
    cursor.imm_capture_decls = Set[DeclId]()
    cursor.imm_capture_syms = Set[UInt32]()
    var fn_had_skolemized_wild_origin = False
    _check_fn_body_setup_nested_imm_caps(
        fn_decl, is_nested_fn, ast_idx, dd, cursor, dm
    )
    var saved_block_depth_fn = cursor.block_depth
    cursor.file_id = fid
    cursor.ast_idx = ast_idx
    cursor.scope = fn_scope
    cursor.enclosing_decl = fn_decl
    cursor.block_depth = 0
    var enc_type = _check_fn_body_resolve_enclosing_type(entry, dm, diag)
    cursor.enclosing_type_decl = enc_type
    cursor.in_uninstantiated_generic = (
        saved_uninst or _is_uninstantiated_generic_fn(fn_decl, dm)
    ) if is_nested_fn else _is_uninstantiated_generic_fn(fn_decl, dm)
    solver.deferred_ctx.can_declare_implicit = cursor.in_uninstantiated_generic
    var saved_vpack_syms = cf_ctx.exec.variadic_pack_syms.copy()
    var saved_rt_arg_syms = cf_ctx.exec.runtime_arg_syms.copy()
    var saved_rt_arg_types = cf_ctx.exec.runtime_arg_types.copy()
    if not is_nested_fn:
        cf_ctx.exec.variadic_pack_syms.clear()
        cf_ctx.exec.runtime_arg_syms.clear()
        cf_ctx.exec.runtime_arg_types.clear()
    var scope_guard = solver.eval_ctx.push_assumption_scope()
    var fdepth = solver.eval_ctx.push_frame()
    if dm.arenas.decls.has_signature(fn_decl):
        _check_fn_body_bind_signature(
            fn_decl,
            entry,
            is_nested_fn,
            enc_type,
            ast_idx,
            dd,
            fn_scope,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            fn_had_skolemized_wild_origin,
        )
    _check_fn_body_finalize_ret_and_named_out(
        fn_decl,
        entry,
        enc_type,
        ast_idx,
        dd,
        fn_scope,
        fn_had_skolemized_wild_origin,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
    )
    _check_fn_body_bridge_enc_aliases_and_ast_where(
        fn_decl, entry, enc_type, ast_idx, dd, cursor, cf_ctx, solver, dm, diag
    )
    var fn_where_pruned = False
    var fn_wc_conds = List[ExprId]()
    var fn_wc_v = dm.files.asts[Int(ast_idx)].view_constraints(
        dd.sig.where_clauses
    )
    for fwi in range(len(fn_wc_v)):
        if fn_wc_v[fwi].condition.is_valid():
            fn_wc_conds.append(fn_wc_v[fwi].condition)
    if len(fn_wc_conds) > 0:
        for fwi in range(len(fn_wc_conds)):
            var fw_cond = fn_wc_conds[fwi]
            var _sp_fw = diag.begin_spec_scope()
            var fw_tok = solver.eval_ctx.begin_speculative_diags()
            var fw_er = eval_comptime_ast_expr(
                fid,
                ast_idx,
                fw_cond,
                fn_scope,
                dm,
                diag,
                solver.eval_ctx,
                cf_ctx,
                require_comptime=True,
                is_unevaluated=True,
            )
            solver.eval_ctx.discard_speculative_diags(fw_tok, diag)
            solver.eval_ctx.end_speculative_diags(fw_tok, diag, commit=False)
            diag.end_spec_scope_rollback(_sp_fw)
            if fw_er.kind != EvalOutcomeKind.error_poisoned:
                var fw_v = prove_bool_expr(
                    solver.eval_ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    fw_er.value,
                )
                if fw_v == TriBool.no:
                    fn_where_pruned = True
                    cursor.pruned_fn_decls.add(fn_decl)
                    break
    var body_def_mark = len(solver.deferred_ctx.obligations)
    if not fn_where_pruned:
        for bi in range(len(bstmts)):
            var bcf = check_stmt(cursor, cf_ctx, solver, dm, diag, bstmts[bi])
            if bcf == InferControlFlow.comptime_pruned:
                break
    if len(solver.deferred_ctx.obligations) > body_def_mark:
        discharge_deferred_obligations(
            body_def_mark,
            is_body_exit=True,
            cursor=cursor,
            solver=solver,
            dm=dm,
            diag=diag,
        )
    solver.eval_ctx.pop_frame(fdepth)
    solver.eval_ctx.pop_assumption_scope(scope_guard)
    cf_ctx.exec.variadic_pack_syms = saved_vpack_syms^
    cf_ctx.exec.runtime_arg_syms = saved_rt_arg_syms^
    cf_ctx.exec.runtime_arg_types = saved_rt_arg_types^
    cursor.file_id = saved_fid
    cursor.ast_idx = saved_ast
    cursor.scope = saved_scope
    cursor.enclosing_decl = saved_enc
    cursor.block_depth = saved_block_depth_fn
    cursor.enclosing_type_decl = saved_enc_type
    cursor.expected_return_type = saved_ret
    cursor.expected_error_type = saved_err
    cursor.fn_raises = saved_raises
    cursor.in_uninstantiated_generic = saved_uninst
    solver.deferred_ctx.can_declare_implicit = saved_can_imp
    cursor.local_cvalues = saved_cvals^
    cursor.local_sym_decls = saved_syms^
    cursor.local_sym_cvalues = saved_sym_cvals^
    cursor.imm_capture_decls = saved_imm_cap_decls^
    cursor.imm_capture_syms = saved_imm_cap_syms^


def check_decl_body(
    fn_decl: DeclId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    """Checks a function/method declaration body under its parameter & `where` scope.
    """
    if cursor.cancelled or cursor.cancel.is_cancelled():
        cursor.cancelled = True
        return
    if (
        not dm.arenas.decls.is_valid_id(fn_decl)
        or fn_decl in cursor.active_decl_checks
    ):
        return
    var entry = dm.arenas.decls.get_entry(fn_decl).copy()
    var is_nested_fn = (
        entry.parent_decl.is_valid()
        and dm.arenas.decls.is_valid_id(entry.parent_decl)
        and dm.arenas.decls.get_entry(entry.parent_decl).kind
        == DeclKind.fn_decl
    )
    if not is_nested_fn:
        solver.eval_ctx.budget.steps_used = 0
    if entry.is_erroneous or entry.source_kind != DeclOriginSource.mojo_source:
        return
    cursor.active_decl_checks.add(fn_decl)
    if not dm.arenas.decls.has_signature(fn_decl):
        try:
            _ = solver.materialize_decl_sig(dm, diag, fn_decl, entry.span)
        except:
            pass
    if not dm.arenas.decls.has_body(fn_decl):
        try:
            _ = dm.materialize_decl_body(diag, fn_decl, entry.span)
        except:
            pass
    entry = dm.arenas.decls.get_entry(fn_decl).copy()
    if entry.is_erroneous:
        cursor.active_decl_checks.discard(fn_decl)
        return
    var ref_opt = dm.decl_ast_ref.find(fn_decl)
    if not ref_opt:
        cursor.active_decl_checks.discard(fn_decl)
        return
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        cursor.active_decl_checks.discard(fn_decl)
        return
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF:
        cursor.active_decl_checks.discard(fn_decl)
        return
    var sk = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
    if case .def_decl(dd_idx) = sk:
        _check_def_decl_body_impl(
            fn_decl,
            entry,
            is_nested_fn,
            fid,
            ast_idx,
            dd_idx,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
        )
    cursor.active_decl_checks.discard(fn_decl)
