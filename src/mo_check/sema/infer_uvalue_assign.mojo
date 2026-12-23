"""Phase 3 Inference UValue resolution (.member, initializers), if-expr, lambda synthesis, and lvalue/subscript/tuple assignment."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.eval.assumptions import EvalOutcomeKind
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    eval_comptime_ast_expr,
)
from mo_check.eval.propositions import prove_bool_expr
from mo_check.ir.decls import DeclKind
from mo_check.ir.ids import (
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
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.loader.bridge_types import (
    _map_ast_arg_convention,
    _map_ast_passing_kind,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.overload import (
    OverloadResolver,
    _extract_struct_type_and_params,
    _lookup_type_methods_in_scope,
    _substitute_type_with_struct_and_fn,
    is_std_none_or_none_struct_type,
    resolve_implicit_conversion,
    resolve_type_call,
)
from mo_check.sema.param_helpers import (
    _conventions_convertible_contravariant,
    _fn_metadata_or_default,
    _unwrap_closure_trait_fn_type,
    is_effectively_raising,
    subst_mojoc_base_type_params,
)
from mo_check.sema.param_inf import (
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    extract_int_from_pe,
    get_int_type_sema,
    is_mutable_lvalue_cvalue,
    is_parametric_tuple_type,
    is_symbolic_or_deferred_type,
    is_tuple_struct_type,
    lookup_std_or_prelude_struct,
    pre_align_param,
    resolve_struct_or_alias_type,
    resolve_type_projection_sema,
    unwrap_import_decl_fast,
    unwrap_struct_generator_type,
)
from mo_check.sema.solver_ctx import (
    AnyValuePayload,
    ArgUnpackStyle,
    CValue,
    CallOperand,
    CallSyntax,
    ExprContext,
    ExprDest,
    ExprDestKind,
    InitializerSyntax,
    OverloadSet,
    PatternDeclKind,
    SolverContext,
    UValue,
    UnresolvedLambdaInfo,
    ValueCategory,
)
from mo_check.syntax.ast import (
    AstArgConvention,
    AstBinaryOp,
    AstCaptureConv,
    AstCaptureItem,
    AstDictEntry,
    AstParamSpec,
    AstUnaryOp,
    FileAstArena,
)
from .infer_attr_sub import _resolve_subscript_expr
from .infer_common_type import (
    _check_implicitly_copyable_type,
    _collect_free_runtime_vars_in_expr,
    _is_concrete_op_struct_target,
    _is_concrete_op_target,
    _is_explicit_imm_origin_pe,
    find_common_type_with_diag,
)
from .infer_core import (
    ClosureCaptureInfo,
    FnLocalBindingInfo,
    InferCursor,
    InferHooks,
    _apply_imm_capture_origin,
    _cvalue_mutability,
    _diag_type_name,
    _expr_contains_uvalue_candidate,
    _expr_span,
    _find_innermost_inferred_attr_ref,
    _has_ast,
    _is_imm_capture_expr,
    _lookup_member_on_struct_or_trait,
    _materialize_cvalue,
    _p3_key,
    _poison_expr,
    _record_expr,
    _simd_fails_bitwise_dtype_constraint,
    _update_decl_resolved_type,
    build_resolved_call_info,
    p3_expr_key,
    resolve_nonmaterializable_target,
)
from .infer_type_eval import _eval_type_expr


def resolve_inferred_base_attr_ref_impl(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    dest: ExprDest,
) -> CValue:
    """Resolves `.member` chain using `dest.get_expected_type_if_specified()` (`05` §3.1, `T2-E14`).
    """
    var span = _expr_span(cursor, dm, expr)
    var expected = dest.get_expected_type_if_specified()
    if not expected.is_valid() or dest.is_null():
        if _has_ast(cursor, dm):
            var inner_empty = _find_innermost_inferred_attr_ref(
                dm.files.asts[Int(cursor.ast_idx)], expr
            )
            if case .some(ie) = inner_empty:
                if ie[1] == StringInterner.SYM_EMPTY:
                    var parse_did = dm.files.asts[
                        Int(cursor.ast_idx)
                    ].partial_expr_diag(ie[0])
                    if not parse_did.is_valid():
                        parse_did = DiagId.INTERNAL_FALLBACK
                    return _poison_expr(
                        cursor, solver, dm, expr, dest, parse_did
                    )
        var did = diag.emit(
            "inferred-member-no-context",
            span,
            "cannot resolve inferred member without a contextual type",
        )
        return _poison_expr(cursor, solver, dm, expr, dest, did)
    if dm.arenas.types.is_error_type(expected):
        var d = DiagId.INVALID
        if case .error_type(ed) = dm.arenas.types.get(expected).kind:
            d = ed
        return _poison_expr(cursor, solver, dm, expr, dest, d)

    if not _has_ast(cursor, dm):
        var did = diag.emit(
            "inferred-member-no-context",
            span,
            "cannot resolve inferred member without a contextual type",
        )
        return _poison_expr(cursor, solver, dm, expr, dest, did)

    var inner_opt = _find_innermost_inferred_attr_ref(
        dm.files.asts[Int(cursor.ast_idx)], expr
    )
    if not inner_opt:
        var did = diag.emit(
            "inferred-member-no-context",
            span,
            "cannot resolve inferred member without a contextual type",
        )
        return _poison_expr(cursor, solver, dm, expr, dest, did)

    var inner_eid = inner_opt.value()[0]
    var syn_key = _p3_key(cursor.file_id, inner_eid)
    var prev_opt = cursor.synthetic_base_override.find(syn_key)
    cursor.synthetic_base_override[syn_key] = expected
    var av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, expr)
    if case .some(prev_val) = prev_opt:
        cursor.synthetic_base_override[syn_key] = prev_val
    else:
        _ = cursor.synthetic_base_override.pop(syn_key, default=TypeId.INVALID)

    return hooks.coerce_to_dest(
        cursor, cf_ctx, solver, dm, diag, av, expr, dest
    )


def _extract_kw_init_field_guidance(
    expected: TypeId,
    kw_sym: UInt32,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    """Resolves expected value `TypeId` for a keyword entry `k = v` in a braced
    initializer `{k = .member}` from matching `__init__` parameter or struct field.
    """
    if kw_sym == 0 or not expected.is_valid():
        return TypeId.INVALID
    var ect = pre_align_param(
        unwrap_struct_generator_type(dm, expected), dm.arenas.types
    )
    if not ect.is_valid() or Int(ect.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    var sd_raw: DeclId
    if case .struct_type(sd_r, _) = dm.arenas.types.get(ect).kind:
        sd_raw = sd_r
    else:
        return TypeId.INVALID
    var sd = _unwrap_import_decl_for_param_inf(dm, diag, solver, sd_raw, span)
    if not dm.arenas.decls.is_valid_id(sd):
        return TypeId.INVALID
    if not dm.arenas.decls.has_body(sd) and not dm.active_decls.contains(sd):
        try:
            _ = dm.materialize_decl_body(diag, sd, span)
        except:
            pass
    if not dm.arenas.decls.has_signature(sd):
        return TypeId.INVALID
    var ms = dm.arenas.decls.get_signature(sd).members_scope
    if not ms.is_valid():
        return TypeId.INVALID
    var inits = dm.arenas.scopes.lookup_local(ms, StringInterner.SYM_INIT)
    var found_t = TypeId.INVALID
    var conflict = False
    for ii in range(len(inits)):
        var id_u = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, inits[ii], span
        )
        if (
            not dm.arenas.decls.is_valid_id(id_u)
            or dm.arenas.decls.get_entry(id_u).kind != DeclKind.fn_decl
        ):
            continue
        if not dm.arenas.decls.has_signature(
            id_u
        ) and not dm.active_decls.contains(id_u):
            try:
                _ = solver.materialize_decl_sig(dm, diag, id_u, span)
            except:
                pass
        if not dm.arenas.decls.has_signature(id_u):
            continue
        var ft = pre_align_param(
            dm.arenas.decls.get_signature(id_u).type_id, dm.arenas.types
        )
        if case .some(ft_u) = _unpack_fn_or_generator_sig(dm.arenas.types, ft):
            var a_specs = _snapshot_fn_params(dm.arenas.types, ft_u[1])
            for ai in range(len(a_specs)):
                if (
                    a_specs[ai].name_sym == kw_sym
                    and a_specs[ai].type_id.is_valid()
                ):
                    var cand_t = subst_mojoc_base_type_params(
                        a_specs[ai].type_id, ect, dm
                    )
                    cand_t = resolve_type_projection_sema(
                        cand_t, solver, dm, diag, span
                    )
                    if not found_t.is_valid():
                        found_t = cand_t
                    elif not solver.unify(dm, found_t, cand_t):
                        conflict = True
                    break
    if found_t.is_valid() and not conflict:
        return found_t
    var fhits = dm.arenas.scopes.lookup_local(ms, kw_sym)
    for fi in range(len(fhits)):
        var fd_u = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, fhits[fi], span
        )
        if (
            dm.arenas.decls.is_valid_id(fd_u)
            and dm.arenas.decls.get_entry(fd_u).kind == DeclKind.field_decl
        ):
            if not dm.arenas.decls.has_signature(
                fd_u
            ) and not dm.active_decls.contains(fd_u):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, fd_u, span)
                except:
                    pass
            if dm.arenas.decls.has_signature(fd_u):
                var raw_ft = dm.arenas.decls.get_signature(fd_u).type_id
                if raw_ft.is_valid():
                    var sub_ft = subst_mojoc_base_type_params(raw_ft, ect, dm)
                    return resolve_type_projection_sema(
                        sub_ft, solver, dm, diag, span
                    )
    return TypeId.INVALID


def _extract_container_elem_guidance(
    dm: DeclMaterializer, expected: TypeId
) -> Tuple[TypeId, TypeId]:
    """Extracts `(elem_or_key_type, val_type)` from `List[T]`/`Array[T, N]`/`Set[T]`/`Dict[K, V]`.
    """
    var ct = pre_align_param(expected, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return (TypeId.INVALID, TypeId.INVALID)
    if case .struct_type(sd_r, pspan) = dm.arenas.types.get(ct).kind:
        var sd = unwrap_import_decl_fast(dm, sd_r)
        var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
            sd, dm.arenas.decls, dm.arenas.interner
        )
        var pv = dm.arenas.types.param_slice_view(pspan)
        if (
            sk == StdSymbolKind.list
            or sk == StdSymbolKind.array
            or sk == StdSymbolKind.set
        ) and len(pv) >= 1:
            var p0 = pv[0]
            if p0.is_valid() and Int(p0.raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(v0) = dm.arenas.param_exprs.nodes[Int(p0.raw)]:
                    if case .type_val(t0) = v0:
                        return (t0, TypeId.INVALID)
        elif sk == StdSymbolKind.dict and len(pv) >= 2:
            var kt = TypeId.INVALID
            var vt = TypeId.INVALID
            var p0 = pv[0]
            var p1 = pv[1]
            if p0.is_valid() and Int(p0.raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(v0) = dm.arenas.param_exprs.nodes[Int(p0.raw)]:
                    if case .type_val(t0) = v0:
                        kt = t0
            if p1.is_valid() and Int(p1.raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(v1) = dm.arenas.param_exprs.nodes[Int(p1.raw)]:
                    if case .type_val(t1) = v1:
                        vt = t1
            return (kt, vt)
    return (TypeId.INVALID, TypeId.INVALID)


def _check_container_element_with_guidance(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    elem_expr: ExprId,
    elem_guidance: TypeId,
) -> CValue:
    """Guides `if_else`, `UValue`, and tuple literals containing `if_else`/`UValue` (`T2-E3`),
    without element-wise widening of concrete tuples (`return [(1, 2)]` -> `Tuple[Int, Int]`).
    """
    if not elem_guidance.is_valid():
        return hooks.check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            elem_expr,
            ExprDest.unguided(ExprContext.collection_literal),
        )
    if _has_ast(cursor, dm):
        ref ast = dm.files.asts[Int(cursor.ast_idx)]
        var u = ast.unwrap_parens(elem_expr)
        if u.is_valid():
            var k = ast.get_expr(u).kind
            if case .tuple_lit(t_span) = k:
                var g_can = pre_align_param(elem_guidance, dm.arenas.types)
                if g_can.is_valid() and Int(g_can.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .some(g_types) = is_tuple_struct_type(dm, g_can):
                        var ev = ast.view_expr_ids(t_span)
                        var elems = List[ExprId](capacity=len(ev))
                        for i in range(len(ev)):
                            elems.append(ev[i])
                        if len(elems) == len(g_types):
                            var res_types = List[TypeId](capacity=len(elems))
                            for i in range(len(elems)):
                                ref ast_i = dm.files.asts[Int(cursor.ast_idx)]
                                var elem_span = ast_i.get_expr(elems[i]).span
                                var eu_i = ast_i.unwrap_parens(elems[i])
                                var is_if_i = False
                                if eu_i.is_valid():
                                    if case .if_else(
                                        t_if_e, _, f_if_e
                                    ) = ast_i.get_expr(eu_i).kind:
                                        var t_if_u = ast_i.unwrap_parens(t_if_e)
                                        var f_if_u = ast_i.unwrap_parens(f_if_e)
                                        var has_none_or_uval = False
                                        if t_if_u.is_valid():
                                            if case .none_lit() = ast_i.get_expr(
                                                t_if_u
                                            ).kind:
                                                has_none_or_uval = True
                                        if f_if_u.is_valid():
                                            if case .none_lit() = ast_i.get_expr(
                                                f_if_u
                                            ).kind:
                                                has_none_or_uval = True
                                        if (
                                            has_none_or_uval
                                            or _expr_contains_uvalue_candidate(
                                                ast_i, t_if_e
                                            )
                                            or _expr_contains_uvalue_candidate(
                                                ast_i, f_if_e
                                            )
                                        ):
                                            is_if_i = True
                                var is_elem_lam = False
                                if eu_i.is_valid():
                                    if case .lambda_expr(_, _) = ast_i.get_expr(
                                        eu_i
                                    ).kind:
                                        is_elem_lam = True
                                var slot_guided = (
                                    is_if_i
                                    or is_elem_lam
                                    or _expr_contains_uvalue_candidate(
                                        ast_i, elems[i]
                                    )
                                )
                                var sub_cv = hooks.check(
                                    cursor,
                                    cf_ctx,
                                    solver,
                                    dm,
                                    diag,
                                    elems[i],
                                    ExprDest.for_type(
                                        ExprContext.call_arg_value,
                                        g_types[i],
                                        dm.arenas.types.is_error_type(
                                            g_types[i]
                                        ),
                                    ) if slot_guided else ExprDest.unguided(
                                        ExprContext.call_arg_value
                                    ),
                                )
                                if dm.arenas.types.is_error_type(
                                    sub_cv.type_id
                                ):
                                    return sub_cv^
                                var mat_sub = _materialize_cvalue(
                                    sub_cv, solver, dm, diag, elem_span
                                )
                                res_types.append(mat_sub.type_id)
                            var tup_tid = _build_tuple_type_or_struct(
                                res_types,
                                g_can,
                                solver,
                                dm,
                                diag,
                                _expr_span(cursor, dm, elem_expr),
                            )
                            _record_expr(cursor, solver, elem_expr, tup_tid)
                            return CValue(
                                tup_tid,
                                OriginId.INVALID,
                                ValueCategory.rvalue,
                                False,
                                None,
                            )
            var is_top_if_or_lam = False
            if case .if_else(_, _, _) = k:
                is_top_if_or_lam = True
            elif case .lambda_expr(_, _) = k:
                is_top_if_or_lam = True
            if is_top_if_or_lam or _expr_contains_uvalue_candidate(ast, u):
                return hooks.check(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    elem_expr,
                    ExprDest.for_type(
                        ExprContext.collection_literal,
                        elem_guidance,
                        dm.arenas.types.is_error_type(elem_guidance),
                    ),
                )
    return hooks.check(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        elem_expr,
        ExprDest.unguided(ExprContext.collection_literal),
    )


def _get_none_struct_or_ir_type(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    var ntd = lookup_std_or_prelude_struct("NoneType", solver, dm, diag, span)
    if dm.arenas.decls.is_valid_id(ntd):
        return dm.arenas.types.intern(
            TypeKind.struct_type(ntd, SliceSpan.EMPTY)
        )
    return dm.arenas.types.none_type()


def _make_marker_kw_operand(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    kw_name: String,
) -> CallOperand:
    var none_tid = _get_none_struct_or_ir_type(
        solver, dm, diag, FileSpan.INVALID
    )
    var cv_idx = solver.m4.push_cvalue(
        CValue(
            none_tid,
            OriginId.INVALID,
            ValueCategory.rvalue,
            True,
            Optional[PValue](PValue.none_val()),
        )
    )
    return CallOperand(
        ExprId.INVALID,
        AnyValuePayload.cvalue_idx(cv_idx),
        dm.arenas.interner.intern(kw_name),
        ArgUnpackStyle.keyword,
    )


def _build_array_or_list_type(
    struct_name: String,
    elem_tid: TypeId,
    count_val: Int64,
    has_count: Bool,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    var sd = lookup_std_or_prelude_struct(
        struct_name, solver, dm, diag, use_site
    )
    if not dm.arenas.decls.is_valid_id(sd):
        return TypeId.INVALID
    var params = List[ParamExprId]()
    params.append(dm.arenas.param_exprs.make_type(elem_tid))
    if has_count:
        params.append(
            dm.arenas.param_exprs.make_int(
                count_val, get_int_type_sema(solver, dm, diag, use_site)
            )
        )
    return dm.arenas.types.intern(
        TypeKind.struct_type(
            sd, dm.arenas.types.intern_param_slice(ImmSpan(params))
        )
    )


def _build_dict_type(
    k_tid: TypeId,
    v_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    var sd = lookup_std_or_prelude_struct("Dict", solver, dm, diag, use_site)
    if not dm.arenas.decls.is_valid_id(sd):
        return TypeId.INVALID
    var params: List[ParamExprId] = [
        dm.arenas.param_exprs.make_type(k_tid),
        dm.arenas.param_exprs.make_type(v_tid),
    ]
    return dm.arenas.types.intern(
        TypeKind.struct_type(
            sd, dm.arenas.types.intern_param_slice(ImmSpan(params))
        )
    )


def _build_tuple_type_or_struct(
    etids: List[TypeId],
    expected: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    if expected.is_valid():
        var ec = pre_align_param(expected, dm.arenas.types)
        if ec.is_valid() and Int(ec.raw) < Int(dm.arenas.types.count()):
            if case .tuple_type(_) = dm.arenas.types.get(ec).kind:
                return dm.arenas.types.intern(
                    TypeKind.tuple_type(
                        dm.arenas.types.intern_type_slice(ImmSpan(etids))
                    )
                )
    var sd = lookup_std_or_prelude_struct("Tuple", solver, dm, diag, use_site)
    if dm.arenas.decls.is_valid_id(sd) and dm.arenas.decls.has_signature(sd):
        var tgp = dm.arenas.decls.get_param_specs(sd)
        var tgv = dm.arenas.types.fn_param_slice_view(tgp)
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
    return dm.arenas.types.intern(
        TypeKind.tuple_type(dm.arenas.types.intern_type_slice(ImmSpan(etids)))
    )


def _merge_cvalues_pairwise_with_diag(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cvals: List[CValue],
    span: FileSpan,
) -> Tuple[Optional[TypeId], DiagId]:
    if len(cvals) == 0:
        return (None, DiagId.INVALID)
    var cur = cvals[0].copy()
    for i in range(1, len(cvals)):
        var common = find_common_type_with_diag(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            cur,
            cvals[i],
            TypeId.INVALID,
            span,
        )
        if not common[0]:
            return (None, common[1])
        cur = CValue(
            common[0].value(),
            OriginId.INVALID,
            ValueCategory.rvalue,
            False,
            None,
        )
    var mat_cur = _materialize_cvalue(cur, solver, dm, diag, span)
    return (mat_cur.type_id, DiagId.INVALID)


def _merge_cvalues_pairwise(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cvals: List[CValue],
    span: FileSpan,
) -> Optional[TypeId]:
    return _merge_cvalues_pairwise_with_diag(
        cursor, cf_ctx, solver, dm, diag, cvals, span
    )[0]


def resolve_initializer_uvalue_impl(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    syntax: InitializerSyntax,
    dest: ExprDest,
) -> CValue:
    """Resolves `InitializerUValue` (`[...]`, `{k: v}`, `{...}`, `a[s:e:st]`) (`05` §3.2).
    """
    var span = _expr_span(cursor, dm, expr)
    if not _has_ast(cursor, dm):
        var did = diag.emit(
            "empty-initializer-no-context",
            span,
            "cannot emit initializer without a contextual type",
        )
        return _poison_expr(cursor, solver, dm, expr, dest, did)

    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var u = ast.unwrap_parens(expr)
    var expected = dest.get_expected_type_if_specified()
    if expected.is_valid() and dm.arenas.types.is_error_type(expected):
        var d = DiagId.INVALID
        if case .error_type(ed) = dm.arenas.types.get(expected).kind:
            d = ed
        return _poison_expr(cursor, solver, dm, expr, dest, d)

    var has_expected = expected.is_valid() and not dest.is_null()

    match syntax:
        case .list_lit:
            var elem_exprs = List[ExprId]()
            if u.is_valid():
                if case .list_lit(espan) = ast.get_expr(u).kind:
                    var ev = ast.view_expr_ids(espan)
                    for i in range(len(ev)):
                        elem_exprs.append(ev[i])
            var exp_list_is_symbolic = False
            if has_expected:
                var exp_lc = pre_align_param(expected, dm.arenas.types)
                var exp_is_concrete_struct = False
                if exp_lc.is_valid() and Int(exp_lc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(_, _) = dm.arenas.types.get(
                        exp_lc
                    ).kind:
                        exp_is_concrete_struct = True
                if not exp_is_concrete_struct and (
                    exp_lc == dm.arenas.types.type_type()
                    or exp_lc == dm.arenas.types.non_struct_type()
                    or is_symbolic_or_deferred_type(dm, exp_lc)
                ):
                    exp_list_is_symbolic = True
            if not has_expected or exp_list_is_symbolic:
                if len(elem_exprs) == 0:
                    var did = diag.emit(
                        "empty-initializer-no-context",
                        span,
                        "cannot emit an empty list without a contextual type",
                    )
                    return _poison_expr(cursor, solver, dm, expr, dest, did)
                var elem_cvs = List[CValue](capacity=len(elem_exprs))
                for i in range(len(elem_exprs)):
                    var ec = hooks.check(
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        elem_exprs[i],
                        ExprDest.unguided(ExprContext.collection_literal),
                    )
                    if dm.arenas.types.is_error_type(ec.type_id):
                        var ed = DiagId.INVALID
                        if case .error_type(d) = dm.arenas.types.get(
                            ec.type_id
                        ).kind:
                            ed = d
                        return _poison_expr(cursor, solver, dm, expr, dest, ed)
                    elem_cvs.append(ec^)
                var common_t = _merge_cvalues_pairwise_with_diag(
                    cursor, cf_ctx, solver, dm, diag, elem_cvs, span
                )
                if not common_t[0]:
                    var ed_c = common_t[1] if common_t[
                        1
                    ].is_valid() else diag.emit(
                        "incompatible-conditional-branches",
                        span,
                        "incompatible list literal element types",
                    )
                    return _poison_expr(cursor, solver, dm, expr, dest, ed_c)
                var common_t_val = common_t[0].value()
                var arr_t = _build_array_or_list_type(
                    "Array",
                    common_t_val,
                    Int64(len(elem_cvs)),
                    True,
                    solver,
                    dm,
                    diag,
                    span,
                )
                if not arr_t.is_valid():
                    arr_t = _build_array_or_list_type(
                        "List",
                        common_t_val,
                        0,
                        False,
                        solver,
                        dm,
                        diag,
                        span,
                    )
                if not arr_t.is_valid():
                    var sz_pid = dm.arenas.param_exprs.make_int(
                        Int64(len(elem_cvs)),
                        get_int_type_sema(solver, dm, diag, span),
                    )
                    arr_t = dm.arenas.types.intern(
                        TypeKind.pop_array_type(sz_pid, common_t_val)
                    )
                _record_expr(cursor, solver, expr, arr_t)
                return CValue(
                    arr_t, OriginId.INVALID, ValueCategory.rvalue, False, None
                )

            # P1-5 & Mojo 1.3.0 (`#6856`/`#7508`): Validate fixed-length list literals
            # for `std.collections.Array[T, N]`, `pop_array_type`, and `SIMD[dtype, N]` / `Scalar` / `Int` / `UInt`.
            var exp_arr_c = pre_align_param(expected, dm.arenas.types)
            var exp_is_simd_list = False
            var exp_simd_len_opt: Optional[Int64] = None
            if exp_arr_c.is_valid() and Int(exp_arr_c.raw) < Int(
                dm.arenas.types.count()
            ):
                var exp_arr_len_opt: Optional[Int64] = None
                match dm.arenas.types.get(exp_arr_c).kind:
                    case .struct_type(arr_sd_r, arr_pspan):
                        var arr_sd = unwrap_import_decl_fast(dm, arr_sd_r)
                        var arr_k = dm.arenas.std_symbols.kind_of_decl(arr_sd)
                        if arr_k != StdSymbolKind.none:
                            var arr_pv = dm.arenas.types.param_slice_view(
                                arr_pspan
                            )
                            if (
                                arr_k == StdSymbolKind.array
                                and len(arr_pv) >= 2
                            ):
                                exp_arr_len_opt = extract_int_from_pe(
                                    dm, arr_pv[1]
                                )
                            elif (
                                arr_k == StdSymbolKind.simd and len(arr_pv) >= 2
                            ):
                                exp_is_simd_list = True
                                exp_simd_len_opt = extract_int_from_pe(
                                    dm, arr_pv[1]
                                )
                            elif (
                                arr_k == StdSymbolKind.scalar
                                or StdSymbols.is_numeric_scalar_kind(arr_k)
                            ):
                                exp_is_simd_list = True
                                exp_simd_len_opt = Int64(1)
                    case .pop_array_type(pop_sz_pe, _):
                        exp_arr_len_opt = extract_int_from_pe(dm, pop_sz_pe)
                    case .simd_type(_, simd_sz_pe):
                        exp_is_simd_list = True
                        exp_simd_len_opt = extract_int_from_pe(dm, simd_sz_pe)
                    case _:
                        pass
                if case .some(exp_arr_len) = exp_arr_len_opt:
                    if (
                        exp_arr_len >= 0
                        and Int64(len(elem_exprs)) != exp_arr_len
                    ):
                        var did_al = diag.emit(
                            "type-mismatch",
                            span,
                            String(
                                "no matching function in initialization: '",
                                _diag_type_name(dm, expected),
                                "' expects ",
                                String(exp_arr_len),
                                " element(s), got ",
                                String(len(elem_exprs)),
                            ),
                        )
                        return _poison_expr(
                            cursor, solver, dm, expr, dest, did_al
                        )
                if case .some(exp_simd_len) = exp_simd_len_opt:
                    if (
                        exp_simd_len >= 0
                        and Int64(len(elem_exprs)) != exp_simd_len
                    ):
                        var did_sl = diag.emit(
                            "type-mismatch",
                            span,
                            String(
                                "expected ",
                                String(exp_simd_len),
                                " elements in the SIMD list literal, found ",
                                String(len(elem_exprs)),
                            ),
                        )
                        return _poison_expr(
                            cursor, solver, dm, expr, dest, did_sl
                        )

            # Guided `[...]` -> `expected_type.__init__(*elems, __list_literal__=None)`
            var guidance = _extract_container_elem_guidance(dm, expected)
            var ops = List[CallOperand](capacity=len(elem_exprs) + 1)
            for i in range(len(elem_exprs)):
                var ec = _check_container_element_with_guidance(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    elem_exprs[i],
                    guidance[0],
                )
                if dm.arenas.types.is_error_type(ec.type_id):
                    var ed = DiagId.INVALID
                    if case .error_type(d) = dm.arenas.types.get(
                        ec.type_id
                    ).kind:
                        ed = d
                    return _poison_expr(cursor, solver, dm, expr, dest, ed)
                var cvi = solver.m4.push_cvalue(ec^)
                ops.append(
                    CallOperand(
                        elem_exprs[i],
                        AnyValuePayload.cvalue_idx(cvi),
                        0,
                        ArgUnpackStyle.positional,
                    )
                )
            ops.append(
                _make_marker_kw_operand(solver, dm, diag, "__list_literal__")
            )
            var empty_params = List[CallOperand]()
            var ctor_res = resolve_type_call(
                expected,
                ImmSpan(empty_params),
                ImmSpan(ops),
                solver,
                dm,
                diag,
                span,
                expr,
                cursor.scope,
                is_speculative=True,
            )
            if (
                not ctor_res.success
                and exp_is_simd_list
                and len(elem_exprs) > 0
            ):
                var lit_sz_sym = dm.arenas.interner.intern("__literal_size__")
                var int_t_sz = get_int_type_sema(solver, dm, diag, span)
                var sz_cvi = solver.m4.push_cvalue(
                    CValue(
                        int_t_sz,
                        OriginId.INVALID,
                        ValueCategory.pvalue,
                        True,
                        Optional[PValue](
                            PValue.int_val(Int64(len(elem_exprs)), int_t_sz)
                        ),
                    )
                )
                var simd_params: List[CallOperand] = [
                    CallOperand(
                        ExprId.INVALID,
                        AnyValuePayload.cvalue_idx(sz_cvi),
                        lit_sz_sym,
                        ArgUnpackStyle.keyword,
                    )
                ]
                var simd_ctor = resolve_type_call(
                    expected,
                    ImmSpan(simd_params),
                    ImmSpan(ops),
                    solver,
                    dm,
                    diag,
                    span,
                    expr,
                    cursor.scope,
                    is_speculative=True,
                )
                if simd_ctor.success:
                    ctor_res = simd_ctor^
            if not ctor_res.success and len(elem_exprs) > 0:
                var elem_cvs = List[CValue](capacity=len(elem_exprs))
                for oi in range(len(elem_exprs)):
                    if case .cvalue_idx(cvi) = ops[oi].value:
                        if Int(cvi) < len(solver.m4.cvalues):
                            elem_cvs.append(solver.m4.cvalues[Int(cvi)].copy())
                var common_opt = _merge_cvalues_pairwise(
                    cursor, cf_ctx, solver, dm, diag, elem_cvs, span
                )
                if common_opt:
                    var arr_t = _build_array_or_list_type(
                        "Array",
                        common_opt.value(),
                        Int64(len(elem_exprs)),
                        True,
                        solver,
                        dm,
                        diag,
                        span,
                    )
                    var idx_tid_lit = dm.arenas.types.intern(
                        TypeKind.mlir_index_type()
                    )
                    var sz_pe_idx = dm.arenas.param_exprs.make_int(
                        Int64(len(elem_exprs)), idx_tid_lit
                    )
                    var arr_t_idx = TypeId.INVALID
                    var arr_decl_lit = lookup_std_or_prelude_struct(
                        "Array", solver, dm, diag, span
                    )
                    if dm.arenas.decls.is_valid_id(arr_decl_lit):
                        var arr_idx_ps: List[ParamExprId] = [
                            dm.arenas.param_exprs.make_type(common_opt.value()),
                            sz_pe_idx,
                        ]
                        arr_t_idx = dm.arenas.types.intern(
                            TypeKind.struct_type(
                                arr_decl_lit,
                                dm.arenas.types.intern_param_slice(
                                    ImmSpan(arr_idx_ps)
                                ),
                            )
                        )
                    var pop_arr_t = dm.arenas.types.intern(
                        TypeKind.pop_array_type(sz_pe_idx, common_opt.value())
                    )
                    var exp_c_lit = pre_align_param(expected, dm.arenas.types)
                    var exp_is_unres_typeof = (
                        exp_c_lit == dm.arenas.types.type_type()
                        or is_symbolic_or_deferred_type(dm, exp_c_lit)
                    )
                    var list_t_lit = _build_array_or_list_type(
                        "List",
                        common_opt.value(),
                        0,
                        False,
                        solver,
                        dm,
                        diag,
                        span,
                    )
                    var lit_matches_exp = (
                        (arr_t.is_valid() and solver.unify(dm, arr_t, expected))
                        or (
                            arr_t_idx.is_valid()
                            and solver.unify(dm, arr_t_idx, expected)
                        )
                        or solver.unify(dm, pop_arr_t, expected)
                        or (
                            list_t_lit.is_valid()
                            and solver.unify(dm, list_t_lit, expected)
                        )
                        or exp_is_unres_typeof
                    )
                    if lit_matches_exp:
                        var fallback_arr_t = (
                            arr_t if arr_t.is_valid() else pop_arr_t
                        )
                        var ret_lit_t = (
                            expected if not exp_is_unres_typeof else fallback_arr_t
                        )
                        _record_expr(cursor, solver, expr, ret_lit_t)
                        return CValue(
                            ret_lit_t,
                            OriginId.INVALID,
                            ValueCategory.rvalue,
                            False,
                            None,
                        )
                    if arr_t.is_valid():
                        var arr_cv = CValue(
                            arr_t,
                            dm.arenas.origins.intern_untracked_origin(
                                OriginMutability.imm()
                            ),
                            ValueCategory.bvalue,
                            False,
                            None,
                        )
                        var imp_tok = solver.begin_trial(diag)
                        var imp_r = resolve_implicit_conversion(
                            arr_cv,
                            expected,
                            solver,
                            dm,
                            diag,
                            span,
                            is_speculative=True,
                            allow_implicit_chaining=False,
                            check_body_asserts=True,
                            allow_nested_imp=False,
                        )
                        if imp_r[0]:
                            solver.commit_trial(imp_tok, diag)
                            _record_expr(cursor, solver, expr, imp_r[1].type_id)
                            return imp_r[1].copy()
                        solver.rollback_trial(imp_tok, diag)
            if not ctor_res.success:
                ctor_res = resolve_type_call(
                    expected,
                    ImmSpan(empty_params),
                    ImmSpan(ops),
                    solver,
                    dm,
                    diag,
                    span,
                    expr,
                    cursor.scope,
                    is_speculative=False,
                )
            if not ctor_res.success:
                return _poison_expr(
                    cursor, solver, dm, expr, dest, ctor_res.primary_diag
                )
            _record_expr(cursor, solver, expr, ctor_res.value.type_id)
            return ctor_res.value.copy()

        case .dict_lit:
            var entries = List[AstDictEntry]()
            if u.is_valid():
                if case .dict_lit(dspan) = ast.get_expr(u).kind:
                    var dv = ast.view_dict_entries(dspan)
                    for i in range(len(dv)):
                        entries.append(dv[i])
            if not has_expected:
                if len(entries) == 0:
                    var did = diag.emit(
                        "empty-initializer-no-context",
                        span,
                        (
                            "cannot emit an empty dictionary without a"
                            " contextual type"
                        ),
                    )
                    return _poison_expr(cursor, solver, dm, expr, dest, did)
                var k_cvs = List[CValue](capacity=len(entries))
                var v_cvs = List[CValue](capacity=len(entries))
                for i in range(len(entries)):
                    var kc = hooks.check(
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        entries[i].key,
                        ExprDest.unguided(ExprContext.collection_literal),
                    )
                    if dm.arenas.types.is_error_type(kc.type_id):
                        var ed = DiagId.INVALID
                        if case .error_type(d) = dm.arenas.types.get(
                            kc.type_id
                        ).kind:
                            ed = d
                        return _poison_expr(cursor, solver, dm, expr, dest, ed)
                    var vc = hooks.check(
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        entries[i].value,
                        ExprDest.unguided(ExprContext.collection_literal),
                    )
                    if dm.arenas.types.is_error_type(vc.type_id):
                        var ed = DiagId.INVALID
                        if case .error_type(d) = dm.arenas.types.get(
                            vc.type_id
                        ).kind:
                            ed = d
                        return _poison_expr(cursor, solver, dm, expr, dest, ed)
                    k_cvs.append(kc^)
                    v_cvs.append(vc^)
                var common_k = _merge_cvalues_pairwise_with_diag(
                    cursor, cf_ctx, solver, dm, diag, k_cvs, span
                )
                if not common_k[0]:
                    var ed_k = common_k[1] if common_k[
                        1
                    ].is_valid() else diag.emit(
                        "incompatible-conditional-branches",
                        span,
                        "incompatible dictionary key types",
                    )
                    return _poison_expr(cursor, solver, dm, expr, dest, ed_k)
                var common_v = _merge_cvalues_pairwise_with_diag(
                    cursor, cf_ctx, solver, dm, diag, v_cvs, span
                )
                if not common_v[0]:
                    var ed_v = common_v[1] if common_v[
                        1
                    ].is_valid() else diag.emit(
                        "incompatible-conditional-branches",
                        span,
                        "incompatible dictionary value types",
                    )
                    return _poison_expr(cursor, solver, dm, expr, dest, ed_v)
                var dict_t = _build_dict_type(
                    common_k[0].value(),
                    common_v[0].value(),
                    solver,
                    dm,
                    diag,
                    span,
                )
                if not dict_t.is_valid():
                    var did = diag.emit(
                        "empty-initializer-no-context",
                        span,
                        (
                            "cannot emit dictionary literal without a"
                            " contextual type"
                        ),
                    )
                    return _poison_expr(cursor, solver, dm, expr, dest, did)
                _record_expr(cursor, solver, expr, dict_t)
                return CValue(
                    dict_t, OriginId.INVALID, ValueCategory.rvalue, False, None
                )

            var guidance = _extract_container_elem_guidance(dm, expected)
            var ops = List[CallOperand]()
            var key_cvs = List[CValue](capacity=len(entries))
            var val_cvs = List[CValue](capacity=len(entries))
            for i in range(len(entries)):
                var kc = _check_container_element_with_guidance(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    entries[i].key,
                    guidance[0],
                )
                if dm.arenas.types.is_error_type(kc.type_id):
                    var ed = DiagId.INVALID
                    if case .error_type(d) = dm.arenas.types.get(
                        kc.type_id
                    ).kind:
                        ed = d
                    return _poison_expr(cursor, solver, dm, expr, dest, ed)
                var vc = _check_container_element_with_guidance(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    entries[i].value,
                    guidance[1],
                )
                if dm.arenas.types.is_error_type(vc.type_id):
                    var ed = DiagId.INVALID
                    if case .error_type(d) = dm.arenas.types.get(
                        vc.type_id
                    ).kind:
                        ed = d
                    return _poison_expr(cursor, solver, dm, expr, dest, ed)
                key_cvs.append(kc.copy())
                val_cvs.append(vc.copy())
                var kvi = solver.m4.push_cvalue(kc^)
                var vvi = solver.m4.push_cvalue(vc^)
                ops.append(
                    CallOperand(
                        entries[i].key,
                        AnyValuePayload.cvalue_idx(kvi),
                        0,
                        ArgUnpackStyle.positional,
                    )
                )
                ops.append(
                    CallOperand(
                        entries[i].value,
                        AnyValuePayload.cvalue_idx(vvi),
                        0,
                        ArgUnpackStyle.positional,
                    )
                )
            ops.append(
                _make_marker_kw_operand(solver, dm, diag, "__dict_literal__")
            )
            var empty_params = List[CallOperand]()
            # Check if expected has a __dict_literal__ init; fall back to expected if Dict[K, V]
            var ctor_res = resolve_type_call(
                expected,
                ImmSpan(empty_params),
                ImmSpan(ops),
                solver,
                dm,
                diag,
                span,
                expr,
                cursor.scope,
                is_speculative=True,
            )
            if ctor_res.success:
                _record_expr(cursor, solver, expr, ctor_res.value.type_id)
                return ctor_res.value.copy()
            if len(entries) == 0:
                var empty_r_ops = List[CallOperand]()
                var def_res = resolve_type_call(
                    expected,
                    ImmSpan(empty_params),
                    ImmSpan(empty_r_ops),
                    solver,
                    dm,
                    diag,
                    span,
                    expr,
                    cursor.scope,
                    is_speculative=True,
                )
                if def_res.success:
                    _record_expr(cursor, solver, expr, def_res.value.type_id)
                    return def_res.value.copy()
            # Dict.__init__ in stdlib takes (keys=List[K], values=List[V], *, __dict_literal__)
            var dict_keys_ops = List[CallOperand]()
            if guidance[0].is_valid() and guidance[1].is_valid():
                var gk_r = resolve_type_projection_sema(
                    guidance[0], solver, dm, diag, span
                )
                var gv_r = resolve_type_projection_sema(
                    guidance[1], solver, dm, diag, span
                )
                for ei in range(len(key_cvs)):
                    if not is_symbolic_or_deferred_type(
                        dm, gk_r
                    ) and not is_symbolic_or_deferred_type(
                        dm, key_cvs[ei].type_id
                    ):
                        var km = _materialize_cvalue(
                            key_cvs[ei], solver, dm, diag, span
                        )
                        var k_ok = solver.unify(
                            dm, key_cvs[ei].type_id, gk_r
                        ) or solver.unify(dm, km.type_id, gk_r)
                        if not k_ok:
                            var _sp_tmp_dk = diag.begin_spec_scope()
                            var k_imp = resolve_implicit_conversion(
                                key_cvs[ei],
                                gk_r,
                                solver,
                                dm,
                                diag,
                                span,
                                is_speculative=True,
                            )
                            diag.end_spec_scope_rollback(_sp_tmp_dk)
                            if k_imp[0]:
                                k_ok = True
                        if not k_ok:
                            var did_dk = diag.emit(
                                "type-mismatch",
                                _expr_span(cursor, dm, entries[ei].key),
                                String(
                                    "dictionary literal key of type '",
                                    _diag_type_name(dm, key_cvs[ei].type_id),
                                    "' cannot be converted to '",
                                    _diag_type_name(dm, gk_r),
                                    "'",
                                ),
                            )
                            return _poison_expr(
                                cursor, solver, dm, expr, dest, did_dk
                            )
                    if not is_symbolic_or_deferred_type(
                        dm, gv_r
                    ) and not is_symbolic_or_deferred_type(
                        dm, val_cvs[ei].type_id
                    ):
                        var vm = _materialize_cvalue(
                            val_cvs[ei], solver, dm, diag, span
                        )
                        var v_ok = solver.unify(
                            dm, val_cvs[ei].type_id, gv_r
                        ) or solver.unify(dm, vm.type_id, gv_r)
                        if not v_ok:
                            var _sp_tmp_dv = diag.begin_spec_scope()
                            var v_imp = resolve_implicit_conversion(
                                val_cvs[ei],
                                gv_r,
                                solver,
                                dm,
                                diag,
                                span,
                                is_speculative=True,
                            )
                            diag.end_spec_scope_rollback(_sp_tmp_dv)
                            if v_imp[0]:
                                v_ok = True
                        if not v_ok:
                            var did_dv = diag.emit(
                                "type-mismatch",
                                _expr_span(cursor, dm, entries[ei].value),
                                String(
                                    "dictionary literal value of type '",
                                    _diag_type_name(dm, val_cvs[ei].type_id),
                                    "' cannot be converted to '",
                                    _diag_type_name(dm, gv_r),
                                    "'",
                                ),
                            )
                            return _poison_expr(
                                cursor, solver, dm, expr, dest, did_dv
                            )
                var list_k_t = _build_array_or_list_type(
                    "List", guidance[0], 0, False, solver, dm, diag, span
                )
                var list_v_t = _build_array_or_list_type(
                    "List", guidance[1], 0, False, solver, dm, diag, span
                )
                if list_k_t.is_valid() and list_v_t.is_valid():
                    var k_list_cv = CValue(
                        list_k_t,
                        OriginId.INVALID,
                        ValueCategory.rvalue,
                        False,
                        None,
                    )
                    var v_list_cv = CValue(
                        list_v_t,
                        OriginId.INVALID,
                        ValueCategory.rvalue,
                        False,
                        None,
                    )
                    var k_l_i = solver.m4.push_cvalue(k_list_cv^)
                    var v_l_i = solver.m4.push_cvalue(v_list_cv^)
                    dict_keys_ops.append(
                        CallOperand(
                            ExprId.INVALID,
                            AnyValuePayload.cvalue_idx(k_l_i),
                            dm.arenas.interner.intern("keys"),
                            ArgUnpackStyle.keyword,
                        )
                    )
                    dict_keys_ops.append(
                        CallOperand(
                            ExprId.INVALID,
                            AnyValuePayload.cvalue_idx(v_l_i),
                            dm.arenas.interner.intern("values"),
                            ArgUnpackStyle.keyword,
                        )
                    )
                    dict_keys_ops.append(
                        _make_marker_kw_operand(
                            solver, dm, diag, "__dict_literal__"
                        )
                    )
                    var ctor2 = resolve_type_call(
                        expected,
                        ImmSpan(empty_params),
                        ImmSpan(dict_keys_ops),
                        solver,
                        dm,
                        diag,
                        span,
                        expr,
                        cursor.scope,
                        is_speculative=True,
                    )
                    if ctor2.success:
                        _record_expr(cursor, solver, expr, ctor2.value.type_id)
                        return ctor2.value.copy()
            var final_res = resolve_type_call(
                expected,
                ImmSpan(empty_params),
                ImmSpan(ops),
                solver,
                dm,
                diag,
                span,
                expr,
                cursor.scope,
                is_speculative=False,
            )
            if not final_res.success:
                return _poison_expr(
                    cursor, solver, dm, expr, dest, final_res.primary_diag
                )
            _record_expr(cursor, solver, expr, final_res.value.type_id)
            return final_res.value.copy()

        case .set_init_lit:
            var entries = List[AstDictEntry]()
            if u.is_valid():
                if case .set_init_lit(sspan) = ast.get_expr(u).kind:
                    var dv = ast.view_dict_entries(sspan)
                    for i in range(len(dv)):
                        entries.append(dv[i])
            var has_kw = False
            for i in range(len(entries)):
                if entries[i].is_kw_field:
                    has_kw = True
                    break
            if not has_expected:
                if len(entries) == 0 or has_kw:
                    var msg = String(
                        "cannot infer initializer list type for default value"
                        " from parametric type; use an explicit constructor"
                        " call"
                    ) if dest.context == ExprContext.default_argument else String(
                        "cannot emit initializer list without a contextual type"
                    )
                    var did = diag.emit(
                        "empty-initializer-no-context", span, msg
                    )
                    return _poison_expr(cursor, solver, dm, expr, dest, did)
                var elem_cvs = List[CValue](capacity=len(entries))
                for i in range(len(entries)):
                    var ec = hooks.check(
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        entries[i].value,
                        ExprDest.unguided(ExprContext.collection_literal),
                    )
                    if dm.arenas.types.is_error_type(ec.type_id):
                        var ed = DiagId.INVALID
                        if case .error_type(d) = dm.arenas.types.get(
                            ec.type_id
                        ).kind:
                            ed = d
                        return _poison_expr(cursor, solver, dm, expr, dest, ed)
                    elem_cvs.append(ec^)
                var common_t = _merge_cvalues_pairwise_with_diag(
                    cursor, cf_ctx, solver, dm, diag, elem_cvs, span
                )
                if not common_t[0]:
                    var ed_s = common_t[1] if common_t[
                        1
                    ].is_valid() else diag.emit(
                        "incompatible-conditional-branches",
                        span,
                        "incompatible set literal element types",
                    )
                    return _poison_expr(cursor, solver, dm, expr, dest, ed_s)
                var set_t = _build_array_or_list_type(
                    "Set", common_t[0].value(), 0, False, solver, dm, diag, span
                )
                if not set_t.is_valid():
                    try:
                        var std_m = dm.try_import_sub_module(
                            diag,
                            dm.pg.top_level_module,
                            dm.arenas.interner.intern("std"),
                        )
                        if std_m.is_valid():
                            var col_m = dm.try_import_sub_module(
                                diag,
                                std_m,
                                dm.arenas.interner.intern("collections"),
                            )
                            if col_m.is_valid():
                                var set_m = dm.try_import_sub_module(
                                    diag,
                                    col_m,
                                    dm.arenas.interner.intern("set"),
                                )
                                if set_m.is_valid():
                                    var set_rd = dm.pg.get_handle(
                                        set_m
                                    ).root_decl
                                    if dm.arenas.decls.is_valid_id(
                                        set_rd
                                    ) and dm.arenas.decls.has_signature(set_rd):
                                        var set_sc = (
                                            dm.arenas.decls.get_signature(
                                                set_rd
                                            ).members_scope
                                        )
                                        if set_sc.is_valid():
                                            var shits = dm.arenas.scopes.lookup_local(
                                                set_sc,
                                                dm.arenas.interner.intern(
                                                    StdSymbols.canonical_name(
                                                        StdSymbolKind.set
                                                    )
                                                ),
                                            )
                                            if len(shits) > 0:
                                                var sd_set = _unwrap_import_decl_for_param_inf(
                                                    dm,
                                                    diag,
                                                    solver,
                                                    shits[0],
                                                    span,
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    sd_set
                                                ):
                                                    var sp_el: List[
                                                        ParamExprId
                                                    ] = [
                                                        dm.arenas.param_exprs.make_type(
                                                            common_t[0].value()
                                                        )
                                                    ]
                                                    var sp_s = dm.arenas.types.intern_param_slice(
                                                        ImmSpan(sp_el)
                                                    )
                                                    set_t = dm.arenas.types.intern(
                                                        TypeKind.struct_type(
                                                            sd_set, sp_s
                                                        )
                                                    )
                    except:
                        pass
                if not set_t.is_valid():
                    set_t = _build_array_or_list_type(
                        "List",
                        common_t[0].value(),
                        0,
                        False,
                        solver,
                        dm,
                        diag,
                        span,
                    )
                if not set_t.is_valid():
                    set_t = common_t[0].value()
                _record_expr(cursor, solver, expr, set_t)
                return CValue(
                    set_t, OriginId.INVALID, ValueCategory.rvalue, False, None
                )

            # Exact 4-step `{...}` probe (`05` §3.2:395-400)
            var guidance = _extract_container_elem_guidance(dm, expected)
            var entry_kw_syms = List[UInt32](capacity=len(entries))
            for i in range(len(entries)):
                var kw_s = UInt32(0)
                if entries[i].is_kw_field and entries[i].key.is_valid():
                    var ku = ast.unwrap_parens(entries[i].key)
                    if ku.is_valid():
                        if case .decl_ref(ks, _) = ast.get_expr(ku).kind:
                            kw_s = ks
                entry_kw_syms.append(kw_s)
            var ops = List[CallOperand](capacity=len(entries))
            for i in range(len(entries)):
                var eg = guidance[0] if not entries[
                    i
                ].is_kw_field else _extract_kw_init_field_guidance(
                    expected, entry_kw_syms[i], solver, dm, diag, span
                )
                var kw_sym = entry_kw_syms[i]
                var ustyle = ArgUnpackStyle.keyword if entries[
                    i
                ].is_kw_field else ArgUnpackStyle.positional
                var entry_is_lam = False
                var ev_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                    entries[i].value
                )
                if ev_u.is_valid():
                    if case .lambda_expr(_, _) = (
                        dm.files.asts[Int(cursor.ast_idx)].get_expr(ev_u).kind
                    ):
                        entry_is_lam = True
                if (
                    has_kw
                    and entry_is_lam
                    and (
                        not eg.is_valid()
                        or not _extract_callable_sig_from_expected(eg, dm)
                    )
                ):
                    var lam_av = hooks.synthesize(
                        cursor, cf_ctx, solver, dm, diag, entries[i].value
                    )
                    if case .error_val(ed) = lam_av:
                        return _poison_expr(cursor, solver, dm, expr, dest, ed)
                    ops.append(
                        CallOperand(entries[i].value, lam_av, kw_sym, ustyle)
                    )
                    continue
                var vc = _check_container_element_with_guidance(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    entries[i].value,
                    eg,
                )
                if dm.arenas.types.is_error_type(vc.type_id):
                    var ed = DiagId.INVALID
                    if case .error_type(d) = dm.arenas.types.get(
                        vc.type_id
                    ).kind:
                        ed = d
                    return _poison_expr(cursor, solver, dm, expr, dest, ed)
                var vvi = solver.m4.push_cvalue(vc^)
                ops.append(
                    CallOperand(
                        entries[i].value,
                        AnyValuePayload.cvalue_idx(vvi),
                        kw_sym,
                        ustyle,
                    )
                )
            var empty_params = List[CallOperand]()
            # Step 1: if any operand has a keyword (`{x=1, y=2}`), direct braced struct init
            if has_kw:
                var kw_res = resolve_type_call(
                    expected,
                    ImmSpan(empty_params),
                    ImmSpan(ops),
                    solver,
                    dm,
                    diag,
                    span,
                    expr,
                    cursor.scope,
                    is_speculative=False,
                )
                if not kw_res.success:
                    return _poison_expr(
                        cursor, solver, dm, expr, dest, kw_res.primary_diag
                    )
                var has_unres_kw_lam = False
                for oi in range(len(ops)):
                    if case .uvalue(.unresolved_lambda(_, _)) = ops[oi].value:
                        has_unres_kw_lam = True
                        break
                if has_unres_kw_lam:
                    var kw_fd = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, kw_res.selected_decl, span
                    )
                    var kw_a_specs = List[FnParamSpec]()
                    if dm.arenas.decls.is_valid_id(
                        kw_fd
                    ) and dm.arenas.decls.has_signature(kw_fd):
                        if case .some(ksig_t) = _unpack_fn_or_generator_sig(
                            dm.arenas.types,
                            dm.arenas.decls.get_signature(kw_fd).type_id,
                        ):
                            kw_a_specs = _snapshot_fn_params(
                                dm.arenas.types, ksig_t[1]
                            )
                    var kw_self_t = (
                        kw_res.value.type_id if kw_res.value.type_id.is_valid() else expected
                    )
                    for oi in range(len(ops)):
                        if case .uvalue(.unresolved_lambda(lam_e, l_idx)) = (
                            ops[oi].value
                        ):
                            var raw_slot_t = TypeId.INVALID
                            if ops[oi].keyword_sym != 0:
                                for si in range(len(kw_a_specs)):
                                    if (
                                        kw_a_specs[si].name_sym
                                        == ops[oi].keyword_sym
                                    ):
                                        raw_slot_t = kw_a_specs[si].type_id
                                        break
                            var sub_slot_t = _subst_cand_slot_type_for_lambda(
                                raw_slot_t,
                                kw_fd,
                                kw_self_t,
                                kw_res.resolved_params,
                                solver,
                                dm,
                                diag,
                                span,
                                kw_res.struct_decl,
                                kw_res.struct_pspan,
                            )
                            var fin_kw = _finalize_unresolved_lambda_uvalue(
                                hooks,
                                cursor,
                                cf_ctx,
                                solver,
                                dm,
                                diag,
                                lam_e,
                                l_idx,
                                sub_slot_t,
                            )
                            if case .error_val(lam_ed) = fin_kw:
                                return _poison_expr(
                                    cursor, solver, dm, expr, dest, lam_ed
                                )
                _record_expr(cursor, solver, expr, kw_res.value.type_id)
                return kw_res.value.copy()

            # Step 2: if empty `{}`, probe `__dict_literal__=None` (empty Dict)
            if len(entries) == 0:
                var dict_ops = List[CallOperand]()
                var list_k_t = _build_array_or_list_type(
                    "List",
                    guidance[0] if guidance[
                        0
                    ].is_valid() else get_int_type_sema(solver, dm, diag, span),
                    0,
                    False,
                    solver,
                    dm,
                    diag,
                    span,
                )
                var list_v_t = _build_array_or_list_type(
                    "List",
                    guidance[1] if guidance[
                        1
                    ].is_valid() else get_int_type_sema(solver, dm, diag, span),
                    0,
                    False,
                    solver,
                    dm,
                    diag,
                    span,
                )
                if list_k_t.is_valid() and list_v_t.is_valid():
                    var k_i = solver.m4.push_cvalue(
                        CValue(
                            list_k_t,
                            OriginId.INVALID,
                            ValueCategory.rvalue,
                            False,
                            None,
                        )
                    )
                    var v_i = solver.m4.push_cvalue(
                        CValue(
                            list_v_t,
                            OriginId.INVALID,
                            ValueCategory.rvalue,
                            False,
                            None,
                        )
                    )
                    dict_ops.append(
                        CallOperand(
                            ExprId.INVALID,
                            AnyValuePayload.cvalue_idx(k_i),
                            dm.arenas.interner.intern("keys"),
                            ArgUnpackStyle.keyword,
                        )
                    )
                    dict_ops.append(
                        CallOperand(
                            ExprId.INVALID,
                            AnyValuePayload.cvalue_idx(v_i),
                            dm.arenas.interner.intern("values"),
                            ArgUnpackStyle.keyword,
                        )
                    )
                dict_ops.append(
                    _make_marker_kw_operand(
                        solver, dm, diag, "__dict_literal__"
                    )
                )
                var d_res = resolve_type_call(
                    expected,
                    ImmSpan(empty_params),
                    ImmSpan(dict_ops),
                    solver,
                    dm,
                    diag,
                    span,
                    expr,
                    cursor.scope,
                    is_speculative=True,
                )
                if d_res.success:
                    _record_expr(cursor, solver, expr, d_res.value.type_id)
                    return d_res.value.copy()

            # Step 3: probe `__set_literal__=None`
            var set_ops = ops.copy()
            set_ops.append(
                _make_marker_kw_operand(solver, dm, diag, "__set_literal__")
            )
            var s_res = resolve_type_call(
                expected,
                ImmSpan(empty_params),
                ImmSpan(set_ops),
                solver,
                dm,
                diag,
                span,
                expr,
                cursor.scope,
                is_speculative=True,
            )
            if s_res.success:
                _record_expr(cursor, solver, expr, s_res.value.type_id)
                return s_res.value.copy()

            # Step 4: fallback to plain braced struct initializer `expected.__init__(...)`
            var plain_res = resolve_type_call(
                expected,
                ImmSpan(empty_params),
                ImmSpan(ops),
                solver,
                dm,
                diag,
                span,
                expr,
                cursor.scope,
                is_speculative=False,
            )
            if not plain_res.success:
                return _poison_expr(
                    cursor, solver, dm, expr, dest, plain_res.primary_diag
                )
            _record_expr(cursor, solver, expr, plain_res.value.type_id)
            return plain_res.value.copy()

        case .slice_lit:
            var s_start = ExprId.INVALID
            var s_stop = ExprId.INVALID
            var s_step = ExprId.INVALID
            if u.is_valid():
                if case .slice_lit(a, b, c) = ast.get_expr(u).kind:
                    s_start = a
                    s_stop = b
                    s_step = c
            var ops = List[CallOperand]()
            var stride_is_none = True
            var sl_exprs: List[ExprId] = [s_start, s_stop, s_step]
            for si in range(3):
                if sl_exprs[si].is_valid():
                    var scv = hooks.check(
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        sl_exprs[si],
                        ExprDest.unguided(ExprContext.value),
                    )
                    if dm.arenas.types.is_error_type(scv.type_id):
                        var ed = DiagId.INVALID
                        if case .error_type(d) = dm.arenas.types.get(
                            scv.type_id
                        ).kind:
                            ed = d
                        return _poison_expr(cursor, solver, dm, expr, dest, ed)
                    if si == 2:
                        if not is_std_none_or_none_struct_type(dm, scv.type_id):
                            stride_is_none = False
                    var svi = solver.m4.push_cvalue(scv^)
                    ops.append(
                        CallOperand(
                            sl_exprs[si],
                            AnyValuePayload.cvalue_idx(svi),
                            0,
                            ArgUnpackStyle.positional,
                        )
                    )
                else:
                    var nvi = solver.m4.push_cvalue(
                        CValue(
                            dm.arenas.types.none_type(),
                            OriginId.INVALID,
                            ValueCategory.rvalue,
                            True,
                            Optional[PValue](PValue.none_val()),
                        )
                    )
                    ops.append(
                        CallOperand(
                            ExprId.INVALID,
                            AnyValuePayload.cvalue_idx(nvi),
                            0,
                            ArgUnpackStyle.positional,
                        )
                    )
            if has_expected:
                ops.append(
                    _make_marker_kw_operand(
                        solver, dm, diag, "__slice_literal__"
                    )
                )
                var empty_params = List[CallOperand]()
                var ctor_res = resolve_type_call(
                    expected,
                    ImmSpan(empty_params),
                    ImmSpan(ops),
                    solver,
                    dm,
                    diag,
                    span,
                    expr,
                    cursor.scope,
                    is_speculative=False,
                )
                if not ctor_res.success:
                    return _poison_expr(
                        cursor, solver, dm, expr, dest, ctor_res.primary_diag
                    )
                _record_expr(cursor, solver, expr, ctor_res.value.type_id)
                return ctor_res.value.copy()
            var target_name = String(
                "ContiguousSlice"
            ) if stride_is_none else String("Slice")
            var st_tid = resolve_struct_or_alias_type(
                target_name, solver, dm, diag, span
            )
            if not st_tid.is_valid():
                st_tid = resolve_struct_or_alias_type(
                    "Slice", solver, dm, diag, span
                )
            if not st_tid.is_valid():
                st_tid = get_int_type_sema(solver, dm, diag, span)
            _record_expr(cursor, solver, expr, st_tid)
            return CValue(
                st_tid, OriginId.INVALID, ValueCategory.rvalue, False, None
            )


def check_if_expr_impl(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    cond_e: ExprId,
    then_e: ExprId,
    else_e: ExprId,
    dest: ExprDest,
) -> CValue:
    """Checks `then_e if cond_e else else_e` (`05` §4.1, `T2-E5`)."""
    var span = _expr_span(cursor, dm, expr)
    var cond_cv = hooks.check(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        cond_e,
        ExprDest.unguided(ExprContext.bool_condition),
    )
    if dm.arenas.types.is_error_type(cond_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(cond_cv.type_id).kind:
            ed = d
        return _poison_expr(cursor, solver, dm, expr, dest, ed)

    var cond_prop = ParamExprId.INVALID
    var cond_verdict = TriBool.unknown
    if case .some(cpv) = cond_cv.pval:
        cond_verdict = prove_bool_expr(
            solver.eval_ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            cpv,
        )
        if case .symbolic_param_expr(sp) = cpv:
            cond_prop = sp
        elif case .bool_val(bv) = cpv:
            cond_prop = dm.arenas.param_exprs.make_bool(bv)
    if _has_ast(cursor, dm) and (
        cond_verdict == TriBool.unknown or not cond_prop.is_valid()
    ):
        var _sp_if = diag.begin_spec_scope()
        var ct_tok = solver.eval_ctx.begin_speculative_diags()
        var cer = eval_comptime_ast_expr(
            cursor.file_id,
            cursor.ast_idx,
            cond_e,
            cursor.scope,
            dm,
            diag,
            solver.eval_ctx,
            cf_ctx,
            require_comptime=False,
        )
        solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
        solver.eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
        diag.end_spec_scope_rollback(_sp_if)
        if (
            cer.kind == EvalOutcomeKind.folded
            or cer.kind == EvalOutcomeKind.symbolic
        ):
            if cond_verdict == TriBool.unknown:
                cond_verdict = prove_bool_expr(
                    solver.eval_ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    cer.value,
                )
            if not cond_prop.is_valid():
                if case .symbolic_param_expr(sp) = cer.value:
                    cond_prop = sp
                elif case .bool_val(bv) = cer.value:
                    cond_prop = dm.arenas.param_exprs.make_bool(bv)

    var expected = dest.get_expected_type_if_specified()
    var arm_dest = ExprDest.for_type(
        ExprContext.cond_expr,
        expected,
        dm.arenas.types.is_error_type(expected),
    )

    # MOCO-4525: skip dead concrete branch when condition folds to True or False
    if cond_verdict == TriBool.yes or cond_verdict == TriBool.no:
        var live_is_then = cond_verdict == TriBool.yes
        var live_e = then_e if live_is_then else else_e
        var g_live = solver.eval_ctx.push_assumption_scope()
        if cond_prop.is_valid():
            solver.eval_ctx.assumptions.push_cond_assumptions(
                cond_prop,
                dm.arenas.param_exprs,
                dm.arenas.traits,
                invert=(not live_is_then),
            )
        var live_cv: CValue
        if expected.is_valid():
            live_cv = hooks.check(
                cursor, cf_ctx, solver, dm, diag, live_e, arm_dest
            )
        else:
            var live_av = hooks.synthesize(
                cursor, cf_ctx, solver, dm, diag, live_e
            )
            if case .error_val(d) = live_av:
                solver.eval_ctx.pop_assumption_scope(g_live)
                return _poison_expr(cursor, solver, dm, expr, dest, d)
            live_cv = hooks.coerce_to_dest(
                cursor, cf_ctx, solver, dm, diag, live_av, live_e, dest
            )
        solver.eval_ctx.pop_assumption_scope(g_live)
        _record_expr(cursor, solver, expr, live_cv.type_id)
        return live_cv^

    var then_av: AnyValuePayload
    var g_then = solver.eval_ctx.push_assumption_scope()
    if cond_prop.is_valid():
        solver.eval_ctx.assumptions.push_cond_assumptions(
            cond_prop, dm.arenas.param_exprs, dm.arenas.traits, invert=False
        )
    if expected.is_valid():
        var tcv = hooks.check(
            cursor, cf_ctx, solver, dm, diag, then_e, arm_dest
        )
        var tvi = solver.m4.push_cvalue(tcv^)
        then_av = AnyValuePayload.cvalue_idx(tvi)
    else:
        then_av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, then_e)
    solver.eval_ctx.pop_assumption_scope(g_then)

    var else_av: AnyValuePayload
    var g_else = solver.eval_ctx.push_assumption_scope()
    if cond_prop.is_valid():
        solver.eval_ctx.assumptions.push_cond_assumptions(
            cond_prop, dm.arenas.param_exprs, dm.arenas.traits, invert=True
        )
    if expected.is_valid():
        var ecv = hooks.check(
            cursor, cf_ctx, solver, dm, diag, else_e, arm_dest
        )
        var evi = solver.m4.push_cvalue(ecv^)
        else_av = AnyValuePayload.cvalue_idx(evi)
    else:
        else_av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, else_e)
    solver.eval_ctx.pop_assumption_scope(g_else)

    if case .error_val(d) = then_av:
        return _poison_expr(cursor, solver, dm, expr, dest, d)
    if case .error_val(d) = else_av:
        return _poison_expr(cursor, solver, dm, expr, dest, d)

    # Resolve sibling UValue arm against concrete CValue arm if unguided
    var then_cv: CValue
    var else_cv: CValue
    var then_is_uv = False
    var else_is_uv = False
    if case .uvalue(_) = then_av:
        then_is_uv = True
    if case .uvalue(_) = else_av:
        else_is_uv = True

    if then_is_uv and not else_is_uv:
        else_cv = hooks.coerce_to_dest(
            cursor, cf_ctx, solver, dm, diag, else_av, else_e, arm_dest
        )
        if dm.arenas.types.is_error_type(else_cv.type_id):
            var ed_e = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(else_cv.type_id).kind:
                ed_e = d
            if not ed_e.is_valid():
                ed_e = diag.emit(
                    "incompatible-conditional-branches",
                    span,
                    "invalid conditional branch",
                )
            return _poison_expr(cursor, solver, dm, expr, dest, ed_e)
        var sib_dest = ExprDest.for_type(
            ExprContext.cond_expr, else_cv.type_id, False
        )
        then_cv = hooks.coerce_to_dest(
            cursor, cf_ctx, solver, dm, diag, then_av, then_e, sib_dest
        )
    elif else_is_uv and not then_is_uv:
        then_cv = hooks.coerce_to_dest(
            cursor, cf_ctx, solver, dm, diag, then_av, then_e, arm_dest
        )
        if dm.arenas.types.is_error_type(then_cv.type_id):
            var ed_t = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(then_cv.type_id).kind:
                ed_t = d
            if not ed_t.is_valid():
                ed_t = diag.emit(
                    "incompatible-conditional-branches",
                    span,
                    "invalid conditional branch",
                )
            return _poison_expr(cursor, solver, dm, expr, dest, ed_t)
        var sib_dest = ExprDest.for_type(
            ExprContext.cond_expr, then_cv.type_id, False
        )
        else_cv = hooks.coerce_to_dest(
            cursor, cf_ctx, solver, dm, diag, else_av, else_e, sib_dest
        )
    else:
        then_cv = hooks.coerce_to_dest(
            cursor, cf_ctx, solver, dm, diag, then_av, then_e, arm_dest
        )
        else_cv = hooks.coerce_to_dest(
            cursor, cf_ctx, solver, dm, diag, else_av, else_e, arm_dest
        )

    if dm.arenas.types.is_error_type(then_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(then_cv.type_id).kind:
            ed = d
        return _poison_expr(cursor, solver, dm, expr, dest, ed)
    if dm.arenas.types.is_error_type(else_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(else_cv.type_id).kind:
            ed = d
        return _poison_expr(cursor, solver, dm, expr, dest, ed)

    # `handle_two_mvalues` BEFORE `find_common_type` (`05` §4.1:423-426, `T2-E5`)
    var then_is_m = (
        then_cv.category == ValueCategory.lvalue
        or then_cv.category == ValueCategory.bvalue
    )
    var else_is_m = (
        else_cv.category == ValueCategory.lvalue
        or else_cv.category == ValueCategory.bvalue
    )
    var wants_ref_or_lval = (
        dest.decl_kind == PatternDeclKind.ref_decl
        or dest.context == ExprContext.ref_init
        or dest.context == ExprContext.call_arg_value
        or dest.context == ExprContext.cond_expr
        or _is_lvalue_dest(dest)
    )
    if (
        then_is_m
        and else_is_m
        and solver.unify(dm, then_cv.type_id, else_cv.type_id)
    ):
        var m1 = _cvalue_mutability(dm, then_cv)
        var m2 = _cvalue_mutability(dm, else_cv)
        var eff_mut = m1 if m1 == m2 else OriginMutability.imm()
        if m1 == OriginMutability.mut() and m2 == OriginMutability.mut():
            eff_mut = OriginMutability.mut()
        var merged_origin = OriginId.INVALID
        if then_cv.origin.is_valid() and else_cv.origin.is_valid():
            var ops: List[OriginId] = [then_cv.origin, else_cv.origin]
            merged_origin = dm.arenas.origins.intern_union_typed(ops, eff_mut)
        elif then_cv.origin.is_valid():
            merged_origin = dm.arenas.origins.intern_mut_cast(
                then_cv.origin, eff_mut
            )
        elif else_cv.origin.is_valid():
            merged_origin = dm.arenas.origins.intern_mut_cast(
                else_cv.origin, eff_mut
            )
        var merged_cat = (
            ValueCategory.lvalue if eff_mut
            == OriginMutability.mut() else ValueCategory.bvalue
        )
        if wants_ref_or_lval or (
            _check_implicitly_copyable_type(
                then_cv.type_id, solver, dm, diag, span
            )
            == TriBool.no
        ):
            if wants_ref_or_lval:
                var ref_cv = CValue(
                    then_cv.type_id, merged_origin, merged_cat, False, None
                )
                _record_expr(cursor, solver, expr, ref_cv.type_id)
                return ref_cv^

    var common = find_common_type_with_diag(
        cursor, cf_ctx, solver, dm, diag, then_cv, else_cv, expected, span
    )
    if not common[0]:
        var ed_if = common[1] if common[1].is_valid() else diag.emit(
            "incompatible-conditional-branches",
            span,
            "incompatible conditional branch types",
        )
        return _poison_expr(cursor, solver, dm, expr, dest, ed_if)

    var res_tid = common[0].value()
    # Materializing a value result from lvalue/bvalue ternary arms requires ImplicitlyCopyable
    if not wants_ref_or_lval and (then_is_m or else_is_m):
        if not cursor.in_uninstantiated_generic:
            if (
                _check_implicitly_copyable_type(res_tid, solver, dm, diag, span)
                == TriBool.no
            ):
                var did = diag.emit(
                    "type-mismatch",
                    span,
                    String(
                        "value of type '",
                        _diag_type_name(dm, res_tid),
                        "' is not implicitly copyable",
                    ),
                )
                return _poison_expr(cursor, solver, dm, expr, dest, did)

    var out_cv = CValue(
        res_tid, OriginId.INVALID, ValueCategory.rvalue, False, None
    )
    if cursor.has_runtime_builder and not expected.is_valid():
        var mat_t = resolve_nonmaterializable_target(
            solver, dm, diag, res_tid, span
        )
        if mat_t.is_valid():
            out_cv.type_id = mat_t
    _record_expr(cursor, solver, expr, out_cv.type_id)
    return out_cv^


def _is_lvalue_dest(dest: ExprDest) -> Bool:
    match dest.kind:
        case (
            .lvalue_target(_, _)
            | .lvalue_buffer_taken(_, _)
            | .lvalue_contextual_type(_, _)
        ):
            return True
        case _:
            return False


def _outer_binding_is_immutable_lam(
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


def _find_untyped_sym_ref_in_type_expr(
    ast: FileAstArena, expr: ExprId, untyped_syms: Set[UInt32]
) -> UInt32:
    """Returns the first symbol in `untyped_syms` referenced inside `expr`, or 0.
    Used to enforce the `partially-untyped-lambda.md` self-reference ban."""
    if not expr.is_valid() or len(untyped_syms) == 0:
        return 0
    var stack = List[ExprId]()
    stack.append(expr)
    var steps = 0
    while len(stack) > 0 and steps < 256:
        steps += 1
        var cur = ast.unwrap_parens(stack.pop())
        if not cur.is_valid():
            continue
        match ast.get_expr(cur).kind:
            case .decl_ref(sym, _):
                if sym in untyped_syms:
                    return sym
            case .attr_ref(base_e, _, _):
                if base_e.is_valid():
                    stack.append(base_e)
            case .subscript(base_e, args_sp):
                if base_e.is_valid():
                    stack.append(base_e)
                var av = ast.view_call_args(args_sp)
                for i in range(len(av)):
                    if av[i].value.is_valid():
                        stack.append(av[i].value)
            case .call(callee_e, args_sp):
                if callee_e.is_valid():
                    stack.append(callee_e)
                var av = ast.view_call_args(args_sp)
                for i in range(len(av)):
                    if av[i].value.is_valid():
                        stack.append(av[i].value)
            case .binary_op(_, lhs_e, rhs_e):
                if lhs_e.is_valid():
                    stack.append(lhs_e)
                if rhs_e.is_valid():
                    stack.append(rhs_e)
            case .unary_op(_, inner_e):
                if inner_e.is_valid():
                    stack.append(inner_e)
            case .tuple_lit(esp) | .list_lit(esp):
                var ev = ast.view_expr_ids(esp)
                for i in range(len(ev)):
                    if ev[i].is_valid():
                        stack.append(ev[i])
            case .generator_type(psp, bt_e):
                var pv = ast.view_params(psp)
                for i in range(len(pv)):
                    if pv[i].type_expr.is_valid():
                        stack.append(pv[i].type_expr)
                if bt_e.is_valid():
                    stack.append(bt_e)
            case .fn_type(fs_idx):
                var fsig = ast.get_fn_sig(fs_idx)
                var fpv = ast.view_params(fsig.params)
                for i in range(len(fpv)):
                    if fpv[i].type_expr.is_valid():
                        stack.append(fpv[i].type_expr)
                var fav = ast.view_params(fsig.args)
                for i in range(len(fav)):
                    if fav[i].type_expr.is_valid():
                        stack.append(fav[i].type_expr)
                if fsig.return_type.is_valid():
                    stack.append(fsig.return_type)
                if fsig.error_type.is_valid():
                    stack.append(fsig.error_type)
            case .if_else(t_e, c_e, e_e):
                if t_e.is_valid():
                    stack.append(t_e)
                if c_e.is_valid():
                    stack.append(c_e)
                if e_e.is_valid():
                    stack.append(e_e)
            case _:
                pass
    return 0


def _extract_callable_sig_from_expected(
    expected: TypeId, dm: DeclMaterializer, depth: Int = 0
) -> Optional[Tuple[SliceSpan, SliceSpan, TypeId, UInt32, Bool]]:
    """Extracts `(params_span, args_span, ret_tid, meta_idx, is_closure_trait)`
    from a contextual callable type (`fn_type`, `generator_type`, `Some[def]`,
    callable trait, or generic `[F: def(...)]` param decl bound)."""
    if (
        depth > 4
        or not expected.is_valid()
        or Int(expected.raw) >= Int(dm.arenas.types.count())
    ):
        return None
    var ec = pre_align_param(expected, dm.arenas.types)
    if not ec.is_valid() or Int(ec.raw) >= Int(dm.arenas.types.count()):
        return None
    var ek = dm.arenas.types.get(ec).kind
    match ek:
        case .fn_type(ps, a_sp, rt, mi):
            return (ps, a_sp, rt, mi, False)
        case .generator_type(gp, body_t, _):
            if case .some(ft) = _unpack_fn_or_generator_sig(
                dm.arenas.types, body_t
            ):
                var eff_ps = ft[0] if not ft[0].is_empty() else gp
                return (eff_ps, ft[1], ft[2], ft[3], False)
        case .param_decl_type(pd):
            if dm.arenas.decls.is_valid_id(
                pd
            ) and dm.arenas.decls.has_signature(pd):
                var bt = dm.arenas.decls.get_signature(pd).type_id
                if bt.is_valid() and bt != expected:
                    if case .some(
                        inner_s
                    ) = _extract_callable_sig_from_expected(bt, dm, depth + 1):
                        return (
                            inner_s[0],
                            inner_s[1],
                            inner_s[2],
                            inner_s[3],
                            True,
                        )
        case _:
            if case .some(ct_fn) = _unwrap_closure_trait_fn_type(dm, ec):
                if case .some(ft) = _unpack_fn_or_generator_sig(
                    dm.arenas.types, ct_fn
                ):
                    return (ft[0], ft[1], ft[2], ft[3], True)
    return None


def _build_provisional_lambda_uvalue(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    sig_idx: UInt32,
    body_e: ExprId,
) -> AnyValuePayload:
    """Builds a `UValue.unresolved_lambda` carrying the provisional `fn_type`
    (with `TypeId.INVALID` holes, `ArgConvention.unresolved`, and
    `FnMetadata.effects_unresolved`), rejecting self-referential untyped params
    up front (`partially-untyped-lambda.md`)."""
    var span = _expr_span(cursor, dm, expr)
    if not _has_ast(cursor, dm):
        var did_l = diag.emit(
            "invalid-expr", span, "invalid lambda expression context"
        )
        return AnyValuePayload.error_val(did_l)
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var sig = ast.get_fn_sig(sig_idx)

    var p_specs_ast = List[AstParamSpec]()
    var pv_ast = ast.view_params(sig.params)
    for pi in range(len(pv_ast)):
        p_specs_ast.append(pv_ast[pi])

    var a_specs_ast = List[AstParamSpec]()
    var av_ast = ast.view_params(sig.args)
    for ai in range(len(av_ast)):
        a_specs_ast.append(av_ast[ai])

    # 1. Self-referential untyped param/arg ban (`partially-untyped-lambda.md:65-78`)
    var untyped_syms = Set[UInt32]()
    for pi in range(len(p_specs_ast)):
        if (
            not p_specs_ast[pi].type_expr.is_valid()
            and p_specs_ast[pi].name_sym != 0
            and p_specs_ast[pi].name_sym != StringInterner.SYM_WILDCARD
        ):
            untyped_syms.add(p_specs_ast[pi].name_sym)
    for ai in range(len(a_specs_ast)):
        if (
            not a_specs_ast[ai].type_expr.is_valid()
            and a_specs_ast[ai].name_sym != 0
            and a_specs_ast[ai].name_sym != StringInterner.SYM_WILDCARD
        ):
            untyped_syms.add(a_specs_ast[ai].name_sym)
    if len(untyped_syms) > 0:
        for pi in range(len(p_specs_ast)):
            if p_specs_ast[pi].type_expr.is_valid():
                var bad_sym = _find_untyped_sym_ref_in_type_expr(
                    ast, p_specs_ast[pi].type_expr, untyped_syms
                )
                if bad_sym != 0:
                    var a_nm = String(dm.arenas.interner.resolve_ref(bad_sym))
                    var b_nm = String(
                        dm.arenas.interner.resolve_ref(p_specs_ast[pi].name_sym)
                    )
                    var did_sr = diag.emit(
                        "E-LAMBDA-SELF-REF-UNTYPED",
                        p_specs_ast[pi].span,
                        String(
                            "cannot use '",
                            a_nm,
                            "' in the type of '",
                            b_nm,
                            "' because the type of '",
                            a_nm,
                            "' is not specified",
                        ),
                    )
                    if cursor.file_id.is_valid():
                        cursor.poisoned_exprs.add(
                            p3_expr_key(cursor.file_id, expr)
                        )
                    return AnyValuePayload.error_val(did_sr)
        for ai in range(len(a_specs_ast)):
            if a_specs_ast[ai].type_expr.is_valid():
                var bad_sym = _find_untyped_sym_ref_in_type_expr(
                    ast, a_specs_ast[ai].type_expr, untyped_syms
                )
                if bad_sym != 0:
                    var a_nm = String(dm.arenas.interner.resolve_ref(bad_sym))
                    var b_nm = String(
                        dm.arenas.interner.resolve_ref(a_specs_ast[ai].name_sym)
                    )
                    var did_sr = diag.emit(
                        "E-LAMBDA-SELF-REF-UNTYPED",
                        a_specs_ast[ai].span,
                        String(
                            "cannot use '",
                            a_nm,
                            "' in the type of '",
                            b_nm,
                            "' because the type of '",
                            a_nm,
                            "' is not specified",
                        ),
                    )
                    if cursor.file_id.is_valid():
                        cursor.poisoned_exprs.add(
                            p3_expr_key(cursor.file_id, expr)
                        )
                    return AnyValuePayload.error_val(did_sr)
        if sig.return_type.is_valid():
            var bad_sym = _find_untyped_sym_ref_in_type_expr(
                ast, sig.return_type, untyped_syms
            )
            if bad_sym != 0:
                var a_nm = String(dm.arenas.interner.resolve_ref(bad_sym))
                var did_sr = diag.emit(
                    "E-LAMBDA-SELF-REF-UNTYPED",
                    span,
                    String(
                        "cannot use '",
                        a_nm,
                        "' in the return type because the type of '",
                        a_nm,
                        "' is not specified",
                    ),
                )
                if cursor.file_id.is_valid():
                    cursor.poisoned_exprs.add(p3_expr_key(cursor.file_id, expr))
                return AnyValuePayload.error_val(did_sr)

    var bound_syms = Set[UInt32]()
    for pi in range(len(p_specs_ast)):
        if p_specs_ast[pi].name_sym != 0:
            bound_syms.add(p_specs_ast[pi].name_sym)
    for ai in range(len(a_specs_ast)):
        if a_specs_ast[ai].name_sym != 0:
            bound_syms.add(a_specs_ast[ai].name_sym)
    var free_vars = List[Tuple[UInt32, FileSpan]]()
    var seen_free = Set[UInt32]()
    _collect_free_runtime_vars_in_expr(
        ast, body_e, bound_syms, cursor, dm, free_vars, seen_free
    )

    var lam_scope = dm.index_lambda_scope(
        cursor.file_id,
        cursor.ast_idx,
        expr,
        cursor.scope,
        dm.arenas.decls.get_entry(
            cursor.enclosing_decl
        ).owner_module if dm.arenas.decls.is_valid_id(
            cursor.enclosing_decl
        ) else ModuleId.INVALID,
        cursor.enclosing_decl,
    )
    var prov_cursor = InferCursor(cursor.file_id, cursor.ast_idx, lam_scope)
    prov_cursor.enclosing_decl = cursor.enclosing_decl
    prov_cursor.enclosing_type_decl = cursor.enclosing_type_decl
    prov_cursor.in_uninstantiated_generic = cursor.in_uninstantiated_generic
    prov_cursor.has_runtime_builder = cursor.has_runtime_builder
    prov_cursor.local_cvalues = cursor.local_cvalues.copy()
    prov_cursor.local_sym_decls = cursor.local_sym_decls.copy()
    prov_cursor.local_sym_cvalues = cursor.local_sym_cvalues.copy()
    prov_cursor.immutable_locals = cursor.immutable_locals.copy()
    var prov_frame = solver.eval_ctx.push_frame()

    var has_untyped = False
    var has_omitted_conv = False
    var prov_params = List[FnParamSpec](capacity=len(p_specs_ast))
    for pi in range(len(p_specs_ast)):
        var pp = p_specs_ast[pi]
        var ptid: TypeId
        if pp.type_expr.is_valid():
            ptid = _eval_type_expr(
                hooks,
                prov_cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                pp.type_expr,
                lam_scope,
            )
            if dm.arenas.types.is_error_type(ptid):
                var ed = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(ptid).kind:
                    ed = d
                solver.eval_ctx.pop_frame(prov_frame)
                return AnyValuePayload.error_val(ed)
        else:
            ptid = TypeId.INVALID
            has_untyped = True
        prov_params.append(
            FnParamSpec(
                pp.name_sym,
                ptid,
                ArgConvention.comptime_param,
                _map_ast_passing_kind(pp.passing),
                pp.default_expr.is_valid(),
                ParamExprId.INVALID,
            )
        )
        if pp.name_sym != 0 and ptid.is_valid():
            var phits = dm.arenas.scopes.lookup_local(lam_scope, pp.name_sym)
            if len(phits) > 0:
                var pd_l = phits[0]
                var pe_l = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(pd_l, ptid)
                )
                var pv_l = PValue.symbolic_param_expr(pe_l)
                solver.eval_ctx.bind_local(pp.name_sym, pv_l)
                var cv_p = CValue(
                    ptid,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](pv_l),
                )
                prov_cursor.local_cvalues[pd_l] = cv_p.copy()
                prov_cursor.local_sym_decls[pp.name_sym] = pd_l
                prov_cursor.local_sym_cvalues[pp.name_sym] = cv_p^

    var prov_args = List[FnParamSpec](capacity=len(a_specs_ast))
    for ai in range(len(a_specs_ast)):
        var ap = a_specs_ast[ai]
        var atid = TypeId.INVALID
        if ap.type_expr.is_valid():
            atid = _eval_type_expr(
                hooks,
                prov_cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                ap.type_expr,
                lam_scope,
            )
            if dm.arenas.types.is_error_type(atid):
                var ed = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(atid).kind:
                    ed = d
                solver.eval_ctx.pop_frame(prov_frame)
                return AnyValuePayload.error_val(ed)
        else:
            has_untyped = True
        var aconv = ArgConvention.unresolved
        if ap.convention == AstArgConvention.unspecified:
            has_omitted_conv = True
        else:
            aconv = _map_ast_arg_convention(ap.convention)
        prov_args.append(
            FnParamSpec(
                ap.name_sym,
                atid,
                aconv,
                _map_ast_passing_kind(ap.passing),
                ap.default_expr.is_valid(),
                ParamExprId.INVALID,
            )
        )

    var prov_ret = TypeId.INVALID
    var has_omitted_ret = not sig.return_type.is_valid()
    if sig.return_type.is_valid():
        prov_ret = _eval_type_expr(
            hooks,
            prov_cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            sig.return_type,
            lam_scope,
        )
        if dm.arenas.types.is_error_type(prov_ret):
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(prov_ret).kind:
                ed = d
            solver.eval_ctx.pop_frame(prov_frame)
            return AnyValuePayload.error_val(ed)

    var prov_err = TypeId.INVALID
    if sig.is_raising and sig.error_type.is_valid():
        prov_err = _eval_type_expr(
            hooks,
            prov_cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            sig.error_type,
            lam_scope,
        )
    solver.eval_ctx.pop_frame(prov_frame)

    var lam_c_abi = (
        sig.abi_sym != 0 and dm.arenas.interner.resolve_ref(sig.abi_sym) == "C"
    )
    var has_explicit_effects = (
        sig.is_raising or sig.is_async or lam_c_abi or sig.is_thin
    )
    var effects_unresolved = not has_explicit_effects
    var prov_is_thin = (not sig.has_capture_list) and (len(free_vars) == 0)
    var prov_meta = FnMetadata(
        sig.is_raising,
        prov_err,
        False,
        False,
        False,
        lam_c_abi,
        prov_is_thin,
        sig.is_async,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
        sig.nested_origin_access,
        SliceSpan.EMPTY,
        effects_unresolved,
    )
    var prov_meta_idx = dm.arenas.types.intern_fn_metadata(prov_meta)
    var prov_pspan = (
        dm.arenas.types.intern_fn_param_slice(ImmSpan(prov_params)) if len(
            prov_params
        )
        > 0 else SliceSpan.EMPTY
    )
    var prov_aspan = dm.arenas.types.intern_fn_param_slice(ImmSpan(prov_args))
    var prov_fn_tid = dm.arenas.types.intern(
        TypeKind.fn_type(prov_pspan, prov_aspan, prov_ret, prov_meta_idx)
    )
    var info_idx = solver.m4.push_unresolved_lambda(
        UnresolvedLambdaInfo(
            expr=expr,
            sig_idx=sig_idx,
            body_expr=body_e,
            provisional_fn_type=prov_fn_tid,
            has_capture_list=sig.has_capture_list,
            has_untyped_param_or_arg=has_untyped,
            has_omitted_return=has_omitted_ret,
            has_omitted_convention=has_omitted_conv,
            has_explicit_effects=has_explicit_effects,
        )
    )
    return AnyValuePayload.uvalue(UValue.unresolved_lambda(expr, info_idx))


def _synthesize_lambda_expr(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    sig_idx: UInt32,
    body_e: ExprId,
    expected: TypeId = TypeId.INVALID,
    allow_unguided_ret_for_generic: Bool = False,
) -> AnyValuePayload:
    """Materializes a lambda expression against an optional contextual callable
    type `expected` (back-filling omitted param/arg/return types, conventions,
    and effects) or enforces unguided fallback rules (`partially-untyped-lambda.md`).
    """
    var span = _expr_span(cursor, dm, expr)
    if not _has_ast(cursor, dm):
        var did_l = diag.emit(
            "invalid-expr", span, "invalid lambda expression context"
        )
        return AnyValuePayload.error_val(did_l)
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var sig = ast.get_fn_sig(sig_idx)

    var cap_items = List[AstCaptureItem]()
    var cv_cap = ast.view_captures(sig.captures)
    for ci in range(len(cv_cap)):
        cap_items.append(cv_cap[ci])

    var p_specs_ast = List[AstParamSpec]()
    var pv_ast = ast.view_params(sig.params)
    for pi in range(len(pv_ast)):
        p_specs_ast.append(pv_ast[pi])

    var a_specs_ast = List[AstParamSpec]()
    var av = ast.view_params(sig.args)
    for ai in range(len(av)):
        a_specs_ast.append(av[ai])

    # Self-referential untyped param/arg ban (`partially-untyped-lambda.md:65-78`)
    var untyped_syms = Set[UInt32]()
    for pi in range(len(p_specs_ast)):
        if (
            not p_specs_ast[pi].type_expr.is_valid()
            and p_specs_ast[pi].name_sym != 0
            and p_specs_ast[pi].name_sym != StringInterner.SYM_WILDCARD
        ):
            untyped_syms.add(p_specs_ast[pi].name_sym)
    for ai in range(len(a_specs_ast)):
        if (
            not a_specs_ast[ai].type_expr.is_valid()
            and a_specs_ast[ai].name_sym != 0
            and a_specs_ast[ai].name_sym != StringInterner.SYM_WILDCARD
        ):
            untyped_syms.add(a_specs_ast[ai].name_sym)
    if len(untyped_syms) > 0:
        for pi in range(len(p_specs_ast)):
            if p_specs_ast[pi].type_expr.is_valid():
                var bad_sym = _find_untyped_sym_ref_in_type_expr(
                    ast, p_specs_ast[pi].type_expr, untyped_syms
                )
                if bad_sym != 0:
                    var a_nm = String(dm.arenas.interner.resolve_ref(bad_sym))
                    var b_nm = String(
                        dm.arenas.interner.resolve_ref(p_specs_ast[pi].name_sym)
                    )
                    var did_sr = diag.emit(
                        "E-LAMBDA-SELF-REF-UNTYPED",
                        p_specs_ast[pi].span,
                        String(
                            "cannot use '",
                            a_nm,
                            "' in the type of '",
                            b_nm,
                            "' because the type of '",
                            a_nm,
                            "' is not specified",
                        ),
                    )
                    return AnyValuePayload.error_val(did_sr)
        for ai in range(len(a_specs_ast)):
            if a_specs_ast[ai].type_expr.is_valid():
                var bad_sym = _find_untyped_sym_ref_in_type_expr(
                    ast, a_specs_ast[ai].type_expr, untyped_syms
                )
                if bad_sym != 0:
                    var a_nm = String(dm.arenas.interner.resolve_ref(bad_sym))
                    var b_nm = String(
                        dm.arenas.interner.resolve_ref(a_specs_ast[ai].name_sym)
                    )
                    var did_sr = diag.emit(
                        "E-LAMBDA-SELF-REF-UNTYPED",
                        a_specs_ast[ai].span,
                        String(
                            "cannot use '",
                            a_nm,
                            "' in the type of '",
                            b_nm,
                            "' because the type of '",
                            a_nm,
                            "' is not specified",
                        ),
                    )
                    return AnyValuePayload.error_val(did_sr)
        if sig.return_type.is_valid():
            var bad_sym = _find_untyped_sym_ref_in_type_expr(
                ast, sig.return_type, untyped_syms
            )
            if bad_sym != 0:
                var a_nm = String(dm.arenas.interner.resolve_ref(bad_sym))
                var did_sr = diag.emit(
                    "E-LAMBDA-SELF-REF-UNTYPED",
                    span,
                    String(
                        "cannot use '",
                        a_nm,
                        "' in the return type because the type of '",
                        a_nm,
                        "' is not specified",
                    ),
                )
                return AnyValuePayload.error_val(did_sr)

    var has_ctx_callable = False
    var exp_user_params = List[FnParamSpec]()
    var exp_args = List[FnParamSpec]()
    var exp_ret = TypeId.INVALID
    var exp_meta = _fn_metadata_or_default(dm.arenas.types, UInt32(0xFFFF_FFFF))
    var exp_is_closure_trait = False
    if expected.is_valid():
        if case .some(csig) = _extract_callable_sig_from_expected(expected, dm):
            has_ctx_callable = True
            var epv = dm.arenas.types.fn_param_slice_view(csig[0])
            for i in range(len(epv)):
                if epv[i].passing != PassingKind.implicit:
                    exp_user_params.append(epv[i])
            var err_sym_e = dm.arenas.interner.intern("__error__")
            var res_sym_e = dm.arenas.interner.intern("__result__")
            var eav = dm.arenas.types.fn_param_slice_view(csig[1])
            for i in range(len(eav)):
                if eav[i].name_sym == err_sym_e or eav[i].name_sym == res_sym_e:
                    continue
                exp_args.append(eav[i])
            exp_ret = csig[2]
            exp_meta = _fn_metadata_or_default(dm.arenas.types, csig[3])
            exp_is_closure_trait = csig[4]

    var bound_syms = Set[UInt32]()
    for pi in range(len(p_specs_ast)):
        if p_specs_ast[pi].name_sym != 0:
            bound_syms.add(p_specs_ast[pi].name_sym)
    for ai in range(len(a_specs_ast)):
        if a_specs_ast[ai].name_sym != 0:
            bound_syms.add(a_specs_ast[ai].name_sym)
    var free_vars = List[Tuple[UInt32, FileSpan]]()
    var seen_free = Set[UInt32]()
    _collect_free_runtime_vars_in_expr(
        ast, body_e, bound_syms, cursor, dm, free_vars, seen_free
    )

    var num_captures = len(cap_items) + len(free_vars)
    if cursor.in_comptime_context and (
        (sig.has_capture_list and len(cap_items) > 0) or len(free_vars) > 0
    ):
        var did = diag.emit(
            "closure-capture-in-comptime",
            span,
            "closures in parameter expressions cannot capture runtime state",
        )
        return AnyValuePayload.error_val(did)

    # Validate contextual callable signature compatibility when guided
    if has_ctx_callable:
        if (
            exp_meta.is_thin
            and not exp_is_closure_trait
            and sig.has_capture_list
        ):
            var did_cap = diag.emit(
                "invalid-lambda-conversion",
                span,
                (
                    "a lambda with a capture list cannot convert to a"
                    " function pointer type"
                ),
            )
            return AnyValuePayload.error_val(did_cap)
        if len(p_specs_ast) != len(exp_user_params):
            var did_pc = diag.emit(
                "invalid-lambda-conversion",
                span,
                String(
                    "cannot convert lambda: lambda declares ",
                    String(len(p_specs_ast)),
                    " parameter(s), but expected type declares ",
                    String(len(exp_user_params)),
                ),
            )
            return AnyValuePayload.error_val(did_pc)
        if len(a_specs_ast) != len(exp_args):
            var did_ac = diag.emit(
                "invalid-lambda-conversion",
                span,
                String(
                    "cannot convert lambda: lambda declares ",
                    String(len(a_specs_ast)),
                    " argument(s), but expected type declares ",
                    String(len(exp_args)),
                ),
            )
            return AnyValuePayload.error_val(did_ac)

    # Create lambda scope and bind params & args
    var lam_scope = dm.index_lambda_scope(
        cursor.file_id,
        cursor.ast_idx,
        expr,
        cursor.scope,
        dm.arenas.decls.get_entry(
            cursor.enclosing_decl
        ).owner_module if dm.arenas.decls.is_valid_id(
            cursor.enclosing_decl
        ) else ModuleId.INVALID,
        cursor.enclosing_decl,
    )

    var fn_param_specs = List[FnParamSpec](capacity=len(p_specs_ast))
    var fn_arg_specs = List[FnParamSpec](capacity=len(a_specs_ast))
    var lam_cursor = InferCursor(cursor.file_id, cursor.ast_idx, lam_scope)
    lam_cursor.enclosing_decl = cursor.enclosing_decl
    lam_cursor.enclosing_type_decl = cursor.enclosing_type_decl
    lam_cursor.in_uninstantiated_generic = cursor.in_uninstantiated_generic
    lam_cursor.has_runtime_builder = cursor.has_runtime_builder
    lam_cursor.local_cvalues = cursor.local_cvalues.copy()
    lam_cursor.local_sym_decls = cursor.local_sym_decls.copy()
    lam_cursor.local_sym_cvalues = cursor.local_sym_cvalues.copy()
    lam_cursor.immutable_locals = cursor.immutable_locals.copy()
    var lam_eval_frame = solver.eval_ctx.push_frame()

    for pi in range(len(p_specs_ast)):
        var pp = p_specs_ast[pi]
        var p_passing = _map_ast_passing_kind(pp.passing)
        var ptid: TypeId
        if pp.type_expr.is_valid():
            ptid = _eval_type_expr(
                hooks,
                lam_cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                pp.type_expr,
                lam_scope,
            )
            if dm.arenas.types.is_error_type(ptid):
                var ed = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(ptid).kind:
                    ed = d
                solver.eval_ctx.pop_frame(lam_eval_frame)
                return AnyValuePayload.error_val(ed)
        elif has_ctx_callable and pi < len(exp_user_params):
            ptid = exp_user_params[pi].type_id
            var epk_p = exp_user_params[pi].passing
            var a_is_va_p = (
                p_passing == PassingKind.variadic_types
                or p_passing == PassingKind.variadic_vals
            )
            var e_is_va_p = (
                epk_p == PassingKind.variadic_types
                or epk_p == PassingKind.variadic_vals
            )
            if a_is_va_p != e_is_va_p:
                var pnm = String(dm.arenas.interner.resolve_ref(pp.name_sym))
                var did_vp = diag.emit(
                    "invalid-lambda-conversion",
                    pp.span,
                    String(
                        "compile-time parameter '",
                        pnm,
                        "' must be variadic" if e_is_va_p else (
                            "' must not be variadic"
                        ),
                    ),
                )
                solver.eval_ctx.pop_frame(lam_eval_frame)
                return AnyValuePayload.error_val(did_vp)
            p_passing = epk_p
        else:
            var pnm = String(dm.arenas.interner.resolve_ref(pp.name_sym)) if (
                pp.name_sym != 0
            ) else String("_")
            var did_up = diag.emit(
                "E-LAMBDA-UNTYPED-NO-CTX",
                pp.span,
                String(
                    "cannot infer the type of parameter '",
                    pnm,
                    "' without a contextual type",
                ),
            )
            solver.eval_ctx.pop_frame(lam_eval_frame)
            return AnyValuePayload.error_val(did_up)
        fn_param_specs.append(
            FnParamSpec(
                pp.name_sym,
                ptid,
                ArgConvention.comptime_param,
                p_passing,
                pp.default_expr.is_valid(),
                ParamExprId.INVALID,
            )
        )
        if pp.name_sym != 0:
            var phits = dm.arenas.scopes.lookup_local(lam_scope, pp.name_sym)
            if len(phits) > 0:
                var pd_l = phits[0]
                var pe_l = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(pd_l, ptid)
                )
                var pv_l = PValue.symbolic_param_expr(pe_l)
                solver.eval_ctx.bind_local(pp.name_sym, pv_l)
                var cv_p = CValue(
                    ptid,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](pv_l),
                )
                lam_cursor.local_cvalues[pd_l] = cv_p.copy()
                lam_cursor.local_sym_decls[pp.name_sym] = pd_l
                lam_cursor.local_sym_cvalues[pp.name_sym] = cv_p^
            else:
                var pe_idx = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_index_ref(0, UInt16(pi), ptid)
                )
                var pv_i = PValue.symbolic_param_expr(pe_idx)
                solver.eval_ctx.bind_local(pp.name_sym, pv_i)
                lam_cursor.local_sym_cvalues[pp.name_sym] = CValue(
                    ptid,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](pv_i),
                )

    # Validate `{mut}` capture escalation & propagate `{imm}` capture immutability
    # (Mojo 1.3: unannotated `lambda ():` defaults to `imm` captures)
    var seen_lam_imm = Set[UInt32]()
    for ci in range(len(cap_items)):
        var csym_l = cap_items[ci].name_sym
        if csym_l == 0 or csym_l in seen_lam_imm:
            continue
        seen_lam_imm.add(csym_l)
        var cc_l = cap_items[ci].convention
        var wants_mut_l = cc_l == AstCaptureConv.mut or (
            cc_l == AstCaptureConv.unspecified
            and sig.default_capture == AstCaptureConv.mut
        )
        if wants_mut_l and _outer_binding_is_immutable_lam(cursor, dm, csym_l):
            var cname = String(dm.arenas.interner.resolve_ref(csym_l))
            var did = diag.emit(
                "E-MUTATE-IMMUTABLE",
                cap_items[ci]
                .span if cap_items[ci]
                .span.file.is_valid() else span,
                String(
                    "cannot capture '",
                    cname,
                    "' by mut because it is immutable",
                ),
            )
            if cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(p3_expr_key(cursor.file_id, expr))
            solver.eval_ctx.pop_frame(lam_eval_frame)
            return AnyValuePayload.error_val(did)
        var is_imm_l = (
            cc_l == AstCaptureConv.imm
            or cc_l == AstCaptureConv.read_deprecated
            or (
                cc_l == AstCaptureConv.unspecified
                and (
                    sig.default_capture == AstCaptureConv.imm
                    or sig.default_capture == AstCaptureConv.read_deprecated
                    or sig.default_capture == AstCaptureConv.unspecified
                )
            )
        )
        if is_imm_l:
            var cd_l = lam_cursor.local_sym_decls.find(csym_l).or_else(
                DeclId.INVALID
            )
            _apply_imm_capture_origin(lam_cursor, dm, cd_l, csym_l)
    for fi in range(len(free_vars)):
        var fsym_l = free_vars[fi][0]
        if fsym_l == 0 or fsym_l in seen_lam_imm:
            continue
        seen_lam_imm.add(fsym_l)
        var fd_l = lam_cursor.local_sym_decls.find(fsym_l).or_else(
            DeclId.INVALID
        )
        if sig.default_capture == AstCaptureConv.mut:
            if _outer_binding_is_immutable_lam(cursor, dm, fsym_l):
                var cname = String(dm.arenas.interner.resolve_ref(fsym_l))
                var did = diag.emit(
                    "E-MUTATE-IMMUTABLE",
                    free_vars[fi][1] if free_vars[fi][
                        1
                    ].file.is_valid() else span,
                    String(
                        "cannot capture '",
                        cname,
                        "' by mut because it is immutable",
                    ),
                )
                if cursor.file_id.is_valid():
                    cursor.poisoned_exprs.add(p3_expr_key(cursor.file_id, expr))
                solver.eval_ctx.pop_frame(lam_eval_frame)
                return AnyValuePayload.error_val(did)
        var is_imm_f = (
            sig.default_capture == AstCaptureConv.imm
            or sig.default_capture == AstCaptureConv.read_deprecated
            or sig.default_capture == AstCaptureConv.unspecified
        )
        if is_imm_f:
            _apply_imm_capture_origin(lam_cursor, dm, fd_l, fsym_l)

    for ai in range(len(a_specs_ast)):
        var ap = a_specs_ast[ai]
        var a_passing = _map_ast_passing_kind(ap.passing)
        var arg_tid: TypeId
        var conv: ArgConvention
        if has_ctx_callable and ai < len(exp_args):
            var e_arg = exp_args[ai]
            var epk_a = e_arg.passing
            if (a_passing == PassingKind.variadic_kw) != (
                epk_a == PassingKind.variadic_kw
            ):
                var did_kw = diag.emit(
                    "invalid-lambda-conversion",
                    ap.span,
                    "function must take a '**kwargs' argument" if (
                        epk_a == PassingKind.variadic_kw
                    ) else "function must not take a '**kwargs' argument",
                )
                solver.eval_ctx.pop_frame(lam_eval_frame)
                return AnyValuePayload.error_val(did_kw)
            var a_is_va = (
                a_passing == PassingKind.variadic_vals
                or a_passing == PassingKind.variadic_types
            )
            var e_is_va = (
                epk_a == PassingKind.variadic_vals
                or epk_a == PassingKind.variadic_types
            )
            if a_is_va != e_is_va:
                var anm = String(dm.arenas.interner.resolve_ref(ap.name_sym))
                var did_va = diag.emit(
                    "invalid-lambda-conversion",
                    ap.span,
                    String(
                        "argument '",
                        anm,
                        "' must be variadic" if e_is_va else (
                            "' must not be variadic"
                        ),
                    ),
                )
                solver.eval_ctx.pop_frame(lam_eval_frame)
                return AnyValuePayload.error_val(did_va)
            if ap.convention == AstArgConvention.unspecified:
                conv = (
                    e_arg.convention if e_arg.convention
                    != ArgConvention.unresolved else ArgConvention.imm
                )
            else:
                conv = _map_ast_arg_convention(ap.convention)
                var cchk = _conventions_convertible_contravariant(
                    conv, e_arg.convention
                )
                if not cchk[0]:
                    var anm = String(
                        dm.arenas.interner.resolve_ref(ap.name_sym)
                    )
                    var did_cv = diag.emit(
                        "invalid-lambda-conversion",
                        ap.span,
                        String(
                            "argument '",
                            anm,
                            (
                                "': incompatible argument convention for"
                                " expected callable type"
                            ),
                        ),
                    )
                    solver.eval_ctx.pop_frame(lam_eval_frame)
                    return AnyValuePayload.error_val(did_cv)
            if ap.type_expr.is_valid():
                arg_tid = _eval_type_expr(
                    hooks,
                    lam_cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    ap.type_expr,
                    lam_scope,
                )
                if dm.arenas.types.is_error_type(arg_tid):
                    var ed = DiagId.INVALID
                    if case .error_type(d) = dm.arenas.types.get(arg_tid).kind:
                        ed = d
                    solver.eval_ctx.pop_frame(lam_eval_frame)
                    return AnyValuePayload.error_val(ed)
                var e_at_chk = pre_align_param(e_arg.type_id, dm.arenas.types)
                if e_at_chk.is_valid() and Int(e_at_chk.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(ei_in, _, _) = dm.arenas.types.get(
                        e_at_chk
                    ).kind:
                        e_at_chk = pre_align_param(ei_in, dm.arenas.types)
                if (
                    e_at_chk.is_valid()
                    and not is_symbolic_or_deferred_type(dm, e_at_chk)
                    and not is_symbolic_or_deferred_type(dm, arg_tid)
                    and not solver.unify(dm, arg_tid, e_at_chk)
                ):
                    var anm = String(
                        dm.arenas.interner.resolve_ref(ap.name_sym)
                    )
                    var did_tm = diag.emit(
                        "invalid-lambda-conversion",
                        ap.span,
                        String(
                            "argument '",
                            anm,
                            "' has type '",
                            _diag_type_name(dm, arg_tid),
                            "', but expected type has '",
                            _diag_type_name(dm, e_at_chk),
                            "'",
                        ),
                    )
                    solver.eval_ctx.pop_frame(lam_eval_frame)
                    return AnyValuePayload.error_val(did_tm)
            else:
                arg_tid = e_arg.type_id
                if conv != ArgConvention.ref_arg:
                    var ec_arg = pre_align_param(arg_tid, dm.arenas.types)
                    if ec_arg.is_valid() and Int(ec_arg.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(e_in, _, _) = dm.arenas.types.get(
                            ec_arg
                        ).kind:
                            arg_tid = e_in
                a_passing = epk_a
        else:
            if not ap.type_expr.is_valid():
                var anm = String(
                    dm.arenas.interner.resolve_ref(ap.name_sym)
                ) if (ap.name_sym != 0) else String("_")
                var did_ua = diag.emit(
                    "E-LAMBDA-UNTYPED-NO-CTX",
                    ap.span,
                    String(
                        "cannot infer the type of argument '",
                        anm,
                        "' without a contextual type",
                    ),
                )
                solver.eval_ctx.pop_frame(lam_eval_frame)
                return AnyValuePayload.error_val(did_ua)
            arg_tid = _eval_type_expr(
                hooks,
                lam_cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                ap.type_expr,
                lam_scope,
            )
            if dm.arenas.types.is_error_type(arg_tid):
                var ed = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(arg_tid).kind:
                    ed = d
                solver.eval_ctx.pop_frame(lam_eval_frame)
                return AnyValuePayload.error_val(ed)
            conv = _map_ast_arg_convention(ap.convention)
        fn_arg_specs.append(
            FnParamSpec(
                ap.name_sym,
                arg_tid,
                conv,
                a_passing,
                ap.default_expr.is_valid(),
                ParamExprId.INVALID,
            )
        )
        if ap.name_sym != 0:
            var amut = (
                OriginMutability.mut() if conv == ArgConvention.mut
                or conv == ArgConvention.owned_var
                or conv == ArgConvention.out else OriginMutability.imm()
            )
            var acat = (
                ValueCategory.lvalue if amut
                == OriginMutability.mut() else ValueCategory.bvalue
            )
            var lhits = dm.arenas.scopes.lookup_local(lam_scope, ap.name_sym)
            if len(lhits) > 0:
                var ad = lhits[0]
                var aoid = dm.arenas.origins.intern_param_decl_ref(ad, amut)
                var cv_lam = CValue(arg_tid, aoid, acat, False, None)
                lam_cursor.local_cvalues[ad] = cv_lam.copy()
                lam_cursor.local_sym_decls[ap.name_sym] = ad
                lam_cursor.local_sym_cvalues[ap.name_sym] = cv_lam^
            else:
                lam_cursor.local_sym_cvalues[ap.name_sym] = CValue(
                    arg_tid, OriginId.INVALID, acat, False, None
                )

    var lam_c_abi = (
        sig.abi_sym != 0 and dm.arenas.interner.resolve_ref(sig.abi_sym) == "C"
    )
    var has_explicit_effects = (
        sig.is_raising or sig.is_async or lam_c_abi or sig.is_thin
    )
    var eff_is_raising = sig.is_raising
    var eff_err_tid = TypeId.INVALID
    var eff_is_async = sig.is_async
    if sig.is_raising and sig.error_type.is_valid():
        eff_err_tid = _eval_type_expr(
            hooks,
            lam_cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            sig.error_type,
            lam_scope,
        )
    elif has_ctx_callable and not has_explicit_effects:
        eff_is_raising = is_effectively_raising(exp_meta, solver, dm)
        if eff_is_raising:
            eff_err_tid = exp_meta.error_type
        eff_is_async = exp_meta.is_async
    elif has_ctx_callable and sig.is_raising and not sig.error_type.is_valid():
        if (
            is_effectively_raising(exp_meta, solver, dm)
            and exp_meta.error_type.is_valid()
        ):
            eff_err_tid = exp_meta.error_type

    var ann_ret = resolve_type_projection_sema(
        exp_ret, solver, dm, diag, span
    ) if (exp_ret.is_valid()) else TypeId.INVALID
    var ann_ret_is_ref = False
    if sig.return_type.is_valid():
        ann_ret = _eval_type_expr(
            hooks,
            lam_cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            sig.return_type,
            lam_scope,
        )
    elif allow_unguided_ret_for_generic and ann_ret.is_valid():
        var arc = pre_align_param(ann_ret, dm.arenas.types)
        if arc.is_valid() and Int(arc.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(arc).kind:
                case .param_index_type(_, _) | .param_decl_type(_):
                    ann_ret = TypeId.INVALID
                case _:
                    pass
    var body_check_ret = ann_ret
    if ann_ret.is_valid() and Int(ann_ret.raw) < Int(dm.arenas.types.count()):
        var arc2 = pre_align_param(ann_ret, dm.arenas.types)
        if arc2.is_valid() and Int(arc2.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(r_in, _, _) = dm.arenas.types.get(arc2).kind:
                ann_ret_is_ref = True
                body_check_ret = r_in

    lam_cursor.fn_raises = eff_is_raising
    lam_cursor.expected_error_type = eff_err_tid
    lam_cursor.expected_return_type = body_check_ret
    var body_cv = hooks.check(
        lam_cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        body_e,
        ExprDest.for_type(
            ExprContext.return_value,
            body_check_ret,
            body_check_ret.is_valid()
            and dm.arenas.types.is_error_type(body_check_ret),
        ) if body_check_ret.is_valid() else ExprDest.unguided(
            ExprContext.return_value
        ),
    )
    solver.eval_ctx.pop_frame(lam_eval_frame)
    cursor.poisoned_exprs.update(lam_cursor.poisoned_exprs)
    cursor.handled_assign_exprs.update(lam_cursor.handled_assign_exprs)
    cursor.typed_info.merge_from(lam_cursor.typed_info)
    if dm.arenas.types.is_error_type(body_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(body_cv.type_id).kind:
            ed = d
        return AnyValuePayload.error_val(ed)

    # Unguided omitted return type: `type_of(body)` decayed to rvalue!
    # Returning a borrowed lvalue/bvalue of a non-`ImplicitlyCopyable` type
    # fails with an explicit diagnostic (`partially-untyped-lambda.md:301-312`).
    if (
        not sig.return_type.is_valid()
        and not ann_ret.is_valid()
        and not ann_ret_is_ref
        and body_cv.category != ValueCategory.rvalue
        and body_cv.category != ValueCategory.pvalue
        and body_cv.type_id.is_valid()
        and not is_symbolic_or_deferred_type(dm, body_cv.type_id)
    ):
        var ic_v = _check_implicitly_copyable_type(
            body_cv.type_id, solver, dm, diag, span
        )
        if ic_v == TriBool.no:
            var tnm = _diag_type_name(dm, body_cv.type_id)
            var did_ic = diag.emit(
                "E-NON-IMPLICITLY-COPYABLE",
                span,
                String(
                    "value of type '",
                    tnm,
                    (
                        "' cannot be implicitly copied, it does not conform to"
                        " 'ImplicitlyCopyable'"
                    ),
                ),
            )
            diag.add_note(
                did_ic,
                span,
                String(
                    "result type '",
                    tnm,
                    "' was inferred from the lambda body; write '-> ref [...] ",
                    tnm,
                    "' to return a reference",
                ),
            )
            return AnyValuePayload.error_val(did_ic)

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
        if not cd.is_valid() and cursor.scope.is_valid():
            var lex_c = dm.arenas.scopes.lookup_lexical(cursor.scope, csym)
            for lci in range(len(lex_c)):
                var ld_c = lex_c[lci]
                if (
                    dm.arenas.decls.is_valid_id(ld_c)
                    and dm.arenas.decls.get_entry(ld_c).kind == DeclKind.fn_decl
                ):
                    cd = ld_c
                    if ld_c in cursor.typed_info.closure_captures:
                        break
        if cd.is_valid():
            if case .some(lcv_r) = cursor.local_cvalues.find(cd):
                c_tid = lcv_r.type_id
                c_oid = lcv_r.origin
            elif dm.arenas.decls.get_entry(
                cd
            ).kind == DeclKind.fn_decl and dm.arenas.decls.has_signature(cd):
                c_tid = dm.arenas.decls.get_signature(cd).type_id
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
            if sig.default_capture == AstCaptureConv.mut:
                eff_conv = ArgConvention.mut
            elif (
                sig.default_capture == AstCaptureConv.var_copy
                or sig.default_capture == AstCaptureConv.var_move
            ):
                eff_conv = ArgConvention.owned_var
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
        if (
            cd.is_valid()
            and dm.arenas.decls.get_entry(cd).kind == DeclKind.fn_decl
            and c_tid.is_valid()
            and Int(c_tid.raw) < Int(dm.arenas.types.count())
        ):
            var ct_lc = pre_align_param(c_tid, dm.arenas.types)
            if ct_lc.is_valid() and Int(ct_lc.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .fn_type(_, _, _, midx_lc) = dm.arenas.types.get(
                    ct_lc
                ).kind:
                    if Int(midx_lc) < len(dm.arenas.types._fn_metadata_pool):
                        var fm_lc = dm.arenas.types.fn_metadata(midx_lc)
                        if not fm_lc.capture_origins.is_empty():
                            var els_lc = dm.arenas.origins.snapshot_origin_set(
                                fm_lc.capture_origins
                            )
                            for e_lc in range(len(els_lc)):
                                cap_set_elems.append(els_lc[e_lc])
    for fi in range(len(free_vars)):
        var fsym = free_vars[fi][0]
        if fsym == 0 or fsym in seen_cap_syms:
            continue
        seen_cap_syms.add(fsym)
        var fd = cursor.local_sym_decls.find(fsym).or_else(DeclId.INVALID)
        var f_tid = TypeId.INVALID
        var f_oid = OriginId.INVALID
        if not fd.is_valid() and cursor.scope.is_valid():
            var lex_f = dm.arenas.scopes.lookup_lexical(cursor.scope, fsym)
            for lfi in range(len(lex_f)):
                var ld_f = lex_f[lfi]
                if (
                    dm.arenas.decls.is_valid_id(ld_f)
                    and dm.arenas.decls.get_entry(ld_f).kind == DeclKind.fn_decl
                ):
                    fd = ld_f
                    if ld_f in cursor.typed_info.closure_captures:
                        break
        if fd.is_valid():
            if case .some(lcv_r) = cursor.local_cvalues.find(fd):
                f_tid = lcv_r.type_id
                f_oid = lcv_r.origin
            elif dm.arenas.decls.get_entry(
                fd
            ).kind == DeclKind.fn_decl and dm.arenas.decls.has_signature(fd):
                f_tid = dm.arenas.decls.get_signature(fd).type_id
        if not f_tid.is_valid():
            if case .some(scv_r) = cursor.local_sym_cvalues.find(fsym):
                f_tid = scv_r.type_id
                f_oid = scv_r.origin
        var f_conv = ArgConvention.imm
        var f_ref_is_mut = False
        if sig.default_capture == AstCaptureConv.mut:
            f_conv = ArgConvention.mut
        elif sig.default_capture == AstCaptureConv.ref_cap:
            f_conv = ArgConvention.ref_arg
            f_ref_is_mut = not _outer_binding_is_immutable_lam(cursor, dm, fsym)
        elif (
            sig.default_capture == AstCaptureConv.var_copy
            or sig.default_capture == AstCaptureConv.var_move
        ):
            f_conv = ArgConvention.owned_var
        if not f_oid.is_valid() and fd.is_valid():
            var fm_f = (
                OriginMutability.mut() if f_conv == ArgConvention.mut
                or f_conv == ArgConvention.owned_var
                or f_ref_is_mut else OriginMutability.imm()
            )
            f_oid = dm.arenas.origins.intern_param_decl_ref(fd, fm_f)
        cap_infos.append(
            ClosureCaptureInfo(fd, fsym, f_conv, f_oid, f_tid, free_vars[fi][1])
        )
        if f_oid.is_valid() and f_conv != ArgConvention.owned_var:
            var om_f = (
                OriginMutability.mut() if f_conv == ArgConvention.mut
                or f_ref_is_mut else OriginMutability.imm()
            )
            cap_set_elems.append(OriginSetElem(om_f, f_oid))
        if (
            fd.is_valid()
            and dm.arenas.decls.get_entry(fd).kind == DeclKind.fn_decl
            and f_tid.is_valid()
            and Int(f_tid.raw) < Int(dm.arenas.types.count())
        ):
            var ct_lf = pre_align_param(f_tid, dm.arenas.types)
            if ct_lf.is_valid() and Int(ct_lf.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .fn_type(_, _, _, midx_lf) = dm.arenas.types.get(
                    ct_lf
                ).kind:
                    if Int(midx_lf) < len(dm.arenas.types._fn_metadata_pool):
                        var fm_lf = dm.arenas.types.fn_metadata(midx_lf)
                        if not fm_lf.capture_origins.is_empty():
                            var els_lf = dm.arenas.origins.snapshot_origin_set(
                                fm_lf.capture_origins
                            )
                            for e_lf in range(len(els_lf)):
                                cap_set_elems.append(els_lf[e_lf])
    if (
        not cursor.in_uvalue_probe
        and cursor.file_id.is_valid()
        and len(cap_infos) > 0
    ):
        var lam_key = p3_expr_key(cursor.file_id, expr)
        cursor.typed_info.lambda_captures[lam_key] = cap_infos^
        if cursor.enclosing_decl.is_valid():
            cursor.typed_info.lambda_enclosing_fn[
                lam_key
            ] = cursor.enclosing_decl
    var cap_origins_span = (
        dm.arenas.origins.intern_origin_set_elems(cap_set_elems) if len(
            cap_set_elems
        )
        > 0 else SliceSpan.EMPTY
    )

    var ret_tid = ann_ret if ann_ret.is_valid() else _materialize_cvalue(
        body_cv, solver, dm, diag, span
    ).type_id
    var is_thin = (num_captures == 0) and (
        not sig.has_capture_list or sig.is_thin
    )
    var lam_arg_decls = List[DeclId]()
    var lam_acc_res = dm.lower_and_validate_access_sets(
        diag,
        cursor.file_id,
        Int(cursor.ast_idx),
        cursor.scope,
        DeclId.INVALID,
        DeclId.INVALID,
        fn_param_specs,
        fn_arg_specs,
        lam_arg_decls,
        sig.access_specs,
        emit_diags=True,
    )
    if case .some(lcsp) = lam_acc_res[1]:
        cursor.typed_info.lambda_access_clause_spans[
            p3_expr_key(cursor.file_id, expr)
        ] = lcsp
    var meta = FnMetadata(
        eff_is_raising,
        eff_err_tid,
        False,
        False,
        False,
        lam_c_abi,
        is_thin,
        eff_is_async,
        0,
        cap_origins_span,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
        sig.nested_origin_access,
        lam_acc_res[0],
        False,
    )
    var meta_idx = dm.arenas.types.intern_fn_metadata(meta)
    var lam_pspan = (
        dm.arenas.types.intern_fn_param_slice(ImmSpan(fn_param_specs)) if len(
            fn_param_specs
        )
        > 0 else SliceSpan.EMPTY
    )
    var fn_tid = dm.arenas.types.intern(
        TypeKind.fn_type(
            lam_pspan,
            dm.arenas.types.intern_fn_param_slice(ImmSpan(fn_arg_specs)),
            ret_tid,
            meta_idx,
        )
    )
    if eff_is_async:
        solver.m4.async_side_table.mark_type_async(fn_tid, True)
    var lam_cv = CValue(
        fn_tid, OriginId.INVALID, ValueCategory.rvalue, is_thin, None
    )
    _record_expr(cursor, solver, expr, fn_tid)
    cursor.record_expr_cvalue(expr, lam_cv)
    var cv_idx = solver.m4.push_cvalue(lam_cv^)
    return AnyValuePayload.cvalue_idx(cv_idx)


def _subst_cand_slot_type_for_lambda(
    raw_t: TypeId,
    fd: DeclId,
    self_res_t: TypeId,
    resolved_params: List[ParamExprId],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    struct_decl_hint: DeclId = DeclId.INVALID,
    struct_pspan_hint: SliceSpan = SliceSpan.EMPTY,
) -> TypeId:
    """Substitutes struct & function parameters into a winning callee's
    callable slot type for finalizing a `UValue.unresolved_lambda`, unwrapping
    generic callable bounds (e.g. `[F: def(...)]` / `Some[def(...)]`) BEFORE
    substituting `resolved_params` and resolving `Self.T` inside the inner
    `fn_type`'s param/arg/return types."""
    if not raw_t.is_valid():
        return raw_t
    var sd = DeclId.INVALID
    var s_pspan = SliceSpan.EMPTY
    var eff_self = TypeId.INVALID
    if self_res_t.is_valid():
        eff_self = unwrap_struct_generator_type(dm, self_res_t)
        if case .some(st_p) = _extract_struct_type_and_params(
            dm.arenas.types, eff_self
        ):
            sd = st_p[0]
            s_pspan = st_p[1]
    if (
        not sd.is_valid() or s_pspan.is_empty()
    ) and dm.arenas.decls.is_valid_id(struct_decl_hint):
        sd = struct_decl_hint
        if not struct_pspan_hint.is_empty():
            s_pspan = struct_pspan_hint
    if not eff_self.is_valid() and dm.arenas.decls.is_valid_id(sd):
        eff_self = dm.arenas.types.intern(TypeKind.struct_type(sd, s_pspan))

    var out_t = raw_t
    var was_closure = False
    var rc = pre_align_param(out_t, dm.arenas.types)
    if rc.is_valid() and Int(rc.raw) < Int(dm.arenas.types.count()):
        if case .ref_type(ref_in, _, _) = dm.arenas.types.get(rc).kind:
            rc = pre_align_param(ref_in, dm.arenas.types)
            out_t = rc
    if rc.is_valid() and Int(rc.raw) < Int(dm.arenas.types.count()):
        if case .param_decl_type(pd) = dm.arenas.types.get(rc).kind:
            if dm.arenas.decls.is_valid_id(
                pd
            ) and dm.arenas.decls.has_signature(pd):
                var bt = dm.arenas.decls.get_signature(pd).type_id
                if bt.is_valid() and Int(bt.raw) < Int(dm.arenas.types.count()):
                    var btc = pre_align_param(bt, dm.arenas.types)
                    if case .meta_type(mi) = dm.arenas.types.get(btc).kind:
                        bt = mi
                if bt.is_valid() and _extract_callable_sig_from_expected(
                    bt, dm
                ):
                    out_t = bt
                    was_closure = True
        elif case .param_index_type(pdepth, pidx) = (
            dm.arenas.types.get(rc).kind
        ):
            if pdepth == 0 and dm.arenas.decls.is_valid_id(fd):
                var fp_span = dm.arenas.decls.get_param_specs(fd)
                if fp_span.is_empty() and dm.arenas.decls.has_signature(fd):
                    if case .some(f_up) = _unpack_fn_or_generator_sig(
                        dm.arenas.types,
                        dm.arenas.decls.get_signature(fd).type_id,
                    ):
                        fp_span = f_up[0]
                var fp_v = _snapshot_fn_params(dm.arenas.types, fp_span)
                if Int(pidx) < len(fp_v):
                    var bt = fp_v[Int(pidx)].type_id
                    if bt.is_valid() and Int(bt.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        var btc = pre_align_param(bt, dm.arenas.types)
                        if case .meta_type(mi) = dm.arenas.types.get(btc).kind:
                            bt = mi
                    if bt.is_valid() and _extract_callable_sig_from_expected(
                        bt, dm
                    ):
                        out_t = bt
                        was_closure = True
    var rc2 = pre_align_param(out_t, dm.arenas.types)
    if rc2.is_valid() and Int(rc2.raw) < Int(dm.arenas.types.count()):
        var rc2_is_direct_fn = False
        if case .fn_type(_, _, _, _) = dm.arenas.types.get(rc2).kind:
            rc2_is_direct_fn = True
        if not rc2_is_direct_fn:
            if case .some(ct_fn) = _unwrap_closure_trait_fn_type(dm, rc2):
                out_t = ct_fn
                was_closure = True

    out_t = _substitute_type_with_struct_and_fn(
        out_t,
        eff_self,
        sd,
        s_pspan,
        fd,
        resolved_params,
        dm,
        diag,
        span,
        fn_scope_resolved=len(resolved_params) > 0,
    )
    if eff_self.is_valid():
        out_t = subst_mojoc_base_type_params(out_t, eff_self, dm)

    if case .some(ft) = _unpack_fn_or_generator_sig(dm.arenas.types, out_t):
        var ps = _snapshot_fn_params(dm.arenas.types, ft[0])
        var as_ = _snapshot_fn_params(dm.arenas.types, ft[1])
        var rt = ft[2]
        var mi = ft[3]
        var empty_fn_p = List[ParamExprId]()
        var has_st = dm.arenas.decls.is_valid_id(sd) and not s_pspan.is_empty()
        for pi in range(len(ps)):
            var t = ps[pi].type_id
            if t.is_valid():
                if has_st:
                    t = _substitute_type_with_struct_and_fn(
                        t,
                        eff_self,
                        sd,
                        s_pspan,
                        fd,
                        empty_fn_p,
                        dm,
                        diag,
                        span,
                        fn_scope_resolved=False,
                    )
                if eff_self.is_valid():
                    t = subst_mojoc_base_type_params(t, eff_self, dm)
                t = resolve_type_projection_sema(t, solver, dm, diag, span)
                ps[pi].type_id = t
        for ai in range(len(as_)):
            var t = as_[ai].type_id
            if t.is_valid():
                if has_st:
                    t = _substitute_type_with_struct_and_fn(
                        t,
                        eff_self,
                        sd,
                        s_pspan,
                        fd,
                        empty_fn_p,
                        dm,
                        diag,
                        span,
                        fn_scope_resolved=False,
                    )
                if eff_self.is_valid():
                    t = subst_mojoc_base_type_params(t, eff_self, dm)
                t = resolve_type_projection_sema(t, solver, dm, diag, span)
                as_[ai].type_id = t
        if rt.is_valid():
            if has_st:
                rt = _substitute_type_with_struct_and_fn(
                    rt,
                    eff_self,
                    sd,
                    s_pspan,
                    fd,
                    empty_fn_p,
                    dm,
                    diag,
                    span,
                    fn_scope_resolved=False,
                )
            if eff_self.is_valid():
                rt = subst_mojoc_base_type_params(rt, eff_self, dm)
            rt = resolve_type_projection_sema(rt, solver, dm, diag, span)
        if dm.arenas.types.has_fn_metadata(mi):
            var fm = dm.arenas.types.fn_metadata(mi)
            if fm.error_type.is_valid():
                var et = fm.error_type
                if has_st:
                    et = _substitute_type_with_struct_and_fn(
                        et,
                        eff_self,
                        sd,
                        s_pspan,
                        fd,
                        empty_fn_p,
                        dm,
                        diag,
                        span,
                        fn_scope_resolved=False,
                    )
                if eff_self.is_valid():
                    et = subst_mojoc_base_type_params(et, eff_self, dm)
                et = resolve_type_projection_sema(et, solver, dm, diag, span)
                if et != fm.error_type:
                    mi = dm.arenas.types.intern_fn_metadata(
                        FnMetadata(
                            fm.is_raising,
                            et,
                            fm.is_comptime_only,
                            fm.is_static,
                            fm.is_implicit,
                            fm.is_c_abi,
                            fm.is_thin,
                            fm.is_async,
                            fm.num_implicit_origin_decls,
                            fm.capture_origins,
                            fm.defines_interior_origins,
                            fm.named_out_arg_idx,
                            fm.allow_legacy_any_origin_fields,
                            fm.arg_attrs_span,
                            fm.nested_origin_access,
                            fm.access_sets,
                            fm.effects_unresolved,
                        )
                    )
        var new_ps = (
            dm.arenas.types.intern_fn_param_slice(ImmSpan(ps)) if len(ps)
            > 0 else SliceSpan.EMPTY
        )
        var new_as = (
            dm.arenas.types.intern_fn_param_slice(ImmSpan(as_)) if len(as_)
            > 0 else SliceSpan.EMPTY
        )
        out_t = dm.arenas.types.intern(TypeKind.fn_type(new_ps, new_as, rt, mi))
    else:
        out_t = resolve_type_projection_sema(out_t, solver, dm, diag, span)

    if was_closure and out_t.is_valid():
        out_t = dm.arenas.types.intern(TypeKind.some_trait(out_t))
    return out_t


def _finalize_unresolved_lambda_uvalue(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    lam_expr: ExprId,
    info_idx: UInt32,
    expected: TypeId = TypeId.INVALID,
    allow_unguided_ret_for_generic: Bool = False,
) -> AnyValuePayload:
    """Materializes a `UValue.unresolved_lambda` against contextual `expected`
    (or unguided fallback when `expected` is invalid)."""
    var sig_idx = UInt32(0)
    var body_e = ExprId.INVALID
    if Int(info_idx) < len(solver.m4.unresolved_lambdas):
        sig_idx = solver.m4.unresolved_lambdas[Int(info_idx)].sig_idx
        body_e = solver.m4.unresolved_lambdas[Int(info_idx)].body_expr
    elif _has_ast(cursor, dm) and lam_expr.is_valid():
        var lu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(lam_expr)
        if lu.is_valid():
            if case .lambda_expr(si, be) = (
                dm.files.asts[Int(cursor.ast_idx)].get_expr(lu).kind
            ):
                sig_idx = si
                body_e = be
    return _synthesize_lambda_expr(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        lam_expr,
        sig_idx,
        body_e,
        expected,
        allow_unguided_ret_for_generic=allow_unguided_ret_for_generic,
    )


def _extract_assign_tuple_leaves(
    ast: FileAstArena, expr: ExprId, mut out: List[ExprId]
) -> Bool:
    var cur = ast.unwrap_parens(expr)
    if not cur.is_valid():
        return False
    if case .tuple_lit(espan) = ast.get_expr(cur).kind:
        var ev = ast.view_expr_ids(espan)
        for i in range(len(ev)):
            out.append(ev[i])
        return True
    return False


def _find_var_decl_in_scope(
    dm: DeclMaterializer,
    scope: ScopeId,
    sym: UInt32,
    file_id: FileId,
    stmt_id: StmtId,
) -> DeclId:
    var hits = dm.arenas.scopes.lookup_local(scope, sym)
    for i in range(len(hits)):
        var cand = hits[i]
        if (
            dm.arenas.decls.is_valid_id(cand)
            and dm.arenas.decls.get_entry(cand).kind == DeclKind.var_decl
        ):
            if case .some(aref) = dm.decl_ast_ref.find(cand):
                if aref[0] == file_id and aref[1] == stmt_id:
                    return cand
    if len(hits) > 0:
        for i in range(len(hits)):
            if (
                dm.arenas.decls.is_valid_id(hits[i])
                and dm.arenas.decls.get_entry(hits[i]).kind == DeclKind.var_decl
            ):
                return hits[i]
    return DeclId.INVALID


def _check_assign_target_lvalue(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    lhs_e: ExprId,
    span: FileSpan,
) -> Tuple[Bool, Optional[CValue], DiagId]:
    """Checks an assignment LHS expression is a mutable lvalue (no literals/rvalues/imm refs).
    """
    if not _has_ast(cursor, dm) or not lhs_e.is_valid():
        return (False, None, DiagId.INVALID)
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var lu = ast.unwrap_parens(lhs_e)
    if not lu.is_valid():
        return (False, None, DiagId.INVALID)
    var lkind = ast.get_expr(lu).kind
    match lkind:
        case .discard_lit():
            return (True, None, DiagId.INVALID)
        case .decl_ref(sym, _):
            if sym == StringInterner.SYM_WILDCARD:
                return (True, None, DiagId.INVALID)
        case (
            .int_lit(_, _, _)
            | .float_lit(_)
            | .bool_lit(_)
            | .none_lit()
            | .string_lit(_, _)
            | .tstring_lit(_, _)
            | .list_lit(_)
            | .dict_lit(_)
            | .set_init_lit(_)
            | .slice_lit(_, _, _)
            | .lambda_expr(_, _)
        ):
            var did = diag.emit(
                "E-MUTATE-IMMUTABLE",
                span,
                "cannot assign to non-lvalue expression",
            )
            _ = _poison_expr(
                cursor,
                solver,
                dm,
                lhs_e,
                ExprDest.unguided(ExprContext.value),
                did,
            )
            return (False, None, did)
        case _:
            pass

    var av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, lu)
    if case .error_val(d) = av:
        return (False, None, d)
    if case .uvalue(_) = av:
        var did = diag.emit(
            "E-MUTATE-IMMUTABLE",
            span,
            "cannot assign to non-lvalue expression",
        )
        _ = _poison_expr(
            cursor, solver, dm, lhs_e, ExprDest.unguided(ExprContext.value), did
        )
        return (False, None, did)
    var cv = hooks.coerce_to_dest(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        av,
        lu,
        ExprDest.unguided(ExprContext.value),
    )
    if dm.arenas.types.is_error_type(cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(cv.type_id).kind:
            ed = d
        return (False, None, ed)
    if not is_mutable_lvalue_cvalue(dm, cv):
        var has_imm_setattr = False
        if case .attr_ref(attr_base_e, _, _) = lkind:
            var ab_av = hooks.synthesize(
                cursor, cf_ctx, solver, dm, diag, attr_base_e
            )
            if case .cvalue_idx(ab_cvi) = ab_av:
                if Int(ab_cvi) < len(solver.m4.cvalues):
                    var ab_tid = solver.m4.cvalues[Int(ab_cvi)].type_id
                    var sa_sym = dm.arenas.interner.intern("__setattr__")
                    var sa_hits = _lookup_member_on_struct_or_trait(
                        ab_tid, sa_sym, solver, dm, diag, span
                    )
                    if len(sa_hits) > 0:
                        has_imm_setattr = True
        if has_imm_setattr:
            return (True, Optional[CValue](cv^), DiagId.INVALID)
        var imm_cap = _is_imm_capture_expr(cursor, dm, lu)
        var did: DiagId
        if imm_cap[0] and imm_cap[1] != 0:
            var cnm = String(dm.arenas.interner.resolve_ref(imm_cap[1]))
            did = diag.emit(
                "E-MUTATE-IMMUTABLE",
                span,
                "cannot mutate immutable capture '" + cnm + "'",
            )
        else:
            var mut_code = String("cannot-mutate-immutable") if (
                cv.is_comptime or cv.category == ValueCategory.pvalue
            ) else String("E-MUTATE-IMMUTABLE")
            did = diag.emit(
                mut_code,
                span,
                "expression must be mutable in assignment",
            )
        _ = _poison_expr(
            cursor, solver, dm, lhs_e, ExprDest.unguided(ExprContext.value), did
        )
        return (False, None, did)
    return (True, Optional[CValue](cv^), DiagId.INVALID)


def _check_subscript_assignment(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    lhs_sub: ExprId,
    base_e: ExprId,
    args_span: SliceSpan,
    rhs_e: ExprId,
    op: AstBinaryOp,
    assign_expr: ExprId,
    span: FileSpan,
) -> CValue:
    """Checks `xs[i] = v` (`__setitem__` or mutable `ref __getitem__`) and `xs[i] += v`.
    """
    _ = op
    var base_cv = hooks.check(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        base_e,
        ExprDest.unguided(ExprContext.value),
    )
    if dm.arenas.types.is_error_type(base_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(base_cv.type_id).kind:
            ed = d
        return _poison_expr(
            cursor,
            solver,
            dm,
            assign_expr,
            ExprDest.unguided(ExprContext.value),
            ed,
        )

    # Reject mutation of immutable views (`ImmSpan`, `ImmPointer`, `Span[T, ImmutAnyOrigin]`,
    # `Span[T, o: ImmOrigin]`) and comptime non-view containers (`comptime arr = [1, 2]`)
    # BEFORE `_resolve_subscript_expr` / `Span.__setitem__` (`r23_f4`, `r24_f3`).
    var base_is_view_type = False
    var base_is_imm_view_top = False
    var view_chk_tid = unwrap_struct_generator_type(
        dm,
        resolve_type_projection_sema(base_cv.type_id, solver, dm, diag, span),
    )
    var bct_top = pre_align_param(view_chk_tid, dm.arenas.types)
    if bct_top.is_valid() and Int(bct_top.raw) < Int(dm.arenas.types.count()):
        if case .ref_type(b_inner, _, _) = dm.arenas.types.get(bct_top).kind:
            bct_top = pre_align_param(
                unwrap_struct_generator_type(dm, b_inner), dm.arenas.types
            )
    if bct_top.is_valid() and Int(bct_top.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(bsd_top, bpsp_top) = dm.arenas.types.get(
            bct_top
        ).kind:
            var bsd_top_u = unwrap_import_decl_fast(dm, bsd_top)
            var b_top_k = dm.arenas.std_symbols.kind_of_decl(bsd_top_u)
            if StdSymbols.is_pointer_or_span_kind(b_top_k):
                base_is_view_type = True
            if (
                b_top_k == StdSymbolKind.imm_span
                or StdSymbols.is_imm_pointer_kind(b_top_k)
            ):
                base_is_imm_view_top = True
            elif (
                b_top_k == StdSymbolKind.span
                or b_top_k == StdSymbolKind.pointer
                or b_top_k == StdSymbolKind.unsafe_pointer
            ):
                var bpv_top = dm.arenas.types.param_slice_view(bpsp_top)
                var bp_pes = List[ParamExprId](capacity=len(bpv_top))
                for bpi_t in range(len(bpv_top)):
                    bp_pes.append(bpv_top[bpi_t])
                for bpi_t in range(len(bp_pes)):
                    if _is_explicit_imm_origin_pe(
                        bp_pes[bpi_t], solver, dm, diag, span
                    ):
                        base_is_imm_view_top = True
                        break
    if base_is_imm_view_top or (
        not base_is_view_type
        and (base_cv.category == ValueCategory.pvalue or base_cv.is_comptime)
    ):
        var mut_code_top = String(
            "E-MUTATE-IMMUTABLE"
        ) if base_is_imm_view_top else String("cannot-mutate-immutable")
        var did_imm_top = diag.emit(
            mut_code_top,
            span,
            "expression must be mutable in assignment",
        )
        return _poison_expr(
            cursor,
            solver,
            dm,
            assign_expr,
            ExprDest.unguided(ExprContext.value),
            did_imm_top,
        )

    # Prefer `__setitem__` when the base type defines a viable `__setitem__` overload
    # (e.g. `Dict.__setitem__`, `MutTileTensor.__setitem__`, custom containers with both
    # `__getitem__` and `__setitem__`), recording `ResolvedCallInfo` for Phase 5 exclusivity
    # and interior-origin invalidation; fall back to mutable `ref __getitem__` (e.g. `List`).
    var pre_set_sym = dm.arenas.interner.intern("__setitem__")
    var pre_set_hits = _lookup_member_on_struct_or_trait(
        base_cv.type_id, pre_set_sym, solver, dm, diag, span
    )
    if len(pre_set_hits) > 0:
        var pre_tok = solver.begin_trial(diag)
        var pre_av = dm.files.asts[Int(cursor.ast_idx)].view_call_args(
            args_span
        )
        var pre_pairs = List[Tuple[ExprId, UInt32]](capacity=len(pre_av))
        for ai in range(len(pre_av)):
            pre_pairs.append((pre_av[ai].value, pre_av[ai].keyword_sym))
        var pre_ops = List[CallOperand](capacity=len(pre_pairs) + 1)
        for ai in range(len(pre_pairs)):
            var arg_av = hooks.synthesize(
                cursor, cf_ctx, solver, dm, diag, pre_pairs[ai][0]
            )
            var ustyle = (
                ArgUnpackStyle.keyword if pre_pairs[ai][1]
                != 0 else ArgUnpackStyle.positional
            )
            pre_ops.append(
                CallOperand(pre_pairs[ai][0], arg_av, pre_pairs[ai][1], ustyle)
            )
        var pre_rhs_av = hooks.synthesize(
            cursor, cf_ctx, solver, dm, diag, rhs_e
        )
        pre_ops.append(
            CallOperand(rhs_e, pre_rhs_av, 0, ArgUnpackStyle.positional)
        )
        var pre_os = OverloadSet(
            cursor.scope,
            assign_expr,
            CallSyntax.method_call,
            pre_set_sym,
            base_cv.type_id,
            TypeId.INVALID,
            solver.m4.push_decls(ImmSpan(pre_set_hits)),
            False,
            DiagId.INVALID,
        )
        var pre_resolver = OverloadResolver()
        var pre_empty_p = List[CallOperand]()
        var pre_rec = Optional[CValue](base_cv.copy())
        var pre_res = pre_resolver.resolve_call(
            pre_os,
            ImmSpan(pre_empty_p),
            ImmSpan(pre_ops),
            solver,
            dm,
            diag,
            span,
            is_speculative=True,
            rec_cv=pre_rec,
        )
        var pre_matched = pre_res.success
        if not pre_matched and len(pre_ops) > 0:
            var pre_kw_sym: UInt32 = 0
            for shi in range(len(pre_set_hits)):
                var shd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, pre_set_hits[shi], span
                )
                if dm.arenas.decls.is_valid_id(shd):
                    if not dm.arenas.decls.has_signature(shd):
                        try:
                            _ = solver.materialize_decl_sig(dm, diag, shd, span)
                        except:
                            pass
                    if dm.arenas.decls.has_signature(shd):
                        var sh_sig = dm.arenas.decls.get_signature(shd).type_id
                        if case .some(sh_tup) = _unpack_fn_or_generator_sig(
                            dm.arenas.types,
                            pre_align_param(sh_sig, dm.arenas.types),
                        ):
                            var sh_args = _snapshot_fn_params(
                                dm.arenas.types, sh_tup[1]
                            )
                            var trail_kw: UInt32 = 0
                            for sai in range(len(sh_args)):
                                var spk = sh_args[sai].passing
                                if (
                                    spk == PassingKind.kw_only
                                    and sh_args[sai].name_sym != 0
                                ):
                                    trail_kw = sh_args[sai].name_sym
                                    break
                            if trail_kw != 0:
                                pre_kw_sym = trail_kw
                                break
            if pre_kw_sym != 0:
                var pre_kw_ops = pre_ops.copy()
                var last_i = len(pre_kw_ops) - 1
                pre_kw_ops[last_i].keyword_sym = pre_kw_sym
                pre_kw_ops[last_i].unpack_style = ArgUnpackStyle.keyword
                var pre_kres = pre_resolver.resolve_call(
                    pre_os,
                    ImmSpan(pre_empty_p),
                    ImmSpan(pre_kw_ops),
                    solver,
                    dm,
                    diag,
                    span,
                    is_speculative=True,
                    rec_cv=pre_rec,
                )
                if pre_kres.success:
                    pre_res = pre_kres.copy()
                    pre_matched = True
        if pre_matched:
            # Verify receiver mutability against selected `__setitem__`'s `self` convention (honoring R3)
            var sel_imm_self = False
            if dm.arenas.decls.is_valid_id(
                pre_res.selected_decl
            ) and dm.arenas.decls.has_signature(pre_res.selected_decl):
                var sel_st = pre_align_param(
                    dm.arenas.decls.get_signature(
                        pre_res.selected_decl
                    ).type_id,
                    dm.arenas.types,
                )
                if case .some(sel_tup) = _unpack_fn_or_generator_sig(
                    dm.arenas.types, sel_st
                ):
                    var sel_av = dm.arenas.types.fn_param_slice_view(sel_tup[1])
                    if (
                        len(sel_av) > 0
                        and sel_av[0].name_sym == StringInterner.SYM_SELF
                        and sel_av[0].convention == ArgConvention.imm
                    ):
                        sel_imm_self = True
            if not sel_imm_self and not is_mutable_lvalue_cvalue(dm, base_cv):
                solver.rollback_trial(pre_tok, diag)
                var imm_cap_pre = _is_imm_capture_expr(cursor, dm, base_e)
                var did_pre: DiagId
                if imm_cap_pre[0] and imm_cap_pre[1] != 0:
                    var cnm_pre = String(
                        dm.arenas.interner.resolve_ref(imm_cap_pre[1])
                    )
                    did_pre = diag.emit(
                        "E-MUTATE-IMMUTABLE",
                        span,
                        "cannot mutate immutable capture '" + cnm_pre + "'",
                    )
                else:
                    var pre_code = String("cannot-mutate-immutable") if (
                        not base_is_view_type
                        and (
                            base_cv.is_comptime
                            or base_cv.category == ValueCategory.pvalue
                        )
                    ) else String("E-MUTATE-IMMUTABLE")
                    did_pre = diag.emit(
                        pre_code,
                        span,
                        "expression must be mutable in assignment",
                    )
                return _poison_expr(
                    cursor,
                    solver,
                    dm,
                    assign_expr,
                    ExprDest.unguided(ExprContext.value),
                    did_pre,
                )
            solver.commit_trial(pre_tok, diag)
            var pre_none_cv = CValue(
                dm.arenas.types.none_type(),
                OriginId.INVALID,
                ValueCategory.rvalue,
                False,
                None,
            )
            var pre_ae = List[ExprId](capacity=len(pre_ops))
            for si in range(len(pre_ops)):
                pre_ae.append(pre_ops[si].expr)
            cursor.record_call_info(
                assign_expr,
                build_resolved_call_info(
                    pre_res.selected_decl,
                    TypeId.INVALID,
                    base_e,
                    pre_ae,
                    pre_none_cv,
                    dm,
                ),
            )
            return pre_none_cv^
        solver.rollback_trial(pre_tok, diag)

    # Check if base is Pointer/Span or `__getitem__` returning `ref[...]`
    var sub_res = _resolve_subscript_expr(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        lhs_sub,
        base_cv,
        args_span,
        for_write=True,
        assign_span=span,
    )
    if sub_res[0]:
        var sub_cv = sub_res[1].copy()
        if dm.arenas.types.is_error_type(sub_cv.type_id):
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(sub_cv.type_id).kind:
                ed = d
            return _poison_expr(
                cursor,
                solver,
                dm,
                assign_expr,
                ExprDest.unguided(ExprContext.value),
                ed,
            )
        cursor.record_expr_cvalue(lhs_sub, sub_cv)
        var sub_is_mut = is_mutable_lvalue_cvalue(dm, sub_cv)
        if sub_is_mut:
            var rhs_dest = ExprDest(
                ExprContext.assign_rhs,
                ExprDestKind.lvalue_target(lhs_sub, sub_cv.type_id),
                PatternDeclKind.none,
            )
            var rhs_cv = hooks.check(
                cursor, cf_ctx, solver, dm, diag, rhs_e, rhs_dest
            )
            if dm.arenas.types.is_error_type(rhs_cv.type_id):
                var ed = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(
                    rhs_cv.type_id
                ).kind:
                    ed = d
                return _poison_expr(
                    cursor,
                    solver,
                    dm,
                    assign_expr,
                    ExprDest.unguided(ExprContext.value),
                    ed,
                )
            return CValue(
                dm.arenas.types.none_type(),
                OriginId.INVALID,
                ValueCategory.rvalue,
                False,
                None,
            )
        var set_sym_chk = dm.arenas.interner.intern("__setitem__")
        var set_hits_chk = _lookup_member_on_struct_or_trait(
            base_cv.type_id, set_sym_chk, solver, dm, diag, span
        )
        if len(set_hits_chk) == 0:
            var imm_cap_s = _is_imm_capture_expr(cursor, dm, base_e)
            var did: DiagId
            if imm_cap_s[0] and imm_cap_s[1] != 0:
                var cnm_s = String(dm.arenas.interner.resolve_ref(imm_cap_s[1]))
                did = diag.emit(
                    "E-MUTATE-IMMUTABLE",
                    span,
                    "cannot mutate immutable capture '" + cnm_s + "'",
                )
            else:
                var sub_code = String("cannot-mutate-immutable") if (
                    not base_is_view_type
                    and (
                        base_cv.is_comptime
                        or base_cv.category == ValueCategory.pvalue
                    )
                ) else String("E-MUTATE-IMMUTABLE")
                did = diag.emit(
                    sub_code,
                    span,
                    "expression must be mutable in assignment",
                )
            return _poison_expr(
                cursor,
                solver,
                dm,
                assign_expr,
                ExprDest.unguided(ExprContext.value),
                did,
            )

    # Try `__setitem__` if `__getitem__` did not return a mutable ref
    var set_sym = dm.arenas.interner.intern("__setitem__")
    var set_hits = _lookup_member_on_struct_or_trait(
        base_cv.type_id, set_sym, solver, dm, diag, span
    )
    if len(set_hits) > 0:
        var any_imm_setitem = False
        for shi in range(len(set_hits)):
            var shd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, set_hits[shi], span
            )
            if dm.arenas.decls.is_valid_id(shd):
                if not dm.arenas.decls.has_signature(shd):
                    try:
                        _ = solver.materialize_decl_sig(dm, diag, shd, span)
                    except:
                        pass
                if dm.arenas.decls.has_signature(shd):
                    var sh_st = pre_align_param(
                        dm.arenas.decls.get_signature(shd).type_id,
                        dm.arenas.types,
                    )
                    if case .some(sh_tup) = _unpack_fn_or_generator_sig(
                        dm.arenas.types, sh_st
                    ):
                        var sh_av = dm.arenas.types.fn_param_slice_view(
                            sh_tup[1]
                        )
                        if (
                            len(sh_av) > 0
                            and sh_av[0].name_sym == StringInterner.SYM_SELF
                            and sh_av[0].convention == ArgConvention.imm
                        ):
                            any_imm_setitem = True
                            break
        var base_is_explicit_imm_view = False
        var bct_v = pre_align_param(base_cv.type_id, dm.arenas.types)
        if bct_v.is_valid() and Int(bct_v.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(bsd_v, bpsp_v) = dm.arenas.types.get(
                bct_v
            ).kind:
                var bsd_v_u = unwrap_import_decl_fast(dm, bsd_v)
                var b_v_k = dm.arenas.std_symbols.kind_of_decl(bsd_v_u)
                if (
                    b_v_k == StdSymbolKind.imm_span
                    or StdSymbols.is_imm_pointer_kind(b_v_k)
                ):
                    base_is_explicit_imm_view = True
                elif (
                    b_v_k == StdSymbolKind.span
                    or b_v_k == StdSymbolKind.pointer
                    or b_v_k == StdSymbolKind.unsafe_pointer
                ):
                    var bpv_v = dm.arenas.types.param_slice_view(bpsp_v)
                    for bpi_v in range(len(bpv_v)):
                        var bpe_v = bpv_v[bpi_v]
                        if not bpe_v.is_valid() or Int(bpe_v.raw) >= len(
                            dm.arenas.param_exprs.nodes
                        ):
                            continue
                        var bpn_v = dm.arenas.param_exprs.nodes[Int(bpe_v.raw)]
                        match bpn_v:
                            case .value(.bool_val(bv_v)):
                                if not bv_v:
                                    base_is_explicit_imm_view = True
                            case .value(.origin_val(ov_v)):
                                if (
                                    ov_v.is_valid()
                                    and Int(ov_v.raw)
                                    < Int(dm.arenas.origins.count())
                                    and dm.arenas.origins.mutability_of(ov_v)
                                    == OriginMutability.imm()
                                ):
                                    base_is_explicit_imm_view = True
                            case .param_decl_ref(opd_v, opt_v):
                                var ck_t = opt_v
                                if (
                                    not ck_t.is_valid()
                                    and dm.arenas.decls.is_valid_id(opd_v)
                                    and dm.arenas.decls.has_signature(opd_v)
                                ):
                                    ck_t = dm.arenas.decls.get_signature(
                                        opd_v
                                    ).type_id
                                var ck_c = pre_align_param(
                                    ck_t, dm.arenas.types
                                )
                                if ck_c.is_valid() and Int(ck_c.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    var ck_k = dm.arenas.types.get(ck_c).kind
                                    if case .origin_type(om_v) = ck_k:
                                        if om_v == OriginMutability.imm():
                                            base_is_explicit_imm_view = True
                                    elif case .struct_type(osd_v_r, _) = ck_k:
                                        var osd_v = unwrap_import_decl_fast(
                                            dm, osd_v_r
                                        )
                                        if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                            osd_v,
                                            dm.arenas.decls,
                                            dm.arenas.interner,
                                            StdSymbolKind.imm_origin,
                                        ):
                                            base_is_explicit_imm_view = True
                            case _:
                                pass
        if base_is_explicit_imm_view or (
            not any_imm_setitem and not is_mutable_lvalue_cvalue(dm, base_cv)
        ):
            var did: DiagId
            var imm_cap_set: Tuple[Bool, UInt32] = (False, UInt32(0))
            if not base_is_explicit_imm_view:
                imm_cap_set = _is_imm_capture_expr(cursor, dm, base_e)
            if imm_cap_set[0] and imm_cap_set[1] != 0:
                var cnm_set = String(
                    dm.arenas.interner.resolve_ref(imm_cap_set[1])
                )
                did = diag.emit(
                    "E-MUTATE-IMMUTABLE",
                    span,
                    "cannot mutate immutable capture '" + cnm_set + "'",
                )
            else:
                var set_code = String("cannot-mutate-immutable") if (
                    not base_is_explicit_imm_view
                    and not base_is_view_type
                    and (
                        base_cv.is_comptime
                        or base_cv.category == ValueCategory.pvalue
                    )
                ) else String("E-MUTATE-IMMUTABLE")
                did = diag.emit(
                    set_code,
                    span,
                    "expression must be mutable in assignment",
                )
            return _poison_expr(
                cursor,
                solver,
                dm,
                assign_expr,
                ExprDest.unguided(ExprContext.value),
                did,
            )
        ref ast1 = dm.files.asts[Int(cursor.ast_idx)]
        var av = ast1.view_call_args(args_span)
        var arg_pairs = List[Tuple[ExprId, UInt32]](capacity=len(av))
        for ai in range(len(av)):
            arg_pairs.append((av[ai].value, av[ai].keyword_sym))
        var ops = List[CallOperand](capacity=len(arg_pairs) + 1)
        for ai in range(len(arg_pairs)):
            var arg_av = hooks.synthesize(
                cursor, cf_ctx, solver, dm, diag, arg_pairs[ai][0]
            )
            var ustyle = (
                ArgUnpackStyle.keyword if arg_pairs[ai][1]
                != 0 else ArgUnpackStyle.positional
            )
            ops.append(
                CallOperand(arg_pairs[ai][0], arg_av, arg_pairs[ai][1], ustyle)
            )
        var rhs_av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, rhs_e)
        ops.append(CallOperand(rhs_e, rhs_av, 0, ArgUnpackStyle.positional))
        var os = OverloadSet(
            cursor.scope,
            assign_expr,
            CallSyntax.subscript_call,
            set_sym,
            base_cv.type_id,
            TypeId.INVALID,
            solver.m4.push_decls(ImmSpan(set_hits)),
            False,
            DiagId.INVALID,
        )
        var resolver = OverloadResolver()
        var empty_p = List[CallOperand]()
        var stok = solver.begin_trial(diag)
        var set_rec = Optional[CValue](base_cv.copy())
        var res = resolver.resolve_call(
            os,
            ImmSpan(empty_p),
            ImmSpan(ops),
            solver,
            dm,
            diag,
            span,
            is_speculative=True,
            rec_cv=set_rec,
        )
        if res.success:
            solver.commit_trial(stok, diag)
        else:
            solver.rollback_trial(stok, diag)
            var kw_val_sym: UInt32 = 0
            for shi in range(len(set_hits)):
                var shd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, set_hits[shi], span
                )
                if dm.arenas.decls.is_valid_id(shd):
                    if not dm.arenas.decls.has_signature(shd):
                        try:
                            _ = solver.materialize_decl_sig(dm, diag, shd, span)
                        except:
                            pass
                    if dm.arenas.decls.has_signature(shd):
                        var sh_sig = dm.arenas.decls.get_signature(shd).type_id
                        if case .some(sh_tup) = _unpack_fn_or_generator_sig(
                            dm.arenas.types,
                            pre_align_param(sh_sig, dm.arenas.types),
                        ):
                            var sh_args = _snapshot_fn_params(
                                dm.arenas.types, sh_tup[1]
                            )
                            var trail_kw: UInt32 = 0
                            for sai in range(len(sh_args)):
                                var spk = sh_args[sai].passing
                                if (
                                    spk == PassingKind.kw_only
                                    and sh_args[sai].name_sym != 0
                                ):
                                    trail_kw = sh_args[sai].name_sym
                                    break
                            if trail_kw != 0:
                                kw_val_sym = trail_kw
                                break
            var kw_resolved = False
            var kw_ops_saved = List[CallOperand]()
            if kw_val_sym != 0 and len(ops) > 0:
                var kw_ops = ops.copy()
                var last_i = len(kw_ops) - 1
                kw_ops[last_i].keyword_sym = kw_val_sym
                kw_ops[last_i].unpack_style = ArgUnpackStyle.keyword
                kw_ops_saved = kw_ops.copy()
                var ktok = solver.begin_trial(diag)
                var kres = resolver.resolve_call(
                    os,
                    ImmSpan(empty_p),
                    ImmSpan(kw_ops),
                    solver,
                    dm,
                    diag,
                    span,
                    is_speculative=True,
                    rec_cv=set_rec,
                )
                if kres.success:
                    solver.commit_trial(ktok, diag)
                    res = kres.copy()
                    kw_resolved = True
                else:
                    solver.rollback_trial(ktok, diag)
            if not kw_resolved:
                var use_kw_for_diag = False
                if len(kw_ops_saved) > 0:
                    var _sp_kw = diag.begin_spec_scope()
                    var probe_os = os.copy()
                    var pktok = solver.begin_trial(diag)
                    _ = resolver.resolve_call(
                        probe_os,
                        ImmSpan(empty_p),
                        ImmSpan(kw_ops_saved),
                        solver,
                        dm,
                        diag,
                        span,
                        is_speculative=False,
                        rec_cv=set_rec,
                    )
                    var dki = Int(_sp_kw)
                    while dki < len(diag.spec_records):
                        if (
                            not diag.is_record_discarded(
                                diag.spec_records[dki].id
                            )
                            and diag.spec_records[dki].severity
                            == DiagnosticSeverity.error
                        ):
                            var kc = diag.spec_records[dki].code
                            if (
                                kc == "where-violated"
                                or kc == "unsatisfied-where"
                                or kc == "where-inconclusive"
                                or kc == "type-mismatch"
                                or kc == "trait-not-implemented"
                            ):
                                use_kw_for_diag = True
                                break
                        dki += 1
                    solver.rollback_trial(pktok, diag)
                    diag.end_spec_scope_rollback(_sp_kw)
                res = resolver.resolve_call(
                    os,
                    ImmSpan(empty_p),
                    ImmSpan(kw_ops_saved) if use_kw_for_diag else ImmSpan(ops),
                    solver,
                    dm,
                    diag,
                    span,
                    is_speculative=False,
                    rec_cv=set_rec,
                )
        if not res.success:
            return _poison_expr(
                cursor,
                solver,
                dm,
                assign_expr,
                ExprDest.unguided(ExprContext.value),
                res.primary_diag,
            )
        var set_none_cv = CValue(
            dm.arenas.types.none_type(),
            OriginId.INVALID,
            ValueCategory.rvalue,
            False,
            None,
        )
        var set_ae = List[ExprId](capacity=len(ops))
        for si in range(len(ops)):
            set_ae.append(ops[si].expr)
        cursor.record_call_info(
            assign_expr,
            build_resolved_call_info(
                res.selected_decl,
                TypeId.INVALID,
                base_e,
                set_ae,
                set_none_cv,
                dm,
            ),
        )
        return set_none_cv^

    if _is_concrete_op_struct_target(base_cv.type_id, dm):
        var did_ns = diag.emit(
            "not-subscriptable",
            span,
            String(
                "'",
                _diag_type_name(dm, base_cv.type_id),
                "' is not subscriptable",
            ),
        )
        return _poison_expr(
            cursor,
            solver,
            dm,
            assign_expr,
            ExprDest.unguided(ExprContext.value),
            did_ns,
        )

    var rhs_cv = hooks.check(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        rhs_e,
        ExprDest.unguided(ExprContext.assign_rhs),
    )
    _ = rhs_cv
    return CValue(
        dm.arenas.types.none_type(),
        OriginId.INVALID,
        ValueCategory.rvalue,
        False,
        None,
    )


def _check_nested_tuple_lhs_lvalues(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    pat_e: ExprId,
    mut leaf_types: Dict[ExprId, TypeId],
    span: FileSpan,
    depth: Int = 0,
) -> Tuple[Bool, TypeId, DiagId]:
    if not pat_e.is_valid():
        return (True, TypeId.INVALID, DiagId.INVALID)
    if depth > 16:
        var did = diag.emit(
            "depth-limit-exceeded",
            span,
            "nested tuple assignment target exceeds maximum recursion depth",
        )
        return (False, TypeId.INVALID, did)
    var pu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(pat_e)
    if not pu.is_valid():
        return (True, TypeId.INVALID, DiagId.INVALID)
    if case .unary_op(uop, _) = (
        dm.files.asts[Int(cursor.ast_idx)].get_expr(pu).kind
    ):
        if uop == AstUnaryOp.var_pat or uop == AstUnaryOp.ref_pat:
            # New `var x` / `ref x` binding inside tuple destructuring `(ref a, var b) = rhs`
            return (True, TypeId.INVALID, DiagId.INVALID)
    if case .tuple_lit(espan) = (
        dm.files.asts[Int(cursor.ast_idx)].get_expr(pu).kind
    ):
        var ev = dm.files.asts[Int(cursor.ast_idx)].view_expr_ids(espan)
        var elems = List[ExprId](capacity=len(ev))
        for i in range(len(ev)):
            elems.append(ev[i])
        var child_types = List[TypeId](capacity=len(elems))
        var all_known = len(elems) > 0
        for i in range(len(elems)):
            var cr = _check_nested_tuple_lhs_lvalues(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                elems[i],
                leaf_types,
                span,
                depth + 1,
            )
            if not cr[0]:
                return (False, TypeId.INVALID, cr[2])
            if cr[1].is_valid():
                child_types.append(cr[1])
            else:
                child_types.append(TypeId.INVALID)
                all_known = False
        var tup_tid = _build_tuple_type_or_struct(
            child_types, TypeId.INVALID, solver, dm, diag, span
        ) if all_known else TypeId.INVALID
        return (True, tup_tid, DiagId.INVALID)
    var chk = _check_assign_target_lvalue(
        hooks, cursor, cf_ctx, solver, dm, diag, pat_e, span
    )
    if not chk[0]:
        return (False, TypeId.INVALID, chk[2])
    if case .some(lcv) = chk[1]:
        leaf_types[pu] = lcv.type_id
        return (True, lcv.type_id, DiagId.INVALID)
    return (True, TypeId.INVALID, DiagId.INVALID)


def _shapes_match_nested_tuple_lit(
    ast: FileAstArena, lhs_e: ExprId, rhs_e: ExprId, depth: Int = 0
) -> Bool:
    if depth > 16 or not lhs_e.is_valid() or not rhs_e.is_valid():
        return False
    var lu = ast.unwrap_parens(lhs_e)
    var ru = ast.unwrap_parens(rhs_e)
    if not lu.is_valid() or not ru.is_valid():
        return False
    if case .tuple_lit(l_sp) = ast.get_expr(lu).kind:
        if case .tuple_lit(r_sp) = ast.get_expr(ru).kind:
            var lev = ast.view_expr_ids(l_sp)
            var rev = ast.view_expr_ids(r_sp)
            if len(lev) != len(rev):
                return False
            for i in range(len(lev)):
                var ci_u = ast.unwrap_parens(lev[i])
                if ci_u.is_valid():
                    if case .tuple_lit(_) = ast.get_expr(ci_u).kind:
                        if not _shapes_match_nested_tuple_lit(
                            ast, lev[i], rev[i], depth + 1
                        ):
                            return False
            return True
        return False
    return True


def _assign_nested_tuple_rhs(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    lhs_e: ExprId,
    rhs_tid: TypeId,
    leaf_types: Dict[ExprId, TypeId],
    rhs_e: ExprId,
    assign_expr: ExprId,
    span: FileSpan,
    depth: Int = 0,
) -> Optional[CValue]:
    if depth > 16 or not lhs_e.is_valid():
        return None
    var lu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(lhs_e)
    if not lu.is_valid():
        return None
    if case .unary_op(uop, inner_p) = (
        dm.files.asts[Int(cursor.ast_idx)].get_expr(lu).kind
    ):
        if uop == AstUnaryOp.var_pat or uop == AstUnaryOp.ref_pat:
            var is_ref_p = uop == AstUnaryOp.ref_pat
            var in_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(inner_p)
            if in_u.is_valid():
                if case .decl_ref(sym_p, _) = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(in_u).kind
                ):
                    var sym_val = sym_p
                    if sym_val != 0 and sym_val != StringInterner.SYM_WILDCARD:
                        var vd_p = _find_var_decl_in_scope(
                            dm,
                            cursor.scope,
                            sym_val,
                            cursor.file_id,
                            StmtId.INVALID,
                        )
                        var vmut_p = OriginMutability.imm() if is_ref_p else (
                            OriginMutability.mut()
                        )
                        var vcat_p = ValueCategory.bvalue if is_ref_p else (
                            ValueCategory.lvalue
                        )
                        if dm.arenas.decls.is_valid_id(vd_p):
                            _update_decl_resolved_type(
                                dm, solver, vd_p, rhs_tid
                            )
                            var oid_p = dm.arenas.origins.intern_param_decl_ref(
                                vd_p, vmut_p
                            )
                            var bcv = CValue(
                                rhs_tid, oid_p, vcat_p, False, None
                            )
                            cursor.local_cvalues[vd_p] = bcv.copy()
                            cursor.record_local_binding(
                                cursor.enclosing_decl,
                                FnLocalBindingInfo(
                                    vd_p,
                                    sym_val,
                                    rhs_tid,
                                    oid_p,
                                    ArgConvention.ref_arg if is_ref_p else (
                                        ArgConvention.owned_var
                                    ),
                                    False,
                                    False,
                                    is_ref_p,
                                    is_ref_p,
                                    span,
                                ),
                            )
                            cursor.record_expr_ref_decl(in_u, vd_p)
                            cursor.record_expr_cvalue(in_u, bcv)
                            cursor.record_expr_cvalue(lu, bcv)
                            cursor.local_sym_decls[sym_val] = vd_p
                            cursor.local_sym_cvalues[sym_val] = bcv^
                        else:
                            var bcv = CValue(
                                rhs_tid,
                                OriginId.INVALID,
                                vcat_p,
                                False,
                                None,
                            )
                            cursor.record_expr_cvalue(in_u, bcv)
                            cursor.record_expr_cvalue(lu, bcv)
                            cursor.local_sym_cvalues[sym_val] = bcv^
            return None
    if case .tuple_lit(espan) = (
        dm.files.asts[Int(cursor.ast_idx)].get_expr(lu).kind
    ):
        var ev = dm.files.asts[Int(cursor.ast_idx)].view_expr_ids(espan)
        var lhs_elems = List[ExprId](capacity=len(ev))
        for i in range(len(ev)):
            lhs_elems.append(ev[i])
        if is_parametric_tuple_type(dm, rhs_tid):
            var did = diag.emit(
                "tuple-unpack-mismatch",
                span,
                String(
                    "cannot unpack value of parametric tuple type '",
                    _diag_type_name(dm, rhs_tid),
                    "' into ",
                    String(len(lhs_elems)),
                    " values",
                ),
            )
            return _poison_expr(
                cursor,
                solver,
                dm,
                assign_expr,
                ExprDest.unguided(ExprContext.value),
                did,
            )
        var rhs_elems_opt = is_tuple_struct_type(dm, rhs_tid)
        if not rhs_elems_opt:
            var did = diag.emit(
                "tuple-unpack-mismatch",
                span,
                String(
                    "cannot unpack non-tuple value of type '",
                    _diag_type_name(dm, rhs_tid),
                    "'",
                ),
            )
            return _poison_expr(
                cursor,
                solver,
                dm,
                assign_expr,
                ExprDest.unguided(ExprContext.value),
                did,
            )
        var rhs_elem_types = rhs_elems_opt.take()
        if len(rhs_elem_types) != len(lhs_elems):
            var did = diag.emit(
                "tuple-unpack-mismatch",
                span,
                String(
                    "cannot unpack tuple of size ",
                    String(len(rhs_elem_types)),
                    " into ",
                    String(len(lhs_elems)),
                    " values",
                ),
            )
            return _poison_expr(
                cursor,
                solver,
                dm,
                assign_expr,
                ExprDest.unguided(ExprContext.value),
                did,
            )
        # `#7767` (`DLValues.cpp:295`): if ANY destination in the tuple is a
        # `ref` binding (`(ref first, var second) = make_pair()`), the temporary
        # tuple storage must stay alive, so every owned/`var` element requires
        # `ImplicitlyCopyable`!
        var has_ref_dest = False
        var elem_is_owned = List[Bool](capacity=len(lhs_elems))
        for i in range(len(lhs_elems)):
            var eu_i = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                lhs_elems[i]
            )
            var is_r = False
            var is_o = False
            if eu_i.is_valid():
                match dm.files.asts[Int(cursor.ast_idx)].get_expr(eu_i).kind:
                    case .unary_op(uop_i, _):
                        if uop_i == AstUnaryOp.ref_pat:
                            is_r = True
                        elif uop_i == AstUnaryOp.var_pat:
                            is_o = True
                    case .discard_lit():
                        pass
                    case .decl_ref(dsym_i, _):
                        if (
                            dsym_i != 0
                            and dsym_i != StringInterner.SYM_WILDCARD
                        ):
                            is_o = True
                    case _:
                        is_o = True
            if is_r:
                has_ref_dest = True
            elem_is_owned.append(is_o)
        var nc_diag_id = DiagId.INVALID
        if has_ref_dest:
            for i in range(len(lhs_elems)):
                if elem_is_owned[i]:
                    var etid = rhs_elem_types[i]
                    if etid.is_valid() and not is_symbolic_or_deferred_type(
                        dm, etid
                    ):
                        var ic_sp = (
                            dm.files.asts[Int(cursor.ast_idx)]
                            .get_expr(lhs_elems[i])
                            .span
                        )
                        if not ic_sp.file.is_valid():
                            ic_sp = span
                        if (
                            _check_implicitly_copyable_type(
                                etid, solver, dm, diag, ic_sp
                            )
                            == TriBool.no
                        ):
                            nc_diag_id = diag.emit(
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
        for i in range(len(lhs_elems)):
            if case .some(err_cv) = _assign_nested_tuple_rhs(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                lhs_elems[i],
                rhs_elem_types[i],
                leaf_types,
                rhs_e,
                assign_expr,
                span,
                depth + 1,
            ):
                return err_cv.copy()
        if nc_diag_id.is_valid():
            return _poison_expr(
                cursor,
                solver,
                dm,
                assign_expr,
                ExprDest.unguided(ExprContext.value),
                nc_diag_id,
            )
        return None
    if case .some(ltid) = leaf_types.find(lu):
        if ltid.is_valid():
            var dummy_cv = CValue(
                rhs_tid,
                OriginId.INVALID,
                ValueCategory.rvalue,
                False,
                None,
            )
            var cvi = solver.m4.push_cvalue(dummy_cv^)
            var elem_dest = ExprDest(
                ExprContext.assign_rhs,
                ExprDestKind.lvalue_target(lhs_e, ltid),
                PatternDeclKind.none,
            )
            var coerced = hooks.coerce_to_dest(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                AnyValuePayload.cvalue_idx(cvi),
                rhs_e,
                elem_dest,
            )
            if dm.arenas.types.is_error_type(coerced.type_id):
                return coerced^
    return None


def _check_tuple_destructure_assign(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    lhs_e: ExprId,
    rhs_e: ExprId,
    assign_expr: ExprId,
    span: FileSpan,
) -> CValue:
    """Exact recursive tuple destructuring for `(a[0], b[0]) = rhs` and
    `(a, (b, c)) = rhs` (`05` §4.3, `T2-E4`, `P1-2`)."""
    var leaf_types = Dict[ExprId, TypeId]()
    var lhs_chk = _check_nested_tuple_lhs_lvalues(
        hooks, cursor, cf_ctx, solver, dm, diag, lhs_e, leaf_types, span
    )
    if not lhs_chk[0]:
        return _poison_expr(
            cursor,
            solver,
            dm,
            assign_expr,
            ExprDest.unguided(ExprContext.value),
            lhs_chk[2],
        )

    # Only guide RHS with nested `Tuple[...]` when RHS is a tuple literal of matching shape;
    # otherwise check unguided so tuple arity mismatch emits `tuple-unpack-mismatch` (`05` §4.3).
    var guide_rhs_tuple = _shapes_match_nested_tuple_lit(
        dm.files.asts[Int(cursor.ast_idx)], lhs_e, rhs_e
    )
    var exp_rhs_tid = lhs_chk[1] if guide_rhs_tuple else TypeId.INVALID
    var rhs_cv = hooks.check(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        rhs_e,
        ExprDest.for_type(
            ExprContext.assign_rhs,
            exp_rhs_tid,
            exp_rhs_tid.is_valid()
            and dm.arenas.types.is_error_type(exp_rhs_tid),
        ) if exp_rhs_tid.is_valid() else ExprDest.unguided(
            ExprContext.assign_rhs
        ),
    )
    if dm.arenas.types.is_error_type(rhs_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(rhs_cv.type_id).kind:
            ed = d
        return _poison_expr(
            cursor,
            solver,
            dm,
            assign_expr,
            ExprDest.unguided(ExprContext.value),
            ed,
        )

    if case .some(err_cv) = _assign_nested_tuple_rhs(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        lhs_e,
        rhs_cv.type_id,
        leaf_types,
        rhs_e,
        assign_expr,
        span,
    ):
        return err_cv.copy()

    return CValue(
        dm.arenas.types.none_type(),
        OriginId.INVALID,
        ValueCategory.rvalue,
        False,
        None,
    )


def check_assignment_impl(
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
) -> CValue:
    var span = _expr_span(cursor, dm, expr)
    if cursor.file_id.is_valid():
        cursor.handled_assign_exprs.add(_p3_key(cursor.file_id, expr))
    if not _has_ast(cursor, dm):
        return CValue(
            dm.arenas.types.none_type(),
            OriginId.INVALID,
            ValueCategory.rvalue,
            False,
            None,
        )
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var lu = ast.unwrap_parens(lhs_e)
    if lu.is_valid():
        if case .tuple_lit(_) = ast.get_expr(lu).kind:
            if op == AstBinaryOp.assign:
                return _check_tuple_destructure_assign(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    lu,
                    rhs_e,
                    expr,
                    span,
                )
        elif case .subscript(base_e, args_span) = ast.get_expr(lu).kind:
            if op == AstBinaryOp.assign:
                return _check_subscript_assignment(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    lu,
                    base_e,
                    args_span,
                    rhs_e,
                    op,
                    expr,
                    span,
                )
            else:
                # Augmented subscript assignment (`x[i] += v`): if `x` has
                # `__setitem__` and is a mutable lvalue (e.g. `SIMD`), check
                # mutability on `x` rather than failing on rvalue `__getitem__`.
                var sub_b_av = hooks.synthesize(
                    cursor, cf_ctx, solver, dm, diag, base_e
                )
                if case .cvalue_idx(sb_cvi) = sub_b_av:
                    if Int(sb_cvi) < len(solver.m4.cvalues):
                        var sb_cv = solver.m4.cvalues[Int(sb_cvi)].copy()
                        var set_sym_a = dm.arenas.interner.intern("__setitem__")
                        var set_hits_a = _lookup_member_on_struct_or_trait(
                            sb_cv.type_id, set_sym_a, solver, dm, diag, span
                        )
                        if len(set_hits_a) > 0 and is_mutable_lvalue_cvalue(
                            dm, sb_cv
                        ):
                            _ = hooks.check(
                                cursor,
                                cf_ctx,
                                solver,
                                dm,
                                diag,
                                lu,
                                ExprDest.unguided(
                                    ExprContext.operator_operand_value
                                ),
                            )
                            _ = hooks.check(
                                cursor,
                                cf_ctx,
                                solver,
                                dm,
                                diag,
                                rhs_e,
                                ExprDest.unguided(
                                    ExprContext.operator_operand_value
                                ),
                            )
                            var none_t_a = dm.arenas.types.none_type()
                            _record_expr(cursor, solver, expr, none_t_a)
                            return CValue(
                                none_t_a,
                                OriginId.INVALID,
                                ValueCategory.rvalue,
                                False,
                                None,
                            )

    var lhs_chk = _check_assign_target_lvalue(
        hooks, cursor, cf_ctx, solver, dm, diag, lhs_e, span
    )
    if not lhs_chk[0]:
        return _poison_expr(
            cursor,
            solver,
            dm,
            expr,
            ExprDest.unguided(ExprContext.value),
            lhs_chk[2],
        )

    if case .some(lcv) = lhs_chk[1]:
        if op == AstBinaryOp.assign:
            var rhs_dest = ExprDest(
                ExprContext.assign_rhs,
                ExprDestKind.lvalue_target(lhs_e, lcv.type_id),
                PatternDeclKind.none,
            )
            var rcv = hooks.check(
                cursor, cf_ctx, solver, dm, diag, rhs_e, rhs_dest
            )
            if dm.arenas.types.is_error_type(rcv.type_id):
                var ed = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(rcv.type_id).kind:
                    ed = d
                return _poison_expr(
                    cursor,
                    solver,
                    dm,
                    expr,
                    ExprDest.unguided(ExprContext.value),
                    ed,
                )
        else:
            # Augmented assign (+=, -=, *=, /=, //=, %=, &=, |=, ^=, <<=, >>=, @=, **=):
            # check RHS in operator_operand_value and resolve `__i*__` dunder against LHS & RHS.
            var rcv = hooks.check(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                rhs_e,
                ExprDest.unguided(ExprContext.operator_operand_value),
            )
            if dm.arenas.types.is_error_type(rcv.type_id):
                var ed = DiagId.INVALID
                if case .error_type(d) = dm.arenas.types.get(rcv.type_id).kind:
                    ed = d
                return _poison_expr(
                    cursor,
                    solver,
                    dm,
                    expr,
                    ExprDest.unguided(ExprContext.value),
                    ed,
                )
            var aug_mname = String("")
            match op:
                case .aug_add:
                    aug_mname = "__iadd__"
                case .aug_sub:
                    aug_mname = "__isub__"
                case .aug_mul:
                    aug_mname = "__imul__"
                case .aug_true_div:
                    aug_mname = "__itruediv__"
                case .aug_floor_div:
                    aug_mname = "__ifloordiv__"
                case .aug_mod:
                    aug_mname = "__imod__"
                case .aug_bit_and:
                    aug_mname = "__iand__"
                case .aug_bit_or:
                    aug_mname = "__ior__"
                case .aug_bit_xor:
                    aug_mname = "__ixor__"
                case .aug_lshift:
                    aug_mname = "__ilshift__"
                case .aug_rshift:
                    aug_mname = "__irshift__"
                case .aug_matmul:
                    aug_mname = "__imatmul__"
                case .aug_pow:
                    aug_mname = "__ipow__"
                case _:
                    pass
            if aug_mname != "":
                var l_norm = lcv.copy()
                l_norm.type_id = resolve_type_projection_sema(
                    lcv.type_id, solver, dm, diag, span
                )
                l_norm.category = ValueCategory.lvalue
                var r_norm = rcv.copy()
                r_norm.type_id = resolve_type_projection_sema(
                    rcv.type_id, solver, dm, diag, span
                )
                var r_mat = _materialize_cvalue(r_norm, solver, dm, diag, span)
                r_mat.type_id = resolve_type_projection_sema(
                    r_mat.type_id, solver, dm, diag, span
                )
                if _is_concrete_op_target(
                    l_norm.type_id, dm
                ) and _is_concrete_op_target(r_mat.type_id, dm):
                    var asym = dm.arenas.interner.intern(aug_mname)
                    var a_cands = _lookup_type_methods_in_scope(
                        l_norm.type_id,
                        asym,
                        cursor.scope,
                        solver,
                        dm,
                        diag,
                        span,
                    )
                    if len(a_cands) == 0:
                        var did_a = diag.emit(
                            "undefined-member",
                            span,
                            String(
                                "'",
                                _diag_type_name(dm, l_norm.type_id),
                                "' does not implement the '",
                                aug_mname,
                                "' method",
                            ),
                        )
                        return _poison_expr(
                            cursor,
                            solver,
                            dm,
                            expr,
                            ExprDest.unguided(ExprContext.value),
                            did_a,
                        )
                    var a_os = OverloadSet(
                        cursor.scope,
                        expr,
                        CallSyntax.method_call,
                        asym,
                        l_norm.type_id,
                        TypeId.INVALID,
                        solver.m4.push_decls(ImmSpan(a_cands)),
                        False,
                        DiagId.INVALID,
                    )
                    var a_resolver = OverloadResolver()
                    var empty_ap = List[CallOperand]()
                    var r_cvi = solver.m4.push_cvalue(r_norm.copy())
                    var a_ops: List[CallOperand] = [
                        CallOperand(
                            rhs_e,
                            AnyValuePayload.cvalue_idx(r_cvi),
                            0,
                            ArgUnpackStyle.positional,
                        )
                    ]
                    var aug_ok = False
                    var a_res_where_msg = String("")
                    var _sp_a1 = diag.begin_spec_scope()
                    var tok_a1 = solver.begin_trial(diag)
                    var aug_rec = Optional[CValue](l_norm.copy())
                    var a_res = a_resolver.resolve_call(
                        a_os,
                        ImmSpan(empty_ap),
                        ImmSpan(a_ops),
                        solver,
                        dm,
                        diag,
                        span,
                        is_speculative=False,
                        rec_cv=aug_rec,
                    )
                    if a_res.success:
                        solver.commit_trial(tok_a1, diag)
                        diag.end_spec_scope_rollback(_sp_a1)
                        aug_ok = True
                        if a_res.selected_decl.is_valid():
                            var aug_aes: List[ExprId] = [rhs_e]
                            var aug_none = CValue(
                                dm.arenas.types.none_type(),
                                OriginId.INVALID,
                                ValueCategory.rvalue,
                                False,
                                None,
                            )
                            cursor.record_call_info(
                                expr,
                                build_resolved_call_info(
                                    a_res.selected_decl,
                                    TypeId.INVALID,
                                    lhs_e,
                                    aug_aes,
                                    aug_none,
                                    dm,
                                ),
                            )
                    else:
                        if (
                            diag.has_record(a_res.primary_diag)
                            and diag.get_record(a_res.primary_diag).code
                            == "unsatisfied-where"
                        ):
                            a_res_where_msg = diag.get_record(
                                a_res.primary_diag
                            ).message
                        solver.rollback_trial(tok_a1, diag)
                        diag.end_spec_scope_rollback(_sp_a1)
                    if not aug_ok and r_mat.type_id != r_norm.type_id:
                        var rm_cvi = solver.m4.push_cvalue(r_mat.copy())
                        var am_ops: List[CallOperand] = [
                            CallOperand(
                                rhs_e,
                                AnyValuePayload.cvalue_idx(rm_cvi),
                                0,
                                ArgUnpackStyle.positional,
                            )
                        ]
                        var _sp_a2 = diag.begin_spec_scope()
                        var tok_a2 = solver.begin_trial(diag)
                        var a_res2 = a_resolver.resolve_call(
                            a_os,
                            ImmSpan(empty_ap),
                            ImmSpan(am_ops),
                            solver,
                            dm,
                            diag,
                            span,
                            is_speculative=False,
                            rec_cv=aug_rec,
                        )
                        if a_res2.success:
                            solver.commit_trial(tok_a2, diag)
                            diag.end_spec_scope_rollback(_sp_a2)
                            aug_ok = True
                            if a_res2.selected_decl.is_valid():
                                var aug_aes2: List[ExprId] = [rhs_e]
                                var aug_none2 = CValue(
                                    dm.arenas.types.none_type(),
                                    OriginId.INVALID,
                                    ValueCategory.rvalue,
                                    False,
                                    None,
                                )
                                cursor.record_call_info(
                                    expr,
                                    build_resolved_call_info(
                                        a_res2.selected_decl,
                                        TypeId.INVALID,
                                        lhs_e,
                                        aug_aes2,
                                        aug_none2,
                                        dm,
                                    ),
                                )
                        else:
                            if (
                                a_res_where_msg == ""
                                and diag.has_record(a_res2.primary_diag)
                                and diag.get_record(a_res2.primary_diag).code
                                == "unsatisfied-where"
                            ):
                                a_res_where_msg = diag.get_record(
                                    a_res2.primary_diag
                                ).message
                            solver.rollback_trial(tok_a2, diag)
                            diag.end_spec_scope_rollback(_sp_a2)
                    if (
                        aug_mname == "__iand__"
                        or aug_mname == "__ior__"
                        or aug_mname == "__ixor__"
                        or aug_mname == "__ilshift__"
                        or aug_mname == "__irshift__"
                    ):
                        var allow_bool_bw = (
                            aug_mname == "__iand__"
                            or aug_mname == "__ior__"
                            or aug_mname == "__ixor__"
                        )
                        if _simd_fails_bitwise_dtype_constraint(
                            dm, diag, l_norm.type_id, allow_bool_bw
                        ):
                            var did_bw = diag.emit(
                                "unsatisfied-where",
                                span,
                                String(
                                    "'",
                                    aug_mname,
                                    "' requires an integral SIMD dtype, got '",
                                    _diag_type_name(dm, l_norm.type_id),
                                    "'",
                                ),
                            )
                            return _poison_expr(
                                cursor,
                                solver,
                                dm,
                                expr,
                                ExprDest.unguided(ExprContext.value),
                                did_bw,
                            )
                    if not aug_ok:
                        var did_a2 = diag.emit(
                            "unsatisfied-where",
                            span,
                            a_res_where_msg,
                        ) if a_res_where_msg != "" else diag.emit(
                            "no-matching-overload",
                            span,
                            String(
                                "invalid call to '",
                                aug_mname,
                                "': cannot apply '",
                                _diag_type_name(dm, r_mat.type_id),
                                "' to '",
                                _diag_type_name(dm, l_norm.type_id),
                                "'",
                            ),
                        )
                        return _poison_expr(
                            cursor,
                            solver,
                            dm,
                            expr,
                            ExprDest.unguided(ExprContext.value),
                            did_a2,
                        )
    else:
        # `_ = rhs`: check RHS unguided (and check non-IC comptime alias materialization)
        var rcv = hooks.check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            rhs_e,
            ExprDest.unguided(ExprContext.assign_rhs),
        )
        if dm.arenas.types.is_error_type(rcv.type_id):
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(rcv.type_id).kind:
                ed = d
            return _poison_expr(
                cursor,
                solver,
                dm,
                expr,
                ExprDest.unguided(ExprContext.value),
                ed,
            )

    var none_t = dm.arenas.types.none_type()
    _record_expr(cursor, solver, expr, none_t)
    return CValue(none_t, OriginId.INVALID, ValueCategory.rvalue, False, None)
