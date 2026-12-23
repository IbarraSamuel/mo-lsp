"""Phase 3 Inference call-arg operand evaluation, member/meta attribute synthesis, and subscript resolution/synthesis."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from std.memory import Pointer
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.eval.assumptions import EvalOutcomeKind
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    _unwrap_import_decl,
    eval_comptime_ast_expr,
    resolve_mojo_source_alias_refs_in_pe,
    resolve_mojo_source_struct_type_projection,
)
from mo_check.eval.stage1_fold import (
    IndexParameterReplacer,
    M3FnParamSpec,
    ParamBindingMode,
    ParamPassingMode,
    eval_param_expr_with_inliner,
)
from mo_check.eval.variadics import (
    VariadicElemInfo,
    validate_variadic_of_elements,
    variadic_pack_element_origin,
    variadic_pack_element_origin_pe,
)
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
)
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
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
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
    parse_kgen_dtype_constant_code,
    parse_mlir_attr_struct_int_val,
    parse_mlir_attr_type_and_val,
)
from mo_check.loader.bridge_ast_helpers import (
    is_ellipsis_param_expr,
    make_some_trait_type,
    merge_partial_struct_subscript_args,
)
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.overload import (
    OverloadResolver,
    _extract_struct_type_and_params,
    _is_type_kind_spec_ov,
    _substitute_type_with_struct_and_fn,
    check_struct_param_trait_bounds_kind,
)
from mo_check.sema.overload_bounds import (
    CandidateFailKind,
    _get_deprecated_info,
    _get_unavailable_info,
    _make_overload_set_fn_gen_pval,
    check_generator_origin_mut_bounds_sema,
)
from mo_check.sema.param_helpers import (
    _eval_pe_preserving_budget,
    _extract_origin_id_from_origin_struct_type,
    _resolve_member_origin_param_pval,
    _unwrap_closure_trait_fn_type_or_synth,
    extract_dtype_from_pe,
    extract_int_from_pe,
    extract_origin_id_from_pval,
    extract_origin_mut_from_type,
)
from mo_check.sema.param_inf import (
    PogAssignmentResult,
    _extract_operand_pval_and_type,
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    assign_operands_to_pogs,
    get_int_type_sema,
    is_origin_struct_type,
    is_tuple_struct_type,
    is_typelist_type,
    lookup_std_or_prelude_struct,
    pre_align_param,
    resolve_partial_member_alias_sema,
    resolve_self_member_or_origin_param,
    resolve_type_projection_sema,
    safe_intern_pvalue,
    subst_mojoc_base_type_params,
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
    InitializerSyntax,
    OverloadSet,
    SolverContext,
    UValue,
    ValueCategory,
)
from mo_check.syntax.ast import (
    AstArgUnpackStyle,
    AstCallArg,
    AstMagicKind,
    AstUnaryOp,
    FileAstArena,
)
from .infer_common_type import (
    _check_implicitly_copyable_type,
    _emit_comptime_non_implicitly_copyable_diag,
    _expr_is_unmaterialized_comptime_alias_ref,
    _extract_mut_from_origin_type,
    _infer_implicit_slot_param_expr,
    _is_concrete_op_struct_target,
    _is_deferred_if_else_uvalue_arg,
    _is_generator_type,
    _pvalue_type_id,
    extract_type_or_gen_param_specs,
    probe_param_uvalues_against_specs,
    resolve_module_attr_access,
    subst_gen_decl_refs_in_type,
)
from .infer_sub_helpers import (
    _fill_struct_default_ellipsis_params,
    _pe_is_symbolic_default_node,
    build_parametric_member_alias_generator_cvalue,
    coerce_single_fn_overload_param_ops,
    eval_generator_ast_default_pe,
    finalize_generator_subscript_eval,
    generator_requires_phase3_subscript_eval,
    pre_infer_implicit_slots_from_assign,
    try_build_parametric_member_alias_for_type,
    try_specialize_fn_overload_subscript,
)
from .infer_core import (
    InferCursor,
    InferHooks,
    _SemaVariadicConformanceOracle,
    _collect_fn_overload_siblings,
    _compute_field_origin,
    _diag_type_name,
    _expr_contains_uvalue_candidate,
    _expr_span,
    _has_ast,
    _is_meta_type_val,
    _lookup_member_on_struct_or_trait,
    _p3_key,
    _poison_expr,
    _record_expr,
    _type_contains_error,
    _unwrap_ref_cvalue,
    _wrap_overloads_as_uvalue,
    build_resolved_call_info,
    is_symbolic_or_deferred_type,
    p3_expr_key,
    resolve_nonmaterializable_target,
)
from .infer_type_eval import (
    _ast_expr_contains_downcast,
    _eval_type_expr,
    _find_rt_local_decl_ref_param_arg,
    _needs_ast_param_type_re_eval,
    _normalize_decl_param_index_to_decl,
    _normalize_enclosing_param_index_to_decl,
    _specialize_mojo_source_anytype_return,
    _synthesize_mojo_source_alias_decl,
    _try_eval_builtin_downcast_type_expr,
)


def _plain_fn_meta_idx(mut types: TypeArena) -> UInt32:
    """Interns clean non-raising thin `FnMetadata` for synthesized helper/ctor fn types.
    """
    var nev = types.never_type()
    return types.intern_fn_metadata(
        FnMetadata(
            False,
            nev,
            False,
            False,
            False,
            False,
            True,
            False,
            UInt16(0),
            SliceSpan.EMPTY,
            False,
            Int16(-1),
            False,
            SliceSpan.EMPTY,
        )
    )


def _ast_call_args_to_param_and_runtime(
    ast: FileAstArena, args_span: SliceSpan
) -> List[AstCallArg]:
    var av = ast.view_call_args(args_span)
    var out = List[AstCallArg](capacity=len(av))
    for i in range(len(av)):
        out.append(av[i])
    return out^


def _eval_call_args_to_operands(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ast_args: List[AstCallArg],
    is_param_args: Bool,
) -> List[CallOperand]:
    var ops = List[CallOperand](capacity=len(ast_args))
    for i in range(len(ast_args)):
        var a = ast_args[i]
        var ustyle = ArgUnpackStyle.positional
        if a.unpack_style == AstArgUnpackStyle.star_star:
            ustyle = ArgUnpackStyle.star_star_kwargs
        elif a.unpack_style == AstArgUnpackStyle.star:
            ustyle = ArgUnpackStyle.star_args
        elif a.keyword_sym != 0 or a.unpack_style == AstArgUnpackStyle.keyword:
            ustyle = ArgUnpackStyle.keyword
        if is_param_args:
            var prev_ct = cursor.in_comptime_context
            var prev_rt = cursor.has_runtime_builder
            cursor.in_comptime_context = True
            cursor.has_runtime_builder = False
            var av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, a.value)
            cursor.in_comptime_context = prev_ct
            cursor.has_runtime_builder = prev_rt
            if case .uvalue(.initializer_lit(ik, _)) = av:
                if ik == InitializerSyntax.slice_lit:
                    var s_cv = hooks.coerce_to_dest(
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        av,
                        a.value,
                        ExprDest.unguided(ExprContext.value),
                    )
                    av = AnyValuePayload.cvalue_idx(
                        solver.m4.push_cvalue(s_cv^)
                    )
            var is_wild_param = False
            if case .cvalue_idx(cvi) = av:
                if Int(cvi) < len(solver.m4.cvalues):
                    if _has_ast(cursor, dm) and a.value.is_valid():
                        var au_p = dm.files.asts[
                            Int(cursor.ast_idx)
                        ].unwrap_parens(a.value)
                        if au_p.is_valid():
                            var auk_p = (
                                dm.files.asts[Int(cursor.ast_idx)]
                                .get_expr(au_p)
                                .kind
                            )
                            if case .discard_lit() = auk_p:
                                is_wild_param = True
                            elif case .decl_ref(ws_p, _) = auk_p:
                                if ws_p == StringInterner.SYM_WILDCARD:
                                    is_wild_param = True
                    if (
                        not is_wild_param
                        and not solver.m4.cvalues[Int(cvi)].pval.__bool__()
                    ):
                        var p_tok = solver.eval_ctx.begin_speculative_diags()
                        var p_er = eval_comptime_ast_expr(
                            cursor.file_id,
                            cursor.ast_idx,
                            a.value,
                            cursor.scope,
                            dm,
                            diag,
                            solver.eval_ctx,
                            cf_ctx,
                            require_comptime=False,
                        )
                        solver.eval_ctx.discard_speculative_diags(p_tok, diag)
                        solver.eval_ctx.end_speculative_diags(
                            p_tok, diag, commit=False
                        )
                        var p_er_is_type_on_rt_val = False
                        if (
                            p_er.kind == EvalOutcomeKind.folded
                            or p_er.kind == EvalOutcomeKind.symbolic
                        ):
                            var is_p_er_tv = False
                            match p_er.value:
                                case .type_val(_) | .singleton_val(_):
                                    is_p_er_tv = True
                                case _:
                                    pass
                            if (
                                is_p_er_tv
                                and not _is_meta_type_val(
                                    dm, solver.m4.cvalues[Int(cvi)].type_id
                                )
                                and pre_align_param(
                                    solver.m4.cvalues[Int(cvi)].type_id,
                                    dm.arenas.types,
                                )
                                != dm.arenas.types.type_type()
                            ):
                                p_er_is_type_on_rt_val = True
                        if (
                            p_er.kind == EvalOutcomeKind.folded
                            or p_er.kind == EvalOutcomeKind.symbolic
                        ) and not p_er_is_type_on_rt_val:
                            solver.m4.cvalues[Int(cvi)].pval = Optional[PValue](
                                p_er.value
                            )
                        else:
                            var cv_t = solver.m4.cvalues[Int(cvi)].type_id
                            var cv_tc = pre_align_param(cv_t, dm.arenas.types)
                            if cv_tc.is_valid() and Int(cv_tc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(_, _) = (
                                    dm.arenas.types.get(cv_tc).kind
                                ):
                                    solver.m4.cvalues[Int(cvi)].pval = Optional[
                                        PValue
                                    ](PValue.struct_val(cv_t, SliceSpan.EMPTY))
            ops.append(CallOperand(a.value, av, a.keyword_sym, ustyle))
        else:
            var av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, a.value)
            ops.append(CallOperand(a.value, av, a.keyword_sym, ustyle))
    return ops^


def _extract_subscript_element_index_pe(
    idx_expr: ExprId,
    cursor: InferCursor,
    mut dm: DeclMaterializer,
) -> ParamExprId:
    """Extracts a canonical `ParamExprId` for a concrete or symbolic comptime
    subscript index on `Tuple` / `VariadicPack` / `VariadicList` / `ref_pack`.
    Returns `ParamExprId.INVALID` for runtime variables so runtime indices keep
    the whole base origin conservatively.
    """
    if not idx_expr.is_valid() or not _has_ast(cursor, dm):
        return ParamExprId.INVALID
    var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var idx_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(idx_expr)
    if not idx_u.is_valid():
        return ParamExprId.INVALID
    var ik = dm.files.asts[Int(cursor.ast_idx)].get_expr(idx_u).kind
    if case .int_lit(iv, _, _) = ik:
        return dm.arenas.param_exprs.make_int(Int64(iv), idx_tid)
    if case .unary_op(uop, inner_e) = ik:
        if uop == AstUnaryOp.neg:
            var in_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(inner_e)
            if in_u.is_valid():
                if case .int_lit(iv2, _, _) = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(in_u).kind
                ):
                    return dm.arenas.param_exprs.make_int(-Int64(iv2), idx_tid)
    # Check synthesized CValue for a folded concrete or symbolic comptime PValue.
    var ekey = p3_expr_key(cursor.file_id, idx_u)
    if case .some(icv) = cursor.typed_info.expr_cvalues.find(ekey):
        if case .some(ipv) = icv.pval:
            if case .int_val(iv_p, _) = ipv:
                return dm.arenas.param_exprs.make_int(iv_p, idx_tid)
            if case .struct_val(_, fsp_p) = ipv:
                var flds_p = dm.arenas.param_exprs._snapshot_args(fsp_p)
                if (
                    len(flds_p) == 1
                    and flds_p[0].is_valid()
                    and Int(flds_p[0].raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    if case .value(.int_val(iv_f, _)) = (
                        dm.arenas.param_exprs.nodes[Int(flds_p[0].raw)]
                    ):
                        return dm.arenas.param_exprs.make_int(iv_f, idx_tid)
            if case .symbolic_param_expr(spe_p) = ipv:
                return spe_p
    if case .decl_ref(sym, _) = ik:
        if case .some(lcv) = cursor.local_sym_cvalues.find(sym):
            if case .some(lpv) = lcv.pval:
                if case .int_val(iv_l, _) = lpv:
                    return dm.arenas.param_exprs.make_int(iv_l, idx_tid)
                if case .symbolic_param_expr(spe_l) = lpv:
                    return spe_l
        var hits = dm.arenas.scopes.lookup_lexical(cursor.scope, sym)
        if len(hits) > 0:
            var hd = unwrap_import_decl_fast(dm, hits[0])
            if dm.arenas.decls.is_valid_id(hd):
                var hk = dm.arenas.decls.get_entry(hd).kind
                if hk == DeclKind.alias_decl and dm.arenas.decls.has_body(hd):
                    if case .some(acv) = dm.arenas.decls.get_body(
                        hd
                    ).comptime_value:
                        if case .int_val(iv_a, _) = acv:
                            return dm.arenas.param_exprs.make_int(iv_a, idx_tid)
                if hk == DeclKind.param_decl:
                    var pd_tid = idx_tid
                    if dm.arenas.decls.has_signature(hd):
                        var st = dm.arenas.decls.get_signature(hd).type_id
                        if st.is_valid():
                            pd_tid = st
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(hd, pd_tid)
                    )
    return ParamExprId.INVALID


def _apply_variadic_pack_index_origin(
    mut out_cv: CValue,
    base_cv: CValue,
    sub_ae: List[ExprId],
    cursor: InferCursor,
    mut dm: DeclMaterializer,
):
    """MOCO-5418: first-class `OriginNode.origin_element` projection for concrete
    and symbolic comptime subscripts on `ref_pack` / `VariadicPack` /
    `VariadicList` / `VariadicListMem` / `Tuple`.
    """
    if len(sub_ae) != 1 or not base_cv.origin.is_valid():
        return
    var is_vpack = False
    var bct = pre_align_param(base_cv.type_id, dm.arenas.types)
    if bct.is_valid() and Int(bct.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(bct).kind:
            case .ref_pack(_, _, _) | .tuple_type(_):
                is_vpack = True
            case .struct_type(vsd_raw, _):
                var vsd = unwrap_import_decl_fast(dm, vsd_raw)
                var vk = dm.arenas.std_symbols.kind_of_decl(vsd)
                if (
                    vk == StdSymbolKind.variadic_pack
                    or vk == StdSymbolKind.variadic_list
                    or vk == StdSymbolKind.variadic_list_mem
                    or vk == StdSymbolKind.tuple
                ):
                    is_vpack = True
            case _:
                pass
    if not is_vpack:
        return
    var idx_pe = _extract_subscript_element_index_pe(sub_ae[0], cursor, dm)
    if not idx_pe.is_valid():
        return
    var vp_m = dm.arenas.origins.mutability_of(
        out_cv.origin if out_cv.origin.is_valid() else base_cv.origin
    )
    out_cv.origin = variadic_pack_element_origin_pe(
        dm.arenas.origins,
        base_cv.origin,
        idx_pe,
        vp_m,
    )


def _resolve_subscript_expr(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_cv: CValue,
    args_span: SliceSpan,
    for_write: Bool = False,
    assign_span: FileSpan = FileSpan.INVALID,
) -> Tuple[Bool, CValue]:
    var span = assign_span if assign_span.file.is_valid() else _expr_span(
        cursor, dm, expr
    )
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var ast_args = _ast_call_args_to_param_and_runtime(ast, args_span)
    var eff_base_tid = unwrap_struct_generator_type(
        dm,
        resolve_type_projection_sema(base_cv.type_id, solver, dm, diag, span),
    )
    if case .some(t_elems) = is_tuple_struct_type(dm, eff_base_tid):
        if len(ast_args) == 1 and ast_args[0].keyword_sym == 0:
            var idx_p_ops = _eval_call_args_to_operands(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                ast_args,
                is_param_args=True,
            )
            if len(idx_p_ops) == 1:
                var ext_i = _extract_operand_pval_and_type(
                    idx_p_ops[0], solver.m4, dm.arenas.types
                )
                if case .some(ipv) = ext_i[0]:
                    if case .int_val(k64, _) = ipv:
                        var k = Int(k64)
                        if k < 0 or k >= len(t_elems):
                            var did_oob = diag.emit(
                                "tuple-index-out-of-bounds",
                                span,
                                String(
                                    "tuple index ",
                                    String(k),
                                    " out of range for tuple of length ",
                                    String(len(t_elems)),
                                ),
                            )
                            return (
                                True,
                                _poison_expr(
                                    cursor,
                                    solver,
                                    dm,
                                    expr,
                                    ExprDest.unguided(ExprContext.value),
                                    did_oob,
                                ),
                            )
                        var out_t = resolve_type_projection_sema(
                            t_elems[k], solver, dm, diag, span
                        )
                        var tup_elem_oid = base_cv.origin
                        if tup_elem_oid.is_valid() and Int(
                            tup_elem_oid.raw
                        ) < Int(dm.arenas.origins.count()):
                            var tup_m = dm.arenas.origins.mutability_of(
                                tup_elem_oid
                            )
                            tup_elem_oid = variadic_pack_element_origin(
                                dm.arenas.origins,
                                dm.arenas.param_exprs,
                                dm.arenas.types,
                                tup_elem_oid,
                                UInt32(k),
                                tup_m,
                            )
                        _record_expr(cursor, solver, expr, out_t)
                        return (
                            True,
                            CValue(
                                out_t,
                                tup_elem_oid,
                                base_cv.category,
                                False,
                                None,
                            ),
                        )
    if len(ast_args) == 1 and ast_args[0].keyword_sym == 0:
        var is_tl_or_vtypes = False
        var is_tuple_sym = False
        var tl_vals_pe = ParamExprId.INVALID
        var ebc = pre_align_param(
            unwrap_struct_generator_type(dm, eff_base_tid), dm.arenas.types
        )
        if ebc.is_valid() and Int(ebc.raw) < Int(dm.arenas.types.count()):
            var eb_k = dm.arenas.types.get(ebc).kind
            var tl_chk_k = eb_k
            if case .meta_type(mi_tl_c) = eb_k:
                var mtc = pre_align_param(mi_tl_c, dm.arenas.types)
                if mtc.is_valid() and Int(mtc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    tl_chk_k = dm.arenas.types.get(mtc).kind
            if case .struct_type(tl_sd_r, tl_psp) = tl_chk_k:
                var tl_sd = unwrap_import_decl_fast(dm, tl_sd_r)
                var tlk = dm.arenas.std_symbols.kind_of_decl(tl_sd)
                if tlk == StdSymbolKind.type_list:
                    is_tl_or_vtypes = True
                    var tl_psp_c = tl_psp
                    if case .some(bpv) = base_cv.pval:
                        if case .symbolic_param_expr(spe) = bpv:
                            tl_vals_pe = spe
                        elif case .param_list_val(_, _) = bpv:
                            tl_vals_pe = safe_intern_pvalue(dm, diag, bpv, span)
                    if not tl_vals_pe.is_valid():
                        var tlpv = dm.arenas.types.param_slice_view(tl_psp_c)
                        tl_vals_pe = tlpv[1] if len(tlpv) >= 2 else (
                            tlpv[0] if len(tlpv) == 1 else ParamExprId.INVALID
                        )
                elif tlk == StdSymbolKind.tuple:
                    is_tl_or_vtypes = True
                    is_tuple_sym = True
                    var tlpv = dm.arenas.types.param_slice_view(tl_psp)
                    if len(tlpv) == 2:
                        var t0u = unwrap_upcast_downcast_pe(dm, tlpv[0])
                        var is_t0_ell = False
                        if t0u.is_valid() and Int(t0u.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(.ellipsis_val()) = (
                                dm.arenas.param_exprs.nodes[Int(t0u.raw)]
                            ):
                                is_t0_ell = True
                        if is_t0_ell:
                            tl_vals_pe = tlpv[1]
                        else:
                            # Normalized std `Tuple[Ts.values, *Ts]` has a
                            # 2-slot `(infer_only, variadic_types)` layout:
                            # extract the canonical variadic pack directly
                            # instead of re-wrapping both slots as a 2-tuple.
                            var tup_ps = dm.arenas.decls.get_param_specs(tl_sd)
                            if (
                                tup_ps.is_empty()
                                and dm.arenas.decls.has_signature(tl_sd)
                            ):
                                var tup_st = pre_align_param(
                                    dm.arenas.decls.get_signature(
                                        tl_sd
                                    ).type_id,
                                    dm.arenas.types,
                                )
                                if tup_st.is_valid() and Int(tup_st.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .type_signature(tup_ts) = (
                                        dm.arenas.types.get(tup_st).kind
                                    ):
                                        tup_ps = tup_ts
                            var tup_pv = dm.arenas.types.fn_param_slice_view(
                                tup_ps
                            )
                            if (
                                len(tup_pv) == 2
                                and tup_pv[0].passing == PassingKind.infer_only
                                and (
                                    tup_pv[1].passing
                                    == PassingKind.variadic_types
                                    or tup_pv[1].passing
                                    == PassingKind.variadic_vals
                                )
                            ):
                                var t1u = unwrap_upcast_downcast_pe(dm, tlpv[1])
                                var is_t1_ell = False
                                if t1u.is_valid() and Int(t1u.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .value(.ellipsis_val()) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(t1u.raw)
                                        ]
                                    ):
                                        is_t1_ell = True
                                tl_vals_pe = tlpv[0] if is_t1_ell else tlpv[1]
                    elif len(tlpv) == 1:
                        var t0u1 = unwrap_upcast_downcast_pe(dm, tlpv[0])
                        if t0u1.is_valid() and Int(t0u1.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(t0u1.raw)]:
                                case (
                                    .value(.param_list_val(_, _))
                                    | .unpacked(_)
                                    | .param_list_concat(_, _)
                                ):
                                    tl_vals_pe = tlpv[0]
                                case .param_decl_ref(tp_pd1, _):
                                    if tp_pd1 in dm.variadic_param_decls:
                                        tl_vals_pe = tlpv[0]
                                case _:
                                    pass
                    if not tl_vals_pe.is_valid() and len(tlpv) > 0:
                        var t_list = List[ParamExprId](capacity=len(tlpv))
                        for ti in range(len(tlpv)):
                            t_list.append(tlpv[ti])
                        tl_vals_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.value(
                                PValue.param_list_val(
                                    dm.arenas.types.type_type(),
                                    dm.arenas.param_exprs.push_args(
                                        ImmSpan(t_list)
                                    ),
                                )
                            )
                        )
            else:
                var vp_pd = DeclId.INVALID
                if case .meta_type(mi_vp) = eb_k:
                    var mic = pre_align_param(mi_vp, dm.arenas.types)
                    if mic.is_valid() and Int(mic.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .param_decl_type(pd_vp) = dm.arenas.types.get(
                            mic
                        ).kind:
                            vp_pd = pd_vp
                elif case .param_decl_type(pd_vp) = eb_k:
                    vp_pd = pd_vp
                if not dm.arenas.decls.is_valid_id(vp_pd):
                    if case .some(.type_val(tv_vp)) = base_cv.pval:
                        var n_tv_vp = _normalize_enclosing_param_index_to_decl(
                            tv_vp, cursor.enclosing_type_decl, dm
                        )
                        var tvc = pre_align_param(n_tv_vp, dm.arenas.types)
                        if tvc.is_valid() and Int(tvc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .param_decl_type(pd_vp) = (
                                dm.arenas.types.get(tvc).kind
                            ):
                                vp_pd = pd_vp
                    elif case .some(.symbolic_param_expr(spe_vp)) = (
                        base_cv.pval
                    ):
                        var su_vp = unwrap_upcast_downcast_pe(dm, spe_vp)
                        if su_vp.is_valid() and Int(su_vp.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(su_vp.raw)]:
                                case .param_decl_ref(pd_vp, _):
                                    vp_pd = pd_vp
                                case .param_index_ref(d_vp, idx_vp, _):
                                    if (
                                        d_vp == 1
                                        and dm.arenas.decls.is_valid_id(
                                            cursor.enclosing_type_decl
                                        )
                                        and dm.arenas.decls.has_signature(
                                            cursor.enclosing_type_decl
                                        )
                                    ):
                                        var epd_v = (
                                            dm.arenas.decls.decl_ids_view(
                                                dm.arenas.decls.get_signature(
                                                    cursor.enclosing_type_decl
                                                ).param_decls
                                            )
                                        )
                                        if Int(idx_vp) < len(epd_v):
                                            vp_pd = epd_v[Int(idx_vp)]
                                case _:
                                    pass
                if dm.arenas.decls.is_valid_id(vp_pd):
                    var vpe = dm.arenas.decls.get_entry(vp_pd).copy()
                    var vpp = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, vpe.parent_decl, span
                    )
                    if dm.arenas.decls.is_valid_id(vpp):
                        var p_sps = dm.arenas.decls.get_param_specs(vpp)
                        if p_sps.is_empty() and dm.arenas.decls.has_signature(
                            vpp
                        ):
                            var vp_sig_t = pre_align_param(
                                dm.arenas.decls.get_signature(vpp).type_id,
                                dm.arenas.types,
                            )
                            if vp_sig_t.is_valid() and Int(vp_sig_t.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(vp_sig_t).kind:
                                    case .fn_type(fn_tps, _, _, _):
                                        p_sps = fn_tps
                                    case .generator_type(fn_tps, _, _):
                                        p_sps = fn_tps
                                    case .type_signature(ts_tps):
                                        p_sps = ts_tps
                                    case _:
                                        pass
                        var p_spv = dm.arenas.types.fn_param_slice_view(p_sps)
                        for pi in range(len(p_spv)):
                            if (
                                p_spv[pi].name_sym == vpe.name_sym
                                and p_spv[pi].passing
                                == PassingKind.variadic_types
                            ):
                                is_tl_or_vtypes = True
                                tl_vals_pe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_decl_ref(
                                        vp_pd, dm.arenas.types.type_type()
                                    )
                                )
                                break
        if is_tl_or_vtypes and tl_vals_pe.is_valid():
            var gp_ops = _eval_call_args_to_operands(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                ast_args,
                is_param_args=True,
            )
            if len(gp_ops) == 1:
                var idx_ex = _extract_operand_pval_and_type(
                    gp_ops[0], solver.m4, dm.arenas.types
                )
                var idx_pv_opt = idx_ex[0]
                var idx_t_is_int = False
                if idx_ex[1].is_valid():
                    var it_c = pre_align_param(
                        unwrap_struct_generator_type(dm, idx_ex[1]),
                        dm.arenas.types,
                    )
                    if it_c.is_valid() and Int(it_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(it_c).kind:
                            case (
                                .mlir_int_type(_, _)
                                | .mlir_index_type()
                                | .pop_int_literal_type()
                                | .param_decl_type(_)
                                | .param_index_type(_, _)
                            ):
                                idx_t_is_int = True
                            case .struct_type(isd_r, _):
                                var isd_u = unwrap_import_decl_fast(dm, isd_r)
                                var ik_i = dm.arenas.std_symbols.kind_of_decl(
                                    isd_u
                                )
                                if (
                                    ik_i == StdSymbolKind.int_type
                                    or ik_i == StdSymbolKind.uint_type
                                    or ik_i == StdSymbolKind.int_literal
                                    or ik_i == StdSymbolKind.simd
                                ):
                                    idx_t_is_int = True
                            case _:
                                pass
                if not is_tuple_sym and not idx_pv_opt and idx_t_is_int:
                    idx_pv_opt = Optional[PValue](PValue.ellipsis_val())
                if case .some(idx_pv) = idx_pv_opt:
                    var is_valid_idx = False
                    if case .int_val(_, _) = idx_pv:
                        is_valid_idx = True
                    elif case .symbolic_param_expr(_) = idx_pv:
                        is_valid_idx = True
                    elif case .struct_val(sv_it, _) = idx_pv:
                        var svc_i = pre_align_param(
                            unwrap_struct_generator_type(dm, sv_it),
                            dm.arenas.types,
                        )
                        if svc_i.is_valid() and Int(svc_i.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(sv_sd_r, _) = (
                                dm.arenas.types.get(svc_i).kind
                            ):
                                var sv_sd_u = unwrap_import_decl_fast(
                                    dm, sv_sd_r
                                )
                                var sv_k = dm.arenas.std_symbols.kind_of_decl(
                                    sv_sd_u
                                )
                                if (
                                    sv_k == StdSymbolKind.int_type
                                    or sv_k == StdSymbolKind.uint_type
                                    or sv_k == StdSymbolKind.int_literal
                                    or sv_k == StdSymbolKind.simd
                                ):
                                    is_valid_idx = True
                    elif case .ellipsis_val() = idx_pv:
                        if not is_tuple_sym and idx_t_is_int:
                            is_valid_idx = True
                    if is_valid_idx:
                        var idx_pe = safe_intern_pvalue(dm, diag, idx_pv, span)
                        var pl_get = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_list_get(
                                tl_vals_pe,
                                idx_pe,
                                dm.arenas.types.type_type(),
                            )
                        )
                        var tp_tl = dm.arenas.types.intern(
                            TypeKind.type_projection(
                                TypeId.INVALID, DeclId.INVALID, pl_get
                            )
                        )
                        var out_t = resolve_type_projection_sema(
                            tp_tl, solver, dm, diag, span
                        )
                        if is_tuple_sym:
                            # Homogeneous `Tuple[T, T, ..., T][i]` always has type `T`.
                            if case .some(hom_els) = is_tuple_struct_type(
                                dm, base_cv.type_id
                            ):
                                if len(hom_els) > 0 and hom_els[0].is_valid():
                                    var first_el = pre_align_param(
                                        hom_els[0], dm.arenas.types
                                    )
                                    var all_same = first_el.is_valid()
                                    for hi in range(1, len(hom_els)):
                                        if (
                                            pre_align_param(
                                                hom_els[hi], dm.arenas.types
                                            )
                                            != first_el
                                        ):
                                            all_same = False
                                            break
                                    if all_same:
                                        out_t = hom_els[0]
                            var sym_tup_oid = base_cv.origin
                            if sym_tup_oid.is_valid() and Int(
                                sym_tup_oid.raw
                            ) < Int(dm.arenas.origins.count()):
                                var sym_idx_pe = idx_pe
                                if case .int_val(sym_iv, _) = idx_pv:
                                    sym_idx_pe = dm.arenas.param_exprs.make_int(
                                        sym_iv,
                                        dm.arenas.types.intern(
                                            TypeKind.mlir_index_type()
                                        ),
                                    )
                                var sym_m = dm.arenas.origins.mutability_of(
                                    sym_tup_oid
                                )
                                sym_tup_oid = variadic_pack_element_origin_pe(
                                    dm.arenas.origins,
                                    sym_tup_oid,
                                    sym_idx_pe,
                                    sym_m,
                                )
                            _record_expr(cursor, solver, expr, out_t)
                            return (
                                True,
                                CValue(
                                    out_t,
                                    sym_tup_oid,
                                    base_cv.category,
                                    False,
                                    None,
                                ),
                            )
                        var out_mt = dm.arenas.types.make_meta_type(out_t)
                        _record_expr(cursor, solver, expr, out_mt)
                        return (
                            True,
                            CValue(
                                out_mt,
                                OriginId.INVALID,
                                ValueCategory.rvalue,
                                True,
                                Optional[PValue](PValue.type_val(out_t)),
                            ),
                        )
    var getitem_sym = dm.arenas.interner.intern("__getitem__")
    var getitem_p_sym = dm.arenas.interner.intern("__getitem_param__")
    var using_getitem_param = False
    var hits = _lookup_member_on_struct_or_trait(
        eff_base_tid, getitem_sym, solver, dm, diag, span
    )
    if len(hits) == 0:
        hits = _lookup_member_on_struct_or_trait(
            eff_base_tid, getitem_p_sym, solver, dm, diag, span
        )
        if len(hits) > 0:
            using_getitem_param = True
    if len(hits) == 0:
        if not for_write and _is_concrete_op_struct_target(eff_base_tid, dm):
            var setitem_sym = dm.arenas.interner.intern("__setitem__")
            var set_hits = _lookup_member_on_struct_or_trait(
                eff_base_tid, setitem_sym, solver, dm, diag, span
            )
            var did_ns: DiagId
            if len(set_hits) > 0:
                did_ns = diag.emit(
                    "not-subscriptable",
                    span,
                    String(
                        "'",
                        _diag_type_name(dm, eff_base_tid),
                        "' has '__setitem__' but no '__getitem__' method",
                    ),
                )
                diag.add_note(did_ns, span, "used in an expression here")
            else:
                did_ns = diag.emit(
                    "not-subscriptable",
                    span,
                    String(
                        "'",
                        _diag_type_name(dm, eff_base_tid),
                        "' is not subscriptable",
                    ),
                )
            return (
                True,
                _poison_expr(
                    cursor,
                    solver,
                    dm,
                    expr,
                    ExprDest.unguided(ExprContext.value),
                    did_ns,
                ),
            )
        return (
            False,
            CValue(
                base_cv.type_id,
                OriginId.INVALID,
                ValueCategory.rvalue,
                False,
                None,
            ),
        )

    var fn_hits = List[DeclId]()
    for i in range(len(hits)):
        var d = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, hits[i], span
        )
        if (
            dm.arenas.decls.is_valid_id(d)
            and dm.arenas.decls.get_entry(d).kind == DeclKind.fn_decl
        ):
            fn_hits.append(d)
    if len(fn_hits) == 0:
        if len(ast_args) == 1:
            var ebc = pre_align_param(
                unwrap_struct_generator_type(dm, eff_base_tid),
                dm.arenas.types,
            )
            if ebc.is_valid() and Int(ebc.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(tl_sd_r, tl_psp) = dm.arenas.types.get(
                    ebc
                ).kind:
                    var tl_sd = unwrap_import_decl_fast(dm, tl_sd_r)
                    if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                        tl_sd,
                        dm.arenas.decls,
                        dm.arenas.interner,
                        StdSymbolKind.type_list,
                    ):
                        var tl_psp_c = tl_psp
                        var gp_ops = _eval_call_args_to_operands(
                            hooks,
                            cursor,
                            cf_ctx,
                            solver,
                            dm,
                            diag,
                            ast_args,
                            is_param_args=True,
                        )
                        var vals_pe = ParamExprId.INVALID
                        if case .some(bpv) = base_cv.pval:
                            if case .symbolic_param_expr(spe) = bpv:
                                vals_pe = spe
                            elif case .param_list_val(_, _) = bpv:
                                vals_pe = safe_intern_pvalue(
                                    dm, diag, bpv, span
                                )
                        if not vals_pe.is_valid():
                            var tlpv = dm.arenas.types.param_slice_view(
                                tl_psp_c
                            )
                            vals_pe = tlpv[1] if len(tlpv) >= 2 else (
                                tlpv[0] if len(tlpv)
                                == 1 else ParamExprId.INVALID
                            )
                        if len(gp_ops) == 1 and vals_pe.is_valid():
                            var idx_ex = _extract_operand_pval_and_type(
                                gp_ops[0], solver.m4, dm.arenas.types
                            )
                            var idx_pe = ParamExprId.INVALID
                            if case .some(idx_pv) = idx_ex[0]:
                                match idx_pv:
                                    case (
                                        .int_val(_, _)
                                        | .symbolic_param_expr(_)
                                        | .struct_val(_, _)
                                    ):
                                        idx_pe = safe_intern_pvalue(
                                            dm, diag, idx_pv, span
                                        )
                                    case _:
                                        pass
                            if not idx_pe.is_valid() and idx_ex[1].is_valid():
                                idx_pe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(PValue.ellipsis_val())
                                )
                            if idx_pe.is_valid():
                                var pl_get = dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_list_get(
                                        vals_pe,
                                        idx_pe,
                                        dm.arenas.types.type_type(),
                                    )
                                )
                                var tp_tl = dm.arenas.types.intern(
                                    TypeKind.type_projection(
                                        TypeId.INVALID,
                                        DeclId.INVALID,
                                        pl_get,
                                    )
                                )
                                var out_t = resolve_type_projection_sema(
                                    tp_tl, solver, dm, diag, span
                                )
                                var out_mt = dm.arenas.types.make_meta_type(
                                    out_t
                                )
                                _record_expr(cursor, solver, expr, out_mt)
                                return (
                                    True,
                                    CValue(
                                        out_mt,
                                        OriginId.INVALID,
                                        ValueCategory.rvalue,
                                        True,
                                        Optional[PValue](
                                            PValue.type_val(out_t)
                                        ),
                                    ),
                                )
        if not for_write and _is_concrete_op_struct_target(eff_base_tid, dm):
            var did_ns2 = diag.emit(
                "not-subscriptable",
                span,
                String(
                    "'",
                    _diag_type_name(dm, eff_base_tid),
                    "' is not subscriptable",
                ),
            )
            return (
                True,
                _poison_expr(
                    cursor,
                    solver,
                    dm,
                    expr,
                    ExprDest.unguided(ExprContext.value),
                    did_ns2,
                ),
            )
        return (
            False,
            CValue(
                base_cv.type_id,
                OriginId.INVALID,
                ValueCategory.rvalue,
                False,
                None,
            ),
        )

    for mfi in range(len(fn_hits)):
        var mfd = fn_hits[mfi]
        if not dm.arenas.decls.has_signature(mfd):
            try:
                _ = solver.materialize_decl_sig(dm, diag, mfd, span)
            except:
                pass
    var r_ops = _eval_call_args_to_operands(
        hooks, cursor, cf_ctx, solver, dm, diag, ast_args, is_param_args=False
    )
    for roi in range(len(r_ops)):
        if case .uvalue(.initializer_lit(ik, _)) = r_ops[roi].value:
            if ik == InitializerSyntax.slice_lit:
                var s_cv = hooks.coerce_to_dest(
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    r_ops[roi].value,
                    r_ops[roi].expr,
                    ExprDest.unguided(ExprContext.value),
                )
                var s_cvi = solver.m4.push_cvalue(s_cv^)
                r_ops[roi].value = AnyValuePayload.cvalue_idx(s_cvi)

    # Prefer explicit `ContiguousSlice`/`Slice` overloads when indexing with `a:b` so
    # unconstrained generic `Idx` (`Span.__getitem__[Idx](idx: Idx)`) never steals slices!
    var eff_fn_hits = fn_hits.copy()
    if len(r_ops) == 1:
        var ext_r0 = _extract_operand_pval_and_type(
            r_ops[0], solver.m4, dm.arenas.types
        )
        var r0_tid = resolve_type_projection_sema(
            ext_r0[1], solver, dm, diag, span
        )
        var r0_ct = pre_align_param(r0_tid, dm.arenas.types)
        var r0_is_slice = False
        if r0_ct.is_valid() and Int(r0_ct.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(r0_sd_r, _) = dm.arenas.types.get(r0_ct).kind:
                var r0_sd = unwrap_import_decl_fast(dm, r0_sd_r)
                var r0_sk = (
                    dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                        r0_sd, dm.arenas.decls, dm.arenas.interner
                    )
                )
                if (
                    r0_sk == StdSymbolKind.contiguous_slice
                    or r0_sk == StdSymbolKind.slice
                ):
                    r0_is_slice = True
        if r0_is_slice:
            var slice_hits = List[DeclId]()
            for fi in range(len(fn_hits)):
                var cfd = fn_hits[fi]
                if not dm.arenas.decls.has_signature(cfd):
                    try:
                        _ = solver.materialize_decl_sig(dm, diag, cfd, span)
                    except:
                        pass
                if dm.arenas.decls.has_signature(cfd):
                    var cfs = dm.arenas.decls.get_signature(cfd).type_id
                    if case .some(ctup) = _unpack_fn_or_generator_sig(
                        dm.arenas.types, pre_align_param(cfs, dm.arenas.types)
                    ):
                        var fargs = _snapshot_fn_params(
                            dm.arenas.types, ctup[1]
                        )
                        for fai in range(len(fargs)):
                            if fargs[fai].name_sym == StringInterner.SYM_SELF:
                                continue
                            var fat = pre_align_param(
                                fargs[fai].type_id, dm.arenas.types
                            )
                            if fat.is_valid() and Int(fat.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .ref_type(fi_in, _, _) = (
                                    dm.arenas.types.get(fat).kind
                                ):
                                    fat = pre_align_param(
                                        fi_in, dm.arenas.types
                                    )
                            if fat.is_valid() and Int(fat.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(fsd_r, _) = (
                                    dm.arenas.types.get(fat).kind
                                ):
                                    var fsd = unwrap_import_decl_fast(dm, fsd_r)
                                    var fsk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                                        fsd, dm.arenas.decls, dm.arenas.interner
                                    )
                                    if (
                                        fsk == StdSymbolKind.contiguous_slice
                                        or fsk == StdSymbolKind.slice
                                    ):
                                        slice_hits.append(cfd)
                                        break
            if len(slice_hits) > 0:
                eff_fn_hits = slice_hits^

    var os = OverloadSet(
        cursor.scope,
        expr,
        CallSyntax.subscript_call,
        getitem_sym,
        eff_base_tid,
        TypeId.INVALID,
        solver.m4.push_decls(ImmSpan(eff_fn_hits)),
        False,
        DiagId.INVALID,
    )
    var resolver = OverloadResolver()
    var empty_p = List[CallOperand]()
    var rec_opt = Optional[CValue](base_cv.copy())
    var tok = solver.begin_trial(diag)
    var res = resolver.resolve_call(
        os,
        ImmSpan(empty_p),
        ImmSpan(r_ops),
        solver,
        dm,
        diag,
        span,
        is_speculative=True,
        rec_cv=rec_opt,
    )
    if res.success:
        solver.commit_trial(tok, diag)
        var out_cv = _unwrap_ref_cvalue(
            res.value,
            dm,
            diag,
            solver,
            Optional[CValue](base_cv.copy()),
            res.selected_decl,
        )
        out_cv.type_id = resolve_type_projection_sema(
            subst_mojoc_base_type_params(out_cv.type_id, eff_base_tid, dm),
            solver,
            dm,
            diag,
            span,
        )
        # Propagate non-generic `address_space` from `Pointer[T, origin, address_space=AS]`
        # dereference (`ptr[]` / `ptr[i]`) or from an already address-space-tagged base.
        var sub_as_pe = ParamExprId.INVALID
        if _has_ast(cursor, dm) and expr.is_valid():
            if case .subscript(sb_e_as, _) = (
                dm.files.asts[Int(cursor.ast_idx)].get_expr(expr).kind
            ):
                var base_u_as = dm.files.asts[
                    Int(cursor.ast_idx)
                ].unwrap_parens(sb_e_as)
                if case .some(bas_pe) = solver.m4.expr_addr_space.find(
                    base_u_as
                ):
                    sub_as_pe = bas_pe
        if not sub_as_pe.is_valid():
            var b_as_ct = pre_align_param(eff_base_tid, dm.arenas.types)
            if b_as_ct.is_valid() and Int(b_as_ct.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(b_as_sd, b_as_psp) = dm.arenas.types.get(
                    b_as_ct
                ).kind:
                    var b_as_sdu = unwrap_import_decl_fast(dm, b_as_sd)
                    var b_as_k = dm.arenas.std_symbols.kind_of_decl(b_as_sdu)
                    if dm.arenas.std_symbols.is_pointer_kind(
                        b_as_k
                    ) and dm.arenas.decls.has_signature(b_as_sdu):
                        var b_as_pds = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_signature(b_as_sdu).param_decls
                        )
                        var b_as_pv = dm.arenas.types.param_slice_view(b_as_psp)
                        for bpi_as in range(min(len(b_as_pds), len(b_as_pv))):
                            if dm.arenas.decls.has_signature(b_as_pds[bpi_as]):
                                var p_as_t = pre_align_param(
                                    dm.arenas.decls.get_signature(
                                        b_as_pds[bpi_as]
                                    ).type_id,
                                    dm.arenas.types,
                                )
                                if p_as_t.is_valid() and Int(p_as_t.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .struct_type(p_as_sd_r, _) = (
                                        dm.arenas.types.get(p_as_t).kind
                                    ):
                                        if dm.arenas.std_symbols.is_kind(
                                            unwrap_import_decl_fast(
                                                dm, p_as_sd_r
                                            ),
                                            StdSymbolKind.address_space,
                                        ):
                                            sub_as_pe = b_as_pv[bpi_as]
                                            break
        if sub_as_pe.is_valid():
            var is_generic_as = False
            if Int(sub_as_pe.raw) < len(dm.arenas.param_exprs.nodes):
                match dm.arenas.param_exprs.nodes[Int(sub_as_pe.raw)]:
                    case .value(.int_val(iv_as, _)):
                        if iv_as == 0:
                            is_generic_as = True
                    case .value(.struct_val(_, sv_sp_as)):
                        var sv_v_as = dm.arenas.param_exprs.args_view(sv_sp_as)
                        if (
                            len(sv_v_as) == 1
                            and sv_v_as[0].is_valid()
                            and Int(sv_v_as[0].raw)
                            < len(dm.arenas.param_exprs.nodes)
                        ):
                            if case .value(.int_val(iv_sv_as, _)) = (
                                dm.arenas.param_exprs.nodes[Int(sv_v_as[0].raw)]
                            ):
                                if iv_sv_as == 0:
                                    is_generic_as = True
                    case _:
                        pass
            if not is_generic_as:
                solver.m4.expr_addr_space[expr] = sub_as_pe
        # Preserve base mutability for `Pointer[T, mut=...]` / `Span[T, mut=...]` / `List.__getitem__`
        if for_write and out_cv.category == ValueCategory.lvalue:
            var base_ct = pre_align_param(base_cv.type_id, dm.arenas.types)
            if base_ct.is_valid() and Int(base_ct.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(bsd, bpspan) = dm.arenas.types.get(
                    base_ct
                ).kind:
                    var bsd_u = unwrap_import_decl_fast(dm, bsd)
                    var b_k = dm.arenas.std_symbols.kind_of_decl(bsd_u)
                    if (
                        b_k == StdSymbolKind.pointer
                        or b_k == StdSymbolKind.span
                    ):
                        var bpv = dm.arenas.types.param_slice_view(bpspan)
                        for bpi in range(len(bpv)):
                            var pe = bpv[bpi]
                            if pe.is_valid() and Int(pe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .value(pv) = (
                                    dm.arenas.param_exprs.nodes[Int(pe.raw)]
                                ):
                                    if case .bool_val(is_mut) = pv:
                                        if not is_mut:
                                            out_cv.category = (
                                                ValueCategory.bvalue
                                            )
                                            break
                                    elif case .origin_val(oid) = pv:
                                        if (
                                            oid.is_valid()
                                            and Int(oid.raw)
                                            < Int(dm.arenas.origins.count())
                                            and dm.arenas.origins.mutability_of(
                                                oid
                                            )
                                            == OriginMutability.imm()
                                        ):
                                            out_cv.category = (
                                                ValueCategory.bvalue
                                            )
                                            break
                                elif case .param_decl_ref(opd, opt) = (
                                    dm.arenas.param_exprs.nodes[Int(pe.raw)]
                                ):
                                    var chk_opt = opt
                                    if (
                                        not chk_opt.is_valid()
                                        and dm.arenas.decls.is_valid_id(opd)
                                        and dm.arenas.decls.has_signature(opd)
                                    ):
                                        chk_opt = dm.arenas.decls.get_signature(
                                            opd
                                        ).type_id
                                    var chk_oc = pre_align_param(
                                        chk_opt, dm.arenas.types
                                    )
                                    if chk_oc.is_valid() and Int(
                                        chk_oc.raw
                                    ) < Int(dm.arenas.types.count()):
                                        var chk_ok = dm.arenas.types.get(
                                            chk_oc
                                        ).kind
                                        if case .origin_type(om_sp) = chk_ok:
                                            if om_sp == OriginMutability.imm():
                                                out_cv.category = (
                                                    ValueCategory.bvalue
                                                )
                                                break
                                        elif case .struct_type(
                                            osd_sp_r, _
                                        ) = chk_ok:
                                            var osd_sp = (
                                                unwrap_import_decl_fast(
                                                    dm, osd_sp_r
                                                )
                                            )
                                            if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                                osd_sp,
                                                dm.arenas.decls,
                                                dm.arenas.interner,
                                                StdSymbolKind.imm_origin,
                                            ):
                                                out_cv.category = (
                                                    ValueCategory.bvalue
                                                )
                                                break
        _record_expr(cursor, solver, expr, out_cv.type_id)
        var sub_be = ExprId.INVALID
        if case .subscript(sb0, _) = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(expr).kind
        ):
            sub_be = sb0
        var sub_ae = List[ExprId](capacity=len(ast_args))
        for si in range(len(ast_args)):
            sub_ae.append(ast_args[si].value)
        _apply_variadic_pack_index_origin(out_cv, base_cv, sub_ae, cursor, dm)
        cursor.record_call_info(
            expr,
            build_resolved_call_info(
                res.selected_decl, TypeId.INVALID, sub_be, sub_ae, out_cv, dm
            ),
        )
        return (True, out_cv^)
    solver.rollback_trial(tok, diag)

    # Retry `subscript_call` as `direct_call` with `[base_cv, *r_ops]` so `ref self`
    # implicit origin parameters (`List.__getitem__(ref self, idx)`) bind from `base_cv`.
    var base_idx = solver.m4.push_cvalue(base_cv.copy())
    var direct_ops = List[CallOperand](capacity=1 + len(r_ops))
    direct_ops.append(
        CallOperand(
            ExprId.INVALID,
            AnyValuePayload.cvalue_idx(base_idx),
            0,
            ArgUnpackStyle.positional,
        )
    )
    for ri in range(len(r_ops)):
        direct_ops.append(r_ops[ri].copy())
    var os_dir = OverloadSet(
        cursor.scope,
        expr,
        CallSyntax.direct_call,
        getitem_sym,
        base_cv.type_id,
        TypeId.INVALID,
        solver.m4.push_decls(ImmSpan(eff_fn_hits)),
        False,
        DiagId.INVALID,
    )
    var dir_tok = solver.begin_trial(diag)
    var dir_res = resolver.resolve_call(
        os_dir,
        ImmSpan(empty_p),
        ImmSpan(direct_ops),
        solver,
        dm,
        diag,
        span,
        is_speculative=True,
        rec_cv=rec_opt,
    )
    if dir_res.success:
        solver.commit_trial(dir_tok, diag)
        var out_cv = _unwrap_ref_cvalue(
            dir_res.value,
            dm,
            diag,
            solver,
            Optional[CValue](base_cv.copy()),
            dir_res.selected_decl,
        )
        out_cv.type_id = resolve_type_projection_sema(
            subst_mojoc_base_type_params(out_cv.type_id, base_cv.type_id, dm),
            solver,
            dm,
            diag,
            span,
        )
        _record_expr(cursor, solver, expr, out_cv.type_id)
        var sub_be = ExprId.INVALID
        if case .subscript(sb0, _) = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(expr).kind
        ):
            sub_be = sb0
        var sub_ae = List[ExprId](capacity=len(ast_args))
        for si in range(len(ast_args)):
            sub_ae.append(ast_args[si].value)
        _apply_variadic_pack_index_origin(out_cv, base_cv, sub_ae, cursor, dm)
        cursor.record_call_info(
            expr,
            build_resolved_call_info(
                dir_res.selected_decl,
                TypeId.INVALID,
                sub_be,
                sub_ae,
                out_cv,
                dm,
            ),
        )
        return (True, out_cv^)
    solver.rollback_trial(dir_tok, diag)

    # Retry `__getitem_param__` for parametric subscripting (`Tuple[0]`, `TypeList[i]`, etc.)
    var gp_fn_hits = List[DeclId]()
    if using_getitem_param:
        gp_fn_hits = fn_hits.copy()
    else:
        var gp_raw = _lookup_member_on_struct_or_trait(
            eff_base_tid, getitem_p_sym, solver, dm, diag, span
        )
        for gi in range(len(gp_raw)):
            var gd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, gp_raw[gi], span
            )
            if (
                dm.arenas.decls.is_valid_id(gd)
                and dm.arenas.decls.get_entry(gd).kind == DeclKind.fn_decl
            ):
                gp_fn_hits.append(gd)
    if (
        using_getitem_param
        and not cursor.in_comptime_context
        and _is_concrete_op_struct_target(eff_base_tid, dm)
    ):
        for ri in range(len(r_ops)):
            if case .cvalue_idx(rcvi) = r_ops[ri].value:
                if Int(rcvi) < len(solver.m4.cvalues):
                    if (
                        not solver.m4.cvalues[Int(rcvi)].is_comptime
                        and not solver.m4.cvalues[Int(rcvi)].pval.__bool__()
                    ):
                        gp_fn_hits.clear()
                        break
    if len(gp_fn_hits) > 0:
        var gp_ops = _eval_call_args_to_operands(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_args,
            is_param_args=True,
        )
        var empty_r = List[CallOperand]()
        var os_gp = OverloadSet(
            cursor.scope,
            expr,
            CallSyntax.method_call,
            getitem_p_sym,
            eff_base_tid,
            TypeId.INVALID,
            solver.m4.push_decls(ImmSpan(gp_fn_hits)),
            False,
            DiagId.INVALID,
        )
        var gp_tok = solver.begin_trial(diag)
        var mgp = resolver.resolve_call(
            os_gp,
            ImmSpan(gp_ops),
            ImmSpan(empty_r),
            solver,
            dm,
            diag,
            span,
            is_speculative=True,
            rec_cv=rec_opt,
        )
        var gp_handled = False
        if mgp.success:
            solver.commit_trial(gp_tok, diag)
            gp_handled = True
        else:
            solver.rollback_trial(gp_tok, diag)
            if using_getitem_param:
                mgp = resolver.resolve_call(
                    os_gp,
                    ImmSpan(gp_ops),
                    ImmSpan(empty_r),
                    solver,
                    dm,
                    diag,
                    span,
                    is_speculative=False,
                    rec_cv=rec_opt,
                )
                return (True, mgp.value.copy())
        if gp_handled:
            var out_cv = _unwrap_ref_cvalue(
                mgp.value,
                dm,
                diag,
                solver,
                Optional[CValue](base_cv.copy()),
                mgp.selected_decl,
            )
            out_cv.type_id = resolve_type_projection_sema(
                subst_mojoc_base_type_params(
                    out_cv.type_id, base_cv.type_id, dm
                ),
                solver,
                dm,
                diag,
                span,
            )
            out_cv.type_id = _specialize_mojo_source_anytype_return(
                hooks,
                mgp.selected_decl,
                gp_ops,
                base_cv.type_id,
                out_cv.type_id,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                span,
            )
            if len(gp_ops) == 1 and (
                out_cv.type_id == dm.arenas.types.type_type()
                or _is_meta_type_val(dm, out_cv.type_id).or_else(TypeId.INVALID)
                == dm.arenas.types.type_type()
            ):
                var ebc = pre_align_param(
                    unwrap_struct_generator_type(dm, eff_base_tid),
                    dm.arenas.types,
                )
                if ebc.is_valid() and Int(ebc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(tl_sd_r, tl_psp) = dm.arenas.types.get(
                        ebc
                    ).kind:
                        var tl_sd = unwrap_import_decl_fast(dm, tl_sd_r)
                        if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                            tl_sd,
                            dm.arenas.decls,
                            dm.arenas.interner,
                            StdSymbolKind.type_list,
                        ):
                            var tlpv = dm.arenas.types.param_slice_view(tl_psp)
                            var vals_pe = tlpv[1] if len(tlpv) >= 2 else (
                                tlpv[0] if len(tlpv)
                                == 1 else ParamExprId.INVALID
                            )
                            var idx_ex = _extract_operand_pval_and_type(
                                gp_ops[0], solver.m4, dm.arenas.types
                            )
                            if vals_pe.is_valid() and idx_ex[0].__bool__():
                                var idx_pe = safe_intern_pvalue(
                                    dm, diag, idx_ex[0].value(), span
                                )
                                var pl_get = dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_list_get(
                                        vals_pe,
                                        idx_pe,
                                        dm.arenas.types.type_type(),
                                    )
                                )
                                var tp_tl = dm.arenas.types.intern(
                                    TypeKind.type_projection(
                                        TypeId.INVALID,
                                        DeclId.INVALID,
                                        pl_get,
                                    )
                                )
                                out_cv.type_id = dm.arenas.types.make_meta_type(
                                    tp_tl
                                )
                                out_cv.pval = Optional[PValue](
                                    PValue.type_val(tp_tl)
                                )
                                out_cv.is_comptime = True
            _record_expr(cursor, solver, expr, out_cv.type_id)
            var gp_sub_be = ExprId.INVALID
            if case .subscript(sb0, _) = (
                dm.files.asts[Int(cursor.ast_idx)].get_expr(expr).kind
            ):
                gp_sub_be = sb0
            var gp_sub_ae = List[ExprId](capacity=len(ast_args))
            for si in range(len(ast_args)):
                gp_sub_ae.append(ast_args[si].value)
            _apply_variadic_pack_index_origin(
                out_cv, base_cv, gp_sub_ae, cursor, dm
            )
            cursor.record_call_info(
                expr,
                build_resolved_call_info(
                    mgp.selected_decl,
                    TypeId.INVALID,
                    gp_sub_be,
                    gp_sub_ae,
                    out_cv,
                    dm,
                ),
            )
            return (True, out_cv^)

    if not for_write:
        if (
            not cursor.in_comptime_context
            and not cursor.in_uninstantiated_generic
        ):
            for ri in range(len(r_ops)):
                var arg_e = r_ops[ri].expr
                var is_ct_alias_arg = False
                if arg_e.is_valid() and _has_ast(cursor, dm):
                    var cur_ae = dm.files.asts[
                        Int(cursor.ast_idx)
                    ].unwrap_parens(arg_e)
                    for _ in range(8):
                        if not cur_ae.is_valid():
                            break
                        if _expr_is_unmaterialized_comptime_alias_ref(
                            cursor, dm, diag, solver, cur_ae, span
                        ):
                            is_ct_alias_arg = True
                            break
                        match dm.files.asts[Int(cursor.ast_idx)].get_expr(
                            cur_ae
                        ).kind:
                            case .subscript(sb_e, _):
                                cur_ae = dm.files.asts[
                                    Int(cursor.ast_idx)
                                ].unwrap_parens(sb_e)
                            case .attr_ref(ab_e, _, _):
                                cur_ae = dm.files.asts[
                                    Int(cursor.ast_idx)
                                ].unwrap_parens(ab_e)
                            case _:
                                break
                if is_ct_alias_arg:
                    if case .cvalue_idx(rcvi) = r_ops[ri].value:
                        if Int(rcvi) < len(solver.m4.cvalues):
                            var r_tid = solver.m4.cvalues[Int(rcvi)].type_id
                            if (
                                not _is_meta_type_val(dm, r_tid)
                                and _check_implicitly_copyable_type(
                                    r_tid, solver, dm, diag, span
                                )
                                == TriBool.no
                            ):
                                var did_nic = (
                                    _emit_comptime_non_implicitly_copyable_diag(
                                        r_tid, solver, dm, diag, span
                                    )
                                )
                                return (
                                    True,
                                    _poison_expr(
                                        cursor,
                                        solver,
                                        dm,
                                        expr,
                                        ExprDest.unguided(ExprContext.value),
                                        did_nic,
                                    ),
                                )
        if using_getitem_param and _is_concrete_op_struct_target(
            eff_base_tid, dm
        ):
            var any_dynamic_idx = False
            for ri in range(len(r_ops)):
                if case .cvalue_idx(rcvi) = r_ops[ri].value:
                    if Int(rcvi) < len(solver.m4.cvalues):
                        if (
                            not solver.m4.cvalues[Int(rcvi)].is_comptime
                            and not solver.m4.cvalues[Int(rcvi)].pval.__bool__()
                        ):
                            any_dynamic_idx = True
                            break
            if any_dynamic_idx:
                var setitem_sym2 = dm.arenas.interner.intern("__setitem__")
                var set_hits2 = _lookup_member_on_struct_or_trait(
                    eff_base_tid, setitem_sym2, solver, dm, diag, span
                )
                var did_gp_no_gi: DiagId
                if len(set_hits2) > 0:
                    did_gp_no_gi = diag.emit(
                        "not-subscriptable",
                        span,
                        String(
                            "'",
                            _diag_type_name(dm, eff_base_tid),
                            "' has '__setitem__' but no '__getitem__' method",
                        ),
                    )
                    diag.add_note(
                        did_gp_no_gi, span, "used in an expression here"
                    )
                else:
                    did_gp_no_gi = diag.emit(
                        "not-subscriptable",
                        span,
                        String(
                            "'",
                            _diag_type_name(dm, eff_base_tid),
                            (
                                "' has '__getitem_param__' but no '__getitem__'"
                                " method for dynamic subscripting"
                            ),
                        ),
                    )
                return (
                    True,
                    _poison_expr(
                        cursor,
                        solver,
                        dm,
                        expr,
                        ExprDest.unguided(ExprContext.value),
                        did_gp_no_gi,
                    ),
                )
        var res2 = resolver.resolve_call(
            os,
            ImmSpan(empty_p),
            ImmSpan(r_ops),
            solver,
            dm,
            diag,
            span,
            is_speculative=False,
        )
        return (
            True,
            _poison_expr(
                cursor,
                solver,
                dm,
                expr,
                ExprDest.unguided(ExprContext.value),
                res2.primary_diag,
            ),
        )
    return (
        False,
        CValue(
            base_cv.type_id, OriginId.INVALID, ValueCategory.rvalue, False, None
        ),
    )


def _is_assoc_type_kind(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var ac = pre_align_param(tid, dm.arenas.types)
    if not ac.is_valid() or Int(ac.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ac).kind:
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


def _resolve_alias_tid_from_pval(
    atid: TypeId,
    alias_pval: Optional[PValue],
    name_sym: UInt32,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    if alias_pval:
        match alias_pval.value():
            case .dtype_val(_):
                var ac_dt = pre_align_param(atid, dm.arenas.types)
                if not ac_dt.is_valid() or ac_dt == dm.arenas.types.type_type():
                    return dm.arenas.types.intern(TypeKind.dtype_type())
                if Int(ac_dt.raw) < Int(dm.arenas.types.count()):
                    if case .meta_type(mi_dt) = dm.arenas.types.get(ac_dt).kind:
                        return mi_dt
            case .struct_val(sv_t, _):
                var ac_sv = pre_align_param(atid, dm.arenas.types)
                if not ac_sv.is_valid() or ac_sv == dm.arenas.types.type_type():
                    if sv_t.is_valid():
                        return sv_t
                elif Int(ac_sv.raw) < Int(dm.arenas.types.count()):
                    if case .meta_type(mi_sv) = dm.arenas.types.get(ac_sv).kind:
                        return mi_sv
            case .int_val(_, iv_t):
                var ac_iv = pre_align_param(atid, dm.arenas.types)
                if not ac_iv.is_valid() or ac_iv == dm.arenas.types.type_type():
                    if iv_t.is_valid():
                        return iv_t
                elif Int(ac_iv.raw) < Int(dm.arenas.types.count()):
                    if case .meta_type(mi_iv) = dm.arenas.types.get(ac_iv).kind:
                        return mi_iv
            case .bool_val(_) | .float_val(_, _) | .string_val(_) | .enum_val(
                _, _, _
            ) | .origin_val(_):
                var ac_nv = pre_align_param(atid, dm.arenas.types)
                if ac_nv.is_valid() and Int(ac_nv.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(mi_nv) = dm.arenas.types.get(ac_nv).kind:
                        return mi_nv
            case _:
                pass
    if atid == dm.arenas.types.type_type() and alias_pval:
        if case .some(.symbolic_param_expr(_)) = alias_pval:
            var pv_tid = _pvalue_type_id(
                alias_pval.value(), solver, dm, diag, span
            )
            if pv_tid.is_valid() and pv_tid != dm.arenas.types.type_type():
                return pv_tid
            if dm.arenas.interner.resolve_ref(name_sym) == "length":
                return get_int_type_sema(solver, dm, diag, span)
    return atid


def _synthesize_member_param_decl_attr(
    hooks: InferHooks,
    d: DeclId,
    subst_base_tid: TypeId,
    expr: ExprId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> AnyValuePayload:
    """Shared member `param_decl` attribute synthesis for both meta and value bases.
    """
    var e = dm.arenas.decls.get_entry(d).copy()
    if not dm.arenas.decls.has_signature(d):
        try:
            _ = solver.materialize_decl_sig(dm, diag, d, span)
        except:
            pass
    var sig_ptid = dm.arenas.decls.get_signature(
        d
    ).type_id if dm.arenas.decls.has_signature(
        d
    ) else dm.arenas.types.type_type()
    if (
        e.source_kind == DeclOriginSource.mojo_source
        and _needs_ast_param_type_re_eval(sig_ptid, dm)
        and dm.arenas.decls.is_valid_id(e.parent_decl)
    ):
        var par_td = _unwrap_import_decl(dm, diag, e.parent_decl, span)
        if case .some(pref_p) = dm.decl_ast_ref.find(par_td):
            if dm.files.has_file(pref_p[0]):
                var p_ai = dm.files.entries[Int(pref_p[0].raw)].ast_idx
                if p_ai != 0xFFFF_FFFF and Int(p_ai) < len(dm.files.asts):
                    if case .type_decl(ptd_idx) = (
                        dm.files.asts[Int(p_ai)].get_stmt(pref_p[1]).kind
                    ):
                        var p_td_ast = dm.files.asts[Int(p_ai)].get_type_decl(
                            ptd_idx
                        )
                        var p_ps_ast = dm.files.asts[Int(p_ai)].view_params(
                            p_td_ast.params
                        )
                        var fn_ann_e = ExprId.INVALID
                        for pai in range(len(p_ps_ast)):
                            if p_ps_ast[pai].name_sym == e.name_sym:
                                var ptu = dm.files.asts[
                                    Int(p_ai)
                                ].unwrap_parens(p_ps_ast[pai].type_expr)
                                if ptu.is_valid():
                                    if case .fn_type(_) = (
                                        dm.files.asts[Int(p_ai)]
                                        .get_expr(ptu)
                                        .kind
                                    ):
                                        fn_ann_e = ptu
                                break
                        if fn_ann_e.is_valid():
                            var sv_fid_p = cursor.file_id
                            var sv_ast_p = cursor.ast_idx
                            var sv_sc_p = cursor.scope
                            var sv_enc_p = cursor.enclosing_type_decl
                            var p_sc = e.scope
                            if dm.arenas.decls.has_signature(par_td):
                                var pms = dm.arenas.decls.get_signature(
                                    par_td
                                ).members_scope
                                if pms.is_valid():
                                    p_sc = pms
                            cursor.file_id = pref_p[0]
                            cursor.ast_idx = p_ai
                            cursor.scope = p_sc
                            cursor.enclosing_type_decl = par_td
                            var _sp_p_diag = diag.begin_spec_scope()
                            var p_tok = solver.begin_trial(diag)
                            var rep_pt = _eval_type_expr(
                                hooks,
                                cursor,
                                cf_ctx,
                                solver,
                                dm,
                                diag,
                                fn_ann_e,
                                p_sc,
                            )
                            solver.rollback_trial(p_tok, diag)
                            diag.end_spec_scope_rollback(_sp_p_diag)
                            cursor.file_id = sv_fid_p
                            cursor.ast_idx = sv_ast_p
                            cursor.scope = sv_sc_p
                            cursor.enclosing_type_decl = sv_enc_p
                            if (
                                rep_pt.is_valid()
                                and not dm.arenas.types.is_error_type(rep_pt)
                            ):
                                sig_ptid = rep_pt
    if dm.arenas.decls.is_valid_id(e.parent_decl):
        var par_owner = _unwrap_import_decl(dm, diag, e.parent_decl, span)
        sig_ptid = _normalize_decl_param_index_to_decl(
            sig_ptid, par_owner, dm, target_depth=0
        )
        if dm.arenas.decls.is_valid_id(par_owner):
            var par_par = _unwrap_import_decl(
                dm, diag, dm.arenas.decls.get_entry(par_owner).parent_decl, span
            )
            if dm.arenas.decls.is_valid_id(par_par):
                sig_ptid = _normalize_decl_param_index_to_decl(
                    sig_ptid, par_par, dm, target_depth=1
                )
    var p_ct = pre_align_param(sig_ptid, dm.arenas.types)
    var is_type_p = _is_assoc_type_kind(dm, sig_ptid)
    var is_origin_p = False
    if p_ct.is_valid() and Int(p_ct.raw) < Int(dm.arenas.types.count()):
        if is_origin_struct_type(dm, p_ct):
            is_origin_p = True
        elif case .origin_type(_) = dm.arenas.types.get(p_ct).kind:
            is_origin_p = True
    if is_type_p:
        var p_self_t = dm.arenas.types.intern(TypeKind.param_decl_type(d))
        if subst_base_tid.is_valid():
            p_self_t = resolve_type_projection_sema(
                subst_mojoc_base_type_params(p_self_t, subst_base_tid, dm),
                solver,
                dm,
                diag,
                span,
            )
        var mt = dm.arenas.types.make_meta_type(p_self_t)
        _record_expr(cursor, solver, expr, mt)
        var cvi = solver.m4.push_cvalue(
            CValue(
                mt,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](PValue.type_val(p_self_t)),
            )
        )
        return AnyValuePayload.cvalue_idx(cvi)
    var p_oid = OriginId.INVALID
    var p_pval: Optional[PValue] = None
    if is_origin_p:
        var om_res = _resolve_member_origin_param_pval(
            d, subst_base_tid, p_ct, dm
        )
        p_oid = om_res[0]
        p_pval = om_res[1]
    else:
        var bound_pe_p = ParamExprId.INVALID
        if subst_base_tid.is_valid():
            var sb_c = pre_align_param(subst_base_tid, dm.arenas.types)
            if sb_c.is_valid() and Int(sb_c.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(sb_ri, _, _) = dm.arenas.types.get(sb_c).kind:
                    sb_c = pre_align_param(sb_ri, dm.arenas.types)
            if sb_c.is_valid() and Int(sb_c.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(sb_c).kind:
                    case .simd_type(sb_dt, sb_sz):
                        var pnm_sb = dm.arenas.interner.resolve_ref(e.name_sym)
                        if pnm_sb == "dtype":
                            bound_pe_p = sb_dt
                        elif pnm_sb == "size" or pnm_sb == "length":
                            bound_pe_p = sb_sz
                    case .struct_type(sb_sd_r, sb_psp_r):
                        var sb_psp = sb_psp_r
                        var sb_sd = _unwrap_import_decl_for_param_inf(
                            dm, diag, solver, sb_sd_r, span
                        )
                        if (
                            dm.arenas.decls.is_valid_id(sb_sd)
                            and dm.arenas.decls.has_signature(sb_sd)
                            and not sb_psp.is_empty()
                        ):
                            var sb_pds = dm.arenas.decls.decl_ids_view(
                                dm.arenas.decls.get_signature(sb_sd).param_decls
                            )
                            var sb_pv = dm.arenas.types.param_slice_view(sb_psp)
                            for sbi in range(len(sb_pds)):
                                var spdi = sb_pds[sbi]
                                if spdi == d or (
                                    dm.arenas.decls.is_valid_id(spdi)
                                    and dm.arenas.decls.get_entry(spdi).name_sym
                                    == e.name_sym
                                ):
                                    if sbi < len(sb_pv):
                                        bound_pe_p = sb_pv[sbi]
                                    break
                            if not bound_pe_p.is_valid():
                                var sb_psp_specs = (
                                    dm.arenas.decls.get_param_specs(sb_sd)
                                )
                                if not sb_psp_specs.is_empty():
                                    var spv_s = (
                                        dm.arenas.types.fn_param_slice_view(
                                            sb_psp_specs
                                        )
                                    )
                                    for sbi2 in range(len(spv_s)):
                                        if spv_s[
                                            sbi2
                                        ].name_sym == e.name_sym and sbi2 < len(
                                            sb_pv
                                        ):
                                            bound_pe_p = sb_pv[sbi2]
                                            break
                    case _:
                        pass
        var got_bound_pv = False
        if bound_pe_p.is_valid() and Int(bound_pe_p.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            bound_pe_p = resolve_mojo_source_alias_refs_in_pe(
                dm, diag, bound_pe_p
            )
            if case .some(dt_p) = extract_dtype_from_pe(dm, bound_pe_p):
                p_pval = Optional[PValue](PValue.dtype_val(dt_p))
                got_bound_pv = True
            elif case .value(bpv_p) = dm.arenas.param_exprs.nodes[
                Int(bound_pe_p.raw)
            ]:
                match bpv_p:
                    case .ellipsis_val():
                        pass
                    case _:
                        p_pval = Optional[PValue](bpv_p)
                        got_bound_pv = True
            else:
                var ev_bp = _eval_pe_preserving_budget(
                    bound_pe_p, solver, dm, diag, span
                )
                if ev_bp.kind == EvalOutcomeKind.folded:
                    p_pval = Optional[PValue](ev_bp.value)
                else:
                    p_pval = Optional[PValue](
                        PValue.symbolic_param_expr(bound_pe_p)
                    )
                got_bound_pv = True
        if not got_bound_pv:
            var pe_self = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(d, sig_ptid)
            )
            p_pval = Optional[PValue](PValue.symbolic_param_expr(pe_self))
    var base_pt = subst_mojoc_base_type_params(
        sig_ptid, subst_base_tid, dm
    ) if subst_base_tid.is_valid() else sig_ptid
    var rt_p = resolve_type_projection_sema(base_pt, solver, dm, diag, span)
    _record_expr(cursor, solver, expr, rt_p)
    var cvi = solver.m4.push_cvalue(
        CValue(rt_p, p_oid, ValueCategory.pvalue, True, p_pval)
    )
    return AnyValuePayload.cvalue_idx(cvi)


def _try_resolve_getattr_hook(
    hook_sym: UInt32,
    hook_fns: List[DeclId],
    eff_type: TypeId,
    str_op: CallOperand,
    pass_as_param: Bool,
    expr: ExprId,
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    if len(hook_fns) == 0:
        return None
    var resolver = OverloadResolver()
    var hook_os = OverloadSet(
        cursor.scope,
        expr,
        CallSyntax.method_call,
        hook_sym,
        eff_type,
        eff_type,
        solver.m4.push_decls(ImmSpan(hook_fns)),
        False,
        DiagId.INVALID,
    )
    var p_ops = List[CallOperand]()
    var r_ops = List[CallOperand]()
    if pass_as_param:
        p_ops.append(str_op.copy())
    else:
        r_ops.append(str_op.copy())
    var dtok = solver.begin_trial(diag)
    var gres = resolver.resolve_call(
        hook_os,
        ImmSpan(p_ops),
        ImmSpan(r_ops),
        solver,
        dm,
        diag,
        span,
        is_speculative=True,
    )
    if gres.success:
        solver.commit_trial(dtok, diag)
        var r_tid = resolve_type_projection_sema(
            gres.value.type_id, solver, dm, diag, span
        )
        _record_expr(cursor, solver, expr, r_tid)
        var out_cv = CValue(
            r_tid,
            gres.value.origin,
            gres.value.category,
            gres.value.is_comptime,
            gres.value.pval,
        )
        return AnyValuePayload.cvalue_idx(solver.m4.push_cvalue(out_cv^))
    solver.rollback_trial(dtok, diag)
    return None


def _synthesize_meta_attr_ref(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    meta_inner_in: TypeId,
    msym: UInt32,
) -> Optional[AnyValuePayload]:
    var span = _expr_span(cursor, dm, expr)
    var meta_inner = resolve_type_projection_sema(
        meta_inner_in, solver, dm, diag, span
    )
    var hits = _lookup_member_on_struct_or_trait(
        meta_inner, msym, solver, dm, diag, span
    )
    # Partial member alias (`Outer2[Int].M`, `Outer2.M`, `Pair2[Int].M`, `Outer.Alias`)
    var is_self_attr_base = False
    if _has_ast(cursor, dm) and expr.is_valid():
        ref ast_ma = dm.files.asts[Int(cursor.ast_idx)]
        if case .attr_ref(ab_e, _, _) = ast_ma.get_expr(expr).kind:
            var abu = ast_ma.unwrap_parens(ab_e)
            if abu.is_valid():
                var abk = ast_ma.get_expr(abu).kind
                if case .self_type_lit() = abk:
                    is_self_attr_base = True
                elif case .decl_ref(absym, _) = abk:
                    if absym == StringInterner.SYM_SELF_TYPE:
                        is_self_attr_base = True
                elif case .magic_call(ab_mk, _) = abk:
                    if ab_mk == AstMagicKind.magic_type_of:
                        is_self_attr_base = True
                elif case .call(ab_cal, _) = abk:
                    var ab_cu = ast_ma.unwrap_parens(ab_cal)
                    if ab_cu.is_valid():
                        if case .decl_ref(ab_cs, _) = (
                            ast_ma.get_expr(ab_cu).kind
                        ):
                            if (
                                dm.arenas.interner.resolve_ref(ab_cs)
                                == "type_of"
                            ):
                                is_self_attr_base = True
    if not is_self_attr_base:
        if case .some(st_tup) = _extract_struct_type_and_params(
            dm.arenas.types, meta_inner
        ):
            var outer_decl = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, st_tup[0], span
            )
            var pv = dm.arenas.types.param_slice_view(st_tup[1])
            var bound_exprs = List[ParamExprId](capacity=len(pv))
            for pi in range(len(pv)):
                bound_exprs.append(pv[pi])
            if dm.arenas.decls.is_valid_id(
                outer_decl
            ) and dm.arenas.decls.has_signature(outer_decl):
                var osig = dm.arenas.decls.get_signature(outer_decl).copy()
                var op_count = Int(osig.param_decls.count)
                if op_count > 0 and len(bound_exprs) < op_count:
                    for hi in range(len(hits)):
                        var hd = _unwrap_import_decl_for_param_inf(
                            dm, diag, solver, hits[hi], span
                        )
                        if (
                            dm.arenas.decls.is_valid_id(hd)
                            and dm.arenas.decls.get_entry(hd).kind
                            == DeclKind.alias_decl
                        ):
                            if not dm.arenas.decls.has_body(hd):
                                try:
                                    _ = dm.materialize_decl_body(diag, hd, span)
                                except:
                                    pass
                            var m_pe = ParamExprId.INVALID
                            if dm.arenas.decls.has_body(hd):
                                if case .some(cv_pv) = (
                                    dm.arenas.decls.get_body(hd).comptime_value
                                ):
                                    if case .symbolic_param_expr(spe) = cv_pv:
                                        m_pe = spe
                                    elif case .type_val(tv) = cv_pv:
                                        m_pe = dm.arenas.param_exprs.make_type(
                                            tv
                                        )
                                    elif case .singleton_val(tv) = cv_pv:
                                        m_pe = dm.arenas.param_exprs.make_type(
                                            tv
                                        )
                            var hd_has_own_params = False
                            if not dm.arenas.decls.has_signature(hd):
                                try:
                                    _ = solver.materialize_decl_sig(
                                        dm, diag, hd, span
                                    )
                                except:
                                    pass
                            if dm.arenas.decls.has_signature(hd):
                                var hsig = dm.arenas.decls.get_signature(
                                    hd
                                ).copy()
                                if not hsig.param_decls.is_empty():
                                    hd_has_own_params = True
                                elif hsig.type_id.is_valid():
                                    var hst = pre_align_param(
                                        hsig.type_id, dm.arenas.types
                                    )
                                    if hst.is_valid() and Int(hst.raw) < Int(
                                        dm.arenas.types.count()
                                    ):
                                        if case .generator_type(_, _, _) = (
                                            dm.arenas.types.get(hst).kind
                                        ):
                                            hd_has_own_params = True
                            var pma_res = resolve_partial_member_alias_sema(
                                outer_decl,
                                ImmSpan(bound_exprs),
                                msym,
                                m_pe,
                                False,
                                solver,
                                dm,
                                diag,
                                span,
                                member_has_own_params=hd_has_own_params,
                                member_decl=hd,
                            )
                            if pma_res.kind == EvalOutcomeKind.error_poisoned:
                                var ed = DiagId.INVALID
                                if case .error_pval(d) = pma_res.value:
                                    ed = d
                                if not ed.is_valid():
                                    ed = diag.emit(
                                        "comptime-eval-error",
                                        span,
                                        "invalid partial member alias",
                                    )
                                return AnyValuePayload.error_val(ed)
                            if m_pe.is_valid():
                                if hd_has_own_params:
                                    return build_parametric_member_alias_generator_cvalue(
                                        hd,
                                        meta_inner,
                                        outer_decl,
                                        bound_exprs,
                                        cursor,
                                        solver,
                                        dm,
                                        diag,
                                        expr,
                                        span,
                                    )
                                if pma_res.kind == EvalOutcomeKind.folded:
                                    if case .type_val(rtid) = pma_res.value:
                                        var mt = dm.arenas.types.make_meta_type(
                                            rtid
                                        )
                                        _record_expr(cursor, solver, expr, mt)
                                        var cvi = solver.m4.push_cvalue(
                                            CValue(
                                                mt,
                                                OriginId.INVALID,
                                                ValueCategory.pvalue,
                                                True,
                                                Optional[PValue](pma_res.value),
                                            )
                                        )
                                        return AnyValuePayload.cvalue_idx(cvi)
    var fn_hits = List[DeclId]()
    for i in range(len(hits)):
        var d = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, hits[i], span
        )
        if not dm.arenas.decls.is_valid_id(d):
            continue
        var e = dm.arenas.decls.get_entry(d).copy()
        if e.kind == DeclKind.enum_case_decl:
            cursor.record_attr_ref_decl(expr, d)
            if not dm.arenas.decls.has_signature(d):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, d, span)
                except:
                    pass
            if dm.arenas.decls.has_signature(d):
                var csig = dm.arenas.decls.get_signature(d).copy()
                var ctid = csig.type_id
                var ctid_inner = TypeId.INVALID
                if case .some(mi) = _is_meta_type_val(dm, ctid):
                    ctid_inner = mi
                var is_unit_case = (
                    ctid == meta_inner
                    or ctid_inner == meta_inner
                    or solver.unify(dm, ctid, meta_inner)
                    or (
                        ctid_inner.is_valid()
                        and solver.unify(dm, ctid_inner, meta_inner)
                    )
                )
                if is_unit_case:
                    var case_tag = UInt32(0)
                    var parent_ed = unwrap_import_decl_fast(dm, e.parent_decl)
                    if dm.arenas.decls.is_valid_id(parent_ed):
                        if not dm.arenas.decls.has_body(
                            parent_ed
                        ) and not dm.active_decls.contains(parent_ed):
                            try:
                                _ = dm.materialize_decl_body(
                                    diag, parent_ed, span
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_body(parent_ed):
                            var pch = dm.arenas.decls.decl_ids_view(
                                dm.arenas.decls.get_body(parent_ed).child_decls
                            )
                            var tag_i = 0
                            for pci in range(len(pch)):
                                if (
                                    dm.arenas.decls.is_valid_id(pch[pci])
                                    and dm.arenas.decls.get_entry(pch[pci]).kind
                                    == DeclKind.enum_case_decl
                                ):
                                    if pch[pci] == d:
                                        case_tag = UInt32(tag_i)
                                        break
                                    tag_i += 1
                    _record_expr(cursor, solver, expr, meta_inner)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            meta_inner,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](
                                PValue.enum_val(
                                    meta_inner, case_tag, SliceSpan.EMPTY
                                )
                            ),
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)
                # Payload enum case (`Result.Ok(v)`)
                var plain_m = _plain_fn_meta_idx(dm.arenas.types)
                var fn_t = dm.arenas.types.intern(
                    TypeKind.fn_type(
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        meta_inner,
                        plain_m,
                    )
                )
                if case .tuple_type(ptspan) = dm.arenas.types.get(
                    pre_align_param(ctid, dm.arenas.types)
                ).kind:
                    var ptspan_v = ptspan
                    var n_pt = Int(ptspan_v.count)
                    var fparams = List[FnParamSpec](capacity=n_pt)
                    for pi in range(n_pt):
                        var pt_i = dm.arenas.types.type_slice_view(ptspan_v)[pi]
                        var sub_pt = resolve_type_projection_sema(
                            subst_mojoc_base_type_params(pt_i, meta_inner, dm),
                            solver,
                            dm,
                            diag,
                            span,
                        )
                        fparams.append(
                            FnParamSpec(
                                0,
                                sub_pt,
                                ArgConvention.owned_var,
                                PassingKind.pos_or_kw,
                                False,
                                ParamExprId.INVALID,
                            )
                        )
                    fn_t = dm.arenas.types.intern(
                        TypeKind.fn_type(
                            SliceSpan.EMPTY,
                            dm.arenas.types.intern_fn_param_slice(
                                ImmSpan(fparams)
                            ),
                            meta_inner,
                            plain_m,
                        )
                    )
                _record_expr(cursor, solver, expr, fn_t)
                var cvi = solver.m4.push_cvalue(
                    CValue(
                        fn_t,
                        OriginId.INVALID,
                        ValueCategory.rvalue,
                        True,
                        None,
                    )
                )
                return AnyValuePayload.cvalue_idx(cvi)
        elif e.kind == DeclKind.param_decl:
            cursor.record_attr_ref_decl(expr, d)
            return _synthesize_member_param_decl_attr(
                hooks,
                d,
                meta_inner,
                expr,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                span,
            )
        elif e.kind == DeclKind.alias_decl:
            cursor.record_attr_ref_decl(expr, d)
            if not cursor.in_uvalue_probe:
                var unavail_ma = _get_unavailable_info(dm, d)
                if unavail_ma[0]:
                    _ = diag.emit(
                        "unavailable",
                        span,
                        unavail_ma[1],
                        DiagnosticSeverity.error,
                    )
                else:
                    var dep_ma = _get_deprecated_info(dm, d)
                    if dep_ma[0]:
                        _ = diag.emit(
                            "deprecated",
                            span,
                            dep_ma[1],
                            DiagnosticSeverity.warning,
                        )
            if not dm.arenas.decls.has_signature(d):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, d, span)
                except:
                    pass
            if (
                e.kind == DeclKind.alias_decl
                and not dm.arenas.decls.has_body(d)
                and not dm.active_decls.contains(d)
            ):
                try:
                    _ = dm.materialize_decl_body(diag, d, span)
                except:
                    pass
            if case .some(pma_av) = try_build_parametric_member_alias_for_type(
                d, meta_inner, cursor, solver, dm, diag, expr, span
            ):
                return pma_av
            var alias_pval = Optional[PValue](None)
            var is_abstract_trait_member = (
                dm.arenas.decls.is_valid_id(e.parent_decl)
                and dm.arenas.decls.get_entry(e.parent_decl).kind
                == DeclKind.trait_decl
                and not Bool(
                    _extract_struct_type_and_params(dm.arenas.types, meta_inner)
                )
            )
            if not is_abstract_trait_member and dm.arenas.decls.has_body(d):
                if case .some(cv) = dm.arenas.decls.get_body(d).comptime_value:
                    if case .type_val(tv) = cv:
                        var sub_tv = tv
                        if case .some(
                            mtup_cv
                        ) = _extract_struct_type_and_params(
                            dm.arenas.types, meta_inner
                        ):
                            sub_tv = _substitute_type_with_struct_and_fn(
                                sub_tv,
                                meta_inner,
                                mtup_cv[0],
                                mtup_cv[1],
                                d,
                                List[ParamExprId](),
                                dm,
                                diag,
                                span,
                                fn_scope_resolved=False,
                            )
                            sub_tv = resolve_type_projection_sema(
                                subst_mojoc_base_type_params(
                                    sub_tv, meta_inner, dm
                                ),
                                solver,
                                dm,
                                diag,
                                span,
                            )
                        var skip_anon_tv = False
                        var sub_tvc_0 = pre_align_param(sub_tv, dm.arenas.types)
                        if sub_tvc_0.is_valid() and Int(sub_tvc_0.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            var is_anon_tv_0 = False
                            match dm.arenas.types.get(sub_tvc_0).kind:
                                case .type_projection(_, tv_md_0, _):
                                    if not tv_md_0.is_valid():
                                        is_anon_tv_0 = True
                                case .generator_type(
                                    _, _, _
                                ) | .type_type() | .mlir_opaque_type(_):
                                    is_anon_tv_0 = True
                                case _:
                                    pass
                            if is_anon_tv_0 and dm.arenas.decls.has_signature(
                                d
                            ):
                                var d_st0 = pre_align_param(
                                    dm.arenas.decls.get_signature(d).type_id,
                                    dm.arenas.types,
                                )
                                if d_st0.is_valid() and Int(d_st0.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .meta_type(d_mi0) = (
                                        dm.arenas.types.get(d_st0).kind
                                    ):
                                        d_st0 = pre_align_param(
                                            d_mi0, dm.arenas.types
                                        )
                                if d_st0.is_valid() and Int(d_st0.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(d_st0).kind:
                                        case .trait_type(
                                            _
                                        ) | .trait_intersection(_):
                                            skip_anon_tv = True
                                        case _:
                                            pass
                        if not skip_anon_tv:
                            var mt = dm.arenas.types.make_meta_type(sub_tv)
                            _record_expr(cursor, solver, expr, mt)
                            var cvi = solver.m4.push_cvalue(
                                CValue(
                                    mt,
                                    OriginId.INVALID,
                                    ValueCategory.pvalue,
                                    True,
                                    Optional[PValue](PValue.type_val(sub_tv)),
                                )
                            )
                            return AnyValuePayload.cvalue_idx(cvi)
                    elif case .symbolic_param_expr(spe) = cv:
                        var _sp_tmp_ev_diag5 = diag.begin_spec_scope()
                        var ev = eval_param_expr_with_inliner(
                            spe,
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
                        diag.end_spec_scope_rollback(_sp_tmp_ev_diag5)
                        if ev.kind == EvalOutcomeKind.folded:
                            var skip_anon_ev = False
                            if case .type_val(tv) = ev.value:
                                var sub_tv = tv
                                if case .some(
                                    mtup_ev
                                ) = _extract_struct_type_and_params(
                                    dm.arenas.types, meta_inner
                                ):
                                    sub_tv = (
                                        _substitute_type_with_struct_and_fn(
                                            sub_tv,
                                            meta_inner,
                                            mtup_ev[0],
                                            mtup_ev[1],
                                            d,
                                            List[ParamExprId](),
                                            dm,
                                            diag,
                                            span,
                                            fn_scope_resolved=False,
                                        )
                                    )
                                    sub_tv = resolve_type_projection_sema(
                                        subst_mojoc_base_type_params(
                                            sub_tv, meta_inner, dm
                                        ),
                                        solver,
                                        dm,
                                        diag,
                                        span,
                                    )
                                var sub_evc_0 = pre_align_param(
                                    sub_tv, dm.arenas.types
                                )
                                if sub_evc_0.is_valid() and Int(
                                    sub_evc_0.raw
                                ) < Int(dm.arenas.types.count()):
                                    var is_anon_ev_0 = False
                                    match dm.arenas.types.get(sub_evc_0).kind:
                                        case .type_projection(_, ev_md_0, _):
                                            if not ev_md_0.is_valid():
                                                is_anon_ev_0 = True
                                        case .generator_type(
                                            _, _, _
                                        ) | .type_type() | .mlir_opaque_type(_):
                                            is_anon_ev_0 = True
                                        case _:
                                            pass
                                    if (
                                        is_anon_ev_0
                                        and dm.arenas.decls.has_signature(d)
                                    ):
                                        var d_st1 = pre_align_param(
                                            dm.arenas.decls.get_signature(
                                                d
                                            ).type_id,
                                            dm.arenas.types,
                                        )
                                        if d_st1.is_valid() and Int(
                                            d_st1.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .meta_type(d_mi1) = (
                                                dm.arenas.types.get(d_st1).kind
                                            ):
                                                d_st1 = pre_align_param(
                                                    d_mi1, dm.arenas.types
                                                )
                                        if d_st1.is_valid() and Int(
                                            d_st1.raw
                                        ) < Int(dm.arenas.types.count()):
                                            match dm.arenas.types.get(
                                                d_st1
                                            ).kind:
                                                case .trait_type(
                                                    _
                                                ) | .trait_intersection(_):
                                                    skip_anon_ev = True
                                                case _:
                                                    pass
                                if not skip_anon_ev:
                                    var mt = dm.arenas.types.make_meta_type(
                                        sub_tv
                                    )
                                    _record_expr(cursor, solver, expr, mt)
                                    var cvi = solver.m4.push_cvalue(
                                        CValue(
                                            mt,
                                            OriginId.INVALID,
                                            ValueCategory.pvalue,
                                            True,
                                            Optional[PValue](
                                                PValue.type_val(sub_tv)
                                            ),
                                        )
                                    )
                                    return AnyValuePayload.cvalue_idx(cvi)
                            if not skip_anon_ev:
                                alias_pval = Optional[PValue](ev.value)
                        else:
                            alias_pval = Optional[PValue](cv)
                    else:
                        alias_pval = Optional[PValue](cv)
            var sig_atid = dm.arenas.decls.get_signature(
                d
            ).type_id if dm.arenas.decls.has_signature(d) else TypeId.INVALID
            if sig_atid.is_valid() and not dm.arenas.types.is_error_type(
                sig_atid
            ):
                var sub_sig_t = sig_atid
                if case .some(mtup) = _extract_struct_type_and_params(
                    dm.arenas.types, meta_inner
                ):
                    sub_sig_t = _substitute_type_with_struct_and_fn(
                        sub_sig_t,
                        meta_inner,
                        mtup[0],
                        mtup[1],
                        d,
                        List[ParamExprId](),
                        dm,
                        diag,
                        span,
                        fn_scope_resolved=False,
                    )
                var atid = resolve_type_projection_sema(
                    subst_mojoc_base_type_params(sub_sig_t, meta_inner, dm),
                    solver,
                    dm,
                    diag,
                    span,
                )
                var is_assoc_type = _is_assoc_type_kind(dm, atid)
                var alias_needs_synth = not alias_pval
                if not alias_needs_synth:
                    if case .some(.symbolic_param_expr(_)) = alias_pval:
                        alias_needs_synth = True
                    elif case .some(.type_val(ap_tv)) = alias_pval:
                        if _needs_ast_param_type_re_eval(ap_tv, dm):
                            alias_needs_synth = True
                if alias_needs_synth and (
                    is_assoc_type
                    or e.source_kind == DeclOriginSource.mojo_source
                ):
                    if e.source_kind == DeclOriginSource.mojo_source and (
                        not dm.arenas.decls.has_body(d)
                        or dm.arenas.decls.get_body(d).init_expr.is_valid()
                    ):
                        if case .some(acv) = _synthesize_mojo_source_alias_decl(
                            hooks,
                            d,
                            meta_inner,
                            cursor,
                            cf_ctx,
                            solver,
                            dm,
                            diag,
                            span,
                        ):
                            if is_assoc_type and acv.pval.__bool__():
                                var keep_assoc_decl_proj = False
                                var acv_tv_chk = TypeId.INVALID
                                var acv_is_anon_proj = False
                                if case .some(.type_val(acv_tv)) = acv.pval:
                                    acv_tv_chk = acv_tv
                                elif case .some(
                                    .symbolic_param_expr(acv_spe)
                                ) = acv.pval:
                                    if acv_spe.is_valid() and Int(
                                        acv_spe.raw
                                    ) < len(dm.arenas.param_exprs.nodes):
                                        if case .downcast(_, _) = (
                                            dm.arenas.param_exprs.nodes[
                                                Int(acv_spe.raw)
                                            ]
                                        ):
                                            acv_is_anon_proj = True
                                    var acv_t0 = pre_align_param(
                                        acv.type_id, dm.arenas.types
                                    )
                                    if acv_t0.is_valid() and Int(
                                        acv_t0.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .meta_type(acv_m0) = (
                                            dm.arenas.types.get(acv_t0).kind
                                        ):
                                            acv_tv_chk = acv_m0
                                        else:
                                            acv_tv_chk = acv_t0
                                if acv_tv_chk.is_valid():
                                    var acv_tvc = pre_align_param(
                                        acv_tv_chk, dm.arenas.types
                                    )
                                    if acv_tvc.is_valid() and Int(
                                        acv_tvc.raw
                                    ) < Int(dm.arenas.types.count()):
                                        match dm.arenas.types.get(acv_tvc).kind:
                                            case .type_projection(_, acv_md, _):
                                                if not acv_md.is_valid():
                                                    acv_is_anon_proj = True
                                            case .generator_type(
                                                _, _, _
                                            ) | .type_type() | .mlir_opaque_type(
                                                _
                                            ):
                                                acv_is_anon_proj = True
                                            case _:
                                                pass
                                if acv_is_anon_proj and atid.is_valid():
                                    var at_chk = pre_align_param(
                                        atid, dm.arenas.types
                                    )
                                    if at_chk.is_valid() and Int(
                                        at_chk.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .meta_type(at_mi) = (
                                            dm.arenas.types.get(at_chk).kind
                                        ):
                                            at_chk = pre_align_param(
                                                at_mi, dm.arenas.types
                                            )
                                    if at_chk.is_valid() and Int(
                                        at_chk.raw
                                    ) < Int(dm.arenas.types.count()):
                                        match dm.arenas.types.get(at_chk).kind:
                                            case .trait_type(
                                                _
                                            ) | .trait_intersection(_):
                                                keep_assoc_decl_proj = True
                                            case _:
                                                pass
                                if not keep_assoc_decl_proj:
                                    _record_expr(
                                        cursor, solver, expr, acv.type_id
                                    )
                                    var cvi = solver.m4.push_cvalue(acv.copy())
                                    return AnyValuePayload.cvalue_idx(cvi)
                            else:
                                var acv_is_mlir_def = False
                                var acv_tc = pre_align_param(
                                    acv.type_id, dm.arenas.types
                                )
                                if acv_tc.is_valid() and Int(acv_tc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .mlir_deferred_type(_) = (
                                        dm.arenas.types.get(acv_tc).kind
                                    ):
                                        acv_is_mlir_def = True
                                var acv_is_opaque_assoc = False
                                if is_assoc_type and atid.is_valid():
                                    var acv_in_c = acv_tc
                                    if acv_in_c.is_valid() and Int(
                                        acv_in_c.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .meta_type(acv_mi2) = (
                                            dm.arenas.types.get(acv_in_c).kind
                                        ):
                                            acv_in_c = pre_align_param(
                                                acv_mi2, dm.arenas.types
                                            )
                                    var acv_unhelpful = (
                                        not acv_in_c.is_valid()
                                        or acv_in_c
                                        == dm.arenas.types.type_type()
                                    )
                                    if not acv_unhelpful and Int(
                                        acv_in_c.raw
                                    ) < Int(dm.arenas.types.count()):
                                        match dm.arenas.types.get(
                                            acv_in_c
                                        ).kind:
                                            case .generator_type(
                                                _, _, _
                                            ) | .mlir_opaque_type(_):
                                                acv_unhelpful = True
                                            case _:
                                                pass
                                    if acv_unhelpful:
                                        var at_chk2 = pre_align_param(
                                            atid, dm.arenas.types
                                        )
                                        if at_chk2.is_valid() and Int(
                                            at_chk2.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .meta_type(at_mi2) = (
                                                dm.arenas.types.get(
                                                    at_chk2
                                                ).kind
                                            ):
                                                at_chk2 = pre_align_param(
                                                    at_mi2, dm.arenas.types
                                                )
                                        if at_chk2.is_valid() and Int(
                                            at_chk2.raw
                                        ) < Int(dm.arenas.types.count()):
                                            match dm.arenas.types.get(
                                                at_chk2
                                            ).kind:
                                                case .trait_type(
                                                    _
                                                ) | .trait_intersection(_):
                                                    acv_is_opaque_assoc = True
                                                case _:
                                                    pass
                                if acv.pval and not acv_is_opaque_assoc:
                                    alias_pval = acv.pval
                                if (
                                    acv.type_id.is_valid()
                                    and not dm.arenas.types.is_error_type(
                                        acv.type_id
                                    )
                                    and not acv_is_mlir_def
                                    and not acv_is_opaque_assoc
                                ):
                                    atid = acv.type_id
                        else:
                            var eff_proj_base_t = meta_inner
                            var mc_pbt = pre_align_param(
                                meta_inner, dm.arenas.types
                            )
                            if mc_pbt.is_valid() and Int(mc_pbt.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .trait_type(tr_pbt) = (
                                    dm.arenas.types.get(mc_pbt).kind
                                ):
                                    if tr_pbt.is_valid() and Int(
                                        tr_pbt.raw
                                    ) < Int(dm.arenas.traits.count()):
                                        var td_pbt = unwrap_import_decl_fast(
                                            dm,
                                            dm.arenas.traits.get(tr_pbt).decl,
                                        )
                                        if dm.arenas.decls.is_valid_id(
                                            td_pbt
                                        ) and dm.arenas.decls.has_signature(
                                            td_pbt
                                        ):
                                            var tsc_pbt = (
                                                dm.arenas.decls.get_signature(
                                                    td_pbt
                                                ).members_scope
                                            )
                                            if tsc_pbt.is_valid():
                                                var sh_pbt = dm.arenas.scopes.lookup_local(
                                                    tsc_pbt,
                                                    StringInterner.SYM_SELF_TYPE,
                                                )
                                                if (
                                                    len(sh_pbt) > 0
                                                    and dm.arenas.decls.is_valid_id(
                                                        sh_pbt[0]
                                                    )
                                                    and dm.arenas.decls.get_entry(
                                                        sh_pbt[0]
                                                    ).kind
                                                    == DeclKind.param_decl
                                                ):
                                                    eff_proj_base_t = dm.arenas.types.intern(
                                                        TypeKind.param_decl_type(
                                                            sh_pbt[0]
                                                        )
                                                    )
                            var proj_try_t = dm.arenas.types.intern(
                                TypeKind.type_projection(
                                    eff_proj_base_t, d, ParamExprId.INVALID
                                )
                            )
                            var proj_ev_t = resolve_type_projection_sema(
                                resolve_mojo_source_struct_type_projection(
                                    proj_try_t, dm, diag
                                ),
                                solver,
                                dm,
                                diag,
                                span,
                            )
                            if (
                                proj_ev_t.is_valid()
                                and proj_ev_t != proj_try_t
                                and proj_ev_t != dm.arenas.types.type_type()
                                and not dm.arenas.types.is_error_type(proj_ev_t)
                            ):
                                var mt_pe = dm.arenas.types.make_meta_type(
                                    proj_ev_t
                                )
                                _record_expr(cursor, solver, expr, mt_pe)
                                var cvi_pe = solver.m4.push_cvalue(
                                    CValue(
                                        mt_pe,
                                        OriginId.INVALID,
                                        ValueCategory.pvalue,
                                        True,
                                        Optional[PValue](
                                            PValue.type_val(proj_ev_t)
                                        ),
                                    )
                                )
                                return AnyValuePayload.cvalue_idx(cvi_pe)
                if is_assoc_type and alias_needs_synth:
                    var atid_c_a = pre_align_param(atid, dm.arenas.types)
                    var resolved_sig_in = TypeId.INVALID
                    if atid_c_a.is_valid() and Int(atid_c_a.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(atid_c_a).kind:
                            case .meta_type(mi_sig):
                                var mic_sig = pre_align_param(
                                    mi_sig, dm.arenas.types
                                )
                                if mic_sig.is_valid() and Int(
                                    mic_sig.raw
                                ) < Int(dm.arenas.types.count()):
                                    match dm.arenas.types.get(mic_sig).kind:
                                        case (
                                            .pointer_type(_, _, _)
                                            | .ref_type(_, _, _)
                                            | .mlir_opaque_type(_)
                                        ):
                                            resolved_sig_in = mic_sig
                                        case _:
                                            pass
                            case (
                                .pointer_type(_, _, _)
                                | .ref_type(_, _, _)
                                | .mlir_opaque_type(_)
                            ):
                                resolved_sig_in = atid_c_a
                            case _:
                                pass
                    if resolved_sig_in.is_valid():
                        var mt_sig = dm.arenas.types.make_meta_type(
                            resolved_sig_in
                        )
                        _record_expr(cursor, solver, expr, mt_sig)
                        var cvi_sig = solver.m4.push_cvalue(
                            CValue(
                                mt_sig,
                                OriginId.INVALID,
                                ValueCategory.pvalue,
                                True,
                                Optional[PValue](
                                    PValue.type_val(resolved_sig_in)
                                ),
                            )
                        )
                        return AnyValuePayload.cvalue_idx(cvi_sig)
                    var eff_proj_base = meta_inner
                    var mc_pb = pre_align_param(meta_inner, dm.arenas.types)
                    if mc_pb.is_valid() and Int(mc_pb.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .trait_type(tr_pb) = dm.arenas.types.get(
                            mc_pb
                        ).kind:
                            if tr_pb.is_valid() and Int(tr_pb.raw) < Int(
                                dm.arenas.traits.count()
                            ):
                                var td_pb = unwrap_import_decl_fast(
                                    dm, dm.arenas.traits.get(tr_pb).decl
                                )
                                if dm.arenas.decls.is_valid_id(
                                    td_pb
                                ) and dm.arenas.decls.has_signature(td_pb):
                                    var tsc_pb = dm.arenas.decls.get_signature(
                                        td_pb
                                    ).members_scope
                                    if tsc_pb.is_valid():
                                        var sh_pb = (
                                            dm.arenas.scopes.lookup_local(
                                                tsc_pb,
                                                StringInterner.SYM_SELF_TYPE,
                                            )
                                        )
                                        if (
                                            len(sh_pb) > 0
                                            and dm.arenas.decls.is_valid_id(
                                                sh_pb[0]
                                            )
                                            and dm.arenas.decls.get_entry(
                                                sh_pb[0]
                                            ).kind
                                            == DeclKind.param_decl
                                        ):
                                            eff_proj_base = (
                                                dm.arenas.types.intern(
                                                    TypeKind.param_decl_type(
                                                        sh_pb[0]
                                                    )
                                                )
                                            )
                    var proj_t = dm.arenas.types.intern(
                        TypeKind.type_projection(
                            eff_proj_base, d, ParamExprId.INVALID
                        )
                    )
                    var mt = dm.arenas.types.make_meta_type(proj_t)
                    _record_expr(cursor, solver, expr, mt)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            mt,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](PValue.type_val(proj_t)),
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)
                if not alias_pval:
                    var mc = pre_align_param(meta_inner, dm.arenas.types)
                    if mc.is_valid() and Int(mc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        var b_pe = ParamExprId.INVALID
                        match dm.arenas.types.get(mc).kind:
                            case .param_decl_type(b_pd):
                                var b_pd_c = b_pd
                                b_pe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_decl_ref(
                                        b_pd_c, meta_inner
                                    )
                                )
                            case .param_index_type(b_dp, b_ix):
                                var b_dp_c = b_dp
                                var b_ix_c = b_ix
                                b_pe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_index_ref(
                                        b_dp_c, b_ix_c, meta_inner
                                    )
                                )
                            case .type_projection(_, _, b_pe_in):
                                b_pe = b_pe_in
                            case .struct_type(_, mc_psp_s):
                                if (
                                    not mc_psp_s.is_empty()
                                    and is_symbolic_or_deferred_type(dm, mc)
                                ):
                                    b_pe = dm.arenas.param_exprs.make_type(mc)
                            case _:
                                pass
                        if b_pe.is_valid():
                            var m_pe = dm.arenas.param_exprs.intern(
                                ParamExprNode.struct_extract_named(
                                    b_pe, msym, atid
                                )
                            )
                            m_pe = resolve_mojo_source_alias_refs_in_pe(
                                dm, diag, m_pe
                            )
                            if m_pe.is_valid() and Int(m_pe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .value(mpv_e) = (
                                    dm.arenas.param_exprs.nodes[Int(m_pe.raw)]
                                ):
                                    alias_pval = Optional[PValue](mpv_e)
                                else:
                                    alias_pval = Optional[PValue](
                                        PValue.symbolic_param_expr(m_pe)
                                    )
                            else:
                                alias_pval = Optional[PValue](
                                    PValue.symbolic_param_expr(m_pe)
                                )
                        elif not is_assoc_type and atid.is_valid():
                            # Concrete struct comptime constant (`DType.int32`,
                            # `AddressSpace.GENERIC`, `Ordering.acquire`):
                            # never stamp opaque `param_decl_ref(d)` on Mojo-source
                            # non-std or parameterized structs (e.g. `PMode[1].A`)
                            # because Phase 4 evaluates them to concrete `struct_val`.
                            var allow_pdr_fb = (
                                e.source_kind != DeclOriginSource.mojo_source
                            )
                            var is_std_dtype_const = False
                            if case .struct_type(mc_sd_r, mc_psp) = (
                                dm.arenas.types.get(mc).kind
                            ):
                                if mc_psp.is_empty() and dm.is_std_package_decl(
                                    d
                                ):
                                    allow_pdr_fb = True
                                    var mc_sd = (
                                        _unwrap_import_decl_for_param_inf(
                                            dm, diag, solver, mc_sd_r, span
                                        )
                                    )
                                    if dm.arenas.std_symbols.is_kind(
                                        mc_sd, StdSymbolKind.dtype
                                    ):
                                        is_std_dtype_const = True
                            if is_std_dtype_const:
                                if case .some(dt_code_m) = (
                                    parse_kgen_dtype_constant_code(
                                        dm.arenas.interner.resolve_ref(msym)
                                    )
                                ):
                                    alias_pval = Optional[PValue](
                                        PValue.dtype_val(dt_code_m)
                                    )
                                    atid = meta_inner
                            if not alias_pval and allow_pdr_fb:
                                var d_pe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_decl_ref(d, atid)
                                )
                                alias_pval = Optional[PValue](
                                    PValue.symbolic_param_expr(d_pe)
                                )
                atid = _resolve_alias_tid_from_pval(
                    atid, alias_pval, e.name_sym, solver, dm, diag, span
                )
                # Preserve `struct DType` for `DType.float32` / `.float32` even
                # when Phase 4 already cached `comptime_value = PValue.dtype_val(...)`
                # (matching the non-cached path at line 2985 above).
                if case .some(.dtype_val(_)) = alias_pval:
                    var mc_dt = pre_align_param(meta_inner, dm.arenas.types)
                    if mc_dt.is_valid() and Int(mc_dt.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(mc_sd_dt, mc_psp_dt) = (
                            dm.arenas.types.get(mc_dt).kind
                        ):
                            if mc_psp_dt.is_empty():
                                var mcd_u = unwrap_import_decl_fast(
                                    dm, mc_sd_dt
                                )
                                if dm.arenas.std_symbols.is_kind(
                                    mcd_u, StdSymbolKind.dtype
                                ):
                                    atid = meta_inner
                if not alias_pval and atid.is_valid():
                    var atc_pv = pre_align_param(atid, dm.arenas.types)
                    if atc_pv.is_valid() and Int(atc_pv.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .meta_type(mt_apv) = dm.arenas.types.get(
                            atc_pv
                        ).kind:
                            if (
                                mt_apv.is_valid()
                                and not dm.arenas.types.is_error_type(mt_apv)
                            ):
                                alias_pval = Optional[PValue](
                                    PValue.type_val(mt_apv)
                                )
                _record_expr(cursor, solver, expr, atid)
                var cvi = solver.m4.push_cvalue(
                    CValue(
                        atid,
                        OriginId.INVALID,
                        ValueCategory.pvalue,
                        True,
                        alias_pval,
                    )
                )
                return AnyValuePayload.cvalue_idx(cvi)
            elif (
                e.kind == DeclKind.alias_decl
                and e.source_kind == DeclOriginSource.mojo_source
            ):
                if case .some(acv) = _synthesize_mojo_source_alias_decl(
                    hooks, d, meta_inner, cursor, cf_ctx, solver, dm, diag, span
                ):
                    var acv_out = acv.copy()
                    if (
                        not acv_out.pval
                        and acv_out.type_id.is_valid()
                        and not dm.arenas.types.is_error_type(acv_out.type_id)
                        and dm.is_std_package_decl(d)
                    ):
                        var mc2 = pre_align_param(meta_inner, dm.arenas.types)
                        if mc2.is_valid() and Int(mc2.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(mc2_sd_r, mc2_psp) = (
                                dm.arenas.types.get(mc2).kind
                            ):
                                if mc2_psp.is_empty():
                                    var mc2_sd = (
                                        _unwrap_import_decl_for_param_inf(
                                            dm, diag, solver, mc2_sd_r, span
                                        )
                                    )
                                    if dm.arenas.std_symbols.is_kind(
                                        mc2_sd, StdSymbolKind.dtype
                                    ):
                                        if case .some(dt_code_m2) = (
                                            parse_kgen_dtype_constant_code(
                                                dm.arenas.interner.resolve_ref(
                                                    msym
                                                )
                                            )
                                        ):
                                            acv_out.pval = Optional[PValue](
                                                PValue.dtype_val(dt_code_m2)
                                            )
                                            acv_out.is_comptime = True
                                    if not acv_out.pval:
                                        var d_pe2 = (
                                            dm.arenas.param_exprs.intern(
                                                ParamExprNode.param_decl_ref(
                                                    d, acv_out.type_id
                                                )
                                            )
                                        )
                                        acv_out.pval = Optional[PValue](
                                            PValue.symbolic_param_expr(d_pe2)
                                        )
                                        acv_out.is_comptime = True
                    _record_expr(cursor, solver, expr, acv_out.type_id)
                    var cvi = solver.m4.push_cvalue(acv_out^)
                    return AnyValuePayload.cvalue_idx(cvi)
        elif e.kind == DeclKind.fn_decl:
            fn_hits.append(d)
    if len(fn_hits) > 0:
        return _wrap_overloads_as_uvalue(
            solver,
            cursor.scope,
            expr,
            CallSyntax.method_call,
            msym,
            meta_inner,
            TypeId.INVALID,
            fn_hits,
        )

    # `F.__call__` on a callable-bounded type parameter (`F: def(...) -> R`
    # or `F: Trait & def(...) -> R`): unbound thin method `def(self: F, *args) thin -> R`.
    if msym == StringInterner.SYM_CALL:
        var mi_c_call = pre_align_param(meta_inner, dm.arenas.types)
        if mi_c_call.is_valid() and Int(mi_c_call.raw) < Int(
            dm.arenas.types.count()
        ):
            var call_bound_t = TypeId.INVALID
            if case .param_decl_type(cb_pd) = dm.arenas.types.get(
                mi_c_call
            ).kind:
                var cb_pdu = unwrap_import_decl_fast(dm, cb_pd)
                if dm.arenas.decls.is_valid_id(
                    cb_pdu
                ) and dm.arenas.decls.has_signature(cb_pdu):
                    call_bound_t = pre_align_param(
                        dm.arenas.decls.get_signature(cb_pdu).type_id,
                        dm.arenas.types,
                    )
            if call_bound_t.is_valid() and Int(call_bound_t.raw) < Int(
                dm.arenas.types.count()
            ):
                var call_fn_tid = _unwrap_closure_trait_fn_type_or_synth(
                    dm, call_bound_t
                ).or_else(TypeId.INVALID)
                if call_fn_tid.is_valid():
                    if case .fn_type(c_ps, c_aspan, c_rt, c_midx) = (
                        dm.arenas.types.get(call_fn_tid).kind
                    ):
                        var c_ps_c = c_ps
                        var c_aspan_c = c_aspan
                        var c_rt_c = c_rt
                        var c_m_old = dm.arenas.types.fn_metadata(c_midx)
                        var av_old = dm.arenas.types.fn_param_slice_view(
                            c_aspan_c
                        )
                        var new_args = List[FnParamSpec](
                            capacity=len(av_old) + 1
                        )
                        new_args.append(
                            FnParamSpec(
                                StringInterner.SYM_SELF,
                                meta_inner,
                                ArgConvention.imm,
                                PassingKind.pos_or_kw,
                                False,
                                ParamExprId.INVALID,
                            )
                        )
                        for ai_c in range(len(av_old)):
                            new_args.append(av_old[ai_c])
                        var c_m_new = c_m_old
                        c_m_new.is_thin = True
                        var new_midx_c = dm.arenas.types.intern_fn_metadata(
                            c_m_new
                        )
                        var new_aspan_c = dm.arenas.types.intern_fn_param_slice(
                            ImmSpan(new_args)
                        )
                        var ub_fn_t = dm.arenas.types.intern(
                            TypeKind.fn_type(
                                c_ps_c, new_aspan_c, c_rt_c, new_midx_c
                            )
                        )
                        _record_expr(cursor, solver, expr, ub_fn_t)
                        var cvi_c = solver.m4.push_cvalue(
                            CValue(
                                ub_fn_t,
                                OriginId.INVALID,
                                ValueCategory.pvalue,
                                True,
                                None,
                            )
                        )
                        return AnyValuePayload.cvalue_idx(cvi_c)

    # Fallback for `EnumLike` cases on meta_inner (`Optional.None`, `Optional.Some`)
    var meta_c = pre_align_param(meta_inner, dm.arenas.types)
    if meta_c.is_valid() and Int(meta_c.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(msd_r, mpspan) = dm.arenas.types.get(meta_c).kind:
            var mpspan_v = mpspan
            var mname = dm.arenas.interner.resolve_ref(msym)
            var msd = unwrap_import_decl_fast(dm, msd_r)
            var msk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                msd, dm.arenas.decls, dm.arenas.interner
            )
            var is_some_m = (
                msym == StringInterner.SYM_SOME_LOWER
                or StdSymbols.classify_sym(msym, dm.arenas.interner)[0]
                == StdSymbolKind.some
            )
            var is_none_m = (
                msym == StringInterner.SYM_NONE_LOWER or mname == "None"
            )
            if StdSymbols.is_optional_kind(msk) and (is_none_m or is_some_m):
                if is_none_m:
                    _record_expr(cursor, solver, expr, meta_inner)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            meta_inner,
                            OriginId.INVALID,
                            ValueCategory.rvalue,
                            True,
                            None,
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)
                var elem_t = get_int_type_sema(solver, dm, diag, span)
                var pv = dm.arenas.types.param_slice_view(mpspan_v)
                if len(pv) > 0:
                    var p0 = unwrap_upcast_downcast_pe(dm, pv[0])
                    if p0.is_valid() and Int(p0.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(p0.raw)]:
                            case .value(v0):
                                if case .type_val(et) = v0:
                                    elem_t = et
                            case .type_param(et, _):
                                elem_t = et
                            case .param_decl_ref(pd_et, _):
                                elem_t = dm.arenas.types.intern(
                                    TypeKind.param_decl_type(pd_et)
                                )
                            case .param_index_ref(d_et, i_et, _):
                                elem_t = dm.arenas.types.intern(
                                    TypeKind.param_index_type(d_et, i_et)
                                )
                            case _:
                                pass
                var fparams: List[FnParamSpec] = [
                    FnParamSpec(
                        0,
                        elem_t,
                        ArgConvention.owned_var,
                        PassingKind.pos_or_kw,
                        False,
                        ParamExprId.INVALID,
                    )
                ]
                var plain_m2 = _plain_fn_meta_idx(dm.arenas.types)
                var fn_t = dm.arenas.types.intern(
                    TypeKind.fn_type(
                        SliceSpan.EMPTY,
                        dm.arenas.types.intern_fn_param_slice(ImmSpan(fparams)),
                        meta_inner,
                        plain_m2,
                    )
                )
                _record_expr(cursor, solver, expr, fn_t)
                var cvi = solver.m4.push_cvalue(
                    CValue(
                        fn_t,
                        OriginId.INVALID,
                        ValueCategory.rvalue,
                        True,
                        None,
                    )
                )
                return AnyValuePayload.cvalue_idx(cvi)
    return None


def _synthesize_attr_ref(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_e: ExprId,
    msym: UInt32,
) -> AnyValuePayload:
    var span = _expr_span(cursor, dm, expr)
    var base_av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, base_e)
    if case .error_val(_) = base_av:
        return base_av
    if case .uvalue(uv) = base_av:
        if case .inferred_base_attr_ref(_) = uv:
            # Preserve `InferredBaseAttrRefUValue` upward (`05` §3.1:366)
            return AnyValuePayload.uvalue(UValue.inferred_base_attr_ref(expr))

    var base_cv = hooks.coerce_to_dest(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        base_av,
        base_e,
        ExprDest.unguided(ExprContext.value),
    )
    if base_cv.type_id.is_valid() and not dm.arenas.types.is_error_type(
        base_cv.type_id
    ):
        base_cv.type_id = unwrap_struct_generator_type(dm, base_cv.type_id)
    if dm.arenas.types.is_error_type(base_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(base_cv.type_id).kind:
            ed = d
        if not ed.is_valid():
            ed = diag.emit(
                "invalid-expr",
                span,
                "invalid base expression in member access",
            )
        return AnyValuePayload.error_val(ed)

    # M11 completion recovery: partial `foo.<cursor>` (`msym == SYM_EMPTY`).
    # Base has already been synthesized/coerced above; record its TypeId/CValue
    # on `Phase3TypedInfo` for member completion and suppress `[undefined-member]`.
    if msym == StringInterner.SYM_EMPTY:
        _record_expr(cursor, solver, base_e, base_cv.type_id)
        cursor.record_expr_cvalue(base_e, base_cv)
        var parse_did = DiagId.INTERNAL_FALLBACK
        if _has_ast(cursor, dm):
            var p_did = dm.files.asts[Int(cursor.ast_idx)].partial_expr_diag(
                expr
            )
            if p_did.is_valid():
                parse_did = p_did
        var err_tid = dm.arenas.types.make_error_type(parse_did)
        _record_expr(cursor, solver, expr, err_tid)
        if cursor.file_id.is_valid() and expr.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
        return AnyValuePayload.error_val(parse_did)

    # 0. Module member access (`warp.sum`, `pkg.submod.fn`)
    var base_mc = pre_align_param(base_cv.type_id, dm.arenas.types)
    if base_mc.is_valid() and Int(base_mc.raw) < Int(dm.arenas.types.count()):
        if case .module_type(base_mod_ref) = dm.arenas.types.get(base_mc).kind:
            if case .some(mod_av) = resolve_module_attr_access(
                cursor,
                solver,
                dm,
                diag,
                expr,
                base_mod_ref,
                base_cv,
                msym,
                span,
            ):
                return mod_av

    # 0b. `TypeList.length` / variadic param `.length` -> `Int`
    if dm.arenas.interner.resolve_ref(msym) == "length":
        var is_tl_base = is_typelist_type(dm, base_cv.type_id)
        if not is_tl_base:
            var b_mc2 = pre_align_param(base_cv.type_id, dm.arenas.types)
            if b_mc2.is_valid() and Int(b_mc2.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(b_mc2).kind:
                    case .param_list_type(_):
                        is_tl_base = True
                    case .param_decl_type(pdt_d):
                        if dm.arenas.decls.is_valid_id(
                            pdt_d
                        ) and dm.arenas.decls.has_signature(pdt_d):
                            var pdt_t = dm.arenas.decls.get_signature(
                                pdt_d
                            ).type_id
                            if is_typelist_type(dm, pdt_t):
                                is_tl_base = True
                    case .meta_type(mi_tl):
                        if is_typelist_type(dm, mi_tl):
                            is_tl_base = True
                        else:
                            var mi_c = pre_align_param(mi_tl, dm.arenas.types)
                            if mi_c.is_valid() and Int(mi_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .param_decl_type(mpd) = (
                                    dm.arenas.types.get(mi_c).kind
                                ):
                                    if dm.arenas.decls.is_valid_id(mpd):
                                        var mpar = dm.arenas.decls.get_entry(
                                            mpd
                                        ).parent_decl
                                        if dm.arenas.decls.is_valid_id(mpar):
                                            var mpsp_s = (
                                                dm.arenas.decls.get_param_specs(
                                                    mpar
                                                )
                                            )
                                            if mpsp_s.is_empty() and dm.arenas.decls.has_signature(
                                                mpar
                                            ):
                                                if case .some(mft_u) = (
                                                    _unpack_fn_or_generator_sig(
                                                        dm.arenas.types,
                                                        dm.arenas.decls.get_signature(
                                                            mpar
                                                        ).type_id,
                                                    )
                                                ):
                                                    mpsp_s = mft_u[0]
                                            var msps = dm.arenas.types.fn_param_slice_view(
                                                mpsp_s
                                            )
                                            var mnm = dm.arenas.decls.get_entry(
                                                mpd
                                            ).name_sym
                                            for msi in range(len(msps)):
                                                if msps[
                                                    msi
                                                ].name_sym == mnm and (
                                                    msps[msi].passing
                                                    == PassingKind.variadic_types
                                                    or msps[msi].passing
                                                    == PassingKind.variadic_vals
                                                    or is_typelist_type(
                                                        dm, msps[msi].type_id
                                                    )
                                                ):
                                                    is_tl_base = True
                                                    break
                    case _:
                        pass
        if not is_tl_base:
            if case .some(.symbolic_param_expr(spe_tl)) = base_cv.pval:
                if spe_tl.is_valid() and Int(spe_tl.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .param_decl_ref(pdr_tl, _) = (
                        dm.arenas.param_exprs.nodes[Int(spe_tl.raw)]
                    ):
                        if dm.arenas.decls.is_valid_id(pdr_tl):
                            var pdr_par = dm.arenas.decls.get_entry(
                                pdr_tl
                            ).parent_decl
                            if dm.arenas.decls.is_valid_id(pdr_par):
                                var p_sps = dm.arenas.types.fn_param_slice_view(
                                    dm.arenas.decls.get_param_specs(pdr_par)
                                )
                                var pdr_nm = dm.arenas.decls.get_entry(
                                    pdr_tl
                                ).name_sym
                                for psi in range(len(p_sps)):
                                    if p_sps[psi].name_sym == pdr_nm and (
                                        p_sps[psi].passing
                                        == PassingKind.variadic_types
                                        or p_sps[psi].passing
                                        == PassingKind.variadic_vals
                                        or is_typelist_type(
                                            dm, p_sps[psi].type_id
                                        )
                                    ):
                                        is_tl_base = True
                                        break
        if is_tl_base:
            var int_len_t = get_int_type_sema(solver, dm, diag, span)
            var len_pv = Optional[PValue](None)
            var tl_base_pe = ParamExprId.INVALID
            if case .some(.symbolic_param_expr(spe_tl2)) = base_cv.pval:
                tl_base_pe = spe_tl2
            elif case .some(.type_val(tv_tl2)) = base_cv.pval:
                var tv_c2 = pre_align_param(tv_tl2, dm.arenas.types)
                if tv_c2.is_valid() and Int(tv_c2.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .param_decl_type(pd_tl2_r) = dm.arenas.types.get(
                        tv_c2
                    ).kind:
                        var pd_tl2 = pd_tl2_r
                        var pd_t2 = dm.arenas.decls.get_signature(
                            pd_tl2
                        ).type_id if (
                            dm.arenas.decls.is_valid_id(pd_tl2)
                            and dm.arenas.decls.has_signature(pd_tl2)
                        ) else dm.arenas.types.type_type()
                        tl_base_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(pd_tl2, pd_t2)
                        )
            if not tl_base_pe.is_valid():
                var b_tl_c = pre_align_param(base_cv.type_id, dm.arenas.types)
                if b_tl_c.is_valid() and Int(b_tl_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    var cand_tl_t = b_tl_c
                    if case .meta_type(m_tl2) = dm.arenas.types.get(
                        b_tl_c
                    ).kind:
                        cand_tl_t = pre_align_param(m_tl2, dm.arenas.types)
                    if cand_tl_t.is_valid() and Int(cand_tl_t.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .param_decl_type(
                            pd_tl3_r
                        ) = dm.arenas.types.get(cand_tl_t).kind:
                            var pd_tl3 = pd_tl3_r
                            var pd_t3 = dm.arenas.decls.get_signature(
                                pd_tl3
                            ).type_id if (
                                dm.arenas.decls.is_valid_id(pd_tl3)
                                and dm.arenas.decls.has_signature(pd_tl3)
                            ) else dm.arenas.types.type_type()
                            tl_base_pe = dm.arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(pd_tl3, pd_t3)
                            )
            if tl_base_pe.is_valid():
                len_pv = Optional[PValue](
                    PValue.symbolic_param_expr(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_list_size(tl_base_pe)
                        )
                    )
                )
            _record_expr(cursor, solver, expr, int_len_t)
            var cvi_l = solver.m4.push_cvalue(
                CValue(
                    int_len_t,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    len_pv,
                )
            )
            return AnyValuePayload.cvalue_idx(cvi_l)

    # 1. `self.<param>` (`self.origin`, `T2-E6`)
    if _has_ast(cursor, dm):
        var bu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(base_e)
        if bu.is_valid():
            var bu_kind = dm.files.asts[Int(cursor.ast_idx)].get_expr(bu).kind
            if case .decl_ref(bsym, _) = bu_kind:
                if bsym == StringInterner.SYM_SELF:
                    if case .some(sp_res) = resolve_self_member_or_origin_param(
                        base_cv.type_id, msym, dm, diag, solver, span
                    ):
                        if sp_res[0].is_valid():
                            cursor.record_attr_ref_decl(expr, sp_res[0])
                        var ptid = sp_res[3]
                        if dm.arenas.decls.is_valid_id(sp_res[0]):
                            var sp_par = _unwrap_import_decl(
                                dm,
                                diag,
                                dm.arenas.decls.get_entry(
                                    sp_res[0]
                                ).parent_decl,
                                span,
                            )
                            ptid = _normalize_decl_param_index_to_decl(
                                ptid, sp_par, dm, target_depth=0
                            )
                        var pval_o = Optional[PValue](None)
                        var ct_p = pre_align_param(ptid, dm.arenas.types)
                        if ct_p.is_valid() and Int(ct_p.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            var is_orig_p = is_origin_struct_type(dm, ct_p)
                            if case .origin_type(_) = dm.arenas.types.get(
                                ct_p
                            ).kind:
                                is_orig_p = True
                            if is_orig_p:
                                var oid = OriginId.INVALID
                                if sp_res[2].is_valid() and Int(
                                    sp_res[2].raw
                                ) < len(dm.arenas.param_exprs.nodes):
                                    if case .value(v) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(sp_res[2].raw)
                                        ]
                                    ):
                                        if case .origin_val(o) = v:
                                            oid = o
                                if not oid.is_valid():
                                    var omut_p = OriginMutability.imm()
                                    if case .some(
                                        om_ext
                                    ) = _extract_mut_from_origin_type(dm, ct_p):
                                        omut_p = om_ext
                                    oid = (
                                        dm.arenas.origins.intern_param_decl_ref(
                                            sp_res[0], omut_p
                                        )
                                    )
                                pval_o = Optional[PValue](
                                    PValue.origin_val(oid)
                                )
                        _record_expr(cursor, solver, expr, ptid)
                        var cvi = solver.m4.push_cvalue(
                            CValue(
                                ptid,
                                OriginId.INVALID,
                                ValueCategory.pvalue,
                                True,
                                pval_o,
                            )
                        )
                        return AnyValuePayload.cvalue_idx(cvi)

    # 2. Check if base is `meta_type(T)` (static/type member access `Color.red`, `Outer2[Int].M`, `S.foo`)
    if case .some(meta_inner) = _is_meta_type_val(dm, base_cv.type_id):
        if case .some(mres) = _synthesize_meta_attr_ref(
            hooks, cursor, cf_ctx, solver, dm, diag, expr, meta_inner, msym
        ):
            return mres

    # 3. Runtime value member lookup (`field_decl`, `fn_decl`, `alias_decl`, `nm_target` fallback)
    var eff_type = resolve_type_projection_sema(
        base_cv.type_id, solver, dm, diag, span
    )
    var mname_str = dm.arenas.interner.resolve_ref(msym)
    if (
        mname_str == "_unsafe_get_enum_payload"
        or mname_str == "_get_enum_discriminant"
    ):
        if case .some(st_tup) = _extract_struct_type_and_params(
            dm.arenas.types, eff_type
        ):
            if dm.arenas.decls.is_valid_id(st_tup[0]):
                var dk = dm.arenas.decls.get_entry(st_tup[0]).kind
                if (
                    mname_str == "_unsafe_get_enum_payload"
                    and dk == DeclKind.union_decl
                ) or (
                    mname_str == "_get_enum_discriminant"
                    and (dk == DeclKind.enum_decl or dk == DeclKind.union_decl)
                ):
                    var ret_t = dm.arenas.types.intern(
                        TypeKind.type_type()
                    ) if (
                        mname_str == "_unsafe_get_enum_payload"
                    ) else get_int_type_sema(
                        solver, dm, diag, span
                    )
                    var plain_m3 = _plain_fn_meta_idx(dm.arenas.types)
                    var fn_t = dm.arenas.types.intern(
                        TypeKind.fn_type(
                            SliceSpan.EMPTY, SliceSpan.EMPTY, ret_t, plain_m3
                        )
                    )
                    _record_expr(cursor, solver, expr, fn_t)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            fn_t,
                            OriginId.INVALID,
                            ValueCategory.rvalue,
                            True,
                            None,
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)
    var hits = _lookup_member_on_struct_or_trait(
        eff_type, msym, solver, dm, diag, span, cursor.scope
    )
    if len(hits) == 0:
        # `1.bit_length()` nonmaterializable fallback (`05` §5.1 #3)
        var nm_t = resolve_nonmaterializable_target(
            solver, dm, diag, eff_type, span
        )
        if nm_t.is_valid():
            eff_type = resolve_type_projection_sema(
                nm_t, solver, dm, diag, span
            )
            hits = _lookup_member_on_struct_or_trait(
                eff_type, msym, solver, dm, diag, span, cursor.scope
            )

    var fn_hits = List[DeclId]()
    for i in range(len(hits)):
        var d = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, hits[i], span
        )
        if not dm.arenas.decls.is_valid_id(d):
            continue
        var e = dm.arenas.decls.get_entry(d).copy()
        if e.kind == DeclKind.field_decl:
            cursor.record_expr_ref_decl(expr, d)
            cursor.record_attr_ref_decl(expr, d)
            if not dm.arenas.decls.has_signature(d) or (
                e.source_kind == DeclOriginSource.mojo_source
                and d not in dm.finalized_sig_decls
            ):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, d, span)
                except:
                    pass
            var ftid = dm.arenas.decls.get_signature(
                d
            ).type_id if dm.arenas.decls.has_signature(
                d
            ) else get_int_type_sema(
                solver, dm, diag, span
            )
            if (
                e.source_kind == DeclOriginSource.mojo_source
                and _needs_ast_param_type_re_eval(ftid, dm)
            ):
                if case .some(fref) = dm.decl_ast_ref.find(d):
                    var ffid = fref[0]
                    var fsid = fref[1]
                    if dm.files.has_file(ffid):
                        var fast_idx = dm.files.entries[Int(ffid.raw)].ast_idx
                        if fast_idx != 0xFFFF_FFFF and Int(fast_idx) < len(
                            dm.files.asts
                        ):
                            if case .var_decl(_, _, fann, _, _) = (
                                dm.files.asts[Int(fast_idx)].get_stmt(fsid).kind
                            ):
                                var fann_c = fann
                                if fann_c.is_valid():
                                    var sv_fid = cursor.file_id
                                    var sv_ast = cursor.ast_idx
                                    var sv_sc = cursor.scope
                                    var sv_enc_t = cursor.enclosing_type_decl
                                    var enc_td = DeclId.INVALID
                                    if dm.arenas.decls.is_valid_id(
                                        e.parent_decl
                                    ):
                                        enc_td = _unwrap_import_decl(
                                            dm, diag, e.parent_decl, e.span
                                        )
                                    var fscope = e.scope
                                    if dm.arenas.decls.is_valid_id(
                                        enc_td
                                    ) and dm.arenas.decls.has_signature(enc_td):
                                        var ems = dm.arenas.decls.get_signature(
                                            enc_td
                                        ).members_scope
                                        if ems.is_valid():
                                            fscope = ems
                                    cursor.file_id = ffid
                                    cursor.ast_idx = fast_idx
                                    cursor.scope = fscope
                                    cursor.enclosing_type_decl = enc_td
                                    var _sp_fdiag = diag.begin_spec_scope()
                                    var ftok = solver.begin_trial(diag)
                                    var rep_ft = _eval_type_expr(
                                        hooks,
                                        cursor,
                                        cf_ctx,
                                        solver,
                                        dm,
                                        diag,
                                        fann_c,
                                        fscope,
                                    )
                                    solver.rollback_trial(ftok, diag)
                                    diag.end_spec_scope_rollback(_sp_fdiag)
                                    cursor.file_id = sv_fid
                                    cursor.ast_idx = sv_ast
                                    cursor.scope = sv_sc
                                    cursor.enclosing_type_decl = sv_enc_t
                                    if (
                                        rep_ft.is_valid()
                                        and not dm.arenas.types.is_error_type(
                                            rep_ft
                                        )
                                        and not _needs_ast_param_type_re_eval(
                                            rep_ft, dm
                                        )
                                    ):
                                        var orig_is_cond_proj_a = False
                                        var orig_fc_a = pre_align_param(
                                            ftid, dm.arenas.types
                                        )
                                        if orig_fc_a.is_valid() and Int(
                                            orig_fc_a.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .type_projection(
                                                _, orig_md_a, orig_pe_a
                                            ) = dm.arenas.types.get(
                                                orig_fc_a
                                            ).kind:
                                                if (
                                                    not dm.arenas.decls.is_valid_id(
                                                        orig_md_a
                                                    )
                                                    and orig_pe_a.is_valid()
                                                    and Int(orig_pe_a.raw)
                                                    < len(
                                                        dm.arenas.param_exprs.nodes
                                                    )
                                                ):
                                                    if case .param_op(
                                                        orig_op_a, _, _
                                                    ) = dm.arenas.param_exprs.nodes[
                                                        Int(orig_pe_a.raw)
                                                    ]:
                                                        if (
                                                            orig_op_a
                                                            == ParamOpCode.select
                                                        ):
                                                            orig_is_cond_proj_a = (
                                                                True
                                                            )
                                        var rep_collapsed_to_trait_a = False
                                        if orig_is_cond_proj_a:
                                            var rfc_a = pre_align_param(
                                                rep_ft, dm.arenas.types
                                            )
                                            if rfc_a.is_valid() and Int(
                                                rfc_a.raw
                                            ) < Int(dm.arenas.types.count()):
                                                match dm.arenas.types.get(
                                                    rfc_a
                                                ).kind:
                                                    case (
                                                        .trait_type(_)
                                                        | .trait_intersection(_)
                                                        | .some_trait(_)
                                                        | .type_type()
                                                    ):
                                                        rep_collapsed_to_trait_a = (
                                                            True
                                                        )
                                                    case _:
                                                        pass
                                        if not rep_collapsed_to_trait_a:
                                            ftid = _normalize_enclosing_param_index_to_decl(
                                                resolve_type_projection_sema(
                                                    rep_ft,
                                                    solver,
                                                    dm,
                                                    diag,
                                                    e.span,
                                                ),
                                                enc_td,
                                                dm,
                                            )
            # Substitute enclosing struct params into field type
            if case .some(st_tup) = _extract_struct_type_and_params(
                dm.arenas.types, eff_type
            ):
                var sd = st_tup[0]
                var pspan = st_tup[1]
                ftid = _substitute_type_with_struct_and_fn(
                    ftid,
                    eff_type,
                    sd,
                    pspan,
                    DeclId.INVALID,
                    List[ParamExprId](),
                    dm,
                    diag,
                    span,
                    fn_scope_resolved=False,
                )
            ftid = resolve_type_projection_sema(ftid, solver, dm, diag, span)
            var f_origin = _compute_field_origin(dm, base_cv, msym, d)
            var base_u_fas = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                base_e
            ) if _has_ast(cursor, dm) else base_e
            if case .some(fas_pe) = solver.m4.expr_addr_space.find(base_u_fas):
                solver.m4.expr_addr_space[expr] = fas_pe
            _record_expr(cursor, solver, expr, ftid)
            var cvi = solver.m4.push_cvalue(
                CValue(ftid, f_origin, base_cv.category, False, None)
            )
            return AnyValuePayload.cvalue_idx(cvi)
        if e.kind == DeclKind.fn_decl:
            fn_hits.append(d)
        elif e.kind == DeclKind.param_decl:
            cursor.record_attr_ref_decl(expr, d)
            return _synthesize_member_param_decl_attr(
                hooks, d, eff_type, expr, cursor, cf_ctx, solver, dm, diag, span
            )
        elif e.kind == DeclKind.alias_decl:
            cursor.record_attr_ref_decl(expr, d)
            if not cursor.in_uvalue_probe:
                var unavail_ma = _get_unavailable_info(dm, d)
                if unavail_ma[0]:
                    _ = diag.emit(
                        "unavailable",
                        span,
                        unavail_ma[1],
                        DiagnosticSeverity.error,
                    )
                else:
                    var dep_ma = _get_deprecated_info(dm, d)
                    if dep_ma[0]:
                        _ = diag.emit(
                            "deprecated",
                            span,
                            dep_ma[1],
                            DiagnosticSeverity.warning,
                        )
            if not dm.arenas.decls.has_signature(d):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, d, span)
                except:
                    pass
            if (
                e.kind == DeclKind.alias_decl
                and not dm.arenas.decls.has_body(d)
                and not dm.active_decls.contains(d)
            ):
                try:
                    _ = dm.materialize_decl_body(diag, d, span)
                except:
                    pass
            var alias_pval = Optional[PValue](None)
            var is_abstract_trait_member = (
                dm.arenas.decls.is_valid_id(e.parent_decl)
                and dm.arenas.decls.get_entry(e.parent_decl).kind
                == DeclKind.trait_decl
                and not Bool(
                    _extract_struct_type_and_params(dm.arenas.types, eff_type)
                )
            )
            if not is_abstract_trait_member and dm.arenas.decls.has_body(d):
                if case .some(cv) = dm.arenas.decls.get_body(d).comptime_value:
                    alias_pval = Optional[PValue](cv)
            var atid = dm.arenas.decls.get_signature(
                d
            ).type_id if dm.arenas.decls.has_signature(d) else TypeId.INVALID
            if atid.is_valid() and not dm.arenas.types.is_error_type(atid):
                if case .some(mtup_at) = _extract_struct_type_and_params(
                    dm.arenas.types, eff_type
                ):
                    atid = _substitute_type_with_struct_and_fn(
                        atid,
                        eff_type,
                        mtup_at[0],
                        mtup_at[1],
                        d,
                        List[ParamExprId](),
                        dm,
                        diag,
                        span,
                        fn_scope_resolved=False,
                    )
                atid = resolve_type_projection_sema(
                    subst_mojoc_base_type_params(atid, eff_type, dm),
                    solver,
                    dm,
                    diag,
                    span,
                )
                if case .some(
                    pma_val_av
                ) = try_build_parametric_member_alias_for_type(
                    d, eff_type, cursor, solver, dm, diag, expr, span
                ):
                    return pma_val_av
                var is_assoc_type = _is_assoc_type_kind(dm, atid)
                if case .some(.type_val(tv_a)) = alias_pval:
                    var tv_sub = tv_a
                    if case .some(mtup_tv) = _extract_struct_type_and_params(
                        dm.arenas.types, eff_type
                    ):
                        tv_sub = _substitute_type_with_struct_and_fn(
                            tv_sub,
                            eff_type,
                            mtup_tv[0],
                            mtup_tv[1],
                            d,
                            List[ParamExprId](),
                            dm,
                            diag,
                            span,
                            fn_scope_resolved=False,
                        )
                    tv_sub = resolve_type_projection_sema(
                        subst_mojoc_base_type_params(tv_sub, eff_type, dm),
                        solver,
                        dm,
                        diag,
                        span,
                    )
                    var mt_a = dm.arenas.types.make_meta_type(tv_sub)
                    _record_expr(cursor, solver, expr, mt_a)
                    var cvi_a = solver.m4.push_cvalue(
                        CValue(
                            mt_a,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](PValue.type_val(tv_sub)),
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi_a)
                if (
                    not alias_pval
                    and e.source_kind == DeclOriginSource.mojo_source
                    and (
                        not dm.arenas.decls.has_body(d)
                        or dm.arenas.decls.get_body(d).init_expr.is_valid()
                    )
                ):
                    if case .some(acv) = _synthesize_mojo_source_alias_decl(
                        hooks,
                        d,
                        eff_type,
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        span,
                    ):
                        var acv_is_opaque_gen = False
                        if is_assoc_type:
                            var acv_t = pre_align_param(
                                acv.type_id, dm.arenas.types
                            )
                            if acv_t.is_valid() and Int(acv_t.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .meta_type(acv_m) = dm.arenas.types.get(
                                    acv_t
                                ).kind:
                                    acv_t = pre_align_param(
                                        acv_m, dm.arenas.types
                                    )
                            if (
                                not acv_t.is_valid()
                                or acv_t == dm.arenas.types.type_type()
                            ):
                                acv_is_opaque_gen = True
                            elif Int(acv_t.raw) < Int(dm.arenas.types.count()):
                                if case .generator_type(
                                    _, _, _
                                ) = dm.arenas.types.get(acv_t).kind:
                                    acv_is_opaque_gen = True
                        if not acv_is_opaque_gen:
                            _record_expr(cursor, solver, expr, acv.type_id)
                            var cvi = solver.m4.push_cvalue(acv.copy())
                            return AnyValuePayload.cvalue_idx(cvi)
                if not alias_pval and is_assoc_type:
                    var proj_t = dm.arenas.types.intern(
                        TypeKind.type_projection(
                            eff_type, d, ParamExprId.INVALID
                        )
                    )
                    var mt = dm.arenas.types.make_meta_type(proj_t)
                    _record_expr(cursor, solver, expr, mt)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            mt,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](PValue.type_val(proj_t)),
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)
                atid = _resolve_alias_tid_from_pval(
                    atid, alias_pval, e.name_sym, solver, dm, diag, span
                )
                if not alias_pval and atid.is_valid():
                    var atc_pv = pre_align_param(atid, dm.arenas.types)
                    if atc_pv.is_valid() and Int(atc_pv.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .meta_type(mt_apv) = dm.arenas.types.get(
                            atc_pv
                        ).kind:
                            if (
                                mt_apv.is_valid()
                                and not dm.arenas.types.is_error_type(mt_apv)
                            ):
                                alias_pval = Optional[PValue](
                                    PValue.type_val(mt_apv)
                                )
                _record_expr(cursor, solver, expr, atid)
                var cvi = solver.m4.push_cvalue(
                    CValue(
                        atid,
                        OriginId.INVALID,
                        ValueCategory.pvalue,
                        True,
                        alias_pval,
                    )
                )
                return AnyValuePayload.cvalue_idx(cvi)
            elif (
                e.kind == DeclKind.alias_decl
                and e.source_kind == DeclOriginSource.mojo_source
            ):
                if case .some(acv) = _synthesize_mojo_source_alias_decl(
                    hooks, d, eff_type, cursor, cf_ctx, solver, dm, diag, span
                ):
                    _record_expr(cursor, solver, expr, acv.type_id)
                    var cvi = solver.m4.push_cvalue(acv.copy())
                    return AnyValuePayload.cvalue_idx(cvi)

    if len(fn_hits) > 0:
        return _wrap_overloads_as_uvalue(
            solver,
            cursor.scope,
            expr,
            CallSyntax.method_call,
            msym,
            eff_type,
            TypeId.INVALID,
            fn_hits,
        )

    # Check `__getattr_param__[dim: StringLiteral](self)` and `__getattr__(self, key: StringLiteral)`
    var gap_sym = dm.arenas.interner.intern("__getattr_param__")
    var gap_hits = _lookup_member_on_struct_or_trait(
        eff_type, gap_sym, solver, dm, diag, span
    )
    var gap_fns = List[DeclId]()
    for i in range(len(gap_hits)):
        var gd = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, gap_hits[i], span
        )
        if dm.arenas.decls.is_valid_id(gd):
            if dm.arenas.decls.get_entry(gd).kind == DeclKind.fn_decl:
                gap_fns.append(gd)
    var ga_sym = dm.arenas.interner.intern("__getattr__")
    var ga_hits = _lookup_member_on_struct_or_trait(
        eff_type, ga_sym, solver, dm, diag, span
    )
    var ga_fns = List[DeclId]()
    for i in range(len(ga_hits)):
        var gd = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, ga_hits[i], span
        )
        if dm.arenas.decls.is_valid_id(gd):
            if dm.arenas.decls.get_entry(gd).kind == DeclKind.fn_decl:
                ga_fns.append(gd)
    if len(gap_fns) > 0 or len(ga_fns) > 0:
        var str_lit_decl = lookup_std_or_prelude_struct(
            "StringLiteral", solver, dm, diag, span
        )
        var str_tid = dm.arenas.types.string_type()
        if dm.arenas.decls.is_valid_id(str_lit_decl):
            var p_arg = dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.string_val(msym))
            )
            var ps: List[ParamExprId] = [p_arg]
            str_tid = dm.arenas.types.intern(
                TypeKind.struct_type(
                    str_lit_decl,
                    dm.arenas.types.intern_param_slice(ImmSpan(ps)),
                )
            )
        var str_cvi = solver.m4.push_cvalue(
            CValue(
                str_tid,
                OriginId.INVALID,
                ValueCategory.rvalue,
                True,
                Optional[PValue](PValue.string_val(msym)),
            )
        )
        var str_op = CallOperand(
            ExprId.INVALID,
            AnyValuePayload.cvalue_idx(str_cvi),
            0,
            ArgUnpackStyle.positional,
        )
        if case .some(gap_res) = _try_resolve_getattr_hook(
            gap_sym,
            gap_fns,
            eff_type,
            str_op,
            pass_as_param=True,
            expr=expr,
            cursor=cursor,
            solver=solver,
            dm=dm,
            diag=diag,
            span=span,
        ):
            return gap_res
        if case .some(ga_res) = _try_resolve_getattr_hook(
            ga_sym,
            ga_fns,
            eff_type,
            str_op,
            pass_as_param=False,
            expr=expr,
            cursor=cursor,
            solver=solver,
            dm=dm,
            diag=diag,
            span=span,
        ):
            return ga_res

    # Check if `base` is an uninstantiated generic / TypeProjection / MLIR deferred / module namespace
    var ct_base = pre_align_param(eff_type, dm.arenas.types)
    if ct_base.is_valid() and Int(ct_base.raw) < Int(dm.arenas.types.count()):
        if case .mlir_deferred_type(md_sym) = dm.arenas.types.get(ct_base).kind:
            var out_m_tid = ct_base
            var out_m_pv = Optional[PValue](None)
            var out_m_ct = False
            var md_name = dm.arenas.interner.resolve_ref(md_sym)
            if md_name == "__mlir_attr" or md_name == "__mlir_deferred_attr":
                var attr_s = dm.arenas.interner.resolve_ref(msym)
                var ma_p = parse_mlir_attr_type_and_val(
                    attr_s, dm.arenas.types, dm.arenas.interner
                )
                out_m_tid = ma_p[0]
                out_m_ct = True
                if ma_p[1] == 1:
                    out_m_pv = Optional[PValue](
                        PValue.dtype_val(UInt16(ma_p[2]))
                    )
                elif ma_p[1] == 2:
                    out_m_pv = Optional[PValue](PValue.bool_val(ma_p[2] != 0))
                elif ma_p[1] == 3:
                    out_m_pv = Optional[PValue](
                        PValue.int_val(ma_p[2], out_m_tid)
                    )
            _record_expr(cursor, solver, expr, out_m_tid)
            var cvi_m = solver.m4.push_cvalue(
                CValue(
                    out_m_tid,
                    base_cv.origin,
                    base_cv.category,
                    out_m_ct,
                    out_m_pv,
                )
            )
            return AnyValuePayload.cvalue_idx(cvi_m)
        match dm.arenas.types.get(ct_base).kind:
            case (
                .param_decl_type(_)
                | .param_index_type(_, _)
                | .type_projection(_, _, _)
                | .meta_type(_)
                | .trait_type(_)
                | .trait_intersection(_)
                | .some_trait(_)
                | .generator_type(_, _, _)
            ):
                var skip_concrete_some_proj = False
                if case .some_trait(st_in) = dm.arenas.types.get(ct_base).kind:
                    var st_ic = pre_align_param(st_in, dm.arenas.types)
                    if st_ic.is_valid() and Int(st_ic.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(st_ic).kind:
                            case .trait_type(_) | .trait_intersection(_):
                                skip_concrete_some_proj = True
                            case _:
                                pass
                elif case .param_decl_type(pdt_m) = dm.arenas.types.get(
                    ct_base
                ).kind:
                    if not _is_meta_type_val(dm, base_cv.type_id):
                        var pdt_u = unwrap_import_decl_fast(dm, pdt_m)
                        if (
                            dm.arenas.decls.is_valid_id(pdt_u)
                            and pdt_u not in dm.variadic_param_decls
                            and dm.arenas.decls.has_signature(pdt_u)
                        ):
                            var pdt_bt = pre_align_param(
                                dm.arenas.decls.get_signature(pdt_u).type_id,
                                dm.arenas.types,
                            )
                            if case .some(pdt_bi) = _is_meta_type_val(
                                dm, pdt_bt
                            ):
                                pdt_bt = pre_align_param(
                                    pdt_bi, dm.arenas.types
                                )
                            if pdt_bt.is_valid() and Int(pdt_bt.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(pdt_bt).kind:
                                    case .trait_type(_) | .trait_intersection(
                                        _
                                    ):
                                        var allow_by_assumption = (
                                            dm.arenas.interner.resolve_ref(msym)
                                            == "_get_enum_discriminant"
                                        )
                                        if (
                                            not allow_by_assumption
                                            and solver.eval_ctx.assumptions.has_assumptions()
                                        ):
                                            var p_nm_a = (
                                                dm.arenas.decls.get_entry(
                                                    pdt_u
                                                ).name_sym
                                            )
                                            for (
                                                tb_it
                                            ) in (
                                                solver.eval_ctx.assumptions.trait_bounds.items()
                                            ):
                                                var tb_k = tb_it.key
                                                if tb_k.is_valid() and Int(
                                                    tb_k.raw
                                                ) < len(
                                                    dm.arenas.param_exprs.nodes
                                                ):
                                                    match dm.arenas.param_exprs.nodes[
                                                        Int(tb_k.raw)
                                                    ]:
                                                        case .param_decl_ref(
                                                            tbd, _
                                                        ):
                                                            var tbdu = unwrap_import_decl_fast(
                                                                dm, tbd
                                                            )
                                                            if (
                                                                tbdu == pdt_u
                                                                or (
                                                                    dm.arenas.decls.is_valid_id(
                                                                        tbdu
                                                                    )
                                                                    and dm.arenas.decls.get_entry(
                                                                        tbdu
                                                                    ).name_sym
                                                                    == p_nm_a
                                                                )
                                                            ):
                                                                allow_by_assumption = (
                                                                    True
                                                                )
                                                        case .type_param(
                                                            tbt, _
                                                        ):
                                                            var tbtc = pre_align_param(
                                                                tbt,
                                                                dm.arenas.types,
                                                            )
                                                            if tbtc.is_valid() and Int(
                                                                tbtc.raw
                                                            ) < Int(
                                                                dm.arenas.types.count()
                                                            ):
                                                                match dm.arenas.types.get(
                                                                    tbtc
                                                                ).kind:
                                                                    case .param_decl_type(
                                                                        tbd2
                                                                    ):
                                                                        var tbdu2 = unwrap_import_decl_fast(
                                                                            dm,
                                                                            tbd2,
                                                                        )
                                                                        if (
                                                                            tbdu2
                                                                            == pdt_u
                                                                            or (
                                                                                dm.arenas.decls.is_valid_id(
                                                                                    tbdu2
                                                                                )
                                                                                and dm.arenas.decls.get_entry(
                                                                                    tbdu2
                                                                                ).name_sym
                                                                                == p_nm_a
                                                                            )
                                                                        ):
                                                                            allow_by_assumption = True
                                                                    case .type_projection(
                                                                        _,
                                                                        tb_md,
                                                                        _,
                                                                    ):
                                                                        if dm.arenas.decls.is_valid_id(
                                                                            tb_md
                                                                        ) and (
                                                                            tb_md
                                                                            == pdt_u
                                                                            or dm.arenas.decls.get_entry(
                                                                                tb_md
                                                                            ).name_sym
                                                                            == p_nm_a
                                                                        ):
                                                                            allow_by_assumption = True
                                                                    case _:
                                                                        pass
                                                        case _:
                                                            pass
                                                if allow_by_assumption:
                                                    break
                                            if not allow_by_assumption:
                                                for (
                                                    eq_it
                                                ) in (
                                                    solver.eval_ctx.assumptions.eq_parent.items()
                                                ):
                                                    var eq_k = eq_it.key
                                                    if eq_k.is_valid() and Int(
                                                        eq_k.raw
                                                    ) < len(
                                                        dm.arenas.param_exprs.nodes
                                                    ):
                                                        match dm.arenas.param_exprs.nodes[
                                                            Int(eq_k.raw)
                                                        ]:
                                                            case .param_decl_ref(
                                                                eqd, _
                                                            ):
                                                                if (
                                                                    unwrap_import_decl_fast(
                                                                        dm, eqd
                                                                    )
                                                                    == pdt_u
                                                                ):
                                                                    allow_by_assumption = (
                                                                        True
                                                                    )
                                                            case .type_param(
                                                                eqt, _
                                                            ):
                                                                var eqtc = pre_align_param(
                                                                    eqt,
                                                                    dm.arenas.types,
                                                                )
                                                                if eqtc.is_valid() and Int(
                                                                    eqtc.raw
                                                                ) < Int(
                                                                    dm.arenas.types.count()
                                                                ):
                                                                    if case .param_decl_type(
                                                                        eqd2
                                                                    ) = dm.arenas.types.get(
                                                                        eqtc
                                                                    ).kind:
                                                                        if (
                                                                            unwrap_import_decl_fast(
                                                                                dm,
                                                                                eqd2,
                                                                            )
                                                                            == pdt_u
                                                                        ):
                                                                            allow_by_assumption = True
                                                            case _:
                                                                pass
                                                    if allow_by_assumption:
                                                        break
                                        if not allow_by_assumption:
                                            skip_concrete_some_proj = True
                                    case _:
                                        pass
                if not skip_concrete_some_proj:
                    if dm.arenas.interner.resolve_ref(msym) == "length":
                        var int_t_l = get_int_type_sema(solver, dm, diag, span)
                        _record_expr(cursor, solver, expr, int_t_l)
                        var cvi_l = solver.m4.push_cvalue(
                            CValue(
                                int_t_l,
                                OriginId.INVALID,
                                ValueCategory.pvalue,
                                True,
                                None,
                            )
                        )
                        return AnyValuePayload.cvalue_idx(cvi_l)
                    var sym_pe = dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.string_val(msym))
                    )
                    var proj_t = dm.arenas.types.intern(
                        TypeKind.type_projection(
                            ct_base, DeclId.INVALID, sym_pe
                        )
                    )
                    _record_expr(cursor, solver, expr, proj_t)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            proj_t,
                            base_cv.origin,
                            base_cv.category,
                            False,
                            None,
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)
            case _:
                pass

    var mname = String(dm.arenas.interner.resolve_ref(msym))
    var did = diag.emit(
        "undefined-member",
        span,
        String(
            "type '",
            _diag_type_name(dm, eff_type),
            "' has no member '",
            mname,
            "'",
        ),
    )
    return AnyValuePayload.error_val(did)


def _ep_lookup_decl_ast_stmt(
    dm: DeclMaterializer, d: DeclId
) -> Optional[Tuple[FileId, UInt32, StmtId]]:
    if case .some(r) = dm.decl_ast_ref.find(d):
        if dm.files.has_file(r[0]):
            var a = dm.files.entries[Int(r[0].raw)].ast_idx
            if a != 0xFFFF_FFFF and Int(a) < len(dm.files.asts):
                return (r[0], a, r[1])
    return None


def _ep_scope_distance(
    dm: DeclMaterializer, from_scope: ScopeId, target_scope: ScopeId
) -> Int:
    """Returns upward step count from `from_scope` to `target_scope`, or `1000000`.
    """
    if not from_scope.is_valid() or not target_scope.is_valid():
        return 1000000
    var cur = from_scope
    for step in range(256):
        if cur == target_scope:
            return step
        var nxt = dm.arenas.scopes.parent_of(cur)
        if not nxt.is_valid() or nxt == cur:
            break
        cur = nxt
    return 1000000


def _ep_expr_uses_runtime_value(
    cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> Bool:
    """Returns True if `expr` references a runtime/dynamic value that cannot
    appear in a comptime parameter list (`_unsafe_get_enum_payload[id]()`)."""
    if not expr.is_valid() or not _has_ast(cursor, dm):
        return False
    var work: List[ExprId] = [expr]
    var steps = 0
    while len(work) > 0 and steps < 256:
        steps += 1
        var cur = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(work.pop())
        if not cur.is_valid():
            continue
        match dm.files.asts[Int(cursor.ast_idx)].get_expr(cur).kind:
            case .decl_ref(sym, _):
                var hits = dm.arenas.scopes.lookup_lexical(cursor.scope, sym)
                var lex_d = (
                    unwrap_import_decl_fast(dm, hits[0]) if len(hits)
                    > 0 else DeclId.INVALID
                )
                var lex_dist = _ep_scope_distance(
                    dm, cursor.scope, dm.arenas.decls.get_entry(lex_d).scope
                ) if dm.arenas.decls.is_valid_id(lex_d) else 1000000
                if case .some(ald) = cursor.local_sym_decls.find(sym):
                    if (
                        dm.arenas.decls.is_valid_id(ald)
                        and _ep_scope_distance(
                            dm,
                            cursor.scope,
                            dm.arenas.decls.get_entry(ald).scope,
                        )
                        <= lex_dist
                    ):
                        if case .some(dcv) = cursor.local_cvalues.find(ald):
                            if (
                                not dcv.is_comptime
                                and dcv.category != ValueCategory.pvalue
                            ):
                                return True
                        continue
                if dm.arenas.decls.is_valid_id(lex_d):
                    var dk = dm.arenas.decls.get_entry(lex_d).kind
                    if dk == DeclKind.param_decl or dk == DeclKind.alias_decl:
                        continue
                    if dk == DeclKind.var_decl:
                        if case .some(r) = _ep_lookup_decl_ast_stmt(dm, lex_d):
                            if case .for_stmt(_, _, _, _, True) = (
                                dm.files.asts[Int(r[1])].get_stmt(r[2]).kind
                            ):
                                continue
                        if case .some(dcv) = cursor.local_cvalues.find(lex_d):
                            if (
                                not dcv.is_comptime
                                and dcv.category != ValueCategory.pvalue
                            ):
                                return True
                            continue
                        return True
                    if case .some(dcv) = cursor.local_cvalues.find(lex_d):
                        if (
                            not dcv.is_comptime
                            and dcv.category != ValueCategory.pvalue
                        ):
                            return True
                    continue
                if case .some(lcv) = cursor.local_sym_cvalues.find(sym):
                    if (
                        not lcv.is_comptime
                        and lcv.category != ValueCategory.pvalue
                    ):
                        return True
            case .unary_op(_, inner):
                work.append(inner)
            case .binary_op(_, lhs, rhs):
                work.append(lhs)
                work.append(rhs)
            case .chained_cmp(ops_span, _) | .tuple_lit(ops_span) | .list_lit(
                ops_span
            ):
                var ov = dm.files.asts[Int(cursor.ast_idx)].view_expr_ids(
                    ops_span
                )
                for i in range(len(ov)):
                    work.append(ov[i])
            case .if_else(t_e, c_e, e_e) | .slice_lit(t_e, c_e, e_e):
                work.append(c_e)
                work.append(t_e)
                work.append(e_e)
            case .attr_ref(base_e, msym, _):
                var b_copy = base_e
                var is_ct_mem = False
                if cursor.file_id.is_valid():
                    var bu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                        b_copy
                    )
                    var bt_opt = cursor.expr_types_by_file.find(
                        _p3_key(cursor.file_id, b_copy)
                    )
                    if not bt_opt and bu.is_valid() and bu != b_copy:
                        bt_opt = cursor.expr_types_by_file.find(
                            _p3_key(cursor.file_id, bu)
                        )
                    if case .some(base_t) = bt_opt:
                        var bt = pre_align_param(base_t, dm.arenas.types)
                        if bt.is_valid() and Int(bt.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .ref_type(bi, _, _) = dm.arenas.types.get(
                                bt
                            ).kind:
                                bt = bi
                        var mhits = _lookup_member_on_struct_or_trait(
                            bt, msym, solver, dm, diag, span, cursor.scope
                        )
                        if len(mhits) > 0:
                            is_ct_mem = True
                            for mi in range(len(mhits)):
                                var md = unwrap_import_decl_fast(dm, mhits[mi])
                                if not dm.arenas.decls.is_valid_id(md):
                                    is_ct_mem = False
                                    break
                                var mk = dm.arenas.decls.get_entry(md).kind
                                if (
                                    mk != DeclKind.param_decl
                                    and mk != DeclKind.alias_decl
                                ):
                                    is_ct_mem = False
                                    break
                if not is_ct_mem:
                    work.append(b_copy)
            case .call(callee, args_span):
                var cu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                    callee
                )
                if cu.is_valid():
                    if case .decl_ref(csym, _) = (
                        dm.files.asts[Int(cursor.ast_idx)].get_expr(cu).kind
                    ):
                        var cname = dm.arenas.interner.resolve_ref(csym)
                        if (
                            is_builtin_type_of_callee(
                                dm.arenas,
                                dm.pg,
                                dm.import_resolved_target,
                                cursor.scope,
                                csym,
                            )
                            or cname == "origin_of"
                            or cname == "__origin_of"
                        ):
                            var chits = dm.arenas.scopes.lookup_lexical(
                                cursor.scope, csym
                            )
                            var is_user_shadow = False
                            if len(chits) > 0:
                                var cd0 = unwrap_import_decl_fast(dm, chits[0])
                                if dm.arenas.decls.is_valid_id(
                                    cd0
                                ) and not dm.is_std_package_decl(cd0):
                                    is_user_shadow = True
                            if not is_user_shadow:
                                continue
                work.append(callee)
                var av = dm.files.asts[Int(cursor.ast_idx)].view_call_args(
                    args_span
                )
                for i in range(len(av)):
                    work.append(av[i].value)
            case .subscript(sub_b, sub_s):
                work.append(sub_b)
                var sv = dm.files.asts[Int(cursor.ast_idx)].view_call_args(
                    sub_s
                )
                for i in range(len(sv)):
                    work.append(sv[i].value)
            case .dict_lit(dspan) | .set_init_lit(dspan):
                var dv = dm.files.asts[Int(cursor.ast_idx)].view_dict_entries(
                    dspan
                )
                for i in range(len(dv)):
                    if dv[i].key.is_valid():
                        work.append(dv[i].key)
                    if dv[i].value.is_valid():
                        work.append(dv[i].value)
            case .tstring_lit(pspan, _):
                var pv = dm.files.asts[Int(cursor.ast_idx)].view_interp_parts(
                    pspan
                )
                for i in range(len(pv)):
                    if pv[i].is_expr and pv[i].expr.is_valid():
                        work.append(pv[i].expr)
            case .magic_call(mk, args_span):
                if (
                    mk == AstMagicKind.magic_origin_of
                    or mk == AstMagicKind.magic_type_of
                    or mk == AstMagicKind.magic_conforms_to
                ):
                    continue
                var av = dm.files.asts[Int(cursor.ast_idx)].view_call_args(
                    args_span
                )
                for i in range(len(av)):
                    work.append(av[i].value)
            case .list_comp(_, _) | .set_comp(_, _) | .dict_comp(_, _, _):
                return True
            case _:
                pass
    return False


def _ep_materialize_std_dtype(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
):
    """Ensures `std`'s `DType` struct body is materialized so `DType.{int,bool}`
    resolve to `DType` members rather than `std.builtin.{int,bool}` modules."""
    var dt_decl = lookup_std_or_prelude_struct("DType", solver, dm, diag, span)
    if dm.arenas.decls.is_valid_id(dt_decl) and not dm.arenas.decls.has_body(
        dt_decl
    ):
        try:
            _ = dm.materialize_decl_body(diag, dt_decl, span)
        except:
            pass


def _ep_lookup_source_alias_ast(
    dm: DeclMaterializer, d: DeclId
) -> Optional[Tuple[FileId, UInt32, ExprId, ExprId, ScopeId]]:
    """Returns `(file_id, ast_idx, type_ann, init_expr, scope)` for a
    non-parametric Mojo-source `alias_decl`, or `None`."""
    if not dm.arenas.decls.is_valid_id(d):
        return None
    var e = dm.arenas.decls.get_entry(d).copy()
    if (
        e.kind != DeclKind.alias_decl
        or e.source_kind != DeclOriginSource.mojo_source
    ):
        return None
    if case .some(r) = _ep_lookup_decl_ast_stmt(dm, d):
        if case .comptime_decl(cd_i) = (
            dm.files.asts[Int(r[1])].get_stmt(r[2]).kind
        ):
            var cd = dm.files.asts[Int(r[1])].get_comptime_decl(cd_i)
            if cd.params.is_empty():
                return (r[0], r[1], cd.type_ann, cd.init_expr, e.scope)
    return None


def _ep_eval_pe_to_pvalue(
    pe: ParamExprId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    want_dtype: Bool,
) -> Optional[PValue]:
    """Extracts a concrete `DType` or integer `PValue` from `pe` up to 16 hops,
    re-lowering Mojo-source `alias_decl` initializers after `DType` materialization.
    """
    var cur_pe = pe
    for _ in range(17):
        if not cur_pe.is_valid() or Int(cur_pe.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return None
        if want_dtype:
            if case .some(dt) = extract_dtype_from_pe(dm, cur_pe):
                return PValue.dtype_val(dt)
        elif case .some(iv) = extract_int_from_pe(dm, cur_pe):
            return PValue.int_val(iv, TypeId.INVALID)
        var cur = unwrap_upcast_downcast_pe(dm, cur_pe)
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return None
        var next_pe = ParamExprId.INVALID
        var pv_opt: Optional[PValue] = None
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .value(v):
                pv_opt = v
            case .struct_extract(base, fidx, _):
                if fidx == 0 and base.is_valid() and base != cur:
                    next_pe = base
                else:
                    return None
            case .param_decl_ref(d, _):
                var du = unwrap_import_decl_fast(dm, d)
                if (
                    not dm.arenas.decls.is_valid_id(du)
                    or dm.arenas.decls.get_entry(du).kind != DeclKind.alias_decl
                ):
                    return None
                if not dm.arenas.decls.has_body(
                    du
                ) and not dm.active_decls.contains(du):
                    try:
                        _ = dm.materialize_decl_body(diag, du, span)
                    except:
                        pass
                if dm.arenas.decls.has_body(du):
                    pv_opt = dm.arenas.decls.get_body(du).comptime_value
                if not pv_opt and not dm.active_decls.contains(du):
                    if case .some(ai) = _ep_lookup_source_alias_ast(dm, du):
                        if ai[3].is_valid():
                            if want_dtype:
                                _ep_materialize_std_dtype(
                                    solver, dm, diag, span
                                )
                            try:
                                var lr = dm._lower_ast_to_param_expr(
                                    diag, ai[0], ai[1], ai[3], ai[4], span
                                )
                                if (
                                    not lr[1]
                                    and lr[0].is_valid()
                                    and lr[0] != cur
                                ):
                                    next_pe = lr[0]
                            except:
                                pass
                if not pv_opt and not next_pe.is_valid():
                    return None
            case _:
                var sv_steps = solver.eval_ctx.budget.steps_used
                var _sp_tmp_diag = diag.begin_spec_scope()
                var ev = eval_param_expr_with_inliner(
                    cur,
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
                diag.end_spec_scope_rollback(_sp_tmp_diag)
                solver.eval_ctx.budget.steps_used = sv_steps
                if ev.kind != EvalOutcomeKind.folded:
                    return None
                pv_opt = ev.value
        if case .some(v) = pv_opt:
            if want_dtype:
                if case .dtype_val(dt) = v:
                    return PValue.dtype_val(dt)
            elif case .int_val(iv, it) = v:
                return PValue.int_val(iv, it)
            if case .symbolic_param_expr(se) = v:
                if se != cur:
                    next_pe = se
            elif case .struct_val(_, fspan) = v:
                if fspan.count == 1:
                    var flds = dm.arenas.param_exprs._snapshot_args(fspan)
                    if len(flds) == 1:
                        next_pe = flds[0]
        if not next_pe.is_valid() or next_pe == cur_pe:
            return None
        cur_pe = next_pe
    return None


def _resolve_std_int_dtype_code(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> UInt16:
    """Returns canonical `DType.int` code extracted from `std` `Int` (fallback `3`).
    """
    var it = get_int_type_sema(solver, dm, diag, span)
    if not it.is_valid():
        return UInt16(3)
    var it_c = pre_align_param(
        resolve_type_projection_sema(it, solver, dm, diag, span),
        dm.arenas.types,
    )
    if not it_c.is_valid() or Int(it_c.raw) >= Int(dm.arenas.types.count()):
        return UInt16(3)
    var dt_pe = ParamExprId.INVALID
    match dm.arenas.types.get(it_c).kind:
        case .simd_type(dt_e, _):
            dt_pe = dt_e
        case .struct_type(sd_r, pspan):
            var sd = unwrap_import_decl_fast(dm, sd_r)
            if StdSymbols.is_simd_or_scalar_kind(
                dm.arenas.std_symbols.kind_of_decl(sd)
            ):
                var pv = dm.arenas.types.param_slice_view(pspan)
                if len(pv) >= 1:
                    dt_pe = pv[0]
        case _:
            pass
    if dt_pe.is_valid():
        if case .some(.dtype_val(dt)) = _ep_eval_pe_to_pvalue(
            dt_pe, solver, dm, diag, span, True
        ):
            return dt
    return UInt16(3)


def _ep_resolve_attr_member_decl(
    cursor: InferCursor,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    loc: Tuple[FileId, UInt32, ScopeId],
    base_e: ExprId,
    msym: UInt32,
    mut solver: SolverContext,
    span: FileSpan,
) -> DeclId:
    """Resolves `base_e.msym` to a member `DeclId` (struct type alias/param)."""
    var bt = TypeId.INVALID
    if loc[0] == cursor.file_id and cursor.file_id.is_valid():
        var bu = dm.files.asts[Int(loc[1])].unwrap_parens(base_e)
        var bt_opt = cursor.expr_types_by_file.find(_p3_key(loc[0], base_e))
        if not bt_opt and bu.is_valid() and bu != base_e:
            bt_opt = cursor.expr_types_by_file.find(_p3_key(loc[0], bu))
        if case .some(t0) = bt_opt:
            bt = t0
    if not bt.is_valid():
        try:
            var br = dm._resolve_expr_for_cycles_and_type(
                diag, loc[0], loc[1], base_e, loc[2], span
            )
            if not br[1] and br[0]:
                bt = br[0].value()
        except:
            pass
    if not bt.is_valid() or Int(bt.raw) >= Int(dm.arenas.types.count()):
        return DeclId.INVALID
    bt = pre_align_param(bt, dm.arenas.types)
    if case .ref_type(bi, _, _) = dm.arenas.types.get(bt).kind:
        bt = pre_align_param(bi, dm.arenas.types)
    if case .meta_type(mi) = dm.arenas.types.get(bt).kind:
        bt = pre_align_param(mi, dm.arenas.types)
    if case .struct_type(bd_raw, _) = dm.arenas.types.get(bt).kind:
        var bd = unwrap_import_decl_fast(dm, bd_raw)
        if not dm.arenas.decls.is_valid_id(bd):
            return DeclId.INVALID
        if not dm.arenas.decls.has_signature(bd):
            try:
                _ = solver.materialize_decl_sig(dm, diag, bd, span)
            except:
                pass
        if not dm.arenas.decls.has_signature(bd):
            return DeclId.INVALID
        var ms = dm.arenas.decls.get_signature(bd).members_scope
        if not ms.is_valid():
            return DeclId.INVALID
        var mh = dm.arenas.scopes.lookup_local(ms, msym)
        if (
            len(mh) == 0
            and not dm.arenas.decls.has_body(bd)
            and not dm.active_decls.contains(bd)
        ):
            try:
                _ = dm.materialize_decl_body(diag, bd, span)
            except:
                pass
            mh = dm.arenas.scopes.lookup_local(ms, msym)
        if len(mh) > 0:
            return unwrap_import_decl_fast(dm, mh[0])
    return DeclId.INVALID


def _ep_is_std_simd_or_scalar_type(tid: TypeId, dm: DeclMaterializer) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .simd_type(_, _):
            return True
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_fast(dm, sd_raw)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            return (
                StdSymbols.is_simd_or_scalar_kind(sk)
                or sk == StdSymbolKind.int_type
            )
        case _:
            return False


def _ep_collect_source_decls_from_ast(
    cursor: InferCursor,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    loc: Tuple[FileId, UInt32, ScopeId],
    expr: ExprId,
    mut solver: SolverContext,
    span: FileSpan,
    mut out: List[DeclId],
):
    if (
        not expr.is_valid()
        or loc[1] == 0xFFFF_FFFF
        or Int(loc[1]) >= len(dm.files.asts)
    ):
        return
    var work: List[ExprId] = [expr]
    var steps = 0
    while len(work) > 0 and len(out) < 6 and steps < 64:
        steps += 1
        var cur = dm.files.asts[Int(loc[1])].unwrap_parens(work.pop())
        if not cur.is_valid():
            continue
        match dm.files.asts[Int(loc[1])].get_expr(cur).kind:
            case .decl_ref(sym, _):
                var hits = dm.arenas.scopes.lookup_lexical(loc[2], sym)
                if len(hits) > 0:
                    var d = unwrap_import_decl_fast(dm, hits[0])
                    if dm.arenas.decls.is_valid_id(d):
                        var dk = dm.arenas.decls.get_entry(d).kind
                        if (
                            dk == DeclKind.param_decl
                            or dk == DeclKind.alias_decl
                            or dk == DeclKind.fn_decl
                        ):
                            out.append(d)
            case .attr_ref(base_e, msym, _):
                var md = _ep_resolve_attr_member_decl(
                    cursor, dm, diag, loc, base_e, msym, solver, span
                )
                if dm.arenas.decls.is_valid_id(md):
                    var mk = dm.arenas.decls.get_entry(md).kind
                    if mk == DeclKind.param_decl or mk == DeclKind.alias_decl:
                        out.append(md)
            case .unary_op(_, inner) | .call(inner, _):
                work.append(inner)
            case .binary_op(_, a, b) | .if_else(a, _, b):
                work.append(b)
                work.append(a)
            case _:
                pass


def _ep_unwrap_alias_chain(
    cursor: InferCursor,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    loc: Tuple[FileId, UInt32, ScopeId],
    expr: ExprId,
    mut solver: SolverContext,
    span: FileSpan,
) -> Tuple[FileId, UInt32, ExprId, ScopeId]:
    """Follows Mojo-source `alias_decl` chains (`.decl_ref` / `.attr_ref`) up to 16 hops.
    """
    var cf, ca, ce, cs = loc[0], loc[1], expr, loc[2]
    var visited = Set[DeclId]()
    for _ in range(16):
        if ca == 0xFFFF_FFFF or Int(ca) >= len(dm.files.asts):
            break
        var u = dm.files.asts[Int(ca)].unwrap_parens(ce)
        if not u.is_valid():
            break
        var td = DeclId.INVALID
        match dm.files.asts[Int(ca)].get_expr(u).kind:
            case .decl_ref(sym, _):
                var th = dm.arenas.scopes.lookup_lexical(cs, sym)
                if len(th) > 0:
                    td = unwrap_import_decl_fast(dm, th[0])
            case .attr_ref(b_e, msym, _):
                td = _ep_resolve_attr_member_decl(
                    cursor, dm, diag, (cf, ca, cs), b_e, msym, solver, span
                )
            case _:
                pass
        if not dm.arenas.decls.is_valid_id(td) or td in visited:
            break
        visited.add(td)
        if case .some(ai) = _ep_lookup_source_alias_ast(dm, td):
            if ai[3].is_valid():
                cf, ca, ce, cs = ai[0], ai[1], ai[3], ai[4]
                continue
        break
    return (cf, ca, ce, cs)


def _ep_re_eval_scalar_simd_sub(
    cursor: InferCursor,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    loc: Tuple[FileId, UInt32, ScopeId],
    expr: ExprId,
    mut solver: SolverContext,
    span: FileSpan,
) -> TypeId:
    """Re-evaluates `Scalar[dt]`/`SIMD[dt, w]` AST subscript after unwrapping alias chains.
    """
    var ai = Int(loc[1])
    var u = dm.files.asts[ai].unwrap_parens(expr)
    if not u.is_valid():
        return TypeId.INVALID
    var sub_b, sub_sp = ExprId.INVALID, SliceSpan.EMPTY
    if case .subscript(b, sp) = dm.files.asts[ai].get_expr(u).kind:
        sub_b, sub_sp = b, sp
    var sb_u = dm.files.asts[ai].unwrap_parens(sub_b)
    var sbsym: UInt32 = 0
    if sb_u.is_valid():
        if case .decl_ref(bs, _) = dm.files.asts[ai].get_expr(sb_u).kind:
            sbsym = bs
    if sbsym == 0:
        return TypeId.INVALID
    var sbh = dm.arenas.scopes.lookup_lexical(loc[2], sbsym)
    if len(sbh) == 0:
        sbh = dm.lookup_prelude_symbol(diag, sbsym)
    if len(sbh) == 0:
        return TypeId.INVALID
    var sd = unwrap_import_decl_fast(dm, sbh[0])
    var sk = dm.arenas.std_symbols.kind_of_decl(sd)
    var av = dm.files.asts[ai].view_call_args(sub_sp)
    var is_sc, is_sm = (
        sk == StdSymbolKind.scalar and len(av) == 1,
        sk == StdSymbolKind.simd and len(av) == 2,
    )
    if not is_sc and not is_sm:
        return TypeId.INVALID
    var a0, a1 = av[0].value, av[1].value if is_sm else ExprId.INVALID
    var duw = _ep_unwrap_alias_chain(cursor, dm, diag, loc, a0, solver, span)
    try:
        var dlr = dm._lower_ast_to_param_expr(
            diag, duw[0], duw[1], duw[2], duw[3], span
        )
        var w_pe = dm.arenas.param_exprs.make_int(
            1, dm.arenas.types.intern(TypeKind.mlir_index_type())
        )
        if is_sm:
            var wuw = _ep_unwrap_alias_chain(
                cursor, dm, diag, loc, a1, solver, span
            )
            var wlr = dm._lower_ast_to_param_expr(
                diag, wuw[0], wuw[1], wuw[2], wuw[3], span
            )
            w_pe = wlr[0] if not wlr[1] else ParamExprId.INVALID
        if not dlr[1] and dlr[0].is_valid() and w_pe.is_valid():
            return dm.arenas.types.intern(TypeKind.simd_type(dlr[0], w_pe))
    except:
        pass
    return TypeId.INVALID


def _ep_re_eval_single_decl_type(
    cursor: InferCursor,
    init_d: DeclId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    """Re-resolves a source `param_decl`/`alias_decl`/`fn_decl` return type
    after materializing `std` `DType`, unwrapping alias chains up to 16 hops."""
    var target_d = unwrap_import_decl_fast(dm, init_d)
    if not dm.arenas.decls.is_valid_id(target_d):
        return TypeId.INVALID
    _ep_materialize_std_dtype(solver, dm, diag, span)
    var cf, ca, ce, cs = (
        FileId.INVALID,
        UInt32(0xFFFF_FFFF),
        ExprId.INVALID,
        ScopeId.INVALID,
    )
    var ref_span = dm.arenas.decls.get_entry(target_d).span
    if not ref_span.file.is_valid():
        ref_span = span
    if dm.arenas.decls.get_entry(target_d).kind == DeclKind.alias_decl:
        var cur_d = target_d
        var visited_val = Set[DeclId]()
        for _ in range(16):
            if cur_d in visited_val:
                break
            visited_val.add(cur_d)
            var ai_opt = _ep_lookup_source_alias_ast(dm, cur_d)
            if not ai_opt:
                break
            var ai = ai_opt.value()
            if ai[2].is_valid():
                cf, ca, ce, cs = ai[0], ai[1], ai[2], ai[4]
                break
            if not ai[3].is_valid():
                break
            var iu = dm.files.asts[Int(ai[1])].unwrap_parens(ai[3])
            if not iu.is_valid():
                break
            var aloc = (ai[0], ai[1], ai[4])
            var ik = dm.files.asts[Int(ai[1])].get_expr(iu).kind
            if case .call(callee, _) = ik:
                var cal_e = callee
                var c_ds = List[DeclId]()
                _ep_collect_source_decls_from_ast(
                    cursor, dm, diag, aloc, cal_e, solver, ref_span, c_ds
                )
                if (
                    len(c_ds) > 0
                    and dm.arenas.decls.get_entry(c_ds[0]).kind
                    == DeclKind.fn_decl
                ):
                    target_d = c_ds[0]
                else:
                    cf, ca, ce, cs = ai[0], ai[1], cal_e, ai[4]
                break
            var sub_ds = List[DeclId]()
            _ep_collect_source_decls_from_ast(
                cursor, dm, diag, aloc, iu, solver, ref_span, sub_ds
            )
            var next_d = DeclId.INVALID
            for sdi in range(len(sub_ds)):
                var cand = sub_ds[sdi]
                if cand in visited_val:
                    continue
                if dm.arenas.decls.has_signature(cand):
                    var ct = dm.arenas.decls.get_signature(cand).type_id
                    if _ep_is_std_simd_or_scalar_type(ct, dm):
                        next_d = cand
                        break
                if not next_d.is_valid():
                    next_d = cand
            if not dm.arenas.decls.is_valid_id(next_d):
                break
            if dm.arenas.decls.get_entry(next_d).kind == DeclKind.alias_decl:
                cur_d = next_d
                continue
            target_d = next_d
            break
    if not ce.is_valid():
        var te = dm.arenas.decls.get_entry(target_d).copy()
        if te.kind == DeclKind.param_decl and dm.arenas.decls.is_valid_id(
            te.parent_decl
        ):
            if case .some(pr) = _ep_lookup_decl_ast_stmt(dm, te.parent_decl):
                ref pa = dm.files.asts[Int(pr[1])]
                var ps, ok = SliceSpan.EMPTY, True
                match pa.get_stmt(pr[2]).kind:
                    case .def_decl(i):
                        ps = pa.get_def_decl(i).sig.params
                    case .type_decl(i):
                        ps = pa.get_type_decl(i).params
                    case .comptime_decl(i):
                        ps = pa.get_comptime_decl(i).params
                    case _:
                        ok = False
                if ok:
                    var pva = pa.view_params(ps)
                    for pi in range(len(pva)):
                        if pva[pi].name_sym == te.name_sym:
                            cf, ca, ce = pr[0], pr[1], pva[pi].type_expr
                            var psc = dm.arenas.decls.get_entry(
                                te.parent_decl
                            ).scope
                            cs = te.scope if te.scope.is_valid() else psc
                            break
        elif te.kind == DeclKind.fn_decl:
            if case .some(fr) = _ep_lookup_decl_ast_stmt(dm, target_d):
                ref fa = dm.files.asts[Int(fr[1])]
                var fk = fa.get_stmt(fr[2]).kind
                if case .def_decl(i) = fk:
                    cf, ca, ce = (
                        fr[0],
                        fr[1],
                        fa.get_def_decl(i).sig.return_type,
                    )
                    var hs = dm.arenas.decls.has_signature(target_d)
                    cs = dm.arenas.decls.get_signature(
                        target_d
                    ).members_scope if hs else te.scope
    if not ce.is_valid() or ca == 0xFFFF_FFFF:
        return TypeId.INVALID
    var uw = _ep_unwrap_alias_chain(
        cursor, dm, diag, (cf, ca, cs), ce, solver, ref_span
    )
    cf, ca, ce, cs = uw[0], uw[1], uw[2], uw[3]
    var sub_tid = _ep_re_eval_scalar_simd_sub(
        cursor, dm, diag, (cf, ca, cs), ce, solver, ref_span
    )
    if sub_tid.is_valid():
        return sub_tid
    try:
        var r2 = dm._resolve_expr_for_cycles_and_type(
            diag, cf, ca, ce, cs, ref_span
        )
        if not r2[1]:
            if case .some(rt) = r2[0]:
                if rt.is_valid() and not dm.arenas.types.is_error_type(rt):
                    return rt
    except:
        pass
    return TypeId.INVALID


def _ep_re_eval_ep_type(
    cursor: InferCursor,
    ep_expr: ExprId,
    ep_pval: Optional[PValue],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    """Re-evaluates source type when a `SIMD`/`Scalar` dtype slot holds a placeholder.
    """
    var cands = List[DeclId]()
    if case .some(.symbolic_param_expr(se_raw)) = ep_pval:
        var se = unwrap_upcast_downcast_pe(dm, se_raw)
        var n_pe = len(dm.arenas.param_exprs.nodes)
        if se.is_valid() and Int(se.raw) < n_pe:
            match dm.arenas.param_exprs.nodes[Int(se.raw)]:
                case .param_decl_ref(d, _):
                    cands.append(d)
                case .param_op(_, args, _):
                    var av = dm.arenas.param_exprs._snapshot_args(args)
                    for ai in range(len(av)):
                        var au = unwrap_upcast_downcast_pe(dm, av[ai])
                        if au.is_valid() and Int(au.raw) < n_pe:
                            var ank = dm.arenas.param_exprs.nodes[Int(au.raw)]
                            if case .param_decl_ref(d, _) = ank:
                                cands.append(d)
                case _:
                    pass
    if _has_ast(cursor, dm) and ep_expr.is_valid():
        var cloc = (cursor.file_id, cursor.ast_idx, cursor.scope)
        _ep_collect_source_decls_from_ast(
            cursor, dm, diag, cloc, ep_expr, solver, span, cands
        )
    var tried = Set[DeclId]()
    for ci in range(len(cands)):
        var cd = unwrap_import_decl_fast(dm, cands[ci])
        if not dm.arenas.decls.is_valid_id(cd) or cd in tried:
            continue
        tried.add(cd)
        var re_t = _ep_re_eval_single_decl_type(
            cursor, cd, solver, dm, diag, span
        )
        if re_t.is_valid() and _ep_is_std_simd_or_scalar_type(re_t, dm):
            return re_t
    return TypeId.INVALID


def _ep_is_valid_int_type(
    cursor: InferCursor,
    ep_expr: ExprId,
    ep_tid: TypeId,
    ep_pval: Optional[PValue],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    allow_re_eval: Bool = True,
) -> Bool:
    """Validates that the `_unsafe_get_enum_payload[id]()` parameter operand has
    exact `Int` / `IntLiteral` / `Scalar[DType.int]` / `SIMD[DType.int, 1]` type.
    """
    if ep_pval:
        match ep_pval.value():
            case (
                .int_val(_, _)
                | .bigint_val(_, _, _)
                | .symbolic_param_expr(_)
                | .struct_val(_, _)
                | .error_pval(_)
            ):
                pass
            case _:
                return False
    var check_tid = ep_tid
    if not check_tid.is_valid():
        if case .some(.int_val(_, iv_tid)) = ep_pval:
            check_tid = iv_tid
    if not check_tid.is_valid():
        return True
    var ep_ct = pre_align_param(
        resolve_type_projection_sema(check_tid, solver, dm, diag, span),
        dm.arenas.types,
    )
    if ep_ct.is_valid() and Int(ep_ct.raw) < Int(dm.arenas.types.count()):
        if case .ref_type(ep_inner, _, _) = dm.arenas.types.get(ep_ct).kind:
            ep_ct = pre_align_param(
                resolve_type_projection_sema(ep_inner, solver, dm, diag, span),
                dm.arenas.types,
            )
    if not ep_ct.is_valid() or Int(ep_ct.raw) >= Int(dm.arenas.types.count()):
        return False
    var std_int_dt = _resolve_std_int_dtype_code(solver, dm, diag, span)
    var check_dt: ParamExprId
    var check_sz = ParamExprId.INVALID
    var need_sz = False
    match dm.arenas.types.get(ep_ct).kind:
        case (
            .mlir_index_type()
            | .pop_int_literal_type()
            | .param_index_type(_, _)
            | .param_decl_type(_)
            | .type_projection(_, _, _)
            | .mlir_deferred_type(_)
        ):
            return True
        case .simd_type(dt_e, sz_e):
            check_dt = dt_e
            check_sz = sz_e
            need_sz = True
        case .struct_type(esd_raw, epspan):
            var esd = unwrap_import_decl_fast(dm, esd_raw)
            var ek = dm.arenas.std_symbols.kind_of_decl(esd)
            if ek == StdSymbolKind.int_type or ek == StdSymbolKind.int_literal:
                return True
            var pv = dm.arenas.types.param_slice_view(epspan)
            if ek == StdSymbolKind.scalar and len(pv) >= 1:
                check_dt = pv[0]
            elif ek == StdSymbolKind.simd and len(pv) >= 2:
                check_dt = pv[0]
                check_sz = pv[1]
                need_sz = True
            else:
                return False
        case _:
            return False
    if not check_dt.is_valid():
        return False
    var dt_opt: Optional[UInt16] = None
    if case .some(.dtype_val(dt)) = _ep_eval_pe_to_pvalue(
        check_dt, solver, dm, diag, span, True
    ):
        dt_opt = dt
    if not dt_opt and allow_re_eval:
        var udt = unwrap_upcast_downcast_pe(dm, check_dt)
        var is_ph = False
        if udt.is_valid() and Int(udt.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(udt.raw)]:
                case .value(.type_val(_)) | .value(.origin_val(_)):
                    is_ph = True
                case _:
                    pass
        if is_ph:
            var re_t = _ep_re_eval_ep_type(
                cursor, ep_expr, ep_pval, solver, dm, diag, span
            )
            if re_t.is_valid() and re_t != ep_ct:
                return _ep_is_valid_int_type(
                    cursor,
                    ep_expr,
                    re_t,
                    ep_pval,
                    solver,
                    dm,
                    diag,
                    span,
                    False,
                )
    if not dt_opt or dt_opt.value() != std_int_dt:
        return False
    if not need_sz:
        return True
    if not check_sz.is_valid():
        return False
    if case .some(.int_val(w, _)) = _ep_eval_pe_to_pvalue(
        check_sz, solver, dm, diag, span, False
    ):
        return w == 1
    return False


def _ep_resolve_shadowed_param_decl(
    cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ep_expr: ExprId,
    span: FileSpan,
) -> Optional[Tuple[TypeId, Optional[PValue]]]:
    """Resolves bare `.decl_ref` shadowed by an inner lexical `param_decl`."""
    if not _has_ast(cursor, dm):
        return None
    var ep_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(ep_expr)
    var esym: UInt32 = 0
    if ep_u.is_valid():
        if case .decl_ref(s, _) = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(ep_u).kind
        ):
            esym = s
    if esym == 0 or not (
        cursor.local_sym_decls.find(esym).__bool__()
        or cursor.local_sym_cvalues.find(esym).__bool__()
    ):
        return None
    var lh = dm.arenas.scopes.lookup_lexical(cursor.scope, esym)
    if len(lh) == 0:
        return None
    var ld = unwrap_import_decl_fast(dm, lh[0])
    if not dm.arenas.decls.is_valid_id(ld) or (
        dm.arenas.decls.get_entry(ld).kind != DeclKind.param_decl
    ):
        return None
    var ldist = _ep_scope_distance(
        dm, cursor.scope, dm.arenas.decls.get_entry(ld).scope
    )
    if case .some(ald) = cursor.local_sym_decls.find(esym):
        if (
            dm.arenas.decls.is_valid_id(ald)
            and _ep_scope_distance(
                dm, cursor.scope, dm.arenas.decls.get_entry(ald).scope
            )
            <= ldist
        ):
            return None
    if not dm.arenas.decls.has_signature(ld):
        try:
            _ = solver.materialize_decl_sig(dm, diag, ld, span)
        except:
            pass
    if not dm.arenas.decls.has_signature(ld):
        return None
    var ptid = dm.arenas.decls.get_signature(ld).type_id
    return (
        ptid,
        Optional[PValue](
            PValue.symbolic_param_expr(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(ld, ptid)
                )
            )
        ),
    )


def _ep_resolve_union_ret_type(
    cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ep_expr: ExprId,
    ep_tid: TypeId,
    ep_pval: Optional[PValue],
    ub_cv: CValue,
    u_eff: TypeId,
    u_decl: DeclId,
    u_pspan: SliceSpan,
    span: FileSpan,
) -> Tuple[TypeId, String, String]:
    """Validates `_unsafe_get_enum_payload[id]()` operand and resolves its return `ref` type,
    or returns `(TypeId.INVALID, diag_code, diag_suffix)`."""
    var tid = ep_tid
    var pval = ep_pval
    if case .some(sp) = _ep_resolve_shadowed_param_decl(
        cursor, solver, dm, diag, ep_expr, span
    ):
        tid, pval = sp[0], sp[1]
    if _ep_expr_uses_runtime_value(cursor, solver, dm, diag, ep_expr, span):
        return (
            TypeId.INVALID,
            "non-comptime-value-in-comptime",
            "cannot use a dynamic value in a parameter list",
        )
    if not _ep_is_valid_int_type(
        cursor, ep_expr, tid, pval, solver, dm, diag, span
    ):
        return (TypeId.INVALID, "type-mismatch", "parameter 'id' expects 'Int'")
    var eff_oid = ub_cv.origin
    if not eff_oid.is_valid():
        var u_mut = (
            OriginMutability.mut() if ub_cv.category
            == ValueCategory.lvalue else OriginMutability.imm()
        )
        eff_oid = dm.arenas.origins.intern_untracked_origin(u_mut)
    if case .some(.int_val(k64, _)) = pval:
        var case_idx = Int(k64)
        if not dm.arenas.decls.has_body(u_decl):
            try:
                _ = dm.materialize_decl_body(diag, u_decl, span)
            except:
                pass
        var u_cases = List[DeclId]()
        if dm.arenas.decls.has_body(u_decl):
            var ubody = dm.arenas.decls.get_body(u_decl).copy()
            var uch = dm.arenas.decls.decl_ids_view(ubody.child_decls)
            for uci in range(len(uch)):
                if (
                    dm.arenas.decls.is_valid_id(uch[uci])
                    and dm.arenas.decls.get_entry(uch[uci]).kind
                    == DeclKind.enum_case_decl
                ):
                    u_cases.append(uch[uci])
        if case_idx < 0 or case_idx >= len(u_cases):
            return (
                TypeId.INVALID,
                "invalid-param-value",
                "case index "
                + String(case_idx)
                + " out of range for union with "
                + String(len(u_cases))
                + " case(s)",
            )
        var cdecl = u_cases[case_idx]
        if not dm.arenas.decls.has_signature(cdecl):
            try:
                _ = solver.materialize_decl_sig(dm, diag, cdecl, span)
            except:
                pass
        if not dm.arenas.decls.has_signature(cdecl):
            return (
                TypeId.INVALID,
                "comptime-eval-error",
                "unable to resolve union case payload type",
            )
        var sub_ctid = _substitute_type_with_struct_and_fn(
            dm.arenas.decls.get_signature(cdecl).type_id,
            u_eff,
            u_decl,
            u_pspan,
            DeclId.INVALID,
            List[ParamExprId](),
            dm,
            diag,
            span,
        )
        var payload_tid = resolve_type_projection_sema(
            sub_ctid, solver, dm, diag, span
        )
        return (
            dm.arenas.types.intern(
                TypeKind.ref_type(payload_tid, eff_oid, UInt32(0))
            ),
            "",
            "",
        )
    if case .some(.bigint_val(_, _, _)) = pval:
        return (
            TypeId.INVALID,
            "invalid-param-value",
            "case index out of range",
        )
    return (
        dm.arenas.types.intern(
            TypeKind.ref_type(
                dm.arenas.types.intern(TypeKind.type_type()), eff_oid, UInt32(0)
            )
        ),
        "",
        "",
    )


def _synthesize_union_enum_payload_subscript(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    args_span: SliceSpan,
    ub_cv: CValue,
    u_eff: TypeId,
    u_decl: DeclId,
    u_pspan: SliceSpan,
    span: FileSpan,
) -> AnyValuePayload:
    var ep_ast_args = _ast_call_args_to_param_and_runtime(
        dm.files.asts[Int(cursor.ast_idx)], args_span
    )
    var ep_ops = _eval_call_args_to_operands(
        hooks, cursor, cf_ctx, solver, dm, diag, ep_ast_args, is_param_args=True
    )
    var err_code: String
    var err_suf: String
    var ret_t = TypeId.INVALID
    if len(ep_ops) == 0:
        err_code, err_suf = (
            "missing-required-param",
            "missing required parameter 'id'",
        )
    elif len(ep_ops) > 1 or (
        ep_ops[0].keyword_sym != 0
        and dm.arenas.interner.resolve_ref(ep_ops[0].keyword_sym) != "id"
    ):
        err_code, err_suf = "no-matching-overload", "unexpected parameter"
    else:
        var ep_pval: Optional[PValue]
        var ep_tid: TypeId
        var ep_err: Optional[DiagId] = None
        if case .uvalue(_) = ep_ops[0].value:
            var u_ep_cv = hooks.coerce_to_dest(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                ep_ops[0].value,
                ep_ops[0].expr,
                ExprDest.unguided(ExprContext.value),
            )
            ep_pval, ep_tid = u_ep_cv.pval, u_ep_cv.type_id
            var u_ep_ct = dm.arenas.types.resolve_canonical(u_ep_cv.type_id)
            if dm.arenas.types.is_error_type(u_ep_ct):
                if case .error_type(d) = dm.arenas.types.get(u_ep_ct).kind:
                    ep_err = d
        else:
            var ext_ep = _extract_operand_pval_and_type(
                ep_ops[0], solver.m4, dm.arenas.types
            )
            ep_pval, ep_tid, ep_err = ext_ep[0], ext_ep[1], ext_ep[2]
        if ep_err or (
            ep_tid.is_valid()
            and dm.arenas.types.is_error_type(
                dm.arenas.types.resolve_canonical(ep_tid)
            )
        ):
            var ed_ep = ep_err.value() if ep_err else DiagId.INVALID
            if not ed_ep.is_valid() and ep_tid.is_valid():
                var ect_ep = dm.arenas.types.resolve_canonical(ep_tid)
                if case .error_type(d) = dm.arenas.types.get(ect_ep).kind:
                    ed_ep = d
            if ed_ep.is_valid():
                _ = _poison_expr(
                    cursor,
                    solver,
                    dm,
                    expr,
                    ExprDest.unguided(ExprContext.value),
                    ed_ep,
                )
            return AnyValuePayload.error_val(ed_ep)
        var rr = _ep_resolve_union_ret_type(
            cursor,
            solver,
            dm,
            diag,
            ep_ops[0].expr,
            ep_tid,
            ep_pval,
            ub_cv,
            u_eff,
            u_decl,
            u_pspan,
            span,
        )
        ret_t, err_code, err_suf = rr[0], rr[1], rr[2]
    if err_code.byte_length() > 0:
        var did = diag.emit(
            err_code,
            span,
            "invalid call to '_unsafe_get_enum_payload': " + err_suf,
        )
        _ = _poison_expr(
            cursor, solver, dm, expr, ExprDest.unguided(ExprContext.value), did
        )
        return AnyValuePayload.error_val(did)
    var ep_fn_t = dm.arenas.types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ret_t,
            _plain_fn_meta_idx(dm.arenas.types),
        )
    )
    _record_expr(cursor, solver, expr, ep_fn_t)
    var ep_cvi = solver.m4.push_cvalue(
        CValue(ep_fn_t, OriginId.INVALID, ValueCategory.rvalue, True, None)
    )
    return AnyValuePayload.cvalue_idx(ep_cvi)


@inline(.never)
def _synth_sub_downcast(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_e: ExprId,
    args_span: SliceSpan,
) -> Optional[AnyValuePayload]:
    var dc_sub_t = _try_eval_builtin_downcast_type_expr(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        base_e,
        args_span,
        cursor.scope,
    )
    if dc_sub_t.is_valid():
        if dm.arenas.types.is_error_type(dc_sub_t):
            var ed_dc = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(dc_sub_t).kind:
                ed_dc = d
            return Optional[AnyValuePayload](AnyValuePayload.error_val(ed_dc))
        var dc_mt = dm.arenas.types.make_meta_type(dc_sub_t)
        var dc_pval = PValue.type_val(dc_sub_t)
        if _has_ast(cursor, dm):
            var dc_av = dm.files.asts[Int(cursor.ast_idx)].view_call_args(
                args_span
            )
            if len(dc_av) >= 2 and dc_av[1].value.is_valid():
                var dc_arg1 = dc_av[1].value
                var _sp_dc_td = diag.begin_spec_scope()
                var dc_tok = solver.begin_trial(diag)
                var dc_tr_tid = _eval_type_expr(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    dc_arg1,
                    cursor.scope,
                )
                solver.rollback_trial(dc_tok, diag)
                diag.end_spec_scope_rollback(_sp_dc_td)
                var dc_tr_c = pre_align_param(dc_tr_tid, dm.arenas.types)
                if dc_tr_c.is_valid() and Int(dc_tr_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    var dc_pe = dm.arenas.param_exprs.make_type(dc_sub_t)
                    var wrapped_dc = False
                    match dm.arenas.types.get(dc_tr_c).kind:
                        case .trait_type(tref_dc):
                            dc_pe = dm.arenas.param_exprs.intern(
                                ParamExprNode.downcast(dc_pe, tref_dc)
                            )
                            wrapped_dc = True
                        case .trait_intersection(tsp_dc):
                            var tv_dc = dm.arenas.types.trait_ref_slice_view(
                                tsp_dc
                            )
                            var tlist_dc = List[TraitRefId](capacity=len(tv_dc))
                            for ti_dc in range(len(tv_dc)):
                                tlist_dc.append(tv_dc[ti_dc])
                            for ti_dc in range(len(tlist_dc)):
                                dc_pe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.downcast(
                                        dc_pe, tlist_dc[ti_dc]
                                    )
                                )
                                wrapped_dc = True
                        case _:
                            pass
                    if wrapped_dc:
                        dc_pval = PValue.symbolic_param_expr(dc_pe)
        _record_expr(cursor, solver, expr, dc_mt)
        var dc_cvi = solver.m4.push_cvalue(
            CValue(
                dc_mt,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](dc_pval),
            )
        )
        return Optional[AnyValuePayload](AnyValuePayload.cvalue_idx(dc_cvi))

    return None


@inline(.never)
def _synth_sub_union_enum_payload(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_e: ExprId,
    args_span: SliceSpan,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    if _has_ast(cursor, dm):
        var bu_ep = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(base_e)
        if bu_ep.is_valid():
            if case .attr_ref(u_base_e, ep_msym, _) = (
                dm.files.asts[Int(cursor.ast_idx)].get_expr(bu_ep).kind
            ):
                if (
                    dm.arenas.interner.resolve_ref(ep_msym)
                    == "_unsafe_get_enum_payload"
                ):
                    var u_base_copy = u_base_e
                    var ub_av = hooks.synthesize(
                        cursor, cf_ctx, solver, dm, diag, u_base_copy
                    )
                    if case .cvalue_idx(_) = ub_av:
                        var ub_cv = hooks.coerce_to_dest(
                            cursor,
                            cf_ctx,
                            solver,
                            dm,
                            diag,
                            ub_av,
                            u_base_copy,
                            ExprDest.unguided(ExprContext.value),
                        )
                        if not dm.arenas.types.is_error_type(ub_cv.type_id):
                            var u_eff = resolve_type_projection_sema(
                                ub_cv.type_id, solver, dm, diag, span
                            )
                            if case .some(ust_tup) = (
                                _extract_struct_type_and_params(
                                    dm.arenas.types, u_eff
                                )
                            ):
                                var u_decl = unwrap_import_decl_fast(
                                    dm, ust_tup[0]
                                )
                                var u_pspan = ust_tup[1]
                                if (
                                    dm.arenas.decls.is_valid_id(u_decl)
                                    and dm.arenas.decls.get_entry(u_decl).kind
                                    == DeclKind.union_decl
                                ):
                                    return Optional[AnyValuePayload](
                                        _synthesize_union_enum_payload_subscript(
                                            hooks,
                                            cursor,
                                            cf_ctx,
                                            solver,
                                            dm,
                                            diag,
                                            expr,
                                            args_span,
                                            ub_cv,
                                            u_eff,
                                            u_decl,
                                            u_pspan,
                                            span,
                                        )
                                    )

    return None


@inline(.never)
def _synth_sub_origin_interior(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_e: ExprId,
    args_span: SliceSpan,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    """Resolves `origin._get_owned_interior[tag]` directly into the canonical
    interior `OriginId` value (matching `comptime_dag_ctrl.mojo` and
    `sig_finalize.mojo`), avoiding empty `Origin` struct fallback values."""
    if not _has_ast(cursor, dm) or args_span.count != 1:
        return None
    var bu_oi = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(base_e)
    if not bu_oi.is_valid():
        return None
    if case .attr_ref(ob_e, oi_msym, _) = (
        dm.files.asts[Int(cursor.ast_idx)].get_expr(bu_oi).kind
    ):
        if dm.arenas.interner.resolve_ref(oi_msym) != "_get_owned_interior":
            return None
        var ob_copy = ob_e
        var arg0_e = (
            dm.files.asts[Int(cursor.ast_idx)]
            .view_call_args(args_span)[0]
            .value
        )
        var ob_cv = hooks.check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ob_copy,
            ExprDest.unguided(ExprContext.value),
        )
        if dm.arenas.types.is_error_type(ob_cv.type_id):
            return None
        var oi_base_oid = OriginId.INVALID
        if case .some(ob_pv) = ob_cv.pval:
            if case .some(bo_pv) = extract_origin_id_from_pval(ob_pv, dm):
                oi_base_oid = bo_pv
        if not oi_base_oid.is_valid():
            oi_base_oid = _extract_origin_id_from_origin_struct_type(
                dm, ob_cv.type_id
            )
        if not oi_base_oid.is_valid():
            return None
        var tag_cv = hooks.check(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            arg0_e,
            ExprDest.unguided(ExprContext.value),
        )
        var oi_tag_sym = UInt32(0)
        if case .some(.string_val(ts_oi)) = tag_cv.pval:
            oi_tag_sym = ts_oi
        if oi_tag_sym == 0:
            return None
        var oi_out = oi_base_oid
        if not dm.arenas.origins._origin_is_subtree_for_field(oi_base_oid):
            try:
                oi_out = dm.arenas.origins.intern_interior(
                    oi_base_oid, oi_tag_sym
                )
            except:
                oi_out = oi_base_oid
        var om_oi = (
            dm.arenas.origins.mutability_of(oi_out) if oi_out.is_valid()
            and Int(oi_out.raw)
            < Int(dm.arenas.origins.count()) else OriginMutability.imm()
        )
        var oi_tid = dm.arenas.types.intern(TypeKind.origin_type(om_oi))
        _record_expr(cursor, solver, expr, oi_tid)
        var oi_cv = CValue(
            oi_tid,
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            Optional[PValue](PValue.origin_val(oi_out)),
        )
        cursor.record_expr_cvalue(expr, oi_cv)
        var cvi_oi = solver.m4.push_cvalue(oi_cv^)
        return Optional[AnyValuePayload](AnyValuePayload.cvalue_idx(cvi_oi))
    return None


@inline(.never)
def _synth_sub_meta_comptime_eval(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_cv: CValue,
    sub_has_uval_parg: Bool,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    if not sub_has_uval_parg and not generator_requires_phase3_subscript_eval(
        base_cv.pval, dm
    ):
        var prev_opq_sub = cf_ctx.exec.next_opaque_fallback_id
        var ct_tok = solver.eval_ctx.begin_speculative_diags()
        var er = eval_comptime_ast_expr(
            cursor.file_id,
            cursor.ast_idx,
            expr,
            cursor.scope,
            dm,
            diag,
            solver.eval_ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
        solver.eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
        if er.kind != EvalOutcomeKind.error_poisoned:
            var sub_tv = TypeId.INVALID
            var sub_pv = er.value
            match er.value:
                case .origin_val(ov_sub):
                    if ov_sub.is_valid() and Int(ov_sub.raw) < Int(
                        dm.arenas.origins.count()
                    ):
                        var om_sub = dm.arenas.origins.mutability_of(ov_sub)
                        var ot_sub = dm.arenas.types.intern(
                            TypeKind.origin_type(om_sub)
                        )
                        _record_expr(cursor, solver, expr, ot_sub)
                        var cvi_o = solver.m4.push_cvalue(
                            CValue(
                                ot_sub,
                                OriginId.INVALID,
                                ValueCategory.pvalue,
                                True,
                                Optional[PValue](PValue.origin_val(ov_sub)),
                            )
                        )
                        return Optional[AnyValuePayload](
                            AnyValuePayload.cvalue_idx(cvi_o)
                        )
                case .type_val(tv):
                    sub_tv = tv
                case .singleton_val(tv):
                    sub_tv = tv
                    sub_pv = PValue.type_val(tv)
                case _:
                    pass
            var sub_has_unresolved_type_type = (
                sub_tv == dm.arenas.types.type_type()
            )
            if not sub_has_unresolved_type_type and sub_tv.is_valid():
                var chk_q = List[TypeId]()
                chk_q.append(sub_tv)
                var qi_chk = 0
                while qi_chk < len(chk_q) and qi_chk < 16:
                    var stv_c0 = pre_align_param(chk_q[qi_chk], dm.arenas.types)
                    qi_chk += 1
                    if not stv_c0.is_valid() or Int(stv_c0.raw) >= Int(
                        dm.arenas.types.count()
                    ):
                        continue
                    if case .struct_type(_, stv_psp0) = dm.arenas.types.get(
                        stv_c0
                    ).kind:
                        var stv_pv0 = dm.arenas.types.param_slice_view(stv_psp0)
                        for stvi in range(len(stv_pv0)):
                            var spe0 = stv_pv0[stvi]
                            if spe0.is_valid() and Int(spe0.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(spe0.raw)
                                ]:
                                    case .value(.type_val(stv_in)):
                                        if (
                                            stv_in
                                            == dm.arenas.types.type_type()
                                        ):
                                            sub_has_unresolved_type_type = True
                                            break
                                        elif stv_in.is_valid():
                                            chk_q.append(stv_in)
                                    case .value(.generator_val(gv_d, gv_args)):
                                        var gv_du = unwrap_import_decl_fast(
                                            dm, gv_d
                                        )
                                        if not (
                                            not gv_args.is_empty()
                                            and dm.arenas.decls.is_valid_id(
                                                gv_du
                                            )
                                            and dm.arenas.decls.get_entry(
                                                gv_du
                                            ).kind
                                            == DeclKind.fn_decl
                                        ):
                                            sub_has_unresolved_type_type = True
                                            break
                                    case .value(.none_val()):
                                        sub_has_unresolved_type_type = True
                                        break
                                    case .value(.struct_val(sv_ct0, sv_f0)):
                                        var sv_ct0c = pre_align_param(
                                            sv_ct0, dm.arenas.types
                                        )
                                        if (
                                            sv_f0.is_empty()
                                            and sv_ct0c.is_valid()
                                            and Int(sv_ct0c.raw)
                                            < Int(dm.arenas.types.count())
                                        ):
                                            if case .struct_type(
                                                sv_sd0, sv_psp0
                                            ) = dm.arenas.types.get(
                                                sv_ct0c
                                            ).kind:
                                                if sv_psp0.is_empty() and dm.arenas.std_symbols.is_kind(
                                                    unwrap_import_decl_fast(
                                                        dm, sv_sd0
                                                    ),
                                                    StdSymbolKind.compilation_target,
                                                ):
                                                    sub_has_unresolved_type_type = (
                                                        True
                                                    )
                                                    break
                                    case _:
                                        pass
                    if sub_has_unresolved_type_type:
                        break
            if (
                sub_tv.is_valid()
                and not sub_has_unresolved_type_type
                and not _ast_expr_contains_downcast(
                    dm.files.asts[Int(cursor.ast_idx)], dm, expr
                )
                and not dm.arenas.types.is_error_type(sub_tv)
                and sub_tv != dm.arenas.types.none_type()
                and cf_ctx.exec.next_opaque_fallback_id == prev_opq_sub
                and not _type_contains_error(sub_tv, dm)
                and not _needs_ast_param_type_re_eval(sub_tv, dm)
            ):
                var filled_tv = _fill_struct_default_ellipsis_params(sub_tv, dm)
                if filled_tv != sub_tv:
                    sub_tv = filled_tv
                    sub_pv = PValue.type_val(sub_tv)
                var tvc = pre_align_param(sub_tv, dm.arenas.types)
                if tvc.is_valid() and Int(tvc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(sd_tv, psp_tv) = (
                        dm.arenas.types.get(tvc).kind
                    ):
                        var sb_tv = check_struct_param_trait_bounds_kind(
                            sd_tv, psp_tv, solver, dm, diag, span
                        )
                        if not sb_tv[0]:
                            var sbt_code = (
                                "type-mismatch" if sb_tv[2]
                                == CandidateFailKind.arg_type_mismatch else "trait-not-implemented"
                            )
                            var did_sbt = diag.emit(sbt_code, span, sb_tv[1])
                            if cursor.file_id.is_valid():
                                cursor.poisoned_exprs.add(
                                    _p3_key(cursor.file_id, expr)
                                )
                            return Optional[AnyValuePayload](
                                AnyValuePayload.error_val(did_sbt)
                            )
                var mt = dm.arenas.types.make_meta_type(sub_tv)
                _record_expr(cursor, solver, expr, mt)
                var cvi = solver.m4.push_cvalue(
                    CValue(
                        mt,
                        OriginId.INVALID,
                        ValueCategory.pvalue,
                        True,
                        Optional[PValue](sub_pv),
                    )
                )
                return Optional[AnyValuePayload](
                    AnyValuePayload.cvalue_idx(cvi)
                )

    return None


@inline(.never)
def _synth_sub_extract_gen_info(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    base_cv: CValue,
    span: FileSpan,
    mut gen_gd: DeclId,
    mut gen_bound_outer: SliceSpan,
    mut gen_gp_span: SliceSpan,
    mut gen_body_tid: TypeId,
    mut gen_body_pid: ParamExprId,
):
    if case .some(.generator_val(gd_raw, bo_sp)) = base_cv.pval:
        gen_gd = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, gd_raw, span
        )
        gen_bound_outer = bo_sp
    var bct = pre_align_param(base_cv.type_id, dm.arenas.types)
    if bct.is_valid() and Int(bct.raw) < Int(dm.arenas.types.count()):
        if case .generator_type(gp_s, b_t, _) = dm.arenas.types.get(bct).kind:
            gen_gp_span = gp_s
            gen_body_tid = b_t
    if dm.arenas.decls.is_valid_id(gen_gd):
        var need_mat_gg = not dm.arenas.decls.has_signature(gen_gd)
        if (
            not need_mat_gg
            and dm.arenas.decls.get_entry(gen_gd).source_kind
            == DeclOriginSource.mojo_source
            and gen_gd not in dm.finalized_sig_decls
        ):
            var sg_pre = pre_align_param(
                dm.arenas.decls.get_signature(gen_gd).type_id, dm.arenas.types
            )
            if (
                not sg_pre.is_valid()
                or sg_pre == dm.arenas.types.type_type()
                or sg_pre == dm.arenas.types.non_struct_type()
            ):
                need_mat_gg = True
            elif Int(sg_pre.raw) < Int(dm.arenas.types.count()):
                if case .mlir_deferred_type(_) = dm.arenas.types.get(
                    sg_pre
                ).kind:
                    need_mat_gg = True
        if need_mat_gg:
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
                if case .generator_type(gp_s2, b_t2, _) = dm.arenas.types.get(
                    gsig_t
                ).kind:
                    gen_gp_span = gp_s2
                    gen_body_tid = b_t2
        if gen_gp_span.is_empty():
            gen_gp_span = dm.arenas.decls.get_param_specs(gen_gd)
        var gkind = dm.arenas.decls.get_entry(gen_gd).kind
        if (
            gkind == DeclKind.alias_decl
            and not dm.arenas.decls.has_body(gen_gd)
            and not dm.active_decls.contains(gen_gd)
        ):
            try:
                _ = dm.materialize_decl_body(diag, gen_gd, span)
            except:
                pass
        if dm.arenas.decls.has_body(gen_gd):
            if case .some(bcv) = dm.arenas.decls.get_body(
                gen_gd
            ).comptime_value:
                match bcv:
                    case .symbolic_param_expr(bpid):
                        gen_body_pid = bpid
                    case .type_val(bt):
                        if (
                            not gen_body_tid.is_valid()
                            or _needs_ast_param_type_re_eval(gen_body_tid, dm)
                        ):
                            gen_body_tid = bt
                    case .singleton_val(bt):
                        if (
                            not gen_body_tid.is_valid()
                            or _needs_ast_param_type_re_eval(gen_body_tid, dm)
                        ):
                            gen_body_tid = bt
                    case _:
                        pass


@inline(.never)
def _synth_sub_eval_and_validate_pargs(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_cv: CValue,
    gen_gd: DeclId,
    ast_pargs: List[AstCallArg],
    sub_has_uval_parg: Bool,
    span: FileSpan,
    mut p_ops: List[CallOperand],
    mut p_wild_idxs: List[Int],
    mut has_trailing_ellipsis_sub: Bool,
) -> Optional[AnyValuePayload]:
    if sub_has_uval_parg and _has_ast(cursor, dm):
        p_ops = List[CallOperand](capacity=len(ast_pargs))
        for pi in range(len(ast_pargs)):
            var pa = ast_pargs[pi]
            if pa.value.is_valid() and _is_deferred_if_else_uvalue_arg(
                dm.files.asts[Int(cursor.ast_idx)], pa.value
            ):
                var ustyle = ArgUnpackStyle.keyword if (
                    pa.keyword_sym != 0
                    or pa.unpack_style == AstArgUnpackStyle.keyword
                ) else ArgUnpackStyle.positional
                p_ops.append(
                    CallOperand(
                        pa.value,
                        AnyValuePayload.uvalue(
                            UValue.inferred_base_attr_ref(pa.value)
                        ),
                        pa.keyword_sym,
                        ustyle,
                    )
                )
            else:
                var single_pa: List[AstCallArg] = [pa]
                var ev_pa = _eval_call_args_to_operands(
                    hooks, cursor, cf_ctx, solver, dm, diag, single_pa, True
                )
                if len(ev_pa) > 0:
                    p_ops.append(ev_pa[0].copy())
        var sub_pspecs = extract_type_or_gen_param_specs(
            dm, diag, solver, base_cv.type_id, gen_gd, span
        )
        if case .some(sub_err_av) = probe_param_uvalues_against_specs(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            expr,
            sub_pspecs,
            p_ops,
            True,
            span,
        ):
            return Optional[AnyValuePayload](sub_err_av.copy())
    else:
        p_ops = _eval_call_args_to_operands(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_pargs,
            is_param_args=True,
        )
    if _has_ast(cursor, dm):
        for wi in range(len(ast_pargs)):
            if ast_pargs[wi].value.is_valid():
                var wu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                    ast_pargs[wi].value
                )
                if wu.is_valid():
                    var wk = (
                        dm.files.asts[Int(cursor.ast_idx)].get_expr(wu).kind
                    )
                    if case .ellipsis_lit() = wk:
                        has_trailing_ellipsis_sub = True
                    elif case .discard_lit() = wk:
                        p_wild_idxs.append(wi)
                    elif case .decl_ref(wsym, _) = wk:
                        if wsym == StringInterner.SYM_WILDCARD:
                            p_wild_idxs.append(wi)
    for p_chk_i in range(len(p_ops)):
        if case .error_val(p_ed) = p_ops[p_chk_i].value:
            var err_d = p_ed
            if not err_d.is_valid():
                err_d = diag.emit(
                    "invalid-expr",
                    span,
                    "invalid type or parameter argument",
                )
            return Optional[AnyValuePayload](AnyValuePayload.error_val(err_d))
        elif case .cvalue_idx(p_cvi) = p_ops[p_chk_i].value:
            if Int(p_cvi) < len(solver.m4.cvalues):
                if case .some(rt_sym_p) = _find_rt_local_decl_ref_param_arg(
                    cursor, solver, dm, p_ops[p_chk_i].expr, p_cvi
                ):
                    var rt_nm = String(dm.arenas.interner.resolve_ref(rt_sym_p))
                    var rt_msg = (
                        "cannot use a dynamic value '"
                        + rt_nm
                        + "' in parameter list"
                    )
                    var did_rt = solver.eval_ctx._emit_diag(
                        diag,
                        "non-comptime-value-in-comptime",
                        span,
                        rt_msg,
                    ) if (
                        len(solver.eval_ctx.active_spec_stack) > 0
                    ) else diag.emit(
                        "non-comptime-value-in-comptime", span, rt_msg
                    )
                    if cursor.file_id.is_valid():
                        cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
                    return Optional[AnyValuePayload](
                        AnyValuePayload.error_val(did_rt)
                    )
                var p_tid = solver.m4.cvalues[Int(p_cvi)].type_id
                if _type_contains_error(p_tid, dm):
                    var err_d = DiagId.INVALID
                    if case .error_type(ed0) = dm.arenas.types.get(
                        pre_align_param(p_tid, dm.arenas.types)
                    ).kind:
                        err_d = ed0
                    if not err_d.is_valid():
                        err_d = diag.emit(
                            "invalid-expr",
                            span,
                            "invalid type or parameter argument",
                        )
                    return Optional[AnyValuePayload](
                        AnyValuePayload.error_val(err_d)
                    )
    if (
        dm.arenas.decls.is_valid_id(gen_gd)
        and dm.arenas.decls.get_entry(gen_gd).kind == DeclKind.alias_decl
        and dm.arenas.std_symbols.is_kind(gen_gd, StdSymbolKind.some)
        and len(p_ops) == 1
    ):
        if case .cvalue_idx(sp_cvi) = p_ops[0].value:
            if Int(sp_cvi) < len(solver.m4.cvalues):
                var sp_cv = solver.m4.cvalues[Int(sp_cvi)].copy()
                var sp_in = TypeId.INVALID
                if case .some(.type_val(tv)) = sp_cv.pval:
                    sp_in = tv
                elif case .some(.singleton_val(tv)) = sp_cv.pval:
                    sp_in = tv
                elif case .some(mi) = _is_meta_type_val(dm, sp_cv.type_id):
                    sp_in = mi
                if sp_in.is_valid() and not dm.arenas.types.is_error_type(
                    sp_in
                ):
                    var some_t = make_some_trait_type(
                        dm.arenas,
                        pre_align_param(sp_in, dm.arenas.types),
                    )
                    var mt_some = dm.arenas.types.make_meta_type(some_t)
                    _record_expr(cursor, solver, expr, mt_some)
                    var cvi_some = solver.m4.push_cvalue(
                        CValue(
                            mt_some,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](PValue.type_val(some_t)),
                        )
                    )
                    return Optional[AnyValuePayload](
                        AnyValuePayload.cvalue_idx(cvi_some)
                    )

    return None


@inline(.never)
def _synth_sub_gen_var_collect_and_deps(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    pi_v: Int,
    g_pspecs: List[M3FnParamSpec],
    g_assign: PogAssignmentResult,
    p_ops: List[CallOperand],
    vbt: TypeId,
    span: FileSpan,
    mut var_pes: List[ParamExprId],
    mut var_cvs: List[CValue],
    mut inferred_elem_t: TypeId,
    mut dep_idxs: List[Int],
    mut explicit_var_bound_t: TypeId,
):
    var is_all_type_vals = True
    var has_any_elem = False
    if pi_v < len(g_assign.slot_operand_indices):
        for oi_idx in range(len(g_assign.slot_operand_indices[pi_v])):
            var oi = g_assign.slot_operand_indices[pi_v][oi_idx]
            if oi < 0 or oi >= len(p_ops):
                continue
            if case .cvalue_idx(cvi) = p_ops[oi].value:
                if Int(cvi) < len(solver.m4.cvalues):
                    has_any_elem = True
                    var cv_v = solver.m4.cvalues[Int(cvi)].copy()
                    var_cvs.append(cv_v.copy())
                    var pe_v = ParamExprId.INVALID
                    if case .some(pv_v) = cv_v.pval:
                        pe_v = safe_intern_pvalue(dm, diag, pv_v, span)
                        match pv_v:
                            case .type_val(_) | .singleton_val(_):
                                pass
                            case _:
                                is_all_type_vals = False
                    elif case .some(mt_v) = (
                        _is_meta_type_val(dm, cv_v.type_id)
                    ):
                        pe_v = safe_intern_pvalue(
                            dm,
                            diag,
                            PValue.type_val(mt_v),
                            span,
                        )
                    else:
                        is_all_type_vals = False
                    if pe_v.is_valid():
                        var_pes.append(pe_v)
                    if not is_all_type_vals and not inferred_elem_t.is_valid():
                        var et_v = cv_v.type_id
                        var mat_v = resolve_nonmaterializable_target(
                            solver, dm, diag, et_v, span
                        )
                        if mat_v.is_valid():
                            et_v = mat_v
                        if et_v.is_valid():
                            inferred_elem_t = et_v
    if has_any_elem and is_all_type_vals and not inferred_elem_t.is_valid():
        inferred_elem_t = dm.arenas.types.type_type()
    if vbt.is_valid() and Int(vbt.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(vbt).kind:
            case .param_index_type(0, didx):
                dep_idxs.append(Int(didx))
            case .param_list_type(elt_t):
                var elt_c = pre_align_param(elt_t, dm.arenas.types)
                if elt_c.is_valid() and Int(elt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .param_index_type(0, didx) = dm.arenas.types.get(
                        elt_c
                    ).kind:
                        dep_idxs.append(Int(didx))
            case .struct_type(_, vp_span):
                var vp_v = dm.arenas.types.param_slice_view(vp_span)
                for vki in range(len(vp_v)):
                    var vpe = vp_v[vki]
                    if vpe.is_valid() and Int(vpe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(vpe.raw)]:
                            case .param_index_ref(0, didx, _):
                                dep_idxs.append(Int(didx))
                            case .type_param(tpt, _):
                                var tpc = pre_align_param(
                                    tpt,
                                    dm.arenas.types,
                                )
                                if tpc.is_valid() and Int(tpc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .param_index_type(
                                        0, didx
                                    ) = dm.arenas.types.get(tpc).kind:
                                        dep_idxs.append(Int(didx))
                            case _:
                                pass
            case _:
                pass
    for di_e in range(len(dep_idxs)):
        var didx_e = dep_idxs[di_e]
        if didx_e >= 0 and didx_e < len(g_assign.explicit_vals):
            if case .some(exp_pv) = (g_assign.explicit_vals[didx_e]):
                match exp_pv:
                    case .type_val(et_b) | .singleton_val(et_b):
                        if et_b.is_valid():
                            explicit_var_bound_t = et_b
                            break
                    case _:
                        pass
    if not explicit_var_bound_t.is_valid():
        for s_e in range(len(g_pspecs)):
            if (
                s_e != pi_v
                and g_pspecs[s_e].passing_mode == ParamPassingMode.infer_only
                and s_e < len(g_assign.explicit_vals)
            ):
                if case .some(exp_pv2) = (g_assign.explicit_vals[s_e]):
                    match exp_pv2:
                        case .type_val(et_b2) | .singleton_val(et_b2):
                            if et_b2.is_valid():
                                explicit_var_bound_t = et_b2
                                break
                        case _:
                            pass


@inline(.never)
def _synth_sub_gen_var_resolve_bound(
    mut dm: DeclMaterializer,
    pi_v: Int,
    pm_v: ParamPassingMode,
    gen_gd: DeclId,
    g_pspecs: List[M3FnParamSpec],
    dep_idxs: List[Int],
    explicit_var_bound_t: TypeId,
    inferred_elem_t: TypeId,
    vbt: TypeId,
    mut slot_is_type_variadic: Bool,
    mut slot_is_val_variadic: Bool,
    mut expected_var_elem_t: TypeId,
):
    slot_is_type_variadic = pm_v == ParamPassingMode.variadic_types
    slot_is_val_variadic = False
    var default_var_bound_t = TypeId.INVALID
    var check_dep_slots = dep_idxs.copy()
    if len(check_dep_slots) == 0:
        for s_e0 in range(len(g_pspecs)):
            if (
                s_e0 != pi_v
                and g_pspecs[s_e0].passing_mode == ParamPassingMode.infer_only
            ):
                check_dep_slots.append(s_e0)
    for di_k in range(len(check_dep_slots)):
        var didx_k = check_dep_slots[di_k]
        if didx_k < 0 or didx_k >= len(g_pspecs):
            continue
        var dk_tid = pre_align_param(
            g_pspecs[didx_k].base.type_id,
            dm.arenas.types,
        )
        if dk_tid.is_valid() and Int(dk_tid.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(dk_tid).kind:
                case .meta_type(dk_in):
                    var dk_inc = pre_align_param(dk_in, dm.arenas.types)
                    if dk_inc.is_valid() and Int(dk_inc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(dk_inc).kind:
                            case (
                                .trait_type(_)
                                | .trait_intersection(_)
                                | .some_trait(_)
                            ):
                                slot_is_type_variadic = True
                                if not default_var_bound_t.is_valid():
                                    default_var_bound_t = dk_inc
                            case _:
                                pass
                case (.trait_type(_) | .trait_intersection(_) | .some_trait(_)):
                    slot_is_val_variadic = True
                case _:
                    pass
        var dk_def = g_pspecs[didx_k].base.default_expr
        if dk_def.is_valid() and Int(dk_def.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            match dm.arenas.param_exprs.nodes[Int(dk_def.raw)]:
                case .value(.type_val(dt_b)) | .value(
                    .singleton_val(dt_b)
                ) | .type_param(dt_b, _):
                    if dt_b.is_valid():
                        var dt_c = pre_align_param(dt_b, dm.arenas.types)
                        if dt_c.is_valid() and Int(dt_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(dt_c).kind:
                                case (
                                    .trait_type(_)
                                    | .trait_intersection(_)
                                    | .some_trait(_)
                                ):
                                    slot_is_type_variadic = True
                                    default_var_bound_t = dt_c
                                case _:
                                    pass
                case _:
                    pass
    if dm.arenas.decls.is_valid_id(gen_gd):
        var gp_raw = dm.arenas.decls.get_entry(gen_gd).parent_decl
        var gp_u = unwrap_import_decl_fast(dm, gp_raw)
        var gp_k = dm.arenas.std_symbols.kind_of_decl(gp_u)
        if gp_k == StdSymbolKind.type_list:
            slot_is_type_variadic = True
            slot_is_val_variadic = False
        elif gp_k == StdSymbolKind.parameter_list:
            slot_is_val_variadic = True
            slot_is_type_variadic = False
    expected_var_elem_t = explicit_var_bound_t if explicit_var_bound_t.is_valid() else (
        default_var_bound_t if (
            slot_is_type_variadic and default_var_bound_t.is_valid()
        ) else (
            dm.arenas.types.type_type() if slot_is_type_variadic else inferred_elem_t
        )
    )
    if (
        not expected_var_elem_t.is_valid()
        and vbt.is_valid()
        and Int(vbt.raw) < Int(dm.arenas.types.count())
    ):
        match dm.arenas.types.get(vbt).kind:
            case .param_list_type(elt_c2):
                expected_var_elem_t = elt_c2
            case _:
                expected_var_elem_t = vbt


@inline(.never)
def _synth_sub_gen_var_validate_and_pack(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    pi_v: Int,
    g_pspecs: List[M3FnParamSpec],
    g_assign: PogAssignmentResult,
    var_pes: List[ParamExprId],
    var_cvs: List[CValue],
    dep_idxs: List[Int],
    explicit_var_bound_t: TypeId,
    inferred_elem_t: TypeId,
    slot_is_type_variadic: Bool,
    slot_is_val_variadic: Bool,
    expected_var_elem_t: TypeId,
    span: FileSpan,
    mut var_packed_pes: Dict[Int, ParamExprId],
    mut var_inferred_pes: Dict[Int, ParamExprId],
) -> Optional[AnyValuePayload]:
    if (
        len(var_cvs) > 0
        or (slot_is_val_variadic and explicit_var_bound_t.is_valid())
    ) and (
        expected_var_elem_t.is_valid()
        or slot_is_type_variadic
        or slot_is_val_variadic
    ):
        var var_infos = List[VariadicElemInfo](capacity=len(var_cvs))
        for ei_v in range(len(var_cvs)):
            var ev_cv = var_cvs[ei_v].copy()
            var elem_ty = TypeId.INVALID
            if case .some(epv_v) = ev_cv.pval:
                match epv_v:
                    case .type_val(etv) | .singleton_val(etv):
                        elem_ty = etv
                    case _:
                        pass
            if not elem_ty.is_valid():
                if case .some(emt) = (_is_meta_type_val(dm, ev_cv.type_id)):
                    elem_ty = emt
            var is_ty_el = elem_ty.is_valid()
            var is_non_ty_el = not is_ty_el
            if is_non_ty_el:
                if case .some(epv_sym) = ev_cv.pval:
                    match epv_sym:
                        case (
                            .symbolic_param_expr(_)
                            | .param_list_val(_, _)
                            | .ellipsis_val()
                        ):
                            is_non_ty_el = False
                        case _:
                            pass
            if is_non_ty_el and ev_cv.type_id.is_valid():
                var ev_tc = pre_align_param(ev_cv.type_id, dm.arenas.types)
                if ev_tc.is_valid() and Int(ev_tc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(ev_tc).kind:
                        case (
                            .type_type()
                            | .non_struct_type()
                            | .param_list_type(_)
                            | .type_projection(_, _, _)
                            | .param_decl_type(_)
                            | .param_index_type(_, _)
                            | .trait_type(_)
                            | .trait_intersection(_)
                            | .some_trait(_)
                            | .mlir_deferred_type(_)
                        ):
                            is_non_ty_el = False
                        case _:
                            pass
            var_infos.append(
                VariadicElemInfo(
                    is_ty_el,
                    is_non_ty_el,
                    elem_ty,
                    ParamExprId.INVALID,
                    ei_v,
                )
            )
        var sema_v_oracle = _SemaVariadicConformanceOracle(
            Pointer(to=solver),
            Pointer(to=var_cvs),
        )
        var val_chk = validate_variadic_of_elements(
            slot_is_type_variadic,
            slot_is_val_variadic,
            explicit_var_bound_t.is_valid(),
            expected_var_elem_t,
            var_infos,
            sema_v_oracle,
            dm,
            diag,
            span,
        )
        if not val_chk[0]:
            var did_v = diag.emit(val_chk[1], span, val_chk[2])
            return Optional[AnyValuePayload](AnyValuePayload.error_val(did_v))
    var pack_et = explicit_var_bound_t if explicit_var_bound_t.is_valid() else (
        inferred_elem_t if inferred_elem_t.is_valid() else dm.arenas.types.type_type()
    )
    var pack_span = dm.arenas.param_exprs.push_args(ImmSpan(var_pes))
    var pack_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.param_list_val(pack_et, pack_span))
    )
    var_packed_pes[pi_v] = pack_pe
    for di_k in range(len(dep_idxs)):
        var didx = dep_idxs[di_k]
        if didx < 0 or didx >= len(g_pspecs) or didx == pi_v:
            continue
        var has_exp_d = (
            didx < len(g_assign.explicit_vals)
            and g_assign.explicit_vals[didx].__bool__()
        )
        if has_exp_d:
            continue
        var dt_c = pre_align_param(
            g_pspecs[didx].base.type_id,
            dm.arenas.types,
        )
        if _is_type_kind_spec_ov(dm, dt_c):
            if inferred_elem_t.is_valid() and not slot_is_type_variadic:
                var_inferred_pes[didx] = safe_intern_pvalue(
                    dm,
                    diag,
                    PValue.type_val(inferred_elem_t),
                    span,
                )
        elif dt_c.is_valid() and Int(dt_c.raw) < Int(dm.arenas.types.count()):
            if case .param_list_type(_) = (dm.arenas.types.get(dt_c).kind):
                var_inferred_pes[didx] = pack_pe
    for s_i in range(len(g_pspecs)):
        if (
            s_i != pi_v
            and g_pspecs[s_i].passing_mode == ParamPassingMode.infer_only
            and s_i not in var_inferred_pes
            and not (
                s_i < len(g_assign.explicit_vals)
                and g_assign.explicit_vals[s_i].__bool__()
            )
        ):
            var s_tc = pre_align_param(
                g_pspecs[s_i].base.type_id,
                dm.arenas.types,
            )
            if s_tc.is_valid() and Int(s_tc.raw) < Int(dm.arenas.types.count()):
                if case .param_list_type(_) = (dm.arenas.types.get(s_tc).kind):
                    var_inferred_pes[s_i] = pack_pe

    return None


@inline(.never)
def _synth_sub_gen_pack_variadics(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    gen_gd: DeclId,
    g_pspecs: List[M3FnParamSpec],
    g_assign: PogAssignmentResult,
    p_ops: List[CallOperand],
    span: FileSpan,
    mut var_packed_pes: Dict[Int, ParamExprId],
    mut var_inferred_pes: Dict[Int, ParamExprId],
) -> Optional[AnyValuePayload]:
    var any_var_slot = g_assign.passes_var_arg
    if not any_var_slot:
        for pi_v in range(len(g_pspecs)):
            if (
                g_pspecs[pi_v].passing_mode == ParamPassingMode.variadic_vals
                or g_pspecs[pi_v].passing_mode
                == ParamPassingMode.variadic_types
            ):
                any_var_slot = True
                break
    if not any_var_slot:
        return None
    for pi_v in range(len(g_pspecs)):
        var pm_v = g_pspecs[pi_v].passing_mode
        if (
            pm_v != ParamPassingMode.variadic_vals
            and pm_v != ParamPassingMode.variadic_types
        ):
            continue
        var var_pes = List[ParamExprId]()
        var var_cvs = List[CValue]()
        var inferred_elem_t = TypeId.INVALID
        var dep_idxs = List[Int]()
        var explicit_var_bound_t = TypeId.INVALID
        var vbt = pre_align_param(g_pspecs[pi_v].base.type_id, dm.arenas.types)
        _synth_sub_gen_var_collect_and_deps(
            solver,
            dm,
            diag,
            pi_v,
            g_pspecs,
            g_assign,
            p_ops,
            vbt,
            span,
            var_pes,
            var_cvs,
            inferred_elem_t,
            dep_idxs,
            explicit_var_bound_t,
        )
        var slot_is_type_variadic = False
        var slot_is_val_variadic = False
        var expected_var_elem_t = TypeId.INVALID
        _synth_sub_gen_var_resolve_bound(
            dm,
            pi_v,
            pm_v,
            gen_gd,
            g_pspecs,
            dep_idxs,
            explicit_var_bound_t,
            inferred_elem_t,
            vbt,
            slot_is_type_variadic,
            slot_is_val_variadic,
            expected_var_elem_t,
        )
        if case .some(var_err) = _synth_sub_gen_var_validate_and_pack(
            solver,
            dm,
            diag,
            pi_v,
            g_pspecs,
            g_assign,
            var_pes,
            var_cvs,
            dep_idxs,
            explicit_var_bound_t,
            inferred_elem_t,
            slot_is_type_variadic,
            slot_is_val_variadic,
            expected_var_elem_t,
            span,
            var_packed_pes,
            var_inferred_pes,
        ):
            return Optional[AnyValuePayload](var_err)
    return None


@inline(.never)
def _synth_sub_gen_bind_sub_exprs(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    gen_gd: DeclId,
    g_pspecs: List[M3FnParamSpec],
    g_assign: PogAssignmentResult,
    var_packed_pes: Dict[Int, ParamExprId],
    var_inferred_pes: Dict[Int, ParamExprId],
    span: FileSpan,
    mut sub_exprs: List[ParamExprId],
    mut has_unbound: Bool,
):
    var pre_inf_g = pre_infer_implicit_slots_from_assign(
        gen_gd,
        g_pspecs,
        g_assign.explicit_vals,
        g_assign.explicit_types,
        solver,
        dm,
        diag,
        span,
    )
    for pi in range(len(g_pspecs)):
        if (
            pi < len(g_assign.explicitly_unbound)
            and g_assign.explicitly_unbound[pi]
        ):
            sub_exprs.append(ParamExprId.INVALID)
            has_unbound = True
            continue
        if pi < len(g_assign.explicit_vals):
            if case .some(pv) = g_assign.explicit_vals[pi]:
                if case .ellipsis_val() = pv:
                    sub_exprs.append(ParamExprId.INVALID)
                    has_unbound = True
                else:
                    sub_exprs.append(safe_intern_pvalue(dm, diag, pv, span))
                continue
        if case .some(vpe_bound) = var_packed_pes.find(pi):
            sub_exprs.append(vpe_bound)
            continue
        if case .some(vpe_inf) = var_inferred_pes.find(pi):
            sub_exprs.append(vpe_inf)
            continue
        var handled_def_g = False
        if g_pspecs[pi].base.has_default:
            var def_pe = g_pspecs[pi].base.default_expr
            var def_is_ell = _pe_is_symbolic_default_node(def_pe, dm)
            if def_pe.is_valid() and not def_is_ell:
                sub_exprs.append(def_pe)
                handled_def_g = True
            else:
                var ast_def_pe = eval_generator_ast_default_pe(
                    gen_gd,
                    pi,
                    g_pspecs,
                    sub_exprs,
                    solver,
                    dm,
                    diag,
                    span,
                )
                if ast_def_pe.is_valid():
                    sub_exprs.append(ast_def_pe)
                    handled_def_g = True
            if not handled_def_g:
                var gdt_c = pre_align_param(
                    g_pspecs[pi].base.type_id, dm.arenas.types
                )
                if gdt_c.is_valid() and Int(gdt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(_, _) = (
                        dm.arenas.types.get(gdt_c).kind
                    ):
                        sub_exprs.append(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.struct_val(gdt_c, SliceSpan.EMPTY)
                                )
                            )
                        )
                        handled_def_g = True
                if not handled_def_g and def_pe.is_valid():
                    sub_exprs.append(def_pe)
                    handled_def_g = True
        if not handled_def_g:
            var imp_pe = pre_inf_g[pi] if pi < len(pre_inf_g) and pre_inf_g[
                pi
            ].is_valid() else _infer_implicit_slot_param_expr(
                g_pspecs[pi].base,
                g_assign.explicit_vals,
                dm,
            )
            if not imp_pe.is_valid():
                var gpt_c = pre_align_param(
                    g_pspecs[pi].base.type_id,
                    dm.arenas.types,
                )
                var skip_anytype_fill = False
                if (
                    g_pspecs[pi].passing_mode != ParamPassingMode.infer_only
                    and gpt_c.is_valid()
                    and Int(gpt_c.raw) < Int(dm.arenas.types.count())
                ):
                    var chk_at_t = gpt_c
                    if case .meta_type(gp_mi_a) = (
                        dm.arenas.types.get(chk_at_t).kind
                    ):
                        chk_at_t = pre_align_param(gp_mi_a, dm.arenas.types)
                    if chk_at_t.is_valid() and Int(chk_at_t.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .trait_type(tr_at) = (
                            dm.arenas.types.get(chk_at_t).kind
                        ):
                            if tr_at.is_valid() and Int(tr_at.raw) < Int(
                                dm.arenas.traits.count()
                            ):
                                var at_d = unwrap_import_decl_fast(
                                    dm,
                                    dm.arenas.traits.get(tr_at).decl,
                                )
                                if dm.arenas.std_symbols.has_trait_bit(
                                    at_d,
                                    StdSymbols.TRAIT_BIT_ANY_TYPE,
                                ):
                                    skip_anytype_fill = True
                if (
                    not skip_anytype_fill
                    and gpt_c.is_valid()
                    and Int(gpt_c.raw) < Int(dm.arenas.types.count())
                ):
                    match dm.arenas.types.get(gpt_c).kind:
                        case (
                            .trait_type(_)
                            | .trait_intersection(_)
                            | .some_trait(_)
                        ):
                            imp_pe = safe_intern_pvalue(
                                dm,
                                diag,
                                PValue.type_val(gpt_c),
                                span,
                            )
                        case .meta_type(gp_in):
                            var gpi_c = pre_align_param(gp_in, dm.arenas.types)
                            if gpi_c.is_valid() and Int(gpi_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(gpi_c).kind:
                                    case (
                                        .trait_type(_)
                                        | .trait_intersection(_)
                                        | .some_trait(_)
                                    ):
                                        imp_pe = safe_intern_pvalue(
                                            dm,
                                            diag,
                                            PValue.type_val(gpi_c),
                                            span,
                                        )
                                    case _:
                                        pass
                        case _:
                            pass
            if (
                not imp_pe.is_valid()
                and g_pspecs[pi].passing_mode == ParamPassingMode.infer_only
                and dm.arenas.interner.resolve_ref(g_pspecs[pi].base.name_sym)
                == "Trait"
            ):
                var any_hits = dm.lookup_prelude_symbol(
                    diag,
                    dm.arenas.interner.intern(
                        StdSymbols.canonical_name(StdSymbolKind.any_type)
                    ),
                )
                if len(any_hits) > 0:
                    var any_d = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, any_hits[0], span
                    )
                    if dm.arenas.decls.is_valid_id(any_d):
                        if not dm.arenas.decls.has_signature(any_d):
                            try:
                                _ = solver.materialize_decl_sig(
                                    dm, diag, any_d, span
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_signature(any_d):
                            var any_st = dm.arenas.decls.get_signature(
                                any_d
                            ).type_id
                            if case .some(any_in) = (
                                _is_meta_type_val(dm, any_st)
                            ):
                                any_st = any_in
                            if any_st.is_valid():
                                imp_pe = safe_intern_pvalue(
                                    dm,
                                    diag,
                                    PValue.type_val(any_st),
                                    span,
                                )
            if imp_pe.is_valid():
                sub_exprs.append(imp_pe)
            else:
                sub_exprs.append(ParamExprId.INVALID)
                has_unbound = True


@inline(.never)
def _synth_sub_gen_dispatch(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    gen_gd: DeclId,
    gen_bound_outer: SliceSpan,
    gen_gp_span: SliceSpan,
    gen_body_tid: TypeId,
    gen_body_pid: ParamExprId,
    mut p_ops: List[CallOperand],
    p_wild_idxs: List[Int],
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    var raw_pspecs = _snapshot_fn_params(dm.arenas.types, gen_gp_span)
    var g_pspecs = List[M3FnParamSpec](capacity=len(raw_pspecs))
    for pi in range(len(raw_pspecs)):
        g_pspecs.append(
            M3FnParamSpec(
                raw_pspecs[pi],
                ParamPassingMode.from_passing_kind(raw_pspecs[pi].passing),
            )
        )
    coerce_single_fn_overload_param_ops(p_ops, solver, dm, diag, span)
    var g_assign = assign_operands_to_pogs(
        ImmSpan(g_pspecs),
        ImmSpan(p_ops),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        span,
        is_param_list=True,
        is_speculative=True,
        explicit_wildcard_indices=ImmSpan(p_wild_idxs),
    )
    if not g_assign.success:
        return None
    var var_packed_pes = Dict[Int, ParamExprId]()
    var var_inferred_pes = Dict[Int, ParamExprId]()
    if case .some(var_err) = _synth_sub_gen_pack_variadics(
        solver,
        dm,
        diag,
        gen_gd,
        g_pspecs,
        g_assign,
        p_ops,
        span,
        var_packed_pes,
        var_inferred_pes,
    ):
        return Optional[AnyValuePayload](var_err)
    var sub_exprs = List[ParamExprId](capacity=len(g_pspecs))
    var has_unbound = False
    _synth_sub_gen_bind_sub_exprs(
        solver,
        dm,
        diag,
        gen_gd,
        g_pspecs,
        g_assign,
        var_packed_pes,
        var_inferred_pes,
        span,
        sub_exprs,
        has_unbound,
    )
    if case .some(om_msg_g) = check_generator_origin_mut_bounds_sema(
        g_pspecs, sub_exprs, dm, solver.eval_ctx
    ):
        var did_omg = diag.emit("type-mismatch", span, om_msg_g)
        if cursor.file_id.is_valid():
            cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
        return Optional[AnyValuePayload](AnyValuePayload.error_val(did_omg))
    if case .some(gen_fin_av) = finalize_generator_subscript_eval(
        gen_gd,
        g_pspecs,
        sub_exprs,
        g_assign.explicit_types,
        gen_bound_outer,
        gen_body_pid,
        gen_body_tid,
        has_unbound,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        span,
    ):
        return Optional[AnyValuePayload](gen_fin_av)
    return None


@inline(.never)
def _synth_sub_struct_merge_holes(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sd: DeclId,
    base_pspan_c: SliceSpan,
    mut p_ops: List[CallOperand],
    p_wild_idxs: List[Int],
    has_trailing_ellipsis_sub: Bool,
    span: FileSpan,
    mut sp_pids: List[ParamExprId],
    mut all_pids_ok: Bool,
):
    if not base_pspan_c.is_empty():
        var bpv_m = dm.arenas.types.param_slice_view(base_pspan_c)
        var has_b_holes = False
        for bhi in range(len(bpv_m)):
            if is_ellipsis_param_expr(dm.arenas, bpv_m[bhi]):
                has_b_holes = True
                break
        if has_b_holes:
            coerce_single_fn_overload_param_ops(p_ops, solver, dm, diag, span)
            var raw_m_pids = List[ParamExprId](capacity=len(p_ops))
            var raw_m_kws = List[UInt32](capacity=len(p_ops))
            var raw_m_ok = True
            for mpi in range(len(p_ops)):
                var mpi_wild = False
                for wi_m in range(len(p_wild_idxs)):
                    if p_wild_idxs[wi_m] == mpi:
                        mpi_wild = True
                        break
                if mpi_wild:
                    raw_m_pids.append(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.ellipsis_val())
                        )
                    )
                    raw_m_kws.append(p_ops[mpi].keyword_sym)
                else:
                    var ex_m = _extract_operand_pval_and_type(
                        p_ops[mpi],
                        solver.m4,
                        dm.arenas.types,
                    )
                    if ex_m[0]:
                        raw_m_pids.append(
                            safe_intern_pvalue(
                                dm,
                                diag,
                                ex_m[0].value(),
                                span,
                            )
                        )
                        raw_m_kws.append(p_ops[mpi].keyword_sym)
                    else:
                        raw_m_ok = False
                        break
            if raw_m_ok:
                sp_pids = merge_partial_struct_subscript_args(
                    dm.arenas,
                    dm.pg,
                    dm.import_resolved_target,
                    sd,
                    base_pspan_c,
                    raw_m_pids,
                    raw_m_kws,
                    fill_trailing_ellipsis=has_trailing_ellipsis_sub,
                )
                all_pids_ok = len(sp_pids) > 0


@inline(.never)
def _synth_sub_struct_bind_pspecs(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sd: DeclId,
    s_gp_span: SliceSpan,
    mut p_ops: List[CallOperand],
    p_wild_idxs: List[Int],
    span: FileSpan,
    mut sp_pids: List[ParamExprId],
    mut all_pids_ok: Bool,
):
    if not all_pids_ok and not s_gp_span.is_empty():
        var s_raw_pspecs = _snapshot_fn_params(dm.arenas.types, s_gp_span)
        var has_vararg_slot = False
        var s_pspecs = List[M3FnParamSpec](capacity=len(s_raw_pspecs))
        for pi in range(len(s_raw_pspecs)):
            if (
                s_raw_pspecs[pi].passing == PassingKind.variadic_types
                or s_raw_pspecs[pi].passing == PassingKind.variadic_vals
            ):
                has_vararg_slot = True
            s_pspecs.append(
                M3FnParamSpec(
                    s_raw_pspecs[pi],
                    ParamPassingMode.from_passing_kind(
                        s_raw_pspecs[pi].passing
                    ),
                )
            )
        if not has_vararg_slot:
            coerce_single_fn_overload_param_ops(p_ops, solver, dm, diag, span)
            var s_assign = assign_operands_to_pogs(
                ImmSpan(s_pspecs),
                ImmSpan(p_ops),
                solver.m4,
                solver.eval_ctx,
                diag,
                dm.arenas.interner,
                span,
                is_param_list=True,
                is_speculative=True,
                explicit_wildcard_indices=ImmSpan(p_wild_idxs),
            )
            if s_assign.success and not s_assign.passes_var_arg:
                var pre_inf_s = pre_infer_implicit_slots_from_assign(
                    sd,
                    s_pspecs,
                    s_assign.explicit_vals,
                    s_assign.explicit_types,
                    solver,
                    dm,
                    diag,
                    span,
                )
                var is_ellipsis_bind = (
                    s_assign.binding_mode == ParamBindingMode.with_ellipsis
                )
                all_pids_ok = len(s_pspecs) > 0
                for pi in range(len(s_pspecs)):
                    if (
                        pi < len(s_assign.explicitly_unbound)
                        and s_assign.explicitly_unbound[pi]
                    ):
                        sp_pids.append(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.ellipsis_val())
                            )
                        )
                        continue
                    if (
                        pi < len(s_assign.explicit_vals)
                        and s_assign.explicit_vals[pi].__bool__()
                    ):
                        var pv = s_assign.explicit_vals[pi].value()
                        if case .some(req_om_s) = (
                            extract_origin_mut_from_type(
                                dm,
                                s_pspecs[pi].base.type_id,
                            )
                        ):
                            if not req_om_s:
                                if case .some(e_oid_s) = (
                                    extract_origin_id_from_pval(pv, dm)
                                ):
                                    if (
                                        dm.arenas.origins.mutability_of(e_oid_s)
                                        == OriginMutability.mut()
                                    ):
                                        pv = PValue.origin_val(
                                            dm.arenas.origins.intern_mut_cast(
                                                e_oid_s,
                                                OriginMutability.imm(),
                                            )
                                        )
                        match pv:
                            case .ellipsis_val():
                                sp_pids.append(
                                    dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(pv)
                                    )
                                )
                            case _:
                                sp_pids.append(
                                    safe_intern_pvalue(
                                        dm,
                                        diag,
                                        pv,
                                        span,
                                    )
                                )
                        continue
                    if is_ellipsis_bind:
                        if (
                            s_pspecs[pi].passing_mode
                            == ParamPassingMode.infer_only
                            or s_pspecs[pi].passing_mode
                            == ParamPassingMode.implicit_auto
                        ):
                            var imp_pe_e = pre_inf_s[pi] if pi < len(
                                pre_inf_s
                            ) and pre_inf_s[
                                pi
                            ].is_valid() else _infer_implicit_slot_param_expr(
                                s_pspecs[pi].base,
                                s_assign.explicit_vals,
                                dm,
                            )
                            if imp_pe_e.is_valid():
                                sp_pids.append(imp_pe_e)
                                continue
                        sp_pids.append(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.ellipsis_val())
                            )
                        )
                        continue
                    if s_pspecs[pi].base.has_default:
                        var def_pe_s = s_pspecs[pi].base.default_expr
                        var def_ell_s = _pe_is_symbolic_default_node(
                            def_pe_s, dm
                        )
                        if def_pe_s.is_valid() and not def_ell_s:
                            sp_pids.append(def_pe_s)
                            continue
                        var ast_def_s = eval_generator_ast_default_pe(
                            sd,
                            pi,
                            s_pspecs,
                            sp_pids,
                            solver,
                            dm,
                            diag,
                            span,
                        )
                        if ast_def_s.is_valid():
                            sp_pids.append(ast_def_s)
                            continue
                        if def_pe_s.is_valid() and not is_ellipsis_param_expr(
                            dm.arenas, def_pe_s
                        ):
                            sp_pids.append(def_pe_s)
                            continue
                        var sdt_c = pre_align_param(
                            s_pspecs[pi].base.type_id,
                            dm.arenas.types,
                        )
                        if sdt_c.is_valid() and Int(sdt_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(_, _) = dm.arenas.types.get(
                                sdt_c
                            ).kind:
                                sp_pids.append(
                                    dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.struct_val(
                                                sdt_c,
                                                SliceSpan.EMPTY,
                                            )
                                        )
                                    )
                                )
                                continue
                        if def_pe_s.is_valid():
                            sp_pids.append(def_pe_s)
                            continue
                    var imp_pe = pre_inf_s[pi] if pi < len(
                        pre_inf_s
                    ) and pre_inf_s[
                        pi
                    ].is_valid() else _infer_implicit_slot_param_expr(
                        s_pspecs[pi].base,
                        s_assign.explicit_vals,
                        dm,
                    )
                    if imp_pe.is_valid():
                        sp_pids.append(imp_pe)
                        continue
                    if (
                        s_pspecs[pi].passing_mode == ParamPassingMode.infer_only
                        or s_pspecs[pi].passing_mode
                        == ParamPassingMode.implicit_auto
                    ):
                        sp_pids.append(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.ellipsis_val())
                            )
                        )
                        continue
                    all_pids_ok = False
                    break


@inline(.never)
def _synth_sub_struct_fallback_pids(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sd: DeclId,
    s_gp_span: SliceSpan,
    p_ops: List[CallOperand],
    p_wild_idxs: List[Int],
    span: FileSpan,
    mut sp_pids: List[ParamExprId],
    mut all_pids_ok: Bool,
):
    if not all_pids_ok:
        sp_pids.clear()
        all_pids_ok = len(p_ops) > 0
        if (
            len(p_ops) > 0
            and p_ops[0].keyword_sym == 0
            and not s_gp_span.is_empty()
        ):
            var fb_pspecs = _snapshot_fn_params(dm.arenas.types, s_gp_span)
            if len(p_ops) < len(fb_pspecs):
                var lead_inf_i = 0
                while (
                    lead_inf_i < len(fb_pspecs)
                    and fb_pspecs[lead_inf_i].passing == PassingKind.infer_only
                ):
                    sp_pids.append(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.ellipsis_val())
                        )
                    )
                    lead_inf_i += 1
        for pi in range(len(p_ops)):
            var pi_is_wild = False
            for wi_f in range(len(p_wild_idxs)):
                if p_wild_idxs[wi_f] == pi:
                    pi_is_wild = True
                    break
            if pi_is_wild:
                sp_pids.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.ellipsis_val())
                    )
                )
                continue
            var ex = _extract_operand_pval_and_type(
                p_ops[pi],
                solver.m4,
                dm.arenas.types,
            )
            if case .some(pv) = ex[0]:
                sp_pids.append(safe_intern_pvalue(dm, diag, pv, span))
            else:
                var handled_tl_tup = False
                if case .uvalue(.overload_set(os_idx_p)) = (p_ops[pi].value):
                    if Int(os_idx_p) < len(solver.m4.overload_sets):
                        var os_p = solver.m4.overload_sets[Int(os_idx_p)].copy()
                        if (
                            not os_p.is_erroneous
                            and not os_p.fn_decls.is_empty()
                        ):
                            var fds_p = os_p.fn_decls.view(
                                ImmSpan(solver.m4.decl_pool)
                            )
                            if len(fds_p) > 0:
                                var fd0 = _unwrap_import_decl_for_param_inf(
                                    dm,
                                    diag,
                                    solver,
                                    fds_p[0],
                                    span,
                                )
                                var fn_gen_pv = _make_overload_set_fn_gen_pval(
                                    dm,
                                    diag,
                                    solver,
                                    fd0,
                                    os_p.self_result_type,
                                    span,
                                )[0]
                                sp_pids.append(
                                    dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(fn_gen_pv)
                                    )
                                )
                                handled_tl_tup = True
                if (
                    not handled_tl_tup
                    and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                        sd,
                        dm.arenas.decls,
                        dm.arenas.interner,
                        StdSymbolKind.tuple,
                    )
                    and ex[1].is_valid()
                ):
                    var ex1_c = pre_align_param(ex[1], dm.arenas.types)
                    if ex1_c.is_valid() and Int(ex1_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(
                            tl_sd_tr, tl_ps_t
                        ) = dm.arenas.types.get(ex1_c).kind:
                            var tl_sd_t = unwrap_import_decl_fast(dm, tl_sd_tr)
                            if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                tl_sd_t,
                                dm.arenas.decls,
                                dm.arenas.interner,
                                StdSymbolKind.type_list,
                            ):
                                var tl_pv_t = dm.arenas.types.param_slice_view(
                                    tl_ps_t
                                )
                                var tvals_t = tl_pv_t[1] if len(
                                    tl_pv_t
                                ) >= 2 else (
                                    tl_pv_t[0] if len(tl_pv_t)
                                    == 1 else ParamExprId.INVALID
                                )
                                if tvals_t.is_valid():
                                    if len(p_ops) == 1:
                                        sp_pids.append(
                                            dm.arenas.param_exprs.intern(
                                                ParamExprNode.value(
                                                    PValue.ellipsis_val()
                                                )
                                            )
                                        )
                                    sp_pids.append(tvals_t)
                                    handled_tl_tup = True
                if not handled_tl_tup:
                    all_pids_ok = False
                    break


@inline(.never)
def _synth_sub_struct_fallback(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_cv: CValue,
    mut p_ops: List[CallOperand],
    p_wild_idxs: List[Int],
    has_trailing_ellipsis_sub: Bool,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    if case .some(meta_inner) = _is_meta_type_val(dm, base_cv.type_id):
        var mc = pre_align_param(meta_inner, dm.arenas.types)
        if mc.is_valid() and Int(mc.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(sd_raw, base_pspan) = dm.arenas.types.get(
                mc
            ).kind:
                var base_pspan_c = base_pspan
                var sd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, sd_raw, span
                )
                if dm.arenas.decls.is_valid_id(sd):
                    var sp_pids = List[ParamExprId](capacity=len(p_ops))
                    var all_pids_ok = False
                    _synth_sub_struct_merge_holes(
                        solver,
                        dm,
                        diag,
                        sd,
                        base_pspan_c,
                        p_ops,
                        p_wild_idxs,
                        has_trailing_ellipsis_sub,
                        span,
                        sp_pids,
                        all_pids_ok,
                    )
                    var s_gp_span = dm.arenas.decls.get_param_specs(sd)
                    if s_gp_span.is_empty() and dm.arenas.decls.has_signature(
                        sd
                    ):
                        var st_sig = pre_align_param(
                            dm.arenas.decls.get_signature(sd).type_id,
                            dm.arenas.types,
                        )
                        if st_sig.is_valid() and Int(st_sig.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .type_signature(
                                ps_sig
                            ) = dm.arenas.types.get(st_sig).kind:
                                s_gp_span = ps_sig
                    _synth_sub_struct_bind_pspecs(
                        solver,
                        dm,
                        diag,
                        sd,
                        s_gp_span,
                        p_ops,
                        p_wild_idxs,
                        span,
                        sp_pids,
                        all_pids_ok,
                    )
                    _synth_sub_struct_fallback_pids(
                        solver,
                        dm,
                        diag,
                        sd,
                        s_gp_span,
                        p_ops,
                        p_wild_idxs,
                        span,
                        sp_pids,
                        all_pids_ok,
                    )
                    if all_pids_ok:
                        var st_pspan = dm.arenas.types.intern_param_slice(
                            ImmSpan(sp_pids)
                        )
                        var sb_chk_fb = check_struct_param_trait_bounds_kind(
                            sd,
                            st_pspan,
                            solver,
                            dm,
                            diag,
                            span,
                        )
                        if not sb_chk_fb[0]:
                            var sbf_code = (
                                "type-mismatch" if sb_chk_fb[2]
                                == CandidateFailKind.arg_type_mismatch else "trait-not-implemented"
                            )
                            var did_sbf = diag.emit(
                                sbf_code,
                                span,
                                sb_chk_fb[1],
                            )
                            if cursor.file_id.is_valid():
                                cursor.poisoned_exprs.add(
                                    _p3_key(cursor.file_id, expr)
                                )
                            return Optional[AnyValuePayload](
                                AnyValuePayload.error_val(did_sbf)
                            )
                        var st_spec = _fill_struct_default_ellipsis_params(
                            resolve_type_projection_sema(
                                dm.arenas.types.intern(
                                    TypeKind.struct_type(sd, st_pspan)
                                ),
                                solver,
                                dm,
                                diag,
                                span,
                            ),
                            dm,
                        )
                        var mt_spec = dm.arenas.types.make_meta_type(st_spec)
                        _record_expr(cursor, solver, expr, mt_spec)
                        var cvi = solver.m4.push_cvalue(
                            CValue(
                                mt_spec,
                                OriginId.INVALID,
                                ValueCategory.pvalue,
                                True,
                                Optional[PValue](PValue.type_val(st_spec)),
                            )
                        )
                        return Optional[AnyValuePayload](
                            AnyValuePayload.cvalue_idx(cvi)
                        )

    return None


@inline(.never)
def _synth_sub_meta_try_value_sub(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    var base_cv: CValue,
    args_span: SliceSpan,
    span: FileSpan,
) -> AnyValuePayload:
    var try_sub_meta = False
    var chk_meta_t = base_cv.type_id
    if case .some(mi_sub) = _is_meta_type_val(dm, chk_meta_t):
        chk_meta_t = mi_sub
    chk_meta_t = _normalize_enclosing_param_index_to_decl(
        chk_meta_t, cursor.enclosing_type_decl, dm
    )
    var chk_mc = pre_align_param(chk_meta_t, dm.arenas.types)
    if chk_mc.is_valid() and Int(chk_mc.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(chk_mc).kind:
            case .param_decl_type(_) | .param_index_type(_, _):
                try_sub_meta = True
            case .struct_type(sd_chk_r, _):
                var sd_chk = unwrap_import_decl_fast(dm, sd_chk_r)
                var sdk_chk = (
                    dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                        sd_chk, dm.arenas.decls, dm.arenas.interner
                    )
                )
                if (
                    sdk_chk == StdSymbolKind.type_list
                    or sdk_chk == StdSymbolKind.tuple
                ):
                    try_sub_meta = True
            case _:
                pass
    if not try_sub_meta:
        if case .some(.type_val(pv_mt)) = base_cv.pval:
            var n_pv_mt = _normalize_enclosing_param_index_to_decl(
                pv_mt, cursor.enclosing_type_decl, dm
            )
            var pvm_c = pre_align_param(n_pv_mt, dm.arenas.types)
            if pvm_c.is_valid() and Int(pvm_c.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(pvm_c).kind:
                    case (.param_decl_type(_) | .param_index_type(_, _)):
                        try_sub_meta = True
                    case .struct_type(sd_chk2_r, _):
                        var sd_chk2 = unwrap_import_decl_fast(dm, sd_chk2_r)
                        var sdk_chk2 = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                            sd_chk2, dm.arenas.decls, dm.arenas.interner
                        )
                        if (
                            sdk_chk2 == StdSymbolKind.type_list
                            or sdk_chk2 == StdSymbolKind.tuple
                        ):
                            try_sub_meta = True
                    case _:
                        pass
        elif case .some(.symbolic_param_expr(_)) = base_cv.pval:
            try_sub_meta = True
    if try_sub_meta:
        var sub_res_m = _resolve_subscript_expr(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            expr,
            base_cv,
            args_span,
        )
        if sub_res_m[0]:
            var out_cm = sub_res_m[1].copy()
            if dm.arenas.types.is_error_type(out_cm.type_id):
                var edm = DiagId.INVALID
                if case .error_type(dm_err) = dm.arenas.types.get(
                    out_cm.type_id
                ).kind:
                    edm = dm_err
                if not edm.is_valid():
                    edm = diag.emit(
                        "invalid-expr",
                        span,
                        "invalid subscript on meta type",
                    )
                return AnyValuePayload.error_val(edm)
            var cvi_m = solver.m4.push_cvalue(out_cm^)
            return AnyValuePayload.cvalue_idx(cvi_m)
    # Keep `base_cv` meta type if symbolic
    var mt = base_cv.type_id
    _record_expr(cursor, solver, expr, mt)
    var cvi = solver.m4.push_cvalue(base_cv^)
    return AnyValuePayload.cvalue_idx(cvi)


@inline(.never)
def _synth_sub_meta_or_gen(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    var base_cv: CValue,
    args_span: SliceSpan,
    span: FileSpan,
) -> AnyValuePayload:
    var ast_pargs = _ast_call_args_to_param_and_runtime(
        dm.files.asts[Int(cursor.ast_idx)], args_span
    )
    var sub_has_uval_parg = False
    for pi in range(len(ast_pargs)):
        var pv_e = ast_pargs[pi].value
        if pv_e.is_valid() and _expr_contains_uvalue_candidate(
            dm.files.asts[Int(cursor.ast_idx)], pv_e
        ):
            var pv_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(pv_e)
            var is_guided_call_parg = False
            if pv_u.is_valid():
                if case .call(pc_callee, _) = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(pv_u).kind
                ):
                    if not _expr_contains_uvalue_candidate(
                        dm.files.asts[Int(cursor.ast_idx)], pc_callee
                    ):
                        is_guided_call_parg = True
            if not is_guided_call_parg:
                sub_has_uval_parg = True
                break

    if case .some(ct_av) = _synth_sub_meta_comptime_eval(
        cursor, cf_ctx, solver, dm, diag, expr, base_cv, sub_has_uval_parg, span
    ):
        return ct_av
    var gen_gd = DeclId.INVALID
    var gen_bound_outer = SliceSpan.EMPTY
    var gen_gp_span = SliceSpan.EMPTY
    var gen_body_tid = TypeId.INVALID
    var gen_body_pid = ParamExprId.INVALID
    _synth_sub_extract_gen_info(
        solver,
        dm,
        diag,
        base_cv,
        span,
        gen_gd,
        gen_bound_outer,
        gen_gp_span,
        gen_body_tid,
        gen_body_pid,
    )
    var p_ops = List[CallOperand]()
    var p_wild_idxs = List[Int]()
    var has_trailing_ellipsis_sub = False
    if case .some(p_av) = _synth_sub_eval_and_validate_pargs(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        base_cv,
        gen_gd,
        ast_pargs,
        sub_has_uval_parg,
        span,
        p_ops,
        p_wild_idxs,
        has_trailing_ellipsis_sub,
    ):
        return p_av
    if not gen_gp_span.is_empty():
        if case .some(gen_av) = _synth_sub_gen_dispatch(
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            expr,
            gen_gd,
            gen_bound_outer,
            gen_gp_span,
            gen_body_tid,
            gen_body_pid,
            p_ops,
            p_wild_idxs,
            span,
        ):
            return gen_av
    if case .some(st_av) = _synth_sub_struct_fallback(
        cursor,
        solver,
        dm,
        diag,
        expr,
        base_cv,
        p_ops,
        p_wild_idxs,
        has_trailing_ellipsis_sub,
        span,
    ):
        return st_av
    return _synth_sub_meta_try_value_sub(
        hooks, cursor, cf_ctx, solver, dm, diag, expr, base_cv^, args_span, span
    )


@inline(.never)
def _synth_sub_mlir_deferred(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_cv: CValue,
    bct_sub: TypeId,
    args_span: SliceSpan,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    if case .mlir_deferred_type(ms_sym) = dm.arenas.types.get(bct_sub).kind:
        var out_ms_tid = bct_sub
        var out_ms_pv = Optional[PValue](None)
        var out_ms_ct = False
        var ms_name = dm.arenas.interner.resolve_ref(ms_sym)
        if (
            ms_name == "__mlir_attr" or ms_name == "__mlir_deferred_attr"
        ) and _has_ast(cursor, dm):
            var ma_av = dm.files.asts[Int(cursor.ast_idx)].view_call_args(
                args_span
            )
            var ma_exprs = List[ExprId](capacity=len(ma_av))
            for mai in range(len(ma_av)):
                ma_exprs.append(ma_av[mai].value)
            var ma_txt = String("")
            var ma_ty_expr = ExprId.INVALID
            for mai in range(len(ma_exprs)):
                var mau = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                    ma_exprs[mai]
                )
                if not mau.is_valid():
                    continue
                var mak = dm.files.asts[Int(cursor.ast_idx)].get_expr(mau).kind
                if case .decl_ref(ms_id, is_esc) = mak:
                    if is_esc:
                        ma_txt += String(dm.arenas.interner.resolve_ref(ms_id))
                    else:
                        ma_ty_expr = mau
                elif case .string_lit(sp_ma, _) = mak:
                    var sv_ma = dm.files.asts[Int(cursor.ast_idx)].view_syms(
                        sp_ma
                    )
                    for svi in range(len(sv_ma)):
                        ma_txt += String(
                            dm.arenas.interner.resolve_ref(sv_ma[svi])
                        )
                else:
                    ma_ty_expr = mau
            var ma_iv_opt = parse_mlir_attr_struct_int_val(ma_txt)
            if ma_ty_expr.is_valid() and ma_txt.strip().endswith(":"):
                var ma_te_u = ma_ty_expr
                if case .unary_op(uop_ms, in_ms) = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(ma_te_u).kind
                ):
                    if uop_ms == AstUnaryOp.pos:
                        ma_te_u = dm.files.asts[
                            Int(cursor.ast_idx)
                        ].unwrap_parens(in_ms)
                var _sp_ma_d = diag.begin_spec_scope()
                var ma_tok = solver.begin_trial(diag)
                var ma_rt = _eval_type_expr(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    ma_te_u,
                    cursor.scope,
                )
                solver.rollback_trial(ma_tok, diag)
                diag.end_spec_scope_rollback(_sp_ma_d)
                if (
                    ma_rt.is_valid()
                    and not dm.arenas.types.is_error_type(ma_rt)
                    and ma_rt != dm.arenas.types.type_type()
                ):
                    out_ms_tid = ma_rt
                    out_ms_ct = True
            elif ma_txt != "":
                var ma_parsed = parse_mlir_attr_type_and_val(
                    ma_txt, dm.arenas.types, dm.arenas.interner
                )
                if ma_parsed[0].is_valid():
                    out_ms_tid = ma_parsed[0]
                    out_ms_ct = True
                    if ma_parsed[1] == 1:
                        out_ms_pv = Optional[PValue](
                            PValue.dtype_val(UInt16(ma_parsed[2]))
                        )
                    elif ma_parsed[1] == 2:
                        out_ms_pv = Optional[PValue](
                            PValue.bool_val(ma_parsed[2] != 0)
                        )
                    elif ma_parsed[1] == 3:
                        out_ms_pv = Optional[PValue](
                            PValue.int_val(ma_parsed[2], out_ms_tid)
                        )
            if case .some(ma_iv) = ma_iv_opt:
                var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
                out_ms_pv = Optional[PValue](PValue.int_val(ma_iv, idx_tid))
                out_ms_ct = True
        elif dm.arenas.interner.resolve_ref(
            ms_sym
        ) == "__mlir_type" and _has_ast(cursor, dm):
            var mt_in = TypeId.INVALID
            var mt_sp_tok = solver.eval_ctx.begin_speculative_diags()
            var mt_ev = eval_comptime_ast_expr(
                cursor.file_id,
                cursor.ast_idx,
                expr,
                cursor.scope,
                dm,
                diag,
                solver.eval_ctx,
                cf_ctx,
                require_comptime=False,
            )
            solver.eval_ctx.discard_speculative_diags(mt_sp_tok, diag)
            solver.eval_ctx.end_speculative_diags(mt_sp_tok, diag, commit=False)
            if mt_ev.kind != EvalOutcomeKind.error_poisoned:
                match mt_ev.value:
                    case .type_val(tv_m) | .singleton_val(tv_m):
                        mt_in = tv_m
                    case _:
                        pass
            if (
                not mt_in.is_valid()
                or dm.arenas.types.is_error_type(mt_in)
                or mt_in == dm.arenas.types.type_type()
            ):
                var mt_sp2 = solver.eval_ctx.begin_speculative_diags()
                try:
                    var ml_r = dm._resolve_mlir_type_subscript_in_type_pos(
                        diag,
                        cursor.file_id,
                        cursor.ast_idx,
                        expr,
                        args_span,
                        cursor.scope,
                        span,
                    )
                    if case .some(ml_t) = ml_r[0]:
                        mt_in = ml_t
                except:
                    pass
                solver.eval_ctx.discard_speculative_diags(mt_sp2, diag)
                solver.eval_ctx.end_speculative_diags(
                    mt_sp2, diag, commit=False
                )
            if (
                mt_in.is_valid()
                and not dm.arenas.types.is_error_type(mt_in)
                and mt_in != dm.arenas.types.type_type()
            ):
                var mt_ic = pre_align_param(mt_in, dm.arenas.types)
                if mt_ic.is_valid() and Int(mt_ic.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(mt_u) = dm.arenas.types.get(mt_ic).kind:
                        mt_in = mt_u
                out_ms_tid = dm.arenas.types.make_meta_type(mt_in)
                out_ms_pv = Optional[PValue](PValue.type_val(mt_in))
                out_ms_ct = True
        _record_expr(cursor, solver, expr, out_ms_tid)
        var cvi_ms = solver.m4.push_cvalue(
            CValue(
                out_ms_tid,
                base_cv.origin,
                base_cv.category,
                out_ms_ct,
                out_ms_pv,
            )
        )
        return Optional[AnyValuePayload](AnyValuePayload.cvalue_idx(cvi_ms))

    return None


@inline(.never)
def _synth_sub_uvalue_base(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    uv: UValue,
    args_span: SliceSpan,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    if case .inferred_base_attr_ref(_) = uv:
        return Optional[AnyValuePayload](
            AnyValuePayload.uvalue(UValue.inferred_base_attr_ref(expr))
        )
    elif case .overload_set(os_idx_fn) = uv:
        var ast_p_fn = _ast_call_args_to_param_and_runtime(
            dm.files.asts[Int(cursor.ast_idx)], args_span
        )
        var fn_p_ops = _eval_call_args_to_operands(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ast_p_fn,
            is_param_args=True,
        )
        if case .some(spec_fn_av) = try_specialize_fn_overload_subscript(
            os_idx_fn, fn_p_ops, cursor, solver, dm, diag, expr, span
        ):
            return Optional[AnyValuePayload](spec_fn_av)
    return None


@inline(.never)
def _synth_sub_value_getitem(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_cv: CValue,
    args_span: SliceSpan,
    span: FileSpan,
) -> AnyValuePayload:
    var bct_sub = pre_align_param(base_cv.type_id, dm.arenas.types)
    if bct_sub.is_valid() and Int(bct_sub.raw) < Int(dm.arenas.types.count()):
        if case .some(ms_av) = _synth_sub_mlir_deferred(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            expr,
            base_cv,
            bct_sub,
            args_span,
            span,
        ):
            return ms_av
    var sub_res = _resolve_subscript_expr(
        hooks, cursor, cf_ctx, solver, dm, diag, expr, base_cv, args_span
    )
    var out_cv = sub_res[1].copy()
    if dm.arenas.types.is_error_type(out_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(out_cv.type_id).kind:
            ed = d
        return AnyValuePayload.error_val(ed)
    return AnyValuePayload.cvalue_idx(solver.m4.push_cvalue(out_cv^))


def _synthesize_subscript_expr(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    base_e: ExprId,
    args_span: SliceSpan,
) -> AnyValuePayload:
    var span = _expr_span(cursor, dm, expr)
    if case .some(dc_av) = _synth_sub_downcast(
        hooks, cursor, cf_ctx, solver, dm, diag, expr, base_e, args_span
    ):
        return dc_av
    if case .some(ue_av) = _synth_sub_union_enum_payload(
        hooks, cursor, cf_ctx, solver, dm, diag, expr, base_e, args_span, span
    ):
        return ue_av
    if case .some(oi_av) = _synth_sub_origin_interior(
        hooks, cursor, cf_ctx, solver, dm, diag, expr, base_e, args_span, span
    ):
        return oi_av
    var base_av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, base_e)
    if case .error_val(_) = base_av:
        return base_av
    if case .uvalue(uv) = base_av:
        if case .some(uv_av) = _synth_sub_uvalue_base(
            hooks, cursor, cf_ctx, solver, dm, diag, expr, uv, args_span, span
        ):
            return uv_av
    var base_cv = hooks.coerce_to_dest(
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        base_av,
        base_e,
        ExprDest.unguided(ExprContext.value),
    )
    if dm.arenas.types.is_error_type(base_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(base_cv.type_id).kind:
            ed = d
        return AnyValuePayload.error_val(ed)
    if _is_meta_type_val(dm, base_cv.type_id) or (
        base_cv.type_id.is_valid()
        and Int(base_cv.type_id.raw) < Int(dm.arenas.types.count())
        and _is_generator_type(dm.arenas.types, base_cv.type_id)
    ):
        return _synth_sub_meta_or_gen(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            expr,
            base_cv^,
            args_span,
            span,
        )
    return _synth_sub_value_getitem(
        hooks, cursor, cf_ctx, solver, dm, diag, expr, base_cv, args_span, span
    )
