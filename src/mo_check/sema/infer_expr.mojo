"""Phase 3 Inference concrete InferHooks, bidirectional synthesize/check/coerce_to_dest, and non-generic public wrappers."""

from std.collections import (
    ImmSpan,
    List,
    Optional,
    Set,
)
from std.memory import bitcast
from mo_check.diag.engine import (
    DiagnosticEngine,
    DiagnosticRecord,
    DiagnosticSeverity,
)
from mo_check.eval.assumptions import EvalOutcomeKind
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    eval_comptime_ast_expr,
    strip_string_lit_quotes,
)
from mo_check.eval.propositions import prove_bool_expr
from mo_check.eval.stage1_fold import (
    M3FnParamSpec,
    ParamPassingMode,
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
from mo_check.ir.types import PassingKind, TypeKind
from mo_check.loader.bridge_origins import _named_origin_const_impl
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.loader.param_scoping_checks import (
    collect_trait_bound_decl_targets,
    emit_unqualified_struct_param_diag,
    is_unqualified_enclosing_struct_param,
)
from mo_check.sema.overload import (
    OverloadImplicitConvertHook,
    OverloadResolver,
    _extract_struct_type_and_params,
    _lookup_type_methods_in_scope,
    _ov_incompatible_simd_implicit_convert,
    can_zero_cost_convert_fn_types,
    check_param_slot_bounds_and_types,
    resolve_implicit_conversion,
)
from mo_check.sema.param_helpers import _type_has_only_rigid_symbolic_nodes
from mo_check.sema.param_inf import (
    ParamInfSlot,
    ParamMatcher,
    ParamMatcherEnv,
    ParamSlotState,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    align_struct_param_slots_env,
    extract_type_from_pe,
    fn_types_structurally_compatible,
    get_bool_type_sema,
    get_int_type_sema,
    get_string_type_sema,
    is_nonmaterializable_literal_type,
    is_origin_struct_type,
    is_parametric_tuple_type,
    is_symbolic_or_deferred_type,
    is_tuple_struct_type,
    lookup_std_or_prelude_struct,
    pre_align_param,
    resolve_type_projection_sema,
    safe_intern_pvalue,
    subst_mojoc_base_type_params,
    unwrap_import_decl_fast,
    unwrap_struct_generator_type,
    unwrap_upcast_downcast_pe,
)
from mo_check.sema.param_matcher import classify_unsafe_ref_origin_conv
from mo_check.sema.solver_ctx import (
    AnyValuePayload,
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
from mo_check.sema.traits import (
    check_trait_conformance_sema,
    emit_metatype_to_trait_conversion,
)
from mo_check.sema.overload_bounds import (
    _get_deprecated_info,
    _get_unavailable_info,
)
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstChainedCmpOp,
    AstInterpPart,
    AstUnaryOp,
    ExprKind,
)
from .infer_attr_sub import (
    _synthesize_attr_ref,
    _synthesize_meta_attr_ref,
    _synthesize_subscript_expr,
)
from .infer_calls import (
    _synthesize_binary_op,
    _synthesize_call_expr,
    _synthesize_magic_call,
)
from .infer_common_type import (
    _check_implicitly_copyable_type,
    _emit_comptime_non_implicitly_copyable_diag,
    _emit_type_mismatch_or_implicit_diag,
    _expr_is_unmaterialized_comptime_alias_ref,
    _extract_mut_from_origin_type,
    _is_concrete_op_target,
    _is_enum_or_union_unit_case_expr,
    _is_generator_type,
    _pvalue_type_id,
    _try_resolve_or_diagnose_cmp_pair,
)
from .infer_core import (
    InferCursor,
    InferHooks,
    _collect_fn_overload_siblings,
    _diag_type_name,
    _expr_span,
    _find_existing_failed_alias_diag,
    _has_ast,
    _is_concrete_non_symbolic_target,
    _is_meta_type_val,
    _is_nonfatal_ct_eval_fallback_code,
    _is_pure_float_literal_ast_expr,
    _is_pure_int_literal_ast_expr,
    _materialize_cvalue,
    _p3_key,
    _poison_expr,
    _record_expr,
    _record_failed_alias_chain,
    _simd_fails_bitwise_dtype_constraint,
    _update_decl_resolved_type,
    _wrap_overloads_as_uvalue,
    build_resolved_call_info,
    resolve_nonmaterializable_target,
)
from .infer_type_eval import (
    _eval_fn_type_ast,
    _normalize_decl_param_index_to_decl,
    _synthesize_mojo_source_alias_decl,
)
from .infer_uvalue_assign import (
    _build_array_or_list_type,
    _build_dict_type,
    _build_provisional_lambda_uvalue,
    _build_tuple_type_or_struct,
    _extract_callable_sig_from_expected,
    _finalize_unresolved_lambda_uvalue,
    _get_none_struct_or_ir_type,
    _synthesize_lambda_expr,
    check_assignment_impl,
    check_if_expr_impl,
    resolve_inferred_base_attr_ref_impl,
    resolve_initializer_uvalue_impl,
)


def make_infer_hooks() -> InferHooks:
    """Build the concrete thin-fn dispatch table for `sema/infer`."""
    return InferHooks(_synthesize_entry, _check_entry, _coerce_to_dest_entry)


def synthesize(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
) -> AnyValuePayload:
    return _synthesize_entry(
        make_infer_hooks(), cursor, cf_ctx, solver, dm, diag, expr
    )


def check(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    dest: ExprDest,
) -> CValue:
    return _check_entry(
        make_infer_hooks(), cursor, cf_ctx, solver, dm, diag, expr, dest
    )


def coerce_to_dest(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    av: AnyValuePayload,
    expr: ExprId,
    dest: ExprDest,
) -> CValue:
    """Resolves `AnyValuePayload` into a valid `CValue` against `dest` (Zero-`Unknown` guarantee).
    """
    return _coerce_to_dest_entry(
        make_infer_hooks(), cursor, cf_ctx, solver, dm, diag, av, expr, dest
    )


def resolve_inferred_base_attr_ref(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    dest: ExprDest,
) -> CValue:
    return resolve_inferred_base_attr_ref_impl(
        make_infer_hooks(), cursor, cf_ctx, solver, dm, diag, expr, dest
    )


def resolve_initializer_uvalue(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    syntax: InitializerSyntax,
    dest: ExprDest,
) -> CValue:
    return resolve_initializer_uvalue_impl(
        make_infer_hooks(), cursor, cf_ctx, solver, dm, diag, expr, syntax, dest
    )


def check_if_expr(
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
    return check_if_expr_impl(
        make_infer_hooks(),
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        cond_e,
        then_e,
        else_e,
        dest,
    )


def check_assignment(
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
    return check_assignment_impl(
        make_infer_hooks(),
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        op,
        lhs_e,
        rhs_e,
    )


comptime MAX_INFER_EXPR_DEPTH: Int = 192


def _synthesize_entry(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
) -> AnyValuePayload:
    if cursor.expr_depth >= MAX_INFER_EXPR_DEPTH:
        var sp = (
            dm.files.asts[Int(cursor.ast_idx)]
            .get_expr(expr)
            .span if expr.is_valid()
            and _has_ast(cursor, dm) else FileSpan.INVALID
        )
        var d = diag.emit(
            "E-INFER-NESTING-LIMIT",
            sp,
            "maximum expression nesting depth exceeded during type inference",
        )
        return AnyValuePayload.error_val(d)
    cursor.expr_depth += 1
    var av = _synthesize_impl(hooks, cursor, cf_ctx, solver, dm, diag, expr)
    cursor.expr_depth -= 1
    if case .cvalue_idx(cvi) = av:
        if Int(cvi) < len(solver.m4.cvalues):
            cursor.record_expr_cvalue(expr, solver.m4.cvalues[Int(cvi)])
    return av


@inline(.never)
def _synth_synthetic_base_override(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    syn_tid: TypeId,
) -> AnyValuePayload:
    var expr_kind = dm.files.asts[Int(cursor.ast_idx)].get_expr(expr).kind
    if case .inferred_attr_ref(msym, _) = expr_kind:
        if dm.arenas.types.is_error_type(syn_tid):
            var ed_syn = DiagId.INVALID
            if case .error_type(ds) = dm.arenas.types.get(syn_tid).kind:
                ed_syn = ds
            if not ed_syn.is_valid():
                ed_syn = diag.emit(
                    "undefined-member",
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(expr).span,
                    "invalid target type for contextual member reference",
                )
            return AnyValuePayload.error_val(ed_syn)
        # M11 completion recovery: partial `.<cursor>` (`msym == SYM_EMPTY`).
        # Record contextual target `TypeId` on `Phase3TypedInfo` for `.` member
        # completion and suppress secondary `[undefined-member]` cascade!
        if msym == StringInterner.SYM_EMPTY:
            var eff_syn_tid = unwrap_struct_generator_type(
                dm, pre_align_param(syn_tid, dm.arenas.types)
            )
            cursor.record_expr_cvalue(
                expr,
                CValue(
                    eff_syn_tid,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    False,
                    None,
                ),
            )
            var parse_did = dm.files.asts[
                Int(cursor.ast_idx)
            ].partial_expr_diag(expr)
            if not parse_did.is_valid():
                parse_did = DiagId.INTERNAL_FALLBACK
            if cursor.file_id.is_valid() and expr.is_valid():
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
            return AnyValuePayload.error_val(parse_did)
        if case .some(mres) = _synthesize_meta_attr_ref(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            expr,
            syn_tid,
            msym,
        ):
            return mres
        var syn_span = dm.files.asts[Int(cursor.ast_idx)].get_expr(expr).span
        var mname = String(dm.arenas.interner.resolve_ref(msym))
        var tname = _diag_type_name(dm, syn_tid)
        var did = diag.emit(
            "undefined-member",
            syn_span,
            String("type '", tname, "' has no member '", mname, "'"),
        )
        return AnyValuePayload.error_val(did)
    var mt = dm.arenas.types.make_meta_type(syn_tid)
    var cvi = solver.m4.push_cvalue(
        CValue(
            mt,
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            Optional[PValue](PValue.type_val(syn_tid)),
        )
    )
    return AnyValuePayload.cvalue_idx(cvi)


@inline(.never)
def _synth_literal_expr(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> AnyValuePayload:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var node = ast.get_expr(expr)
    match node.kind:
        case .int_lit(val, _, _):
            var pop_int_t = dm.arenas.types.intern(
                TypeKind.pop_int_literal_type()
            )
            var pv = PValue.int_val(Int64(val), pop_int_t)
            var int_lit_t = pop_int_t
            var int_lit_decl = lookup_std_or_prelude_struct(
                "IntLiteral", solver, dm, diag, span
            )
            if dm.arenas.decls.is_valid_id(int_lit_decl):
                var p_arg = dm.arenas.param_exprs.make_int(
                    Int64(val), pop_int_t
                )
                var ps: List[ParamExprId] = [p_arg]
                int_lit_t = dm.arenas.types.intern(
                    TypeKind.struct_type(
                        int_lit_decl,
                        dm.arenas.types.intern_param_slice(ImmSpan(ps)),
                    )
                )
            _record_expr(cursor, solver, expr, int_lit_t)
            var cvi = solver.m4.push_cvalue(
                CValue(
                    int_lit_t,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    True,
                    Optional[PValue](pv),
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)

        case .float_lit(text_sym):
            var pop_flt_t = dm.arenas.types.intern(
                TypeKind.pop_float_literal_type()
            )
            var f_bits: UInt64 = 0
            if text_sym != 0:
                try:
                    var fval = Float64(
                        String(dm.arenas.interner.resolve_ref(text_sym))
                    )
                    f_bits = bitcast[DType.uint64](fval)
                except:
                    f_bits = 0
            var pv = PValue.float_val(f_bits, pop_flt_t)
            var flt_lit_t = pop_flt_t
            var flt_lit_decl = lookup_std_or_prelude_struct(
                "FloatLiteral", solver, dm, diag, span
            )
            if dm.arenas.decls.is_valid_id(flt_lit_decl):
                var p_arg = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(pv)
                )
                var ps: List[ParamExprId] = [p_arg]
                flt_lit_t = dm.arenas.types.intern(
                    TypeKind.struct_type(
                        flt_lit_decl,
                        dm.arenas.types.intern_param_slice(ImmSpan(ps)),
                    )
                )
            _record_expr(cursor, solver, expr, flt_lit_t)
            var cvi = solver.m4.push_cvalue(
                CValue(
                    flt_lit_t,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    True,
                    Optional[PValue](pv),
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)

        case .bool_lit(b):
            var bool_t = get_bool_type_sema(solver, dm, diag, span)
            var pv = PValue.bool_val(b)
            _record_expr(cursor, solver, expr, bool_t)
            var cvi = solver.m4.push_cvalue(
                CValue(
                    bool_t,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    True,
                    Optional[PValue](pv),
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)

        case .none_lit():
            var none_t = _get_none_struct_or_ir_type(solver, dm, diag, span)
            _record_expr(cursor, solver, expr, none_t)
            var cvi = solver.m4.push_cvalue(
                CValue(
                    none_t,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    True,
                    Optional[PValue](PValue.none_val()),
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)

        case .string_lit(syms_span, _):
            var sv = ast.view_syms(syms_span)
            var sym_list = List[UInt32](capacity=len(sv))
            for i in range(len(sv)):
                sym_list.append(sv[i])
            var str_lit_decl = lookup_std_or_prelude_struct(
                "StringLiteral", solver, dm, diag, span
            )
            var s_val = String("")
            for i in range(len(sym_list)):
                s_val += strip_string_lit_quotes(
                    String(dm.arenas.interner.resolve_ref(sym_list[i]))
                )
            var str_sym = dm.arenas.interner.intern(s_val)
            var str_tid = dm.arenas.types.string_type()
            if dm.arenas.decls.is_valid_id(str_lit_decl):
                var p_arg = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.string_val(str_sym))
                )
                var ps: List[ParamExprId] = [p_arg]
                str_tid = dm.arenas.types.intern(
                    TypeKind.struct_type(
                        str_lit_decl,
                        dm.arenas.types.intern_param_slice(ImmSpan(ps)),
                    )
                )
            _record_expr(cursor, solver, expr, str_tid)
            var cvi = solver.m4.push_cvalue(
                CValue(
                    str_tid,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    True,
                    Optional[PValue](PValue.string_val(str_sym)),
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)

        case .tstring_lit(parts_span, _):
            var ip_v = ast.view_interp_parts(parts_span)
            var parts = List[AstInterpPart](capacity=len(ip_v))
            for i in range(len(ip_v)):
                parts.append(ip_v[i])
            for i in range(len(parts)):
                if parts[i].expr.is_valid():
                    var pcv = _check_entry(
                        hooks,
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        parts[i].expr,
                        ExprDest.unguided(ExprContext.value),
                    )
                    if dm.arenas.types.is_error_type(pcv.type_id):
                        var ed = DiagId.INVALID
                        if case .error_type(d) = dm.arenas.types.get(
                            pcv.type_id
                        ).kind:
                            ed = d
                        return AnyValuePayload.error_val(ed)
            var str_t = get_string_type_sema(solver, dm, diag, span)
            _record_expr(cursor, solver, expr, str_t)
            var cvi = solver.m4.push_cvalue(
                CValue(
                    str_t, OriginId.INVALID, ValueCategory.rvalue, False, None
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)

        case _:
            return AnyValuePayload.error_val(DiagId.INVALID)


@inline(.never)
def _synth_self_type_lit(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
) -> AnyValuePayload:
    if (
        cf_ctx.exec.self_override_type.is_valid()
        and cursor.scope == cf_ctx.exec.self_override_match_scope
    ):
        var self_mt_ov = dm.arenas.types.make_meta_type(
            cf_ctx.exec.self_override_type
        )
        _record_expr(cursor, solver, expr, self_mt_ov)
        var cvi_ov = solver.m4.push_cvalue(
            CValue(
                self_mt_ov,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](
                    PValue.type_val(cf_ctx.exec.self_override_type)
                ),
            )
        )
        return AnyValuePayload.cvalue_idx(cvi_ov)
    var self_tid = dm.arenas.types.type_type()
    if dm.arenas.decls.is_valid_id(cursor.enclosing_type_decl):
        var enc_tk = dm.arenas.decls.get_entry(cursor.enclosing_type_decl).kind
        if enc_tk == DeclKind.extension_decl:
            if case .some(ext_t_raw) = dm.extension_target_type.find(
                cursor.enclosing_type_decl
            ):
                var ext_in = ext_t_raw
                if case .some(inner_e) = _is_meta_type_val(dm, ext_in):
                    ext_in = inner_e
                if ext_in.is_valid():
                    self_tid = ext_in
        elif dm.arenas.decls.has_signature(cursor.enclosing_type_decl):
            var ssig = dm.arenas.decls.get_signature(
                cursor.enclosing_type_decl
            ).copy()
            var st = ssig.type_id
            if case .some(inner) = _is_meta_type_val(dm, st):
                st = inner
            var st_c = pre_align_param(st, dm.arenas.types)
            if (
                dm.arenas.decls.get_entry(cursor.enclosing_type_decl).kind
                == DeclKind.struct_decl
                and st_c.is_valid()
                and Int(st_c.raw) < Int(dm.arenas.types.count())
            ):
                var need_self_param_fill = False
                var cur_s_psp = SliceSpan.EMPTY
                match dm.arenas.types.get(st_c).kind:
                    case .type_signature(_):
                        need_self_param_fill = True
                    case .struct_type(_, s_psp_chk):
                        cur_s_psp = s_psp_chk
                        if not ssig.param_decls.is_empty():
                            need_self_param_fill = True
                    case _:
                        pass
                if need_self_param_fill:
                    var sp_pds = dm.arenas.decls.decl_ids_view(ssig.param_decls)
                    var cur_spv = dm.arenas.types.param_slice_view(cur_s_psp)
                    var sp_specs_span = dm.arenas.decls.get_param_specs(
                        cursor.enclosing_type_decl
                    )
                    var sp_specs_v = dm.arenas.types.fn_param_slice_view(
                        sp_specs_span
                    )
                    var sp_pes = List[ParamExprId](capacity=len(sp_pds))
                    for spi in range(len(sp_pds)):
                        var spd_i = sp_pds[spi]
                        var spd_t = dm.arenas.decls.get_signature(
                            spd_i
                        ).type_id if dm.arenas.decls.has_signature(
                            spd_i
                        ) else dm.arenas.types.type_type()
                        var spd_tc = pre_align_param(spd_t, dm.arenas.types)
                        var spd_is_variadic = spi < len(sp_specs_v) and (
                            sp_specs_v[spi].passing
                            == PassingKind.variadic_types
                            or sp_specs_v[spi].passing
                            == PassingKind.variadic_vals
                        )
                        var spd_is_type_param = False
                        if (
                            not spd_is_variadic
                            and spd_tc.is_valid()
                            and Int(spd_tc.raw) < Int(dm.arenas.types.count())
                        ):
                            match dm.arenas.types.get(spd_tc).kind:
                                case (
                                    .type_type()
                                    | .trait_type(_)
                                    | .trait_intersection(_)
                                    | .some_trait(_)
                                    | .non_struct_type()
                                ):
                                    spd_is_type_param = True
                                case _:
                                    pass
                        if spd_is_type_param:
                            var pd_tid = dm.arenas.types.intern(
                                TypeKind.param_decl_type(spd_i)
                            )
                            sp_pes.append(
                                dm.arenas.param_exprs.intern(
                                    ParamExprNode.type_param(pd_tid, spd_t)
                                )
                            )
                        elif spi < len(cur_spv):
                            sp_pes.append(cur_spv[spi])
                        else:
                            sp_pes.append(
                                dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_decl_ref(spd_i, spd_t)
                                )
                            )
                    st = dm.arenas.types.intern(
                        TypeKind.struct_type(
                            cursor.enclosing_type_decl,
                            dm.arenas.types.intern_param_slice(ImmSpan(sp_pes)),
                        )
                    )
            self_tid = st
    var mt = dm.arenas.types.make_meta_type(self_tid)
    _record_expr(cursor, solver, expr, mt)
    var cvi = solver.m4.push_cvalue(
        CValue(
            mt,
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            Optional[PValue](PValue.type_val(self_tid)),
        )
    )
    return AnyValuePayload.cvalue_idx(cvi)


@inline(.never)
def _synth_decl_ref_undefined(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    su: UInt32,
    span: FileSpan,
) -> AnyValuePayload:
    if case .some(lv) = solver.eval_ctx.lookup_local(su):
        var ptid = dm.arenas.types.type_type()
        if case .type_val(_) = lv:
            ptid = dm.arenas.types.type_type()
        elif case .int_val(_, it) = lv:
            ptid = it
        elif case .bool_val(_) = lv:
            ptid = get_bool_type_sema(solver, dm, diag, span)
        elif case .string_val(_) = lv:
            ptid = get_string_type_sema(solver, dm, diag, span)
        _record_expr(cursor, solver, expr, ptid)
        var cvi = solver.m4.push_cvalue(
            CValue(
                ptid,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](lv),
            )
        )
        return AnyValuePayload.cvalue_idx(cvi)
    var name = String(dm.arenas.interner.resolve_ref(su))
    if (
        name == "__mlir_op"
        or name == "__mlir_type"
        or name == "__mlir_attr"
        or name == "__mlir_deferred_attr"
    ):
        var m_t = dm.arenas.types.intern(TypeKind.mlir_deferred_type(su))
        _record_expr(cursor, solver, expr, m_t)
        var cvi = solver.m4.push_cvalue(
            CValue(
                m_t,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                None,
            )
        )
        return AnyValuePayload.cvalue_idx(cvi)
    var did = diag.emit(
        "undeclared-identifier",
        span,
        String("use of unknown declaration '", name, "'"),
    )
    return AnyValuePayload.error_val(did)


@inline(.never)
def _synth_decl_ref_param(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    d0: DeclId,
    span: FileSpan,
) -> AnyValuePayload:
    var e0 = dm.arenas.decls.get_entry(d0).copy()
    var unq_hdr = (
        cursor.enclosing_type_decl if dm.arenas.decls.is_valid_id(
            cursor.enclosing_type_decl
        )
        and dm.arenas.decls.get_entry(cursor.enclosing_type_decl).kind
        == DeclKind.extension_decl else cursor.enclosing_decl
    )
    if is_unqualified_enclosing_struct_param(dm.arenas, d0, unq_hdr):
        var udid_e = emit_unqualified_struct_param_diag(
            dm.arenas, diag, d0, span
        )
        return AnyValuePayload.error_val(udid_e)
    var ptid = dm.arenas.decls.get_signature(
        d0
    ).type_id if dm.arenas.decls.has_signature(
        d0
    ) else dm.arenas.types.type_type()
    if dm.arenas.decls.is_valid_id(e0.parent_decl):
        var par_owner0 = unwrap_import_decl_fast(dm, e0.parent_decl)
        ptid = _normalize_decl_param_index_to_decl(
            ptid, par_owner0, dm, target_depth=0
        )
        if dm.arenas.decls.is_valid_id(par_owner0):
            var par_par0 = unwrap_import_decl_fast(
                dm,
                dm.arenas.decls.get_entry(par_owner0).parent_decl,
            )
            if dm.arenas.decls.is_valid_id(par_par0):
                ptid = _normalize_decl_param_index_to_decl(
                    ptid, par_par0, dm, target_depth=1
                )
    var out_ptid = ptid
    var pval_opt: Optional[PValue]
    var p_ct = pre_align_param(ptid, dm.arenas.types)
    if p_ct.is_valid() and Int(p_ct.raw) < Int(dm.arenas.types.count()):
        if is_origin_struct_type(dm, p_ct):
            var om_p = OriginMutability.imm()
            if case .some(om_ext) = _extract_mut_from_origin_type(dm, p_ct):
                om_p = om_ext
            var o_self = dm.arenas.origins.intern_param_decl_ref(d0, om_p)
            pval_opt = Optional[PValue](PValue.origin_val(o_self))
        else:
            match dm.arenas.types.get(p_ct).kind:
                case (
                    .meta_type(_)
                    | .type_type()
                    | .trait_type(_)
                    | .trait_intersection(_)
                    | .some_trait(_)
                ):
                    var p_self_t = dm.arenas.types.intern(
                        TypeKind.param_decl_type(d0)
                    )
                    out_ptid = dm.arenas.types.make_meta_type(p_self_t)
                    pval_opt = Optional[PValue](PValue.type_val(p_self_t))
                case .origin_type(_):
                    var om_p2 = OriginMutability.imm()
                    if case .some(om_ext2) = _extract_mut_from_origin_type(
                        dm, p_ct
                    ):
                        om_p2 = om_ext2
                    var o_self = dm.arenas.origins.intern_param_decl_ref(
                        d0, om_p2
                    )
                    pval_opt = Optional[PValue](PValue.origin_val(o_self))
                case _:
                    var pe_self = dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(d0, ptid)
                    )
                    pval_opt = Optional[PValue](
                        PValue.symbolic_param_expr(pe_self)
                    )
    else:
        var pe_self = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(d0, ptid)
        )
        pval_opt = Optional[PValue](PValue.symbolic_param_expr(pe_self))
    _record_expr(cursor, solver, expr, out_ptid)
    var cvi = solver.m4.push_cvalue(
        CValue(
            out_ptid,
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            pval_opt,
        )
    )
    return AnyValuePayload.cvalue_idx(cvi)


@inline(.never)
def _synth_decl_ref_alias_eval_init(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    d0: DeclId,
    init_expr: ExprId,
    mut alias_pv_opt: Optional[PValue],
) -> Optional[AnyValuePayload]:
    var e0 = dm.arenas.decls.get_entry(d0).copy()
    if case .some(aref) = dm.decl_ast_ref.find(d0):
        var afid = aref[0]
        if dm.files.has_file(afid):
            var aast_idx = dm.files.entries[Int(afid.raw)].ast_idx
            if aast_idx != 0xFFFF_FFFF:
                var was_spec_ct = len(solver.eval_ctx.active_spec_stack) > 0
                var ct_tok = solver.eval_ctx.begin_speculative_diags()
                var ev = eval_comptime_ast_expr(
                    afid,
                    aast_idx,
                    init_expr,
                    e0.scope,
                    dm,
                    diag,
                    solver.eval_ctx,
                    cf_ctx,
                    require_comptime=True,
                )
                var failed_chain_snap = (
                    cf_ctx.recursion.last_failed_alias_chain.copy()
                )
                var poison_rec_opt = Optional[DiagnosticRecord](None)
                var ev_did = DiagId.INVALID
                if ev.kind == EvalOutcomeKind.error_poisoned:
                    if case .error_pval(ed_v) = ev.value:
                        ev_did = ed_v
                if diag.has_record(ev_did):
                    poison_rec_opt = Optional[DiagnosticRecord](
                        diag.get_record(ev_did).copy()
                    )
                solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
                solver.eval_ctx.end_speculative_diags(
                    ct_tok, diag, commit=False
                )
                if ev.kind == EvalOutcomeKind.error_poisoned:
                    if case .some(prec) = poison_rec_opt:
                        if (
                            prec.severity == DiagnosticSeverity.error
                            and not _is_nonfatal_ct_eval_fallback_code(
                                prec.code
                            )
                        ):
                            var p_did = _find_existing_failed_alias_diag(
                                cursor,
                                d0,
                                failed_chain_snap,
                            )
                            if not p_did.is_valid():
                                p_did = solver.eval_ctx._emit_diag(
                                    diag,
                                    prec.code,
                                    prec.span,
                                    prec.message,
                                ) if was_spec_ct else diag.emit(
                                    prec.code,
                                    prec.span,
                                    prec.message,
                                )
                            if p_did.is_valid():
                                if not was_spec_ct:
                                    _record_failed_alias_chain(
                                        cursor,
                                        d0,
                                        failed_chain_snap,
                                        p_did,
                                    )
                                _record_expr(
                                    cursor,
                                    solver,
                                    expr,
                                    dm.arenas.types.make_error_type(p_did),
                                )
                                cursor.poisoned_exprs.add(
                                    _p3_key(
                                        cursor.file_id,
                                        expr,
                                    )
                                )
                                return Optional[AnyValuePayload](
                                    AnyValuePayload.error_val(p_did)
                                )
                else:
                    alias_pv_opt = Optional[PValue](ev.value)

    return None


@inline(.never)
def _synth_decl_ref_alias_from_pvalue(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    d0: DeclId,
    init_expr: ExprId,
    cv_raw: PValue,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    var e0 = dm.arenas.decls.get_entry(d0).copy()
    var cv = cv_raw
    if case .symbolic_param_expr(spe) = cv:
        var ev_f = eval_param_expr_with_inliner(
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
        if ev_f.kind == EvalOutcomeKind.folded:
            cv = ev_f.value
    var atid = dm.arenas.decls.get_signature(
        d0
    ).type_id if dm.arenas.decls.has_signature(d0) else TypeId.INVALID
    var unresolved_type_type = False
    var unwrapped_dc_tv = TypeId.INVALID
    if case .symbolic_param_expr(spe_dc) = cv:
        if spe_dc.is_valid() and Int(spe_dc.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .downcast(dc_in_ex, _) = dm.arenas.param_exprs.nodes[
                Int(spe_dc.raw)
            ]:
                var dc_in_u = unwrap_upcast_downcast_pe(dm, dc_in_ex)
                var is_concrete_dc = False
                var concrete_dc_tv = TypeId.INVALID
                if dc_in_u.is_valid() and Int(dc_in_u.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(dc_in_u.raw)]:
                        case .value(.type_val(tv_dc)) | .value(
                            .singleton_val(tv_dc)
                        ) | .type_param(tv_dc, _):
                            var tvc_dc = pre_align_param(tv_dc, dm.arenas.types)
                            if tvc_dc.is_valid() and Int(tvc_dc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(tvc_dc).kind:
                                    case (
                                        .type_type()
                                        | .type_projection(_, _, _)
                                        | .trait_type(_)
                                        | .trait_intersection(_)
                                    ):
                                        pass
                                    case _:
                                        is_concrete_dc = True
                                        concrete_dc_tv = tv_dc
                        case _:
                            pass
                if is_concrete_dc:
                    unwrapped_dc_tv = concrete_dc_tv
                else:
                    unwrapped_dc_tv = dm.arenas.types.intern(
                        TypeKind.type_projection(
                            TypeId.INVALID, DeclId.INVALID, spe_dc
                        )
                    )
            else:
                var spe_u = unwrap_upcast_downcast_pe(dm, spe_dc)
                if (
                    spe_u != spe_dc
                    and spe_u.is_valid()
                    and Int(spe_u.raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    match dm.arenas.param_exprs.nodes[Int(spe_u.raw)]:
                        case .value(.type_val(tv_dc)) | .value(
                            .singleton_val(tv_dc)
                        ) | .type_param(tv_dc, _):
                            unwrapped_dc_tv = tv_dc
                        case _:
                            pass
    var atid_is_pop_float_lit = False
    if atid.is_valid() and Int(atid.raw) < Int(dm.arenas.types.count()):
        if case .pop_float_literal_type() = dm.arenas.types.get(atid).kind:
            atid_is_pop_float_lit = True
    if unwrapped_dc_tv.is_valid():
        var rtv_dc = resolve_type_projection_sema(
            unwrapped_dc_tv, solver, dm, diag, span
        )
        atid = dm.arenas.types.make_meta_type(rtv_dc)
        if rtv_dc == dm.arenas.types.type_type():
            unresolved_type_type = True
    elif case .type_val(tv) = cv:
        var rtv = resolve_type_projection_sema(tv, solver, dm, diag, span)
        if rtv == dm.arenas.types.type_type() and atid.is_valid():
            if case .some(sig_mi) = _is_meta_type_val(dm, atid):
                if sig_mi != dm.arenas.types.type_type():
                    rtv = sig_mi
        cv = PValue.type_val(rtv)
        atid = dm.arenas.types.make_meta_type(rtv)
        if rtv == dm.arenas.types.type_type():
            unresolved_type_type = True
    elif (
        not atid.is_valid()
        or atid == dm.arenas.types.type_type()
        or atid == dm.arenas.types.string_type()
        or atid_is_pop_float_lit
    ):
        atid = _pvalue_type_id(cv, solver, dm, diag, span)
        if case .int_val(_, _) = cv:
            if init_expr.is_valid():
                if case .some(aref_il) = dm.decl_ast_ref.find(d0):
                    if dm.files.has_file(aref_il[0]):
                        var ai_il = dm.files.entries[
                            Int(aref_il[0].raw)
                        ].ast_idx
                        if (
                            ai_il != 0xFFFF_FFFF
                            and _is_pure_int_literal_ast_expr(
                                ai_il,
                                init_expr,
                                e0.scope,
                                cursor,
                                dm,
                            )
                        ):
                            atid = dm.arenas.types.intern(
                                TypeKind.pop_int_literal_type()
                            )
        elif case .float_val(fb_al, _) = cv:
            if init_expr.is_valid():
                if case .some(aref_fl) = dm.decl_ast_ref.find(d0):
                    if dm.files.has_file(aref_fl[0]):
                        var ai_fl = dm.files.entries[
                            Int(aref_fl[0].raw)
                        ].ast_idx
                        if (
                            ai_fl != 0xFFFF_FFFF
                            and _is_pure_float_literal_ast_expr(
                                ai_fl,
                                init_expr,
                                e0.scope,
                                cursor,
                                dm,
                            )
                        ):
                            var pop_fl_t = dm.arenas.types.intern(
                                TypeKind.pop_float_literal_type()
                            )
                            var fld_al = lookup_std_or_prelude_struct(
                                "FloatLiteral", solver, dm, diag, span
                            )
                            if dm.arenas.decls.is_valid_id(fld_al):
                                var fpa = dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.float_val(fb_al, pop_fl_t)
                                    )
                                )
                                var fps: List[ParamExprId] = [fpa]
                                atid = dm.arenas.types.intern(
                                    TypeKind.struct_type(
                                        fld_al,
                                        dm.arenas.types.intern_param_slice(
                                            ImmSpan(fps)
                                        ),
                                    )
                                )
                            else:
                                atid = pop_fl_t
        if case .string_val(sv_sym) = cv:
            var sld = lookup_std_or_prelude_struct(
                "StringLiteral", solver, dm, diag, span
            )
            if dm.arenas.decls.is_valid_id(sld):
                var spa = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.string_val(sv_sym))
                )
                var sps: List[ParamExprId] = [spa]
                atid = dm.arenas.types.intern(
                    TypeKind.struct_type(
                        sld,
                        dm.arenas.types.intern_param_slice(ImmSpan(sps)),
                    )
                )
        if atid == dm.arenas.types.type_type():
            unresolved_type_type = True
    else:
        atid = resolve_type_projection_sema(atid, solver, dm, diag, span)
    if not unresolved_type_type:
        _record_expr(cursor, solver, expr, atid)
        var cvi = solver.m4.push_cvalue(
            CValue(
                atid,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](cv),
            )
        )
        return Optional[AnyValuePayload](AnyValuePayload.cvalue_idx(cvi))

    return None


@inline(.never)
def _synth_decl_ref_alias(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    d0: DeclId,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    var e0 = dm.arenas.decls.get_entry(d0).copy()
    if not cursor.in_uvalue_probe:
        var unavail_a = _get_unavailable_info(dm, d0)
        if unavail_a[0]:
            _ = diag.emit(
                "unavailable",
                span,
                unavail_a[1],
                DiagnosticSeverity.error,
            )
        else:
            var dep_a = _get_deprecated_info(dm, d0)
            if dep_a[0]:
                _ = diag.emit(
                    "deprecated",
                    span,
                    dep_a[1],
                    DiagnosticSeverity.warning,
                )
    if not dm.arenas.decls.has_body(d0) and not dm.active_decls.contains(d0):
        try:
            _ = dm.materialize_decl_body(diag, d0, span)
        except:
            pass
    if dm.arenas.decls.has_body(d0):
        var body_d0 = dm.arenas.decls.get_body(d0).copy()
        if (
            body_d0.init_expr.is_valid()
            and e0.source_kind == DeclOriginSource.mojo_source
        ):
            if case .some(aref_f) = dm.decl_ast_ref.find(d0):
                if dm.files.has_file(aref_f[0]):
                    var a_ai = dm.files.entries[Int(aref_f[0].raw)].ast_idx
                    if a_ai != 0xFFFF_FFFF and Int(a_ai) < len(dm.files.asts):
                        var a_iu = dm.files.asts[Int(a_ai)].unwrap_parens(
                            body_d0.init_expr
                        )
                        if a_iu.is_valid():
                            var a_ik = (
                                dm.files.asts[Int(a_ai)].get_expr(a_iu).kind
                            )
                            if case .decl_ref(t_sym_a, _) = a_ik:
                                var a_thits: List[DeclId]
                                try:
                                    a_thits = dm.lookup_in_scope_with_wildcards(
                                        diag,
                                        e0.scope,
                                        t_sym_a,
                                        span,
                                    )
                                except:
                                    a_thits = dm.arenas.scopes.lookup_local(
                                        e0.scope, t_sym_a
                                    )
                                var a_fn_hits = List[DeclId]()
                                var a_fn_seen = Set[DeclId]()
                                var a_all_fn = len(a_thits) > 0
                                for thi in range(len(a_thits)):
                                    var td_i = _collect_fn_overload_siblings(
                                        dm,
                                        diag,
                                        solver,
                                        a_thits[thi],
                                        span,
                                        a_fn_hits,
                                        a_fn_seen,
                                    )
                                    if (
                                        dm.arenas.decls.is_valid_id(td_i)
                                        and dm.arenas.decls.get_entry(td_i).kind
                                        != DeclKind.fn_decl
                                    ):
                                        a_all_fn = False
                                if len(a_fn_hits) > 0 and a_all_fn:
                                    return Optional[AnyValuePayload](
                                        (
                                            _wrap_overloads_as_uvalue(
                                                solver,
                                                cursor.scope,
                                                expr,
                                                CallSyntax.direct_call,
                                                t_sym_a,
                                                TypeId.INVALID,
                                                TypeId.INVALID,
                                                a_fn_hits,
                                            )
                                        )
                                    )
        var is_param_alias = not dm.arenas.decls.get_param_specs(
            d0
        ).is_empty() or (
            dm.arenas.decls.has_signature(d0)
            and not dm.arenas.decls.get_signature(d0).param_decls.is_empty()
        )
        if (
            not is_param_alias
            and e0.source_kind == DeclOriginSource.mojo_source
            and dm.is_std_package_decl(d0)
        ):
            if case .some(std_oid0) = _named_origin_const_impl(
                dm.arenas, e0.name_sym
            ):
                var om_std0 = dm.arenas.origins.mutability_of(std_oid0)
                var orig_t0 = dm.arenas.types.intern(
                    TypeKind.origin_type(om_std0)
                )
                _record_expr(cursor, solver, expr, orig_t0)
                var cvi_std0 = solver.m4.push_cvalue(
                    CValue(
                        orig_t0,
                        OriginId.INVALID,
                        ValueCategory.pvalue,
                        True,
                        Optional[PValue](PValue.origin_val(std_oid0)),
                    )
                )
                return Optional[AnyValuePayload](
                    AnyValuePayload.cvalue_idx(cvi_std0)
                )
        var alias_pv_opt = body_d0.comptime_value
        var is_mojoc_gen_alias = (
            e0.source_kind == DeclOriginSource.mojoc_bytecode
            and dm.arenas.decls.has_signature(d0)
            and _is_generator_type(
                dm.arenas.types,
                dm.arenas.decls.get_signature(d0).type_id,
            )
        )
        if is_param_alias or is_mojoc_gen_alias:
            var gdt = dm.arenas.decls.get_signature(
                d0
            ).type_id if dm.arenas.decls.has_signature(d0) else TypeId.INVALID
            if not gdt.is_valid() or (
                not _is_meta_type_val(dm, gdt)
                and not _is_generator_type(dm.arenas.types, gdt)
            ):
                gdt = dm.arenas.types.make_meta_type(
                    gdt if gdt.is_valid() else dm.arenas.types.type_type()
                )
            _record_expr(cursor, solver, expr, gdt)
            var cvi = solver.m4.push_cvalue(
                CValue(
                    gdt,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](PValue.generator_val(d0, SliceSpan.EMPTY)),
                )
            )
            return Optional[AnyValuePayload](AnyValuePayload.cvalue_idx(cvi))
        if case .some(fdid_a) = cursor.failed_alias_decls.find(d0):
            if fdid_a.is_valid():
                _record_expr(
                    cursor,
                    solver,
                    expr,
                    dm.arenas.types.make_error_type(fdid_a),
                )
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
                return Optional[AnyValuePayload](
                    AnyValuePayload.error_val(fdid_a)
                )

        if (
            not alias_pv_opt
            and body_d0.init_expr.is_valid()
            and not dm.active_decls.contains(d0)
        ):
            if case .some(err_av) = _synth_decl_ref_alias_eval_init(
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                expr,
                d0,
                body_d0.init_expr,
                alias_pv_opt,
            ):
                return Optional[AnyValuePayload](err_av)
        if case .some(cv_raw) = alias_pv_opt:
            if case .some(pv_av) = _synth_decl_ref_alias_from_pvalue(
                cursor,
                solver,
                dm,
                diag,
                expr,
                d0,
                body_d0.init_expr,
                cv_raw,
                span,
            ):
                return Optional[AnyValuePayload](pv_av)
    if e0.source_kind == DeclOriginSource.mojo_source and (
        not dm.arenas.decls.has_body(d0)
        or dm.arenas.decls.get_body(d0).init_expr.is_valid()
    ):
        if case .some(acv0) = _synthesize_mojo_source_alias_decl(
            hooks,
            d0,
            TypeId.INVALID,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            span,
        ):
            _record_expr(cursor, solver, expr, acv0.type_id)
            var cvi0 = solver.m4.push_cvalue(acv0.copy())
            return Optional[AnyValuePayload](AnyValuePayload.cvalue_idx(cvi0))

    return None


@inline(.never)
def _synth_decl_ref_resolved_decl(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    d0: DeclId,
    span: FileSpan,
) -> AnyValuePayload:
    cursor.record_expr_ref_decl(expr, d0)
    var need_mat_d0 = not dm.arenas.decls.has_signature(d0)
    if not need_mat_d0 and dm.arenas.decls.is_valid_id(d0):
        var e0_pre = dm.arenas.decls.get_entry(d0).copy()
        if (
            e0_pre.kind == DeclKind.alias_decl
            and e0_pre.source_kind == DeclOriginSource.mojo_source
            and d0 not in dm.finalized_sig_decls
        ):
            var s0_pre = pre_align_param(
                dm.arenas.decls.get_signature(d0).type_id, dm.arenas.types
            )
            if (
                not s0_pre.is_valid()
                or s0_pre == dm.arenas.types.type_type()
                or s0_pre == dm.arenas.types.non_struct_type()
            ):
                need_mat_d0 = True
            elif Int(s0_pre.raw) < Int(dm.arenas.types.count()):
                if case .mlir_deferred_type(_) = dm.arenas.types.get(
                    s0_pre
                ).kind:
                    need_mat_d0 = True
    if need_mat_d0:
        try:
            _ = solver.materialize_decl_sig(dm, diag, d0, span)
        except:
            pass
    var e0 = dm.arenas.decls.get_entry(d0).copy()
    if e0.is_erroneous:
        return AnyValuePayload.error_val(e0.primary_diag)

    if (
        e0.kind == DeclKind.struct_decl
        or e0.kind == DeclKind.enum_decl
        or e0.kind == DeclKind.union_decl
    ):
        var st = dm.arenas.types.intern(
            TypeKind.struct_type(d0, SliceSpan.EMPTY)
        )
        var mt = dm.arenas.types.make_meta_type(st)
        _record_expr(cursor, solver, expr, mt)
        var cvi = solver.m4.push_cvalue(
            CValue(
                mt,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](PValue.type_val(st)),
            )
        )
        return AnyValuePayload.cvalue_idx(cvi)

    if e0.kind == DeclKind.trait_decl:
        var tr = dm.arenas.traits.intern_simple(d0)
        var tt = dm.arenas.types.intern(TypeKind.trait_type(tr))
        var mt = dm.arenas.types.make_meta_type(tt)
        _record_expr(cursor, solver, expr, mt)
        var cvi = solver.m4.push_cvalue(
            CValue(
                mt,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](PValue.type_val(tt)),
            )
        )
        return AnyValuePayload.cvalue_idx(cvi)

    if e0.kind == DeclKind.import_decl and dm.arenas.decls.has_signature(d0):
        var imp_ft = pre_align_param(
            dm.arenas.decls.get_signature(d0).type_id, dm.arenas.types
        )
        if imp_ft.is_valid() and Int(imp_ft.raw) < Int(dm.arenas.types.count()):
            if case .module_type(imp_mid) = dm.arenas.types.get(imp_ft).kind:
                var imp_mt = dm.arenas.types.intern(
                    TypeKind.module_type(imp_mid)
                )
                _record_expr(cursor, solver, expr, imp_mt)
                var cvi = solver.m4.push_cvalue(
                    CValue(
                        imp_mt,
                        OriginId.INVALID,
                        ValueCategory.pvalue,
                        True,
                        Optional[PValue](
                            PValue.generator_val(d0, SliceSpan.EMPTY)
                        ),
                    )
                )
                return AnyValuePayload.cvalue_idx(cvi)

    if (
        e0.kind == DeclKind.module_decl
        or e0.kind == DeclKind.file_module_decl
        or e0.kind == DeclKind.package_decl
    ):
        var mod_t = dm.arenas.types.intern(
            TypeKind.module_type(e0.owner_module)
        )
        _record_expr(cursor, solver, expr, mod_t)
        var cvi = solver.m4.push_cvalue(
            CValue(
                mod_t,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](PValue.generator_val(d0, SliceSpan.EMPTY)),
            )
        )
        return AnyValuePayload.cvalue_idx(cvi)

    if e0.kind == DeclKind.param_decl:
        return _synth_decl_ref_param(cursor, solver, dm, diag, expr, d0, span)
    if e0.kind == DeclKind.alias_decl:
        if case .some(alias_av) = _synth_decl_ref_alias(
            hooks, cursor, cf_ctx, solver, dm, diag, expr, d0, span
        ):
            return alias_av
    if case .some(rt_tid) = solver.infer_vars.decl_resolved_types.find(d0):
        _record_expr(cursor, solver, expr, rt_tid)
        var cvi = solver.m4.push_cvalue(
            CValue(
                rt_tid,
                dm.arenas.origins.intern_param_decl_ref(
                    d0, OriginMutability.mut()
                ),
                ValueCategory.lvalue,
                False,
                None,
            )
        )
        return AnyValuePayload.cvalue_idx(cvi)

    var dtid = dm.arenas.decls.get_signature(
        d0
    ).type_id if dm.arenas.decls.has_signature(d0) else TypeId.INVALID
    if not dtid.is_valid():
        dtid = get_int_type_sema(solver, dm, diag, span)
    if (
        e0.kind == DeclKind.alias_decl
        and dm.is_std_package_decl(d0)
        and is_origin_struct_type(dm, dtid)
    ):
        if case .some(om_std) = _extract_mut_from_origin_type(dm, dtid):
            var std_onm = dm.arenas.interner.resolve_ref(e0.name_sym)
            var std_oid = dm.arenas.origins.intern_untracked_origin(om_std)
            if "Static" in std_onm:
                std_oid = dm.arenas.origins.imm_static_origin() if om_std == OriginMutability.imm() else dm.arenas.origins.intern_static_origin(
                    om_std
                )
            elif "Any" in std_onm:
                std_oid = dm.arenas.origins.intern_any_origin(om_std)
            _record_expr(cursor, solver, expr, dtid)
            var cvi_o = solver.m4.push_cvalue(
                CValue(
                    dtid,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](PValue.origin_val(std_oid)),
                )
            )
            return AnyValuePayload.cvalue_idx(cvi_o)
    _record_expr(cursor, solver, expr, dtid)
    var cvi = solver.m4.push_cvalue(
        CValue(
            dtid,
            dm.arenas.origins.intern_param_decl_ref(d0, OriginMutability.mut()),
            ValueCategory.lvalue,
            False,
            None,
        )
    )
    return AnyValuePayload.cvalue_idx(cvi)


@inline(.never)
def _synth_decl_ref(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    sym: UInt32,
    span: FileSpan,
) -> AnyValuePayload:
    var su: UInt32 = sym
    if su == StringInterner.SYM_WILDCARD:
        var nt = dm.arenas.types.none_type()
        var cvi = solver.m4.push_cvalue(
            CValue(nt, OriginId.INVALID, ValueCategory.rvalue, False, None)
        )
        return AnyValuePayload.cvalue_idx(cvi)
    if (
        su == StringInterner.SYM_SELF_TYPE
        and cf_ctx.exec.self_override_type.is_valid()
        and cursor.scope == cf_ctx.exec.self_override_match_scope
    ):
        var self_mt = dm.arenas.types.make_meta_type(
            cf_ctx.exec.self_override_type
        )
        _record_expr(cursor, solver, expr, self_mt)
        var cvi = solver.m4.push_cvalue(
            CValue(
                self_mt,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](
                    PValue.type_val(cf_ctx.exec.self_override_type)
                ),
            )
        )
        return AnyValuePayload.cvalue_idx(cvi)
    if case .some(ld) = cursor.local_sym_decls.find(su):
        if case .some(pd) = solver.m4.decl_poisoned.find(ld):
            return AnyValuePayload.error_val(pd)
        if dm.arenas.decls.is_valid_id(ld):
            var le = dm.arenas.decls.get_entry(ld).copy()
            if le.is_erroneous:
                return AnyValuePayload.error_val(le.primary_diag)
        if case .some(lcv_ref) = cursor.local_cvalues.find(ld):
            var lcv = lcv_ref.copy()
            _record_expr(cursor, solver, expr, lcv.type_id)
            cursor.record_expr_ref_decl(expr, ld)
            if case .some(ld_as_pe) = solver.m4.decl_addr_space.find(ld):
                solver.m4.expr_addr_space[expr] = ld_as_pe
            var cvi = solver.m4.push_cvalue(lcv^)
            return AnyValuePayload.cvalue_idx(cvi)
    if case .some(scv_ref) = cursor.local_sym_cvalues.find(su):
        var scv = scv_ref.copy()
        _record_expr(cursor, solver, expr, scv.type_id)
        var cvi = solver.m4.push_cvalue(scv^)
        return AnyValuePayload.cvalue_idx(cvi)

    var hits: List[DeclId]
    try:
        hits = dm.lookup_in_scope_with_wildcards(diag, cursor.scope, su, span)
    except:
        hits = List[DeclId]()
    if len(hits) == 0:
        hits = dm.lookup_prelude_symbol(diag, su)

    if len(hits) == 0:
        return _synth_decl_ref_undefined(
            cursor, solver, dm, diag, expr, su, span
        )
    var fn_hits = List[DeclId]()
    var seen_fns = Set[DeclId]()
    var all_hits_are_fns = True
    for i in range(len(hits)):
        var d = _collect_fn_overload_siblings(
            dm, diag, solver, hits[i], span, fn_hits, seen_fns
        )
        if not dm.arenas.decls.is_valid_id(d):
            all_hits_are_fns = False
            continue
        if case .some(pd) = solver.m4.decl_poisoned.find(d):
            return AnyValuePayload.error_val(pd)
        var e = dm.arenas.decls.get_entry(d).copy()
        if e.is_erroneous:
            return AnyValuePayload.error_val(e.primary_diag)
        if e.kind == DeclKind.fn_decl:
            pass
        else:
            all_hits_are_fns = False
            if case .some(lcv_ref) = cursor.local_cvalues.find(d):
                var lcv = lcv_ref.copy()
                _record_expr(cursor, solver, expr, lcv.type_id)
                cursor.record_expr_ref_decl(expr, d)
                var cvi = solver.m4.push_cvalue(lcv^)
                return AnyValuePayload.cvalue_idx(cvi)

    if len(fn_hits) > 0 and all_hits_are_fns:
        cursor.record_expr_ref_decl(expr, fn_hits[0])
        return _wrap_overloads_as_uvalue(
            solver,
            cursor.scope,
            expr,
            CallSyntax.direct_call,
            su,
            TypeId.INVALID,
            TypeId.INVALID,
            fn_hits,
        )

    var d0 = _unwrap_import_decl_for_param_inf(dm, diag, solver, hits[0], span)

    return _synth_decl_ref_resolved_decl(
        hooks, cursor, cf_ctx, solver, dm, diag, expr, d0, span
    )


@inline(.never)
def _synth_tuple_lit(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    espan: SliceSpan,
    span: FileSpan,
) -> AnyValuePayload:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var ev = ast.view_expr_ids(espan)
    var elems = List[ExprId](capacity=len(ev))
    for i in range(len(ev)):
        elems.append(ev[i])
    var etids = List[TypeId](capacity=len(elems))
    for i in range(len(elems)):
        var elem_span = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(elems[i]).span
        )
        var ecv = _check_entry(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            elems[i],
            ExprDest.unguided(ExprContext.value),
        )
        if dm.arenas.types.is_error_type(ecv.type_id):
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(ecv.type_id).kind:
                ed = d
            return AnyValuePayload.error_val(ed)
        var mat_e = _materialize_cvalue(ecv, solver, dm, diag, elem_span)
        etids.append(mat_e.type_id)
    var tup_tid = _build_tuple_type_or_struct(
        etids, TypeId.INVALID, solver, dm, diag, span
    )
    _record_expr(cursor, solver, expr, tup_tid)
    var cvi = solver.m4.push_cvalue(
        CValue(tup_tid, OriginId.INVALID, ValueCategory.rvalue, False, None)
    )
    return AnyValuePayload.cvalue_idx(cvi)


@inline(.never)
def _synth_if_else(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    then_e: ExprId,
    cond_e: ExprId,
    else_e: ExprId,
) -> AnyValuePayload:
    var if_cv = check_if_expr_impl(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        cond_e,
        then_e,
        else_e,
        ExprDest.unguided(ExprContext.cond_expr),
    )
    if dm.arenas.types.is_error_type(if_cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(if_cv.type_id).kind:
            ed = d
        return AnyValuePayload.error_val(ed)
    var cvi = solver.m4.push_cvalue(if_cv^)
    return AnyValuePayload.cvalue_idx(cvi)


@inline(.never)
def _synth_unary_comptime_expr(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    inner_e: ExprId,
    span: FileSpan,
) -> AnyValuePayload:
    var prev_opq_ce = cf_ctx.exec.next_opaque_fallback_id
    var ct_tok = solver.eval_ctx.begin_speculative_diags()
    var er = eval_comptime_ast_expr(
        cursor.file_id,
        cursor.ast_idx,
        inner_e,
        cursor.scope,
        dm,
        diag,
        solver.eval_ctx,
        cf_ctx,
        require_comptime=True,
    )
    solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
    solver.eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
    if (
        er.kind != EvalOutcomeKind.error_poisoned
        and cf_ctx.exec.next_opaque_fallback_id == prev_opq_ce
    ):
        var res_t = _pvalue_type_id(er.value, solver, dm, diag, span)
        var res_tc = pre_align_param(res_t, dm.arenas.types)
        var inner_is_none_lit = False
        var inner_is_call = False
        if _has_ast(cursor, dm):
            var in_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(inner_e)
            if in_u.is_valid():
                var in_k = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(in_u).kind
                )
                if case .none_lit() = in_k:
                    inner_is_none_lit = True
                elif case .call(_, _) = in_k:
                    inner_is_call = True
        var res_is_sym_struct = False
        if (
            inner_is_call
            and res_tc.is_valid()
            and Int(res_tc.raw) < Int(dm.arenas.types.count())
        ):
            if case .struct_type(_, res_psp) = dm.arenas.types.get(res_tc).kind:
                if not res_psp.is_empty():
                    if is_symbolic_or_deferred_type(dm, res_tc):
                        res_is_sym_struct = True
                    else:
                        var rpv_c = dm.arenas.types.param_slice_view(res_psp)
                        var rpi_c = 0
                        while rpi_c < len(rpv_c) and not res_is_sym_struct:
                            var rpt_c = extract_type_from_pe(dm, rpv_c[rpi_c])
                            if rpt_c.is_valid():
                                var rpt_k = pre_align_param(
                                    rpt_c, dm.arenas.types
                                )
                                if rpt_k.is_valid() and Int(rpt_k.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    var rpt_tk = dm.arenas.types.get(rpt_k).kind
                                    if case .fn_type(_, _, _, _) = (rpt_tk):
                                        res_is_sym_struct = True
                                    elif case .generator_type(_, _, _) = rpt_tk:
                                        res_is_sym_struct = True
                            rpi_c += 1
        var res_t_usable = (
            res_tc.is_valid()
            and not dm.arenas.types.is_error_type(res_tc)
            and res_tc != dm.arenas.types.type_type()
            and res_tc != dm.arenas.types.non_struct_type()
            and (inner_is_none_lit or res_tc != dm.arenas.types.none_type())
            and not res_is_sym_struct
        )
        if res_t_usable:
            _record_expr(cursor, solver, expr, res_t)
            var cvi = solver.m4.push_cvalue(
                CValue(
                    res_t,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](er.value),
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)
    var prev_ct_u = cursor.in_comptime_context
    var prev_rt_u = cursor.has_runtime_builder
    cursor.in_comptime_context = True
    cursor.has_runtime_builder = False
    var icv_ct = _check_entry(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        inner_e,
        ExprDest.unguided(ExprContext.value),
    )
    cursor.in_comptime_context = prev_ct_u
    cursor.has_runtime_builder = prev_rt_u
    if (
        not dm.arenas.types.is_error_type(icv_ct.type_id)
        and not icv_ct.pval
        and er.kind != EvalOutcomeKind.error_poisoned
    ):
        icv_ct.pval = Optional[PValue](er.value)
    if dm.arenas.types.is_error_type(icv_ct.type_id):
        var ed_ct = DiagId.INVALID
        if case .error_type(d_ct) = dm.arenas.types.get(icv_ct.type_id).kind:
            ed_ct = d_ct
        return AnyValuePayload.error_val(ed_ct)
    var ct_res_cv = CValue(
        icv_ct.type_id,
        icv_ct.origin,
        ValueCategory.pvalue,
        True,
        icv_ct.pval,
    )
    _record_expr(cursor, solver, expr, ct_res_cv.type_id)
    var cvi_ct = solver.m4.push_cvalue(ct_res_cv^)
    return AnyValuePayload.cvalue_idx(cvi_ct)


@inline(.never)
def _synth_unary_lit_and_await(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    uop: AstUnaryOp,
    inner_e: ExprId,
    icv: CValue,
    span: FileSpan,
) -> Tuple[TypeId, TypeId]:
    var lit_unary_tid = TypeId.INVALID
    if _has_ast(cursor, dm) and inner_e.is_valid():
        var in_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(inner_e)
        if in_u.is_valid():
            match dm.files.asts[Int(cursor.ast_idx)].get_expr(in_u).kind:
                case .int_lit(ival_u, _, _):
                    if (
                        uop == AstUnaryOp.neg
                        or uop == AstUnaryOp.pos
                        or uop == AstUnaryOp.invert
                    ):
                        var pop_it_u = dm.arenas.types.intern(
                            TypeKind.pop_int_literal_type()
                        )
                        var eff_iv = -Int64(
                            ival_u
                        ) if uop == AstUnaryOp.neg else (
                            ~Int64(ival_u) if uop
                            == AstUnaryOp.invert else Int64(ival_u)
                        )
                        lit_unary_tid = pop_it_u
                        var il_d_u = lookup_std_or_prelude_struct(
                            "IntLiteral", solver, dm, diag, span
                        )
                        if dm.arenas.decls.is_valid_id(il_d_u):
                            var pa_u = dm.arenas.param_exprs.make_int(
                                eff_iv, pop_it_u
                            )
                            var ps_u: List[ParamExprId] = [pa_u]
                            lit_unary_tid = dm.arenas.types.intern(
                                TypeKind.struct_type(
                                    il_d_u,
                                    dm.arenas.types.intern_param_slice(
                                        ImmSpan(ps_u)
                                    ),
                                )
                            )
                case .float_lit(ftxt_u):
                    if uop == AstUnaryOp.neg or uop == AstUnaryOp.pos:
                        var pop_ft_u = dm.arenas.types.intern(
                            TypeKind.pop_float_literal_type()
                        )
                        var fbits_u: UInt64 = 0
                        if ftxt_u != 0:
                            try:
                                var fv_u = Float64(
                                    String(
                                        dm.arenas.interner.resolve_ref(ftxt_u)
                                    )
                                )
                                if uop == AstUnaryOp.neg:
                                    fv_u = -fv_u
                                fbits_u = bitcast[DType.uint64](fv_u)
                            except:
                                fbits_u = 0
                        lit_unary_tid = pop_ft_u
                        var fl_d_u = lookup_std_or_prelude_struct(
                            "FloatLiteral", solver, dm, diag, span
                        )
                        if dm.arenas.decls.is_valid_id(fl_d_u):
                            var fp_u = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.float_val(fbits_u, pop_ft_u)
                                )
                            )
                            var fps_u: List[ParamExprId] = [fp_u]
                            lit_unary_tid = dm.arenas.types.intern(
                                TypeKind.struct_type(
                                    fl_d_u,
                                    dm.arenas.types.intern_param_slice(
                                        ImmSpan(fps_u)
                                    ),
                                )
                            )
                case _:
                    pass
    if (
        not lit_unary_tid.is_valid()
        and (
            uop == AstUnaryOp.neg
            or uop == AstUnaryOp.pos
            or uop == AstUnaryOp.invert
        )
        and is_nonmaterializable_literal_type(dm, icv.type_id)
    ):
        var ic_lit_c = pre_align_param(icv.type_id, dm.arenas.types)
        var is_fl_lit = False
        if ic_lit_c.is_valid() and Int(ic_lit_c.raw) < Int(
            dm.arenas.types.count()
        ):
            match dm.arenas.types.get(ic_lit_c).kind:
                case .pop_float_literal_type():
                    is_fl_lit = True
                case .struct_type(fl_sd_r, _):
                    var fl_sd = unwrap_import_decl_fast(dm, fl_sd_r)
                    if dm.arenas.std_symbols.is_kind(
                        fl_sd, StdSymbolKind.float_literal
                    ):
                        is_fl_lit = True
                case _:
                    pass
        if not (is_fl_lit and uop == AstUnaryOp.invert):
            lit_unary_tid = icv.type_id
    var out_t = get_bool_type_sema(
        solver, dm, diag, span
    ) if uop == AstUnaryOp.bool_not else (
        lit_unary_tid if lit_unary_tid.is_valid() else icv.type_id
    )
    if uop == AstUnaryOp.await_expr:
        var aw_c = pre_align_param(
            resolve_type_projection_sema(icv.type_id, solver, dm, diag, span),
            dm.arenas.types,
        )
        if aw_c.is_valid() and Int(aw_c.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(aw_sd_raw, aw_pspan) = (
                dm.arenas.types.get(aw_c).kind
            ):
                var aw_sd = unwrap_import_decl_fast(dm, aw_sd_raw)
                var aw_k = dm.arenas.std_symbols.kind_of_decl(aw_sd)
                if (
                    aw_k == StdSymbolKind.coroutine
                    or aw_k == StdSymbolKind.raising_coroutine
                ):
                    var aw_pv = dm.arenas.types.param_slice_view(aw_pspan)
                    if len(aw_pv) > 0:
                        var aw_inner = extract_type_from_pe(dm, aw_pv[0])
                        if aw_inner.is_valid():
                            out_t = resolve_type_projection_sema(
                                aw_inner, solver, dm, diag, span
                            )

    return (lit_unary_tid, out_t)


@inline(.never)
def _synth_unary_dunder_op(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    uop: AstUnaryOp,
    inner_e: ExprId,
    icv: CValue,
    u_mname: String,
    lit_unary_tid: TypeId,
    mut out_t: TypeId,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    var icv_norm = icv.copy()
    icv_norm.type_id = resolve_type_projection_sema(
        icv.type_id, solver, dm, diag, span
    )
    var icv_mat = _materialize_cvalue(icv_norm, solver, dm, diag, span)
    icv_mat.type_id = resolve_type_projection_sema(
        icv_mat.type_id, solver, dm, diag, span
    )
    var is_bool_ok = False
    if uop == AstUnaryOp.bool_not:
        var ic_c = pre_align_param(icv_mat.type_id, dm.arenas.types)
        if ic_c.is_valid() and Int(ic_c.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(ic_c).kind:
                case .mlir_int_type(bits, _):
                    if bits == 1:
                        is_bool_ok = True
                case .struct_type(bsd_r, _):
                    var bsd = unwrap_import_decl_fast(dm, bsd_r)
                    if dm.arenas.std_symbols.is_kind(
                        bsd, StdSymbolKind.bool_type
                    ):
                        is_bool_ok = True
                case _:
                    pass
    if not is_bool_ok and _is_concrete_op_target(icv_mat.type_id, dm):
        if uop == AstUnaryOp.invert and _simd_fails_bitwise_dtype_constraint(
            dm, diag, icv_mat.type_id, allow_bool=True
        ):
            var did_inv = diag.emit(
                "unsatisfied-where",
                span,
                String(
                    (
                        "bitwise '~' requires an integral or bool"
                        " SIMD dtype, got '"
                    ),
                    _diag_type_name(dm, icv_mat.type_id),
                    "'",
                ),
            )
            if cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
            return Optional[AnyValuePayload](AnyValuePayload.error_val(did_inv))
        var usym = dm.arenas.interner.intern(u_mname)
        var u_cands = _lookup_type_methods_in_scope(
            icv_mat.type_id,
            usym,
            cursor.scope,
            solver,
            dm,
            diag,
            span,
        )
        if len(u_cands) == 0:
            var did_u = diag.emit(
                "undefined-member",
                span,
                String(
                    "'",
                    _diag_type_name(dm, icv_mat.type_id),
                    "' does not implement the '",
                    u_mname,
                    "' method",
                ),
            )
            if cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
            return Optional[AnyValuePayload](AnyValuePayload.error_val(did_u))
        var u_os = OverloadSet(
            cursor.scope,
            expr,
            CallSyntax.method_call,
            usym,
            icv_mat.type_id,
            TypeId.INVALID,
            solver.m4.push_decls(ImmSpan(u_cands)),
            False,
            DiagId.INVALID,
        )
        var empty_u = List[CallOperand]()
        var u_res_ok = False
        var u_resolver = OverloadResolver()
        var _sp_tmp_ud = diag.begin_spec_scope()
        var u_res = u_resolver.resolve_call(
            u_os,
            ImmSpan(empty_u),
            ImmSpan(empty_u),
            solver,
            dm,
            diag,
            span,
            is_speculative=True,
            rec_cv=Optional[CValue](icv_mat.copy()),
        )
        diag.end_spec_scope_rollback(_sp_tmp_ud)
        if u_res.success:
            u_res_ok = True
            if u_res.selected_decl.is_valid():
                cursor.record_call_info(
                    expr,
                    build_resolved_call_info(
                        u_res.selected_decl,
                        TypeId.INVALID,
                        inner_e,
                        List[ExprId](),
                        u_res.value,
                        dm,
                    ),
                )
            if (
                uop != AstUnaryOp.bool_not
                and not lit_unary_tid.is_valid()
                and u_res.value.type_id.is_valid()
            ):
                out_t = resolve_type_projection_sema(
                    subst_mojoc_base_type_params(
                        u_res.value.type_id, icv_mat.type_id, dm
                    ),
                    solver,
                    dm,
                    diag,
                    span,
                )
        if not u_res_ok:
            var did_u2 = diag.emit(
                "no-matching-overload",
                span,
                String(
                    "invalid call to '",
                    u_mname,
                    "' on '",
                    _diag_type_name(dm, icv_mat.type_id),
                    "'",
                ),
            )
            if cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
            return Optional[AnyValuePayload](AnyValuePayload.error_val(did_u2))

    return None


@inline(.never)
def _synth_unary_op(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    uop: AstUnaryOp,
    inner_e: ExprId,
    span: FileSpan,
) -> AnyValuePayload:
    if uop == AstUnaryOp.comptime_expr:
        return _synth_unary_comptime_expr(
            hooks, cursor, cf_ctx, solver, dm, diag, expr, inner_e, span
        )
    var icv = _check_entry(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        inner_e,
        ExprDest.unguided(ExprContext.value),
    )
    if dm.arenas.types.is_error_type(icv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(icv.type_id).kind:
            ed = d
        return AnyValuePayload.error_val(ed)
    var u_mname = String("")
    if uop == AstUnaryOp.neg:
        u_mname = "__neg__"
    elif uop == AstUnaryOp.pos:
        u_mname = "__pos__"
    elif uop == AstUnaryOp.invert:
        u_mname = "__invert__"
    elif uop == AstUnaryOp.bool_not:
        u_mname = "__bool__"
    var lit_and_out = _synth_unary_lit_and_await(
        cursor, solver, dm, diag, uop, inner_e, icv, span
    )
    var lit_unary_tid = lit_and_out[0]
    var out_t = lit_and_out[1]
    if u_mname != "":
        if case .some(err_av) = _synth_unary_dunder_op(
            cursor,
            solver,
            dm,
            diag,
            expr,
            uop,
            inner_e,
            icv,
            u_mname,
            lit_unary_tid,
            out_t,
            span,
        ):
            return err_av
    _record_expr(cursor, solver, expr, out_t)
    var cvi = solver.m4.push_cvalue(
        CValue(out_t, OriginId.INVALID, ValueCategory.rvalue, False, None)
    )
    return AnyValuePayload.cvalue_idx(cvi)


@inline(.never)
def _synth_chained_cmp(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    ops_span: SliceSpan,
    cmp_ops_span: SliceSpan,
    span: FileSpan,
) -> AnyValuePayload:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var ov = ast.view_expr_ids(ops_span)
    var ops_list = List[ExprId](capacity=len(ov))
    for i in range(len(ov)):
        ops_list.append(ov[i])
    var cv_ops = ast.view_cmp_ops(cmp_ops_span)
    var cmp_list = List[AstChainedCmpOp](capacity=len(cv_ops))
    for i in range(len(cv_ops)):
        cmp_list.append(cv_ops[i])
    var ocvs = List[CValue](capacity=len(ops_list))
    for i in range(len(ops_list)):
        var ocv = _check_entry(
            hooks,
            cursor,
            cf_ctx,
            solver,
            dm,
            diag,
            ops_list[i],
            ExprDest.unguided(ExprContext.operator_operand_value),
        )
        if dm.arenas.types.is_error_type(ocv.type_id):
            var ed = DiagId.INVALID
            if case .error_type(d) = dm.arenas.types.get(ocv.type_id).kind:
                ed = d
            return AnyValuePayload.error_val(ed)
        ocvs.append(ocv^)
    var n_pairs = min(len(cmp_list), len(ocvs) - 1) if len(ocvs) >= 2 else 0
    for pi in range(n_pairs):
        var cop = cmp_list[pi].op
        if (
            cop == AstBinaryOp.cmp_lt
            or cop == AstBinaryOp.cmp_le
            or cop == AstBinaryOp.cmp_gt
            or cop == AstBinaryOp.cmp_ge
            or cop == AstBinaryOp.cmp_eq
            or cop == AstBinaryOp.cmp_ne
        ):
            var p_span = (
                cmp_list[pi]
                .op_span if cmp_list[pi]
                .op_span.file.is_valid() else span
            )
            var chk_p = _try_resolve_or_diagnose_cmp_pair(
                cop,
                ocvs[pi],
                ocvs[pi + 1],
                ops_list[pi],
                ops_list[pi + 1],
                expr,
                cursor,
                solver,
                dm,
                diag,
                p_span,
            )
            if not chk_p[0]:
                if cursor.file_id.is_valid():
                    cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
                return AnyValuePayload.error_val(chk_p[2])
    var bool_t = get_bool_type_sema(solver, dm, diag, span)
    _record_expr(cursor, solver, expr, bool_t)
    var cvi = solver.m4.push_cvalue(
        CValue(bool_t, OriginId.INVALID, ValueCategory.rvalue, False, None)
    )
    return AnyValuePayload.cvalue_idx(cvi)


@inline(.never)
def _synth_type_or_comp_expr(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> AnyValuePayload:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var node = ast.get_expr(expr)
    match node.kind:
        case .fn_type(sig_idx):
            var fn_t = _eval_fn_type_ast(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                sig_idx,
                cursor.scope,
            )
            var mt = dm.arenas.types.make_meta_type(fn_t)
            _record_expr(cursor, solver, expr, mt)
            var cvi = solver.m4.push_cvalue(
                CValue(
                    mt,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](PValue.type_val(fn_t)),
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)

        case .generator_type(_, _):
            var tt = dm.arenas.types.type_type()
            var mt = dm.arenas.types.make_meta_type(tt)
            _record_expr(cursor, solver, expr, mt)
            var cvi = solver.m4.push_cvalue(
                CValue(
                    mt,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](PValue.type_val(tt)),
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)

        case .list_comp(elem_e, _) | .set_comp(elem_e, _):
            var ecv = _check_entry(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                elem_e,
                ExprDest.unguided(ExprContext.collection_literal),
            )
            var lname = String("List") if (
                node.kind == ExprKind.list_comp(elem_e, SliceSpan.EMPTY)
            ) else String("Set")
            var ct_t = _build_array_or_list_type(
                lname, ecv.type_id, 0, False, solver, dm, diag, span
            )
            if not ct_t.is_valid():
                ct_t = ecv.type_id
            _record_expr(cursor, solver, expr, ct_t)
            var cvi = solver.m4.push_cvalue(
                CValue(
                    ct_t, OriginId.INVALID, ValueCategory.rvalue, False, None
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)

        case .dict_comp(k_e, v_e, _):
            var kcv = _check_entry(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                k_e,
                ExprDest.unguided(ExprContext.collection_literal),
            )
            var vcv = _check_entry(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                v_e,
                ExprDest.unguided(ExprContext.collection_literal),
            )
            var dt = _build_dict_type(
                kcv.type_id, vcv.type_id, solver, dm, diag, span
            )
            if not dt.is_valid():
                dt = kcv.type_id
            _record_expr(cursor, solver, expr, dt)
            var cvi = solver.m4.push_cvalue(
                CValue(dt, OriginId.INVALID, ValueCategory.rvalue, False, None)
            )
            return AnyValuePayload.cvalue_idx(cvi)

        case _:
            return AnyValuePayload.error_val(DiagId.INVALID)


@inline(.never)
def _synth_simple_lit_or_uvalue(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> AnyValuePayload:
    var node = dm.files.asts[Int(cursor.ast_idx)].get_expr(expr)
    match node.kind:
        case (
            .int_lit(_, _, _)
            | .float_lit(_)
            | .bool_lit(_)
            | .none_lit()
            | .string_lit(_, _)
            | .tstring_lit(_, _)
        ):
            return _synth_literal_expr(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, span
            )
        case .self_type_lit():
            return _synth_self_type_lit(cursor, cf_ctx, solver, dm, diag, expr)
        case .discard_lit():
            var cvi = solver.m4.push_cvalue(
                CValue(
                    dm.arenas.types.none_type(),
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    False,
                    None,
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)
        case .ellipsis_lit():
            var cvi = solver.m4.push_cvalue(
                CValue(
                    dm.arenas.types.none_type(),
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](PValue.ellipsis_val()),
                )
            )
            return AnyValuePayload.cvalue_idx(cvi)
        case .inferred_attr_ref(_, _):
            return AnyValuePayload.uvalue(UValue.inferred_base_attr_ref(expr))
        case .list_lit(_):
            return AnyValuePayload.uvalue(
                UValue.initializer_lit(
                    InitializerSyntax.list_lit, SliceSpan.EMPTY
                )
            )
        case .dict_lit(_):
            return AnyValuePayload.uvalue(
                UValue.initializer_lit(
                    InitializerSyntax.dict_lit, SliceSpan.EMPTY
                )
            )
        case .set_init_lit(_):
            return AnyValuePayload.uvalue(
                UValue.initializer_lit(
                    InitializerSyntax.set_init_lit, SliceSpan.EMPTY
                )
            )
        case .slice_lit(_, _, _):
            return AnyValuePayload.uvalue(
                UValue.initializer_lit(
                    InitializerSyntax.slice_lit, SliceSpan.EMPTY
                )
            )
        case _:
            return AnyValuePayload.error_val(DiagId.INVALID)


@inline(.never)
def _synth_access_or_call(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> AnyValuePayload:
    var node = dm.files.asts[Int(cursor.ast_idx)].get_expr(expr)
    match node.kind:
        case .decl_ref(sym, _):
            return _synth_decl_ref(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, sym, span
            )
        case .attr_ref(base_e, msym, _):
            return _synthesize_attr_ref(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, base_e, msym
            )
        case .call(callee_e, args_span):
            return _synthesize_call_expr(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                expr,
                callee_e,
                args_span,
            )
        case .subscript(base_e, args_span):
            return _synthesize_subscript_expr(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, base_e, args_span
            )
        case _:
            return AnyValuePayload.error_val(DiagId.INVALID)


@inline(.never)
def _synth_op_or_special(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> AnyValuePayload:
    var node = dm.files.asts[Int(cursor.ast_idx)].get_expr(expr)
    match node.kind:
        case .tuple_lit(espan):
            return _synth_tuple_lit(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, espan, span
            )
        case .if_else(then_e, cond_e, else_e):
            return _synth_if_else(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                expr,
                then_e,
                cond_e,
                else_e,
            )
        case .binary_op(bop, lhs_e, rhs_e):
            return _synthesize_binary_op(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, bop, lhs_e, rhs_e
            )
        case .unary_op(uop, inner_e):
            return _synth_unary_op(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                expr,
                uop,
                inner_e,
                span,
            )
        case .chained_cmp(ops_span, cmp_ops_span):
            return _synth_chained_cmp(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                expr,
                ops_span,
                cmp_ops_span,
                span,
            )
        case .lambda_expr(sig_idx, body_e):
            return _build_provisional_lambda_uvalue(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, sig_idx, body_e
            )
        case .magic_call(mk, args_span):
            return _synthesize_magic_call(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, mk, args_span
            )
        case _:
            return _synth_type_or_comp_expr(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, span
            )


def _synthesize_impl(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
) -> AnyValuePayload:
    """Bottom-up expression synthesis (`05` §2.1): returns `UValue`, `CValue`, or `error_val`.
    """
    if cursor.cancelled:
        return AnyValuePayload.error_val(DiagId.INVALID)
    if (cursor.expr_poll_counter & 63) == 0 and cursor.cancel.is_cancelled():
        cursor.cancelled = True
        return AnyValuePayload.error_val(DiagId.INVALID)
    cursor.expr_poll_counter += 1
    if not expr.is_valid() or not _has_ast(cursor, dm):
        return AnyValuePayload.error_val(DiagId.INVALID)
    if case .some(syn_tid) = cursor.synthetic_base_override.find(
        _p3_key(cursor.file_id, expr)
    ):
        return _synth_synthetic_base_override(
            hooks, cursor, cf_ctx, solver, dm, diag, expr, syn_tid
        )
    var node = dm.files.asts[Int(cursor.ast_idx)].get_expr(expr)
    var span = node.span
    match node.kind:
        case .error_expr(d):
            return AnyValuePayload.error_val(d)
        case .paren(inner):
            var inner_av = _synthesize_entry(
                hooks, cursor, cf_ctx, solver, dm, diag, inner
            )
            if case .uvalue(uv) = inner_av:
                if case .inferred_base_attr_ref(_) = uv:
                    return AnyValuePayload.uvalue(
                        UValue.inferred_base_attr_ref(expr)
                    )
            return inner_av
        case (
            .int_lit(_, _, _)
            | .float_lit(_)
            | .bool_lit(_)
            | .none_lit()
            | .string_lit(_, _)
            | .tstring_lit(_, _)
            | .self_type_lit()
            | .discard_lit()
            | .ellipsis_lit()
            | .inferred_attr_ref(_, _)
            | .list_lit(_)
            | .dict_lit(_)
            | .set_init_lit(_)
            | .slice_lit(_, _, _)
        ):
            return _synth_simple_lit_or_uvalue(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, span
            )
        case .decl_ref(_, _) | .attr_ref(_, _, _) | .call(_, _) | .subscript(
            _, _
        ):
            return _synth_access_or_call(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, span
            )
        case _:
            return _synth_op_or_special(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, span
            )


def _check_entry(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    dest: ExprDest,
) -> CValue:
    if cursor.expr_depth >= MAX_INFER_EXPR_DEPTH:
        var sp = (
            dm.files.asts[Int(cursor.ast_idx)]
            .get_expr(expr)
            .span if expr.is_valid()
            and _has_ast(cursor, dm) else FileSpan.INVALID
        )
        var d = diag.emit(
            "E-INFER-NESTING-LIMIT",
            sp,
            "maximum expression nesting depth exceeded during type inference",
        )
        var et = dm.arenas.types.make_error_type(d)
        var err_cv = CValue(
            et, OriginId.INVALID, ValueCategory.rvalue, False, None
        )
        cursor.record_expr_cvalue(expr, err_cv)
        return err_cv^
    cursor.expr_depth += 1
    var cv = _check_impl(hooks, cursor, cf_ctx, solver, dm, diag, expr, dest)
    cursor.expr_depth -= 1
    var should_record_cv = True
    if (
        dm.arenas.types.is_error_type(cv.type_id)
        and cursor.file_id.is_valid()
        and expr.is_valid()
    ):
        if case .some(prev_cv) = cursor.typed_info.expr_cvalues.find(
            _p3_key(cursor.file_id, expr)
        ):
            if prev_cv.type_id.is_valid() and not dm.arenas.types.is_error_type(
                prev_cv.type_id
            ):
                should_record_cv = False
    if should_record_cv:
        cursor.record_expr_cvalue(expr, cv)
    return cv^


def _check_impl(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    dest: ExprDest,
) -> CValue:
    """Top-down/bottom-up bidirectional `check(ctx, expr, dest) -> CValue` (`05` §2.1).
    """
    if not expr.is_valid() or not _has_ast(cursor, dm):
        return CValue(
            TypeId.INVALID, OriginId.INVALID, ValueCategory.rvalue, False, None
        )

    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var u = ast.unwrap_parens(expr)
    if u.is_valid():
        var expected = dest.get_expected_type_if_specified()
        match ast.get_expr(u).kind:
            case .if_else(then_e, cond_e, else_e):
                return check_if_expr_impl(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    expr,
                    cond_e,
                    then_e,
                    else_e,
                    dest,
                )

            case .tuple_lit(espan):
                if expected.is_valid():
                    if case .some(exp_elems) = is_tuple_struct_type(
                        dm, expected
                    ):
                        var ev = ast.view_expr_ids(espan)
                        var elems = List[ExprId](capacity=len(ev))
                        for i in range(len(ev)):
                            elems.append(ev[i])
                        if len(elems) == len(exp_elems):
                            var res_types = List[TypeId](capacity=len(elems))
                            for i in range(len(elems)):
                                var edest = ExprDest.for_type(
                                    dest.context,
                                    exp_elems[i],
                                    dm.arenas.types.is_error_type(exp_elems[i]),
                                )
                                var sub_cv = _check_entry(
                                    hooks,
                                    cursor,
                                    cf_ctx,
                                    solver,
                                    dm,
                                    diag,
                                    elems[i],
                                    edest,
                                )
                                if dm.arenas.types.is_error_type(
                                    sub_cv.type_id
                                ):
                                    var ed = DiagId.INVALID
                                    if case .error_type(
                                        d
                                    ) = dm.arenas.types.get(
                                        sub_cv.type_id
                                    ).kind:
                                        ed = d
                                    return _poison_expr(
                                        cursor, solver, dm, expr, dest, ed
                                    )
                                res_types.append(sub_cv.type_id)
                            var tup_tid = _build_tuple_type_or_struct(
                                res_types,
                                expected,
                                solver,
                                dm,
                                diag,
                                _expr_span(cursor, dm, expr),
                            )
                            _record_expr(cursor, solver, expr, tup_tid)
                            return CValue(
                                tup_tid,
                                OriginId.INVALID,
                                ValueCategory.rvalue,
                                False,
                                None,
                            )

            case .lambda_expr(sig_idx, body_e):
                var lav = _build_provisional_lambda_uvalue(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    expr,
                    sig_idx,
                    body_e,
                )
                return _coerce_to_dest_entry(
                    hooks, cursor, cf_ctx, solver, dm, diag, lav, expr, dest
                )

            case _:
                pass

    var av = _synthesize_entry(hooks, cursor, cf_ctx, solver, dm, diag, expr)
    return _coerce_to_dest_entry(
        hooks, cursor, cf_ctx, solver, dm, diag, av, expr, dest
    )


@inline(.never)
def _coerce_uvalue_single_fn_non_fn_expected(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    f_tid: TypeId,
    exp_rc: TypeId,
    exp_is_meta_or_trait: Bool,
    expr: ExprId,
    dest: ExprDest,
    span: FileSpan,
) -> Optional[CValue]:
    if not exp_is_meta_or_trait and _is_concrete_non_symbolic_target(
        exp_rc, dm
    ):
        var fn_conv_ok = False
        var is_opt_or_var = False
        if case .struct_type(esd_fn, es_pspan) = dm.arenas.types.get(
            exp_rc
        ).kind:
            var es_pspan_c = es_pspan
            var esd_u = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, esd_fn, span
            )
            var es_k = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                esd_u,
                dm.arenas.decls,
                dm.arenas.interner,
            )
            if es_k == StdSymbolKind.optional or es_k == StdSymbolKind.variant:
                is_opt_or_var = True
                var inner_tids = List[TypeId]()
                var saw_sym_inner = False
                var epv = dm.arenas.types.param_slice_view(es_pspan_c)
                var ep_snap = List[ParamExprId](capacity=len(epv))
                for epi in range(len(epv)):
                    ep_snap.append(epv[epi])
                for epi in range(len(ep_snap)):
                    var epe = unwrap_upcast_downcast_pe(dm, ep_snap[epi])
                    if epe.is_valid() and Int(epe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(epe.raw)]:
                            case .value(.type_val(it0)) | .value(
                                .singleton_val(it0)
                            ) | .type_param(it0, _):
                                inner_tids.append(it0)
                            case .value(.param_list_val(_, pl_sp)):
                                var pl_els = (
                                    dm.arenas.param_exprs._snapshot_args(pl_sp)
                                )
                                for pli in range(len(pl_els)):
                                    var ple = unwrap_upcast_downcast_pe(
                                        dm,
                                        pl_els[pli],
                                    )
                                    if ple.is_valid() and Int(ple.raw) < len(
                                        dm.arenas.param_exprs.nodes
                                    ):
                                        match dm.arenas.param_exprs.nodes[
                                            Int(ple.raw)
                                        ]:
                                            case (
                                                .value(.type_val(it1))
                                                | .value(.singleton_val(it1))
                                                | .type_param(
                                                    it1,
                                                    _,
                                                )
                                            ):
                                                inner_tids.append(it1)
                                            case (
                                                .param_decl_ref(
                                                    _,
                                                    _,
                                                )
                                                | .param_index_ref(
                                                    _,
                                                    _,
                                                    _,
                                                )
                                            ):
                                                saw_sym_inner = True
                                            case _:
                                                pass
                            case (
                                .param_decl_ref(_, _)
                                | .param_index_ref(_, _, _)
                            ):
                                saw_sym_inner = True
                            case _:
                                pass
                if saw_sym_inner or len(inner_tids) == 0:
                    fn_conv_ok = True
                for iti in range(len(inner_tids)):
                    if fn_conv_ok:
                        break
                    var it_r = resolve_type_projection_sema(
                        inner_tids[iti],
                        solver,
                        dm,
                        diag,
                        span,
                    )
                    if (
                        is_symbolic_or_deferred_type(dm, it_r)
                        or solver.unify(dm, f_tid, it_r)
                        or can_zero_cost_convert_fn_types(
                            f_tid,
                            it_r,
                            solver,
                            dm,
                            diag,
                        )
                        or fn_types_structurally_compatible(
                            f_tid,
                            it_r,
                            solver,
                            dm,
                            diag,
                            span,
                            allow_conv_widen=False,
                        )
                    ):
                        fn_conv_ok = True
        if not fn_conv_ok and not is_opt_or_var:
            var tmp_f_cv = CValue(
                f_tid,
                OriginId.INVALID,
                ValueCategory.rvalue,
                True,
                None,
            )
            var _sp_tmp_imp_d = diag.begin_spec_scope()
            var imp_f = resolve_implicit_conversion(
                tmp_f_cv,
                exp_rc,
                solver,
                dm,
                diag,
                span,
                is_speculative=True,
            )
            diag.end_spec_scope_rollback(_sp_tmp_imp_d)
            if imp_f[0]:
                fn_conv_ok = True
        if not fn_conv_ok:
            var did_fn_nf = diag.emit(
                "type-mismatch",
                span,
                String(
                    "cannot implicitly convert function of type '",
                    _diag_type_name(dm, f_tid),
                    "' to '",
                    _diag_type_name(dm, exp_rc),
                    "'",
                ),
            )
            return Optional[CValue](
                _poison_expr(
                    cursor,
                    solver,
                    dm,
                    expr,
                    dest,
                    did_fn_nf,
                )
            )

    return None


@inline(.never)
def _coerce_uvalue_overload_set(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    os_idx: UInt32,
    expr: ExprId,
    dest: ExprDest,
    span: FileSpan,
) -> CValue:
    if Int(os_idx) < len(solver.m4.overload_sets):
        var os = solver.m4.overload_sets[Int(os_idx)].copy()
        var dv = os.fn_decls.view(ImmSpan(solver.m4.decl_pool))
        var fn_decls = List[DeclId](capacity=len(dv))
        for i in range(len(dv)):
            fn_decls.append(dv[i])
        var expected = dest.get_expected_type_if_specified()
        if expected.is_valid():
            for i in range(len(fn_decls)):
                var fd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, fn_decls[i], span
                )
                if not dm.arenas.decls.has_signature(fd):
                    try:
                        _ = solver.materialize_decl_sig(dm, diag, fd, span)
                    except:
                        pass
                if dm.arenas.decls.has_signature(fd):
                    var f_tid = dm.arenas.decls.get_signature(fd).type_id
                    if can_zero_cost_convert_fn_types(
                        f_tid, expected, solver, dm, diag
                    ):
                        _record_expr(cursor, solver, expr, f_tid)
                        return CValue(
                            f_tid,
                            OriginId.INVALID,
                            ValueCategory.rvalue,
                            True,
                            None,
                        )
        if len(fn_decls) == 1:
            var fd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, fn_decls[0], span
            )
            if not dm.arenas.decls.has_signature(fd):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, fd, span)
                except:
                    pass
            if dm.arenas.decls.has_signature(fd):
                var f_tid = dm.arenas.decls.get_signature(fd).type_id
                if expected.is_valid():
                    var exp_c = pre_align_param(expected, dm.arenas.types)
                    if _unpack_fn_or_generator_sig(dm.arenas.types, exp_c):
                        if not fn_types_structurally_compatible(
                            f_tid, exp_c, solver, dm, diag, span
                        ):
                            var did_fn = diag.emit(
                                "type-mismatch",
                                span,
                                String(
                                    "function of type '",
                                    _diag_type_name(dm, f_tid),
                                    (
                                        "' is not compatible with"
                                        " expected function type '"
                                    ),
                                    _diag_type_name(dm, exp_c),
                                    "'",
                                ),
                            )
                            return _poison_expr(
                                cursor,
                                solver,
                                dm,
                                expr,
                                dest,
                                did_fn,
                            )
                    else:
                        var exp_r = resolve_type_projection_sema(
                            exp_c, solver, dm, diag, span
                        )
                        var exp_is_meta_or_trait = False
                        var exp_rc = pre_align_param(exp_r, dm.arenas.types)
                        if exp_rc.is_valid() and Int(exp_rc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .some_trait(_) = (
                                dm.arenas.types.get(exp_rc).kind
                            ):
                                var fn_cv_idx = solver.m4.push_cvalue(
                                    CValue(
                                        f_tid,
                                        OriginId.INVALID,
                                        ValueCategory.rvalue,
                                        True,
                                        None,
                                    )
                                )
                                return _coerce_to_dest_entry(
                                    hooks,
                                    cursor,
                                    cf_ctx,
                                    solver,
                                    dm,
                                    diag,
                                    AnyValuePayload.cvalue_idx(fn_cv_idx),
                                    expr,
                                    dest,
                                )
                            match dm.arenas.types.get(exp_rc).kind:
                                case (
                                    .meta_type(_)
                                    | .trait_type(_)
                                    | .trait_intersection(_)
                                    | .some_trait(_)
                                    | .fn_literal(_, _)
                                    | .mlir_opaque_type(_)
                                    | .mlir_deferred_type(_)
                                    | .origin_type(_)
                                ):
                                    exp_is_meta_or_trait = True
                                case _:
                                    pass
                        if case .some(
                            var nf_cv
                        ) = _coerce_uvalue_single_fn_non_fn_expected(
                            cursor,
                            solver,
                            dm,
                            diag,
                            f_tid,
                            exp_rc,
                            exp_is_meta_or_trait,
                            expr,
                            dest,
                            span,
                        ):
                            return nf_cv^
                elif (
                    dest.context == ExprContext.bool_condition
                    and not cursor.in_uvalue_probe
                ):
                    var did_fn_b = diag.emit(
                        "undefined-member",
                        span,
                        String(
                            "'",
                            _diag_type_name(dm, f_tid),
                            "' does not implement the '__bool__' method",
                        ),
                    )
                    return _poison_expr(
                        cursor,
                        solver,
                        dm,
                        expr,
                        dest,
                        did_fn_b,
                    )
                _record_expr(cursor, solver, expr, f_tid)
                return CValue(
                    f_tid,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    True,
                    None,
                )

        var name = String(dm.arenas.interner.resolve_ref(os.base_name_sym))
        var did = diag.emit(
            "ambiguous-overload",
            span,
            String("ambiguous reference to overloaded '", name, "'"),
        )
        return _poison_expr(cursor, solver, dm, expr, dest, did)

    var did = diag.emit(
        "ambiguous-overload",
        span,
        "unresolved overload set",
    )
    return _poison_expr(cursor, solver, dm, expr, dest, did)


@inline(.never)
def _coerce_uvalue_to_dest(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    u: UValue,
    expr: ExprId,
    dest: ExprDest,
    span: FileSpan,
) -> CValue:
    match u:
        case .inferred_base_attr_ref(sub_e):
            var inf_cv = resolve_inferred_base_attr_ref_impl(
                hooks, cursor, cf_ctx, solver, dm, diag, sub_e, dest
            )
            if (
                not cursor.in_uvalue_probe
                and not cursor.in_comptime_context
                and not cursor.in_uninstantiated_generic
                and dest.context != ExprContext.param_arg
                and inf_cv.is_comptime
                and not dm.arenas.types.is_error_type(inf_cv.type_id)
                and not _is_meta_type_val(dm, inf_cv.type_id)
                and not _is_enum_or_union_unit_case_expr(
                    cursor, dm, sub_e, inf_cv.type_id
                )
            ):
                if (
                    _check_implicitly_copyable_type(
                        inf_cv.type_id, solver, dm, diag, span
                    )
                    == TriBool.no
                ):
                    var did = _emit_comptime_non_implicitly_copyable_diag(
                        inf_cv.type_id, solver, dm, diag, span
                    )
                    return _poison_expr(cursor, solver, dm, expr, dest, did)
            return inf_cv^
        case .unresolved_lambda(lam_e, info_idx):
            var exp_lam_t = dest.get_expected_type_if_specified()
            var lam_has_callable_ctx = (
                exp_lam_t.is_valid()
                and _extract_callable_sig_from_expected(
                    exp_lam_t, dm
                ).__bool__()
            )
            var fin_av = _finalize_unresolved_lambda_uvalue(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                lam_e,
                info_idx,
                exp_lam_t if lam_has_callable_ctx else TypeId.INVALID,
            )
            if case .error_val(d) = fin_av:
                return _poison_expr(cursor, solver, dm, expr, dest, d)
            return _coerce_to_dest_entry(
                hooks, cursor, cf_ctx, solver, dm, diag, fin_av, expr, dest
            )
        case .initializer_lit(syn, _):
            return resolve_initializer_uvalue_impl(
                hooks, cursor, cf_ctx, solver, dm, diag, expr, syn, dest
            )

        case .overload_set(os_idx):
            return _coerce_uvalue_overload_set(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                os_idx,
                expr,
                dest,
                span,
            )


@inline(.never)
def _coerce_cvalue_to_unresolved_decl(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cv: CValue,
    decl: DeclId,
    expr: ExprId,
    dest: ExprDest,
    span: FileSpan,
) -> CValue:
    # Check non-ImplicitlyCopyable comptime alias materialization (`t4_motoml_3_neg_mat.mojo`)
    if (
        not cursor.in_comptime_context
        and not cursor.in_uninstantiated_generic
        and _expr_is_unmaterialized_comptime_alias_ref(
            cursor, dm, diag, solver, expr, span
        )
    ):
        if (
            _check_implicitly_copyable_type(cv.type_id, solver, dm, diag, span)
            == TriBool.no
        ):
            var did = _emit_comptime_non_implicitly_copyable_diag(
                cv.type_id, solver, dm, diag, span
            )
            return _poison_expr(cursor, solver, dm, expr, dest, did)

    var out_cv = _materialize_cvalue(cv, solver, dm, diag, span)
    if not cursor.in_comptime_context:
        out_cv.is_comptime = False
    _update_decl_resolved_type(dm, solver, decl, out_cv.type_id)
    _record_expr(cursor, solver, expr, out_cv.type_id)
    return out_cv^


@inline(.never)
def _is_meta_or_gen_meta_type(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var mc = pre_align_param(tid, dm.arenas.types)
    if mc.is_valid() and Int(mc.raw) < Int(dm.arenas.types.count()):
        var mk = dm.arenas.types.get(mc).kind
        match mk:
            case .meta_type(_) | .type_type():
                return True
            case .generator_type(_, gbody, _):
                var gbc = pre_align_param(gbody, dm.arenas.types)
                if gbc.is_valid() and Int(gbc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(_) = dm.arenas.types.get(gbc).kind:
                        return True
            case _:
                pass
    return False


@inline(.never)
def _coerce_expected_direct_or_prim(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cv: CValue,
    expected: TypeId,
    expr: ExprId,
    dest: ExprDest,
    span: FileSpan,
) -> Optional[CValue]:
    if solver.unify(dm, cv.type_id, expected):
        if (
            not cursor.in_uvalue_probe
            and not cursor.in_comptime_context
            and not cursor.in_uninstantiated_generic
            and dest.context != ExprContext.param_arg
            and not _is_meta_type_val(dm, cv.type_id)
            and _expr_is_unmaterialized_comptime_alias_ref(
                cursor, dm, diag, solver, expr, span
            )
        ):
            if (
                _check_implicitly_copyable_type(
                    cv.type_id, solver, dm, diag, span
                )
                == TriBool.no
            ):
                var did = _emit_comptime_non_implicitly_copyable_diag(
                    cv.type_id, solver, dm, diag, span
                )
                return Optional[CValue](
                    _poison_expr(cursor, solver, dm, expr, dest, did)
                )
        _record_expr(cursor, solver, expr, cv.type_id)
        return Optional[CValue](cv.copy())

    if fn_types_structurally_compatible(
        cv.type_id, expected, solver, dm, diag, span
    ):
        _record_expr(cursor, solver, expr, expected)
        return Optional[CValue](
            CValue(expected, cv.origin, cv.category, cv.is_comptime, cv.pval)
        )

    # Stdlib `NoneType` <-> IR `none_type()` equivalence (`return None` in void / `-> None` fns)
    var cv_is_none_t = False
    var exp_is_none_t = False
    var cv_nc = pre_align_param(cv.type_id, dm.arenas.types)
    if cv_nc.is_valid() and Int(cv_nc.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(cv_nc).kind:
            case .none_type():
                cv_is_none_t = True
            case .struct_type(nsd_raw, _):
                var nsd = unwrap_import_decl_fast(dm, nsd_raw)
                if dm.arenas.std_symbols.is_kind(nsd, StdSymbolKind.none_type):
                    cv_is_none_t = True
            case _:
                pass
    if cv_is_none_t:
        var exp_nc = pre_align_param(expected, dm.arenas.types)
        if exp_nc.is_valid() and Int(exp_nc.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(exp_nc).kind:
                case .none_type():
                    exp_is_none_t = True
                case .struct_type(esd_raw, _):
                    var esd = unwrap_import_decl_fast(dm, esd_raw)
                    if dm.arenas.std_symbols.is_kind(
                        esd, StdSymbolKind.none_type
                    ):
                        exp_is_none_t = True
                case _:
                    pass
    if cv_is_none_t and exp_is_none_t:
        _record_expr(cursor, solver, expr, expected)
        return Optional[CValue](
            CValue(expected, cv.origin, cv.category, cv.is_comptime, cv.pval)
        )

    # Stdlib `DType` struct <-> IR `dtype_type()` equivalence
    var cv_is_dtype_t = False
    var exp_is_dtype_t = False
    if cv_nc.is_valid() and Int(cv_nc.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(cv_nc).kind:
            case .dtype_type():
                cv_is_dtype_t = True
            case .struct_type(dsd_raw, dpsp_d):
                if dpsp_d.is_empty():
                    var dsd = unwrap_import_decl_fast(dm, dsd_raw)
                    if dm.arenas.std_symbols.is_kind(dsd, StdSymbolKind.dtype):
                        cv_is_dtype_t = True
            case _:
                pass
    if cv_is_dtype_t:
        var exp_dc = pre_align_param(expected, dm.arenas.types)
        if exp_dc.is_valid() and Int(exp_dc.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(exp_dc).kind:
                case .dtype_type():
                    exp_is_dtype_t = True
                case .struct_type(edsd_raw, edpsp_d):
                    if edpsp_d.is_empty():
                        var edsd = unwrap_import_decl_fast(dm, edsd_raw)
                        if dm.arenas.std_symbols.is_kind(
                            edsd, StdSymbolKind.dtype
                        ):
                            exp_is_dtype_t = True
                case _:
                    pass
    if cv_is_dtype_t and exp_is_dtype_t:
        _record_expr(cursor, solver, expr, expected)
        return Optional[CValue](
            CValue(expected, cv.origin, cv.category, cv.is_comptime, cv.pval)
        )

    var exp_ref_c = pre_align_param(expected, dm.arenas.types)
    if exp_ref_c.is_valid() and Int(exp_ref_c.raw) < Int(
        dm.arenas.types.count()
    ):
        var exp_rk = dm.arenas.types.get(exp_ref_c).kind
        if case .ref_type(ie_r, oe_r, ase_r) = exp_rk:
            var ie_v = ie_r
            var oe_v = oe_r
            var ase_v = ase_r
            var cv_ref_c = pre_align_param(cv.type_id, dm.arenas.types)
            var from_o = cv.origin
            var inner_a = cv.type_id
            var as_ok = True
            if cv_ref_c.is_valid() and Int(cv_ref_c.raw) < Int(
                dm.arenas.types.count()
            ):
                var cv_rk = dm.arenas.types.get(cv_ref_c).kind
                if case .ref_type(ia_r, oa_r, asa_r) = cv_rk:
                    inner_a = ia_r
                    from_o = oa_r
                    as_ok = asa_r == ase_v
            if not from_o.is_valid() and (
                cv.is_comptime or cv.category == ValueCategory.pvalue
            ):
                from_o = dm.arenas.origins.intern_comptime_origin(
                    OriginMutability.imm()
                )
            if as_ok and solver.unify(dm, inner_a, ie_v):
                var ukind_c = classify_unsafe_ref_origin_conv(
                    dm.arenas.origins, from_o, oe_v
                )
                if ukind_c != 0:
                    cursor.record_unsafe_ref_conv(span, ukind_c, from_o, oe_v)
                    _record_expr(cursor, solver, expr, expected)
                    return Optional[CValue](
                        CValue(
                            expected, oe_v, cv.category, cv.is_comptime, cv.pval
                        )
                    )

    return None


@inline(.never)
def _check_bare_struct_self_spec_match(
    dm: DeclMaterializer, cv_sd_u: DeclId, cv_pspan: SliceSpan
) -> Bool:
    var is_bare_self_spec_match = False
    # Canonical self-specialization of a bare generic struct
    # (e.g. `def f(x: SIMD) -> type_of(x): return x._refine[x.dtype]()`)
    # where every parameter in `cv_pspan` is symbolic (never concrete
    # constants like `SIMD[float32, 4]` or `x._refine[.float32]()`).
    var sp_bare = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(cv_sd_u).param_decls
    )
    var cv_pv_b = dm.arenas.types.param_slice_view(cv_pspan)
    if len(cv_pv_b) > 0 and len(cv_pv_b) <= len(sp_bare):
        var all_own_params = True
        for bi_s in range(len(cv_pv_b)):
            var p_u = unwrap_upcast_downcast_pe(dm, cv_pv_b[bi_s])
            var slot_matches = False
            if p_u.is_valid() and Int(p_u.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                # Unwrap single-field symbolic wrapper `struct_val`
                # (e.g. `SIMDLength(param_decl_ref(SIMD.length))`)
                if case .value(.struct_val(_, w_sp)) = (
                    dm.arenas.param_exprs.nodes[Int(p_u.raw)]
                ):
                    var w_args = dm.arenas.param_exprs._snapshot_args(w_sp)
                    if len(w_args) == 1 and w_args[0].is_valid():
                        p_u = unwrap_upcast_downcast_pe(dm, w_args[0])
            if p_u.is_valid() and Int(p_u.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var sp_bi = sp_bare[bi_s]
                var sp_bi_sym = dm.arenas.decls.get_entry(
                    sp_bi
                ).name_sym if dm.arenas.decls.is_valid_id(sp_bi) else UInt32(0)
                match dm.arenas.param_exprs.nodes[Int(p_u.raw)]:
                    case .param_decl_ref(p_dr, _):
                        var p_dru = unwrap_import_decl_fast(dm, p_dr)
                        if p_dru == sp_bi:
                            slot_matches = True
                        elif (
                            dm.arenas.decls.is_valid_id(p_dru)
                            and dm.arenas.decls.get_entry(p_dru).kind
                            == DeclKind.param_decl
                        ):
                            slot_matches = True
                    case .param_index_ref(_, _, _):
                        slot_matches = True
                    case .struct_extract_named(_, p_ms, _):
                        if sp_bi_sym != 0 and p_ms == sp_bi_sym:
                            slot_matches = True
                        elif (
                            dm.arenas.interner.resolve_ref(p_ms) == "length"
                            and sp_bi_sym != 0
                            and dm.arenas.interner.resolve_ref(sp_bi_sym)
                            == "size"
                        ):
                            slot_matches = True
                    case .value(.type_val(p_tv)) | .type_param(p_tv, _):
                        var p_tc = pre_align_param(p_tv, dm.arenas.types)
                        if p_tc.is_valid() and Int(p_tc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(p_tc).kind:
                                case .param_decl_type(_) | .param_index_type(
                                    _, _
                                ):
                                    slot_matches = True
                                case _:
                                    pass
                    case _:
                        pass
            if not slot_matches:
                all_own_params = False
                break
        if all_own_params:
            is_bare_self_spec_match = True

    return is_bare_self_spec_match


@inline(.never)
def _try_coerce_expected_struct_align(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cv: CValue,
    expected: TypeId,
    cv_is_meta_val: Bool,
    exp_is_meta_val: Bool,
    expr: ExprId,
    dest: ExprDest,
    span: FileSpan,
    mut same_struct_rigid_mismatch: Bool,
) -> Optional[CValue]:
    var cv_sc = unwrap_struct_generator_type(dm, cv.type_id)
    var exp_sc = unwrap_struct_generator_type(dm, expected)
    var can_align_struct_or_tuple = False
    if cv_is_meta_val != exp_is_meta_val:
        cv_sc = TypeId.INVALID
    var is_bare_var_init_struct_infer = False
    var is_bare_self_spec_match = False
    if case .some(cv_st) = _extract_struct_type_and_params(
        dm.arenas.types, cv_sc
    ):
        if case .some(exp_st) = _extract_struct_type_and_params(
            dm.arenas.types, exp_sc
        ):
            var cv_sd_u = unwrap_import_decl_fast(dm, cv_st[0])
            var exp_sd_u = unwrap_import_decl_fast(dm, exp_st[0])
            if (
                cv_sd_u == exp_sd_u
                and not _ov_incompatible_simd_implicit_convert(
                    pre_align_param(cv_sc, dm.arenas.types),
                    pre_align_param(exp_sc, dm.arenas.types),
                    dm,
                )
            ):
                can_align_struct_or_tuple = True
                if (
                    (
                        dest.context == ExprContext.var_init
                        or dest.context == ExprContext.ref_init
                    )
                    and exp_st[1].is_empty()
                    and not cv_st[1].is_empty()
                ):
                    is_bare_var_init_struct_infer = True

                elif (
                    exp_st[1].is_empty()
                    and not cv_st[1].is_empty()
                    and dm.arenas.decls.is_valid_id(cv_sd_u)
                    and dm.arenas.decls.has_signature(cv_sd_u)
                ):
                    is_bare_self_spec_match = (
                        _check_bare_struct_self_spec_match(
                            dm, cv_sd_u, cv_st[1]
                        )
                    )
    elif case .some(exp_st_s) = _extract_struct_type_and_params(
        dm.arenas.types, exp_sc
    ):
        var cv_sc_c = pre_align_param(cv_sc, dm.arenas.types)
        if (
            exp_st_s[1].is_empty()
            and cv_sc_c.is_valid()
            and Int(cv_sc_c.raw) < Int(dm.arenas.types.count())
        ):
            if case .simd_type(s_dt_pe, s_len_pe) = dm.arenas.types.get(
                cv_sc_c
            ).kind:
                var exp_sd_s = unwrap_import_decl_fast(dm, exp_st_s[0])
                if dm.arenas.std_symbols.is_kind(exp_sd_s, StdSymbolKind.simd):
                    var dt_u = unwrap_upcast_downcast_pe(dm, s_dt_pe)
                    var len_u = unwrap_upcast_downcast_pe(dm, s_len_pe)
                    var dt_sym = False
                    var len_sym = False
                    if dt_u.is_valid() and Int(dt_u.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(dt_u.raw)]:
                            case .param_decl_ref(_, _) | .param_index_ref(
                                _, _, _
                            ) | .struct_extract_named(_, _, _):
                                dt_sym = True
                            case _:
                                pass
                    if len_u.is_valid() and Int(len_u.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(len_u.raw)]:
                            case .param_decl_ref(_, _) | .param_index_ref(
                                _, _, _
                            ) | .struct_extract_named(_, _, _):
                                len_sym = True
                            case _:
                                pass
                    if dt_sym and len_sym:
                        can_align_struct_or_tuple = True
                        is_bare_self_spec_match = True
    if not can_align_struct_or_tuple:
        if (
            is_tuple_struct_type(dm, cv_sc)
            or is_parametric_tuple_type(dm, cv_sc)
        ) and (
            is_tuple_struct_type(dm, exp_sc)
            or is_parametric_tuple_type(dm, exp_sc)
        ):
            can_align_struct_or_tuple = True
    if can_align_struct_or_tuple:
        var al_slots = List[ParamInfSlot]()
        var al_env = ParamMatcherEnv()
        var al_gen_pspecs = List[M3FnParamSpec]()
        var exp_is_gen_struct = False
        var exp_can_al = pre_align_param(expected, dm.arenas.types)
        if exp_can_al.is_valid() and Int(exp_can_al.raw) < Int(
            dm.arenas.types.count()
        ):
            if case .generator_type(gp_al, _, _) = dm.arenas.types.get(
                exp_can_al
            ).kind:
                exp_is_gen_struct = True
                var gp_v = dm.arenas.types.fn_param_slice_view(gp_al)
                for gi in range(len(gp_v)):
                    var gspec = M3FnParamSpec(
                        gp_v[gi],
                        ParamPassingMode.from_passing_kind(gp_v[gi].passing),
                    )
                    al_gen_pspecs.append(gspec)
                    al_slots.append(ParamInfSlot.empty(gspec))
                    al_env.slot_param_exprs[
                        UInt32(gi)
                    ] = dm.arenas.param_exprs.intern(
                        ParamExprNode.param_index_ref(
                            0, UInt16(gi), gp_v[gi].type_id
                        )
                    )
        var al_matcher = ParamMatcher()
        var al_hook = OverloadImplicitConvertHook()
        var al_tok = solver.begin_trial(diag)
        var al_ok = align_struct_param_slots_env(
            cv.type_id,
            expected,
            al_slots,
            al_env,
            al_matcher,
            al_hook,
            solver,
            dm,
            diag,
            span,
            allow_root_widen=dest.context != ExprContext.ref_init,
        )
        if al_ok and exp_is_gen_struct and len(al_slots) > 0:
            var gen_res_pes = List[ParamExprId](capacity=len(al_slots))
            var gen_exp_ts = List[TypeId](capacity=len(al_slots))
            var any_gen_bound = False
            for gi in range(len(al_slots)):
                if (
                    al_slots[gi].state != ParamSlotState.unbound
                    and al_slots[gi].value
                ):
                    gen_res_pes.append(
                        safe_intern_pvalue(
                            dm, diag, al_slots[gi].value.value(), span
                        )
                    )
                    any_gen_bound = True
                else:
                    gen_res_pes.append(ParamExprId.INVALID)
                gen_exp_ts.append(TypeId.INVALID)
            if any_gen_bound:
                var gb_chk = check_param_slot_bounds_and_types(
                    ImmSpan(al_gen_pspecs),
                    ImmSpan(gen_res_pes),
                    ImmSpan(gen_exp_ts),
                    solver,
                    dm,
                    diag,
                    span,
                )
                if not gb_chk[0]:
                    al_ok = False
        solver.rollback_trial(al_tok, diag)
        if al_ok or is_bare_var_init_struct_infer or is_bare_self_spec_match:
            var res_t_al = cv.type_id if (
                (exp_is_gen_struct or is_bare_var_init_struct_infer)
                and cv.type_id.is_valid()
                and not is_symbolic_or_deferred_type(dm, cv.type_id)
            ) else expected
            _record_expr(cursor, solver, expr, res_t_al)
            return Optional[CValue](
                CValue(
                    res_t_al,
                    cv.origin,
                    cv.category,
                    cv.is_comptime,
                    cv.pval,
                )
            )
        if (
            not exp_is_gen_struct
            and not is_bare_var_init_struct_infer
            and _type_has_only_rigid_symbolic_nodes(dm, cv.type_id)
            and _type_has_only_rigid_symbolic_nodes(dm, expected)
        ):
            same_struct_rigid_mismatch = True

    return None


@inline(.never)
def _try_coerce_expected_tuple_or_origin(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cv: CValue,
    expected: TypeId,
    expr: ExprId,
    span: FileSpan,
    mut same_struct_rigid_mismatch: Bool,
) -> Optional[CValue]:
    if case .some(lhs_t_els) = is_tuple_struct_type(dm, cv.type_id):
        if case .some(exp_t_els) = is_tuple_struct_type(dm, expected):
            if (
                len(lhs_t_els) != len(exp_t_els)
                and len(lhs_t_els) > 0
                and len(exp_t_els) > 0
                and _type_has_only_rigid_symbolic_nodes(dm, cv.type_id)
                and _type_has_only_rigid_symbolic_nodes(dm, expected)
            ):
                var any_inv_tel = False
                for lti in range(len(lhs_t_els)):
                    if not lhs_t_els[lti].is_valid():
                        any_inv_tel = True
                        break
                if not any_inv_tel:
                    for eti in range(len(exp_t_els)):
                        if not exp_t_els[eti].is_valid():
                            any_inv_tel = True
                            break
                if not any_inv_tel:
                    same_struct_rigid_mismatch = True
            elif len(lhs_t_els) == len(exp_t_els):
                var all_t_ok = True
                for ti in range(len(lhs_t_els)):
                    var lt_i = resolve_type_projection_sema(
                        lhs_t_els[ti], solver, dm, diag, span
                    )
                    var et_i = resolve_type_projection_sema(
                        exp_t_els[ti], solver, dm, diag, span
                    )
                    if solver.unify(dm, lt_i, et_i):
                        continue
                    var lt_c = pre_align_param(lt_i, dm.arenas.types)
                    var et_c = pre_align_param(et_i, dm.arenas.types)
                    var lt_rigid = _is_bare_rigid_or_plget_type(
                        dm,
                        lt_c,
                        cursor.enclosing_decl,
                        cursor.enclosing_type_decl,
                    )
                    var et_rigid = _is_bare_rigid_or_plget_type(
                        dm,
                        et_c,
                        cursor.enclosing_decl,
                        cursor.enclosing_type_decl,
                    )
                    if (
                        (
                            lt_rigid
                            and not is_symbolic_or_deferred_type(dm, et_c)
                            and _is_concrete_non_trait_value_type(dm, et_c)
                        )
                        or (
                            et_rigid
                            and not is_symbolic_or_deferred_type(dm, lt_c)
                            and _is_concrete_non_trait_value_type(dm, lt_c)
                        )
                        or (lt_rigid and et_rigid)
                    ):
                        if not _types_proven_identical_under_assumptions(
                            dm,
                            solver,
                            lt_c,
                            et_c,
                            cursor.enclosing_decl,
                            cursor.enclosing_type_decl,
                        ):
                            all_t_ok = False
                            same_struct_rigid_mismatch = True
                            break
                    if cursor.in_uninstantiated_generic and (
                        is_symbolic_or_deferred_type(dm, lt_i)
                        or is_symbolic_or_deferred_type(dm, et_i)
                    ):
                        continue
                    all_t_ok = False
                    break
                if all_t_ok:
                    _record_expr(cursor, solver, expr, expected)
                    return Optional[CValue](
                        CValue(
                            expected,
                            cv.origin,
                            cv.category,
                            cv.is_comptime,
                            None,
                        )
                    )

    var cv_oc = pre_align_param(cv.type_id, dm.arenas.types)
    var exp_oc = pre_align_param(expected, dm.arenas.types)
    if (
        cv_oc.is_valid()
        and exp_oc.is_valid()
        and Int(cv_oc.raw) < Int(dm.arenas.types.count())
        and Int(exp_oc.raw) < Int(dm.arenas.types.count())
    ):
        var origin_compat = False
        if case .origin_type(_) = dm.arenas.types.get(cv_oc).kind:
            if is_origin_struct_type(dm, exp_oc):
                origin_compat = True
        elif case .origin_type(_) = dm.arenas.types.get(exp_oc).kind:
            if is_origin_struct_type(dm, cv_oc):
                origin_compat = True
        if origin_compat:
            _record_expr(cursor, solver, expr, expected)
            return Optional[CValue](
                CValue(
                    expected, cv.origin, cv.category, cv.is_comptime, cv.pval
                )
            )

    return None


@inline(.never)
def _try_coerce_expected_literal_or_fn(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cv: CValue,
    expected: TypeId,
    expr: ExprId,
    span: FileSpan,
) -> Optional[CValue]:
    # Materialize nonmaterializable literal if expected matches its target or absorbs it
    if is_nonmaterializable_literal_type(dm, cv.type_id):
        var nm_t = resolve_nonmaterializable_target(
            solver, dm, diag, cv.type_id, span
        )
        if nm_t.is_valid() and solver.unify(dm, nm_t, expected):
            _record_expr(cursor, solver, expr, expected)
            return Optional[CValue](
                CValue(expected, cv.origin, ValueCategory.rvalue, False, None)
            )
        # Numeric literal absorption into IntLiteral / FloatLiteral / StringLiteral / Int / SIMD / etc.
        var imp = resolve_implicit_conversion(
            cv,
            expected,
            solver,
            dm,
            diag,
            span,
            is_speculative=True,
            allow_implicit_chaining=False,
            check_body_asserts=True,
        )
        if imp[0]:
            var res_cv = imp[1].copy()
            _record_expr(cursor, solver, expr, res_cv.type_id)
            return Optional[CValue](res_cv^)
        # Fallback: try implicit conversion on materialized target
        if nm_t.is_valid():
            var mat_cv = CValue(
                nm_t, cv.origin, ValueCategory.rvalue, False, None
            )
            var imp2 = resolve_implicit_conversion(
                mat_cv,
                expected,
                solver,
                dm,
                diag,
                span,
                is_speculative=True,
                allow_implicit_chaining=False,
                check_body_asserts=True,
            )
            if imp2[0]:
                var res_cv2 = imp2[1].copy()
                _record_expr(cursor, solver, expr, res_cv2.type_id)
                return Optional[CValue](res_cv2^)

    # Function subtyping / closure coercion (`MOCO-4470`)
    if can_zero_cost_convert_fn_types(cv.type_id, expected, solver, dm, diag):
        _record_expr(cursor, solver, expr, expected)
        return Optional[CValue](
            CValue(expected, cv.origin, cv.category, cv.is_comptime, None)
        )

    return None


@inline(.never)
def _try_coerce_expected_trait(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cv: CValue,
    expected: TypeId,
    expr: ExprId,
    dest: ExprDest,
    span: FileSpan,
) -> Optional[CValue]:
    # Trait / Some[Trait] metatype conversion
    var exp_c = pre_align_param(expected, dm.arenas.types)
    if exp_c.is_valid() and Int(exp_c.raw) < Int(dm.arenas.types.count()):
        var target_tr = TraitRefId.INVALID
        var is_some_or_gen_target = False
        match dm.arenas.types.get(exp_c).kind:
            case .trait_type(tr):
                target_tr = tr
            case .some_trait(inner_t) | .generator_type(_, inner_t, _):
                is_some_or_gen_target = True
                var ic = pre_align_param(inner_t, dm.arenas.types)
                if ic.is_valid() and Int(ic.raw) < Int(dm.arenas.types.count()):
                    if case .trait_type(itr) = dm.arenas.types.get(ic).kind:
                        target_tr = itr
            case _:
                pass
        if target_tr.is_valid():
            var is_closure_target = (
                Int(target_tr.raw) < Int(dm.arenas.traits.count())
                and dm.arenas.traits.get(target_tr).is_closure_trait
            )
            if is_closure_target:
                # Sound closure-trait coercion: verify signature/effects/thinness
                # via ParamMatcher -> _match_fn_types_into_slots (no unconditional bypass).
                var c_slots = List[ParamInfSlot]()
                var c_matcher = ParamMatcher()
                var c_hook = OverloadImplicitConvertHook(
                    allow_chaining=False, check_body_asserts=False
                )
                var c_tok = solver.begin_trial(diag)
                var c_mres = c_matcher.match_types_with_slots(
                    cv.type_id,
                    expected,
                    c_slots,
                    ParamMatcherEnv(),
                    c_hook,
                    solver,
                    dm,
                    diag,
                    span,
                    allow_implicit=True,
                    is_speculative=True,
                )
                var c_matched = False
                match c_mres.outcome:
                    case .unified() | .deferred():
                        c_matched = True
                    case _:
                        pass
                if c_matched:
                    solver.commit_trial(c_tok, diag)
                    _record_expr(cursor, solver, expr, expected)
                    return Optional[CValue](
                        CValue(
                            expected,
                            cv.origin,
                            cv.category,
                            cv.is_comptime,
                            None,
                        )
                    )
                solver.rollback_trial(c_tok, diag)
                # Allow generic param/trait values whose bound implies the closure trait
                var tr_tid_c = dm.arenas.types.intern(
                    TypeKind.trait_type(target_tr)
                )
                var cq_res = check_trait_conformance_sema(
                    dm, diag, solver.eval_ctx, cv.type_id, tr_tid_c, span
                )
                if cq_res.verdict == TriBool.yes:
                    _record_expr(cursor, solver, expr, expected)
                    return Optional[CValue](
                        CValue(
                            expected,
                            cv.origin,
                            cv.category,
                            cv.is_comptime,
                            None,
                        )
                    )
                if cq_res.verdict == TriBool.unknown and (
                    cursor.in_uninstantiated_generic
                    or solver.deferred_ctx.can_declare_implicit
                ):
                    var t_pe_c = dm.arenas.param_exprs.make_type(cv.type_id)
                    var prop_c = dm.arenas.param_exprs.intern(
                        ParamExprNode.type_conforms_to_trait(t_pe_c, target_tr)
                    )
                    var cid_c = dm.arenas.constraints.intern(prop_c, 0, span)
                    solver.deferred_ctx.push_constraint(
                        cid_c, span, cursor.scope, cursor.enclosing_decl
                    )
                    _record_expr(cursor, solver, expr, expected)
                    return Optional[CValue](
                        CValue(
                            expected,
                            cv.origin,
                            cv.category,
                            cv.is_comptime,
                            None,
                        )
                    )
                var did_cl = _emit_type_mismatch_or_implicit_diag(
                    cv, expected, solver, dm, diag, span
                )
                return Optional[CValue](
                    _poison_expr(cursor, solver, dm, expr, dest, did_cl)
                )
            elif is_some_or_gen_target or not cv.is_comptime:
                var tr_tid = dm.arenas.types.intern(
                    TypeKind.trait_type(target_tr)
                )
                var eff_cv_tid = cv.type_id
                var qres = check_trait_conformance_sema(
                    dm, diag, solver.eval_ctx, eff_cv_tid, tr_tid, span
                )
                if (
                    qres.verdict == TriBool.no
                    and is_nonmaterializable_literal_type(dm, eff_cv_tid)
                ):
                    var nm_tr_t = resolve_nonmaterializable_target(
                        solver, dm, diag, eff_cv_tid, span
                    )
                    if nm_tr_t.is_valid() and nm_tr_t != eff_cv_tid:
                        var qres_nm = check_trait_conformance_sema(
                            dm,
                            diag,
                            solver.eval_ctx,
                            nm_tr_t,
                            tr_tid,
                            span,
                        )
                        if qres_nm.verdict != TriBool.no:
                            qres = qres_nm^
                            eff_cv_tid = nm_tr_t
                if qres.verdict == TriBool.yes:
                    _record_expr(cursor, solver, expr, expected)
                    return Optional[CValue](
                        CValue(
                            expected,
                            cv.origin,
                            cv.category,
                            cv.is_comptime,
                            None,
                        )
                    )
                if qres.verdict == TriBool.unknown and (
                    cursor.in_uninstantiated_generic
                    or solver.deferred_ctx.can_declare_implicit
                ):
                    var t_pe_u = dm.arenas.param_exprs.make_type(eff_cv_tid)
                    var prop_u = dm.arenas.param_exprs.intern(
                        ParamExprNode.type_conforms_to_trait(t_pe_u, target_tr)
                    )
                    var cid_u = dm.arenas.constraints.intern(prop_u, 0, span)
                    solver.deferred_ctx.push_constraint(
                        cid_u, span, cursor.scope, cursor.enclosing_decl
                    )
                    _record_expr(cursor, solver, expr, expected)
                    return Optional[CValue](
                        CValue(
                            expected,
                            cv.origin,
                            cv.category,
                            cv.is_comptime,
                            None,
                        )
                    )
                # TriBool.no (even inside uninstantiated generic!) or non-generic TriBool.unknown:
                # emit trait-not-implemented immediately instead of falling through to generic escapes.
                var mc_err = emit_metatype_to_trait_conversion(
                    dm,
                    diag,
                    solver.eval_ctx,
                    solver.deferred_ctx,
                    dm.arenas.param_exprs.make_type(eff_cv_tid),
                    eff_cv_tid,
                    target_tr,
                    is_runtime_ssa=False,
                    has_active_deferred_ctx=False,
                    use_site=span,
                )
                var err_did = mc_err.diag_id
                if not err_did.is_valid():
                    err_did = _emit_type_mismatch_or_implicit_diag(
                        cv, expected, solver, dm, diag, span
                    )
                return Optional[CValue](
                    _poison_expr(cursor, solver, dm, expr, dest, err_did)
                )
            else:
                var te = dm.arenas.param_exprs.make_type(cv.type_id)
                var mc = emit_metatype_to_trait_conversion(
                    dm,
                    diag,
                    solver.eval_ctx,
                    solver.deferred_ctx,
                    te,
                    cv.type_id,
                    target_tr,
                    is_runtime_ssa=(not cv.is_comptime),
                    has_active_deferred_ctx=(
                        cursor.in_uninstantiated_generic
                        or solver.deferred_ctx.can_declare_implicit
                    ),
                    use_site=span,
                )
                if not mc.diag_id.is_valid():
                    _record_expr(cursor, solver, expr, expected)
                    return Optional[CValue](
                        CValue(
                            expected,
                            cv.origin,
                            cv.category,
                            cv.is_comptime,
                            None,
                        )
                    )
                return Optional[CValue](
                    _poison_expr(cursor, solver, dm, expr, dest, mc.diag_id)
                )

    return None


@inline(.never)
def _coerce_expected_implicit_rigid_or_error(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cv: CValue,
    expected: TypeId,
    cv_is_meta_val: Bool,
    exp_is_meta_val: Bool,
    same_struct_rigid_mismatch: Bool,
    expr: ExprId,
    dest: ExprDest,
    span: FileSpan,
) -> CValue:
    # Single-step `@implicit` conversion (`05` §5.3, `MOCO-2742`)
    # Enforce MetaType barrier: a MetaType value (e.g. `Int`) cannot implicitly convert to a runtime value type.
    if not (cv_is_meta_val and not exp_is_meta_val):
        var imp_res = resolve_implicit_conversion(
            cv,
            expected,
            solver,
            dm,
            diag,
            span,
            is_speculative=True,
            allow_implicit_chaining=False,
            check_body_asserts=True,
        )
        if imp_res[0]:
            var res_cv = imp_res[1].copy()
            _record_expr(cursor, solver, expr, res_cv.type_id)
            return res_cv^

    # If inside an uninstantiated generic and either side is symbolic/deferred, defer soundly,
    # EXCEPT when `expected` is a bare rigid type parameter (`param_decl_type` / `param_index_type`)
    # and either `cv.type_id` is a concrete non-symbolic type OR a DIFFERENT bare rigid type
    # parameter (not proven identical by `where` assumptions) without a trait-declared `@implicit` ctor.
    var exp_is_bare_rigid_param = False
    var exp_rc = pre_align_param(expected, dm.arenas.types)
    if exp_rc.is_valid() and Int(exp_rc.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(exp_rc).kind:
            case .param_decl_type(_) | .param_index_type(_, _):
                exp_is_bare_rigid_param = True
            case _:
                pass
    var cv_rc = pre_align_param(cv.type_id, dm.arenas.types)
    var exp_rigid_pd = _resolve_bare_rigid_param_decl(
        dm, exp_rc, cursor.enclosing_decl, cursor.enclosing_type_decl
    )
    var cv_rigid_pd = _resolve_bare_rigid_param_decl(
        dm, cv_rc, cursor.enclosing_decl, cursor.enclosing_type_decl
    )
    var distinct_rigid_mismatch = False
    if dm.arenas.decls.is_valid_id(cv_rigid_pd) and dm.arenas.decls.is_valid_id(
        exp_rigid_pd
    ):
        if cv_rigid_pd == exp_rigid_pd:
            _record_expr(cursor, solver, expr, expected)
            return CValue(expected, cv.origin, cv.category, False, None)
        var cv_pd_t = dm.arenas.types.intern(
            TypeKind.param_decl_type(cv_rigid_pd)
        )
        var exp_pd_t = dm.arenas.types.intern(
            TypeKind.param_decl_type(exp_rigid_pd)
        )
        var cv_tpe = dm.arenas.param_exprs.make_type(cv_pd_t)
        var exp_tpe = dm.arenas.param_exprs.make_type(exp_pd_t)
        var cv_rpe = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(
                cv_rigid_pd, dm.arenas.types.type_type()
            )
        )
        var exp_rpe = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(
                exp_rigid_pd, dm.arenas.types.type_type()
            )
        )
        var cv_sig_t = dm.arenas.decls.get_signature(
            cv_rigid_pd
        ).type_id if dm.arenas.decls.has_signature(
            cv_rigid_pd
        ) else dm.arenas.types.type_type()
        var exp_sig_t = dm.arenas.decls.get_signature(
            exp_rigid_pd
        ).type_id if dm.arenas.decls.has_signature(
            exp_rigid_pd
        ) else dm.arenas.types.type_type()
        var cv_rpe_s = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(cv_rigid_pd, cv_sig_t)
        )
        var exp_rpe_s = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(exp_rigid_pd, exp_sig_t)
        )
        var proven_same_rigid = (
            solver.eval_ctx.assumptions.are_identical_under_assumptions(
                cv_tpe, exp_tpe
            )
            or solver.eval_ctx.assumptions.are_identical_under_assumptions(
                cv_rpe, exp_rpe
            )
            or solver.eval_ctx.assumptions.are_identical_under_assumptions(
                cv_rpe_s, exp_rpe_s
            )
        )
        var cv_par_d = dm.arenas.decls.get_entry(cv_rigid_pd).parent_decl
        var exp_par_d = dm.arenas.decls.get_entry(exp_rigid_pd).parent_decl
        var is_same_fn_anytype_rebind_ret = (
            dest.context == ExprContext.return_value
            and cv_par_d == exp_par_d
            and _is_bare_std_anytype_param(dm, cv_rigid_pd)
            and _is_bare_std_anytype_param(dm, exp_rigid_pd)
        )
        if (
            not proven_same_rigid
            and not is_same_fn_anytype_rebind_ret
            and not _rigid_param_bound_has_implicit_ctor(
                dm,
                exp_rc,
                cursor.enclosing_decl,
                cursor.enclosing_type_decl,
            )
            and not _rigid_param_is_variadic_or_trait_self(
                dm, cv_rigid_pd, cursor.enclosing_type_decl
            )
            and not _rigid_param_is_variadic_or_trait_self(
                dm, exp_rigid_pd, cursor.enclosing_type_decl
            )
        ):
            distinct_rigid_mismatch = True
    if (
        not distinct_rigid_mismatch
        and cv_rc.is_valid()
        and exp_rc.is_valid()
        and Int(cv_rc.raw) < Int(dm.arenas.types.count())
        and Int(exp_rc.raw) < Int(dm.arenas.types.count())
    ):
        if case .type_projection(cv_tb, cv_tmd, _) = dm.arenas.types.get(
            cv_rc
        ).kind:
            var cv_tb_c = cv_tb
            var cv_tmd_c = cv_tmd
            if case .type_projection(exp_tb, exp_tmd, _) = (
                dm.arenas.types.get(exp_rc).kind
            ):
                var exp_tb_c = exp_tb
                var exp_tmd_c = exp_tmd
                if (
                    dm.arenas.decls.is_valid_id(cv_tmd_c)
                    and dm.arenas.decls.is_valid_id(exp_tmd_c)
                    and not _types_proven_identical_under_assumptions(
                        dm,
                        solver,
                        cv_rc,
                        exp_rc,
                        cursor.enclosing_decl,
                        cursor.enclosing_type_decl,
                    )
                ):
                    if cv_tmd_c != exp_tmd_c:
                        distinct_rigid_mismatch = True
                    else:
                        var cv_tb_pd = _resolve_bare_rigid_param_decl(
                            dm,
                            pre_align_param(cv_tb_c, dm.arenas.types),
                            cursor.enclosing_decl,
                            cursor.enclosing_type_decl,
                        )
                        var exp_tb_pd = _resolve_bare_rigid_param_decl(
                            dm,
                            pre_align_param(exp_tb_c, dm.arenas.types),
                            cursor.enclosing_decl,
                            cursor.enclosing_type_decl,
                        )
                        if (
                            dm.arenas.decls.is_valid_id(cv_tb_pd)
                            and dm.arenas.decls.is_valid_id(exp_tb_pd)
                            and cv_tb_pd != exp_tb_pd
                            and not _rigid_param_is_variadic_or_trait_self(
                                dm, cv_tb_pd, cursor.enclosing_type_decl
                            )
                            and not _rigid_param_is_variadic_or_trait_self(
                                dm, exp_tb_pd, cursor.enclosing_type_decl
                            )
                            and not _types_proven_identical_under_assumptions(
                                dm,
                                solver,
                                pre_align_param(cv_tb_c, dm.arenas.types),
                                pre_align_param(exp_tb_c, dm.arenas.types),
                                cursor.enclosing_decl,
                                cursor.enclosing_type_decl,
                            )
                        ):
                            distinct_rigid_mismatch = True
    var cv_is_sym = is_symbolic_or_deferred_type(dm, cv.type_id)
    var exp_is_sym = is_symbolic_or_deferred_type(dm, expected)
    var cv_bare_rigid_to_conc_mismatch = False
    if (
        not distinct_rigid_mismatch
        and not same_struct_rigid_mismatch
        and not exp_is_sym
        and _is_concrete_non_trait_value_type(dm, exp_rc)
        and _is_bare_rigid_or_plget_type(
            dm, cv_rc, cursor.enclosing_decl, cursor.enclosing_type_decl
        )
        and not _types_proven_identical_under_assumptions(
            dm,
            solver,
            cv_rc,
            exp_rc,
            cursor.enclosing_decl,
            cursor.enclosing_type_decl,
        )
    ):
        cv_bare_rigid_to_conc_mismatch = True
    if (
        cursor.in_uninstantiated_generic
        and not distinct_rigid_mismatch
        and not same_struct_rigid_mismatch
        and not cv_bare_rigid_to_conc_mismatch
        and (
            cv_is_sym
            or (
                exp_is_sym
                and not (
                    exp_is_bare_rigid_param
                    and not cv_is_sym
                    and not _rigid_param_bound_has_implicit_ctor(
                        dm,
                        exp_rc,
                        cursor.enclosing_decl,
                        cursor.enclosing_type_decl,
                    )
                )
            )
        )
    ):
        _record_expr(cursor, solver, expr, expected)
        return CValue(expected, cv.origin, cv.category, False, None)

    # Check whether target has non-@implicit constructor to emit `implicit-convert-disallowed` vs `type-mismatch`
    var diag_cv = cv.copy()
    var diag_exp = expected
    if (
        distinct_rigid_mismatch
        and dm.arenas.decls.is_valid_id(cv_rigid_pd)
        and dm.arenas.decls.is_valid_id(exp_rigid_pd)
    ):
        diag_cv.type_id = dm.arenas.types.intern(
            TypeKind.param_decl_type(cv_rigid_pd)
        )
        diag_exp = dm.arenas.types.intern(
            TypeKind.param_decl_type(exp_rigid_pd)
        )
    var did = _emit_type_mismatch_or_implicit_diag(
        diag_cv, diag_exp, solver, dm, diag, span
    )
    return _poison_expr(cursor, solver, dm, expr, dest, did)


@inline(.never)
def _coerce_cvalue_to_expected(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    var cv: CValue,
    var expected: TypeId,
    expr: ExprId,
    dest: ExprDest,
    span: FileSpan,
) -> CValue:
    if dm.arenas.types.is_error_type(expected):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(expected).kind:
            ed = d
        return _poison_expr(cursor, solver, dm, expr, dest, ed)
    cv.type_id = resolve_type_projection_sema(
        cv.type_id, solver, dm, diag, span
    )
    expected = resolve_type_projection_sema(expected, solver, dm, diag, span)
    if case .some(var res_dp) = _coerce_expected_direct_or_prim(
        cursor, solver, dm, diag, cv, expected, expr, dest, span
    ):
        return res_dp^
    var cv_is_meta_val = _is_meta_or_gen_meta_type(dm, cv.type_id)
    var exp_is_meta_val = _is_meta_or_gen_meta_type(dm, expected)
    var same_struct_rigid_mismatch = False
    if case .some(var res_st) = _try_coerce_expected_struct_align(
        cursor,
        solver,
        dm,
        diag,
        cv,
        expected,
        cv_is_meta_val,
        exp_is_meta_val,
        expr,
        dest,
        span,
        same_struct_rigid_mismatch,
    ):
        return res_st^
    if case .some(var res_to) = _try_coerce_expected_tuple_or_origin(
        cursor,
        solver,
        dm,
        diag,
        cv,
        expected,
        expr,
        span,
        same_struct_rigid_mismatch,
    ):
        return res_to^
    if case .some(var res_lf) = _try_coerce_expected_literal_or_fn(
        cursor, solver, dm, diag, cv, expected, expr, span
    ):
        return res_lf^
    if case .some(var res_tr) = _try_coerce_expected_trait(
        cursor, solver, dm, diag, cv, expected, expr, dest, span
    ):
        return res_tr^
    return _coerce_expected_implicit_rigid_or_error(
        cursor,
        solver,
        dm,
        diag,
        cv,
        expected,
        cv_is_meta_val,
        exp_is_meta_val,
        same_struct_rigid_mismatch,
        expr,
        dest,
        span,
    )


@inline(.never)
def _coerce_cvalue_unguided(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    var cv: CValue,
    expr: ExprId,
    dest: ExprDest,
    span: FileSpan,
) -> CValue:
    if (
        dest.context == ExprContext.bool_condition
        and not cursor.in_uvalue_probe
        and not _is_meta_type_val(dm, cv.type_id)
    ):
        var b_norm = cv.copy()
        b_norm.type_id = resolve_type_projection_sema(
            cv.type_id, solver, dm, diag, span
        )
        var b_mat = _materialize_cvalue(b_norm, solver, dm, diag, span)
        b_mat.type_id = resolve_type_projection_sema(
            b_mat.type_id, solver, dm, diag, span
        )
        var is_bool_ok = False
        var bc = pre_align_param(b_mat.type_id, dm.arenas.types)
        if bc.is_valid() and Int(bc.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(bc).kind:
                case .mlir_int_type(bits, _):
                    if bits == 1:
                        is_bool_ok = True
                case .struct_type(bsd, _):
                    var bsdu = unwrap_import_decl_fast(dm, bsd)
                    if dm.arenas.std_symbols.is_kind(
                        bsdu, StdSymbolKind.bool_type
                    ):
                        is_bool_ok = True
                case _:
                    pass
        if not is_bool_ok and _is_concrete_op_target(b_mat.type_id, dm):
            var bsym = dm.arenas.interner.intern("__bool__")
            var b_cands = _lookup_type_methods_in_scope(
                b_mat.type_id, bsym, cursor.scope, solver, dm, diag, span
            )
            if len(b_cands) == 0:
                var did_bcond = diag.emit(
                    "undefined-member",
                    span,
                    String(
                        "'",
                        _diag_type_name(dm, b_mat.type_id),
                        "' does not implement the '__bool__' method",
                    ),
                )
                return _poison_expr(cursor, solver, dm, expr, dest, did_bcond)
            var b_os = OverloadSet(
                cursor.scope,
                expr,
                CallSyntax.method_call,
                bsym,
                b_mat.type_id,
                TypeId.INVALID,
                solver.m4.push_decls(ImmSpan(b_cands)),
                False,
                DiagId.INVALID,
            )
            var empty_b = List[CallOperand]()
            var b_ok = False
            var b_ret_tid = TypeId.INVALID
            var b_resolver = OverloadResolver()
            var _sp_tmp_bd = diag.begin_spec_scope()
            var b_res = b_resolver.resolve_call(
                b_os,
                ImmSpan(empty_b),
                ImmSpan(empty_b),
                solver,
                dm,
                diag,
                span,
                is_speculative=True,
                rec_cv=Optional[CValue](b_mat.copy()),
            )
            diag.end_spec_scope_rollback(_sp_tmp_bd)
            if b_res.success:
                b_ok = True
                b_ret_tid = b_res.value.type_id
            if not b_ok:
                var did_bcond2 = diag.emit(
                    "no-matching-overload",
                    span,
                    String(
                        "invalid call to '__bool__' on '",
                        _diag_type_name(dm, b_mat.type_id),
                        "'",
                    ),
                )
                return _poison_expr(cursor, solver, dm, expr, dest, did_bcond2)
            if b_ret_tid.is_valid():
                var br_t = resolve_type_projection_sema(
                    b_ret_tid, solver, dm, diag, span
                )
                var br_c = pre_align_param(br_t, dm.arenas.types)
                var br_ok = False
                if (
                    not br_c.is_valid()
                    or Int(br_c.raw) >= Int(dm.arenas.types.count())
                    or dm.arenas.types.is_error_type(br_c)
                    or is_symbolic_or_deferred_type(dm, br_c)
                ):
                    br_ok = True
                else:
                    match dm.arenas.types.get(br_c).kind:
                        case .mlir_int_type(bits_r, _):
                            if bits_r == 1:
                                br_ok = True
                        case .struct_type(br_sd_r, _):
                            var br_sd = unwrap_import_decl_fast(dm, br_sd_r)
                            if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                br_sd,
                                dm.arenas.decls,
                                dm.arenas.interner,
                                StdSymbolKind.bool_type,
                            ):
                                br_ok = True
                        case _:
                            pass
                if not br_ok and _is_concrete_op_target(br_c, dm):
                    var mbsym = dm.arenas.interner.intern("__mlir_bool__")
                    var mb_cands = _lookup_type_methods_in_scope(
                        br_c, mbsym, cursor.scope, solver, dm, diag, span
                    )
                    if len(mb_cands) == 0:
                        var did_mb = diag.emit(
                            "undefined-member",
                            span,
                            String(
                                "'",
                                _diag_type_name(dm, br_c),
                                (
                                    "' does not implement the '__mlir_bool__'"
                                    " method"
                                ),
                            ),
                        )
                        return _poison_expr(
                            cursor, solver, dm, expr, dest, did_mb
                        )

    _record_expr(cursor, solver, expr, cv.type_id)
    return cv^


def _coerce_to_dest_entry(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    av: AnyValuePayload,
    expr: ExprId,
    dest: ExprDest,
) -> CValue:
    """Resolves `AnyValuePayload` into a valid `CValue` against `dest` (Zero-`Unknown` guarantee).
    """
    var span = _expr_span(cursor, dm, expr)
    if case .error_val(d) = av:
        return _poison_expr(cursor, solver, dm, expr, dest, d)
    if case .uvalue(u) = av:
        return _coerce_uvalue_to_dest(
            hooks, cursor, cf_ctx, solver, dm, diag, u, expr, dest, span
        )
    var cvi = UInt32(0)
    if case .cvalue_idx(idx) = av:
        cvi = idx
    if Int(cvi) >= len(solver.m4.cvalues):
        var did_cvi = diag.emit(
            "invalid-expr", span, "invalid expression value index"
        )
        return _poison_expr(cursor, solver, dm, expr, dest, did_cvi)
    var cv = solver.m4.cvalues[Int(cvi)].copy()
    if dm.arenas.types.is_error_type(cv.type_id):
        var ed = DiagId.INVALID
        if case .error_type(d) = dm.arenas.types.get(cv.type_id).kind:
            ed = d
        return _poison_expr(cursor, solver, dm, expr, dest, ed)
    if case .unresolved_decl(decl) = dest.kind:
        return _coerce_cvalue_to_unresolved_decl(
            cursor, solver, dm, diag, cv, decl, expr, dest, span
        )
    var expected = dest.get_expected_type_if_specified()
    if expected.is_valid():
        return _coerce_cvalue_to_expected(
            cursor, solver, dm, diag, cv^, expected, expr, dest, span
        )
    return _coerce_cvalue_unguided(
        cursor, solver, dm, diag, cv^, expr, dest, span
    )


def _is_bare_rigid_or_plget_type(
    dm: DeclMaterializer,
    rc: TypeId,
    enc_decl: DeclId,
    enc_type: DeclId,
) -> Bool:
    """Returns True for bare rigid generic type params (`T`, excluding variadic
    packs and trait `Self`) and `param_list_get` projections (`Ts[0]`, `t[0]`).
    """
    if not rc.is_valid() or Int(rc.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(rc).kind:
        case .param_decl_type(_) | .param_index_type(_, _):
            var pd = _resolve_bare_rigid_param_decl(dm, rc, enc_decl, enc_type)
            if not dm.arenas.decls.is_valid_id(pd):
                return False
            return not _rigid_param_is_variadic_or_trait_self(dm, pd, enc_type)
        case .type_projection(_, _, proj_pe):
            if proj_pe.is_valid() and Int(proj_pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .param_list_get(_, _, _) = dm.arenas.param_exprs.nodes[
                    Int(proj_pe.raw)
                ]:
                    return True
        case _:
            pass
    return False


def _is_concrete_non_trait_value_type(
    dm: DeclMaterializer,
    rc: TypeId,
) -> Bool:
    """Returns True when `rc` is a concrete runtime value type (not a trait,
    `AnyType`, `type_type`, `meta_type`, `some_trait`, `generator_type`, or error).
    """
    if not rc.is_valid() or Int(rc.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(rc).kind:
        case (
            .trait_type(_)
            | .trait_intersection(_)
            | .some_trait(_)
            | .type_type()
            | .meta_type(_)
            | .generator_type(_, _, _)
            | .error_type(_)
            | .never_type()
            | .none_type()
            | .non_struct_type()
            | .mlir_deferred_type(_)
        ):
            return False
        case _:
            return True


def _resolve_concrete_type_from_pe_under_assumptions(
    mut dm: DeclMaterializer,
    solver: SolverContext,
    pe: ParamExprId,
) -> TypeId:
    """Resolves `pe` (or any member of its assumption eq-class) to a concrete non-symbolic `TypeId`.
    """
    if not pe.is_valid():
        return TypeId.INVALID
    var direct_t = extract_type_from_pe(dm, pe)
    if (
        direct_t.is_valid()
        and direct_t != dm.arenas.types.type_type()
        and not is_symbolic_or_deferred_type(dm, direct_t)
    ):
        return direct_t
    var root = solver.eval_ctx.assumptions.find_eq_root(pe)
    if root.is_valid():
        var rt = extract_type_from_pe(dm, root)
        if (
            rt.is_valid()
            and rt != dm.arenas.types.type_type()
            and not is_symbolic_or_deferred_type(dm, rt)
        ):
            return rt
    for eq_it in solver.eval_ctx.assumptions.eq_parent.items():
        var ek = eq_it.key
        if solver.eval_ctx.assumptions.find_eq_root(ek) == root:
            var et = extract_type_from_pe(dm, ek)
            if (
                et.is_valid()
                and et != dm.arenas.types.type_type()
                and not is_symbolic_or_deferred_type(dm, et)
            ):
                return et
    return TypeId.INVALID


def _pe_matches_type_for_select(
    mut dm: DeclMaterializer,
    mut solver: SolverContext,
    arm_pe: ParamExprId,
    other_tid: TypeId,
    enc_decl: DeclId,
    enc_type: DeclId,
    depth: Int,
) -> Bool:
    if depth > 8 or not arm_pe.is_valid() or not other_tid.is_valid():
        return False
    if Int(arm_pe.raw) < len(dm.arenas.param_exprs.nodes):
        if case .param_op(op, _, _) = dm.arenas.param_exprs.nodes[
            Int(arm_pe.raw)
        ]:
            if op == ParamOpCode.select:
                return _select_pe_matches_type_under_assumptions(
                    dm,
                    solver,
                    arm_pe,
                    other_tid,
                    enc_decl,
                    enc_type,
                    depth + 1,
                )
    var arm_tid = extract_type_from_pe(dm, arm_pe)
    if not arm_tid.is_valid() and Int(arm_pe.raw) < len(
        dm.arenas.param_exprs.nodes
    ):
        match dm.arenas.param_exprs.nodes[Int(arm_pe.raw)]:
            case .param_decl_ref(pd, _):
                arm_tid = dm.arenas.types.intern(TypeKind.param_decl_type(pd))
            case .param_index_ref(d, idx, _):
                arm_tid = dm.arenas.types.intern(
                    TypeKind.param_index_type(d, idx)
                )
            case _:
                pass
    if not arm_tid.is_valid():
        return False
    if solver.unify(dm, arm_tid, other_tid):
        return True
    var arm_c = pre_align_param(arm_tid, dm.arenas.types)
    var oth_c = pre_align_param(other_tid, dm.arenas.types)
    return _types_proven_identical_under_assumptions(
        dm, solver, arm_c, oth_c, enc_decl, enc_type, depth + 1
    )


def _select_pe_matches_type_under_assumptions(
    mut dm: DeclMaterializer,
    mut solver: SolverContext,
    sel_pe: ParamExprId,
    other_tid: TypeId,
    enc_decl: DeclId,
    enc_type: DeclId,
    depth: Int = 0,
) -> Bool:
    """Soundly evaluates `ParamOpCode.select(cond, t_arm, f_arm) == other_tid` under assumptions.

    `cond == yes` -> check `t_arm`; `cond == no` -> check `f_arm`;
    `cond == unknown` -> require BOTH `t_arm` AND `f_arm` to match `other_tid` (no wildcard).
    """
    if (
        depth > 8
        or not sel_pe.is_valid()
        or Int(sel_pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return False
    var arg_span: SliceSpan
    if case .param_op(op, sp, _) = dm.arenas.param_exprs.nodes[Int(sel_pe.raw)]:
        if op != ParamOpCode.select:
            return False
        arg_span = sp
    else:
        return False
    var sargs = dm.arenas.param_exprs._snapshot_args(arg_span)
    if len(sargs) != 3:
        return False
    var cond_pe = sargs[0]
    var t_pe = sargs[1]
    var f_pe = sargs[2]

    var cond_v = prove_bool_expr(
        solver.eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        PValue.symbolic_param_expr(cond_pe),
    )
    if (
        cond_v == TriBool.unknown
        and cond_pe.is_valid()
        and Int(cond_pe.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        if case .param_op(cop, cspan, _) = dm.arenas.param_exprs.nodes[
            Int(cond_pe.raw)
        ]:
            var cop_v = cop
            var cspan_v = cspan
            if cop_v == ParamOpCode.eq or cop_v == ParamOpCode.ne:
                var cargs = dm.arenas.param_exprs._snapshot_args(cspan_v)
                if len(cargs) == 2:
                    var tl = _resolve_concrete_type_from_pe_under_assumptions(
                        dm, solver, cargs[0]
                    )
                    var tr = _resolve_concrete_type_from_pe_under_assumptions(
                        dm, solver, cargs[1]
                    )
                    if tl.is_valid() and tr.is_valid():
                        var eq_ok = solver.unify(dm, tl, tr)
                        if cop_v == ParamOpCode.eq:
                            cond_v = TriBool.yes if eq_ok else TriBool.no
                        else:
                            cond_v = TriBool.no if eq_ok else TriBool.yes

    if cond_v == TriBool.yes:
        return _pe_matches_type_for_select(
            dm, solver, t_pe, other_tid, enc_decl, enc_type, depth + 1
        )
    if cond_v == TriBool.no:
        return _pe_matches_type_for_select(
            dm, solver, f_pe, other_tid, enc_decl, enc_type, depth + 1
        )
    return _pe_matches_type_for_select(
        dm, solver, t_pe, other_tid, enc_decl, enc_type, depth + 1
    ) and _pe_matches_type_for_select(
        dm, solver, f_pe, other_tid, enc_decl, enc_type, depth + 1
    )


def _types_proven_identical_under_assumptions(
    mut dm: DeclMaterializer,
    mut solver: SolverContext,
    a_rc: TypeId,
    b_rc: TypeId,
    enc_decl: DeclId,
    enc_type: DeclId,
    depth: Int = 0,
) -> Bool:
    if depth > 8 or not solver.eval_ctx.assumptions.has_assumptions():
        return False
    var pa = dm.arenas.param_exprs.make_type(a_rc)
    var pb = dm.arenas.param_exprs.make_type(b_rc)
    if solver.eval_ctx.assumptions.are_identical_under_assumptions(pa, pb):
        return True
    var a_pd = _resolve_bare_rigid_param_decl(dm, a_rc, enc_decl, enc_type)
    if dm.arenas.decls.is_valid_id(a_pd):
        var a_pdt = dm.arenas.types.intern(TypeKind.param_decl_type(a_pd))
        var a_tpe = dm.arenas.param_exprs.make_type(a_pdt)
        if solver.eval_ctx.assumptions.are_identical_under_assumptions(
            a_tpe, pb
        ):
            return True
        var a_rpe = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(a_pd, dm.arenas.types.type_type())
        )
        if solver.eval_ctx.assumptions.are_identical_under_assumptions(
            a_rpe, pb
        ):
            return True
        if dm.arenas.decls.has_signature(a_pd):
            var a_rpe_s = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(
                    a_pd, dm.arenas.decls.get_signature(a_pd).type_id
                )
            )
            if solver.eval_ctx.assumptions.are_identical_under_assumptions(
                a_rpe_s, pb
            ):
                return True
        # Sound evaluation of conditional `where`/`comptime if` `.select(...)`
        # assumptions in `a_pd`'s equivalence class (no wildcard True!).
        var a_cand_pes: List[ParamExprId] = [a_tpe, a_rpe]
        if dm.arenas.decls.has_signature(a_pd):
            a_cand_pes.append(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(
                        a_pd, dm.arenas.decls.get_signature(a_pd).type_id
                    )
                )
            )
        var a_roots = List[ParamExprId](capacity=len(a_cand_pes))
        for ci in range(len(a_cand_pes)):
            var cr = solver.eval_ctx.assumptions.find_eq_root(a_cand_pes[ci])
            if cr.is_valid():
                if Int(cr.raw) < len(dm.arenas.param_exprs.nodes):
                    if case .param_op(cr_op, _, _) = (
                        dm.arenas.param_exprs.nodes[Int(cr.raw)]
                    ):
                        if cr_op == ParamOpCode.select:
                            if _select_pe_matches_type_under_assumptions(
                                dm, solver, cr, b_rc, enc_decl, enc_type, depth
                            ):
                                return True
                a_roots.append(cr)
        var eq_keys_a = List[ParamExprId]()
        for eq_it in solver.eval_ctx.assumptions.eq_parent.items():
            eq_keys_a.append(eq_it.key)
        for ei in range(len(eq_keys_a)):
            var ek = eq_keys_a[ei]
            var er = solver.eval_ctx.assumptions.find_eq_root(ek)
            var matched_r = False
            for ri in range(len(a_roots)):
                if er == a_roots[ri]:
                    matched_r = True
                    break
            if (
                matched_r
                and ek.is_valid()
                and Int(ek.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .param_op(ek_op, _, _) = dm.arenas.param_exprs.nodes[
                    Int(ek.raw)
                ]:
                    if ek_op == ParamOpCode.select:
                        if _select_pe_matches_type_under_assumptions(
                            dm, solver, ek, b_rc, enc_decl, enc_type, depth
                        ):
                            return True
    var b_pd = _resolve_bare_rigid_param_decl(dm, b_rc, enc_decl, enc_type)
    if dm.arenas.decls.is_valid_id(b_pd):
        var b_pdt = dm.arenas.types.intern(TypeKind.param_decl_type(b_pd))
        var b_tpe = dm.arenas.param_exprs.make_type(b_pdt)
        if solver.eval_ctx.assumptions.are_identical_under_assumptions(
            pa, b_tpe
        ):
            return True
        var b_rpe = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(b_pd, dm.arenas.types.type_type())
        )
        if solver.eval_ctx.assumptions.are_identical_under_assumptions(
            pa, b_rpe
        ):
            return True
        if dm.arenas.decls.has_signature(b_pd):
            var b_rpe_s = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(
                    b_pd, dm.arenas.decls.get_signature(b_pd).type_id
                )
            )
            if solver.eval_ctx.assumptions.are_identical_under_assumptions(
                pa, b_rpe_s
            ):
                return True
        var b_cand_pes: List[ParamExprId] = [b_tpe, b_rpe]
        if dm.arenas.decls.has_signature(b_pd):
            b_cand_pes.append(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(
                        b_pd, dm.arenas.decls.get_signature(b_pd).type_id
                    )
                )
            )
        var b_roots = List[ParamExprId](capacity=len(b_cand_pes))
        for ci in range(len(b_cand_pes)):
            var cr = solver.eval_ctx.assumptions.find_eq_root(b_cand_pes[ci])
            if cr.is_valid():
                if Int(cr.raw) < len(dm.arenas.param_exprs.nodes):
                    if case .param_op(cr_op, _, _) = (
                        dm.arenas.param_exprs.nodes[Int(cr.raw)]
                    ):
                        if cr_op == ParamOpCode.select:
                            if _select_pe_matches_type_under_assumptions(
                                dm, solver, cr, a_rc, enc_decl, enc_type, depth
                            ):
                                return True
                b_roots.append(cr)
        var eq_keys_b = List[ParamExprId]()
        for eq_it in solver.eval_ctx.assumptions.eq_parent.items():
            eq_keys_b.append(eq_it.key)
        for ei in range(len(eq_keys_b)):
            var ek = eq_keys_b[ei]
            var er = solver.eval_ctx.assumptions.find_eq_root(ek)
            var matched_r = False
            for ri in range(len(b_roots)):
                if er == b_roots[ri]:
                    matched_r = True
                    break
            if (
                matched_r
                and ek.is_valid()
                and Int(ek.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .param_op(ek_op, _, _) = dm.arenas.param_exprs.nodes[
                    Int(ek.raw)
                ]:
                    if ek_op == ParamOpCode.select:
                        if _select_pe_matches_type_under_assumptions(
                            dm, solver, ek, a_rc, enc_decl, enc_type, depth
                        ):
                            return True
    return False


def _resolve_bare_rigid_param_decl(
    dm: DeclMaterializer,
    rc: TypeId,
    enc_decl: DeclId,
    enc_type: DeclId,
) -> DeclId:
    """Resolves a bare `param_decl_type` / `param_index_type` to its `param_decl` `DeclId`.
    """
    if not rc.is_valid() or Int(rc.raw) >= Int(dm.arenas.types.count()):
        return DeclId.INVALID
    var pd = DeclId.INVALID
    match dm.arenas.types.get(rc).kind:
        case .param_decl_type(d):
            pd = d
        case .param_index_type(depth, idx):
            var owner = enc_decl if depth == 0 else (
                enc_type if depth == 1 else DeclId.INVALID
            )
            if dm.arenas.decls.is_valid_id(
                owner
            ) and dm.arenas.decls.has_signature(owner):
                var pds = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(owner).param_decls
                )
                if Int(idx) < len(pds):
                    pd = pds[Int(idx)]
        case _:
            return DeclId.INVALID
    if (
        dm.arenas.decls.is_valid_id(pd)
        and dm.arenas.decls.get_entry(pd).kind == DeclKind.param_decl
    ):
        return pd
    return DeclId.INVALID


def _is_bare_std_anytype_param(dm: DeclMaterializer, pd: DeclId) -> Bool:
    if not dm.arenas.decls.is_valid_id(pd) or not dm.arenas.decls.has_signature(
        pd
    ):
        return False
    var pt = pre_align_param(
        dm.arenas.decls.get_signature(pd).type_id, dm.arenas.types
    )
    if not pt.is_valid() or Int(pt.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .meta_type(m_in) = dm.arenas.types.get(pt).kind:
        pt = pre_align_param(m_in, dm.arenas.types)
    if not pt.is_valid() or Int(pt.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .trait_type(tref) = dm.arenas.types.get(pt).kind:
        if tref.is_valid() and Int(tref.raw) < Int(dm.arenas.traits.count()):
            var td = unwrap_import_decl_fast(
                dm, dm.arenas.traits.get(tref).decl
            )
            return dm.arenas.std_symbols.has_trait_bit(
                td, StdSymbols.TRAIT_BIT_ANY_TYPE
            )
    return False


def _rigid_param_is_variadic_or_trait_self(
    dm: DeclMaterializer,
    pd: DeclId,
    enc_type: DeclId,
) -> Bool:
    if not dm.arenas.decls.is_valid_id(pd):
        return True
    var pe = dm.arenas.decls.get_entry(pd).copy()
    var pnm = dm.arenas.interner.resolve_ref(pe.name_sym)
    if (
        pe.name_sym == StringInterner.SYM_SELF_TYPE or pnm == "_Self"
    ) and dm.arenas.decls.is_valid_id(enc_type):
        if dm.arenas.decls.get_entry(enc_type).kind == DeclKind.trait_decl:
            return True
    if dm.arenas.decls.has_signature(pd):
        var btid_c = pre_align_param(
            dm.arenas.decls.get_signature(pd).type_id, dm.arenas.types
        )
        if btid_c.is_valid() and Int(btid_c.raw) < Int(dm.arenas.types.count()):
            if case .param_list_type(_) = dm.arenas.types.get(btid_c).kind:
                return True
    var pd_par = pe.parent_decl
    if dm.arenas.decls.is_valid_id(pd_par) and dm.arenas.decls.has_signature(
        pd_par
    ):
        var par_pds = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(pd_par).param_decls
        )
        var par_pspecs = dm.arenas.types.fn_param_slice_view(
            dm.arenas.decls.get_param_specs(pd_par)
        )
        for pi in range(min(len(par_pds), len(par_pspecs))):
            if par_pds[pi] == pd and (
                par_pspecs[pi].passing == PassingKind.variadic_types
                or par_pspecs[pi].passing == PassingKind.variadic_vals
            ):
                return True
    return False


def _rigid_param_bound_has_implicit_ctor(
    dm: DeclMaterializer,
    exp_rc: TypeId,
    enc_decl: DeclId,
    enc_type: DeclId,
) -> Bool:
    """Returns True if a rigid type parameter's trait bound declares a non-copy
    `@implicit def __init__` that could accept a concrete value."""
    var pd = DeclId.INVALID
    match dm.arenas.types.get(exp_rc).kind:
        case .param_decl_type(d):
            pd = d
        case .param_index_type(depth, idx):
            var owner = enc_decl if depth == 0 else enc_type
            if dm.arenas.decls.is_valid_id(
                owner
            ) and dm.arenas.decls.has_signature(owner):
                var pds = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(owner).param_decls
                )
                if Int(idx) < len(pds):
                    pd = pds[Int(idx)]
        case _:
            return False
    if not dm.arenas.decls.is_valid_id(pd) or not dm.arenas.decls.has_signature(
        pd
    ):
        return False
    var btid = dm.arenas.decls.get_signature(pd).type_id
    var btid_c = pre_align_param(btid, dm.arenas.types)
    if btid_c.is_valid() and Int(btid_c.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(btid_c).kind:
            case .param_list_type(_):
                return True
            case _:
                pass
    var pd_par = dm.arenas.decls.get_entry(pd).parent_decl
    if dm.arenas.decls.is_valid_id(pd_par) and dm.arenas.decls.has_signature(
        pd_par
    ):
        var par_pds = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(pd_par).param_decls
        )
        var par_pspecs = dm.arenas.types.fn_param_slice_view(
            dm.arenas.decls.get_param_specs(pd_par)
        )
        for pi in range(min(len(par_pds), len(par_pspecs))):
            if par_pds[pi] == pd and (
                par_pspecs[pi].passing == PassingKind.variadic_types
                or par_pspecs[pi].passing == PassingKind.variadic_vals
            ):
                return True
    var tdecls = collect_trait_bound_decl_targets(dm.arenas, btid)
    for ti in range(len(tdecls)):
        var td = unwrap_import_decl_fast(dm, tdecls[ti])
        if not dm.arenas.decls.is_valid_id(
            td
        ) or not dm.arenas.decls.has_signature(td):
            continue
        var ms = dm.arenas.decls.get_signature(td).members_scope
        if not ms.is_valid():
            continue
        var inits = dm.arenas.scopes.lookup_local(ms, StringInterner.SYM_INIT)
        for ii in range(len(inits)):
            var id_d = unwrap_import_decl_fast(dm, inits[ii])
            if not dm.arenas.decls.is_valid_id(
                id_d
            ) or not dm.arenas.decls.has_signature(id_d):
                continue
            var ft = pre_align_param(
                dm.arenas.decls.get_signature(id_d).type_id, dm.arenas.types
            )
            if case .some(u) = _unpack_fn_or_generator_sig(dm.arenas.types, ft):
                var md = dm.arenas.types.fn_metadata(u[3])
                if md.is_implicit:
                    var av = dm.arenas.types.fn_param_slice_view(u[1])
                    if len(av) >= 2 and av[1].passing != PassingKind.kw_only:
                        return True
    return False
