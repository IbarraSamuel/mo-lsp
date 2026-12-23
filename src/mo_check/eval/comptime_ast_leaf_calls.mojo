"""Phase 4 comptime AST leaf call, attr_ref, origin-ref validation, and fallback evaluators."""

from std.collections import (
    ImmSpan,
    List,
    Optional,
)
from std.memory import bitcast
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclEntry, DeclKind, DeclSignature
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ParamExprId,
    ScopeId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.interner import StringInterner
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
    resolve_mlir_primitive_type,
)
from mo_check.loader.bridge_types import (
    is_builtin_type_of_callee,
    unwrap_import_decl_cached,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import AstMagicKind, AstParamSpec, AstPassingKind
from .assumptions import (
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    PendingDiag,
)
from .comptime_ffi import (
    ComptimeFFIPolicy,
    FFIArgKind,
    FFIArgValue,
    _is_allowed_builtin_extern,
    _is_asyncrt_extern,
    classify_ffi_arg_type,
    classify_ffi_pvalue,
    classify_ffi_type_name,
    invoke_ffi_from_libs,
)
from .comptime_mem import (
    MemoryKind,
    materialize_pvalue,
)
from .stage1_fold import (
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)
from .variadics import (
    eval_param_list_reverse,
    eval_param_list_size,
)
from .comptime_core import (
    ComptimeCFContext,
    ComptimeEvalDispatch,
    _ActiveAliasInstKey,
    _CT_LIST_BLOB_TAG,
    _extract_ast_string,
    _infer_pvalue_type_id,
    _is_scalar_float_type,
    _is_scalar_int_or_bool_type,
    _lookup_self_attr_hits,
    _lookup_std_decl_by_name,
    _record_opaque_rt_expr,
    _try_eval_some_trait_type_of_attr,
    _unwrap_dtype_from_param_expr,
    _unwrap_import_decl,
    _unwrap_int_from_param_expr,
    _unwrap_ref_and_canon,
    _wrap_outer_bound_gen_pval,
    lookup_module_member_in_comptime,
)
from .comptime_source_alias import find_unbound_outer_param_in_member_alias
from .comptime_params_where import (
    _discharge_struct_where_constraints,
    _eval_defines_call,
    _eval_reflect_ast_call,
    _is_pop_float_literal_type,
    _substitute_field_type,
)
from .comptime_type_resolve import (
    _disambiguate_comptime_fn_candidates,
    _is_runtime_var_expr,
    _is_staticmethod_fn_decl,
    _ResolvedAttrCallee,
    _resolve_attr_callee,
    _resolve_type_of_expr,
    _select_fn_candidate,
    _select_fn_candidates,
    _should_scan_static_receiver,
    _unwrap_std_float_literal_pvalue,
)
from .comptime_param_lists import (
    _eval_param_list_member_op,
    _eval_param_list_static_op,
    _extract_param_list_elem_tid_from_base,
    _instantiate_if_param_list_type_val,
    _is_param_list_member_op_name,
    _is_param_list_static_op_name,
    _is_typelist_or_paramlist_struct,
    _unwrap_param_list_pvalue,
    _wrap_param_list_as_type_val,
)
from .comptime_mat_scan import (
    _scan_comptime_cond_for_runtime_value,
    _struct_type_name,
)
from .comptime_mojoc_eval import _eval_comptime_fn_call


def _validate_ct_ref_origin_expr(
    file_id: FileId,
    ast_idx: UInt32,
    orig_e: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
    depth: Int = 0,
) -> Optional[DiagId]:
    if (
        depth > 12
        or not orig_e.is_valid()
        or Int(ast_idx) >= len(dm.files.asts)
    ):
        return None
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(orig_e)
    if not u.is_valid():
        return None
    var node = dm.files.asts[Int(ast_idx)].get_expr(u)
    match node.kind:
        case .decl_ref(sym, _):
            if sym == 0 or sym == StringInterner.SYM_WILDCARD:
                return None
            var nm = dm.arenas.interner.resolve_ref(sym)
            var ok_sym = StdSymbols.classify_sym(sym, dm.arenas.interner)[0]
            if (
                sym == StringInterner.SYM_MUT
                or nm == "imm"
                or nm == "immut"
                or sym == StringInterner.SYM_WILDCARD
                or sym == StringInterner.SYM_SELF_TYPE
                or sym == StringInterner.SYM_SELF
                or sym == StringInterner.SYM_ORIGIN
                or StdSymbols.is_origin_kind(ok_sym)
                or sym == StringInterner.SYM_ORIGIN_OF
                or sym == StringInterner.SYM_DUNDER_ORIGIN_OF
            ):
                return None
            if ctx.lookup_local(sym).__bool__():
                return None
            if sym in cf_ctx.exec.runtime_arg_syms:
                return None
            if (
                scope.is_valid()
                and len(dm.arenas.scopes.lookup_lexical(scope, sym)) > 0
            ):
                return None
            if len(dm.lookup_prelude_symbol(diag, sym)) > 0:
                return None
            var sp = node.span if node.span.file.is_valid() else eff_site
            return ctx._emit_diag(
                diag,
                "undeclared-identifier",
                sp,
                String("use of unknown declaration '", nm, "'"),
            )
        case .tuple_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var elems = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                elems.append(ev[i])
            for i in range(len(elems)):
                var err = _validate_ct_ref_origin_expr(
                    file_id,
                    ast_idx,
                    elems[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    depth + 1,
                )
                if err:
                    return err
            return None
        case .attr_ref(base_e, _, _):
            return _validate_ct_ref_origin_expr(
                file_id,
                ast_idx,
                base_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                depth + 1,
            )
        case _:
            return None


def _pvalues_list_eq(a: List[PValue], b: List[PValue]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _hash_alias_cycle_key(
    gd: DeclId, env_sig: UInt64, g_vals: List[PValue]
) -> UInt64:
    var h: UInt64 = 14695981039346656037
    h = (h ^ UInt64(gd.raw)) * 1099511628211
    h = (h ^ env_sig) * 1099511628211
    h = (h ^ UInt64(len(g_vals))) * 1099511628211
    for i in range(len(g_vals)):
        h = (h ^ UInt64(hash(g_vals[i]))) * 1099511628211
    return h


def _remove_active_alias_inst_key(
    mut cf_ctx: ComptimeCFContext,
    cyc_h: UInt64,
    gd: DeclId,
    env_sig: UInt64,
    g_vals: List[PValue],
):
    if case .some(bucket) = cf_ctx.recursion.active_alias_inst_keys.find(cyc_h):
        var nb = bucket.copy()
        var ri = len(nb) - 1
        while ri >= 0:
            if (
                nb[ri].gd == gd
                and nb[ri].env_sig == env_sig
                and _pvalues_list_eq(nb[ri].args, g_vals)
            ):
                _ = nb.pop(ri)
                break
            ri -= 1
        if len(nb) == 0:
            _ = cf_ctx.recursion.active_alias_inst_keys.pop(
                cyc_h, default=List[_ActiveAliasInstKey]()
            )
        else:
            cf_ctx.recursion.active_alias_inst_keys[cyc_h] = nb^


def _advance_fn_type_dag_idx(
    start_idx: Int,
    exprs: List[ExprId],
    kws: List[UInt32],
    bools: List[Bool],
    mut vals: List[PValue],
    mut dm: DeclMaterializer,
    mut ctx: EvalContext,
) -> Int:
    var next_fi = start_idx
    while next_fi < len(exprs) and not exprs[next_fi].is_valid():
        vals.append(PValue.none_val())
        var bsym = kws[next_fi]
        if bsym != 0 and bsym != StringInterner.SYM_WILDCARD:
            ctx.bind_local(
                bsym,
                PValue.type_val(dm.arenas.types.type_type()) if bools[
                    next_fi
                ] else PValue.none_val(),
            )
        next_fi += 1
    return next_fi


def _prepare_fn_type_dag_exprs[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    fsig_idx: UInt32,
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> Tuple[Optional[DiagId], List[ExprId], List[UInt32], List[Bool]]:
    """Prepares flattened AST sub-expressions `(params, args, ret, err)` for
    iterative DAG evaluation of `ExprKind.fn_type(fsig_idx)` in O(1) C-stack."""
    var fsig = dm.files.asts[Int(ast_idx)].get_fn_sig(fsig_idx)
    var pv_ast = dm.files.asts[Int(ast_idx)].view_params(fsig.params)
    var p_specs_ast = List[AstParamSpec](capacity=len(pv_ast))
    for pi in range(len(pv_ast)):
        p_specs_ast.append(pv_ast[pi])
    var av_ast = dm.files.asts[Int(ast_idx)].view_params(fsig.args)
    var a_specs_ast = List[AstParamSpec](capacity=len(av_ast))
    for ai in range(len(av_ast)):
        a_specs_ast.append(av_ast[ai])
    var ret_e = fsig.return_type
    var err_e = fsig.error_type if fsig.is_raising else ExprId.INVALID
    var n_tot = len(p_specs_ast) + len(a_specs_ast) + 2
    var exprs = List[ExprId](capacity=n_tot)
    var syms = List[UInt32](capacity=n_tot)
    var is_param = List[Bool](capacity=n_tot)
    for pi in range(len(p_specs_ast)):
        if p_specs_ast[pi].ref_origin_expr.is_valid():
            if case .some(po_did) = _validate_ct_ref_origin_expr(
                file_id,
                ast_idx,
                p_specs_ast[pi].ref_origin_expr,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            ):
                return (Optional[DiagId](po_did), exprs^, syms^, is_param^)
        exprs.append(p_specs_ast[pi].type_expr)
        syms.append(p_specs_ast[pi].name_sym)
        is_param.append(True)
    for ai in range(len(a_specs_ast)):
        if a_specs_ast[ai].ref_origin_expr.is_valid():
            if case .some(ao_did) = _validate_ct_ref_origin_expr(
                file_id,
                ast_idx,
                a_specs_ast[ai].ref_origin_expr,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            ):
                return (Optional[DiagId](ao_did), exprs^, syms^, is_param^)
        exprs.append(a_specs_ast[ai].type_expr)
        syms.append(a_specs_ast[ai].name_sym)
        is_param.append(False)
    exprs.append(ret_e)
    syms.append(0)
    is_param.append(False)
    exprs.append(err_e)
    syms.append(0)
    is_param.append(False)
    return (None, exprs^, syms^, is_param^)


def _map_ast_passing_kind_ct(p: AstPassingKind) -> PassingKind:
    match p:
        case .infer_only:
            return PassingKind.infer_only
        case .pos_only:
            return PassingKind.pos_only
        case .pos_or_kw:
            return PassingKind.pos_or_kw
        case .kw_only:
            return PassingKind.kw_only
        case .variadic_pos:
            return PassingKind.variadic_vals
        case .variadic_pack:
            return PassingKind.variadic_types
        case .variadic_kw:
            return PassingKind.variadic_kw


def _extract_tid_from_ct_pe(
    pe: ParamExprId, mut dm: DeclMaterializer, depth: Int = 0
) -> TypeId:
    if (
        depth > 8
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return TypeId.INVALID
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.type_val(tv)) | .value(.singleton_val(tv)) | .type_param(
            tv, _
        ):
            return tv
        case .value(.struct_val(st_tid, _)):
            return st_tid
        case .value(.param_list_val(et, _)):
            return dm.arenas.types.intern(TypeKind.param_list_type(et))
        case .value(.symbolic_param_expr(inner)) | .unpacked(inner) | .upcast(
            inner, _
        ) | .downcast(inner, _):
            var inner_c = inner
            return _extract_tid_from_ct_pe(inner_c, dm, depth + 1)
        case .param_decl_ref(pd, _):
            return dm.arenas.types.intern(TypeKind.param_decl_type(pd))
        case .param_index_ref(d, idx, _):
            return dm.arenas.types.intern(TypeKind.param_index_type(d, idx))
        case _:
            return TypeId.INVALID


def _extract_tid_from_ct_fn_pval(
    pv: PValue, mut dm: DeclMaterializer
) -> TypeId:
    match pv:
        case .type_val(tv) | .singleton_val(tv):
            return tv
        case .struct_val(st_tid, _):
            return st_tid
        case .param_list_val(et, _):
            return dm.arenas.types.intern(TypeKind.param_list_type(et))
        case .symbolic_param_expr(spe):
            var spe_c = spe
            return _extract_tid_from_ct_pe(spe_c, dm)
        case _:
            return TypeId.INVALID


def _finish_fn_type_dag_from_vals(
    file_id: FileId,
    ast_idx: UInt32,
    scope: ScopeId,
    fsig_idx: UInt32,
    vals: List[PValue],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> EvalResult:
    """Interns `TypeKind.fn_type` from iteratively evaluated sub-expression PValues.
    """
    var fsig = dm.files.asts[Int(ast_idx)].get_fn_sig(fsig_idx)
    var pv_ast = dm.files.asts[Int(ast_idx)].view_params(fsig.params)
    var p_specs_ast = List[AstParamSpec](capacity=len(pv_ast))
    for pi in range(len(pv_ast)):
        p_specs_ast.append(pv_ast[pi])
    var av_ast = dm.files.asts[Int(ast_idx)].view_params(fsig.args)
    var a_specs_ast = List[AstParamSpec](capacity=len(av_ast))
    for ai in range(len(av_ast)):
        a_specs_ast.append(av_ast[ai])
    var fs_is_raising = fsig.is_raising
    var fs_is_thin = fsig.is_thin
    var fs_is_async = fsig.is_async
    var fs_is_c_abi = (
        fsig.abi_sym != 0
        and dm.arenas.interner.resolve_ref(fsig.abi_sym) == "C"
    )
    var np = len(p_specs_ast)
    var na = len(a_specs_ast)
    var fn_param_specs = List[FnParamSpec](capacity=np)
    for pi in range(np):
        var pt_id = dm.arenas.types.type_type()
        if pi < len(vals):
            var extracted_pt = _extract_tid_from_ct_fn_pval(vals[pi], dm)
            if extracted_pt.is_valid():
                pt_id = extracted_pt
        fn_param_specs.append(
            FnParamSpec(
                p_specs_ast[pi].name_sym,
                pt_id,
                ArgConvention.comptime_param,
                _map_ast_passing_kind_ct(p_specs_ast[pi].passing),
                p_specs_ast[pi].default_expr.is_valid(),
                ParamExprId.INVALID,
            )
        )
    var fn_arg_specs = List[FnParamSpec](capacity=na)
    for ai in range(na):
        var at_id = dm.arenas.types.type_type()
        var vi = np + ai
        if vi < len(vals):
            var extracted_at = _extract_tid_from_ct_fn_pval(vals[vi], dm)
            if extracted_at.is_valid():
                at_id = extracted_at
        var a_conv: ArgConvention
        match a_specs_ast[ai].convention:
            case .mut:
                a_conv = ArgConvention.mut
            case .owned_var:
                a_conv = ArgConvention.owned_var
            case .out:
                a_conv = ArgConvention.out
            case .deinit_arg:
                a_conv = ArgConvention.deinit_arg
            case .ref_arg:
                a_conv = ArgConvention.ref_arg
            case _:
                a_conv = ArgConvention.imm
        fn_arg_specs.append(
            FnParamSpec(
                a_specs_ast[ai].name_sym,
                at_id,
                a_conv,
                _map_ast_passing_kind_ct(a_specs_ast[ai].passing),
                a_specs_ast[ai].default_expr.is_valid(),
                ParamExprId.INVALID,
            )
        )
    var fn_ret_t = dm.arenas.types.none_type()
    var ret_vi = np + na
    if fsig.return_type.is_valid() and ret_vi < len(vals):
        var extracted_rt = _extract_tid_from_ct_fn_pval(vals[ret_vi], dm)
        if extracted_rt.is_valid():
            fn_ret_t = extracted_rt
    var fn_err_t = TypeId.INVALID
    var err_vi = np + na + 1
    if fs_is_raising:
        if fsig.error_type.is_valid() and err_vi < len(vals):
            var extracted_et = _extract_tid_from_ct_fn_pval(vals[err_vi], dm)
            if extracted_et.is_valid():
                fn_err_t = extracted_et
        else:
            fn_err_t = dm.arenas.types.intern(
                TypeKind.mlir_deferred_type(
                    dm.arenas.interner.intern(
                        StdSymbols.canonical_name(StdSymbolKind.error)
                    )
                )
            )
    var empty_arg_decls = List[DeclId]()
    var fn_acc_res = dm.lower_and_validate_access_sets(
        diag,
        file_id,
        Int(ast_idx),
        scope,
        DeclId.INVALID,
        DeclId.INVALID,
        fn_param_specs,
        fn_arg_specs,
        empty_arg_decls,
        fsig.access_specs,
        emit_diags=False,
    )
    var fn_meta = FnMetadata(
        fs_is_raising,
        fn_err_t,
        False,
        False,
        False,
        fs_is_c_abi,
        fs_is_thin,
        fs_is_async,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
        fsig.nested_origin_access,
        fn_acc_res[0],
    )
    var fn_midx = dm.arenas.types.intern_fn_metadata(fn_meta)
    var fn_pspan = dm.arenas.types.intern_fn_param_slice(
        ImmSpan(fn_param_specs)
    )
    var fn_aspan = dm.arenas.types.intern_fn_param_slice(ImmSpan(fn_arg_specs))
    var fn_tid = dm.arenas.types.intern(
        TypeKind.fn_type(fn_pspan, fn_aspan, fn_ret_t, fn_midx)
    )
    return EvalResult.ok(PValue.type_val(fn_tid))


def _eval_comptime_ast_expr_fallback[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    cur: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
    require_comptime: Bool,
) -> EvalResult:
    # Evaluate AST `fn_type` (`def(A) -> R`) genuinely so unknown arg/ret types diagnose!
    if cur.is_valid() and Int(ast_idx) < len(dm.files.asts):
        var cu_ft = dm.files.asts[Int(ast_idx)].unwrap_parens(cur)
        if cu_ft.is_valid():
            if case .fn_type(fsig_idx) = (
                dm.files.asts[Int(ast_idx)].get_expr(cu_ft).kind
            ):
                var fsig = dm.files.asts[Int(ast_idx)].get_fn_sig(fsig_idx)
                var pv_ast = dm.files.asts[Int(ast_idx)].view_params(
                    fsig.params
                )
                var p_specs_ast = List[AstParamSpec](capacity=len(pv_ast))
                for pi in range(len(pv_ast)):
                    p_specs_ast.append(pv_ast[pi])
                var av_ast = dm.files.asts[Int(ast_idx)].view_params(fsig.args)
                var a_specs_ast = List[AstParamSpec](capacity=len(av_ast))
                for ai in range(len(av_ast)):
                    a_specs_ast.append(av_ast[ai])
                var ret_e = fsig.return_type
                var fs_is_raising = fsig.is_raising
                var fs_is_thin = fsig.is_thin
                var fs_is_async = fsig.is_async
                var fs_is_c_abi = (
                    fsig.abi_sym != 0
                    and dm.arenas.interner.resolve_ref(fsig.abi_sym) == "C"
                )
                var ft_frame = ctx.push_frame()
                var fn_param_specs = List[FnParamSpec](
                    capacity=len(p_specs_ast)
                )
                for pi in range(len(p_specs_ast)):
                    var pt_id = dm.arenas.types.type_type()
                    if p_specs_ast[pi].ref_origin_expr.is_valid():
                        if case .some(po_did) = _validate_ct_ref_origin_expr(
                            file_id,
                            ast_idx,
                            p_specs_ast[pi].ref_origin_expr,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                        ):
                            ctx.pop_frame(ft_frame)
                            return EvalResult.failed(po_did)
                    if p_specs_ast[pi].type_expr.is_valid():
                        var p_er = H.eval_comptime_ast_expr(
                            file_id,
                            ast_idx,
                            p_specs_ast[pi].type_expr,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            require_comptime=require_comptime,
                            is_unevaluated=not require_comptime,
                        )
                        if p_er.kind == EvalOutcomeKind.error_poisoned:
                            ctx.pop_frame(ft_frame)
                            return p_er^
                        if case .type_val(tv) = p_er.value:
                            pt_id = tv
                        elif case .singleton_val(tv) = p_er.value:
                            pt_id = tv
                    var psym = p_specs_ast[pi].name_sym
                    if psym != 0 and psym != StringInterner.SYM_WILDCARD:
                        ctx.bind_local(
                            psym,
                            PValue.type_val(dm.arenas.types.type_type()),
                        )
                    fn_param_specs.append(
                        FnParamSpec(
                            psym,
                            pt_id,
                            ArgConvention.comptime_param,
                            PassingKind.pos_or_kw,
                            p_specs_ast[pi].default_expr.is_valid(),
                            ParamExprId.INVALID,
                        )
                    )
                var fn_arg_specs = List[FnParamSpec](capacity=len(a_specs_ast))
                for ai in range(len(a_specs_ast)):
                    var at_id = dm.arenas.types.type_type()
                    if a_specs_ast[ai].ref_origin_expr.is_valid():
                        if case .some(ao_did) = _validate_ct_ref_origin_expr(
                            file_id,
                            ast_idx,
                            a_specs_ast[ai].ref_origin_expr,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                        ):
                            ctx.pop_frame(ft_frame)
                            return EvalResult.failed(ao_did)
                    if a_specs_ast[ai].type_expr.is_valid():
                        var a_er = H.eval_comptime_ast_expr(
                            file_id,
                            ast_idx,
                            a_specs_ast[ai].type_expr,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            require_comptime=require_comptime,
                            is_unevaluated=not require_comptime,
                        )
                        if a_er.kind == EvalOutcomeKind.error_poisoned:
                            ctx.pop_frame(ft_frame)
                            return a_er^
                        if case .type_val(tv) = a_er.value:
                            at_id = tv
                        elif case .singleton_val(tv) = a_er.value:
                            at_id = tv
                    var a_conv: ArgConvention
                    match a_specs_ast[ai].convention:
                        case .mut:
                            a_conv = ArgConvention.mut
                        case .owned_var:
                            a_conv = ArgConvention.owned_var
                        case .out:
                            a_conv = ArgConvention.out
                        case .deinit_arg:
                            a_conv = ArgConvention.deinit_arg
                        case .ref_arg:
                            a_conv = ArgConvention.ref_arg
                        case _:
                            a_conv = ArgConvention.imm
                    var asym = a_specs_ast[ai].name_sym
                    if asym != 0 and asym != StringInterner.SYM_WILDCARD:
                        ctx.bind_local(asym, PValue.none_val())
                    fn_arg_specs.append(
                        FnParamSpec(
                            asym,
                            at_id,
                            a_conv,
                            PassingKind.pos_or_kw,
                            a_specs_ast[ai].default_expr.is_valid(),
                            ParamExprId.INVALID,
                        )
                    )
                var fn_ret_t = dm.arenas.types.none_type()
                if ret_e.is_valid():
                    var r_er = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        ret_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime=require_comptime,
                        is_unevaluated=not require_comptime,
                    )
                    if r_er.kind == EvalOutcomeKind.error_poisoned:
                        ctx.pop_frame(ft_frame)
                        return r_er^
                    if case .type_val(tv) = r_er.value:
                        fn_ret_t = tv
                    elif case .singleton_val(tv) = r_er.value:
                        fn_ret_t = tv
                var fn_err_t = TypeId.INVALID
                if fs_is_raising:
                    if fsig.error_type.is_valid():
                        var e_er = H.eval_comptime_ast_expr(
                            file_id,
                            ast_idx,
                            fsig.error_type,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            require_comptime=require_comptime,
                            is_unevaluated=not require_comptime,
                        )
                        if e_er.kind == EvalOutcomeKind.error_poisoned:
                            ctx.pop_frame(ft_frame)
                            return e_er^
                        if case .type_val(tv) = e_er.value:
                            fn_err_t = tv
                        elif case .singleton_val(tv) = e_er.value:
                            fn_err_t = tv
                    else:
                        fn_err_t = dm.arenas.types.intern(
                            TypeKind.mlir_deferred_type(
                                dm.arenas.interner.intern(
                                    StdSymbols.canonical_name(
                                        StdSymbolKind.error
                                    )
                                )
                            )
                        )
                ctx.pop_frame(ft_frame)
                var empty_arg_decls2 = List[DeclId]()
                var fn_acc_res = dm.lower_and_validate_access_sets(
                    diag,
                    file_id,
                    Int(ast_idx),
                    scope,
                    DeclId.INVALID,
                    DeclId.INVALID,
                    fn_param_specs,
                    fn_arg_specs,
                    empty_arg_decls2,
                    fsig.access_specs,
                    emit_diags=False,
                )
                var fn_meta = FnMetadata(
                    fs_is_raising,
                    fn_err_t,
                    False,
                    False,
                    False,
                    fs_is_c_abi,
                    fs_is_thin,
                    fs_is_async,
                    0,
                    SliceSpan.EMPTY,
                    False,
                    -1,
                    False,
                    SliceSpan.EMPTY,
                    fsig.nested_origin_access,
                    fn_acc_res[0],
                )
                var fn_midx = dm.arenas.types.intern_fn_metadata(fn_meta)
                var fn_pspan = dm.arenas.types.intern_fn_param_slice(
                    ImmSpan(fn_param_specs)
                )
                var fn_aspan = dm.arenas.types.intern_fn_param_slice(
                    ImmSpan(fn_arg_specs)
                )
                var fn_tid = dm.arenas.types.intern(
                    TypeKind.fn_type(fn_pspan, fn_aspan, fn_ret_t, fn_midx)
                )
                return EvalResult.ok(PValue.type_val(fn_tid))

    # Fallback: lower to ParamExprId if possible; otherwise remain conservatively symbolic
    try:
        var lres = dm._lower_ast_to_param_expr(
            diag, file_id, ast_idx, cur, scope, eff_site
        )
        if lres[1]:
            return EvalResult.failed(lres[1].value())
        if lres[0].is_valid():
            return eval_param_expr_with_inliner(
                lres[0],
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cf_ctx.memo.inliner,
                diag,
                eff_site,
                emit_div_zero_error=require_comptime,
            )
    except err:
        var did = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            eff_site,
            String(err),
        )
        return EvalResult.failed(did)

    cf_ctx.exec.next_opaque_fallback_id += 1
    var opaque_tid = dm.arenas.types.non_struct_type()
    var opq_pid = dm.arenas.param_exprs.intern(
        ParamExprNode.quote_node(
            dm.arenas.param_exprs.make_int(
                Int64(cf_ctx.exec.next_opaque_fallback_id), opaque_tid
            )
        )
    )
    dm.arenas.param_exprs.mark_may_be_float(opq_pid)
    return EvalResult.ok(PValue.symbolic_param_expr(opq_pid))


@inline(.never)
def _eval_leaf_attr_pre_and_base[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    base_e: ExprId,
    msym: UInt32,
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var bu0 = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
    if bu0.is_valid():
        var bkind0 = dm.files.asts[Int(ast_idx)].get_expr(bu0).kind
        var is_self0 = False
        if case .decl_ref(bsym0, _) = bkind0:
            if bsym0 == StringInterner.SYM_MLIR_TYPE:
                var attr_str = String(dm.arenas.interner.resolve_ref(msym))
                if case .some(mtid) = resolve_mlir_primitive_type(
                    attr_str, dm.arenas.types, dm.arenas.interner
                ):
                    return EvalResult.ok(PValue.type_val(mtid))
                var did = ctx._emit_diag(
                    diag,
                    "invalid-mlir-type",
                    eff_site,
                    "invalid MLIR type: " + attr_str,
                )
                return EvalResult.failed(did)
            elif bsym0 == StringInterner.SYM_SELF_TYPE:
                is_self0 = True
        elif case .self_type_lit() = bkind0:
            is_self0 = True
        if is_self0:
            var self_h_leaf = _lookup_self_attr_hits(
                dm, diag, cf_ctx, scope, msym, eff_site
            )
            if self_h_leaf[1].byte_length() > 0:
                var did = ctx._emit_diag(
                    diag,
                    "decl-materialization-error",
                    eff_site,
                    self_h_leaf[1],
                )
                return EvalResult.failed(did)
            var mhits0 = self_h_leaf[0].copy()
            if len(mhits0) > 0:
                var md0 = _unwrap_import_decl(dm, diag, mhits0[0], eff_site)
                var me0 = dm.arenas.decls.get_entry(md0).copy()
                if me0.is_erroneous:
                    return EvalResult.failed(me0.primary_diag)
                if me0.kind == DeclKind.param_decl:
                    if case .some(bv) = ctx.lookup_decl(md0):
                        return EvalResult.ok(bv)
                    if case .some(lv) = ctx.lookup_local(msym):
                        return EvalResult.ok(lv)
                    var ptid = dm.arenas.decls.get_signature(
                        md0
                    ).type_id if dm.arenas.decls.has_signature(
                        md0
                    ) else dm.arenas.types.type_type()
                    return EvalResult.ok(
                        PValue.symbolic_param_expr(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(md0, ptid)
                            )
                        )
                    )
                if me0.kind == DeclKind.alias_decl:
                    return H.eval_alias_decl_value(
                        md0, dm, diag, ctx, cf_ctx, eff_site
                    )
    var pre_bt_opt: Optional[TypeId] = None
    if not require_comptime and is_unevaluated:
        var bu_pre = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
        if bu_pre.is_valid():
            if case .call(_, _) | .if_else(_, _, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(bu_pre).kind
            ):
                if case .some(ctid_pre) = _resolve_type_of_expr[H](
                    file_id,
                    ast_idx,
                    bu_pre,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                ):
                    var u_pre = _unwrap_ref_and_canon(ctid_pre, dm)
                    if (
                        u_pre.is_valid()
                        and u_pre != dm.arenas.types.type_type()
                    ):
                        pre_bt_opt = u_pre
    var br = EvalResult.ok(
        PValue.type_val(pre_bt_opt.value())
    ) if pre_bt_opt else H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        base_e,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=False,
        is_unevaluated=True,
    )
    if br.kind == EvalOutcomeKind.error_poisoned:
        return br^
    handled = False
    return br^


@inline(.never)
def _eval_leaf_attr_resolve_base[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    base_e: ExprId,
    msym: UInt32,
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    br_val: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut bt_opt: Optional[TypeId],
    mut is_rt_var_base: Bool,
    mut is_type_of_base: Bool,
    mut is_confirmed_rt_base: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if (
        msym == StringInterner.SYM_LENGTH
        or msym == StringInterner.SYM_SIZE
        or msym == StringInterner.SYM_REVERSE
        or msym == StringInterner.SYM_VALUES
    ):
        if case .some(pl_unw) = _unwrap_param_list_pvalue(br_val, dm, cf_ctx):
            if msym == StringInterner.SYM_VALUES:
                return EvalResult.ok(pl_unw[0])
            if msym == StringInterner.SYM_REVERSE:
                var src_eid = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, pl_unw[0]
                )
                var rev_elem_tid = _extract_param_list_elem_tid_from_base(
                    br_val, pl_unw[0], pl_unw[1], dm
                )
                return _wrap_param_list_as_type_val(
                    eval_param_list_reverse(
                        src_eid,
                        ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        cf_ctx.memo.inliner,
                        diag,
                        eff_site,
                    ),
                    pl_unw[1],
                    rev_elem_tid,
                    dm,
                    diag,
                    scope,
                    eff_site,
                )
            if case .param_list_val(_, espan) = pl_unw[0]:
                return EvalResult.ok(
                    PValue.int_val(Int64(espan.count), int_tid)
                )
            var spe = _pvalue_to_param_expr(dm.arenas.param_exprs, pl_unw[0])
            return eval_param_list_size(
                spe,
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cf_ctx.memo.inliner,
                diag,
                eff_site,
            )
    var mod_decl_opt: Optional[DeclId] = None
    if case .type_val(bt) = br_val:
        bt_opt = bt
    elif case .singleton_val(bt) = br_val:
        bt_opt = bt
    elif case .symbolic_param_expr(spe) = br_val:
        if case .some(rt_info) = cf_ctx.exec.runtime_expr_types.find(spe):
            if rt_info[0]:
                is_rt_var_base = True
            if rt_info[1].is_valid():
                bt_opt = _unwrap_ref_and_canon(rt_info[1], dm)
            if rt_info[2]:
                is_confirmed_rt_base = True
        elif spe.is_valid() and Int(spe.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                case .param_decl_ref(md_raw, pd_pt_raw):
                    var pd_pt_c = pd_pt_raw
                    var md_b = _unwrap_import_decl(dm, diag, md_raw, eff_site)
                    if dm.arenas.decls.is_valid_id(md_b):
                        var mk = dm.arenas.decls.get_entry(md_b).kind
                        if (
                            mk == DeclKind.package_decl
                            or mk == DeclKind.file_module_decl
                            or (
                                mk == DeclKind.import_decl
                                and md_b in dm.import_resolved_module
                            )
                        ):
                            mod_decl_opt = md_b
                        elif mk == DeclKind.param_decl:
                            var pd_sig_t = pd_pt_c
                            if (
                                not pd_sig_t.is_valid()
                                and dm.arenas.decls.has_signature(md_b)
                            ):
                                pd_sig_t = dm.arenas.decls.get_signature(
                                    md_b
                                ).type_id
                            var pd_sig_c = _unwrap_ref_and_canon(pd_sig_t, dm)
                            if pd_sig_c.is_valid() and Int(pd_sig_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(pd_sd_r, _) = (
                                    dm.arenas.types.get(pd_sig_c).kind
                                ):
                                    var pd_sd_rc = pd_sd_r
                                    var pd_sd = _unwrap_import_decl(
                                        dm, diag, pd_sd_rc, eff_site
                                    )
                                    if (
                                        dm.arenas.decls.is_valid_id(pd_sd)
                                        and dm.arenas.decls.get_param_specs(
                                            pd_sd
                                        ).is_empty()
                                        and (
                                            not dm.arenas.decls.has_signature(
                                                pd_sd
                                            )
                                            or dm.arenas.decls.get_signature(
                                                pd_sd
                                            ).param_decls.is_empty()
                                        )
                                    ):
                                        bt_opt = pd_sig_c
                        elif mk == DeclKind.var_decl:
                            is_rt_var_base = True
                            if dm.arenas.decls.has_signature(md_b):
                                var vtid = dm.arenas.decls.get_signature(
                                    md_b
                                ).type_id
                                var vct = _unwrap_ref_and_canon(vtid, dm)
                                if vct.is_valid():
                                    bt_opt = vct
                        elif mk == DeclKind.alias_decl:
                            var atid_b = pd_pt_c
                            if (
                                not atid_b.is_valid()
                                and dm.arenas.decls.has_signature(md_b)
                            ):
                                atid_b = dm.arenas.decls.get_signature(
                                    md_b
                                ).type_id
                            var act_b = _unwrap_ref_and_canon(atid_b, dm)
                            if act_b.is_valid() and Int(act_b.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(al_sd_r, _) = (
                                    dm.arenas.types.get(act_b).kind
                                ):
                                    var al_sd_rc = al_sd_r
                                    var al_sd = _unwrap_import_decl(
                                        dm, diag, al_sd_rc, eff_site
                                    )
                                    if (
                                        dm.arenas.decls.is_valid_id(al_sd)
                                        and dm.arenas.decls.get_param_specs(
                                            al_sd
                                        ).is_empty()
                                        and (
                                            not dm.arenas.decls.has_signature(
                                                al_sd
                                            )
                                            or dm.arenas.decls.get_signature(
                                                al_sd
                                            ).param_decls.is_empty()
                                        )
                                    ):
                                        bt_opt = act_b
                case (
                    .apply(_, _, sym_rt)
                    | .param_op(_, _, sym_rt)
                    | .struct_extract(_, _, sym_rt)
                    | .struct_extract_named(_, _, sym_rt)
                ):
                    var srt_c = _unwrap_ref_and_canon(sym_rt, dm)
                    if (
                        srt_c.is_valid()
                        and srt_c != dm.arenas.types.type_type()
                        and not dm.arenas.types.is_error_type(srt_c)
                    ):
                        if case .meta_type(_) = dm.arenas.types.get(srt_c).kind:
                            pass
                        else:
                            bt_opt = srt_c
                case _:
                    pass
    var bu_rt = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
    var bu_to_root = bu_rt
    for _ in range(8):
        if not bu_to_root.is_valid():
            break
        var btk = dm.files.asts[Int(ast_idx)].get_expr(bu_to_root).kind
        if case .attr_ref(bt_in, _, _) = btk:
            bu_to_root = dm.files.asts[Int(ast_idx)].unwrap_parens(bt_in)
        elif case .subscript(bt_in, _) = btk:
            bu_to_root = dm.files.asts[Int(ast_idx)].unwrap_parens(bt_in)
        else:
            break
    if bu_to_root.is_valid():
        var btr_k = dm.files.asts[Int(ast_idx)].get_expr(bu_to_root).kind
        if case .magic_call(mk_rt, _) = btr_k:
            if mk_rt == AstMagicKind.magic_type_of:
                is_type_of_base = True
        elif case .call(ce_rt, _) = btr_k:
            var ceu_rt = dm.files.asts[Int(ast_idx)].unwrap_parens(ce_rt)
            if ceu_rt.is_valid():
                if case .decl_ref(csym_rt, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(ceu_rt).kind
                ):
                    if is_builtin_type_of_callee(
                        dm.arenas,
                        dm.pg,
                        dm.import_resolved_target,
                        scope,
                        csym_rt,
                    ):
                        is_type_of_base = True
    if bu_rt.is_valid():
        var bu_rt_k = dm.files.asts[Int(ast_idx)].get_expr(bu_rt).kind
        if case .decl_ref(bsym_rt, _) = bu_rt_k:
            var bsym_u: UInt32 = bsym_rt
            if not ctx.lookup_local(bsym_u):
                if bsym_u in cf_ctx.exec.runtime_arg_syms:
                    is_rt_var_base = True
                if case .some(rt_tid) = (
                    cf_ctx.exec.runtime_arg_types.find(bsym_u)
                ):
                    is_rt_var_base = True
                    var rct = _unwrap_ref_and_canon(rt_tid, dm)
                    if rct.is_valid():
                        bt_opt = rct
    if mod_decl_opt:
        var mod_d = mod_decl_opt.value()
        try:
            _ = dm.resolve_decl_signature(diag, mod_d, eff_site)
        except err:
            var did = ctx._emit_diag(
                diag,
                "decl-materialization-error",
                eff_site,
                String(err),
            )
            return EvalResult.failed(did)
        var mhits: List[DeclId]
        try:
            mhits = lookup_module_member_in_comptime(
                dm, diag, scope, mod_d, msym, eff_site
            )
        except err:
            var did = ctx._emit_diag(
                diag,
                "decl-materialization-error",
                eff_site,
                String(err),
            )
            return EvalResult.failed(did)
        if len(mhits) > 0:
            var md = _unwrap_import_decl(dm, diag, mhits[0], eff_site)
            var me = dm.arenas.decls.get_entry(md).copy()
            if me.is_erroneous:
                return EvalResult.failed(me.primary_diag)
            if me.kind == DeclKind.alias_decl:
                return H.eval_alias_decl_value(
                    md, dm, diag, ctx, cf_ctx, eff_site
                )
            if (
                me.kind == DeclKind.struct_decl
                or me.kind == DeclKind.enum_decl
                or me.kind == DeclKind.union_decl
            ):
                try:
                    _ = dm.resolve_decl_signature(diag, md, eff_site)
                    _ = dm.materialize_decl_body(diag, md, eff_site)
                except err:
                    var did = ctx._emit_diag(
                        diag,
                        "decl-materialization-error",
                        eff_site,
                        String(err),
                    )
                    return EvalResult.failed(did)
                return EvalResult.ok(
                    PValue.type_val(
                        dm.arenas.types.intern(
                            TypeKind.struct_type(md, SliceSpan.EMPTY)
                        )
                    )
                )
            if (
                me.kind == DeclKind.package_decl
                or me.kind == DeclKind.file_module_decl
                or (
                    me.kind == DeclKind.import_decl
                    and md in dm.import_resolved_module
                )
            ):
                try:
                    _ = dm.resolve_decl_signature(diag, md, eff_site)
                except err:
                    var did = ctx._emit_diag(
                        diag,
                        "decl-materialization-error",
                        eff_site,
                        String(err),
                    )
                    return EvalResult.failed(did)
                var sub_mtid = dm.arenas.decls.get_signature(
                    md
                ).type_id if dm.arenas.decls.has_signature(
                    md
                ) else dm.arenas.types.type_type()
                return EvalResult.ok(
                    PValue.symbolic_param_expr(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(md, sub_mtid)
                        )
                    )
                )
        elif not dm.arenas.decls.get_entry(
            mod_d
        ).is_erroneous and not dm.active_decls.contains(mod_d):
            var mname = String(dm.arenas.interner.resolve_ref(msym))
            var did = ctx._emit_diag(
                diag,
                "undefined-member",
                eff_site,
                String("module has no member '", mname, "'"),
            )
            return EvalResult.failed(did)
    if not bt_opt and not mod_decl_opt:
        var bu_call = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
        if bu_call.is_valid():
            if case .call(_, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(bu_call).kind
            ):
                if case .some(ctid_call) = _resolve_type_of_expr[H](
                    file_id,
                    ast_idx,
                    bu_call,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                ):
                    bt_opt = _unwrap_ref_and_canon(ctid_call, dm)
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_attr_struct_type_param_field[
    H: ComptimeEvalDispatch
](
    ast_idx: UInt32,
    base_e: ExprId,
    scope: ScopeId,
    br_val: PValue,
    ct: TypeId,
    sd: DeclId,
    st_pspan: SliceSpan,
    ssig: DeclSignature,
    md: DeclId,
    me: DeclEntry,
    msym: UInt32,
    eff_site: FileSpan,
    is_rt_var_base: Bool,
    is_type_of_base: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut is_confirmed_rt_field: Bool,
    mut confirmed_field_decl: DeclId,
    mut confirmed_sd: DeclId,
    mut confirmed_pspan: SliceSpan,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if me.kind == DeclKind.param_decl and not st_pspan.is_empty():
        var pdecls_p = dm.arenas.decls.decl_ids_view(ssig.param_decls)
        var pv_p = dm.arenas.types.param_slice_view(st_pspan)
        var hit_pe = ParamExprId.INVALID
        var found_p_idx = -1
        for pi in range(len(pdecls_p)):
            if pdecls_p[pi] == md:
                found_p_idx = pi
                if pi < len(pv_p):
                    hit_pe = pv_p[pi]
                break
        var hit_is_unbound = not hit_pe.is_valid()
        if hit_pe.is_valid() and Int(hit_pe.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .value(.ellipsis_val()) = (
                dm.arenas.param_exprs.nodes[Int(hit_pe.raw)]
            ):
                hit_is_unbound = True
        if not hit_is_unbound:
            var pev_p = eval_param_expr_with_inliner(
                hit_pe,
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cf_ctx.memo.inliner,
                diag,
                eff_site,
                emit_div_zero_error=False,
            )
            if pev_p.kind != EvalOutcomeKind.error_poisoned:
                return pev_p^
            return EvalResult.ok(PValue.symbolic_param_expr(hit_pe))
        elif found_p_idx >= 0 and is_rt_var_base and not is_type_of_base:
            var b_ref_pe = ParamExprId.INVALID
            var bu_rt = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
            if bu_rt.is_valid():
                if case .decl_ref(bsym_r, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(bu_rt).kind
                ):
                    var bh_r = dm.arenas.scopes.lookup_lexical(scope, bsym_r)
                    if len(bh_r) > 0:
                        var bdecl_r = _unwrap_import_decl(
                            dm,
                            diag,
                            bh_r[0],
                            eff_site,
                        )
                        if dm.arenas.decls.is_valid_id(bdecl_r):
                            b_ref_pe = dm.arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(bdecl_r, ct)
                            )
            if not b_ref_pe.is_valid():
                if case .symbolic_param_expr(spe_r) = br_val:
                    b_ref_pe = spe_r
            if b_ref_pe.is_valid():
                var p_ty_r = dm.arenas.decls.get_signature(
                    md
                ).type_id if dm.arenas.decls.has_signature(
                    md
                ) else dm.arenas.types.type_type()
                var ext_pe_r = dm.arenas.param_exprs.intern(
                    ParamExprNode.struct_extract_named(b_ref_pe, msym, p_ty_r)
                )
                return EvalResult.ok(PValue.symbolic_param_expr(ext_pe_r))
        elif found_p_idx >= 0 and not is_rt_var_base and not is_type_of_base:
            var m_nm = String(dm.arenas.interner.resolve_ref(msym))
            var did_u = ctx._emit_diag(
                diag,
                "param-unbound-member-alias",
                eff_site,
                String(
                    "cannot access comptime member '",
                    m_nm,
                    "' with unbound parameter '",
                    m_nm,
                    "'",
                ),
            )
            return EvalResult.failed(did_u)
    if me.kind == DeclKind.field_decl:
        is_confirmed_rt_field = True
        confirmed_field_decl = md
        confirmed_sd = sd
        confirmed_pspan = st_pspan
    if me.kind == DeclKind.enum_case_decl and not is_rt_var_base:
        var case_tag = UInt32(0)
        if dm.arenas.decls.has_body(sd):
            var sbody = dm.arenas.decls.get_body(sd).copy()
            var ch = dm.arenas.decls.decl_ids_view(sbody.child_decls)
            var tag_i = 0
            for ci in range(len(ch)):
                if (
                    dm.arenas.decls.get_entry(ch[ci]).kind
                    == DeclKind.enum_case_decl
                ):
                    if ch[ci] == md:
                        case_tag = UInt32(tag_i)
                        break
                    tag_i += 1
        return EvalResult.ok(
            PValue.enum_val(
                ct,
                case_tag,
                SliceSpan.EMPTY,
            )
        )
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_attr_struct_type_alias[
    H: ComptimeEvalDispatch
](
    ct: TypeId,
    sd: DeclId,
    st_pspan: SliceSpan,
    ssig: DeclSignature,
    md: DeclId,
    me: DeclEntry,
    msym: UInt32,
    eff_site: FileSpan,
    is_rt_var_base: Bool,
    is_type_of_base: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if me.kind == DeclKind.alias_decl:
        if (
            not is_rt_var_base
            and not is_type_of_base
            and not ssig.param_decls.is_empty()
        ):
            var pv_chk_v = dm.arenas.types.param_slice_view(st_pspan)
            var pv_chk = List[ParamExprId](capacity=len(pv_chk_v))
            for pi_c in range(len(pv_chk_v)):
                pv_chk.append(pv_chk_v[pi_c])
            if case .some(unb_pname) = find_unbound_outer_param_in_member_alias(
                sd,
                ImmSpan(pv_chk),
                md,
                ParamExprId.INVALID,
                False,
                dm,
                diag,
                eff_site,
            ):
                var m_nm = String(dm.arenas.interner.resolve_ref(msym))
                var did_u = ctx._emit_diag(
                    diag,
                    "param-unbound-member-alias",
                    eff_site,
                    String(
                        "cannot access comptime member '",
                        m_nm,
                        "' with unbound parameter '",
                        unb_pname,
                        "'",
                    ),
                )
                return EvalResult.failed(did_u)
        if st_pspan.is_empty():
            return H.eval_alias_decl_value(
                md,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            )
        var pdecls_v = dm.arenas.decls.decl_ids_view(ssig.param_decls)
        var pdecls = List[DeclId](capacity=len(pdecls_v))
        for pi in range(len(pdecls_v)):
            pdecls.append(pdecls_v[pi])
        var pv_s = dm.arenas.types.param_slice_view(st_pspan)
        var pv = List[ParamExprId](capacity=len(pv_s))
        for pi in range(len(pv_s)):
            pv.append(pv_s[pi])
        var af = ctx.push_frame()
        var self_sym_a = dm.arenas.interner.intern("Self")
        ctx.bind_local(self_sym_a, PValue.type_val(ct))
        var nb = min(len(pdecls), len(pv))
        for pi in range(nb):
            var pev = eval_param_expr_with_inliner(
                pv[pi],
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cf_ctx.memo.inliner,
                diag,
                eff_site,
                emit_div_zero_error=False,
            )
            var bval = (
                pev.value if pev.kind
                != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                    pv[pi]
                )
            )
            ctx.bind_decl(pdecls[pi], bval)
            var psym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
            if psym != 0:
                ctx.bind_local(psym, bval)
        var ares = H.eval_alias_decl_value(
            md,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
            bind_result=False,
        )
        ctx.pop_frame(af)
        if ares.kind != EvalOutcomeKind.error_poisoned:
            if case .generator_val(gd_m, gb_m) = ares.value:
                if gb_m.is_empty():
                    return EvalResult.ok(
                        _wrap_outer_bound_gen_pval(dm, diag, gd_m, ct)
                    )
            return ares^
        else:
            return ares^
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_attr_struct_type[
    H: ComptimeEvalDispatch
](
    ast_idx: UInt32,
    base_e: ExprId,
    scope: ScopeId,
    br_val: PValue,
    bt_val: TypeId,
    msym: UInt32,
    eff_site: FileSpan,
    is_rt_var_base: Bool,
    is_type_of_base: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut is_confirmed_rt_field: Bool,
    mut confirmed_field_decl: DeclId,
    mut confirmed_sd: DeclId,
    mut confirmed_pspan: SliceSpan,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var ct = dm.arenas.types.resolve_canonical(bt_val)
    if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
        var ctkind = dm.arenas.types.get(ct).kind
        if case .struct_type(sd_raw, pspan) = ctkind:
            var st_sd = sd_raw
            var st_pspan = pspan
            var sd = _unwrap_import_decl(dm, diag, st_sd, eff_site)
            if dm.arenas.decls.is_valid_id(sd):
                try:
                    _ = dm.resolve_decl_signature(diag, sd, eff_site)
                    _ = dm.materialize_decl_body(diag, sd, eff_site)
                except err:
                    var did = ctx._emit_diag(
                        diag,
                        "decl-materialization-error",
                        eff_site,
                        String(err),
                    )
                    return EvalResult.failed(did)
                if dm.arenas.decls.has_signature(sd):
                    var ssig = dm.arenas.decls.get_signature(sd).copy()
                    var mscope = ssig.members_scope
                    if mscope.is_valid():
                        var mhits = dm.arenas.scopes.lookup_local(mscope, msym)
                        if len(mhits) == 0:
                            try:
                                mhits = dm.lookup_in_scope_with_wildcards(
                                    diag, mscope, msym, eff_site
                                )
                            except err:
                                var did = ctx._emit_diag(
                                    diag,
                                    "decl-materialization-error",
                                    eff_site,
                                    String(err),
                                )
                                return EvalResult.failed(did)
                        if len(mhits) > 0:
                            var md = _unwrap_import_decl(
                                dm, diag, mhits[0], eff_site
                            )
                            var me = dm.arenas.decls.get_entry(md).copy()
                            if me.is_erroneous:
                                return EvalResult.failed(me.primary_diag)
                            var pf_h = False
                            var pf_r = _eval_leaf_attr_struct_type_param_field[
                                H
                            ](
                                ast_idx,
                                base_e,
                                scope,
                                br_val,
                                ct,
                                sd,
                                st_pspan,
                                ssig,
                                md,
                                me,
                                msym,
                                eff_site,
                                is_rt_var_base,
                                is_type_of_base,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                is_confirmed_rt_field,
                                confirmed_field_decl,
                                confirmed_sd,
                                confirmed_pspan,
                                pf_h,
                            )
                            if pf_h:
                                return pf_r^
                            var al_h = False
                            var al_r = _eval_leaf_attr_struct_type_alias[H](
                                ct,
                                sd,
                                st_pspan,
                                ssig,
                                md,
                                me,
                                msym,
                                eff_site,
                                is_rt_var_base,
                                is_type_of_base,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                al_h,
                            )
                            if al_h:
                                return al_r^
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_attr_struct_val[
    H: ComptimeEvalDispatch
](
    sv_tid: TypeId,
    fspan: SliceSpan,
    msym: UInt32,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var ct = dm.arenas.types.resolve_canonical(sv_tid)
    if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
        var ctkind = dm.arenas.types.get(ct).kind
        if case .struct_type(sd_raw, sv_pspan) = ctkind:
            var sd = _unwrap_import_decl(dm, diag, sd_raw, eff_site)
            if dm.arenas.decls.is_valid_id(sd):
                try:
                    _ = dm.resolve_decl_signature(diag, sd, eff_site)
                    _ = dm.materialize_decl_body(diag, sd, eff_site)
                except err:
                    var did = ctx._emit_diag(
                        diag,
                        "decl-materialization-error",
                        eff_site,
                        String(err),
                    )
                    return EvalResult.failed(did)
                if dm.arenas.decls.has_body(sd):
                    var sbody = dm.arenas.decls.get_body(sd).copy()
                    var ch = dm.arenas.decls.decl_ids_view(sbody.child_decls)
                    var f_idx = 0
                    var fields = dm.arenas.param_exprs._snapshot_args(fspan)
                    for ci in range(len(ch)):
                        var ce = dm.arenas.decls.get_entry(ch[ci]).copy()
                        if ce.kind == DeclKind.field_decl:
                            if ce.name_sym == msym:
                                if f_idx < len(fields):
                                    var fv_res = eval_param_expr_with_inliner(
                                        fields[f_idx],
                                        ctx,
                                        dm.arenas.types,
                                        dm.arenas.param_exprs,
                                        dm.arenas.origins,
                                        dm.arenas.traits,
                                        cf_ctx.memo.inliner,
                                        diag,
                                        eff_site,
                                        emit_div_zero_error=require_comptime,
                                    )
                                    if (
                                        fv_res.kind
                                        == EvalOutcomeKind.error_poisoned
                                    ):
                                        return fv_res^
                                    var lf_tv = TypeId.INVALID
                                    if case .type_val(ftv_l) = fv_res.value:
                                        lf_tv = ftv_l
                                    elif case .singleton_val(ftv_l) = (
                                        fv_res.value
                                    ):
                                        lf_tv = ftv_l
                                    elif case .symbolic_param_expr(fspe_l) = (
                                        fv_res.value
                                    ):
                                        if fspe_l.is_valid() and Int(
                                            fspe_l.raw
                                        ) < len(dm.arenas.param_exprs.nodes):
                                            match dm.arenas.param_exprs.nodes[
                                                Int(fspe_l.raw)
                                            ]:
                                                case (
                                                    .value(.type_val(ftv_l2))
                                                    | .value(
                                                        .singleton_val(ftv_l2)
                                                    )
                                                    | .type_param(ftv_l2, _)
                                                ):
                                                    lf_tv = ftv_l2
                                                case _:
                                                    pass
                                    if lf_tv.is_valid():
                                        if (
                                            require_comptime
                                            and not is_unevaluated
                                        ):
                                            var sv_pe_l = _pvalue_to_param_expr(
                                                dm.arenas.param_exprs,
                                                PValue.struct_val(
                                                    sv_tid, fspan
                                                ),
                                            )
                                            return EvalResult.ok(
                                                PValue.symbolic_param_expr(
                                                    dm.arenas.param_exprs.intern(
                                                        ParamExprNode.struct_extract_named(
                                                            sv_pe_l,
                                                            msym,
                                                            lf_tv,
                                                        )
                                                    )
                                                )
                                            )
                                        return EvalResult.ok(
                                            _record_opaque_rt_expr(
                                                dm,
                                                cf_ctx,
                                                False,
                                                lf_tv,
                                            )
                                        )
                                    return fv_res^
                                elif not require_comptime or is_unevaluated:
                                    var fdecl = ch[ci]
                                    if not dm.arenas.decls.has_signature(fdecl):
                                        try:
                                            _ = dm.resolve_decl_signature(
                                                diag, fdecl, eff_site
                                            )
                                        except err:
                                            var did = ctx._emit_diag(
                                                diag,
                                                "decl-materialization-error",
                                                eff_site,
                                                String(err),
                                            )
                                            return EvalResult.failed(did)
                                    var raw_ftid = dm.arenas.decls.get_signature(
                                        fdecl
                                    ).type_id if dm.arenas.decls.has_signature(
                                        fdecl
                                    ) else TypeId.INVALID
                                    var sub_ftid = _substitute_field_type[H](
                                        raw_ftid,
                                        sd,
                                        sv_pspan,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                        eff_site,
                                    )
                                    return EvalResult.ok(
                                        _record_opaque_rt_expr(
                                            dm,
                                            cf_ctx,
                                            False,
                                            sub_ftid,
                                        )
                                    )
                            f_idx += 1
                    if dm.arenas.decls.has_signature(sd):
                        var ssig_sv = dm.arenas.decls.get_signature(sd).copy()
                        if ssig_sv.members_scope.is_valid():
                            var mhits_sv = dm.arenas.scopes.lookup_local(
                                ssig_sv.members_scope, msym
                            )
                            if len(mhits_sv) == 0:
                                try:
                                    mhits_sv = (
                                        dm.lookup_in_scope_with_wildcards(
                                            diag,
                                            ssig_sv.members_scope,
                                            msym,
                                            eff_site,
                                        )
                                    )
                                except:
                                    mhits_sv = List[DeclId]()
                            if len(mhits_sv) > 0:
                                var md_sv = _unwrap_import_decl(
                                    dm, diag, mhits_sv[0], eff_site
                                )
                                if (
                                    dm.arenas.decls.is_valid_id(md_sv)
                                    and dm.arenas.decls.get_entry(md_sv).kind
                                    == DeclKind.alias_decl
                                ):
                                    if sv_pspan.is_empty():
                                        return H.eval_alias_decl_value(
                                            md_sv,
                                            dm,
                                            diag,
                                            ctx,
                                            cf_ctx,
                                            eff_site,
                                        )
                                    var pdecls_sv_v = (
                                        dm.arenas.decls.decl_ids_view(
                                            ssig_sv.param_decls
                                        )
                                    )
                                    var pdecls_sv = List[DeclId](
                                        capacity=len(pdecls_sv_v)
                                    )
                                    for pi in range(len(pdecls_sv_v)):
                                        pdecls_sv.append(pdecls_sv_v[pi])
                                    var pv_sv_s = (
                                        dm.arenas.types.param_slice_view(
                                            sv_pspan
                                        )
                                    )
                                    var pv_sv = List[ParamExprId](
                                        capacity=len(pv_sv_s)
                                    )
                                    for pi in range(len(pv_sv_s)):
                                        pv_sv.append(pv_sv_s[pi])
                                    var af_sv = ctx.push_frame()
                                    var nb_sv = min(len(pdecls_sv), len(pv_sv))
                                    for pi in range(nb_sv):
                                        var pev_sv = (
                                            eval_param_expr_with_inliner(
                                                pv_sv[pi],
                                                ctx,
                                                dm.arenas.types,
                                                dm.arenas.param_exprs,
                                                dm.arenas.origins,
                                                dm.arenas.traits,
                                                cf_ctx.memo.inliner,
                                                diag,
                                                eff_site,
                                                emit_div_zero_error=False,
                                            )
                                        )
                                        var bval_sv = (
                                            pev_sv.value if pev_sv.kind
                                            != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                                                pv_sv[pi]
                                            )
                                        )
                                        ctx.bind_decl(pdecls_sv[pi], bval_sv)
                                        var psym_sv = dm.arenas.decls.get_entry(
                                            pdecls_sv[pi]
                                        ).name_sym
                                        if psym_sv != 0:
                                            ctx.bind_local(psym_sv, bval_sv)
                                    var ares_sv = H.eval_alias_decl_value(
                                        md_sv,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                        eff_site,
                                        bind_result=False,
                                    )
                                    ctx.pop_frame(af_sv)
                                    return ares_sv^
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_attr_rt_fallback[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    cur: ExprId,
    msym: UInt32,
    scope: ScopeId,
    eff_site: FileSpan,
    is_rt_var_base: Bool,
    is_confirmed_rt_field: Bool,
    is_confirmed_rt_base: Bool,
    confirmed_field_decl: DeclId,
    confirmed_sd: DeclId,
    confirmed_pspan: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
) -> EvalResult:
    if is_rt_var_base:
        if (
            (is_confirmed_rt_field or is_confirmed_rt_base)
            and require_comptime
            and not is_unevaluated
        ):
            var vname = String(dm.arenas.interner.resolve_ref(msym))
            var did = ctx._emit_diag(
                diag,
                "non-comptime-value-in-comptime",
                eff_site,
                "non-comptime value '"
                + vname
                + "' cannot be used in comptime expression",
            )
            return EvalResult.failed(did)
        if is_confirmed_rt_field and confirmed_field_decl.is_valid():
            if not dm.arenas.decls.has_signature(confirmed_field_decl):
                try:
                    _ = dm.resolve_decl_signature(
                        diag, confirmed_field_decl, eff_site
                    )
                except err:
                    var did = ctx._emit_diag(
                        diag,
                        "decl-materialization-error",
                        eff_site,
                        String(err),
                    )
                    return EvalResult.failed(did)
            var raw_ftid = dm.arenas.decls.get_signature(
                confirmed_field_decl
            ).type_id if dm.arenas.decls.has_signature(
                confirmed_field_decl
            ) else TypeId.INVALID
            var sub_ftid = _substitute_field_type[H](
                raw_ftid,
                confirmed_sd,
                confirmed_pspan,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            )
            return EvalResult.ok(
                _record_opaque_rt_expr(dm, cf_ctx, True, sub_ftid)
            )
        if is_confirmed_rt_base:
            return EvalResult.ok(
                _record_opaque_rt_expr(
                    dm,
                    cf_ctx,
                    True,
                    TypeId.INVALID,
                    is_confirmed_rt=True,
                )
            )
        cf_ctx.exec.next_opaque_fallback_id += 1
        var opaque_tid = dm.arenas.types.non_struct_type()
        var opq_pid = dm.arenas.param_exprs.intern(
            ParamExprNode.quote_node(
                dm.arenas.param_exprs.make_int(
                    Int64(cf_ctx.exec.next_opaque_fallback_id), opaque_tid
                )
            )
        )
        return EvalResult.ok(PValue.symbolic_param_expr(opq_pid))

    return _eval_comptime_ast_expr_fallback[H](
        file_id,
        ast_idx,
        cur,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        eff_site,
        require_comptime,
    )


@inline(.never)
def _eval_leaf_attr_after_base[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    cur: ExprId,
    base_e: ExprId,
    msym: UInt32,
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    br_val: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
) -> EvalResult:
    if case .origin_val(ov_attr_l) = br_val:
        if dm.arenas.interner.resolve_ref(msym) == "_mlir_origin":
            return EvalResult.ok(PValue.origin_val(ov_attr_l))
        if msym == StringInterner.SYM_MUT:
            if ov_attr_l.is_valid() and Int(ov_attr_l.raw) < Int(
                dm.arenas.origins.count()
            ):
                match dm.arenas.origins.mutability_of(ov_attr_l):
                    case .mut():
                        return EvalResult.ok(PValue.bool_val(True))
                    case .imm():
                        return EvalResult.ok(PValue.bool_val(False))
                    case .parametric(em_pe_l):
                        return EvalResult.ok(
                            PValue.symbolic_param_expr(em_pe_l)
                        )
            var bdecl_l = dm.arenas.std_symbols.primary_decl_for_kind(
                StdSymbolKind.bool_type
            )
            var bool_tid_l = dm.arenas.types.intern(
                TypeKind.struct_type(bdecl_l, SliceSpan.EMPTY)
            ) if bdecl_l.is_valid() else dm.arenas.types.intern(
                TypeKind.mlir_int_type(1, False)
            )
            var mut_pe_l = dm.arenas.param_exprs.intern(
                ParamExprNode.struct_extract_named(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.origin_val(ov_attr_l))
                    ),
                    msym,
                    bool_tid_l,
                )
            )
            return EvalResult.ok(PValue.symbolic_param_expr(mut_pe_l))
    var bt_opt: Optional[TypeId] = None
    var is_rt_var_base = False
    var is_type_of_base = False
    var is_confirmed_rt_base = False
    var rb_h = False
    var rb_r = _eval_leaf_attr_resolve_base[H](
        file_id,
        ast_idx,
        base_e,
        msym,
        scope,
        eff_site,
        int_tid,
        br_val,
        dm,
        diag,
        ctx,
        cf_ctx,
        bt_opt,
        is_rt_var_base,
        is_type_of_base,
        is_confirmed_rt_base,
        rb_h,
    )
    if rb_h:
        return rb_r^
    var is_confirmed_rt_field = False
    var confirmed_field_decl = DeclId.INVALID
    var confirmed_sd = DeclId.INVALID
    var confirmed_pspan = SliceSpan.EMPTY
    if bt_opt:
        var st_h = False
        var st_r = _eval_leaf_attr_struct_type[H](
            ast_idx,
            base_e,
            scope,
            br_val,
            bt_opt.value(),
            msym,
            eff_site,
            is_rt_var_base,
            is_type_of_base,
            dm,
            diag,
            ctx,
            cf_ctx,
            is_confirmed_rt_field,
            confirmed_field_decl,
            confirmed_sd,
            confirmed_pspan,
            st_h,
        )
        if st_h:
            return st_r^
        if case .some(st_to_pv_l) = _try_eval_some_trait_type_of_attr(
            ast_idx,
            base_e,
            msym,
            scope,
            bt_opt,
            is_type_of_base,
            eff_site,
            dm,
            diag,
        ):
            return EvalResult.ok(st_to_pv_l)
    elif case .struct_val(sv_tid, fspan) = br_val:
        var sv_h = False
        var sv_r = _eval_leaf_attr_struct_val[H](
            sv_tid,
            fspan,
            msym,
            eff_site,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
            sv_h,
        )
        if sv_h:
            return sv_r^
    return _eval_leaf_attr_rt_fallback[H](
        file_id,
        ast_idx,
        cur,
        msym,
        scope,
        eff_site,
        is_rt_var_base,
        is_confirmed_rt_field,
        is_confirmed_rt_base,
        confirmed_field_decl,
        confirmed_sd,
        confirmed_pspan,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
    )


def _eval_comptime_leaf_attr_ref[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
    base_e: ExprId,
    msym: UInt32,
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool = False,
    is_unevaluated: Bool = False,
) -> EvalResult:
    var pre_h = False
    var br = _eval_leaf_attr_pre_and_base[H](
        file_id,
        ast_idx,
        base_e,
        msym,
        scope,
        eff_site,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        pre_h,
    )
    if pre_h:
        return br^
    return _eval_leaf_attr_after_base[H](
        file_id,
        ast_idx,
        cur,
        base_e,
        msym,
        scope,
        eff_site,
        int_tid,
        br.value,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
    )


def _try_eval_inferred_attr_fn_arg[
    H: ComptimeEvalDispatch
](
    fd: DeclId,
    ai: Int,
    call_arg_kws: List[UInt32],
    arg_expr: ExprId,
    ast_idx: UInt32,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> Optional[EvalResult]:
    """Resolves a contextual `.member` argument (`pick_dt(.float32)`) passed
    to a comptime function `fd` against the matching runtime parameter type."""
    if not arg_expr.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return None
    var au = dm.files.asts[Int(ast_idx)].unwrap_parens(arg_expr)
    if not au.is_valid():
        return None
    if case .inferred_attr_ref(msym_d, _) = (
        dm.files.asts[Int(ast_idx)].get_expr(au).kind
    ):
        var msym_dv: UInt32 = msym_d
        if not dm.arenas.decls.has_signature(
            fd
        ) and not dm.active_decls.contains(fd):
            try:
                _ = dm.resolve_decl_signature(diag, fd, eff_site)
            except:
                pass
        if not dm.arenas.decls.has_signature(fd):
            return None
        var ft = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(fd).type_id
        )
        if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
            return None
        if case .generator_type(_, gb, _) = dm.arenas.types.get(ft).kind:
            ft = dm.arenas.types.resolve_canonical(gb)
        if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
            return None
        if case .fn_type(_, aspan, _, _) = dm.arenas.types.get(ft).kind:
            var err_s = StringInterner.SYM_ERROR_FIELD
            var res_s = StringInterner.SYM_RESULT_FIELD
            var av = dm.arenas.types.fn_param_slice_view(aspan)
            var kw_s = call_arg_kws[ai] if ai < len(call_arg_kws) else UInt32(0)
            var target_pt = TypeId.INVALID
            var pos_idx = 0
            for si in range(len(av)):
                if (
                    av[si].convention == ArgConvention.out
                    or av[si].name_sym == err_s
                    or av[si].name_sym == res_s
                ):
                    continue
                if kw_s != 0:
                    if av[si].name_sym == kw_s:
                        target_pt = av[si].type_id
                        break
                else:
                    if pos_idx == ai:
                        target_pt = av[si].type_id
                        break
                    pos_idx += 1
            if target_pt.is_valid():
                var pt_c = dm.arenas.types.resolve_canonical(target_pt)
                if pt_c.is_valid() and Int(pt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(pin, _, _) = dm.arenas.types.get(
                        pt_c
                    ).kind:
                        pt_c = dm.arenas.types.resolve_canonical(pin)
                if pt_c.is_valid() and Int(pt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(psd_r, _) = dm.arenas.types.get(
                        pt_c
                    ).kind:
                        var psd = _unwrap_import_decl(dm, diag, psd_r, eff_site)
                        if dm.arenas.decls.is_valid_id(psd):
                            if not dm.arenas.decls.has_signature(
                                psd
                            ) and not dm.active_decls.contains(psd):
                                try:
                                    _ = dm.resolve_decl_signature(
                                        diag, psd, eff_site
                                    )
                                except:
                                    pass
                            if dm.arenas.decls.has_signature(psd):
                                var pmsc = dm.arenas.decls.get_signature(
                                    psd
                                ).members_scope
                                if pmsc.is_valid():
                                    var mhits = dm.arenas.scopes.lookup_local(
                                        pmsc, msym_dv
                                    )
                                    if len(mhits) > 0:
                                        var md_d = _unwrap_import_decl(
                                            dm, diag, mhits[0], eff_site
                                        )
                                        if dm.arenas.decls.is_valid_id(md_d):
                                            var mk_d = (
                                                dm.arenas.decls.get_entry(
                                                    md_d
                                                ).kind
                                            )
                                            if mk_d == DeclKind.alias_decl:
                                                return H.eval_alias_decl_value(
                                                    md_d,
                                                    dm,
                                                    diag,
                                                    ctx,
                                                    cf_ctx,
                                                    eff_site,
                                                    bind_result=True,
                                                )
                                            elif (
                                                mk_d == DeclKind.enum_case_decl
                                            ):
                                                return EvalResult.ok(
                                                    PValue.enum_val(
                                                        pt_c, 0, SliceSpan.EMPTY
                                                    )
                                                )
    return None


@inline(.never)
def _eval_call_attr_target_query(
    ast_idx: UInt32,
    bu: ExprId,
    msym: UInt32,
    mname: String,
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    cf_ctx: ComptimeCFContext,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var bnode = dm.files.asts[Int(ast_idx)].get_expr(bu)
    var is_ct_target = False
    if case .decl_ref(bsym, _) = bnode.kind:
        is_ct_target = (
            StdSymbols.classify_sym(bsym, dm.arenas.interner)[0]
            == StdSymbolKind.compilation_target
        )
        if not is_ct_target and (
            msym == StringInterner.SYM_IS_MACOS
            or msym == StringInterner.SYM_IS_LINUX
            or msym == StringInterner.SYM_IS_WINDOWS
            or msym == StringInterner.SYM_IS_ARM
            or msym == StringInterner.SYM_IS_X86
            or msym == StringInterner.SYM_IS_RISCV
            or msym == StringInterner.SYM_IS_APPLE_SILICON
            or msym == StringInterner.SYM_IS_64BIT
            or msym == StringInterner.SYM_IS_32BIT
            or msym == StringInterner.SYM_IS_CPU
            or msym == StringInterner.SYM_IS_GPU
            or msym == StringInterner.SYM_IS_ACCELERATOR
            or msym == StringInterner.SYM_HAS_ACCEL
            or msym == StringInterner.SYM_IS_NVIDIA_GPU
            or msym == StringInterner.SYM_IS_AMD_GPU
            or msym == StringInterner.SYM_IS_APPLE_GPU
            or msym == StringInterner.SYM_IS_METAL
            or msym == StringInterner.SYM_HAS_NVIDIA_GPU_ACCEL
            or msym == StringInterner.SYM_HAS_AMD_GPU_ACCEL
            or msym == StringInterner.SYM_HAS_APPLE_GPU_ACCEL
            or mname == "has_sse4"
            or mname == "has_avx"
            or mname == "has_avx2"
            or mname == "has_avx512f"
            or mname == "has_neon"
            or mname == "_os"
        ):
            var b_hits = dm.arenas.scopes.lookup_lexical(scope, bsym)
            if len(b_hits) > 0:
                var bd_ct = _unwrap_import_decl(dm, diag, b_hits[0], eff_site)
                if dm.arenas.decls.is_valid_id(
                    bd_ct
                ) and dm.arenas.decls.has_signature(bd_ct):
                    var bt_ct = dm.arenas.types.resolve_canonical(
                        dm.arenas.decls.get_signature(bd_ct).type_id
                    )
                    if bt_ct.is_valid() and Int(bt_ct.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(bsd_ct, _) = (
                            dm.arenas.types.get(bt_ct).kind
                        ):
                            var bsd_ctu = _unwrap_import_decl(
                                dm, diag, bsd_ct, eff_site
                            )
                            if dm.arenas.std_symbols.is_kind(
                                bsd_ctu,
                                StdSymbolKind.compilation_target,
                            ):
                                is_ct_target = True
    elif case .call(ct_cal, ct_args) = bnode.kind:
        if ct_args.is_empty():
            var ct_cu = dm.files.asts[Int(ast_idx)].unwrap_parens(ct_cal)
            if ct_cu.is_valid():
                if case .attr_ref(ct_base, ct_msym, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(ct_cu).kind
                ):
                    if dm.arenas.interner.resolve_ref(ct_msym) == "current":
                        var ct_bu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            ct_base
                        )
                        if ct_bu.is_valid():
                            if case .decl_ref(ct_bsym, _) = (
                                dm.files.asts[Int(ast_idx)].get_expr(ct_bu).kind
                            ):
                                if (
                                    StdSymbols.classify_sym(
                                        ct_bsym, dm.arenas.interner
                                    )[0]
                                    == StdSymbolKind.compilation_target
                                ):
                                    is_ct_target = True
    if is_ct_target:
        if msym == StringInterner.SYM_IS_MACOS:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.is_macos())
            )
        if msym == StringInterner.SYM_IS_LINUX:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.is_linux())
            )
        if msym == StringInterner.SYM_IS_WINDOWS:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.is_windows())
            )
        if msym == StringInterner.SYM_IS_ARM:
            return EvalResult.ok(PValue.bool_val(cf_ctx.config.target.is_arm()))
        if msym == StringInterner.SYM_IS_X86:
            return EvalResult.ok(PValue.bool_val(cf_ctx.config.target.is_x86()))
        if msym == StringInterner.SYM_IS_RISCV:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.is_riscv())
            )
        if msym == StringInterner.SYM_IS_APPLE_SILICON:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.is_apple_silicon())
            )
        if msym == StringInterner.SYM_IS_64BIT:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.is_64bit())
            )
        if msym == StringInterner.SYM_IS_32BIT:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.is_32bit())
            )
        if msym == StringInterner.SYM_IS_CPU:
            return EvalResult.ok(PValue.bool_val(cf_ctx.config.target.is_cpu()))
        if msym == StringInterner.SYM_IS_GPU:
            return EvalResult.ok(PValue.bool_val(cf_ctx.config.target.is_gpu()))
        if (
            msym == StringInterner.SYM_HAS_ACCEL
            or msym == StringInterner.SYM_IS_ACCELERATOR
        ):
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.has_accelerator())
            )
        if msym == StringInterner.SYM_IS_NVIDIA_GPU:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.is_nvidia_gpu())
            )
        if msym == StringInterner.SYM_IS_AMD_GPU:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.is_amd_gpu())
            )
        if msym == StringInterner.SYM_IS_APPLE_GPU:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.is_apple_gpu())
            )
        if msym == StringInterner.SYM_IS_METAL:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.is_metal())
            )
        if msym == StringInterner.SYM_HAS_NVIDIA_GPU_ACCEL:
            return EvalResult.ok(
                PValue.bool_val(
                    cf_ctx.config.target.has_nvidia_gpu_accelerator()
                )
            )
        if msym == StringInterner.SYM_HAS_AMD_GPU_ACCEL:
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.has_amd_gpu_accelerator())
            )
        if msym == StringInterner.SYM_HAS_APPLE_GPU_ACCEL:
            return EvalResult.ok(
                PValue.bool_val(
                    cf_ctx.config.target.has_apple_gpu_accelerator()
                )
            )
        if mname == "has_sse4":
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.has_feature("sse4.1"))
            )
        if mname == "has_avx":
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.has_feature("avx"))
            )
        if mname == "has_avx2":
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.has_feature("avx2"))
            )
        if mname == "has_avx512f":
            return EvalResult.ok(
                PValue.bool_val(cf_ctx.config.target.has_feature("avx512f"))
            )
        if mname == "has_neon":
            return EvalResult.ok(
                PValue.bool_val(
                    cf_ctx.config.target.has_feature("neon")
                    or cf_ctx.config.target.is_apple_silicon()
                )
            )
        if mname == "_os":
            return EvalResult.ok(
                PValue.string_val(
                    dm.arenas.interner.intern(
                        cf_ctx.config.target.mlir_os_name()
                    )
                )
            )
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_attr_builtin_methods[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    base_e: ExprId,
    bu: ExprId,
    msym: UInt32,
    mname: String,
    cargs: List[ExprId],
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var bnode = dm.files.asts[Int(ast_idx)].get_expr(bu)
    if mname == "unsafe_ptr":
        return H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            base_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
    if mname == "unsafe_write":
        _ = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            base_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
        return EvalResult.ok(PValue.none_val())
    if (mname == "is_nan" or mname == "is_neg_zero") and len(cargs) == 0:
        var rec = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            base_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
        if rec.kind == EvalOutcomeKind.error_poisoned:
            return rec^
        var fl_bits_opt: Optional[UInt64] = None
        if case .float_val(fb, ftid) = rec.value:
            if _is_pop_float_literal_type(ftid, dm.arenas.types):
                fl_bits_opt = fb
        elif case .some(fl_u) = (
            _unwrap_std_float_literal_pvalue(
                rec.value, dm, diag, ctx, cf_ctx, eff_site
            )
        ):
            fl_bits_opt = fl_u[0]
        if fl_bits_opt:
            var fbits = fl_bits_opt.value()
            if mname == "is_nan":
                var is_n = (fbits & UInt64(0x7FF0_0000_0000_0000)) == UInt64(
                    0x7FF0_0000_0000_0000
                ) and (fbits & UInt64(0x000F_FFFF_FFFF_FFFF)) != 0
                return EvalResult.ok(PValue.bool_val(is_n))
            else:
                return EvalResult.ok(
                    PValue.bool_val(fbits == UInt64(0x8000_0000_0000_0000))
                )
    if (
        msym == StringInterner.SYM_REVERSE
        or msym == StringInterner.SYM_SIZE
        or msym == StringInterner.SYM_LENGTH
        or mname == "get"
        or msym == StringInterner.SYM_GETITEM
    ):
        var rec = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            base_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
        if rec.kind == EvalOutcomeKind.error_poisoned:
            return rec^
        if case .some(pl_unw) = _unwrap_param_list_pvalue(
            rec.value, dm, cf_ctx
        ):
            var mres = _eval_param_list_member_op[H](
                pl_unw[0],
                pl_unw[1],
                mname,
                SliceSpan.EMPTY,
                cargs,
                file_id,
                ast_idx,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            )
            if len(cargs) == 0:
                return _instantiate_if_param_list_type_val(mres, dm)
            return mres^
    if mname == "append" and len(cargs) >= 1:
        var rec = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            base_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
        if rec.kind == EvalOutcomeKind.error_poisoned:
            return rec^
        if case .mem_ref_val(raw_id, _) = rec.value:
            if (raw_id & _CT_LIST_BLOB_TAG) != 0:
                var av = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    cargs[0],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                )
                if av.kind == EvalOutcomeKind.error_poisoned:
                    return av^
                var lidx = Int(raw_id & UInt32(0x3FFF_FFFF))
                if lidx < len(cf_ctx.exec.ct_lists):
                    cf_ctx.exec.ct_lists[lidx].append(av.value)
                return EvalResult.ok(PValue.none_val())
    elif case .subscript(rbase, rsub_span) = bnode.kind:
        var rbu = dm.files.asts[Int(ast_idx)].unwrap_parens(rbase)
        if rbu.is_valid():
            if case .decl_ref(rsym, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(rbu).kind
            ):
                if (
                    rsym == StringInterner.SYM_REFLECT
                    or StdSymbols.classify_sym(rsym, dm.arenas.interner)[0]
                    == StdSymbolKind.reflected
                ):
                    var rsv = dm.files.asts[Int(ast_idx)].view_call_args(
                        rsub_span
                    )
                    if len(rsv) >= 1:
                        var rr_opt = _eval_reflect_ast_call[H](
                            mname,
                            rsv[0].value,
                            List[ExprId](),
                            cargs,
                            ast_idx,
                            file_id,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                        )
                        if rr_opt:
                            return rr_opt.take()
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_attr_resolved_fn[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    base_e: ExprId,
    msym: UInt32,
    cargs: List[ExprId],
    call_arg_kws: List[UInt32],
    resolved: _ResolvedAttrCallee,
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut ran_cand: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    ran_cand = False
    var cand_list_m = _select_fn_candidates(
        resolved.fn_hits,
        0,
        List[UInt32](),
        len(cargs),
        dm,
        diag,
        eff_site,
        receiver_is_instance=resolved.receiver_is_instance,
    )
    var cand_opt: Optional[DeclId]
    if len(cand_list_m) > 1:
        var dis_m = _disambiguate_comptime_fn_candidates[H](
            cand_list_m,
            List[Tuple[UInt32, PValue]](),
            len(cargs),
            call_arg_kws,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
            receiver_is_instance=resolved.receiver_is_instance,
            enclosing_struct_decls=resolved.struct_pdecls,
            enclosing_struct_vals=resolved.struct_sub_vals,
            enclosing_struct_concrete=resolved.struct_all_concrete,
            emit_ambiguous=(require_comptime and not is_unevaluated),
        )
        if case .some(amb_m) = dis_m[1]:
            return EvalResult.failed(amb_m)
        cand_opt = dis_m[0]
    else:
        cand_opt = _select_fn_candidate(
            resolved.fn_hits,
            0,
            List[UInt32](),
            len(cargs),
            dm,
            diag,
            eff_site,
            receiver_is_instance=resolved.receiver_is_instance,
        )
    if case .some(cand_fd) = cand_opt:
        ran_cand = True
        var fd = _unwrap_import_decl(dm, diag, cand_fd, eff_site)
        if (
            require_comptime
            and not is_unevaluated
            and resolved.receiver_is_instance
            and len(resolved.fn_hits) > 1
            and not _is_staticmethod_fn_decl(fd, dm, diag, eff_site)
        ):
            if case .some(st_cand) = _select_fn_candidate(
                resolved.fn_hits,
                0,
                List[UInt32](),
                len(cargs),
                dm,
                diag,
                eff_site,
                receiver_is_instance=False,
            ):
                var st_fd = _unwrap_import_decl(dm, diag, st_cand, eff_site)
                if _is_staticmethod_fn_decl(st_fd, dm, diag, eff_site):
                    fd = st_fd
        var fe = dm.arenas.decls.get_entry(fd).copy()
        if fe.is_erroneous:
            return EvalResult.failed(fe.primary_diag)
        if fe.kind == DeclKind.fn_decl:
            var arg_vals = List[PValue](capacity=len(cargs))
            var has_rt = False
            var rt_name = String("")
            var rec_val_opt: Optional[PValue] = None
            if not _is_staticmethod_fn_decl(fd, dm, diag, eff_site):
                if require_comptime and not is_unevaluated:
                    var rchk_rec = _is_runtime_var_expr[H](
                        file_id,
                        ast_idx,
                        base_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                    )
                    if rchk_rec[0]:
                        has_rt = True
                        rt_name = rchk_rec[1]
                    else:
                        var is_vp_len_m = False
                        if len(cargs) == 0 and msym == StringInterner.SYM_LEN:
                            var bbu_vp = dm.files.asts[
                                Int(ast_idx)
                            ].unwrap_parens(base_e)
                            if bbu_vp.is_valid():
                                if case .decl_ref(bsym_vp, _) = (
                                    dm.files.asts[Int(ast_idx)]
                                    .get_expr(bbu_vp)
                                    .kind
                                ):
                                    if (
                                        UInt32(bsym_vp)
                                        in cf_ctx.exec.variadic_pack_syms
                                    ):
                                        is_vp_len_m = True
                        if not is_vp_len_m:
                            var rec_eval = H.eval_comptime_ast_expr(
                                file_id,
                                ast_idx,
                                base_e,
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                require_comptime=True,
                                is_unevaluated=False,
                            )
                            if rec_eval.kind == EvalOutcomeKind.error_poisoned:
                                return rec_eval^
                            rec_val_opt = rec_eval.value
                elif resolved.receiver_is_instance and not is_unevaluated:
                    var rec_eval = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        base_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime=False,
                        is_unevaluated=False,
                    )
                    if rec_eval.kind != EvalOutcomeKind.error_poisoned:
                        rec_val_opt = rec_eval.value
            elif require_comptime and not is_unevaluated:
                if _should_scan_static_receiver[H](
                    file_id,
                    ast_idx,
                    base_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                ):
                    if case .some(rerr) = (
                        _scan_comptime_cond_for_runtime_value[H](
                            file_id,
                            ast_idx,
                            base_e,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                        )
                    ):
                        return EvalResult.failed(rerr)
            for ai in range(len(cargs)):
                var rchk = _is_runtime_var_expr[H](
                    file_id,
                    ast_idx,
                    cargs[ai],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                )
                if rchk[0]:
                    has_rt = True
                    rt_name = rchk[1]
                var ar = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    cargs[ai],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                )
                if ar.kind == EvalOutcomeKind.error_poisoned:
                    return ar^
                arg_vals.append(ar.value)
            return _eval_comptime_fn_call[H](
                fd,
                List[Tuple[UInt32, PValue]](),
                arg_vals,
                has_rt,
                rt_name,
                is_unevaluated,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                call_arg_kws=call_arg_kws,
                enclosing_struct_decls=resolved.struct_pdecls,
                enclosing_struct_vals=resolved.struct_sub_vals,
                enclosing_struct_concrete=resolved.struct_all_concrete,
                receiver_is_instance=resolved.receiver_is_instance,
                receiver_val=rec_val_opt,
                require_comptime=require_comptime,
            )
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_attr_static_fallback[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    base_e: ExprId,
    msym: UInt32,
    mname: String,
    cargs: List[ExprId],
    resolved: _ResolvedAttrCallee,
    ran_cand: Bool,
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if resolved.matched:
        if (
            not ran_cand
            and require_comptime
            and not is_unevaluated
            and len(resolved.fn_hits) > 0
        ):
            var all_static = True
            for fhi in range(len(resolved.fn_hits)):
                if not _is_staticmethod_fn_decl(
                    resolved.fn_hits[fhi], dm, diag, eff_site
                ):
                    all_static = False
                    break
            var is_vp_len_u = False
            if len(cargs) == 0 and msym == StringInterner.SYM_LEN:
                var bbu_vpu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
                if bbu_vpu.is_valid():
                    if case .decl_ref(bsym_vpu, _) = (
                        dm.files.asts[Int(ast_idx)].get_expr(bbu_vpu).kind
                    ):
                        if UInt32(bsym_vpu) in cf_ctx.exec.variadic_pack_syms:
                            is_vp_len_u = True
            if not all_static and not is_vp_len_u:
                var rec_eval = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    base_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=True,
                    is_unevaluated=False,
                )
                if rec_eval.kind == EvalOutcomeKind.error_poisoned:
                    return rec_eval^
            elif _should_scan_static_receiver[H](
                file_id,
                ast_idx,
                base_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
            ):
                if case .some(rerr) = (
                    _scan_comptime_cond_for_runtime_value[H](
                        file_id,
                        ast_idx,
                        base_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_site,
                    )
                ):
                    return EvalResult.failed(rerr)
    elif require_comptime and not is_unevaluated:
        if _should_scan_static_receiver[H](
            file_id, ast_idx, base_e, scope, dm, diag, ctx, cf_ctx
        ):
            if case .some(rerr) = (
                _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    base_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                )
            ):
                return EvalResult.failed(rerr)
        var rec_pl_tok = ctx.begin_speculative_diags()
        var rec_pl_r = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            base_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=False,
        )
        ctx.discard_speculative_diags(rec_pl_tok, diag)
        ctx.end_speculative_diags(rec_pl_tok, diag, commit=False)
        if rec_pl_r.kind != EvalOutcomeKind.error_poisoned:
            if case .some(pl_unw0) = _unwrap_param_list_pvalue(
                rec_pl_r.value, dm, cf_ctx
            ):
                var has_pl_attr0 = False
                var plt_nm0 = String("TypeList") if pl_unw0[1] else String(
                    "ParameterList"
                )
                var pl_sd_opt0 = _lookup_std_decl_by_name(
                    plt_nm0, scope, dm, diag, eff_site
                )
                var pl_sd0 = (
                    pl_sd_opt0.value() if pl_sd_opt0 else DeclId.INVALID
                )
                if dm.arenas.decls.is_valid_id(pl_sd0):
                    if not dm.arenas.decls.has_signature(pl_sd0):
                        try:
                            _ = dm.resolve_decl_signature(
                                diag, pl_sd0, eff_site
                            )
                        except:
                            pass
                    if dm.arenas.decls.has_signature(pl_sd0):
                        var pl_ms0 = dm.arenas.decls.get_signature(
                            pl_sd0
                        ).members_scope
                        if pl_ms0.is_valid():
                            var mh_pl0 = dm.arenas.scopes.lookup_local(
                                pl_ms0, msym
                            )
                            if len(mh_pl0) > 0:
                                has_pl_attr0 = True
                if not has_pl_attr0:
                    var did_pla0 = ctx._emit_diag(
                        diag,
                        "undefined-member",
                        eff_site,
                        String(
                            "'",
                            plt_nm0,
                            "' value has no attribute '",
                            mname,
                            "'",
                        ),
                    )
                    return EvalResult.failed(did_pla0)

    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_attr_ref[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    base_e: ExprId,
    msym: UInt32,
    cargs: List[ExprId],
    call_arg_kws: List[UInt32],
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var mname = String(dm.arenas.interner.resolve_ref(msym))
    var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
    if bu.is_valid():
        var h1 = False
        var r1 = _eval_call_attr_target_query(
            ast_idx, bu, msym, mname, scope, eff_site, dm, diag, ctx, cf_ctx, h1
        )
        if h1:
            return r1^
        var h2 = False
        var r2 = _eval_call_attr_builtin_methods[H](
            file_id,
            ast_idx,
            base_e,
            bu,
            msym,
            mname,
            cargs,
            scope,
            eff_site,
            int_tid,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
            h2,
        )
        if h2:
            return r2^
    var resolved = _resolve_attr_callee[H](
        file_id, ast_idx, base_e, msym, scope, dm, diag, ctx, cf_ctx, eff_site
    )
    if resolved.err_diag:
        return EvalResult.failed(resolved.err_diag.value())
    var ran_cand = False
    if resolved.matched:
        var h3 = False
        var r3 = _eval_call_attr_resolved_fn[H](
            file_id,
            ast_idx,
            base_e,
            msym,
            cargs,
            call_arg_kws,
            resolved,
            scope,
            eff_site,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
            ran_cand,
            h3,
        )
        if h3:
            return r3^
    var h4 = False
    var r4 = _eval_call_attr_static_fallback[H](
        file_id,
        ast_idx,
        base_e,
        msym,
        mname,
        cargs,
        resolved,
        ran_cand,
        scope,
        eff_site,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        h4,
    )
    if h4:
        return r4^
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_sub_attr_target_origin[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    rec_e: ExprId,
    r_msym: UInt32,
    sub_args: List[ExprId],
    cargs: List[ExprId],
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var is_unsup_tgt_err = (
        not cf_ctx.config.strict_target_asserts
        and dm.arenas.interner.resolve_ref(r_msym) == "unsupported_target_error"
    )
    if is_unsup_tgt_err or (
        len(cargs) == 0
        and len(sub_args) == 1
        and (
            r_msym == StringInterner.SYM_IS_TRIPLE
            or r_msym == StringInterner.SYM_IS_NVIDIA_GPU
            or r_msym == StringInterner.SYM_IS_AMD_GPU
            or r_msym == StringInterner.SYM_IS_APPLE_GPU
        )
    ):
        var rec_ct_u = dm.files.asts[Int(ast_idx)].unwrap_parens(rec_e)
        var is_ct_sub_rec = False
        if rec_ct_u.is_valid():
            var rec_ct_k = dm.files.asts[Int(ast_idx)].get_expr(rec_ct_u).kind
            if case .decl_ref(rec_ct_sym, _) = rec_ct_k:
                if (
                    StdSymbols.classify_sym(rec_ct_sym, dm.arenas.interner)[0]
                    == StdSymbolKind.compilation_target
                ):
                    is_ct_sub_rec = True
            elif case .call(rc_cal, rc_args) = rec_ct_k:
                if rc_args.is_empty():
                    var rc_cu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                        rc_cal
                    )
                    if rc_cu.is_valid():
                        if case .attr_ref(rc_b, rc_ms, _) = (
                            dm.files.asts[Int(ast_idx)].get_expr(rc_cu).kind
                        ):
                            if (
                                dm.arenas.interner.resolve_ref(rc_ms)
                                == "current"
                            ):
                                var rc_bu = dm.files.asts[
                                    Int(ast_idx)
                                ].unwrap_parens(rc_b)
                                if rc_bu.is_valid():
                                    if case .decl_ref(rc_bs, _) = (
                                        dm.files.asts[Int(ast_idx)]
                                        .get_expr(rc_bu)
                                        .kind
                                    ):
                                        if (
                                            StdSymbols.classify_sym(
                                                rc_bs,
                                                dm.arenas.interner,
                                            )[0]
                                            == StdSymbolKind.compilation_target
                                        ):
                                            is_ct_sub_rec = True
        if is_ct_sub_rec:
            if is_unsup_tgt_err:
                return EvalResult.ok(PValue.none_val())
            var sub_arg_s = Optional[String](None)
            if case .some(lit_s) = _extract_ast_string(
                dm.files.asts[Int(ast_idx)],
                sub_args[0],
                dm.arenas.interner,
            ):
                sub_arg_s = lit_s
            else:
                var sub_ev = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    sub_args[0],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=True,
                    is_unevaluated=is_unevaluated,
                )
                if case .string_val(ssym) = sub_ev.value:
                    sub_arg_s = String(dm.arenas.interner.resolve_ref(ssym))
            if case .some(qstr) = sub_arg_s:
                if r_msym == StringInterner.SYM_IS_TRIPLE:
                    return EvalResult.ok(
                        PValue.bool_val(
                            cf_ctx.config.target.matches_triple(qstr)
                        )
                    )
                if r_msym == StringInterner.SYM_IS_NVIDIA_GPU:
                    var ok_nv = cf_ctx.config.target.is_nvidia_gpu()
                    if ok_nv and qstr != "<any>":
                        ok_nv = cf_ctx.config.target.accel_arch == qstr
                    return EvalResult.ok(PValue.bool_val(ok_nv))
                if r_msym == StringInterner.SYM_IS_AMD_GPU:
                    var ok_amd = cf_ctx.config.target.is_amd_gpu()
                    if ok_amd and qstr != "<any>":
                        ok_amd = cf_ctx.config.target.accel_arch == qstr
                    return EvalResult.ok(PValue.bool_val(ok_amd))
                if r_msym == StringInterner.SYM_IS_APPLE_GPU:
                    var ok_ap = cf_ctx.config.target.is_apple_gpu()
                    if ok_ap and qstr != "<any>":
                        ok_ap = cf_ctx.config.target.accel_arch == qstr
                    return EvalResult.ok(PValue.bool_val(ok_ap))
    if r_msym == StringInterner.SYM_UNSAFE_ORIGIN_CAST:
        return H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            rec_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_sub_attr_plist_ops[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    rec_e: ExprId,
    r_msym: UInt32,
    r_mname: String,
    sub_span: SliceSpan,
    sub_args: List[ExprId],
    cargs: List[ExprId],
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if _is_param_list_static_op_name(r_mname):
        var rec_bu = dm.files.asts[Int(ast_idx)].unwrap_parens(rec_e)
        if rec_bu.is_valid():
            if case .decl_ref(rec_sym, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(rec_bu).kind
            ):
                var rec_tk = StdSymbols.classify_sym(
                    rec_sym, dm.arenas.interner
                )[0]
                if (
                    rec_tk == StdSymbolKind.type_list
                    or rec_tk == StdSymbolKind.parameter_list
                ):
                    var rec_tname = String(
                        dm.arenas.interner.resolve_ref(rec_sym)
                    )
                    var sres = _eval_param_list_static_op[H](
                        rec_tname,
                        r_mname,
                        sub_span,
                        file_id,
                        ast_idx,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_site,
                    )
                    if len(cargs) == 0:
                        return _instantiate_if_param_list_type_val(sres, dm)
                    return sres^
    if _is_param_list_member_op_name(r_mname):
        var rec_r = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            rec_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=False,
        )
        if rec_r.kind == EvalOutcomeKind.error_poisoned:
            return rec_r^
        if case .some(pl_unw) = (
            _unwrap_param_list_pvalue(rec_r.value, dm, cf_ctx)
        ):
            var mres = _eval_param_list_member_op[H](
                pl_unw[0],
                pl_unw[1],
                r_mname,
                sub_span,
                cargs,
                file_id,
                ast_idx,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            )
            if len(cargs) == 0:
                return _instantiate_if_param_list_type_val(mres, dm)
            return mres^
    else:
        var rec_r2 = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            rec_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=False,
        )
        if rec_r2.kind != EvalOutcomeKind.error_poisoned:
            if case .some(pl_unw2) = (
                _unwrap_param_list_pvalue(rec_r2.value, dm, cf_ctx)
            ):
                var has_pl_attr = False
                var plt_nm = String("TypeList") if pl_unw2[1] else String(
                    "ParameterList"
                )
                var pl_sd_opt = _lookup_std_decl_by_name(
                    plt_nm, scope, dm, diag, eff_site
                )
                var pl_sd = pl_sd_opt.value() if pl_sd_opt else DeclId.INVALID
                if dm.arenas.decls.is_valid_id(pl_sd):
                    if not dm.arenas.decls.has_signature(pl_sd):
                        try:
                            _ = dm.resolve_decl_signature(diag, pl_sd, eff_site)
                        except:
                            pass
                    if dm.arenas.decls.has_signature(pl_sd):
                        var pl_ms = dm.arenas.decls.get_signature(
                            pl_sd
                        ).members_scope
                        if pl_ms.is_valid():
                            var mh_pl = dm.arenas.scopes.lookup_local(
                                pl_ms, r_msym
                            )
                            if len(mh_pl) > 0:
                                has_pl_attr = True
                if not has_pl_attr:
                    var did_pla = ctx._emit_diag(
                        diag,
                        "undefined-member",
                        eff_site,
                        String(
                            "'",
                            plt_nm,
                            "' value has no attribute '",
                            r_mname,
                            "'",
                        ),
                    )
                    return EvalResult.failed(did_pla)
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_sub_list_span_defines[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    fsym: UInt32,
    fname: String,
    sub_args: List[ExprId],
    cargs: List[ExprId],
    call_arg_kws: List[UInt32],
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var fk_sub = StdSymbols.classify_sym(fsym, dm.arenas.interner)[0]
    if fk_sub == StdSymbolKind.list:
        var is_std_list = True
        var lhits: List[DeclId]
        try:
            lhits = dm.lookup_in_scope_with_wildcards(
                diag, scope, fsym, eff_site
            )
        except err:
            var did = ctx._emit_diag(
                diag,
                "decl-materialization-error",
                eff_site,
                String(err),
            )
            return EvalResult.failed(did)
        if len(lhits) == 0:
            lhits = dm.lookup_prelude_symbol(diag, fsym)
        if len(lhits) > 0:
            var ldecl = _unwrap_import_decl(dm, diag, lhits[0], eff_site)
            is_std_list = dm.is_std_package_decl(ldecl)
        if is_std_list:
            var items = List[PValue]()
            if (
                len(cargs) == 1
                and len(call_arg_kws) == 1
                and call_arg_kws[0] == 0
            ):
                var ar = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    cargs[0],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                )
                if ar.kind == EvalOutcomeKind.error_poisoned:
                    return ar^
                if case .param_list_val(_, espan) = (ar.value):
                    var elems = dm.arenas.param_exprs._snapshot_args(espan)
                    for ei in range(len(elems)):
                        var eev = eval_param_expr_with_inliner(
                            elems[ei],
                            ctx,
                            dm.arenas.types,
                            dm.arenas.param_exprs,
                            dm.arenas.origins,
                            dm.arenas.traits,
                            cf_ctx.memo.inliner,
                            diag,
                            eff_site,
                            emit_div_zero_error=require_comptime,
                        )
                        if eev.kind == EvalOutcomeKind.error_poisoned:
                            return eev^
                        items.append(eev.value)
                elif case .mem_ref_val(src_id, _) = (ar.value):
                    if (src_id & _CT_LIST_BLOB_TAG) != 0:
                        var src_lidx = Int(src_id & UInt32(0x3FFF_FFFF))
                        if src_lidx < len(cf_ctx.exec.ct_lists):
                            items = cf_ctx.exec.ct_lists[src_lidx].copy()
            var elem_tid = TypeId.INVALID
            if len(sub_args) >= 1:
                var et_r = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    sub_args[0],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=True,
                    is_unevaluated=True,
                )
                if et_r.kind != EvalOutcomeKind.error_poisoned:
                    if case .type_val(etid) = (et_r.value):
                        elem_tid = etid
                    elif case .singleton_val(etid) = (et_r.value):
                        elem_tid = etid
            var list_tid = dm.arenas.types.type_type()
            if elem_tid.is_valid():
                if case .some(ldecl) = (
                    _lookup_std_decl_by_name("List", scope, dm, diag, eff_site)
                ):
                    var elem_pe = dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.type_val(elem_tid))
                    )
                    var l_args: List[ParamExprId] = [elem_pe]
                    list_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(
                            ldecl,
                            dm.arenas.types.intern_param_slice(ImmSpan(l_args)),
                        )
                    )
            var lidx = UInt32(len(cf_ctx.exec.ct_lists))
            cf_ctx.exec.ct_lists.append(items^)
            cf_ctx.exec.ct_list_elem_types.append(elem_tid)
            cf_ctx.exec.ct_list_kind_names.append(String("List"))
            return EvalResult.ok(
                PValue.mem_ref_val(
                    _CT_LIST_BLOB_TAG | lidx,
                    list_tid,
                )
            )
    if fk_sub == StdSymbolKind.span:
        for ai in range(len(cargs)):
            var ar = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                cargs[ai],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime,
                is_unevaluated,
            )
            if ar.kind == EvalOutcomeKind.error_poisoned:
                return ar^
            if case .mem_ref_val(bid, btid) = ar.value:
                return EvalResult.ok(PValue.mem_ref_val(bid, btid))
        return EvalResult.ok(PValue.none_val())
    var def_opt = _eval_defines_call[H](
        fname,
        sub_args,
        cargs,
        ast_idx,
        file_id,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        eff_site,
    )
    if def_opt:
        return def_opt.take()
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_sub_external_call_pre[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    sub_args: List[ExprId],
    cargs: List[ExprId],
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut ext_sym: String,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    ext_sym = String("<unknown>")
    if len(sub_args) >= 1:
        var es_opt = _extract_ast_string(
            dm.files.asts[Int(ast_idx)],
            sub_args[0],
            dm.arenas.interner,
        )
        if es_opt:
            ext_sym = es_opt.take()
        else:
            var es_r = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                sub_args[0],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if es_r.kind == EvalOutcomeKind.error_poisoned:
                return es_r^
            if case .string_val(esym) = es_r.value:
                ext_sym = String(dm.arenas.interner.resolve_ref(esym))
    if _is_asyncrt_extern(ext_sym):
        if is_unevaluated or cf_ctx.exec.in_unevaluated_probe:
            return EvalResult.ok(
                _record_opaque_rt_expr(
                    dm,
                    cf_ctx,
                    True,
                    TypeId.INVALID,
                    is_confirmed_rt=True,
                )
            )
        var did = ctx._emit_diag(
            diag,
            "comptime-asyncrt-unsupported",
            eff_site,
            "cannot evaluate asyncrt/concurrency runtime call '"
            + ext_sym
            + "' at compile time",
        )
        return EvalResult.failed(did)
    if _is_allowed_builtin_extern(ext_sym):
        if ext_sym == "malloc":
            var alloc_sz: UInt64 = 8
            if len(cargs) >= 1:
                var sr = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    cargs[0],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=True,
                )
                if sr.kind == EvalOutcomeKind.error_poisoned:
                    return sr^
                if case .int_val(iv, _) = sr.value:
                    if iv > 0:
                        alloc_sz = UInt64(iv)
            var tmp_diags = List[PendingDiag]()
            var bid_opt = cf_ctx.exec.vm_state.alloc_blob(
                ctx.budget,
                MemoryKind.heap,
                alloc_sz,
                eff_site,
                tmp_diags,
            )
            if bid_opt:
                return EvalResult.ok(
                    PValue.mem_ref_val(bid_opt.value(), int_tid)
                )
            return EvalResult.ok(PValue.none_val())
        if ext_sym == "free" and len(cargs) >= 1:
            var fr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                cargs[0],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if fr.kind == EvalOutcomeKind.error_poisoned:
                return fr^
            if case .mem_ref_val(bid, _) = fr.value:
                if (bid & _CT_LIST_BLOB_TAG) == 0:
                    var tmp_diags = List[PendingDiag]()
                    _ = cf_ctx.exec.vm_state.free_blob(bid, eff_site, tmp_diags)
        return EvalResult.ok(PValue.none_val())
    if cf_ctx.config.ffi_policy == ComptimeFFIPolicy.disabled_lsp:
        if is_unevaluated or cf_ctx.exec.in_unevaluated_probe:
            return EvalResult.ok(
                _record_opaque_rt_expr(
                    dm,
                    cf_ctx,
                    True,
                    TypeId.INVALID,
                    is_confirmed_rt=True,
                )
            )
        var did = ctx._emit_diag(
            diag,
            "comptime-external-call",
            eff_site,
            "comptime C-FFI is disabled by LSP policy for external symbol '"
            + ext_sym
            + "'",
        )
        return EvalResult.failed(did)
    if not (
        cf_ctx.config.allow_comptime_ffi
        and len(cf_ctx.config.interpreter_libs) > 0
    ):
        if is_unevaluated or cf_ctx.exec.in_unevaluated_probe:
            return EvalResult.ok(
                _record_opaque_rt_expr(
                    dm,
                    cf_ctx,
                    True,
                    TypeId.INVALID,
                    is_confirmed_rt=True,
                )
            )
        var did = ctx._emit_diag(
            diag,
            "comptime-external-call",
            eff_site,
            "cannot call external FFI symbol '"
            + ext_sym
            + "' in comptime context",
        )
        return EvalResult.failed(did)
    if len(cargs) > 6:
        var did = ctx._emit_diag(
            diag,
            "comptime-external-call",
            eff_site,
            "external FFI call '" + ext_sym + "' exceeds 6-argument limit",
        )
        return EvalResult.failed(did)
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_sub_external_call_invoke[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    ext_sym: String,
    sub_args: List[ExprId],
    cargs: List[ExprId],
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
) -> EvalResult:
    var ffi_args = List[FFIArgValue](capacity=len(cargs))
    for ai in range(len(cargs)):
        var ar = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            cargs[ai],
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=True,
        )
        if ar.kind == EvalOutcomeKind.error_poisoned:
            return ar^
        var arg_val_opt = classify_ffi_pvalue(
            ar.value,
            dm.arenas.types,
            dm.arenas.decls,
            dm.arenas.param_exprs,
            dm.arenas.interner,
        )
        if case .some(av) = arg_val_opt:
            ffi_args.append(av)
        else:
            var did = ctx._emit_diag(
                diag,
                "comptime-ffi-unsupported-abi",
                eff_site,
                "external FFI call '"
                + ext_sym
                + "' has unsupported C-ABI argument type",
            )
            return EvalResult.failed(did)
    var ret_kind_opt = Optional[FFIArgKind](FFIArgKind.i64)
    var ret_tid = TypeId.INVALID
    if len(sub_args) >= 2:
        var rtu = dm.files.asts[Int(ast_idx)].unwrap_parens(sub_args[1])
        if rtu.is_valid():
            var rtk = dm.files.asts[Int(ast_idx)].get_expr(rtu).kind
            if case .none_lit() = rtk:
                ret_kind_opt = FFIArgKind.void_ret
            else:
                var _sp_rt = diag.begin_spec_scope()
                var r_eval = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    sub_args[1],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                )
                diag.end_spec_scope_rollback(_sp_rt)
                var got_from_type = False
                if r_eval.kind != EvalOutcomeKind.error_poisoned:
                    var cand_rt_tid = TypeId.INVALID
                    if case .type_val(rt_eval_tid) = (r_eval.value):
                        cand_rt_tid = rt_eval_tid
                    elif case .singleton_val(rt_eval_tid) = (r_eval.value):
                        cand_rt_tid = rt_eval_tid
                    if cand_rt_tid.is_valid() and Int(cand_rt_tid.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        var crt = dm.arenas.types.resolve_canonical(cand_rt_tid)
                        var is_concrete_rt = True
                        if crt.is_valid() and Int(crt.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(crt).kind:
                                case (
                                    .type_type()
                                    | .mlir_deferred_type(_)
                                    | .error_type(_)
                                ):
                                    is_concrete_rt = False
                                case _:
                                    pass
                        if is_concrete_rt:
                            ret_tid = cand_rt_tid
                            ret_kind_opt = classify_ffi_arg_type(
                                dm.arenas.types,
                                dm.arenas.decls,
                                dm.arenas.param_exprs,
                                dm.arenas.interner,
                                cand_rt_tid,
                                is_return=True,
                            )
                            got_from_type = True
                if not got_from_type:
                    if case .decl_ref(rsym, _) = rtk:
                        ret_kind_opt = classify_ffi_type_name(
                            String(dm.arenas.interner.resolve_ref(rsym)),
                            is_return=True,
                        )
                    else:
                        ret_kind_opt = None
    if not ret_kind_opt:
        var did = ctx._emit_diag(
            diag,
            "comptime-ffi-unsupported-abi",
            eff_site,
            "external FFI call '"
            + ext_sym
            + "' has unsupported C-ABI return type",
        )
        return EvalResult.failed(did)
    var ret_kind = ret_kind_opt.value()
    var ffi_res = invoke_ffi_from_libs(
        ext_sym,
        ffi_args,
        ret_kind,
        cf_ctx.config.interpreter_libs,
        cf_ctx.exec.vm_state.ffi_cache,
        cf_ctx.config.ffi_policy,
    )
    if not ffi_res.is_ok():
        var did = ctx._emit_diag(
            diag,
            ffi_res.err_code,
            eff_site,
            ffi_res.err_msg,
        )
        return EvalResult.failed(did)
    match ret_kind:
        case .void_ret:
            return EvalResult.ok(PValue.none_val())
        case .f64:
            var eff_f64 = (
                ret_tid if ret_tid.is_valid() else dm.arenas.types.intern(
                    TypeKind.mlir_opaque_type(StringInterner.SYM_F64)
                )
            )
            return EvalResult.ok(
                PValue.float_val(ffi_res.ret_val.raw_bits, eff_f64)
            )
        case .i32:
            var eff_i32 = ret_tid if ret_tid.is_valid() else int_tid
            return EvalResult.ok(
                PValue.int_val(
                    Int64(ffi_res.ret_val.as_i32()),
                    eff_i32,
                )
            )
        case _:
            var eff_i64 = ret_tid if ret_tid.is_valid() else int_tid
            return EvalResult.ok(
                PValue.int_val(ffi_res.ret_val.as_i64(), eff_i64)
            )


@inline(.never)
def _eval_call_sub_decl_fn[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    fsym: UInt32,
    fname: String,
    sub_args: List[ExprId],
    sub_kw_syms: List[UInt32],
    cargs: List[ExprId],
    call_arg_kws: List[UInt32],
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if fsym == StringInterner.SYM_MATERIALIZE and len(sub_args) >= 1:
        var mr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            sub_args[0],
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=True,
        )
        if mr.kind == EvalOutcomeKind.error_poisoned:
            return mr^
        var mat_tid = dm.arenas.types.type_type()
        var mat_tname = String("Value")
        if case .struct_val(st, _) = mr.value:
            mat_tid = st
            if st.is_valid() and Int(st.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(sd, _) = dm.arenas.types.get(st).kind:
                    mat_tname = String(
                        dm.arenas.interner.resolve_ref(
                            dm.arenas.decls.get_entry(sd).name_sym
                        )
                    )
        return materialize_pvalue(
            mr.value,
            mat_tid,
            is_explicit_materialize=True,
            is_implicitly_copyable=True,
            type_name=mat_tname,
            val_name="materialize",
            state=cf_ctx.exec.vm_state,
            self_storage_blob=0xFFFF_FFFF,
            self_storage_offset=0,
            ctx=ctx,
            type_arena=dm.arenas.types,
            origin_arena=dm.arenas.origins,
            expr_store=dm.arenas.param_exprs,
            diag=diag,
            span=eff_site,
        )
    var fsym_id: UInt32 = fsym
    var fhits: List[DeclId]
    try:
        fhits = dm.lookup_in_scope_with_wildcards(
            diag, scope, fsym_id, eff_site
        )
    except err:
        var did = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            eff_site,
            String(err),
        )
        return EvalResult.failed(did)
    var cand_list_s = _select_fn_candidates(
        fhits,
        len(sub_args),
        sub_kw_syms,
        len(cargs),
        dm,
        diag,
        eff_site,
    )
    if len(cand_list_s) > 0:
        var sub_vals = List[Tuple[UInt32, PValue]](capacity=len(sub_args))
        for si in range(len(sub_args)):
            var sr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                sub_args[si],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if sr.kind == EvalOutcomeKind.error_poisoned:
                return sr^
            sub_vals.append((sub_kw_syms[si], sr.value))
        var cand_opt = Optional[DeclId](cand_list_s[0])
        if len(cand_list_s) > 1:
            var dis_s = _disambiguate_comptime_fn_candidates[H](
                cand_list_s,
                sub_vals,
                len(cargs),
                call_arg_kws,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                fallback_first_on_all_fail=True,
                emit_ambiguous=(require_comptime and not is_unevaluated),
            )
            if case .some(amb_s) = dis_s[1]:
                return EvalResult.failed(amb_s)
            cand_opt = dis_s[0]
        if case .some(cand_fd) = cand_opt:
            var fd = _unwrap_import_decl(dm, diag, cand_fd, eff_site)
            var fe = dm.arenas.decls.get_entry(fd).copy()
            if fe.kind == DeclKind.fn_decl:
                var arg_vals = List[PValue](capacity=len(cargs))
                var has_rt = False
                var rt_name = String("")
                for ai in range(len(cargs)):
                    var rchk = _is_runtime_var_expr[H](
                        file_id,
                        ast_idx,
                        cargs[ai],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                    )
                    if rchk[0]:
                        has_rt = True
                        rt_name = rchk[1]
                    var ar_ia = _try_eval_inferred_attr_fn_arg[H](
                        fd,
                        ai,
                        call_arg_kws,
                        cargs[ai],
                        ast_idx,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_site,
                    )
                    var ar = ar_ia.value().copy() if ar_ia else H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        cargs[ai],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime,
                        is_unevaluated,
                    )
                    if ar.kind == EvalOutcomeKind.error_poisoned:
                        return ar^
                    arg_vals.append(ar.value)
                return _eval_comptime_fn_call[H](
                    fd,
                    sub_vals,
                    arg_vals,
                    has_rt,
                    rt_name,
                    is_unevaluated,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    call_arg_kws=call_arg_kws,
                    require_comptime=require_comptime,
                )
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_sub_attr_method_call[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    rec_e: ExprId,
    msym: UInt32,
    sub_args: List[ExprId],
    sub_kw_syms: List[UInt32],
    cargs: List[ExprId],
    call_arg_kws: List[UInt32],
    resolved: _ResolvedAttrCallee,
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut had_cands: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    had_cands = False
    var cand_list_a = _select_fn_candidates(
        resolved.fn_hits,
        len(sub_args),
        sub_kw_syms,
        len(cargs),
        dm,
        diag,
        eff_site,
        receiver_is_instance=resolved.receiver_is_instance,
    )
    if len(cand_list_a) > 0:
        had_cands = True
        var sub_vals = List[Tuple[UInt32, PValue]](capacity=len(sub_args))
        for si in range(len(sub_args)):
            var sr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                sub_args[si],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if sr.kind == EvalOutcomeKind.error_poisoned:
                return sr^
            sub_vals.append((sub_kw_syms[si], sr.value))
        var cand_opt = Optional[DeclId](cand_list_a[0])
        if len(cand_list_a) > 1:
            var dis_a = _disambiguate_comptime_fn_candidates[H](
                cand_list_a,
                sub_vals,
                len(cargs),
                call_arg_kws,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                receiver_is_instance=resolved.receiver_is_instance,
                enclosing_struct_decls=resolved.struct_pdecls,
                enclosing_struct_vals=resolved.struct_sub_vals,
                enclosing_struct_concrete=resolved.struct_all_concrete,
                fallback_first_on_all_fail=True,
                emit_ambiguous=(require_comptime and not is_unevaluated),
            )
            if case .some(amb_a) = dis_a[1]:
                return EvalResult.failed(amb_a)
            cand_opt = dis_a[0]
        if case .some(cand_fd) = cand_opt:
            var fd = _unwrap_import_decl(dm, diag, cand_fd, eff_site)
            var fe = dm.arenas.decls.get_entry(fd).copy()
            if fe.kind == DeclKind.fn_decl:
                var arg_vals = List[PValue](capacity=len(cargs))
                var has_rt = False
                var rt_name = String("")
                var rec_val_opt: Optional[PValue] = None
                if not _is_staticmethod_fn_decl(fd, dm, diag, eff_site):
                    if require_comptime and not is_unevaluated:
                        var rchk_rec = _is_runtime_var_expr[H](
                            file_id,
                            ast_idx,
                            rec_e,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                        )
                        if rchk_rec[0]:
                            has_rt = True
                            rt_name = rchk_rec[1]
                        else:
                            var rec_eval = H.eval_comptime_ast_expr(
                                file_id,
                                ast_idx,
                                rec_e,
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                require_comptime=True,
                                is_unevaluated=False,
                            )
                            if rec_eval.kind == EvalOutcomeKind.error_poisoned:
                                return rec_eval^
                            rec_val_opt = rec_eval.value
                    elif resolved.receiver_is_instance and not is_unevaluated:
                        var rec_eval = H.eval_comptime_ast_expr(
                            file_id,
                            ast_idx,
                            rec_e,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            require_comptime=False,
                            is_unevaluated=False,
                        )
                        if rec_eval.kind != EvalOutcomeKind.error_poisoned:
                            rec_val_opt = rec_eval.value
                elif (
                    require_comptime
                    and not is_unevaluated
                    and _should_scan_static_receiver[H](
                        file_id,
                        ast_idx,
                        rec_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                    )
                ):
                    if case .some(rerr) = (
                        _scan_comptime_cond_for_runtime_value[H](
                            file_id,
                            ast_idx,
                            rec_e,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                        )
                    ):
                        return EvalResult.failed(rerr)
                for ai in range(len(cargs)):
                    var rchk = _is_runtime_var_expr[H](
                        file_id,
                        ast_idx,
                        cargs[ai],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                    )
                    if rchk[0]:
                        has_rt = True
                        rt_name = rchk[1]
                    var ar = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        cargs[ai],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime,
                        is_unevaluated,
                    )
                    if ar.kind == EvalOutcomeKind.error_poisoned:
                        return ar^
                    arg_vals.append(ar.value)
                return _eval_comptime_fn_call[H](
                    fd,
                    sub_vals,
                    arg_vals,
                    has_rt,
                    rt_name,
                    is_unevaluated,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    call_arg_kws=call_arg_kws,
                    enclosing_struct_decls=resolved.struct_pdecls,
                    enclosing_struct_vals=resolved.struct_sub_vals,
                    enclosing_struct_concrete=resolved.struct_all_concrete,
                    receiver_is_instance=resolved.receiver_is_instance,
                    receiver_val=rec_val_opt,
                    require_comptime=require_comptime,
                )
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_sub_attr_static_fallback[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    rec_e: ExprId,
    msym: UInt32,
    cargs: List[ExprId],
    resolved: _ResolvedAttrCallee,
    had_cands: Bool,
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if resolved.matched:
        if (
            not had_cands
            and require_comptime
            and not is_unevaluated
            and len(resolved.fn_hits) > 0
        ):
            var all_static = True
            for fhi in range(len(resolved.fn_hits)):
                if not _is_staticmethod_fn_decl(
                    resolved.fn_hits[fhi], dm, diag, eff_site
                ):
                    all_static = False
                    break
            var is_vp_len_call = False
            if len(cargs) == 0 and msym == StringInterner.SYM_LEN:
                var rbu_vp = dm.files.asts[Int(ast_idx)].unwrap_parens(rec_e)
                if rbu_vp.is_valid():
                    if case .decl_ref(rsym_vp, _) = (
                        dm.files.asts[Int(ast_idx)].get_expr(rbu_vp).kind
                    ):
                        if UInt32(rsym_vp) in cf_ctx.exec.variadic_pack_syms:
                            is_vp_len_call = True
            if not all_static and not is_vp_len_call:
                var rec_eval = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    rec_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=True,
                    is_unevaluated=False,
                )
                if rec_eval.kind == EvalOutcomeKind.error_poisoned:
                    return rec_eval^
            elif _should_scan_static_receiver[H](
                file_id,
                ast_idx,
                rec_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
            ):
                if case .some(rerr) = (
                    _scan_comptime_cond_for_runtime_value[H](
                        file_id,
                        ast_idx,
                        rec_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_site,
                    )
                ):
                    return EvalResult.failed(rerr)
    elif (
        require_comptime
        and not is_unevaluated
        and _should_scan_static_receiver[H](
            file_id, ast_idx, rec_e, scope, dm, diag, ctx, cf_ctx
        )
    ):
        if case .some(rerr) = (
            _scan_comptime_cond_for_runtime_value[H](
                file_id,
                ast_idx,
                rec_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            )
        ):
            return EvalResult.failed(rerr)

    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_sub_decl[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    fsym: UInt32,
    sub_args: List[ExprId],
    sub_kw_syms: List[UInt32],
    cargs: List[ExprId],
    call_arg_kws: List[UInt32],
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var fname = String(dm.arenas.interner.resolve_ref(fsym))
    var h1 = False
    var r1 = _eval_call_sub_list_span_defines[H](
        file_id,
        ast_idx,
        fsym,
        fname,
        sub_args,
        cargs,
        call_arg_kws,
        scope,
        eff_site,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        h1,
    )
    if h1:
        return r1^
    if fsym == StringInterner.SYM_EXTERNAL_CALL:
        var ext_sym = String()
        var he = False
        var re = _eval_call_sub_external_call_pre[H](
            file_id,
            ast_idx,
            sub_args,
            cargs,
            scope,
            eff_site,
            int_tid,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
            ext_sym,
            he,
        )
        if he:
            return re^
        return _eval_call_sub_external_call_invoke[H](
            file_id,
            ast_idx,
            ext_sym,
            sub_args,
            cargs,
            scope,
            eff_site,
            int_tid,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
    return _eval_call_sub_decl_fn[H](
        file_id,
        ast_idx,
        fsym,
        fname,
        sub_args,
        sub_kw_syms,
        cargs,
        call_arg_kws,
        scope,
        eff_site,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        handled,
    )


@inline(.never)
def _eval_call_sub_attr[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    rec_e: ExprId,
    msym: UInt32,
    sub_span: SliceSpan,
    sub_args: List[ExprId],
    sub_kw_syms: List[UInt32],
    cargs: List[ExprId],
    call_arg_kws: List[UInt32],
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var r_mname = String(dm.arenas.interner.resolve_ref(msym))
    var h1 = False
    var r1 = _eval_call_sub_attr_target_origin[H](
        file_id,
        ast_idx,
        rec_e,
        msym,
        sub_args,
        cargs,
        scope,
        eff_site,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        h1,
    )
    if h1:
        return r1^
    var h2 = False
    var r2 = _eval_call_sub_attr_plist_ops[H](
        file_id,
        ast_idx,
        rec_e,
        msym,
        r_mname,
        sub_span,
        sub_args,
        cargs,
        scope,
        eff_site,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        h2,
    )
    if h2:
        return r2^
    var resolved = _resolve_attr_callee[H](
        file_id, ast_idx, rec_e, msym, scope, dm, diag, ctx, cf_ctx, eff_site
    )
    if resolved.err_diag:
        return EvalResult.failed(resolved.err_diag.value())
    var had_cands = False
    if resolved.matched:
        var h3 = False
        var r3 = _eval_call_sub_attr_method_call[H](
            file_id,
            ast_idx,
            rec_e,
            msym,
            sub_args,
            sub_kw_syms,
            cargs,
            call_arg_kws,
            resolved,
            scope,
            eff_site,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
            had_cands,
            h3,
        )
        if h3:
            return r3^
    return _eval_call_sub_attr_static_fallback[H](
        file_id,
        ast_idx,
        rec_e,
        msym,
        cargs,
        resolved,
        had_cands,
        scope,
        eff_site,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        handled,
    )


@inline(.never)
def _eval_call_subscript[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    sub_base: ExprId,
    sub_span: SliceSpan,
    cargs: List[ExprId],
    call_arg_kws: List[UInt32],
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_span)
    var sub_args = List[ExprId](capacity=len(sview))
    var sub_kw_syms = List[UInt32](capacity=len(sview))
    for i in range(len(sview)):
        sub_args.append(sview[i].value)
        sub_kw_syms.append(sview[i].keyword_sym)
    var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sub_base)
    if sbu.is_valid():
        var sb_node = dm.files.asts[Int(ast_idx)].get_expr(sbu)
        if case .decl_ref(fsym, _) = sb_node.kind:
            return _eval_call_sub_decl[H](
                file_id,
                ast_idx,
                fsym,
                sub_args,
                sub_kw_syms,
                cargs,
                call_arg_kws,
                scope,
                eff_site,
                int_tid,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime,
                is_unevaluated,
                handled,
            )
        elif case .attr_ref(rec_e, msym, _) = sb_node.kind:
            return _eval_call_sub_attr[H](
                file_id,
                ast_idx,
                rec_e,
                msym,
                sub_span,
                sub_args,
                sub_kw_syms,
                cargs,
                call_arg_kws,
                scope,
                eff_site,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime,
                is_unevaluated,
                handled,
            )
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_decl_builtins[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    fsym: UInt32,
    fname: String,
    cargs: List[ExprId],
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut fhits: List[DeclId],
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if fsym == StringInterner.SYM_HAS_ACCEL:
        return EvalResult.ok(
            PValue.bool_val(cf_ctx.config.target.has_accelerator())
        )
    if fsym == StringInterner.SYM_LEN_LOWER and len(cargs) >= 1:
        var lr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            cargs[0],
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
        if lr.kind == EvalOutcomeKind.error_poisoned:
            return lr^
        if case .mem_ref_val(raw_id, _) = lr.value:
            if (raw_id & _CT_LIST_BLOB_TAG) != 0:
                var lidx = Int(raw_id & UInt32(0x3FFF_FFFF))
                if lidx < len(cf_ctx.exec.ct_lists):
                    return EvalResult.ok(
                        PValue.int_val(
                            Int64(len(cf_ctx.exec.ct_lists[lidx])),
                            int_tid,
                        )
                    )
        elif case .some(pl_unw) = _unwrap_param_list_pvalue(
            lr.value, dm, cf_ctx
        ):
            if case .param_list_val(_, espan) = pl_unw[0]:
                return EvalResult.ok(
                    PValue.int_val(Int64(espan.count), int_tid)
                )
            return eval_param_list_size(
                _pvalue_to_param_expr(dm.arenas.param_exprs, pl_unw[0]),
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cf_ctx.memo.inliner,
                diag,
                eff_site,
            )
        elif case .struct_val(sv_tid, fspan) = lr.value:
            if fspan.is_empty():
                var sv_k = dm.arenas.std_symbols.kind_of_type_or_unmounted_mock(
                    sv_tid,
                    dm.arenas.types,
                    dm.arenas.decls,
                    dm.arenas.interner,
                )
                if (
                    sv_k == StdSymbolKind.dict
                    or sv_k == StdSymbolKind.set
                    or sv_k == StdSymbolKind.list
                ):
                    return EvalResult.ok(PValue.int_val(0, int_tid))
    if fname == "alloc":
        var tmp_diags = List[PendingDiag]()
        var b_opt = cf_ctx.exec.vm_state.alloc_blob(
            ctx.budget,
            MemoryKind.heap,
            UInt64(8),
            eff_site,
            tmp_diags,
        )
        if b_opt:
            return EvalResult.ok(PValue.mem_ref_val(b_opt.value(), int_tid))
    if fname == "dealloc" and len(cargs) >= 1:
        var dr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            cargs[0],
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
        if dr.kind == EvalOutcomeKind.error_poisoned:
            return dr^
        if case .mem_ref_val(bid, _) = dr.value:
            if (bid & _CT_LIST_BLOB_TAG) == 0:
                var tmp_diags = List[PendingDiag]()
                _ = cf_ctx.exec.vm_state.free_blob(bid, eff_site, tmp_diags)
        return EvalResult.ok(PValue.none_val())
    var fsym_id: UInt32 = fsym
    try:
        fhits = dm.lookup_in_scope_with_wildcards(
            diag, scope, fsym_id, eff_site
        )
    except err:
        var did = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            eff_site,
            String(err),
        )
        return EvalResult.failed(did)
    if len(cargs) == 0:
        var is_std_or_unshadowed = len(fhits) == 0
        if len(fhits) > 0:
            var fh0 = _unwrap_import_decl(dm, diag, fhits[0], eff_site)
            if dm.arenas.decls.is_valid_id(fh0) and dm.is_std_package_decl(fh0):
                is_std_or_unshadowed = True
                if fsym == StringInterner.SYM_IS_64BIT:
                    return EvalResult.ok(
                        PValue.bool_val(cf_ctx.config.target.is_64bit())
                    )
                if fsym == StringInterner.SYM_IS_32BIT:
                    return EvalResult.ok(
                        PValue.bool_val(cf_ctx.config.target.is_32bit())
                    )
                if fname == "is_little_endian":
                    return EvalResult.ok(PValue.bool_val(True))
                if fname == "is_big_endian":
                    return EvalResult.ok(PValue.bool_val(False))
        if is_std_or_unshadowed:
            if fname == "os_is_linux":
                return EvalResult.ok(
                    PValue.bool_val(cf_ctx.config.target.is_linux())
                )
            if fname == "os_is_macos":
                return EvalResult.ok(
                    PValue.bool_val(cf_ctx.config.target.is_macos())
                )
            if fname == "os_is_windows":
                return EvalResult.ok(
                    PValue.bool_val(cf_ctx.config.target.is_windows())
                )
            if fsym == StringInterner.SYM_HAS_NVIDIA_GPU_ACCEL:
                return EvalResult.ok(
                    PValue.bool_val(
                        cf_ctx.config.target.has_nvidia_gpu_accelerator()
                    )
                )
            if fsym == StringInterner.SYM_HAS_AMD_GPU_ACCEL:
                return EvalResult.ok(
                    PValue.bool_val(
                        cf_ctx.config.target.has_amd_gpu_accelerator()
                    )
                )
            if fsym == StringInterner.SYM_HAS_APPLE_GPU_ACCEL:
                return EvalResult.ok(
                    PValue.bool_val(
                        cf_ctx.config.target.has_apple_gpu_accelerator()
                    )
                )
            if fsym == StringInterner.SYM_IS_GPU:
                return EvalResult.ok(
                    PValue.bool_val(cf_ctx.config.target.is_gpu())
                )
            if fsym == StringInterner.SYM_IS_NVIDIA_GPU:
                return EvalResult.ok(
                    PValue.bool_val(cf_ctx.config.target.is_nvidia_gpu())
                )
            if fsym == StringInterner.SYM_IS_AMD_GPU:
                return EvalResult.ok(
                    PValue.bool_val(cf_ctx.config.target.is_amd_gpu())
                )
            if fsym == StringInterner.SYM_IS_APPLE_GPU:
                return EvalResult.ok(
                    PValue.bool_val(cf_ctx.config.target.is_apple_gpu())
                )
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_decl_user_fn[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    fsym: UInt32,
    fhits: List[DeclId],
    cargs: List[ExprId],
    call_arg_kws: List[UInt32],
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var bare_list = _select_fn_candidates(
        fhits,
        0,
        List[UInt32](),
        len(cargs),
        dm,
        diag,
        eff_site,
    )
    var bare_cand: Optional[DeclId]
    if len(bare_list) > 1:
        var dis_b = _disambiguate_comptime_fn_candidates[H](
            bare_list,
            List[Tuple[UInt32, PValue]](),
            len(cargs),
            call_arg_kws,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
            emit_ambiguous=(require_comptime and not is_unevaluated),
        )
        if case .some(amb_b) = dis_b[1]:
            return EvalResult.failed(amb_b)
        bare_cand = dis_b[0]
    else:
        bare_cand = _select_fn_candidate(
            fhits,
            0,
            List[UInt32](),
            len(cargs),
            dm,
            diag,
            eff_site,
        )
    if case .some(fd0) = bare_cand:
        var fd = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, fd0
        )
        var fe = dm.arenas.decls.get_entry(fd).copy()
        if fe.is_erroneous:
            return EvalResult.failed(fe.primary_diag)
        if fe.kind == DeclKind.fn_decl:
            var arg_vals = List[PValue](capacity=len(cargs))
            var has_rt = False
            var rt_name = String("")
            for ai in range(len(cargs)):
                var rchk = _is_runtime_var_expr[H](
                    file_id,
                    ast_idx,
                    cargs[ai],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                )
                if rchk[0]:
                    has_rt = True
                    rt_name = rchk[1]
                var ar_ia2 = _try_eval_inferred_attr_fn_arg[H](
                    fd,
                    ai,
                    call_arg_kws,
                    cargs[ai],
                    ast_idx,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                )
                var ar = ar_ia2.value().copy() if ar_ia2 else H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    cargs[ai],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                )
                if ar.kind == EvalOutcomeKind.error_poisoned:
                    return ar^
                arg_vals.append(ar.value)
            if (
                dm.is_std_package_decl(fd)
                and dm.arenas.interner.resolve_ref(fe.name_sym)
                == "next_power_of_two"
                and len(arg_vals) == 1
            ):
                if case .int_val(np_iv, np_itid) = arg_vals[0]:
                    var np_p2: Int64 = 1
                    var np_ok = True
                    if np_iv > 1:
                        while np_p2 < np_iv:
                            if np_p2 > (Int64.max // 2):
                                np_ok = False
                                break
                            np_p2 *= 2
                    if np_ok:
                        return EvalResult.ok(PValue.int_val(np_p2, np_itid))
            return _eval_comptime_fn_call[H](
                fd,
                List[Tuple[UInt32, PValue]](),
                arg_vals,
                has_rt,
                rt_name,
                is_unevaluated,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                call_arg_kws=call_arg_kws,
                require_comptime=require_comptime,
            )
        if (
            fe.kind == DeclKind.struct_decl
            or fe.kind == DeclKind.enum_decl
            or fe.kind == DeclKind.union_decl
        ):
            var f_pes = List[ParamExprId](capacity=len(cargs))
            for ai in range(len(cargs)):
                var ar = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    cargs[ai],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                )
                if ar.kind == EvalOutcomeKind.error_poisoned:
                    return ar^
                f_pes.append(
                    _pvalue_to_param_expr(dm.arenas.param_exprs, ar.value)
                )
            var stid = dm.arenas.types.intern(
                TypeKind.struct_type(fd, SliceSpan.EMPTY)
            )
            if case .some(werr) = (
                _discharge_struct_where_constraints[H](
                    fd, stid, dm, diag, ctx, cf_ctx, eff_site
                )
            ):
                return EvalResult.failed(werr)
            return EvalResult.ok(
                PValue.struct_val(
                    stid,
                    dm.arenas.param_exprs.push_args(ImmSpan(f_pes)),
                )
            )
    if not is_unevaluated and len(cargs) > 0:
        for ai in range(len(cargs)):
            var ar = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                cargs[ai],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime,
            )
            if ar.kind == EvalOutcomeKind.error_poisoned:
                return ar^

    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_call_decl_ref[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    fsym: UInt32,
    cargs: List[ExprId],
    call_arg_kws: List[UInt32],
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    var fname = String(dm.arenas.interner.resolve_ref(fsym))
    var fhits = List[DeclId]()
    var h1 = False
    var r1 = _eval_call_decl_builtins[H](
        file_id,
        ast_idx,
        fsym,
        fname,
        cargs,
        scope,
        eff_site,
        int_tid,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        fhits,
        h1,
    )
    if h1:
        handled = True
        return r1^
    return _eval_call_decl_user_fn[H](
        file_id,
        ast_idx,
        fsym,
        fhits,
        cargs,
        call_arg_kws,
        scope,
        eff_site,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        handled,
    )


@inline(.never)
def _eval_call_value_and_ctor[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    cur: ExprId,
    callee: ExprId,
    args_span: SliceSpan,
    scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
) -> EvalResult:
    var cview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
    var n_cview = len(cview)
    var c_exprs = List[ExprId](capacity=n_cview)
    for ai in range(n_cview):
        c_exprs.append(cview[ai].value)
    var cr_tok = ctx.begin_speculative_diags()
    var cr = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        callee,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=True,
        is_unevaluated=True,
    )
    ctx.discard_speculative_diags(cr_tok, diag)
    ctx.end_speculative_diags(cr_tok, diag, commit=False)
    if cr.kind != EvalOutcomeKind.error_poisoned:
        if n_cview == 0:
            if case .type_val(bt) = cr.value:
                var cbt = dm.arenas.types.resolve_canonical(bt)
                if cbt.is_valid() and Int(cbt.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(sd_raw, _) = dm.arenas.types.get(
                        cbt
                    ).kind:
                        if Bool(_is_typelist_or_paramlist_struct(sd_raw, dm)):
                            return EvalResult.ok(
                                PValue.struct_val(cbt, SliceSpan.EMPTY)
                            )
            if case .some(pl_unw) = _unwrap_param_list_pvalue(
                cr.value, dm, cf_ctx
            ):
                return EvalResult.ok(pl_unw[0])
        if case .enum_val(ect, case_tag, _) = cr.value:
            var f_pes = List[ParamExprId](capacity=n_cview)
            for ai in range(n_cview):
                var ar = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    c_exprs[ai],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                )
                if ar.kind == EvalOutcomeKind.error_poisoned:
                    return ar^
                f_pes.append(
                    _pvalue_to_param_expr(dm.arenas.param_exprs, ar.value)
                )
            return EvalResult.ok(
                PValue.enum_val(
                    ect,
                    case_tag,
                    dm.arenas.param_exprs.push_args(ImmSpan(f_pes)),
                )
            )
        var ct_opt: Optional[TypeId] = None
        if case .type_val(ct) = cr.value:
            ct_opt = ct
        elif case .singleton_val(ct) = cr.value:
            ct_opt = ct
        if ct_opt:
            var ct = ct_opt.value()
            var handled_scalar_num = False
            if n_cview <= 1:
                var arg0_e = c_exprs[0] if n_cview == 1 else ExprId.INVALID
                if _is_scalar_float_type(ct, dm, diag, eff_site):
                    handled_scalar_num = True
                    if n_cview == 0:
                        return EvalResult.ok(PValue.float_val(0, ct))
                    var ar = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        arg0_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime,
                        is_unevaluated,
                    )
                    if ar.kind == EvalOutcomeKind.error_poisoned:
                        return ar^
                    if case .float_val(bits, _) = ar.value:
                        return EvalResult.ok(PValue.float_val(bits, ct))
                    if case .int_val(iv, _) = ar.value:
                        return EvalResult.ok(
                            PValue.float_val(bitcast[.uint64](Float64(iv)), ct)
                        )
                elif case .some(is_bool_scalar) = (
                    _is_scalar_int_or_bool_type(ct, dm, diag, eff_site)
                ):
                    handled_scalar_num = True
                    if n_cview == 0:
                        if is_bool_scalar:
                            return EvalResult.ok(PValue.bool_val(False))
                        return EvalResult.ok(PValue.int_val(0, ct))
                    var ar = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        arg0_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime,
                        is_unevaluated,
                    )
                    if ar.kind == EvalOutcomeKind.error_poisoned:
                        return ar^
                    if is_bool_scalar:
                        if case .bool_val(bv) = ar.value:
                            return EvalResult.ok(PValue.bool_val(bv))
                        if case .int_val(iv, _) = ar.value:
                            return EvalResult.ok(PValue.bool_val(iv != 0))
                    else:
                        if case .int_val(iv, _) = ar.value:
                            return EvalResult.ok(PValue.int_val(iv, ct))
                        if case .bool_val(bv) = ar.value:
                            return EvalResult.ok(
                                PValue.int_val(Int64(1) if bv else Int64(0), ct)
                            )
                        if case .symbolic_param_expr(spe_i) = ar.value:
                            if _can_unwrap_int_symbolic_ctor(
                                dm, diag, ct, spe_i, eff_site
                            ):
                                return EvalResult.ok(
                                    PValue.symbolic_param_expr(spe_i)
                                )
            if not handled_scalar_num:
                var c_canon = dm.arenas.types.resolve_canonical(ct)
                if c_canon.is_valid() and Int(c_canon.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(sd_raw, pspan) = (
                        dm.arenas.types.get(c_canon).kind
                    ):
                        var st_sd_raw = sd_raw
                        var st_pspan = pspan
                        if case .some(werr) = (
                            _discharge_struct_where_constraints[H](
                                st_sd_raw,
                                c_canon,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                eff_site,
                            )
                        ):
                            return EvalResult.failed(werr)
                        var f_pes = List[ParamExprId](capacity=n_cview)
                        var f_tids = List[TypeId](capacity=n_cview)
                        for ai in range(n_cview):
                            var ar = H.eval_comptime_ast_expr(
                                file_id,
                                ast_idx,
                                c_exprs[ai],
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                require_comptime,
                                is_unevaluated,
                            )
                            if ar.kind == EvalOutcomeKind.error_poisoned:
                                return ar^
                            f_pes.append(
                                _pvalue_to_param_expr(
                                    dm.arenas.param_exprs, ar.value
                                )
                            )
                            f_tids.append(
                                _infer_pvalue_type_id(ar.value, dm, cf_ctx)
                            )
                        if st_pspan.is_empty():
                            var sd = _unwrap_import_decl(
                                dm, diag, st_sd_raw, eff_site
                            )
                            if dm.arenas.std_symbols.is_kind(
                                sd, StdSymbolKind.tuple
                            ):
                                var tup_tid = dm.arenas.types.intern(
                                    TypeKind.tuple_type(
                                        dm.arenas.types.intern_type_slice(
                                            ImmSpan(f_tids)
                                        )
                                    )
                                )
                                return EvalResult.ok(
                                    PValue.param_list_val(
                                        tup_tid,
                                        dm.arenas.param_exprs.push_args(
                                            ImmSpan(f_pes)
                                        ),
                                    )
                                )
                        return EvalResult.ok(
                            PValue.struct_val(
                                c_canon,
                                dm.arenas.param_exprs.push_args(ImmSpan(f_pes)),
                            )
                        )

    return _eval_comptime_ast_expr_fallback[H](
        file_id,
        ast_idx,
        cur,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        eff_site,
        require_comptime,
    )


@inline(.never)
def _eval_call_dispatch_callee[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    callee_u: ExprId,
    cargs: List[ExprId],
    call_arg_kws: List[UInt32],
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut handled: Bool,
) -> EvalResult:
    var cnode = dm.files.asts[Int(ast_idx)].get_expr(callee_u)
    match cnode.kind:
        case .attr_ref(base_e, msym, _):
            return _eval_call_attr_ref[H](
                file_id,
                ast_idx,
                base_e,
                msym,
                cargs,
                call_arg_kws,
                scope,
                eff_site,
                int_tid,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime,
                is_unevaluated,
                handled,
            )
        case .subscript(sub_base, sub_span):
            return _eval_call_subscript[H](
                file_id,
                ast_idx,
                sub_base,
                sub_span,
                cargs,
                call_arg_kws,
                scope,
                eff_site,
                int_tid,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime,
                is_unevaluated,
                handled,
            )
        case .decl_ref(fsym, _):
            return _eval_call_decl_ref[H](
                file_id,
                ast_idx,
                fsym,
                cargs,
                call_arg_kws,
                scope,
                eff_site,
                int_tid,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime,
                is_unevaluated,
                handled,
            )
        case _:
            handled = False
            return EvalResult.ok(PValue.none_val())


def _eval_comptime_leaf_call[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
    callee: ExprId,
    args_span: SliceSpan,
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool = False,
    is_unevaluated: Bool = False,
) -> EvalResult:
    var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
    var cargs = List[ExprId](capacity=len(aview))
    var call_arg_kws = List[UInt32](capacity=len(aview))
    for i in range(len(aview)):
        cargs.append(aview[i].value)
        call_arg_kws.append(aview[i].keyword_sym)
    var callee_u = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
    if callee_u.is_valid():
        var handled = False
        var res = _eval_call_dispatch_callee[H](
            file_id,
            ast_idx,
            callee_u,
            cargs,
            call_arg_kws,
            scope,
            eff_site,
            int_tid,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
            handled,
        )
        if handled:
            return res^
    return _eval_call_value_and_ctor[H](
        file_id,
        ast_idx,
        cur,
        callee,
        args_span,
        scope,
        eff_site,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
    )


def _can_unwrap_int_symbolic_ctor(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ct: TypeId,
    spe: ParamExprId,
    eff_site: FileSpan,
) -> Bool:
    """Returns True iff `ct` is std `Int`/`index` and `spe` is a genuine
    non-opaque symbolic integer/index param expression (e.g. `Int(mlir_value=...)`
    from `size_of[T]()`), preserving narrowing scalar casts like `Byte(ord(...))`
    or `UInt8(ord(...))`."""
    if not ct.is_valid() or not spe.is_valid():
        return False
    if Int(spe.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    var cc = dm.arenas.types.resolve_canonical(ct)
    if not cc.is_valid() or Int(cc.raw) >= Int(dm.arenas.types.count()):
        return False
    var is_std_int_or_index = False
    match dm.arenas.types.get(cc).kind:
        case .mlir_index_type() | .pop_int_literal_type():
            is_std_int_or_index = True
        case .simd_type(dt_e, sz_e):
            var dt_c_pe = dt_e
            var sz_c_pe = sz_e
            if case .some(dt_c) = _unwrap_dtype_from_param_expr(dt_c_pe, dm):
                if dt_c == UInt16(3):
                    if case .some(sz_c) = _unwrap_int_from_param_expr(
                        sz_c_pe, dm
                    ):
                        if sz_c == 1:
                            is_std_int_or_index = True
        case .struct_type(sd_r, psp):
            var sd_c = sd_r
            var psp_c = psp
            var sd = _unwrap_import_decl(dm, diag, sd_c, eff_site)
            var sk_int = dm.arenas.std_symbols.kind_of_decl(sd)
            if psp_c.is_empty() and sk_int == StdSymbolKind.int_type:
                is_std_int_or_index = True
            elif psp_c.count == 2 and sk_int == StdSymbolKind.simd:
                var pv = dm.arenas.types.param_slice_view(psp_c)
                var dt_e2 = pv[0]
                var sz_e2 = pv[1]
                if case .some(dt_c2) = _unwrap_dtype_from_param_expr(dt_e2, dm):
                    if dt_c2 == UInt16(3):
                        if case .some(sz_c2) = _unwrap_int_from_param_expr(
                            sz_e2, dm
                        ):
                            if sz_c2 == 1:
                                is_std_int_or_index = True
        case _:
            pass
    if not is_std_int_or_index:
        return False
    match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
        case (
            .param_op(_, _, _)
            | .param_decl_ref(_, _)
            | .param_index_ref(_, _, _)
            | .param_list_size(_)
            | .reflect_query(_, _, _, _, _)
            | .struct_extract(_, _, _)
            | .struct_extract_named(_, _, _)
        ):
            return True
        case _:
            return False
