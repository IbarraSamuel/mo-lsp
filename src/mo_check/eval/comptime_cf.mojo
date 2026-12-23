"""Phase 4 compile-time control flow (comptime if/match/__guard/for/assert), driver, and public facade."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.ir.decls import (
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclSignature,
)
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import (
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstCompClause,
    AstCondClause,
    AstConstraint,
    AstDictEntry,
    AstExceptClause,
    AstIfArm,
    AstInterpPart,
    AstMagicKind,
    AstMatchCase,
    AstParamSpec,
    StmtNode,
    AstUnaryOp,
    AstWithItem,
)
from .assumptions import (
    EvalBudget,
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    WhereAssumptionSet,
    prove_bool_expr,
)
from .comptime_ffi import ComptimeFFIPolicy
from .target_env import (
    DefinesTable,
    TargetDescriptor,
)
from .stage1_fold import (
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)
from .comptime_core import (
    ComptimeArmDecision,
    ComptimeCFContext,
    ComptimeCFOutcomeKind,
    ComptimeCFResult,
    ComptimeEvalDispatch,
    LoopUnrollCaptureBinding,
    Phase4Summary,
    phase4_stmt_key,
    _CT_LIST_BLOB_TAG,
    _check_ast_target_against_type,
    _collect_ast_target_syms,
    _collect_pattern_bound_syms,
    _cond_clause_requires_leaf_mat,
    _eval_diag_id,
    _extract_ast_string,
    _extract_container_elem_type,
    _get_host_target_descriptor,
    _has_duplicate_active_ct_call,
    _is_safe_std_container_or_tuple_type,
    _is_uninstantiated_generic_fn,
    _lookup_failed_ct_decl,
    _pattern_requires_materialization,
    _prune_spec_failed_ct_decls,
    _pvalue_is_concrete,
    _record_failed_ct_decl,
    _record_opaque_rt_expr,
    _shadow_runtime_syms_in_frame,
    _strip_quotes,
    _type_id_is_concrete,
    _unpack_ast_target_pvalue,
    _unwrap_import_decl,
    is_floating_dtype_code,
    pe_contains_origin_eq,
    strip_string_lit_quotes,
)
from .comptime_source_alias import (
    find_unbound_outer_param_in_member_alias,
    is_self_bound_to_concrete_impl_for_trait_scope,
    normalize_mojo_source_default_string_pe_impl,
    eval_mojoc_pe_with_preloaded_inliner,
    resolve_mojo_source_alias_refs_in_pe_impl,
    resolve_mojo_source_struct_type_projection_impl,
)
from .comptime_params_where import (
    _check_type_ann_struct_where,
    _coerce_comptime_decl_init_pvalue,
    _is_implicitly_copyable_struct_impl,
)
from .comptime_where_guard import is_std_bool_struct_type_wg
from .comptime_type_resolve import (
    _effective_fn_arg_type,
    _mark_stmt_alias_decls_encountered,
    _mark_stmt_var_decls_encountered,
    _resolve_type_of_expr,
    _should_check_stmt_or_discard_mat,
)
from .comptime_mat_scan import (
    _bind_safe_tuple_pattern_types,
    _check_container_or_comp_mat,
    _check_def_sig_ann_and_type_of,
    _check_runtime_comptime_materialization,
    _eval_runtime_scoped_block,
    _infer_safe_var_init_type,
    _scan_comptime_cond_for_runtime_value,
    _scan_type_ann_runtime_params,
)
from .comptime_mojoc_eval import (
    _eval_comptime_fn_call,
    check_mojoc_fn_comptime_asserts_impl,
)
from .comptime_ast_dag import (
    _abstract_trait_assoc_fallback_pval,
    _eval_comptime_ast_dag_iter,
)
from .comptime_mut_scan import (
    _check_source_fn_decl_ret,
    _scan_expr_for_comptime_and_mut,
)


struct _ComptimeCFDispatcher(ComptimeEvalDispatch):
    """Concrete zero-size static dispatcher for Phase 4 comptime evaluation."""

    @staticmethod
    def eval_comptime_ast_expr(
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut ctx: EvalContext,
        mut cf_ctx: ComptimeCFContext,
        require_comptime: Bool = False,
        is_unevaluated: Bool = False,
    ) -> EvalResult:
        return eval_comptime_ast_expr(
            file_id,
            ast_idx,
            expr_id,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )

    @staticmethod
    def eval_comptime_block(
        file_id: FileId,
        ast_idx: UInt32,
        stmts: List[StmtId],
        scope: ScopeId,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut ctx: EvalContext,
        mut cf_ctx: ComptimeCFContext,
        in_fn_body: Bool = True,
        interpret_runtime: Bool = False,
        loop_iter_idx: Optional[UInt64] = None,
    ) -> ComptimeCFResult:
        return eval_comptime_block(
            file_id,
            ast_idx,
            stmts,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body,
            interpret_runtime,
            loop_iter_idx,
        )

    @staticmethod
    def eval_alias_decl_value(
        in_decl_id: DeclId,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut ctx: EvalContext,
        mut cf_ctx: ComptimeCFContext,
        span: FileSpan,
        bind_result: Bool = True,
    ) -> EvalResult:
        return _eval_alias_decl_value(
            in_decl_id, dm, diag, ctx, cf_ctx, span, bind_result
        )

    @staticmethod
    def eval_comptime_fn_call(
        in_fn_decl: DeclId,
        sub_arg_vals: List[Tuple[UInt32, PValue]],
        call_arg_vals: List[PValue],
        is_unevaluated: Bool,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut ctx: EvalContext,
        mut cf_ctx: ComptimeCFContext,
        span: FileSpan,
    ) -> EvalResult:
        return _eval_comptime_fn_call[_ComptimeCFDispatcher](
            in_fn_decl,
            sub_arg_vals,
            call_arg_vals,
            False,
            String(""),
            is_unevaluated,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
        )

    @staticmethod
    def check_type_of_container_mat(
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut ctx: EvalContext,
        mut cf_ctx: ComptimeCFContext,
        span: FileSpan,
        depth: Int = 0,
    ) -> Optional[DiagId]:
        return _check_type_of_container_mat(
            file_id, ast_idx, expr_id, scope, dm, diag, ctx, cf_ctx, span, depth
        )


def normalize_mojo_source_default_string_pe(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    decl: DeclId,
    pe: ParamExprId,
    depth: Int = 0,
) -> ParamExprId:
    return normalize_mojo_source_default_string_pe_impl[_ComptimeCFDispatcher](
        dm, diag, decl, pe, depth
    )


def resolve_mojo_source_alias_refs_in_pe(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    pe: ParamExprId,
    depth: Int = 0,
) -> ParamExprId:
    return resolve_mojo_source_alias_refs_in_pe_impl[_ComptimeCFDispatcher](
        dm, diag, pe, depth
    )


def resolve_mojo_source_struct_type_projection(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    depth: Int = 0,
) -> TypeId:
    return resolve_mojo_source_struct_type_projection_impl[
        _ComptimeCFDispatcher
    ](tid, dm, diag, depth)


def _is_implicitly_copyable_struct(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    tid: TypeId,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan = FileSpan.INVALID,
) -> Optional[Bool]:
    return _is_implicitly_copyable_struct_impl[_ComptimeCFDispatcher](
        dm, diag, tid, ctx, cf_ctx, span
    )


def check_mojoc_fn_comptime_asserts(
    fn_decl: DeclId,
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    resolved_fn_params: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ctx: EvalContext,
    span: FileSpan,
    defines: DefinesTable = DefinesTable(),
    target: TargetDescriptor = _get_host_target_descriptor(),
) -> Optional[String]:
    return check_mojoc_fn_comptime_asserts_impl[_ComptimeCFDispatcher](
        fn_decl,
        struct_decl,
        struct_pspan,
        resolved_fn_params,
        dm,
        diag,
        ctx,
        span,
        defines,
        target,
    )


@inline(.never)
def _eval_alias_decl_mojoc(
    decl_id: DeclId,
    span: FileSpan,
    bind_result: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> EvalResult:
    try:
        _ = dm.resolve_decl_signature(diag, decl_id, span)
        _ = dm.materialize_decl_body(diag, decl_id, span)
    except err:
        var did = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            span,
            String(err),
        )
        return EvalResult.failed(did)
    var e_after = dm.arenas.decls.get_entry(decl_id).copy()
    if e_after.is_erroneous:
        return EvalResult.failed(e_after.primary_diag)
    if dm.arenas.decls.has_signature(decl_id):
        var sig = dm.arenas.decls.get_signature(decl_id).copy()
        var is_gen_alias = not sig.param_decls.is_empty()
        if not is_gen_alias and sig.type_id.is_valid():
            var gct = dm.arenas.types.resolve_canonical(sig.type_id)
            if gct.is_valid() and Int(gct.raw) < Int(dm.arenas.types.count()):
                if case .generator_type(_, _, _) = dm.arenas.types.get(
                    gct
                ).kind:
                    is_gen_alias = True
        if is_gen_alias:
            return EvalResult.ok(PValue.generator_val(decl_id, SliceSpan.EMPTY))
    if dm.arenas.decls.has_body(decl_id):
        if case .some(cv) = dm.arenas.decls.get_body(decl_id).comptime_value:
            if _pvalue_is_concrete(cv, dm):
                if bind_result:
                    ctx.bind_decl(decl_id, cv)
                return EvalResult.ok(cv)
            if case .symbolic_param_expr(cv_pe) = cv:
                var cv_pe_v = cv_pe
                var ev = eval_mojoc_pe_with_preloaded_inliner(
                    cv_pe_v, dm, diag, ctx, cf_ctx, span, False
                )
                if (
                    ev.kind != EvalOutcomeKind.error_poisoned
                    and _pvalue_is_concrete(ev.value, dm)
                ):
                    if bind_result:
                        ctx.bind_decl(decl_id, ev.value)
                    return EvalResult.ok(ev.value)
    var fallback_tid = dm.arenas.types.type_type()
    if dm.arenas.decls.has_signature(decl_id):
        var stid = dm.arenas.decls.get_signature(decl_id).type_id
        if stid.is_valid():
            var ct = dm.arenas.types.resolve_canonical(stid)
            if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
                if case .meta_type(inner_t) = dm.arenas.types.get(ct).kind:
                    if _type_id_is_concrete(inner_t, dm):
                        var tv = PValue.type_val(inner_t)
                        if bind_result:
                            ctx.bind_decl(decl_id, tv)
                        return EvalResult.ok(tv)
                else:
                    fallback_tid = ct
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(decl_id, fallback_tid)
            )
        )
    )


@inline(.never)
def _eval_alias_decl_check_generic_sig(
    decl_id: DeclId,
    span: FileSpan,
    sig: DeclSignature,
    e_after: DeclEntry,
    mkey: UInt64,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut failed: Bool,
) -> EvalResult:
    failed = True
    cf_ctx.memo.checked_generic_alias_sigs.add(decl_id)
    if case .some(ref_info) = dm.decl_ast_ref.get(decl_id):
        var g_fid = ref_info[0]
        var g_sid = ref_info[1]
        var g_ast = dm.files.entries[Int(g_fid.raw)].ast_idx
        if case .comptime_decl(cd_idx) = (
            dm.files.asts[Int(g_ast)].get_stmt(g_sid).kind
        ):
            var cd = dm.files.asts[Int(g_ast)].get_comptime_decl(cd_idx)
            var cd_span = cd.span if cd.span.file.is_valid() else span
            var cd_scope = (
                sig.members_scope if sig.members_scope.is_valid() else e_after.scope
            )
            var cpv = dm.files.asts[Int(g_ast)].view_params(cd.params)
            var cparams = List[AstParamSpec](capacity=len(cpv))
            for pi in range(len(cpv)):
                cparams.append(cpv[pi])
            var af = ctx.push_frame()
            var saved_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
            var saved_rt_types = cf_ctx.exec.runtime_arg_types.copy()
            for pi in range(len(cparams)):
                var psym = cparams[pi].name_sym
                if psym != 0 and psym != StringInterner.SYM_WILDCARD:
                    cf_ctx.exec.runtime_arg_syms.discard(psym)
                    _ = cf_ctx.exec.runtime_arg_types.pop(
                        psym, default=TypeId.INVALID
                    )
                    ctx.shadow_local(psym)
            var param_err = DiagId.INVALID
            for pi in range(len(cparams)):
                var cp = cparams[pi]
                var cpspan = cp.span if cp.span.file.is_valid() else cd_span
                if cp.type_expr.is_valid():
                    if case .some(e) = _check_type_of_container_mat(
                        g_fid,
                        g_ast,
                        cp.type_expr,
                        cd_scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        cpspan,
                    ):
                        param_err = e
                        break
                    if case .some(e) = (
                        _scan_type_ann_runtime_params[_ComptimeCFDispatcher](
                            g_fid,
                            g_ast,
                            cp.type_expr,
                            cd_scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            cpspan,
                        )
                    ):
                        param_err = e
                        break
                    if case .some(e) = _check_type_ann_struct_where[
                        _ComptimeCFDispatcher
                    ](
                        g_fid,
                        g_ast,
                        cp.type_expr,
                        cd_scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        cpspan,
                    ):
                        param_err = e
                        break
                if cp.default_expr.is_valid():
                    if case .some(e) = _check_type_of_container_mat(
                        g_fid,
                        g_ast,
                        cp.default_expr,
                        cd_scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        cpspan,
                    ):
                        param_err = e
                        break
                    if case .some(e) = (
                        _scan_type_ann_runtime_params[_ComptimeCFDispatcher](
                            g_fid,
                            g_ast,
                            cp.default_expr,
                            cd_scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            cpspan,
                        )
                    ):
                        param_err = e
                        break
                    if case .some(e) = _check_type_ann_struct_where[
                        _ComptimeCFDispatcher
                    ](
                        g_fid,
                        g_ast,
                        cp.default_expr,
                        cd_scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        cpspan,
                    ):
                        param_err = e
                        break
            if not param_err.is_valid() and cd.type_ann.is_valid():
                if case .some(e) = _check_type_of_container_mat(
                    g_fid,
                    g_ast,
                    cd.type_ann,
                    cd_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cd_span,
                ):
                    param_err = e
                elif case .some(e) = _scan_type_ann_runtime_params[
                    _ComptimeCFDispatcher
                ](
                    g_fid,
                    g_ast,
                    cd.type_ann,
                    cd_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cd_span,
                ):
                    param_err = e
                elif case .some(e) = _check_type_ann_struct_where[
                    _ComptimeCFDispatcher
                ](
                    g_fid,
                    g_ast,
                    cd.type_ann,
                    cd_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cd_span,
                ):
                    param_err = e
            cf_ctx.exec.runtime_arg_syms = saved_rt_syms^
            cf_ctx.exec.runtime_arg_types = saved_rt_types^
            ctx.pop_frame(af)
            if param_err.is_valid():
                cf_ctx.leave_ct_decl(decl_id, mkey)
                return EvalResult.failed(param_err)
    failed = False
    return EvalResult.ok(PValue.none_val())


def _eval_alias_decl_value(
    in_decl_id: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    bind_result: Bool = True,
) -> EvalResult:
    var decl_id = _unwrap_import_decl(dm, diag, in_decl_id, span)
    var fdid_cached = _lookup_failed_ct_decl(decl_id, dm, diag, ctx, cf_ctx)
    if fdid_cached.is_valid():
        return EvalResult.failed(fdid_cached)
    if bind_result:
        if case .some(cached) = ctx.lookup_decl(decl_id):
            return EvalResult.ok(cached)
    if not dm.arenas.decls.is_valid_id(decl_id):
        return EvalResult.ok(PValue.none_val())
    var e = dm.arenas.decls.get_entry(decl_id).copy()
    if e.is_erroneous:
        return EvalResult.failed(e.primary_diag)
    if e.source_kind != DeclOriginSource.mojo_source:
        return _eval_alias_decl_mojoc(
            decl_id, span, bind_result, dm, diag, ctx, cf_ctx
        )
    var mkey = cf_ctx.active_member_ct_key(decl_id, ctx, bind_result)
    if cf_ctx.is_ct_decl_active(decl_id, mkey):
        var did = ctx._emit_diag(
            diag,
            "recursive-decl-cycle",
            span,
            "cyclic comptime declaration reference",
        )
        return EvalResult.failed(did)

    cf_ctx.enter_ct_decl(decl_id, mkey)
    try:
        _ = dm.resolve_decl_signature(diag, decl_id, span)
        _ = dm.materialize_decl_body(diag, decl_id, span)
    except err:
        cf_ctx.leave_ct_decl(decl_id, mkey)
        var did = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            span,
            String(err),
        )
        return EvalResult.failed(did)
    var e_after = dm.arenas.decls.get_entry(decl_id).copy()
    if e_after.is_erroneous:
        cf_ctx.leave_ct_decl(decl_id, mkey)
        return EvalResult.failed(e_after.primary_diag)

    if dm.arenas.decls.has_signature(decl_id):
        var sig = dm.arenas.decls.get_signature(decl_id).copy()
        if not sig.param_decls.is_empty():
            if decl_id not in cf_ctx.memo.checked_generic_alias_sigs:
                var gen_fail = False
                var gen_res = _eval_alias_decl_check_generic_sig(
                    decl_id,
                    span,
                    sig,
                    e_after,
                    mkey,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    gen_fail,
                )
                if gen_fail:
                    return gen_res^
            cf_ctx.leave_ct_decl(decl_id, mkey)
            return EvalResult.ok(PValue.generator_val(decl_id, SliceSpan.EMPTY))

    var ref_opt = dm.decl_ast_ref.get(decl_id)
    if ref_opt:
        var ref_info = ref_opt.value()
        var fid = ref_info[0]
        var sid = ref_info[1]
        var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
        if case .comptime_decl(cd_idx) = (
            dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
        ):
            var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
            if not cd.params.is_empty():
                cf_ctx.leave_ct_decl(decl_id, mkey)
                return EvalResult.ok(
                    PValue.generator_val(decl_id, SliceSpan.EMPTY)
                )
            var cd_span = cd.span if cd.span.file.is_valid() else span
            if cd.type_ann.is_valid():
                if case .some(terr) = _check_type_of_container_mat(
                    fid,
                    ast_idx,
                    cd.type_ann,
                    e_after.scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cd_span,
                ):
                    cf_ctx.leave_ct_decl(decl_id, mkey)
                    return EvalResult.failed(terr)
                if case .some(werr) = _check_type_ann_struct_where[
                    _ComptimeCFDispatcher
                ](
                    fid,
                    ast_idx,
                    cd.type_ann,
                    e_after.scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cd_span,
                ):
                    cf_ctx.leave_ct_decl(decl_id, mkey)
                    return EvalResult.failed(werr)
            var is_abstract_trait_default = (
                cd.type_ann.is_valid()
                and dm.arenas.decls.is_valid_id(e_after.parent_decl)
                and dm.arenas.decls.get_entry(e_after.parent_decl).kind
                == DeclKind.trait_decl
                and not is_self_bound_to_concrete_impl_for_trait_scope(
                    dm, ctx, e_after.scope
                )
            )
            if cd.init_expr.is_valid() and not is_abstract_trait_default:
                if case .some(terr) = _check_type_of_container_mat(
                    fid,
                    ast_idx,
                    cd.init_expr,
                    e_after.scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cd_span,
                ):
                    cf_ctx.leave_ct_decl(decl_id, mkey)
                    return EvalResult.failed(terr)
                var ev = eval_comptime_ast_expr(
                    fid,
                    ast_idx,
                    cd.init_expr,
                    e_after.scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=True,
                )
                cf_ctx.leave_ct_decl(decl_id, mkey)
                if ev.kind == EvalOutcomeKind.error_poisoned:
                    var ev_did = DiagId.INVALID
                    if case .error_pval(ed) = ev.value:
                        ev_did = ed
                    if mkey == 0:
                        _record_failed_ct_decl(decl_id, ev_did, ctx, cf_ctx)
                    return ev^
                var res_val = ev.value
                if cd.name_sym != 0 and cd.type_ann.is_valid():
                    res_val = _coerce_comptime_decl_init_pvalue[
                        _ComptimeCFDispatcher
                    ](
                        res_val,
                        cd.type_ann,
                        fid,
                        ast_idx,
                        e_after.scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        cd_span,
                    )
                var ovr_opt = dm.decl_var_sym_override.get(decl_id)
                if cd.name_sym == 0 and ovr_opt:
                    var target_sym = ovr_opt.value()
                    var unpacked = List[Tuple[UInt32, FileSpan, PValue]]()
                    var uerr = _unpack_ast_target_pvalue(
                        ast_idx,
                        cd.target_expr,
                        res_val,
                        cd.span if cd.span.file.is_valid() else span,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        unpacked,
                        emit_div_zero_error=True,
                    )
                    if uerr:
                        return EvalResult.failed(uerr.value())
                    for bi in range(len(unpacked)):
                        if (
                            target_sym != StringInterner.SYM_WILDCARD
                            and unpacked[bi][0] == target_sym
                        ):
                            res_val = unpacked[bi][2]
                            break
                if bind_result:
                    ctx.bind_decl(decl_id, res_val)
                return EvalResult.ok(res_val)

    cf_ctx.leave_ct_decl(decl_id, mkey)
    return EvalResult.ok(
        _abstract_trait_assoc_fallback_pval(dm, decl_id, e_after)
    )


comptime _MAX_AST_EVAL_DEPTH: Int = 96


def resolve_comptime_expr_type(
    file_id: FileId,
    ast_idx: UInt32,
    tgt: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> Optional[TypeId]:
    """Resolves the static type of a comptime AST expression using the comptime type resolver.
    """
    return _resolve_type_of_expr[_ComptimeCFDispatcher](
        file_id, ast_idx, tgt, scope, dm, diag, ctx, cf_ctx, eff_site
    )


def eval_comptime_ast_expr(
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool = False,
    is_unevaluated: Bool = False,
) -> EvalResult:
    """Evaluates an AST expression at compile time, preserving conservative symbolic safety.
    """
    if cf_ctx.recursion.ast_eval_depth >= _MAX_AST_EVAL_DEPTH:
        var has_recursive_ct_cycle = (
            len(cf_ctx.recursion.active_ct_calls) >= 2
            and not cf_ctx.exec.in_uninstantiated_generic
            and _has_duplicate_active_ct_call(cf_ctx.recursion.active_ct_calls)
        )
        if has_recursive_ct_cycle:
            var depth_sp = FileSpan.INVALID
            if expr_id.is_valid() and Int(ast_idx) < len(dm.files.asts):
                depth_sp = dm.files.asts[Int(ast_idx)].get_expr(expr_id).span
            var did = ctx._emit_diag(
                diag,
                "comptime-recursion-limit",
                depth_sp,
                "comptime evaluation exceeded recursion limit",
            )
            return EvalResult.failed(did)
        cf_ctx.exec.next_opaque_fallback_id += 1
        var depth_tid = dm.arenas.types.non_struct_type()
        var depth_pid = dm.arenas.param_exprs.intern(
            ParamExprNode.quote_node(
                dm.arenas.param_exprs.make_int(
                    Int64(cf_ctx.exec.next_opaque_fallback_id), depth_tid
                )
            )
        )
        return EvalResult.ok(PValue.symbolic_param_expr(depth_pid))
    cf_ctx.recursion.ast_eval_depth += 1
    var top_level_eval = len(cf_ctx.recursion.active_ct_decls) == 0
    if top_level_eval:
        cf_ctx.recursion.last_failed_alias_chain.clear()
        if len(ctx.active_spec_stack) == 0:
            cf_ctx.memo.spec_failed_ct_decls.clear()
        else:
            _prune_spec_failed_ct_decls(len(ctx.active_spec_stack), cf_ctx)
    var prev_uneval_probe = cf_ctx.exec.in_unevaluated_probe
    if is_unevaluated:
        cf_ctx.exec.in_unevaluated_probe = True
    var res = _eval_comptime_ast_dag_iter[_ComptimeCFDispatcher](
        file_id,
        ast_idx,
        expr_id,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
    )
    cf_ctx.exec.in_unevaluated_probe = prev_uneval_probe
    if res.kind == EvalOutcomeKind.error_poisoned:
        var res_did = DiagId.INVALID
        if case .error_pval(ed) = res.value:
            res_did = ed
        if res_did.is_valid():
            for fi in range(len(cf_ctx.recursion.last_failed_alias_chain)):
                _record_failed_ct_decl(
                    cf_ctx.recursion.last_failed_alias_chain[fi],
                    res_did,
                    ctx,
                    cf_ctx,
                )
    if top_level_eval and len(ctx.active_spec_stack) > 0:
        cf_ctx.memo.spec_failed_ct_decls.clear()
    cf_ctx.recursion.ast_eval_depth -= 1
    return res^


def _promote_scope_decls(
    mut dm: DeclMaterializer,
    from_scope: ScopeId,
    into_scope: ScopeId,
) -> List[DeclId]:
    var promoted = List[DeclId]()
    if not from_scope.is_valid() or not into_scope.is_valid():
        return promoted^
    var bindings = dm.arenas.scopes.get_node(from_scope).bindings.copy()
    for entry in bindings.items():
        var sym = entry.key
        for di in range(len(entry.value)):
            var d = entry.value[di]
            dm.arenas.scopes.bind(into_scope, sym, d)
            promoted.append(d)
    return promoted^


def _eval_cond_clauses(
    file_id: FileId,
    ast_idx: UInt32,
    clauses_span: SliceSpan,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool = True,
) -> Tuple[TriBool, ParamExprId, Optional[DiagId]]:
    var dummy_binds = List[Tuple[UInt32, PValue]]()
    return _eval_cond_clauses_with_binds(
        file_id,
        ast_idx,
        clauses_span,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        dummy_binds,
        require_comptime,
    )


@inline(.never)
def _eval_cond_pattern_clause(
    cl: AstCondClause,
    file_id: FileId,
    ast_idx: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut pat_binds: List[Tuple[UInt32, PValue]],
    require_comptime: Bool,
    mut pat_verdict: TriBool,
) -> Optional[DiagId]:
    if cl.expr.is_valid():
        var pr = eval_comptime_ast_expr(
            file_id,
            ast_idx,
            cl.expr,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=require_comptime,
        )
        if pr.kind == EvalOutcomeKind.error_poisoned:
            if require_comptime:
                return _eval_diag_id(pr)
        elif cl.pattern.is_valid():
            var pu = dm.files.asts[Int(ast_idx)].unwrap_parens(cl.pattern)
            if pu.is_valid():
                var pk = dm.files.asts[Int(ast_idx)].get_expr(pu).kind
                var is_some_pat = False
                var is_none_pat = False
                var bind_sym = UInt32(0)
                if case .call(pcal, pargs_sp) = pk:
                    var pcu = dm.files.asts[Int(ast_idx)].unwrap_parens(pcal)
                    var cname = String("")
                    if pcu.is_valid():
                        match dm.files.asts[Int(ast_idx)].get_expr(pcu).kind:
                            case .inferred_attr_ref(ms_p, _):
                                cname = String(
                                    dm.arenas.interner.resolve_ref(ms_p)
                                )
                            case .attr_ref(_, ms_p, _):
                                cname = String(
                                    dm.arenas.interner.resolve_ref(ms_p)
                                )
                            case _:
                                pass
                    var pav = dm.files.asts[Int(ast_idx)].view_call_args(
                        pargs_sp
                    )
                    if (
                        StdSymbols.classify_name(cname)[0] == StdSymbolKind.some
                        or cname == "some"
                    ) and len(pav) == 1:
                        is_some_pat = True
                        var a0u = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            pav[0].value
                        )
                        if a0u.is_valid():
                            match dm.files.asts[Int(ast_idx)].get_expr(
                                a0u
                            ).kind:
                                case .decl_ref(bs_p, _):
                                    bind_sym = bs_p
                                case .unary_op(uo_p, uin_p):
                                    if (
                                        uo_p == AstUnaryOp.var_pat
                                        or uo_p == AstUnaryOp.ref_pat
                                    ):
                                        var uinu = dm.files.asts[
                                            Int(ast_idx)
                                        ].unwrap_parens(uin_p)
                                        if uinu.is_valid():
                                            var uink = (
                                                dm.files.asts[Int(ast_idx)]
                                                .get_expr(uinu)
                                                .kind
                                            )
                                            if case .decl_ref(bs_p2, _) = uink:
                                                bind_sym = bs_p2
                                case _:
                                    pass
                    elif (cname == "None" or cname == "none") and len(pav) == 0:
                        is_none_pat = True
                elif case .none_lit() = pk:
                    is_none_pat = True
                elif case .bool_lit(pat_b) = pk:
                    if case .bool_val(scrut_b) = pr.value:
                        pat_verdict = (
                            TriBool.yes if scrut_b == pat_b else TriBool.no
                        )
                        return None
                elif case .inferred_attr_ref(ms_n, _) = pk:
                    var ms_n_s = dm.arenas.interner.resolve_ref(ms_n)
                    if ms_n_s == "None" or ms_n_s == "none":
                        is_none_pat = True
                if is_some_pat or is_none_pat:
                    var pv_is_none = False
                    var pv_is_some = False
                    var matched_inner = pr.value
                    match pr.value:
                        case .none_val():
                            pv_is_none = True
                        case .enum_val(_, _, epsp):
                            var epv = dm.arenas.param_exprs.args_view(epsp)
                            if len(epv) == 0:
                                pv_is_none = True
                            elif (
                                len(epv) == 1
                                and epv[0].is_valid()
                                and Int(epv[0].raw)
                                < len(dm.arenas.param_exprs.nodes)
                            ):
                                if case .value(iv_e) = (
                                    dm.arenas.param_exprs.nodes[Int(epv[0].raw)]
                                ):
                                    pv_is_some = True
                                    matched_inner = iv_e
                        case .struct_val(sv_t, sfsp):
                            var sv_c = dm.arenas.types.resolve_canonical(sv_t)
                            var sv_k = StdSymbolKind.none
                            var sv_is_std = False
                            if sv_c.is_valid() and Int(sv_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(sv_sd_r, _) = (
                                    dm.arenas.types.get(sv_c).kind
                                ):
                                    var sv_sd = _unwrap_import_decl(
                                        dm, diag, sv_sd_r, cl.span
                                    )
                                    sv_k = dm.arenas.std_symbols.kind_of_decl(
                                        sv_sd
                                    )
                                    sv_is_std = sv_k != StdSymbolKind.none
                            if sv_k == StdSymbolKind.none_type:
                                pv_is_none = True
                            elif (
                                sv_k == StdSymbolKind.optional
                                or sv_k == StdSymbolKind.optional_reg
                            ):
                                var sfv = dm.arenas.param_exprs.args_view(sfsp)
                                if len(sfv) == 0:
                                    pv_is_none = True
                                elif (
                                    len(sfv) == 1
                                    and sfv[0].is_valid()
                                    and Int(sfv[0].raw)
                                    < len(dm.arenas.param_exprs.nodes)
                                ):
                                    if case .value(iv_s) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(sfv[0].raw)
                                        ]
                                    ):
                                        if case .none_val() = iv_s:
                                            pv_is_none = True
                                        else:
                                            pv_is_some = True
                                            matched_inner = iv_s
                            else:
                                var scrut_is_std_opt = sv_is_std
                                if not scrut_is_std_opt:
                                    var sce_u = dm.files.asts[
                                        Int(ast_idx)
                                    ].unwrap_parens(cl.expr)
                                    if sce_u.is_valid():
                                        if case .decl_ref(sc_sym, _) = (
                                            dm.files.asts[Int(ast_idx)]
                                            .get_expr(sce_u)
                                            .kind
                                        ):
                                            var sc_hits = (
                                                dm.arenas.scopes.lookup_lexical(
                                                    scope, sc_sym
                                                )
                                            )
                                            if len(sc_hits) > 0:
                                                var sc_d = _unwrap_import_decl(
                                                    dm,
                                                    diag,
                                                    sc_hits[0],
                                                    cl.span,
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    sc_d
                                                ) and dm.arenas.decls.has_signature(
                                                    sc_d
                                                ):
                                                    var sc_t = dm.arenas.types.resolve_canonical(
                                                        dm.arenas.decls.get_signature(
                                                            sc_d
                                                        ).type_id
                                                    )
                                                    if sc_t.is_valid() and Int(
                                                        sc_t.raw
                                                    ) < Int(
                                                        dm.arenas.types.count()
                                                    ):
                                                        if case .struct_type(
                                                            sc_sd_r, _
                                                        ) = dm.arenas.types.get(
                                                            sc_t
                                                        ).kind:
                                                            var sc_sd = _unwrap_import_decl(
                                                                dm,
                                                                diag,
                                                                sc_sd_r,
                                                                cl.span,
                                                            )
                                                            var sc_k = dm.arenas.std_symbols.kind_of_decl(
                                                                sc_sd
                                                            )
                                                            if (
                                                                sc_k
                                                                == StdSymbolKind.optional
                                                                or sc_k
                                                                == StdSymbolKind.optional_reg
                                                            ):
                                                                scrut_is_std_opt = (
                                                                    True
                                                                )
                                if scrut_is_std_opt:
                                    pv_is_some = True
                                    matched_inner = pr.value
                        case (
                            .int_val(_, _)
                            | .bool_val(_)
                            | .float_val(_, _)
                            | .string_val(_)
                            | .dtype_val(_)
                            | .type_val(_)
                            | .singleton_val(_)
                            | .origin_val(_)
                            | .param_list_val(_, _)
                        ):
                            pv_is_some = True
                            matched_inner = pr.value
                        case _:
                            pass
                    if is_some_pat:
                        if pv_is_some:
                            pat_verdict = TriBool.yes
                            if (
                                bind_sym != 0
                                and bind_sym != StringInterner.SYM_WILDCARD
                            ):
                                pat_binds.append((bind_sym, matched_inner))
                        elif pv_is_none:
                            pat_verdict = TriBool.no
                    elif is_none_pat:
                        if pv_is_none:
                            pat_verdict = TriBool.yes
                        elif pv_is_some:
                            pat_verdict = TriBool.no
    return None


def _eval_cond_clauses_with_binds(
    file_id: FileId,
    ast_idx: UInt32,
    clauses_span: SliceSpan,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut pat_binds: List[Tuple[UInt32, PValue]],
    require_comptime: Bool = True,
) -> Tuple[TriBool, ParamExprId, Optional[DiagId]]:
    var cview = dm.files.asts[Int(ast_idx)].view_cond_clauses(clauses_span)
    var clauses = List[AstCondClause](capacity=len(cview))
    for i in range(len(cview)):
        clauses.append(cview[i])
    if len(clauses) == 0:
        return (TriBool.yes, dm.arenas.param_exprs.make_bool(True), None)

    var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var acc_verdict = TriBool.yes
    var acc_pe = ParamExprId.INVALID

    for ci in range(len(clauses)):
        var cl = clauses[ci]
        if require_comptime and cl.expr.is_valid():
            if case .some(terr) = _check_type_of_container_mat(
                file_id, ast_idx, cl.expr, scope, dm, diag, ctx, cf_ctx, cl.span
            ):
                return (TriBool.no, ParamExprId.INVALID, terr)
        if cl.is_pattern:
            var pat_verdict = TriBool.unknown
            if case .some(perr) = _eval_cond_pattern_clause(
                cl,
                file_id,
                ast_idx,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                pat_binds,
                require_comptime,
                pat_verdict,
            ):
                return (TriBool.no, ParamExprId.INVALID, perr)
            acc_verdict = acc_verdict.logical_and(pat_verdict)
            if acc_verdict == TriBool.no:
                break
            continue
        var cr = eval_comptime_ast_expr(
            file_id,
            ast_idx,
            cl.expr,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=require_comptime,
        )
        if cr.kind == EvalOutcomeKind.error_poisoned:
            return (TriBool.no, ParamExprId.INVALID, _eval_diag_id(cr))
        if case .struct_val(sv_tid_cb, _) = cr.value:
            if not is_std_bool_struct_type_wg(dm, sv_tid_cb):
                var sv_ct_cb = dm.arenas.types.resolve_canonical(sv_tid_cb)
                if sv_ct_cb.is_valid() and Int(sv_ct_cb.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(sv_sd_r, _) = dm.arenas.types.get(
                        sv_ct_cb
                    ).kind:
                        var sv_sd = _unwrap_import_decl(
                            dm, diag, sv_sd_r, cl.span
                        )
                        if (
                            dm.arenas.decls.is_valid_id(sv_sd)
                            and not dm.is_std_package_decl(sv_sd)
                            and dm.arenas.decls.get_entry(sv_sd).kind
                            == DeclKind.struct_decl
                        ):
                            var has_bool_m = False
                            if not dm.arenas.decls.has_signature(sv_sd):
                                try:
                                    _ = dm.resolve_decl_signature(
                                        diag, sv_sd, cl.span
                                    )
                                except:
                                    pass
                            if dm.arenas.decls.has_signature(sv_sd):
                                var ms_cb = dm.arenas.decls.get_signature(
                                    sv_sd
                                ).members_scope
                                if ms_cb.is_valid():
                                    var bsym_cb = dm.arenas.interner.intern(
                                        "__bool__"
                                    )
                                    var bhits_cb = (
                                        dm.arenas.scopes.lookup_local(
                                            ms_cb, bsym_cb
                                        )
                                    )
                                    if len(bhits_cb) > 0:
                                        has_bool_m = True
                            if not has_bool_m:
                                var sname_cb = String(
                                    dm.arenas.interner.resolve_ref(
                                        dm.arenas.decls.get_entry(
                                            sv_sd
                                        ).name_sym
                                    )
                                )
                                var did_cb = ctx._emit_diag(
                                    diag,
                                    "undefined-member",
                                    cl.span,
                                    String(
                                        "'",
                                        sname_cb,
                                        (
                                            "' does not implement the"
                                            " '__bool__' method"
                                        ),
                                    ),
                                )
                                return (TriBool.no, ParamExprId.INVALID, did_cb)
        var v = prove_bool_expr(
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            cr.value,
        )
        var pe = _pvalue_to_param_expr(dm.arenas.param_exprs, cr.value)
        if pe.is_valid() and pe_contains_origin_eq(dm.arenas.param_exprs, pe):
            cf_ctx.summary.origin_eq_in_comptime_cf.append(clauses[ci].span)
        if not acc_pe.is_valid():
            acc_pe = pe
        else:
            var pair: List[ParamExprId] = [acc_pe, pe]
            acc_pe = dm.arenas.param_exprs.fold_param_op(
                ParamOpCode.logical_and,
                dm.arenas.param_exprs.push_args(ImmSpan(pair)),
                bool_tid,
            )
        acc_verdict = acc_verdict.logical_and(v)
        if acc_verdict == TriBool.no:
            if require_comptime:
                for cj in range(ci + 1, len(clauses)):
                    if clauses[cj].expr.is_valid():
                        var rchk = _scan_comptime_cond_for_runtime_value[
                            _ComptimeCFDispatcher
                        ](
                            file_id,
                            ast_idx,
                            clauses[cj].expr,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            clauses[cj].span,
                        )
                        if rchk:
                            return (TriBool.no, ParamExprId.INVALID, rchk)
            break
    if not acc_pe.is_valid():
        acc_pe = dm.arenas.param_exprs.make_bool(True)
    return (acc_verdict, acc_pe, None)


def _pe_contains_origin_eq(pe_store: ParamExprStore, root: ParamExprId) -> Bool:
    return pe_contains_origin_eq(pe_store, root)


def _stmt_list_diverges(
    file_id: FileId,
    ast_idx: UInt32,
    stmts: List[StmtId],
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> Bool:
    var ast_stmts = stmts.copy()
    for i in range(len(ast_stmts)):
        var sk = dm.files.asts[Int(ast_idx)].get_stmt(ast_stmts[i]).kind
        match sk:
            case (
                .return_stmt(_)
                | .raise_stmt(_)
                | .break_stmt()
                | .continue_stmt()
            ):
                return True
            case .assert_stmt(cond, _, is_ct):
                if is_ct:
                    var cr = eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        cond,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime=False,
                    )
                    if cr.kind != EvalOutcomeKind.error_poisoned:
                        var v = prove_bool_expr(
                            ctx,
                            dm.arenas.types,
                            dm.arenas.param_exprs,
                            dm.arenas.origins,
                            dm.arenas.traits,
                            cr.value,
                        )
                        if v == TriBool.no:
                            return True
            case _:
                pass
    return False


def _record_p4_stmt_verdict(
    mut cf_ctx: ComptimeCFContext,
    key: UInt64,
    pruned: List[Int],
    taken: Optional[Int],
    interpret_runtime: Bool,
    uncond_arm: Optional[Int] = None,
):
    """Records Phase 4 concrete pruning/taken-arm verdict ONLY on unspecialized bodies.

    Never pollutes the generic body's summary during call-site specializations
    (`len(cf_ctx.recursion.active_ct_calls) > 0`) or comptime interpreter runs (`interpret_runtime`),
    and intersects conservatively across repeat visits (e.g. `comptime for` unrolling).
    """
    if len(cf_ctx.recursion.active_ct_calls) > 0 or interpret_runtime:
        return
    var prev_opt = cf_ctx.summary.pruned_stmt_arms.find(key)
    if not prev_opt:
        cf_ctx.summary.pruned_stmt_arms[key] = pruned.copy()
        if taken:
            cf_ctx.summary.taken_stmt_arm[key] = taken.value()
        if uncond_arm:
            cf_ctx.summary.comptime_if_uncond_arm[key] = uncond_arm.value()
        return
    var prev = prev_opt.value().copy()
    var cur_set = Set[Int]()
    for i in range(len(pruned)):
        cur_set.add(pruned[i])
    var inter = List[Int]()
    for i in range(len(prev)):
        if prev[i] in cur_set:
            inter.append(prev[i])
    cf_ctx.summary.pruned_stmt_arms[key] = inter^
    if case .some(prev_t) = cf_ctx.summary.taken_stmt_arm.find(key):
        if not taken or prev_t != taken.value():
            _ = cf_ctx.summary.taken_stmt_arm.pop(key, -99)
    if case .some(prev_u) = cf_ctx.summary.comptime_if_uncond_arm.find(key):
        if not uncond_arm or prev_u != uncond_arm.value():
            _ = cf_ctx.summary.comptime_if_uncond_arm.pop(key, -99)


def eval_comptime_if(
    file_id: FileId,
    ast_idx: UInt32,
    stmt_id: StmtId,
    arms_span: SliceSpan,
    else_span: SliceSpan,
    parent_scope: ScopeId,
    arm_scopes: List[ScopeId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    in_fn_body: Bool = True,
    promote_to_parent: Bool = False,
    interpret_runtime: Bool = False,
    require_comptime: Bool = True,
) -> ComptimeCFResult:
    """Evaluates `comptime if` with concrete arm pruning and parametric assumption refinement.
    """
    var aview = dm.files.asts[Int(ast_idx)].view_if_arms(arms_span)
    var arms = List[AstIfArm](capacity=len(aview))
    for i in range(len(aview)):
        arms.append(aview[i])

    var eview = dm.files.asts[Int(ast_idx)].view_stmt_ids(else_span)
    var else_stmts = List[StmtId](capacity=len(eview))
    for i in range(len(eview)):
        else_stmts.append(eview[i])

    var pruned = List[Int]()
    var promoted = List[DeclId]()
    var prior_negated = List[ParamExprId]()
    var any_parametric = False
    var last_res = ComptimeCFResult.ok()
    var first_committed_err = DiagId.INVALID

    for ai in range(len(arms)):
        var arm = arms[ai]
        var arm_scope = arm_scopes[ai] if ai < len(arm_scopes) else parent_scope
        var arm_pat_binds = List[Tuple[UInt32, PValue]]()
        var cres = _eval_cond_clauses_with_binds(
            file_id,
            ast_idx,
            arm.clauses,
            parent_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            arm_pat_binds,
            require_comptime=require_comptime,
        )
        if cres[2]:
            return ComptimeCFResult.failed(cres[2].value())
        var verdict = cres[0]
        var cond_pe = cres[1]

        if verdict == TriBool.yes:
            for rem in range(ai + 1, len(arms)):
                pruned.append(rem)
            if len(else_stmts) > 0:
                pruned.append(len(arms))
            _record_p4_stmt_verdict(
                cf_ctx,
                phase4_stmt_key(file_id, stmt_id),
                pruned,
                Optional[Int](ai) if not any_parametric else None,
                interpret_runtime,
                Optional[Int](ai),
            )
            if promote_to_parent and arm_scope != parent_scope:
                var pd = _promote_scope_decls(dm, arm_scope, parent_scope)
                for pi in range(len(pd)):
                    promoted.append(pd[pi])

            var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(arm.body)
            var bstmts = List[StmtId](capacity=len(bview))
            for bi in range(len(bview)):
                bstmts.append(bview[bi])
            var fdepth = ctx.push_frame()
            if len(arm_pat_binds) > 0:
                cf_ctx.exec.comptime_if_arm_pat_binds[
                    (phase4_stmt_key(file_id, stmt_id), ai)
                ] = arm_pat_binds.copy()
            for pbi in range(len(arm_pat_binds)):
                ctx.bind_local(arm_pat_binds[pbi][0], arm_pat_binds[pbi][1])
            var r = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                file_id,
                ast_idx,
                bstmts,
                arm_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                in_fn_body=in_fn_body,
                interpret_runtime=interpret_runtime,
            )
            ctx.pop_frame(fdepth)
            if require_comptime:
                for rem in range(ai + 1, len(arms)):
                    var rem_cview = dm.files.asts[
                        Int(ast_idx)
                    ].view_cond_clauses(arms[rem].clauses)
                    var rem_cls = List[AstCondClause](capacity=len(rem_cview))
                    for rci in range(len(rem_cview)):
                        rem_cls.append(rem_cview[rci])
                    for rci in range(len(rem_cls)):
                        if rem_cls[rci].expr.is_valid():
                            var rc_err = _scan_comptime_cond_for_runtime_value[
                                _ComptimeCFDispatcher
                            ](
                                file_id,
                                ast_idx,
                                rem_cls[rci].expr,
                                parent_scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                rem_cls[rci].span,
                            )
                            if rc_err:
                                if case .error_poisoned(_) = r.outcome:
                                    break
                                return ComptimeCFResult.failed(rc_err.value())
            r.pruned_arms = pruned^
            r.promoted_decls = promoted^
            return r^

        if verdict == TriBool.no:
            pruned.append(ai)
            prior_negated.append(cond_pe)
            continue

        # Parametric condition: evaluate under AssumptionGuard + SpecToken
        any_parametric = True
        var tok = ctx.begin_speculative_diags()
        var scope_guard = ctx.push_assumption_scope()
        for pj in range(len(prior_negated)):
            ctx.assumptions.push_cond_assumptions(
                prior_negated[pj],
                dm.arenas.param_exprs,
                dm.arenas.traits,
                invert=True,
            )
        ctx.assumptions.push_cond_assumptions(
            cond_pe, dm.arenas.param_exprs, dm.arenas.traits, invert=False
        )

        var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(arm.body)
        var bstmts = List[StmtId](capacity=len(bview))
        for bi in range(len(bview)):
            bstmts.append(bview[bi])
        var fdepth = ctx.push_frame()
        var r = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
            file_id,
            ast_idx,
            bstmts,
            arm_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            interpret_runtime=False,
        )
        ctx.pop_frame(fdepth)
        ctx.pop_assumption_scope(scope_guard)
        # In parametric arms, commit provably violated where constraints while discarding speculative errors
        if case .some(wv_did) = ctx.end_speculative_diags_commit_matching(
            tok, diag, "where-violated"
        ):
            if not first_committed_err.is_valid():
                first_committed_err = wv_did
        prior_negated.append(cond_pe)
        last_res = r^

    if len(else_stmts) > 0:
        var else_scope = (
            arm_scopes[len(arms)] if len(arms)
            < len(arm_scopes) else parent_scope
        )
        if not any_parametric:
            _record_p4_stmt_verdict(
                cf_ctx,
                phase4_stmt_key(file_id, stmt_id),
                pruned,
                Optional[Int](-1),
                interpret_runtime,
            )
            if promote_to_parent and else_scope != parent_scope:
                var pd = _promote_scope_decls(dm, else_scope, parent_scope)
                for pi in range(len(pd)):
                    promoted.append(pd[pi])
            var fdepth = ctx.push_frame()
            var r = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                file_id,
                ast_idx,
                else_stmts,
                else_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                in_fn_body=in_fn_body,
                interpret_runtime=interpret_runtime,
            )
            ctx.pop_frame(fdepth)
            r.pruned_arms = pruned^
            r.promoted_decls = promoted^
            return r^
        var tok = ctx.begin_speculative_diags()
        var scope_guard = ctx.push_assumption_scope()
        for pj in range(len(prior_negated)):
            ctx.assumptions.push_cond_assumptions(
                prior_negated[pj],
                dm.arenas.param_exprs,
                dm.arenas.traits,
                invert=True,
            )
        var fdepth = ctx.push_frame()
        var r = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
            file_id,
            ast_idx,
            else_stmts,
            else_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            interpret_runtime=False,
        )
        ctx.pop_frame(fdepth)
        ctx.pop_assumption_scope(scope_guard)
        if case .some(wv_did) = ctx.end_speculative_diags_commit_matching(
            tok, diag, "where-violated"
        ):
            if not first_committed_err.is_valid():
                first_committed_err = wv_did
        last_res = r^

    _record_p4_stmt_verdict(
        cf_ctx,
        phase4_stmt_key(file_id, stmt_id),
        pruned,
        Optional[Int](-2) if not any_parametric else None,
        interpret_runtime,
    )
    if first_committed_err.is_valid():
        var fail_res = ComptimeCFResult.failed(first_committed_err)
        fail_res.pruned_arms = pruned^
        fail_res.promoted_decls = promoted^
        return fail_res^
    last_res.pruned_arms = pruned^
    last_res.promoted_decls = promoted^
    return last_res^


def _match_ast_pattern(
    ast_idx: UInt32,
    pat_expr: ExprId,
    subject: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    mut bindings: List[Tuple[UInt32, PValue]],
) -> TriBool:
    var cur = dm.files.asts[Int(ast_idx)].unwrap_parens(pat_expr)
    if not cur.is_valid():
        return TriBool.unknown
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    match node.kind:
        case .discard_lit():
            return TriBool.yes
        case .decl_ref(sym, _):
            if sym == StringInterner.SYM_WILDCARD:
                return TriBool.yes
            bindings.append((sym, subject))
            return TriBool.yes
        case .int_lit(v, _, _):
            if case .int_val(iv, _) = subject:
                return TriBool.yes if iv == Int64(v) else TriBool.no
            return TriBool.unknown
        case .bool_lit(b):
            if case .bool_val(bv) = subject:
                return TriBool.yes if bv == b else TriBool.no
            return TriBool.unknown
        case .none_lit():
            if case .none_val() = subject:
                return TriBool.yes
            if case .symbolic_param_expr(_) = subject:
                return TriBool.unknown
            return TriBool.no
        case .string_lit(sspan, _):
            if case .string_val(sv) = subject:
                var syms = dm.files.asts[Int(ast_idx)].view_syms(sspan)
                var joined = String("")
                for i in range(len(syms)):
                    joined += _strip_quotes(
                        String(dm.arenas.interner.resolve_ref(syms[i]))
                    )
                return (
                    TriBool.yes if String(dm.arenas.interner.resolve_ref(sv))
                    == joined else TriBool.no
                )
            return TriBool.unknown
        case .tuple_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var pat_elems = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                pat_elems.append(ev[i])
            if case .param_list_val(_, subj_span) = subject:
                var subj_elems = dm.arenas.param_exprs._snapshot_args(subj_span)
                if len(pat_elems) != len(subj_elems):
                    return TriBool.no
                var overall = TriBool.yes
                for i in range(len(pat_elems)):
                    var elem_pe = subj_elems[i]
                    var elem_pv = PValue.symbolic_param_expr(elem_pe)
                    var eev = eval_param_expr_with_inliner(
                        elem_pe,
                        ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        cf_ctx.memo.inliner,
                        diag,
                        span,
                        emit_div_zero_error=False,
                    )
                    if eev.kind != EvalOutcomeKind.error_poisoned:
                        elem_pv = eev.value
                    var sub_res = _match_ast_pattern(
                        ast_idx,
                        pat_elems[i],
                        elem_pv,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        bindings,
                    )
                    if sub_res == TriBool.no:
                        return TriBool.no
                    if sub_res == TriBool.unknown:
                        overall = TriBool.unknown
                return overall
            if case .symbolic_param_expr(_) = subject:
                return TriBool.unknown
            return TriBool.no
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.var_pat or uop == AstUnaryOp.ref_pat:
                return _match_ast_pattern(
                    ast_idx,
                    inner,
                    subject,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    bindings,
                )
        case .binary_op(bop, lhs, rhs):
            if bop == AstBinaryOp.as_pat:
                var lhs_res = _match_ast_pattern(
                    ast_idx, lhs, subject, dm, diag, ctx, cf_ctx, span, bindings
                )
                if lhs_res != TriBool.no:
                    var ru = dm.files.asts[Int(ast_idx)].unwrap_parens(rhs)
                    if ru.is_valid():
                        if case .decl_ref(rsym, _) = (
                            dm.files.asts[Int(ast_idx)].get_expr(ru).kind
                        ):
                            if rsym != StringInterner.SYM_WILDCARD:
                                bindings.append((rsym, subject))
                return lhs_res
        case _:
            pass
    return TriBool.unknown


def _scan_match_case_guard_for_runtime(
    file_id: FileId,
    ast_idx: UInt32,
    mc: AstMatchCase,
    cscope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> Optional[DiagId]:
    if not mc.guard_expr.is_valid():
        return None
    var rpat_syms = List[UInt32]()
    if mc.pattern.is_valid():
        _collect_pattern_bound_syms(
            dm.files.asts[Int(ast_idx)], mc.pattern, rpat_syms
        )
    var rfdepth = ctx.push_frame()
    for rbi in range(len(rpat_syms)):
        ctx.bind_local(rpat_syms[rbi], PValue.none_val())
    var rguard_err = _scan_comptime_cond_for_runtime_value[
        _ComptimeCFDispatcher
    ](
        file_id,
        ast_idx,
        mc.guard_expr,
        cscope,
        dm,
        diag,
        ctx,
        cf_ctx,
        mc.span,
    )
    ctx.pop_frame(rfdepth)
    return rguard_err


def eval_comptime_match(
    file_id: FileId,
    ast_idx: UInt32,
    stmt_id: StmtId,
    subject_expr: ExprId,
    cases_span: SliceSpan,
    parent_scope: ScopeId,
    case_scopes: List[ScopeId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    in_fn_body: Bool = True,
    promote_to_parent: Bool = False,
    interpret_runtime: Bool = False,
    require_comptime: Bool = True,
) -> ComptimeCFResult:
    """Evaluates `comptime match` with pattern matching, guards, and dead-arm pruning.
    """
    if require_comptime and subject_expr.is_valid():
        var subj_span = dm.files.asts[Int(ast_idx)].expr_span(subject_expr)
        if case .some(terr) = _check_type_of_container_mat(
            file_id,
            ast_idx,
            subject_expr,
            parent_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            subj_span,
        ):
            return ComptimeCFResult.failed(terr)
    var sr = eval_comptime_ast_expr(
        file_id,
        ast_idx,
        subject_expr,
        parent_scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=require_comptime,
    )
    if sr.kind == EvalOutcomeKind.error_poisoned:
        return ComptimeCFResult.failed(_eval_diag_id(sr))
    var scrut_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, sr.value)
    if scrut_pe.is_valid() and pe_contains_origin_eq(
        dm.arenas.param_exprs, scrut_pe
    ):
        cf_ctx.summary.origin_eq_in_comptime_cf.append(
            dm.files.asts[Int(ast_idx)].expr_span(subject_expr)
        )

    var mview = dm.files.asts[Int(ast_idx)].view_match_cases(cases_span)
    var cases = List[AstMatchCase](capacity=len(mview))
    for i in range(len(mview)):
        cases.append(mview[i])

    var pruned = List[Int]()
    var promoted = List[DeclId]()
    var any_parametric = False
    var last_res = ComptimeCFResult.ok()
    var first_committed_err = DiagId.INVALID

    for ci in range(len(cases)):
        var mc = cases[ci]
        var cscope = case_scopes[ci] if ci < len(case_scopes) else parent_scope
        var p_binds = List[Tuple[UInt32, PValue]]()
        var pat_v = _match_ast_pattern(
            ast_idx,
            mc.pattern,
            sr.value,
            dm,
            diag,
            ctx,
            cf_ctx,
            mc.span,
            p_binds,
        )
        if pat_v == TriBool.no:
            if (
                require_comptime
                and not interpret_runtime
                and mc.guard_expr.is_valid()
            ):
                if case .some(gerr) = _scan_match_case_guard_for_runtime(
                    file_id, ast_idx, mc, cscope, dm, diag, ctx, cf_ctx
                ):
                    return ComptimeCFResult.failed(gerr)
            pruned.append(ci)
            continue

        var p_bound_syms = List[UInt32]()
        if mc.pattern.is_valid():
            _collect_pattern_bound_syms(
                dm.files.asts[Int(ast_idx)], mc.pattern, p_bound_syms
            )
        var fdepth = ctx.push_frame()
        for psi in range(len(p_bound_syms)):
            ctx.bind_local(
                p_bound_syms[psi],
                _record_opaque_rt_expr(dm, cf_ctx, False, TypeId.INVALID),
            )
        for bi in range(len(p_binds)):
            ctx.bind_local(p_binds[bi][0], p_binds[bi][1])

        var guard_v = TriBool.yes
        var guard_pe = ParamExprId.INVALID
        if mc.guard_expr.is_valid():
            if require_comptime:
                if case .some(terr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    mc.guard_expr,
                    cscope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    mc.span,
                ):
                    ctx.pop_frame(fdepth)
                    return ComptimeCFResult.failed(terr)
            var gr = eval_comptime_ast_expr(
                file_id,
                ast_idx,
                mc.guard_expr,
                cscope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=require_comptime,
            )
            if gr.kind == EvalOutcomeKind.error_poisoned:
                ctx.pop_frame(fdepth)
                return ComptimeCFResult.failed(_eval_diag_id(gr))
            guard_v = prove_bool_expr(
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                gr.value,
            )
            guard_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, gr.value)
            if guard_pe.is_valid() and pe_contains_origin_eq(
                dm.arenas.param_exprs, guard_pe
            ):
                cf_ctx.summary.origin_eq_in_comptime_cf.append(cases[ci].span)

        if guard_v == TriBool.no:
            ctx.pop_frame(fdepth)
            pruned.append(ci)
            continue

        var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(mc.body)
        var bstmts = List[StmtId](capacity=len(bview))
        for bi in range(len(bview)):
            bstmts.append(bview[bi])

        if (
            pat_v == TriBool.yes
            and guard_v == TriBool.yes
            and not any_parametric
        ):
            if require_comptime and not interpret_runtime:
                for rem in range(ci + 1, len(cases)):
                    if cases[rem].guard_expr.is_valid():
                        var rscope = (
                            case_scopes[rem] if rem
                            < len(case_scopes) else parent_scope
                        )
                        if case .some(
                            rguard_err
                        ) = _scan_match_case_guard_for_runtime(
                            file_id,
                            ast_idx,
                            cases[rem],
                            rscope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                        ):
                            ctx.pop_frame(fdepth)
                            return ComptimeCFResult.failed(rguard_err)
            for rem in range(ci + 1, len(cases)):
                pruned.append(rem)
            _record_p4_stmt_verdict(
                cf_ctx,
                phase4_stmt_key(file_id, stmt_id),
                pruned,
                Optional[Int](ci) if not any_parametric else None,
                interpret_runtime,
            )
            if promote_to_parent and cscope != parent_scope:
                var pd = _promote_scope_decls(dm, cscope, parent_scope)
                for pi in range(len(pd)):
                    promoted.append(pd[pi])
            var r = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                file_id,
                ast_idx,
                bstmts,
                cscope,
                dm,
                diag,
                ctx,
                cf_ctx,
                in_fn_body=in_fn_body,
                interpret_runtime=interpret_runtime,
            )
            ctx.pop_frame(fdepth)
            r.pruned_arms = pruned^
            r.promoted_decls = promoted^
            return r^

        any_parametric = True
        var tok = ctx.begin_speculative_diags()
        var scope_guard = ctx.push_assumption_scope()
        if guard_pe.is_valid():
            ctx.assumptions.push_cond_assumptions(
                guard_pe, dm.arenas.param_exprs, dm.arenas.traits, invert=False
            )
        var r = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
            file_id,
            ast_idx,
            bstmts,
            cscope,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            interpret_runtime=False,
        )
        ctx.pop_frame(fdepth)
        ctx.pop_assumption_scope(scope_guard)
        if case .some(wv_did) = ctx.end_speculative_diags_commit_matching(
            tok, diag, "where-violated"
        ):
            if not first_committed_err.is_valid():
                first_committed_err = wv_did
        last_res = r^

    _record_p4_stmt_verdict(
        cf_ctx,
        phase4_stmt_key(file_id, stmt_id),
        pruned,
        Optional[Int](-2) if not any_parametric else None,
        interpret_runtime,
    )
    if first_committed_err.is_valid():
        var fail_res = ComptimeCFResult.failed(first_committed_err)
        fail_res.pruned_arms = pruned^
        fail_res.promoted_decls = promoted^
        return fail_res^
    last_res.pruned_arms = pruned^
    last_res.promoted_decls = promoted^
    return last_res^


def eval_comptime_guard(
    file_id: FileId,
    ast_idx: UInt32,
    stmt_id: StmtId,
    clauses_span: SliceSpan,
    else_span: SliceSpan,
    parent_scope: ScopeId,
    else_scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    in_fn_body: Bool = True,
    interpret_runtime: Bool = False,
) -> ComptimeCFResult:
    """Evaluates `comptime __guard cond else: <exit>` and permanently refines continuation assumptions.
    """
    var eview = dm.files.asts[Int(ast_idx)].view_stmt_ids(else_span)
    var else_stmts = List[StmtId](capacity=len(eview))
    for i in range(len(eview)):
        else_stmts.append(eview[i])

    if not _stmt_list_diverges(
        file_id, ast_idx, else_stmts, else_scope, dm, diag, ctx, cf_ctx
    ):
        var sp = dm.files.asts[Int(ast_idx)].get_stmt(stmt_id).span
        var did = ctx._emit_diag(
            diag,
            "comptime-guard-not-diverging",
            sp,
            (
                "body of 'comptime guard' else clause must exit the enclosing"
                " scope"
            ),
        )
        return ComptimeCFResult.failed(did)

    var cres = _eval_cond_clauses(
        file_id, ast_idx, clauses_span, parent_scope, dm, diag, ctx, cf_ctx
    )
    if cres[2]:
        return ComptimeCFResult.failed(cres[2].value())
    var verdict = cres[0]
    var cond_pe = cres[1]
    var gkey = phase4_stmt_key(file_id, stmt_id)
    if len(cf_ctx.recursion.active_ct_calls) == 0 and not interpret_runtime:
        if case .some(prev_gv) = cf_ctx.summary.comptime_guard_verdicts.find(
            gkey
        ):
            if prev_gv != verdict:
                cf_ctx.summary.comptime_guard_verdicts[gkey] = TriBool.unknown
        else:
            cf_ctx.summary.comptime_guard_verdicts[gkey] = verdict

    if verdict == TriBool.yes:
        if len(cf_ctx.recursion.active_ct_calls) == 0 and not interpret_runtime:
            _record_p4_stmt_verdict(cf_ctx, gkey, [0], None, interpret_runtime)
        ctx.assumptions.push_cond_assumptions(
            cond_pe, dm.arenas.param_exprs, dm.arenas.traits, invert=False
        )
        var res = ComptimeCFResult.ok()
        res.pruned_arms.append(0)
        return res^

    if verdict == TriBool.no:
        var scope_guard = ctx.push_assumption_scope()
        ctx.assumptions.push_cond_assumptions(
            cond_pe, dm.arenas.param_exprs, dm.arenas.traits, invert=True
        )
        var fdepth = ctx.push_frame()
        var er = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
            file_id,
            ast_idx,
            else_stmts,
            else_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            interpret_runtime=interpret_runtime,
        )
        ctx.pop_frame(fdepth)
        ctx.pop_assumption_scope(scope_guard)
        if case .error_poisoned(did) = er.outcome:
            return ComptimeCFResult.failed(did)
        if case .returned(_) = er.outcome:
            return er^
        var div = ComptimeCFResult.ok()
        div.outcome = ComptimeCFOutcomeKind.diverged()
        return div^

    # Parametric __guard: speculatively check else under `not cond`, then push `cond` permanently
    var tok = ctx.begin_speculative_diags()
    var scope_guard = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(
        cond_pe, dm.arenas.param_exprs, dm.arenas.traits, invert=True
    )
    var fdepth = ctx.push_frame()
    _ = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
        file_id,
        ast_idx,
        else_stmts,
        else_scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        in_fn_body=in_fn_body,
        interpret_runtime=False,
    )
    ctx.pop_frame(fdepth)
    ctx.pop_assumption_scope(scope_guard)
    var guard_wv = ctx.end_speculative_diags_commit_matching(
        tok, diag, "where-violated"
    )

    ctx.assumptions.push_cond_assumptions(
        cond_pe, dm.arenas.param_exprs, dm.arenas.traits, invert=False
    )
    if guard_wv:
        return ComptimeCFResult.failed(guard_wv.value())
    return ComptimeCFResult.ok()


@inline(.never)
def _eval_comptime_for_collect_iter(
    file_id: FileId,
    ast_idx: UInt32,
    iter_expr: ExprId,
    parent_scope: ScopeId,
    stmt_span: FileSpan,
    idx_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut iter_vals: List[PValue],
    mut is_concrete_iter: Bool,
    mut concrete_elem_tid: TypeId,
    mut sym_stop_pe: ParamExprId,
    mut failed: Bool,
) -> ComptimeCFResult:
    failed = True
    var iter_u = dm.files.asts[Int(ast_idx)].unwrap_parens(iter_expr)
    if iter_u.is_valid():
        var inode = dm.files.asts[Int(ast_idx)].get_expr(iter_u)
        if case .call(callee, args_span) = inode.kind:
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
            if cu.is_valid():
                if case .decl_ref(csym, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                ):
                    if dm.arenas.interner.resolve_ref(csym) == "range":
                        var aview = dm.files.asts[Int(ast_idx)].view_call_args(
                            args_span
                        )
                        var rargs = List[ExprId](capacity=len(aview))
                        for ai in range(len(aview)):
                            rargs.append(aview[ai].value)
                        var rvals = List[EvalResult](capacity=len(rargs))
                        for ai in range(len(rargs)):
                            var rr = eval_comptime_ast_expr(
                                file_id,
                                ast_idx,
                                rargs[ai],
                                parent_scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                require_comptime=True,
                            )
                            if rr.kind == EvalOutcomeKind.error_poisoned:
                                return ComptimeCFResult.failed(
                                    _eval_diag_id(rr)
                                )
                            var rarg_pe = _pvalue_to_param_expr(
                                dm.arenas.param_exprs, rr.value
                            )
                            if rarg_pe.is_valid() and pe_contains_origin_eq(
                                dm.arenas.param_exprs, rarg_pe
                            ):
                                cf_ctx.summary.origin_eq_in_comptime_cf.append(
                                    dm.files.asts[Int(ast_idx)].expr_span(
                                        rargs[ai]
                                    )
                                )
                            rvals.append(rr^)
                        var start_opt: Optional[Int64] = Int64(0)
                        var stop_opt: Optional[Int64] = None
                        var step_opt: Optional[Int64] = Int64(1)
                        if len(rvals) == 1:
                            if case .int_val(sv, _) = rvals[0].value:
                                stop_opt = sv
                            else:
                                sym_stop_pe = _pvalue_to_param_expr(
                                    dm.arenas.param_exprs, rvals[0].value
                                )
                        elif len(rvals) == 2:
                            if case .int_val(stv, _) = rvals[0].value:
                                start_opt = stv
                            else:
                                start_opt = None
                            if case .int_val(spv, _) = rvals[1].value:
                                stop_opt = spv
                            else:
                                sym_stop_pe = _pvalue_to_param_expr(
                                    dm.arenas.param_exprs, rvals[1].value
                                )
                        elif len(rvals) >= 3:
                            if case .int_val(stv, _) = rvals[0].value:
                                start_opt = stv
                            else:
                                start_opt = None
                            if case .int_val(spv, _) = rvals[1].value:
                                stop_opt = spv
                            if case .int_val(stepv, _) = rvals[2].value:
                                step_opt = stepv
                            else:
                                step_opt = None
                        if start_opt and stop_opt and step_opt:
                            var cur_i = start_opt.value()
                            var stop_i = stop_opt.value()
                            var step_i = step_opt.value()
                            if step_i == 0:
                                var did = ctx._emit_diag(
                                    diag,
                                    "comptime-div-by-zero",
                                    stmt_span,
                                    "comptime for range() step cannot be zero",
                                )
                                return ComptimeCFResult.failed(did)
                            is_concrete_iter = True
                            while (step_i > 0 and cur_i < stop_i) or (
                                step_i < 0 and cur_i > stop_i
                            ):
                                iter_vals.append(PValue.int_val(cur_i, idx_tid))
                                cur_i += step_i
                                if (
                                    UInt64(len(iter_vals))
                                    > ctx.budget.max_loop_iters
                                ):
                                    break

    if not is_concrete_iter and not sym_stop_pe.is_valid():
        if iter_u.is_valid():
            var ik = dm.files.asts[Int(ast_idx)].get_expr(iter_u).kind
            if case .tuple_lit(_) = ik:
                var did = ctx._emit_diag(
                    diag,
                    "invalid-comptime-iter",
                    stmt_span,
                    "'Tuple' does not implement the '__iter__' method",
                )
                return ComptimeCFResult.failed(did)
            if case .list_lit(lspan) = ik:
                if lspan.is_empty():
                    var did = ctx._emit_diag(
                        diag,
                        "invalid-comptime-iter",
                        stmt_span,
                        "cannot emit an empty list without a contextual type",
                    )
                    return ComptimeCFResult.failed(did)
        var ir = eval_comptime_ast_expr(
            file_id,
            ast_idx,
            iter_expr,
            parent_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=True,
        )
        if ir.kind == EvalOutcomeKind.error_poisoned:
            return ComptimeCFResult.failed(_eval_diag_id(ir))
        var iter_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, ir.value)
        if iter_pe.is_valid() and pe_contains_origin_eq(
            dm.arenas.param_exprs, iter_pe
        ):
            cf_ctx.summary.origin_eq_in_comptime_cf.append(
                dm.files.asts[Int(ast_idx)].expr_span(iter_expr)
            )
        if case .param_list_val(_, espan) = ir.value:
            is_concrete_iter = True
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
                    stmt_span,
                )
                if eev.kind == EvalOutcomeKind.error_poisoned:
                    return ComptimeCFResult.failed(_eval_diag_id(eev))
                iter_vals.append(eev.value)
        elif case .mem_ref_val(raw_id, _) = ir.value:
            if (raw_id & _CT_LIST_BLOB_TAG) != 0:
                var lidx = Int(raw_id & UInt32(0x3FFF_FFFF))
                if lidx < len(cf_ctx.exec.ct_lists):
                    is_concrete_iter = True
                    for ei in range(len(cf_ctx.exec.ct_lists[lidx])):
                        iter_vals.append(cf_ctx.exec.ct_lists[lidx][ei])
                    if lidx < len(cf_ctx.exec.ct_list_elem_types):
                        concrete_elem_tid = cf_ctx.exec.ct_list_elem_types[lidx]

    failed = False
    return ComptimeCFResult.ok()


@inline(.never)
def _eval_comptime_for_symbolic(
    file_id: FileId,
    ast_idx: UInt32,
    stmt_id: StmtId,
    loop_scope: ScopeId,
    stmt_span: FileSpan,
    target_syms: List[Tuple[UInt32, FileSpan]],
    body_stmts: List[StmtId],
    sym_stop_pe: ParamExprId,
    idx_tid: TypeId,
    in_fn_body: Bool,
    interpret_runtime: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> ComptimeCFResult:
    # Symbolic range / variadic bound: single-pass symbolic check with 0 <= i < stop
    var prev_imm = List[UInt32]()
    for ti in range(len(target_syms)):
        var tsym = target_syms[ti][0]
        if (
            tsym != 0
            and tsym != StringInterner.SYM_WILDCARD
            and tsym not in cf_ctx.exec.immutable_bindings
        ):
            cf_ctx.exec.immutable_bindings.add(tsym)
            prev_imm.append(tsym)
    var scope_guard = ctx.push_assumption_scope()
    var fdepth = ctx.push_frame()
    if len(target_syms) > 0:
        for ti in range(len(target_syms)):
            var tsym = target_syms[ti][0]
            if tsym == 0 or tsym == StringInterner.SYM_WILDCARD:
                continue
            var sym_var: ParamExprId
            var lhits = dm.arenas.scopes.lookup_local(loop_scope, tsym)
            if len(lhits) > 0 and not ctx.lookup_decl(lhits[0]):
                sym_var = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(lhits[0], idx_tid)
                )
                ctx.bind_decl(lhits[0], PValue.symbolic_param_expr(sym_var))
            else:
                var tag = (
                    (Int64(file_id.raw) << 40)
                    | (Int64(stmt_id.raw) << 16)
                    | (Int64(len(cf_ctx.recursion.active_ct_calls)) << 8)
                    | Int64(ti)
                )
                sym_var = dm.arenas.param_exprs.intern(
                    ParamExprNode.quote_node(
                        dm.arenas.param_exprs.make_int(tag, idx_tid)
                    )
                )
            ctx.bind_local(tsym, PValue.symbolic_param_expr(sym_var))
            if ti == 0:
                ctx.assumptions.tighten_int_ge(sym_var, 0)
                if sym_stop_pe.is_valid():
                    var bool_tid = dm.arenas.types.intern(
                        TypeKind.mlir_int_type(1, False)
                    )
                    var lt_args: List[ParamExprId] = [sym_var, sym_stop_pe]
                    var lt_cond = dm.arenas.param_exprs.fold_param_op(
                        ParamOpCode.lt,
                        dm.arenas.param_exprs.push_args(ImmSpan(lt_args)),
                        bool_tid,
                    )
                    ctx.assumptions.push_cond_assumptions(
                        lt_cond,
                        dm.arenas.param_exprs,
                        dm.arenas.traits,
                        invert=False,
                    )
    if interpret_runtime:
        ctx.pop_frame(fdepth)
        ctx.pop_assumption_scope(scope_guard)
        for ti in range(len(prev_imm)):
            cf_ctx.exec.immutable_bindings.discard(prev_imm[ti])
        var sym_for_has_ret = False
        var ret_scan_work = body_stmts.copy()
        while len(ret_scan_work) > 0:
            var rs_id = ret_scan_work.pop()
            if not rs_id.is_valid():
                continue
            match dm.files.asts[Int(ast_idx)].get_stmt(rs_id).kind:
                case .return_stmt(_):
                    sym_for_has_ret = True
                    break
                case .if_stmt(if_brs, if_els, _):
                    var if_brs_c = if_brs
                    var if_els_c = if_els
                    var bv_r = dm.files.asts[Int(ast_idx)].view_if_arms(
                        if_brs_c
                    )
                    for bi_r in range(len(bv_r)):
                        var st_r = dm.files.asts[Int(ast_idx)].view_stmt_ids(
                            bv_r[bi_r].body
                        )
                        for si_r in range(len(st_r)):
                            ret_scan_work.append(st_r[si_r])
                    var ev_r = dm.files.asts[Int(ast_idx)].view_stmt_ids(
                        if_els_c
                    )
                    for ei_r in range(len(ev_r)):
                        ret_scan_work.append(ev_r[ei_r])
                case .for_stmt(_, _, f_b, f_e, _) | .while_stmt(_, f_b, f_e):
                    var f_b_c = f_b
                    var f_e_c = f_e
                    var fb_r = dm.files.asts[Int(ast_idx)].view_stmt_ids(f_b_c)
                    for fi_r in range(len(fb_r)):
                        ret_scan_work.append(fb_r[fi_r])
                    var fe_r = dm.files.asts[Int(ast_idx)].view_stmt_ids(f_e_c)
                    for fi_r in range(len(fe_r)):
                        ret_scan_work.append(fe_r[fi_r])
                case _:
                    pass
        if sym_for_has_ret:
            var sym_ret_pv = PValue.symbolic_param_expr(ParamExprId.INVALID)
            return ComptimeCFResult(
                ComptimeCFOutcomeKind.returned(sym_ret_pv),
                sym_ret_pv,
                List[Int](),
                List[DeclId](),
            )
        return ComptimeCFResult.ok()
    var sr = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
        file_id,
        ast_idx,
        body_stmts,
        loop_scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        in_fn_body=in_fn_body,
        interpret_runtime=False,
    )
    ctx.pop_frame(fdepth)
    ctx.pop_assumption_scope(scope_guard)
    for ti in range(len(prev_imm)):
        cf_ctx.exec.immutable_bindings.discard(prev_imm[ti])
    return sr^


def eval_comptime_for(
    file_id: FileId,
    ast_idx: UInt32,
    stmt_id: StmtId,
    target_expr: ExprId,
    iter_expr: ExprId,
    body_span: SliceSpan,
    else_span: SliceSpan,
    parent_scope: ScopeId,
    loop_scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    in_fn_body: Bool = True,
    interpret_runtime: Bool = False,
    else_scope: ScopeId = ScopeId.INVALID,
) -> ComptimeCFResult:
    """Evaluates `comptime for` with unroll warning threshold, loop limit, immutability, and MOCO-5088.
    """
    var stmt_span = dm.files.asts[Int(ast_idx)].get_stmt(stmt_id).span
    if iter_expr.is_valid():
        if case .some(terr) = _check_type_of_container_mat(
            file_id,
            ast_idx,
            iter_expr,
            parent_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            stmt_span,
        ):
            return ComptimeCFResult.failed(terr)
    var target_syms = List[Tuple[UInt32, FileSpan]]()
    _collect_ast_target_syms(
        dm.files.asts[Int(ast_idx)], target_expr, target_syms
    )

    var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(body_span)
    var body_stmts = List[StmtId](capacity=len(bview))
    for bi in range(len(bview)):
        body_stmts.append(bview[bi])

    var eview = dm.files.asts[Int(ast_idx)].view_stmt_ids(else_span)
    var else_stmts = List[StmtId](capacity=len(eview))
    for ei in range(len(eview)):
        else_stmts.append(eview[ei])

    var iter_vals = List[PValue]()
    var is_concrete_iter = False
    var concrete_elem_tid = TypeId.INVALID
    var sym_stop_pe = ParamExprId.INVALID
    var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())

    var iter_failed = False
    var iter_r = _eval_comptime_for_collect_iter(
        file_id,
        ast_idx,
        iter_expr,
        parent_scope,
        stmt_span,
        idx_tid,
        dm,
        diag,
        ctx,
        cf_ctx,
        iter_vals,
        is_concrete_iter,
        concrete_elem_tid,
        sym_stop_pe,
        iter_failed,
    )
    if iter_failed:
        return iter_r^
    if (
        is_concrete_iter
        and len(cf_ctx.recursion.active_ct_calls) == 0
        and not interpret_runtime
    ):
        var fkey = phase4_stmt_key(file_id, stmt_id)
        if case .some(prev_tc) = cf_ctx.summary.comptime_for_trip_counts.find(
            fkey
        ):
            if prev_tc != len(iter_vals):
                _ = cf_ctx.summary.comptime_for_trip_counts.pop(fkey, -1)
        else:
            cf_ctx.summary.comptime_for_trip_counts[fkey] = len(iter_vals)
    if is_concrete_iter and concrete_elem_tid.is_valid():
        var type_err = _check_ast_target_against_type(
            ast_idx,
            target_expr,
            concrete_elem_tid,
            stmt_span,
            dm,
            diag,
            ctx,
            cf_ctx,
        )
        if type_err:
            return ComptimeCFResult.failed(type_err.value())

    if not is_concrete_iter:
        return _eval_comptime_for_symbolic(
            file_id,
            ast_idx,
            stmt_id,
            loop_scope,
            stmt_span,
            target_syms,
            body_stmts,
            sym_stop_pe,
            idx_tid,
            in_fn_body,
            interpret_runtime,
            dm,
            diag,
            ctx,
            cf_ctx,
        )
    # Concrete unrolling
    var prev_imm = List[UInt32]()
    for ti in range(len(target_syms)):
        var tsym = target_syms[ti][0]
        if (
            tsym != 0
            and tsym != StringInterner.SYM_WILDCARD
            and tsym not in cf_ctx.exec.immutable_bindings
        ):
            cf_ctx.exec.immutable_bindings.add(tsym)
            prev_imm.append(tsym)

    var warned_unroll = False
    var broke = False
    for it_idx in range(len(iter_vals)):
        var it_num = UInt64(it_idx + 1)
        if not warned_unroll and it_num > ctx.budget.loop_unroll_warn_threshold:
            warned_unroll = True
            _ = diag.emit(
                "comptime-unroll-warning",
                stmt_span,
                "comptime for loop unrolling exceeded threshold of "
                + String(ctx.budget.loop_unroll_warn_threshold)
                + " iterations",
                DiagnosticSeverity.warning,
            )
        if it_num > ctx.budget.max_loop_iters:
            for ti in range(len(prev_imm)):
                cf_ctx.exec.immutable_bindings.discard(prev_imm[ti])
            var did = ctx._emit_diag(
                diag,
                "comptime-loop-limit",
                stmt_span,
                "comptime for loop exceeded max iterations ("
                + String(ctx.budget.max_loop_iters)
                + ")",
            )
            return ComptimeCFResult.failed(did)
        if not ctx.budget.consume_step():
            for ti in range(len(prev_imm)):
                cf_ctx.exec.immutable_bindings.discard(prev_imm[ti])
            if ctx.budget.was_cancelled:
                return ComptimeCFResult.ok()
            var did = ctx._emit_diag(
                diag,
                "comptime-step-limit",
                stmt_span,
                "comptime for loop exceeded step limit",
            )
            return ComptimeCFResult.failed(did)

        var iter_uid = cf_ctx.exec.next_unroll_iter_id
        cf_ctx.exec.next_unroll_iter_id += 1
        var fdepth = ctx.push_frame()
        var unpacked = List[Tuple[UInt32, FileSpan, PValue]]()
        var uerr = _unpack_ast_target_pvalue(
            ast_idx,
            target_expr,
            iter_vals[it_idx],
            stmt_span,
            dm,
            diag,
            ctx,
            cf_ctx,
            unpacked,
            emit_div_zero_error=False,
        )
        if uerr:
            ctx.pop_frame(fdepth)
            for rti in range(len(prev_imm)):
                cf_ctx.exec.immutable_bindings.discard(prev_imm[rti])
            return ComptimeCFResult.failed(uerr.value())
        for ui in range(len(unpacked)):
            ctx.bind_local(unpacked[ui][0], unpacked[ui][2])

        var br = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
            file_id,
            ast_idx,
            body_stmts,
            loop_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            loop_iter_idx=iter_uid,
            interpret_runtime=interpret_runtime,
        )
        ctx.pop_frame(fdepth)

        match br.outcome:
            case .error_poisoned(_):
                for ti in range(len(prev_imm)):
                    cf_ctx.exec.immutable_bindings.discard(prev_imm[ti])
                return br^
            case .returned(_):
                for ti in range(len(prev_imm)):
                    cf_ctx.exec.immutable_bindings.discard(prev_imm[ti])
                return br^
            case .broke():
                broke = True
                break
            case _:
                pass

    for ti in range(len(prev_imm)):
        cf_ctx.exec.immutable_bindings.discard(prev_imm[ti])

    if not broke and len(else_stmts) > 0:
        var eff_else_scope = (
            else_scope if else_scope.is_valid() else parent_scope
        )
        var efdepth = ctx.push_frame()
        var er = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
            file_id,
            ast_idx,
            else_stmts,
            eff_else_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            interpret_runtime=interpret_runtime,
        )
        ctx.pop_frame(efdepth)
        return er^
    return ComptimeCFResult.ok()


def _is_platform_guard_method_name(mname: String) -> Bool:
    """Returns True if `mname` is a CompilationTarget OS/arch/GPU/feature query.
    """
    return (
        mname == "is_linux"
        or mname == "is_macos"
        or mname == "is_windows"
        or mname == "is_arm"
        or mname == "is_x86"
        or mname == "is_riscv"
        or mname == "is_rv32"
        or mname == "is_rv64"
        or mname == "is_apple_silicon"
        or mname == "is_apple_m1"
        or mname == "is_apple_m2"
        or mname == "is_apple_m3"
        or mname == "is_apple_m4"
        or mname == "is_apple_m5"
        or mname == "is_apple_m6"
        or mname == "is_neoverse_n1"
        or mname == "is_64bit"
        or mname == "is_32bit"
        or mname == "is_cpu"
        or mname == "is_gpu"
        or mname == "is_accelerator"
        or mname == "has_accelerator"
        or mname == "is_nvidia_gpu"
        or mname == "is_amd_gpu"
        or mname == "is_apple_gpu"
        or mname == "is_metal"
        or mname == "has_nvidia_gpu_accelerator"
        or mname == "has_amd_gpu_accelerator"
        or mname == "has_apple_gpu_accelerator"
        or mname == "has_sse4"
        or mname == "has_avx"
        or mname == "has_avx2"
        or mname == "has_avx512f"
        or mname == "has_intel_amx"
        or mname == "has_fma"
        or mname == "has_vnni"
        or mname == "has_neon"
        or mname == "has_neon_int8_dotprod"
        or mname == "has_neon_int8_matmul"
        or mname == "has_riscv_extension"
        or mname == "is_triple"
        or mname == "_has_feature"
        or mname == "_is_triple_arch"
        or mname == "_is_arch"
    )


def _is_platform_guard_free_fn_name(fname: String) -> Bool:
    """Returns True if `fname` is a std.sys platform/target compatibility free function.
    """
    return (
        fname == "os_is_linux"
        or fname == "os_is_macos"
        or fname == "os_is_windows"
        or fname == "has_accelerator"
        or fname == "has_nvidia_gpu_accelerator"
        or fname == "has_amd_gpu_accelerator"
        or fname == "has_apple_gpu_accelerator"
        or fname == "has_amd_rdna_gpu_accelerator"
        or fname == "is_gpu"
        or fname == "is_nvidia_gpu"
        or fname == "is_amd_gpu"
        or fname == "is_apple_gpu"
        or fname == "is_64bit"
        or fname == "is_32bit"
        or fname == "is_little_endian"
        or fname == "is_big_endian"
        or fname == "_is_amd_cdna"
        or fname == "_is_amd_rdna"
        or fname == "_is_amd_mi250x"
        or fname == "_is_amd_mi300x"
        or fname == "_is_amd_mi355x"
        or fname == "_is_amd_mi455x"
        or fname == "_is_sm_9x_or_newer"
        or fname == "_cdna_4_or_newer"
        or fname == "_cdna_5_or_newer"
        or fname == "get_defined_bool"
        or fname == "is_defined"
    )


def _is_unshadowed_or_std_sym(
    sym: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    """Returns True if `sym` is either unresolved in local scope (standalone unit test)
    or resolves to a `std` package declaration (never shadowed by a user declaration).
    """
    if not scope.is_valid() or Int(scope.raw) >= Int(dm.arenas.scopes.count()):
        return True
    var hits = dm.arenas.scopes.lookup_lexical(scope, sym)
    if len(hits) == 0:
        return True
    for i in range(len(hits)):
        var hu = _unwrap_import_decl(dm, diag, hits[i], span)
        if dm.arenas.decls.is_valid_id(hu) and dm.is_std_package_decl(hu):
            return True
    return False


def _is_compilation_target_receiver(
    ast_idx: UInt32,
    base_expr: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    """Returns True if `base_expr` denotes `CompilationTarget`, `CompilationTarget.current()`,
    or a local binding typed as `std.sys.info.CompilationTarget`."""
    if not base_expr.is_valid():
        return False
    var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_expr)
    if not bu.is_valid():
        return False
    var bk = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
    if case .decl_ref(bsym, _) = bk:
        if (
            StdSymbols.classify_sym(bsym, dm.arenas.interner)[0]
            == StdSymbolKind.compilation_target
        ):
            return _is_unshadowed_or_std_sym(bsym, scope, dm, diag, span)
        if scope.is_valid() and Int(scope.raw) < Int(dm.arenas.scopes.count()):
            var b_hits = dm.arenas.scopes.lookup_lexical(scope, bsym)
            if len(b_hits) > 0:
                var bd = _unwrap_import_decl(dm, diag, b_hits[0], span)
                if dm.arenas.decls.is_valid_id(
                    bd
                ) and dm.arenas.decls.has_signature(bd):
                    var bt = dm.arenas.types.resolve_canonical(
                        dm.arenas.decls.get_signature(bd).type_id
                    )
                    if bt.is_valid() and Int(bt.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(bsd, _) = dm.arenas.types.get(
                            bt
                        ).kind:
                            var bsd_u = _unwrap_import_decl(dm, diag, bsd, span)
                            if dm.arenas.std_symbols.is_kind(
                                bsd_u, StdSymbolKind.compilation_target
                            ):
                                return True
        return False
    if case .call(cal_e, cal_args) = bk:
        if cal_args.is_empty():
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(cal_e)
            if cu.is_valid():
                if case .attr_ref(inner_base, cmsym, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                ):
                    if dm.arenas.interner.resolve_ref(cmsym) == "current":
                        var ibu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            inner_base
                        )
                        if ibu.is_valid():
                            if case .decl_ref(ibsym, _) = (
                                dm.files.asts[Int(ast_idx)].get_expr(ibu).kind
                            ):
                                if (
                                    StdSymbols.classify_sym(
                                        ibsym, dm.arenas.interner
                                    )[0]
                                    == StdSymbolKind.compilation_target
                                ):
                                    return _is_unshadowed_or_std_sym(
                                        ibsym, scope, dm, diag, span
                                    )
    return False


def _is_pure_platform_guard_expr(
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    depth: Int = 0,
) -> Bool:
    """Returns True strictly when `expr_id` is a pure target OS/arch/GPU platform-guard predicate
    (`CompilationTarget.*`, `os_is_*`, `has_*_gpu_accelerator`, `is_*_gpu`, or pure boolean
    combinations thereof). Non-platform expressions (`False`, `N > 0`, arbitrary calls) return False.
    """
    if depth > 16 or not expr_id.is_valid():
        return False
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return False
    var ek = dm.files.asts[Int(ast_idx)].get_expr(eu).kind
    match ek:
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.bool_not:
                return _is_pure_platform_guard_expr(
                    ast_idx, inner, scope, dm, diag, span, depth + 1
                )
            return False
        case .binary_op(bop, lhs, rhs):
            if bop == AstBinaryOp.bool_and or bop == AstBinaryOp.bool_or:
                return _is_pure_platform_guard_expr(
                    ast_idx, lhs, scope, dm, diag, span, depth + 1
                ) and _is_pure_platform_guard_expr(
                    ast_idx, rhs, scope, dm, diag, span, depth + 1
                )
            return False
        case .decl_ref(asym, _):
            if (
                depth < 6
                and scope.is_valid()
                and Int(scope.raw) < Int(dm.arenas.scopes.count())
            ):
                var a_hits = dm.arenas.scopes.lookup_lexical(scope, asym)
                if len(a_hits) == 1:
                    var ad = _unwrap_import_decl(dm, diag, a_hits[0], span)
                    if (
                        dm.arenas.decls.is_valid_id(ad)
                        and dm.arenas.decls.get_entry(ad).kind
                        == DeclKind.alias_decl
                    ):
                        if case .some(aref) = dm.decl_ast_ref.find(ad):
                            var a_fid = aref[0]
                            var a_sid = aref[1]
                            if dm.files.has_file(a_fid):
                                var a_ai = dm.files.entries[
                                    Int(a_fid.raw)
                                ].ast_idx
                                if a_ai != 0xFFFF_FFFF and Int(a_ai) < len(
                                    dm.files.asts
                                ):
                                    if case .comptime_decl(a_cdi) = (
                                        dm.files.asts[Int(a_ai)]
                                        .get_stmt(a_sid)
                                        .kind
                                    ):
                                        var a_init = (
                                            dm.files.asts[Int(a_ai)]
                                            .get_comptime_decl(a_cdi)
                                            .init_expr
                                        )
                                        if a_init.is_valid():
                                            if depth >= 1 and a_ai != ast_idx:
                                                var ai_u = dm.files.asts[
                                                    Int(a_ai)
                                                ].unwrap_parens(a_init)
                                                if ai_u.is_valid():
                                                    if case .bool_lit(_) = (
                                                        dm.files.asts[Int(a_ai)]
                                                        .get_expr(ai_u)
                                                        .kind
                                                    ):
                                                        return True
                                            var a_sc = (
                                                dm.arenas.decls.get_entry(
                                                    ad
                                                ).scope
                                            )
                                            return _is_pure_platform_guard_expr(
                                                a_ai,
                                                a_init,
                                                a_sc,
                                                dm,
                                                diag,
                                                span,
                                                depth + 1,
                                            )
            return False
        case .call(callee_e, args_span):
            if not args_span.is_empty():
                return False
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee_e)
            if not cu.is_valid():
                return False
            var ck = dm.files.asts[Int(ast_idx)].get_expr(cu).kind
            if case .attr_ref(base_e, msym, _) = ck:
                var mname = String(dm.arenas.interner.resolve_ref(msym))
                return _is_platform_guard_method_name(
                    mname
                ) and _is_compilation_target_receiver(
                    ast_idx, base_e, scope, dm, diag, span
                )
            if case .subscript(sub_base, _) = ck:
                var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sub_base)
                if not sbu.is_valid():
                    return False
                var sbk = dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
                if case .attr_ref(base_e, msym, _) = sbk:
                    var mname = String(dm.arenas.interner.resolve_ref(msym))
                    return _is_platform_guard_method_name(
                        mname
                    ) and _is_compilation_target_receiver(
                        ast_idx, base_e, scope, dm, diag, span
                    )
                if case .decl_ref(fsym, _) = sbk:
                    var fname = String(dm.arenas.interner.resolve_ref(fsym))
                    return _is_platform_guard_free_fn_name(
                        fname
                    ) and _is_unshadowed_or_std_sym(fsym, scope, dm, diag, span)
                return False
            if case .decl_ref(fsym, _) = ck:
                var fname = String(dm.arenas.interner.resolve_ref(fsym))
                if _is_platform_guard_free_fn_name(
                    fname
                ) and _is_unshadowed_or_std_sym(fsym, scope, dm, diag, span):
                    return True
                # General rule: a 0-arg `std` helper whose single-statement body
                # is `return <pure_platform_guard_expr>` (e.g. `_is_amd_cdna()`).
                if (
                    depth < 6
                    and scope.is_valid()
                    and Int(scope.raw) < Int(dm.arenas.scopes.count())
                ):
                    var f_hits = dm.arenas.scopes.lookup_lexical(scope, fsym)
                    if len(f_hits) == 1:
                        var fd = _unwrap_import_decl(dm, diag, f_hits[0], span)
                        if (
                            dm.arenas.decls.is_valid_id(fd)
                            and dm.arenas.decls.get_entry(fd).kind
                            == DeclKind.fn_decl
                        ):
                            if case .some(fref) = dm.decl_ast_ref.find(fd):
                                var f_fid = fref[0]
                                var f_sid = fref[1]
                                if dm.files.has_file(f_fid):
                                    var f_ai = dm.files.entries[
                                        Int(f_fid.raw)
                                    ].ast_idx
                                    if f_ai != 0xFFFF_FFFF and Int(f_ai) < len(
                                        dm.files.asts
                                    ):
                                        if case .def_decl(f_ddi) = (
                                            dm.files.asts[Int(f_ai)]
                                            .get_stmt(f_sid)
                                            .kind
                                        ):
                                            var f_dd = dm.files.asts[
                                                Int(f_ai)
                                            ].get_def_decl(f_ddi)
                                            var f_bs = dm.files.asts[
                                                Int(f_ai)
                                            ].view_stmt_ids(f_dd.body)
                                            var ret_e = ExprId.INVALID
                                            var n_non_doc = 0
                                            for bi in range(len(f_bs)):
                                                var bs_k = (
                                                    dm.files.asts[Int(f_ai)]
                                                    .get_stmt(f_bs[bi])
                                                    .kind
                                                )
                                                if case .expr_stmt(de_s) = bs_k:
                                                    if (
                                                        de_s.is_valid()
                                                        and n_non_doc == 0
                                                    ):
                                                        if case .string_lit(
                                                            _, _
                                                        ) = (
                                                            dm.files.asts[
                                                                Int(f_ai)
                                                            ]
                                                            .get_expr(de_s)
                                                            .kind
                                                        ):
                                                            continue
                                                n_non_doc += 1
                                                if case .return_stmt(re_s) = (
                                                    bs_k
                                                ):
                                                    ret_e = re_s
                                            if (
                                                n_non_doc == 1
                                                and ret_e.is_valid()
                                            ):
                                                var f_sc = (
                                                    dm.arenas.decls.get_entry(
                                                        fd
                                                    ).scope
                                                )
                                                return _is_pure_platform_guard_expr(
                                                    f_ai,
                                                    ret_e,
                                                    f_sc,
                                                    dm,
                                                    diag,
                                                    span,
                                                    depth + 1,
                                                )
                return False
            return False
        case _:
            return False


def eval_comptime_assert(
    file_id: FileId,
    ast_idx: UInt32,
    cond_expr: ExprId,
    msg_expr: ExprId,
    stmt_span: FileSpan,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    in_fn_body: Bool,
) -> ComptimeCFResult:
    """Evaluates `comptime assert` (MOCO-5221), verifying fn-body placement and injecting fact.
    """
    if not in_fn_body:
        var did = ctx._emit_diag(
            diag,
            "comptime-assert-placement",
            stmt_span,
            "comptime assert must be inside a function body",
        )
        return ComptimeCFResult.failed(did)

    if case .some(terr) = _check_type_of_container_mat(
        file_id, ast_idx, cond_expr, scope, dm, diag, ctx, cf_ctx, stmt_span
    ):
        return ComptimeCFResult.failed(terr)

    var cr = eval_comptime_ast_expr(
        file_id,
        ast_idx,
        cond_expr,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=True,
    )
    if cr.kind == EvalOutcomeKind.error_poisoned:
        var cdiag = DiagId.INVALID
        if case .error_pval(d) = cr.value:
            cdiag = d
        return ComptimeCFResult.failed(cdiag)

    var verdict = prove_bool_expr(
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        cr.value,
    )
    var cond_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, cr.value)
    if cond_pe.is_valid() and pe_contains_origin_eq(
        dm.arenas.param_exprs, cond_pe
    ):
        cf_ctx.summary.origin_eq_in_comptime_cf.append(
            dm.files.asts[Int(ast_idx)].expr_span(cond_expr)
        )

    if verdict == TriBool.no:
        if cf_ctx.exec.in_uninstantiated_generic:
            # Defer assertion failure inside uninstantiated generic bodies until concrete instantiation.
            return ComptimeCFResult.ok()
        # Platform-guard policy (M8 Wave A): when not `--strict-target-asserts`,
        # quietly prune the remainder of an uncalled function body whose `comptime assert`
        # is a pure target OS/arch/GPU platform-guard predicate (e.g. `CompilationTarget.is_linux()`).
        if (
            not cf_ctx.config.strict_target_asserts
            and len(cf_ctx.recursion.active_ct_calls) == 0
            and cond_expr.is_valid()
            and _is_pure_platform_guard_expr(
                ast_idx, cond_expr, scope, dm, diag, stmt_span
            )
        ):
            var pruned = ComptimeCFResult.ok()
            pruned.outcome = ComptimeCFOutcomeKind.diverged()
            return pruned^
        # In stdlib library modules, an uncalled helper function guarding on
        # `is_defined[...]` (e.g. `std.sys._build._build_type()`) is only meant
        # to be elaborated when called under a `comptime if is_defined[...]` guard.
        if (
            len(cf_ctx.recursion.active_ct_calls) == 0
            and scope.is_valid()
            and Int(scope.raw) < Int(dm.arenas.scopes.count())
        ):
            var sc_owner = dm.arenas.scopes.owner_decl_of(scope)
            if (
                dm.arenas.decls.is_valid_id(sc_owner)
                and dm.is_std_package_decl(sc_owner)
                and cond_expr.is_valid()
            ):
                var cu_def = dm.files.asts[Int(ast_idx)].unwrap_parens(
                    cond_expr
                )
                if cu_def.is_valid():
                    if case .call(cal_e, _) = (
                        dm.files.asts[Int(ast_idx)].get_expr(cu_def).kind
                    ):
                        var cal_u = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            cal_e
                        )
                        if cal_u.is_valid():
                            if case .subscript(sb_e, _) = (
                                dm.files.asts[Int(ast_idx)].get_expr(cal_u).kind
                            ):
                                var sb_u = dm.files.asts[
                                    Int(ast_idx)
                                ].unwrap_parens(sb_e)
                                if sb_u.is_valid():
                                    if case .decl_ref(dsym, _) = (
                                        dm.files.asts[Int(ast_idx)]
                                        .get_expr(sb_u)
                                        .kind
                                    ):
                                        if (
                                            dm.arenas.interner.resolve_ref(dsym)
                                            == "is_defined"
                                        ):
                                            var def_hits = (
                                                dm.arenas.scopes.lookup_lexical(
                                                    scope, dsym
                                                )
                                            )
                                            if len(def_hits) == 0:
                                                def_hits = (
                                                    dm.lookup_prelude_symbol(
                                                        diag, dsym
                                                    )
                                                )
                                            var is_std_isdef = False
                                            for dhi in range(len(def_hits)):
                                                var dhu = _unwrap_import_decl(
                                                    dm,
                                                    diag,
                                                    def_hits[dhi],
                                                    stmt_span,
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    dhu
                                                ) and dm.is_std_package_decl(
                                                    dhu
                                                ):
                                                    is_std_isdef = True
                                                    break
                                            if is_std_isdef:
                                                return ComptimeCFResult.ok()
        var msg = String("comptime assertion failed")
        if msg_expr.is_valid():
            if case .some(ms) = _extract_ast_string(
                dm.files.asts[Int(ast_idx)], msg_expr, dm.arenas.interner
            ):
                msg = "comptime assertion failed: " + ms
            else:
                var mr = eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    msg_expr,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=True,
                )
                if case .string_val(msym) = mr.value:
                    msg = "comptime assertion failed: " + String(
                        dm.arenas.interner.resolve_ref(msym)
                    )
        var did = ctx._emit_diag(diag, "comptime-assert-failed", stmt_span, msg)
        return ComptimeCFResult.failed(did)

    # MOCO-5221: inject proven or deferred condition into enclosing block's WhereAssumptionSet
    ctx.assumptions.push_cond_assumptions(
        cond_pe, dm.arenas.param_exprs, dm.arenas.traits, invert=False
    )
    return ComptimeCFResult.ok()


@inline(.never)
def _check_type_of_container_mat_call_ops(
    file_id: FileId,
    ast_idx: UInt32,
    eu: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int,
) -> Optional[DiagId]:
    var ek = dm.files.asts[Int(ast_idx)].get_expr(eu).kind
    match ek:
        case .magic_call(mk, args_span):
            var mk_c = mk
            var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
            var alist = List[ExprId](capacity=len(aview))
            for i in range(len(aview)):
                alist.append(aview[i].value)
            if (
                mk_c == AstMagicKind.magic_type_of
                or mk_c == AstMagicKind.magic_origin_of
            ):
                for i in range(len(alist)):
                    if case .some(merr) = _check_container_or_comp_mat[
                        _ComptimeCFDispatcher
                    ](
                        file_id,
                        ast_idx,
                        alist[i],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        in_type_of=True,
                        check_leaf_mat=False,
                    ):
                        return merr
                return None
            for i in range(len(alist)):
                if case .some(err) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    alist[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                ):
                    return err
        case .call(callee, args_span):
            var callee_c = callee
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee_c)
            var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
            var alist = List[ExprId](capacity=len(aview))
            for i in range(len(aview)):
                alist.append(aview[i].value)
            if cu.is_valid():
                if case .decl_ref(fsym, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                ):
                    if (
                        is_builtin_type_of_callee(
                            dm.arenas,
                            dm.pg,
                            dm.import_resolved_target,
                            scope,
                            fsym,
                        )
                        or fsym == StringInterner.SYM_ORIGIN_OF
                        or fsym == StringInterner.SYM_DUNDER_ORIGIN_OF
                    ):
                        for i in range(len(alist)):
                            if case .some(merr) = _check_container_or_comp_mat[
                                _ComptimeCFDispatcher
                            ](
                                file_id,
                                ast_idx,
                                alist[i],
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                span,
                                in_type_of=True,
                                check_leaf_mat=False,
                            ):
                                return merr
                        return None
            if cu.is_valid():
                if case .some(cerr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    cu,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                ):
                    return cerr
            for i in range(len(alist)):
                if case .some(aerr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    alist[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                ):
                    return aerr
        case .unary_op(_, inner):
            return _check_type_of_container_mat(
                file_id,
                ast_idx,
                inner,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
        case .binary_op(_, lhs, rhs):
            var lhs_c = lhs
            var rhs_c = rhs
            if case .some(lerr) = _check_type_of_container_mat(
                file_id,
                ast_idx,
                lhs_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            ):
                return lerr
            return _check_type_of_container_mat(
                file_id,
                ast_idx,
                rhs_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
        case .chained_cmp(ops_span, _):
            var ov = dm.files.asts[Int(ast_idx)].view_expr_ids(ops_span)
            var ops = List[ExprId](capacity=len(ov))
            for i in range(len(ov)):
                ops.append(ov[i])
            for i in range(len(ops)):
                if case .some(oerr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    ops[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                ):
                    return oerr
        case .if_else(then_e, cond_e, else_e):
            var then_c = then_e
            var cond_c = cond_e
            var else_c = else_e
            if case .some(cerr) = _check_type_of_container_mat(
                file_id,
                ast_idx,
                cond_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            ):
                return cerr
            if case .some(terr) = _check_type_of_container_mat(
                file_id,
                ast_idx,
                then_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            ):
                return terr
            return _check_type_of_container_mat(
                file_id,
                ast_idx,
                else_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
        case _:
            return None
    return None


@inline(.never)
def _check_type_of_container_mat_containers(
    file_id: FileId,
    ast_idx: UInt32,
    eu: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int,
) -> Optional[DiagId]:
    var ek = dm.files.asts[Int(ast_idx)].get_expr(eu).kind
    match ek:
        case .tuple_lit(espan) | .list_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var elems = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                elems.append(ev[i])
            for i in range(len(elems)):
                if case .some(eerr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    elems[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                ):
                    return eerr
        case .dict_lit(dspan) | .set_init_lit(dspan):
            var dv = dm.files.asts[Int(ast_idx)].view_dict_entries(dspan)
            var dentries = List[AstDictEntry](capacity=len(dv))
            for i in range(len(dv)):
                dentries.append(dv[i])
            for i in range(len(dentries)):
                if dentries[i].key.is_valid():
                    if case .some(kerr) = _check_type_of_container_mat(
                        file_id,
                        ast_idx,
                        dentries[i].key,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    ):
                        return kerr
                if dentries[i].value.is_valid():
                    if case .some(verr) = _check_type_of_container_mat(
                        file_id,
                        ast_idx,
                        dentries[i].value,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    ):
                        return verr
        case .slice_lit(s_start, s_stop, s_step):
            var s_start_c = s_start
            var s_stop_c = s_stop
            var s_step_c = s_step
            if s_start_c.is_valid():
                if case .some(serr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    s_start_c,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                ):
                    return serr
            if s_stop_c.is_valid():
                if case .some(serr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    s_stop_c,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                ):
                    return serr
            if s_step_c.is_valid():
                return _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    s_step_c,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
        case .attr_ref(base_e, _, _):
            return _check_type_of_container_mat(
                file_id,
                ast_idx,
                base_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
        case .subscript(sub_b, sub_s):
            var sub_b_c = sub_b
            var sub_s_c = sub_s
            if case .some(berr) = _check_type_of_container_mat(
                file_id,
                ast_idx,
                sub_b_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            ):
                return berr
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s_c)
            var sargs = List[ExprId](capacity=len(sview))
            for i in range(len(sview)):
                sargs.append(sview[i].value)
            for i in range(len(sargs)):
                if case .some(serr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    sargs[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                ):
                    return serr
        case .list_comp(elem_e, cspan) | .set_comp(elem_e, cspan):
            var elem_c = elem_e
            var cv = dm.files.asts[Int(ast_idx)].view_comp_clauses(cspan)
            var clauses = List[AstCompClause](capacity=len(cv))
            for i in range(len(cv)):
                clauses.append(cv[i])
            if elem_c.is_valid():
                if case .some(eerr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    elem_c,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                ):
                    return eerr
            for i in range(len(clauses)):
                if clauses[i].expr.is_valid():
                    if case .some(cerr) = _check_type_of_container_mat(
                        file_id,
                        ast_idx,
                        clauses[i].expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    ):
                        return cerr
        case .dict_comp(k_e, v_e, cspan):
            var k_c = k_e
            var v_c = v_e
            var cv = dm.files.asts[Int(ast_idx)].view_comp_clauses(cspan)
            var clauses = List[AstCompClause](capacity=len(cv))
            for i in range(len(cv)):
                clauses.append(cv[i])
            if k_c.is_valid():
                if case .some(kerr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    k_c,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                ):
                    return kerr
            if v_c.is_valid():
                if case .some(verr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    v_c,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                ):
                    return verr
            for i in range(len(clauses)):
                if clauses[i].expr.is_valid():
                    if case .some(cerr) = _check_type_of_container_mat(
                        file_id,
                        ast_idx,
                        clauses[i].expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    ):
                        return cerr
        case .tstring_lit(pspan, _):
            var pv = dm.files.asts[Int(ast_idx)].view_interp_parts(pspan)
            var parts = List[AstInterpPart](capacity=len(pv))
            for i in range(len(pv)):
                parts.append(pv[i])
            for i in range(len(parts)):
                if parts[i].is_expr and parts[i].expr.is_valid():
                    if case .some(perr) = _check_type_of_container_mat(
                        file_id,
                        ast_idx,
                        parts[i].expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    ):
                        return perr
        case _:
            pass
    return None


def _check_type_of_container_mat(
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> Optional[DiagId]:
    if depth > 16 or not expr_id.is_valid():
        return None
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return None
    var ek = dm.files.asts[Int(ast_idx)].get_expr(eu).kind
    match ek:
        case .magic_call(_, _) | .call(_, _) | .unary_op(_, _) | .binary_op(
            _, _, _
        ) | .chained_cmp(_, _) | .if_else(_, _, _):
            return _check_type_of_container_mat_call_ops(
                file_id, ast_idx, eu, scope, dm, diag, ctx, cf_ctx, span, depth
            )
        case _:
            return _check_type_of_container_mat_containers(
                file_id, ast_idx, eu, scope, dm, diag, ctx, cf_ctx, span, depth
            )


@inline(.never)
def _eval_ct_comptime_decl_params_where(
    file_id: FileId,
    ast_idx: UInt32,
    scope: ScopeId,
    cd_param_scope: ScopeId,
    cd_params: List[AstParamSpec],
    cd_wheres: List[AstConstraint],
    has_cd_scope: Bool,
    cd_tspan: FileSpan,
    interpret_runtime: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut cd_fdepth: Int,
    mut cd_saved_rt_syms: Set[UInt32],
    mut cd_saved_rt_types: Dict[UInt32, TypeId],
    mut last_val: PValue,
    mut first_err: DiagId,
    mut done: Bool,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    var cd_def_err = DiagId.INVALID
    if has_cd_scope:
        cd_fdepth = ctx.push_frame()
        cd_saved_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
        cd_saved_rt_types = cf_ctx.exec.runtime_arg_types.copy()
        for pi in range(len(cd_params)):
            var psym = cd_params[pi].name_sym
            if psym != 0 and psym != StringInterner.SYM_WILDCARD:
                cf_ctx.exec.runtime_arg_syms.discard(psym)
                _ = cf_ctx.exec.runtime_arg_types.pop(
                    psym, default=TypeId.INVALID
                )
                if cd_param_scope != scope:
                    ctx.shadow_local(psym)
                else:
                    ctx.bind_local(psym, PValue.none_val())
        for pi in range(len(cd_params)):
            var cpspan = (
                cd_params[pi]
                .span if cd_params[pi]
                .span.file.is_valid() else cd_tspan
            )
            if cd_params[pi].type_expr.is_valid():
                if case .some(terr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    cd_params[pi].type_expr,
                    cd_param_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cpspan,
                ):
                    cd_def_err = terr
                    break
                if case .some(terr) = _scan_type_ann_runtime_params[
                    _ComptimeCFDispatcher
                ](
                    file_id,
                    ast_idx,
                    cd_params[pi].type_expr,
                    cd_param_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cpspan,
                ):
                    cd_def_err = terr
                    break
                if case .some(werr) = _check_type_ann_struct_where[
                    _ComptimeCFDispatcher
                ](
                    file_id,
                    ast_idx,
                    cd_params[pi].type_expr,
                    cd_param_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cpspan,
                ):
                    cd_def_err = werr
                    break
            if cd_params[pi].default_expr.is_valid():
                if case .some(derr) = (
                    _scan_comptime_cond_for_runtime_value[
                        _ComptimeCFDispatcher
                    ](
                        file_id,
                        ast_idx,
                        cd_params[pi].default_expr,
                        cd_param_scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        cpspan,
                    )
                ):
                    cd_def_err = derr
                    break
                if case .some(terr) = _check_type_of_container_mat(
                    file_id,
                    ast_idx,
                    cd_params[pi].default_expr,
                    cd_param_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cpspan,
                ):
                    cd_def_err = terr
                    break
                if case .some(terr) = _scan_type_ann_runtime_params[
                    _ComptimeCFDispatcher
                ](
                    file_id,
                    ast_idx,
                    cd_params[pi].default_expr,
                    cd_param_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cpspan,
                ):
                    cd_def_err = terr
                    break
                if case .some(werr) = _check_type_ann_struct_where[
                    _ComptimeCFDispatcher
                ](
                    file_id,
                    ast_idx,
                    cd_params[pi].default_expr,
                    cd_param_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cpspan,
                ):
                    cd_def_err = werr
                    break
    if cd_def_err.is_valid():
        if has_cd_scope:
            cf_ctx.exec.runtime_arg_syms = cd_saved_rt_syms.copy()
            cf_ctx.exec.runtime_arg_types = cd_saved_rt_types.copy()
            ctx.pop_frame(cd_fdepth)
        if interpret_runtime:
            return ComptimeCFResult.failed(cd_def_err)
        if not first_err.is_valid():
            first_err = cd_def_err
        done = True
        early_ret = False
        return ComptimeCFResult.ok(last_val)
    var where_err = DiagId.INVALID
    for wi in range(len(cd_wheres)):
        var ac = cd_wheres[wi]
        if ac.condition.is_valid():
            if case .some(werr) = (
                _scan_comptime_cond_for_runtime_value[_ComptimeCFDispatcher](
                    file_id,
                    ast_idx,
                    ac.condition,
                    cd_param_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    ac.span,
                )
            ):
                where_err = werr
                break
    if where_err.is_valid():
        if has_cd_scope:
            cf_ctx.exec.runtime_arg_syms = cd_saved_rt_syms.copy()
            cf_ctx.exec.runtime_arg_types = cd_saved_rt_types.copy()
            ctx.pop_frame(cd_fdepth)
        if interpret_runtime:
            return ComptimeCFResult.failed(where_err)
        if not first_err.is_valid():
            first_err = where_err
        done = True
        early_ret = False
        return ComptimeCFResult.ok(last_val)
    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_comptime_decl_named(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    cd_idx: UInt32,
    d: DeclId,
    scope: ScopeId,
    cd_param_scope: ScopeId,
    cd_params: List[AstParamSpec],
    cd_tspan: FileSpan,
    has_cd_scope: Bool,
    added_active_ct: Bool,
    cd_fdepth: Int,
    cd_saved_rt_syms: Set[UInt32],
    cd_saved_rt_types: Dict[UInt32, TypeId],
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut prev_imm: List[UInt32],
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
    var ev = eval_comptime_ast_expr(
        file_id,
        ast_idx,
        cd.init_expr,
        cd_param_scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=True,
    ) if cd.init_expr.is_valid() else EvalResult.ok(PValue.none_val())
    if added_active_ct:
        cf_ctx.recursion.active_ct_decls.discard(d)
    if has_cd_scope:
        cf_ctx.exec.runtime_arg_syms = cd_saved_rt_syms.copy()
        cf_ctx.exec.runtime_arg_types = cd_saved_rt_types.copy()
        ctx.pop_frame(cd_fdepth)
    if ev.kind == EvalOutcomeKind.error_poisoned:
        var ed = _eval_diag_id(ev)
        if interpret_runtime:
            return ComptimeCFResult.failed(ed)
        if not first_err.is_valid():
            first_err = ed
        early_ret = False
        return ComptimeCFResult.ok(last_val)
    var bind_val = ev.value
    if cd.type_ann.is_valid() and len(cd_params) == 0:
        bind_val = _coerce_comptime_decl_init_pvalue[_ComptimeCFDispatcher](
            bind_val,
            cd.type_ann,
            file_id,
            ast_idx,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            cd_tspan,
        )
    if len(cd_params) > 0 and d.is_valid():
        bind_val = PValue.generator_val(d, SliceSpan.EMPTY)
    ctx.bind_local(cd.name_sym, bind_val)
    cf_ctx.exec.runtime_arg_syms.discard(cd.name_sym)
    _ = cf_ctx.exec.runtime_arg_types.pop(cd.name_sym, default=TypeId.INVALID)
    cf_ctx.exec.variadic_pack_syms.discard(cd.name_sym)
    if d.is_valid():
        ctx.bind_decl(d, bind_val)
        cf_ctx.exec.encountered_alias_decls.add(d)
    _mark_stmt_alias_decls_encountered(
        dm, cf_ctx, scope, [cd.name_sym], file_id, sid
    )
    if loop_iter_idx:
        cf_ctx.exec.loop_unroll_records.append(
            LoopUnrollCaptureBinding(
                loop_iter_idx.value(),
                d,
                cd.name_sym,
                bind_val,
                Dict[ExprId, List[Tuple[DeclId, PValue]]](),
            )
        )
    if cd.name_sym not in cf_ctx.exec.immutable_bindings:
        cf_ctx.exec.immutable_bindings.add(cd.name_sym)
        prev_imm.append(cd.name_sym)
    last_val = bind_val
    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_comptime_decl_destr(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    cd_idx: UInt32,
    scope: ScopeId,
    cd_param_scope: ScopeId,
    cd_tspan: FileSpan,
    has_cd_scope: Bool,
    cd_fdepth: Int,
    cd_saved_rt_syms: Set[UInt32],
    cd_saved_rt_types: Dict[UInt32, TypeId],
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut prev_imm: List[UInt32],
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
    var target_leaves = List[Tuple[UInt32, FileSpan]]()
    _collect_ast_target_syms(
        dm.files.asts[Int(ast_idx)],
        cd.target_expr,
        target_leaves,
    )
    var seen_target_syms = Set[UInt32]()
    var destr_redef_err = DiagId.INVALID
    for li in range(len(target_leaves)):
        var lsym = target_leaves[li][0]
        var lspan = target_leaves[li][1]
        if lsym == 0 or lsym == StringInterner.SYM_WILDCARD:
            continue
        if lsym in seen_target_syms:
            var lname = String(dm.arenas.interner.resolve_ref(lsym))
            destr_redef_err = ctx._emit_diag(
                diag,
                "invalid-redefinition",
                lspan if lspan.file.is_valid() else cd_tspan,
                "invalid redefinition of '" + lname + "'",
            )
            break
        seen_target_syms.add(lsym)
        var lhits = dm.arenas.scopes.lookup_local(scope, lsym)
        for lhi in range(len(lhits)):
            var cand = lhits[lhi]
            if (
                dm.arenas.decls.is_valid_id(cand)
                and dm.arenas.decls.get_entry(cand).kind == DeclKind.alias_decl
                and (
                    cand in cf_ctx.exec.encountered_alias_decls
                    or cand in cf_ctx.recursion.active_ct_decls
                )
            ):
                var same_stmt = False
                if case .some(aref) = dm.decl_ast_ref.find(cand):
                    if aref[0] == file_id and aref[1] == sid:
                        same_stmt = True
                if not same_stmt:
                    var lname = String(dm.arenas.interner.resolve_ref(lsym))
                    destr_redef_err = ctx._emit_diag(
                        diag,
                        "invalid-redefinition",
                        (lspan if lspan.file.is_valid() else cd_tspan),
                        "invalid redefinition of '" + lname + "'",
                    )
                    break
        if destr_redef_err.is_valid():
            break
    if destr_redef_err.is_valid():
        if has_cd_scope:
            cf_ctx.exec.runtime_arg_syms = cd_saved_rt_syms.copy()
            cf_ctx.exec.runtime_arg_types = cd_saved_rt_types.copy()
            ctx.pop_frame(cd_fdepth)
        if interpret_runtime:
            return ComptimeCFResult.failed(destr_redef_err)
        if not first_err.is_valid():
            first_err = destr_redef_err
        early_ret = False
        return ComptimeCFResult.ok(last_val)
    var ev = eval_comptime_ast_expr(
        file_id,
        ast_idx,
        cd.init_expr,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=True,
    )
    if has_cd_scope:
        cf_ctx.exec.runtime_arg_syms = cd_saved_rt_syms.copy()
        cf_ctx.exec.runtime_arg_types = cd_saved_rt_types.copy()
        ctx.pop_frame(cd_fdepth)
    if ev.kind == EvalOutcomeKind.error_poisoned:
        var ed = _eval_diag_id(ev)
        if interpret_runtime:
            return ComptimeCFResult.failed(ed)
        if not first_err.is_valid():
            first_err = ed
        early_ret = False
        return ComptimeCFResult.ok(last_val)
    var unpacked = List[Tuple[UInt32, FileSpan, PValue]]()
    var uerr = _unpack_ast_target_pvalue(
        ast_idx,
        cd.target_expr,
        ev.value,
        cd.span,
        dm,
        diag,
        ctx,
        cf_ctx,
        unpacked,
        emit_div_zero_error=True,
    )
    if uerr:
        var ed = uerr.value()
        if interpret_runtime:
            return ComptimeCFResult.failed(ed)
        if not first_err.is_valid():
            first_err = ed
        early_ret = False
        return ComptimeCFResult.ok(last_val)
    for ui in range(len(unpacked)):
        var usym = unpacked[ui][0]
        var uval = unpacked[ui][2]
        ctx.bind_local(usym, uval)
        cf_ctx.exec.runtime_arg_syms.discard(usym)
        _ = cf_ctx.exec.runtime_arg_types.pop(usym, default=TypeId.INVALID)
        cf_ctx.exec.variadic_pack_syms.discard(usym)
        var hits = dm.arenas.scopes.lookup_local(scope, usym)
        var ud = DeclId.INVALID
        for uhi in range(len(hits)):
            var cand = hits[uhi]
            if (
                dm.arenas.decls.is_valid_id(cand)
                and dm.arenas.decls.get_entry(cand).kind == DeclKind.alias_decl
            ):
                if case .some(aref) = dm.decl_ast_ref.find(cand):
                    if aref[0] == file_id and aref[1] == sid:
                        ud = cand
                        break
        if not ud.is_valid() and len(hits) > 0:
            ud = hits[0]
        if ud.is_valid():
            ctx.bind_decl(ud, uval)
            cf_ctx.exec.encountered_alias_decls.add(ud)
        _mark_stmt_alias_decls_encountered(
            dm, cf_ctx, scope, [usym], file_id, sid
        )
        if loop_iter_idx:
            cf_ctx.exec.loop_unroll_records.append(
                LoopUnrollCaptureBinding(
                    loop_iter_idx.value(),
                    ud,
                    usym,
                    uval,
                    Dict[ExprId, List[Tuple[DeclId, PValue]]](),
                )
            )
        if usym not in cf_ctx.exec.immutable_bindings:
            cf_ctx.exec.immutable_bindings.add(usym)
            prev_imm.append(usym)
    last_val = ev.value
    _ = prev_imm

    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_comptime_decl(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    cd_idx: UInt32,
    scope: ScopeId,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
    var prev_imm = List[UInt32]()
    var cd_params = List[AstParamSpec]()
    var cpv = dm.files.asts[Int(ast_idx)].view_params(cd.params)
    for pi in range(len(cpv)):
        cd_params.append(cpv[pi])
    var cd_wheres = List[AstConstraint]()
    var cwv = dm.files.asts[Int(ast_idx)].view_constraints(cd.where_clauses)
    for wi in range(len(cwv)):
        cd_wheres.append(cwv[wi])
    var cd_tspan = cd.span if cd.span.file.is_valid() else snode.span
    var d = DeclId.INVALID
    var added_active_ct = False
    if cd.name_sym != 0:
        var hits = dm.arenas.scopes.lookup_local(scope, cd.name_sym)
        for hi in range(len(hits)):
            var cand = hits[hi]
            if (
                dm.arenas.decls.is_valid_id(cand)
                and dm.arenas.decls.get_entry(cand).kind == DeclKind.alias_decl
            ):
                if case .some(aref) = dm.decl_ast_ref.find(cand):
                    if aref[0] == file_id and aref[1] == sid:
                        d = cand
                        break
        if not d.is_valid() and len(hits) > 0:
            d = hits[0]
        if d.is_valid() and dm.arenas.decls.get_entry(d).is_erroneous:
            var pd = dm.arenas.decls.get_entry(d).primary_diag
            if interpret_runtime:
                return ComptimeCFResult.failed(pd)
            if not first_err.is_valid():
                first_err = pd
            early_ret = False
            return ComptimeCFResult.ok(last_val)
    var has_cd_scope = (len(cd_params) > 0) or (len(cd_wheres) > 0)
    var cd_param_scope = scope
    if has_cd_scope and d.is_valid():
        try:
            _ = dm.resolve_decl_signature(diag, d, cd_tspan)
        except err:
            var sdid = ctx._emit_diag(
                diag,
                "decl-materialization-error",
                cd_tspan,
                String(err),
            )
            if interpret_runtime:
                return ComptimeCFResult.failed(sdid)
            if not first_err.is_valid():
                first_err = sdid
            early_ret = False
            return ComptimeCFResult.ok(last_val)
        if dm.arenas.decls.has_signature(d):
            var ms = dm.arenas.decls.get_signature(d).members_scope
            if ms.is_valid():
                cd_param_scope = ms
    var cd_fdepth = 0
    var cd_saved_rt_syms = Set[UInt32]()
    var cd_saved_rt_types = Dict[UInt32, TypeId]()
    var pw_done = False
    var pw_r = _eval_ct_comptime_decl_params_where(
        file_id,
        ast_idx,
        scope,
        cd_param_scope,
        cd_params,
        cd_wheres,
        has_cd_scope,
        cd_tspan,
        interpret_runtime,
        dm,
        diag,
        ctx,
        cf_ctx,
        cd_fdepth,
        cd_saved_rt_syms,
        cd_saved_rt_types,
        last_val,
        first_err,
        pw_done,
        early_ret,
    )
    if early_ret or pw_done:
        return pw_r^
    early_ret = True
    if cd.name_sym != 0:
        var hits = dm.arenas.scopes.lookup_local(scope, cd.name_sym)
        var is_same_scope_redef = False
        for hi in range(len(hits)):
            var cand = hits[hi]
            if (
                cand != d
                and dm.arenas.decls.is_valid_id(cand)
                and dm.arenas.decls.get_entry(cand).kind == DeclKind.alias_decl
                and (
                    cand in cf_ctx.exec.encountered_alias_decls
                    or cand in cf_ctx.recursion.active_ct_decls
                )
            ):
                is_same_scope_redef = True
                break
        if is_same_scope_redef:
            var vname = String(dm.arenas.interner.resolve_ref(cd.name_sym))
            var rdid = ctx._emit_diag(
                diag,
                "invalid-redefinition",
                cd_tspan,
                "invalid redefinition of '" + vname + "'",
            )
            if has_cd_scope:
                cf_ctx.exec.runtime_arg_syms = cd_saved_rt_syms.copy()
                cf_ctx.exec.runtime_arg_types = cd_saved_rt_types.copy()
                ctx.pop_frame(cd_fdepth)
            if interpret_runtime:
                return ComptimeCFResult.failed(rdid)
            if not first_err.is_valid():
                first_err = rdid
            early_ret = False
            return ComptimeCFResult.ok(last_val)
        if d.is_valid() and d not in cf_ctx.recursion.active_ct_decls:
            var shadowed_by_cd_param = False
            for pi in range(len(cd_params)):
                if cd_params[pi].name_sym == cd.name_sym:
                    shadowed_by_cd_param = True
                    break
            if not shadowed_by_cd_param:
                cf_ctx.recursion.active_ct_decls.add(d)
                added_active_ct = True
    if cd.type_ann.is_valid():
        if case .some(terr) = _check_type_of_container_mat(
            file_id,
            ast_idx,
            cd.type_ann,
            cd_param_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            cd_tspan,
        ):
            if added_active_ct:
                cf_ctx.recursion.active_ct_decls.discard(d)
            if has_cd_scope:
                cf_ctx.exec.runtime_arg_syms = cd_saved_rt_syms.copy()
                cf_ctx.exec.runtime_arg_types = cd_saved_rt_types.copy()
                ctx.pop_frame(cd_fdepth)
            if interpret_runtime:
                return ComptimeCFResult.failed(terr)
            if not first_err.is_valid():
                first_err = terr
            early_ret = False
            return ComptimeCFResult.ok(last_val)
        if case .some(terr) = _scan_type_ann_runtime_params[
            _ComptimeCFDispatcher
        ](
            file_id,
            ast_idx,
            cd.type_ann,
            cd_param_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            cd_tspan,
        ):
            if added_active_ct:
                cf_ctx.recursion.active_ct_decls.discard(d)
            if has_cd_scope:
                cf_ctx.exec.runtime_arg_syms = cd_saved_rt_syms.copy()
                cf_ctx.exec.runtime_arg_types = cd_saved_rt_types.copy()
                ctx.pop_frame(cd_fdepth)
            if interpret_runtime:
                return ComptimeCFResult.failed(terr)
            if not first_err.is_valid():
                first_err = terr
            early_ret = False
            return ComptimeCFResult.ok(last_val)
        if case .some(werr) = _check_type_ann_struct_where[
            _ComptimeCFDispatcher
        ](
            file_id,
            ast_idx,
            cd.type_ann,
            cd_param_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            cd_tspan,
        ):
            if added_active_ct:
                cf_ctx.recursion.active_ct_decls.discard(d)
            if has_cd_scope:
                cf_ctx.exec.runtime_arg_syms = cd_saved_rt_syms.copy()
                cf_ctx.exec.runtime_arg_types = cd_saved_rt_types.copy()
                ctx.pop_frame(cd_fdepth)
            if interpret_runtime:
                return ComptimeCFResult.failed(werr)
            if not first_err.is_valid():
                first_err = werr
            early_ret = False
            return ComptimeCFResult.ok(last_val)
    if cd.init_expr.is_valid():
        if case .some(terr) = _check_type_of_container_mat(
            file_id,
            ast_idx,
            cd.init_expr,
            cd_param_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            cd_tspan,
        ):
            if added_active_ct:
                cf_ctx.recursion.active_ct_decls.discard(d)
            if has_cd_scope:
                cf_ctx.exec.runtime_arg_syms = cd_saved_rt_syms.copy()
                cf_ctx.exec.runtime_arg_types = cd_saved_rt_types.copy()
                ctx.pop_frame(cd_fdepth)
            if interpret_runtime:
                return ComptimeCFResult.failed(terr)
            if not first_err.is_valid():
                first_err = terr
            early_ret = False
            return ComptimeCFResult.ok(last_val)
    if cd.name_sym != 0:
        return _eval_ct_comptime_decl_named(
            file_id,
            ast_idx,
            sid,
            cd_idx,
            d,
            scope,
            cd_param_scope,
            cd_params,
            cd_tspan,
            has_cd_scope,
            added_active_ct,
            cd_fdepth,
            cd_saved_rt_syms,
            cd_saved_rt_types,
            interpret_runtime,
            loop_iter_idx,
            dm,
            diag,
            ctx,
            cf_ctx,
            prev_imm,
            last_val,
            first_err,
            early_ret,
        )
    return _eval_ct_comptime_decl_destr(
        file_id,
        ast_idx,
        sid,
        cd_idx,
        scope,
        cd_param_scope,
        cd_tspan,
        has_cd_scope,
        cd_fdepth,
        cd_saved_rt_syms,
        cd_saved_rt_types,
        interpret_runtime,
        loop_iter_idx,
        dm,
        diag,
        ctx,
        cf_ctx,
        prev_imm,
        last_val,
        first_err,
        early_ret,
    )


@inline(.never)
def _eval_ct_if_stmt(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    arms_span: SliceSpan,
    else_span: SliceSpan,
    is_ct: Bool,
    scope: ScopeId,
    in_fn_body: Bool,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    if is_ct or interpret_runtime:
        var arm_scopes = (
            dm.stmt_scope_map.find((file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var ir = eval_comptime_if(
            file_id,
            ast_idx,
            sid,
            arms_span,
            else_span,
            scope,
            arm_scopes,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            promote_to_parent=False,
            interpret_runtime=interpret_runtime,
            require_comptime=(is_ct or interpret_runtime),
        )
        match ir.outcome:
            case (
                .error_poisoned(_)
                | .returned(_)
                | .broke()
                | .continued()
                | .diverged()
            ):
                return ir^
            case _:
                last_val = ir.last_value
    elif not interpret_runtime:
        var arm_scopes = (
            dm.stmt_scope_map.find((file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var aview = dm.files.asts[Int(ast_idx)].view_if_arms(arms_span)
        var arms = List[AstIfArm](capacity=len(aview))
        for ai in range(len(aview)):
            arms.append(aview[ai])
        for ai in range(len(arms)):
            var cview = dm.files.asts[Int(ast_idx)].view_cond_clauses(
                arms[ai].clauses
            )
            var cls = List[AstCondClause](capacity=len(cview))
            for ci in range(len(cview)):
                cls.append(cview[ci])
            var arm_shadow = List[UInt32]()
            var hdr_fdepth = ctx.push_frame()
            var hdr_saved_rt = cf_ctx.exec.runtime_arg_syms.copy()
            var hdr_saved_types = cf_ctx.exec.runtime_arg_types.copy()
            var hdr_saved_enc = cf_ctx.exec.encountered_var_decls.copy()
            var hdr_saved_enc_alias = cf_ctx.exec.encountered_alias_decls.copy()
            var hdr_saved_imm = cf_ctx.exec.immutable_bindings.copy()
            var hdr_err = DiagId.INVALID
            for ci in range(len(cls)):
                if cls[ci].expr.is_valid():
                    var sd = _scan_expr_for_comptime_and_mut[
                        _ComptimeCFDispatcher
                    ](
                        file_id,
                        ast_idx,
                        cls[ci].expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        loop_iter_idx,
                    )
                    if sd:
                        hdr_err = sd.value()
                        break
                    if case .some(merr) = (
                        _check_container_or_comp_mat[_ComptimeCFDispatcher](
                            file_id,
                            ast_idx,
                            cls[ci].expr,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            snode.span,
                            check_leaf_mat=_cond_clause_requires_leaf_mat(
                                dm.files.asts[Int(ast_idx)], cls[ci]
                            ),
                        )
                    ):
                        hdr_err = merr
                        break
                if cls[ci].is_pattern and cls[ci].pattern.is_valid():
                    var cl_syms = List[UInt32]()
                    _collect_pattern_bound_syms(
                        dm.files.asts[Int(ast_idx)],
                        cls[ci].pattern,
                        cl_syms,
                    )
                    for pi in range(len(cl_syms)):
                        var psym = cl_syms[pi]
                        if psym != 0 and psym != StringInterner.SYM_WILDCARD:
                            arm_shadow.append(psym)
                            cf_ctx.exec.runtime_arg_syms.add(psym)
                            _ = cf_ctx.exec.runtime_arg_types.pop(
                                psym, default=TypeId.INVALID
                            )
                            _ = cf_ctx.exec.immutable_bindings.discard(psym)
                            ctx.shadow_local(psym)
            cf_ctx.exec.immutable_bindings = hdr_saved_imm^
            cf_ctx.exec.encountered_alias_decls = hdr_saved_enc_alias^
            cf_ctx.exec.encountered_var_decls = hdr_saved_enc^
            cf_ctx.exec.runtime_arg_syms = hdr_saved_rt^
            cf_ctx.exec.runtime_arg_types = hdr_saved_types^
            ctx.pop_frame(hdr_fdepth)
            if hdr_err.is_valid():
                return ComptimeCFResult.failed(hdr_err)
            var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(arms[ai].body)
            var bs = List[StmtId](capacity=len(bview))
            for bi in range(len(bview)):
                bs.append(bview[bi])
            var ascp = arm_scopes[ai] if ai < len(arm_scopes) else scope
            var rr = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                file_id,
                ast_idx,
                bs,
                ascp,
                dm,
                diag,
                ctx,
                cf_ctx,
                in_fn_body=in_fn_body,
                loop_iter_idx=loop_iter_idx,
                shadow_syms=arm_shadow,
            )
            if case .error_poisoned(_) = rr.outcome:
                return rr^
        var eview = dm.files.asts[Int(ast_idx)].view_stmt_ids(else_span)
        if len(eview) > 0:
            var es = List[StmtId](capacity=len(eview))
            for ei in range(len(eview)):
                es.append(eview[ei])
            var escp = (
                arm_scopes[len(arms)] if len(arms) < len(arm_scopes) else scope
            )
            var er = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                file_id,
                ast_idx,
                es,
                escp,
                dm,
                diag,
                ctx,
                cf_ctx,
                in_fn_body=in_fn_body,
                loop_iter_idx=loop_iter_idx,
            )
            if case .error_poisoned(_) = er.outcome:
                return er^

    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_match_stmt(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    subj: ExprId,
    cases_span: SliceSpan,
    is_ct: Bool,
    scope: ScopeId,
    in_fn_body: Bool,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    if is_ct or interpret_runtime:
        var case_scopes = (
            dm.stmt_scope_map.find((file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var mr = eval_comptime_match(
            file_id,
            ast_idx,
            sid,
            subj,
            cases_span,
            scope,
            case_scopes,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            promote_to_parent=False,
            interpret_runtime=interpret_runtime,
            require_comptime=(is_ct or interpret_runtime),
        )
        match mr.outcome:
            case (
                .error_poisoned(_)
                | .returned(_)
                | .broke()
                | .continued()
                | .diverged()
            ):
                return mr^
            case _:
                last_val = mr.last_value
    elif not interpret_runtime:
        var sd = _scan_expr_for_comptime_and_mut[_ComptimeCFDispatcher](
            file_id,
            ast_idx,
            subj,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            loop_iter_idx,
        )
        if sd:
            return ComptimeCFResult.failed(sd.value())
        var mcview = dm.files.asts[Int(ast_idx)].view_match_cases(cases_span)
        var cases = List[AstMatchCase](capacity=len(mcview))
        for ci in range(len(mcview)):
            cases.append(mcview[ci])
        var match_needs_mat = False
        for ci in range(len(cases)):
            if not cases[
                ci
            ].pattern.is_valid() or _pattern_requires_materialization(
                dm.files.asts[Int(ast_idx)], cases[ci].pattern
            ):
                match_needs_mat = True
                break
        if case .some(merr) = _check_container_or_comp_mat[
            _ComptimeCFDispatcher
        ](
            file_id,
            ast_idx,
            subj,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            snode.span,
            check_leaf_mat=match_needs_mat,
        ):
            return ComptimeCFResult.failed(merr)
        var case_scopes = (
            dm.stmt_scope_map.find((file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        for ci in range(len(cases)):
            var cscp = case_scopes[ci] if ci < len(case_scopes) else scope
            var case_shadow = List[UInt32]()
            if cases[ci].pattern.is_valid():
                _collect_pattern_bound_syms(
                    dm.files.asts[Int(ast_idx)],
                    cases[ci].pattern,
                    case_shadow,
                )
            if cases[ci].guard_expr.is_valid():
                var g_fdepth = ctx.push_frame()
                var g_saved_rt = cf_ctx.exec.runtime_arg_syms.copy()
                var g_saved_types = cf_ctx.exec.runtime_arg_types.copy()
                var g_saved_enc = cf_ctx.exec.encountered_var_decls.copy()
                var g_saved_enc_alias = (
                    cf_ctx.exec.encountered_alias_decls.copy()
                )
                var g_saved_imm = cf_ctx.exec.immutable_bindings.copy()
                for gi in range(len(case_shadow)):
                    var gsym = case_shadow[gi]
                    if gsym != 0 and gsym != StringInterner.SYM_WILDCARD:
                        cf_ctx.exec.runtime_arg_syms.add(gsym)
                        _ = cf_ctx.exec.runtime_arg_types.pop(
                            gsym, default=TypeId.INVALID
                        )
                        _ = cf_ctx.exec.immutable_bindings.discard(gsym)
                        ctx.shadow_local(gsym)
                var gd = _scan_expr_for_comptime_and_mut[_ComptimeCFDispatcher](
                    file_id,
                    ast_idx,
                    cases[ci].guard_expr,
                    cscp,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                )
                var gmerr: Optional[DiagId] = None
                if not gd:
                    gmerr = _check_container_or_comp_mat[_ComptimeCFDispatcher](
                        file_id,
                        ast_idx,
                        cases[ci].guard_expr,
                        cscp,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        snode.span,
                        check_leaf_mat=True,
                    )
                cf_ctx.exec.immutable_bindings = g_saved_imm^
                cf_ctx.exec.encountered_alias_decls = g_saved_enc_alias^
                cf_ctx.exec.encountered_var_decls = g_saved_enc^
                cf_ctx.exec.runtime_arg_syms = g_saved_rt^
                cf_ctx.exec.runtime_arg_types = g_saved_types^
                ctx.pop_frame(g_fdepth)
                if gd:
                    return ComptimeCFResult.failed(gd.value())
                if gmerr:
                    return ComptimeCFResult.failed(gmerr.value())
            var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(
                cases[ci].body
            )
            var bs = List[StmtId](capacity=len(bview))
            for bi in range(len(bview)):
                bs.append(bview[bi])
            var cr = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                file_id,
                ast_idx,
                bs,
                cscp,
                dm,
                diag,
                ctx,
                cf_ctx,
                in_fn_body=in_fn_body,
                loop_iter_idx=loop_iter_idx,
                shadow_syms=case_shadow,
            )
            if case .error_poisoned(_) = cr.outcome:
                return cr^

    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_guard_stmt(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    clauses_span: SliceSpan,
    else_span: SliceSpan,
    is_ct: Bool,
    scope: ScopeId,
    in_fn_body: Bool,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    var g_scopes = (
        dm.stmt_scope_map.find((file_id, sid)).or_else(List[ScopeId]()).copy()
    )
    if is_ct:
        var escp = g_scopes[0] if len(g_scopes) > 0 else scope
        var gr = eval_comptime_guard(
            file_id,
            ast_idx,
            sid,
            clauses_span,
            else_span,
            scope,
            escp,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            interpret_runtime=interpret_runtime,
        )
        match gr.outcome:
            case (
                .error_poisoned(_)
                | .returned(_)
                | .broke()
                | .continued()
                | .diverged()
            ):
                return gr^
            case _:
                pass
    elif not interpret_runtime:
        var cview = dm.files.asts[Int(ast_idx)].view_cond_clauses(clauses_span)
        var cls = List[AstCondClause](capacity=len(cview))
        for ci in range(len(cview)):
            cls.append(cview[ci])
        var g_pat_syms = List[UInt32]()
        var else_shadow_syms = List[UInt32]()
        var gfdepth = ctx.push_frame()
        var g_saved_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
        var g_saved_rt_types = cf_ctx.exec.runtime_arg_types.copy()
        var g_saved_enc = cf_ctx.exec.encountered_var_decls.copy()
        var g_saved_enc_alias = cf_ctx.exec.encountered_alias_decls.copy()
        var g_saved_imm = cf_ctx.exec.immutable_bindings.copy()
        var g_err: Optional[DiagId] = None
        for ci in range(len(cls)):
            if cls[ci].expr.is_valid():
                var sd = _scan_expr_for_comptime_and_mut[_ComptimeCFDispatcher](
                    file_id,
                    ast_idx,
                    cls[ci].expr,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                )
                if sd:
                    g_err = sd
                    break
                var merr = _check_container_or_comp_mat[_ComptimeCFDispatcher](
                    file_id,
                    ast_idx,
                    cls[ci].expr,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    snode.span,
                    check_leaf_mat=_cond_clause_requires_leaf_mat(
                        dm.files.asts[Int(ast_idx)], cls[ci]
                    ),
                )
                if merr:
                    g_err = merr
                    break
            if cls[ci].is_pattern and cls[ci].pattern.is_valid():
                var cl_syms = List[UInt32]()
                _collect_pattern_bound_syms(
                    dm.files.asts[Int(ast_idx)],
                    cls[ci].pattern,
                    cl_syms,
                )
                for pi in range(len(cl_syms)):
                    g_pat_syms.append(cl_syms[pi])
                    if ci < len(cls) - 1:
                        else_shadow_syms.append(cl_syms[pi])
                    if (
                        cl_syms[pi] != 0
                        and cl_syms[pi] != StringInterner.SYM_WILDCARD
                    ):
                        _ = cf_ctx.exec.immutable_bindings.discard(cl_syms[pi])
                _shadow_runtime_syms_in_frame(cl_syms, ctx, cf_ctx)
        cf_ctx.exec.immutable_bindings = g_saved_imm^
        cf_ctx.exec.encountered_alias_decls = g_saved_enc_alias^
        cf_ctx.exec.encountered_var_decls = g_saved_enc^
        cf_ctx.exec.runtime_arg_syms = g_saved_rt_syms^
        cf_ctx.exec.runtime_arg_types = g_saved_rt_types^
        ctx.pop_frame(gfdepth)
        if g_err:
            return ComptimeCFResult.failed(g_err.value())
        var escp = g_scopes[0] if len(g_scopes) > 0 else scope
        var eview = dm.files.asts[Int(ast_idx)].view_stmt_ids(else_span)
        if len(eview) > 0:
            var es = List[StmtId](capacity=len(eview))
            for ei in range(len(eview)):
                es.append(eview[ei])
            var er = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                file_id,
                ast_idx,
                es,
                escp,
                dm,
                diag,
                ctx,
                cf_ctx,
                in_fn_body=in_fn_body,
                loop_iter_idx=loop_iter_idx,
                shadow_syms=else_shadow_syms,
            )
            if case .error_poisoned(_) = er.outcome:
                return er^
        for gi in range(len(g_pat_syms)):
            if (
                g_pat_syms[gi] != 0
                and g_pat_syms[gi] != StringInterner.SYM_WILDCARD
            ):
                _ = cf_ctx.exec.immutable_bindings.discard(g_pat_syms[gi])
        _shadow_runtime_syms_in_frame(g_pat_syms, ctx, cf_ctx)
        _mark_stmt_var_decls_encountered(
            dm, cf_ctx, scope, g_pat_syms, file_id, sid
        )

    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_for_stmt(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    tgt: ExprId,
    it_e: ExprId,
    bspan: SliceSpan,
    espan: SliceSpan,
    is_ct: Bool,
    scope: ScopeId,
    in_fn_body: Bool,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    if is_ct or interpret_runtime:
        var f_scopes = (
            dm.stmt_scope_map.find((file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var lscp = f_scopes[0] if len(f_scopes) > 0 else scope
        var escp = f_scopes[1] if len(f_scopes) > 1 else scope
        var fr = eval_comptime_for(
            file_id,
            ast_idx,
            sid,
            tgt,
            it_e,
            bspan,
            espan,
            scope,
            lscp,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            interpret_runtime=interpret_runtime,
            else_scope=escp,
        )
        match fr.outcome:
            case (.error_poisoned(_) | .returned(_) | .diverged()):
                return fr^
            case _:
                pass
    elif not interpret_runtime:
        var sd = _scan_expr_for_comptime_and_mut[_ComptimeCFDispatcher](
            file_id,
            ast_idx,
            it_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            loop_iter_idx,
        )
        if sd:
            return ComptimeCFResult.failed(sd.value())
        if case .some(merr) = _check_container_or_comp_mat[
            _ComptimeCFDispatcher
        ](
            file_id,
            ast_idx,
            it_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            snode.span,
        ):
            return ComptimeCFResult.failed(merr)
        var f_scopes = (
            dm.stmt_scope_map.find((file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var lscp = f_scopes[0] if len(f_scopes) > 0 else scope
        var for_leaves = List[Tuple[UInt32, FileSpan]]()
        _collect_ast_target_syms(dm.files.asts[Int(ast_idx)], tgt, for_leaves)
        var for_shadow = List[UInt32](capacity=len(for_leaves))
        for fi in range(len(for_leaves)):
            var fsym = for_leaves[fi][0]
            if fsym != 0 and fsym != StringInterner.SYM_WILDCARD:
                for_shadow.append(fsym)
        var loop_elem_tid = TypeId.INVALID
        if len(for_shadow) >= 1:
            var it_tid = _infer_safe_var_init_type[_ComptimeCFDispatcher](
                file_id,
                ast_idx,
                it_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                snode.span,
            )
            if it_tid.is_valid():
                var it_ct = dm.arenas.types.resolve_canonical(it_tid)
                var is_seq_container = False
                if it_ct.is_valid() and Int(it_ct.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(it_sd_raw, _) = (
                        dm.arenas.types.get(it_ct).kind
                    ):
                        var it_sd = _unwrap_import_decl(
                            dm, diag, it_sd_raw, snode.span
                        )
                        var it_k = dm.arenas.std_symbols.kind_of_decl(it_sd)
                        if (
                            it_k == StdSymbolKind.list
                            or it_k == StdSymbolKind.array
                            or StdSymbols.is_span_kind(it_k)
                        ):
                            is_seq_container = True
                if is_seq_container:
                    if case .some(etid) = (
                        _extract_container_elem_type(
                            it_tid,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            snode.span,
                        )
                    ):
                        if _is_safe_std_container_or_tuple_type(
                            etid, dm, diag, snode.span
                        ):
                            loop_elem_tid = etid
        var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(bspan)
        var bs = List[StmtId](capacity=len(bview))
        for bi in range(len(bview)):
            bs.append(bview[bi])
        var fdepth = ctx.push_frame()
        var saved_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
        var saved_rt_types = cf_ctx.exec.runtime_arg_types.copy()
        var saved_enc = cf_ctx.exec.encountered_var_decls.copy()
        var saved_enc_alias = cf_ctx.exec.encountered_alias_decls.copy()
        var saved_imm = cf_ctx.exec.immutable_bindings.copy()
        _shadow_runtime_syms_in_frame(for_shadow, ctx, cf_ctx)
        for fsi in range(len(for_shadow)):
            _ = cf_ctx.exec.immutable_bindings.discard(for_shadow[fsi])
        if loop_elem_tid.is_valid():
            _bind_safe_tuple_pattern_types(
                ast_idx,
                tgt,
                loop_elem_tid,
                dm,
                diag,
                ctx,
                cf_ctx,
                snode.span,
            )
        var br = eval_comptime_block(
            file_id,
            ast_idx,
            bs,
            lscp,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            interpret_runtime=False,
            loop_iter_idx=loop_iter_idx,
        )
        cf_ctx.exec.immutable_bindings = saved_imm^
        cf_ctx.exec.encountered_alias_decls = saved_enc_alias^
        cf_ctx.exec.encountered_var_decls = saved_enc^
        cf_ctx.exec.runtime_arg_syms = saved_rt_syms^
        cf_ctx.exec.runtime_arg_types = saved_rt_types^
        ctx.pop_frame(fdepth)
        if case .error_poisoned(_) = br.outcome:
            return br^
        var eview = dm.files.asts[Int(ast_idx)].view_stmt_ids(espan)
        if len(eview) > 0:
            var es = List[StmtId](capacity=len(eview))
            for ei in range(len(eview)):
                es.append(eview[ei])
            var escp = f_scopes[1] if len(f_scopes) > 1 else scope
            var er = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                file_id,
                ast_idx,
                es,
                escp,
                dm,
                diag,
                ctx,
                cf_ctx,
                in_fn_body=in_fn_body,
                loop_iter_idx=loop_iter_idx,
            )
            if case .error_poisoned(_) = er.outcome:
                return er^

    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_while_stmt(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    clauses_span: SliceSpan,
    bspan: SliceSpan,
    espan: SliceSpan,
    scope: ScopeId,
    in_fn_body: Bool,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    if interpret_runtime:
        var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(bspan)
        var bs = List[StmtId](capacity=len(bview))
        for bi in range(len(bview)):
            bs.append(bview[bi])
        while True:
            if not ctx.budget.consume_step():
                if ctx.budget.was_cancelled:
                    return ComptimeCFResult.ok()
                var did = ctx._emit_diag(
                    diag,
                    "comptime-step-limit",
                    snode.span,
                    "comptime while loop exceeded step limit",
                )
                return ComptimeCFResult.failed(did)
            var cr = _eval_cond_clauses(
                file_id,
                ast_idx,
                clauses_span,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
            )
            if cr[2]:
                return ComptimeCFResult.failed(cr[2].value())
            if cr[0] == TriBool.no:
                break
            if cr[0] == TriBool.unknown:
                break
            var br = eval_comptime_block(
                file_id,
                ast_idx,
                bs,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                in_fn_body=in_fn_body,
                interpret_runtime=True,
                loop_iter_idx=loop_iter_idx,
            )
            match br.outcome:
                case .error_poisoned(_) | .returned(_):
                    return br^
                case .broke():
                    break
                case _:
                    pass
    else:
        var cview = dm.files.asts[Int(ast_idx)].view_cond_clauses(clauses_span)
        var cls = List[AstCondClause](capacity=len(cview))
        for ci in range(len(cview)):
            cls.append(cview[ci])
        var while_shadow = List[UInt32]()
        var wh_fdepth = ctx.push_frame()
        var wh_saved_rt = cf_ctx.exec.runtime_arg_syms.copy()
        var wh_saved_types = cf_ctx.exec.runtime_arg_types.copy()
        var wh_saved_enc = cf_ctx.exec.encountered_var_decls.copy()
        var wh_saved_enc_alias = cf_ctx.exec.encountered_alias_decls.copy()
        var wh_saved_imm = cf_ctx.exec.immutable_bindings.copy()
        var wh_err = DiagId.INVALID
        for ci in range(len(cls)):
            if cls[ci].expr.is_valid():
                var sd = _scan_expr_for_comptime_and_mut[_ComptimeCFDispatcher](
                    file_id,
                    ast_idx,
                    cls[ci].expr,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                )
                if sd:
                    wh_err = sd.value()
                    break
                if case .some(merr) = _check_container_or_comp_mat[
                    _ComptimeCFDispatcher
                ](
                    file_id,
                    ast_idx,
                    cls[ci].expr,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    snode.span,
                    check_leaf_mat=_cond_clause_requires_leaf_mat(
                        dm.files.asts[Int(ast_idx)], cls[ci]
                    ),
                ):
                    wh_err = merr
                    break
            if cls[ci].is_pattern and cls[ci].pattern.is_valid():
                var cl_syms = List[UInt32]()
                _collect_pattern_bound_syms(
                    dm.files.asts[Int(ast_idx)],
                    cls[ci].pattern,
                    cl_syms,
                )
                for pi in range(len(cl_syms)):
                    var psym = cl_syms[pi]
                    if psym != 0 and psym != StringInterner.SYM_WILDCARD:
                        while_shadow.append(psym)
                        cf_ctx.exec.runtime_arg_syms.add(psym)
                        _ = cf_ctx.exec.runtime_arg_types.pop(
                            psym, default=TypeId.INVALID
                        )
                        _ = cf_ctx.exec.immutable_bindings.discard(psym)
                        ctx.shadow_local(psym)
        cf_ctx.exec.immutable_bindings = wh_saved_imm^
        cf_ctx.exec.encountered_alias_decls = wh_saved_enc_alias^
        cf_ctx.exec.encountered_var_decls = wh_saved_enc^
        cf_ctx.exec.runtime_arg_syms = wh_saved_rt^
        cf_ctx.exec.runtime_arg_types = wh_saved_types^
        ctx.pop_frame(wh_fdepth)
        if wh_err.is_valid():
            return ComptimeCFResult.failed(wh_err)
        var w_scopes = (
            dm.stmt_scope_map.find((file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var wscp = w_scopes[0] if len(w_scopes) > 0 else scope
        var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(bspan)
        var bs = List[StmtId](capacity=len(bview))
        for bi in range(len(bview)):
            bs.append(bview[bi])
        var br = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
            file_id,
            ast_idx,
            bs,
            wscp,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=in_fn_body,
            loop_iter_idx=loop_iter_idx,
            shadow_syms=while_shadow,
        )
        if case .error_poisoned(_) = br.outcome:
            return br^
        var eview = dm.files.asts[Int(ast_idx)].view_stmt_ids(espan)
        if len(eview) > 0:
            var es = List[StmtId](capacity=len(eview))
            for ei in range(len(eview)):
                es.append(eview[ei])
            var escp = w_scopes[1] if len(w_scopes) > 1 else scope
            var er = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                file_id,
                ast_idx,
                es,
                escp,
                dm,
                diag,
                ctx,
                cf_ctx,
                in_fn_body=in_fn_body,
                loop_iter_idx=loop_iter_idx,
            )
            if case .error_poisoned(_) = er.outcome:
                return er^

    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_try_or_with_stmt(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    scope: ScopeId,
    in_fn_body: Bool,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    var skind = snode.kind
    match skind:
        case .try_stmt(body_span, excepts_span, else_span, finally_span):
            if not interpret_runtime:
                var t_scopes = (
                    dm.stmt_scope_map.find((file_id, sid))
                    .or_else(List[ScopeId]())
                    .copy()
                )
                var s_idx = 0
                var bscp = t_scopes[s_idx] if s_idx < len(t_scopes) else scope
                s_idx += 1
                var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(body_span)
                var bs = List[StmtId](capacity=len(bview))
                for bi in range(len(bview)):
                    bs.append(bview[bi])
                var tr = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                    file_id,
                    ast_idx,
                    bs,
                    bscp,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    in_fn_body=in_fn_body,
                    loop_iter_idx=loop_iter_idx,
                )
                if case .error_poisoned(_) = tr.outcome:
                    return tr^
                var xview = dm.files.asts[Int(ast_idx)].view_excepts(
                    excepts_span
                )
                var exs = List[AstExceptClause](capacity=len(xview))
                for xi in range(len(xview)):
                    exs.append(xview[xi])
                for xi in range(len(exs)):
                    var escp = (
                        t_scopes[s_idx] if s_idx < len(t_scopes) else scope
                    )
                    s_idx += 1
                    var ex_shadow = List[UInt32]()
                    if exs[xi].target_expr.is_valid():
                        _collect_pattern_bound_syms(
                            dm.files.asts[Int(ast_idx)],
                            exs[xi].target_expr,
                            ex_shadow,
                            is_except=True,
                        )
                    var xsview = dm.files.asts[Int(ast_idx)].view_stmt_ids(
                        exs[xi].body
                    )
                    var xs = List[StmtId](capacity=len(xsview))
                    for xbi in range(len(xsview)):
                        xs.append(xsview[xbi])
                    var xr = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                        file_id,
                        ast_idx,
                        xs,
                        escp,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        in_fn_body=in_fn_body,
                        loop_iter_idx=loop_iter_idx,
                        shadow_syms=ex_shadow,
                    )
                    if case .error_poisoned(_) = xr.outcome:
                        return xr^
                var eview = dm.files.asts[Int(ast_idx)].view_stmt_ids(else_span)
                if len(eview) > 0:
                    var elscp = (
                        t_scopes[s_idx] if s_idx < len(t_scopes) else scope
                    )
                    s_idx += 1
                    var es = List[StmtId](capacity=len(eview))
                    for ei in range(len(eview)):
                        es.append(eview[ei])
                    var er = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                        file_id,
                        ast_idx,
                        es,
                        elscp,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        in_fn_body=in_fn_body,
                        loop_iter_idx=loop_iter_idx,
                    )
                    if case .error_poisoned(_) = er.outcome:
                        return er^
                var fview = dm.files.asts[Int(ast_idx)].view_stmt_ids(
                    finally_span
                )
                if len(fview) > 0:
                    var fscp = (
                        t_scopes[s_idx] if s_idx < len(t_scopes) else scope
                    )
                    var fs = List[StmtId](capacity=len(fview))
                    for fi in range(len(fview)):
                        fs.append(fview[fi])
                    var fr = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                        file_id,
                        ast_idx,
                        fs,
                        fscp,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        in_fn_body=in_fn_body,
                        loop_iter_idx=loop_iter_idx,
                    )
                    if case .error_poisoned(_) = fr.outcome:
                        return fr^

        case .with_stmt(items_span, body_span):
            if not interpret_runtime:
                var iview = dm.files.asts[Int(ast_idx)].view_with_items(
                    items_span
                )
                var items = List[AstWithItem](capacity=len(iview))
                for ii in range(len(iview)):
                    items.append(iview[ii])
                var with_shadow = List[UInt32]()
                var wh_fdepth = ctx.push_frame()
                var wh_saved_rt = cf_ctx.exec.runtime_arg_syms.copy()
                var wh_saved_types = cf_ctx.exec.runtime_arg_types.copy()
                var wh_err = DiagId.INVALID
                for ii in range(len(items)):
                    var sd = _scan_expr_for_comptime_and_mut[
                        _ComptimeCFDispatcher
                    ](
                        file_id,
                        ast_idx,
                        items[ii].context_expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        loop_iter_idx,
                    )
                    if sd:
                        wh_err = sd.value()
                        break
                    if items[ii].target_expr.is_valid():
                        var w_leaves = List[Tuple[UInt32, FileSpan]]()
                        _collect_ast_target_syms(
                            dm.files.asts[Int(ast_idx)],
                            items[ii].target_expr,
                            w_leaves,
                        )
                        for wi in range(len(w_leaves)):
                            var wsym = w_leaves[wi][0]
                            if (
                                wsym != 0
                                and wsym != StringInterner.SYM_WILDCARD
                            ):
                                with_shadow.append(wsym)
                                cf_ctx.exec.runtime_arg_syms.add(wsym)
                                _ = cf_ctx.exec.runtime_arg_types.pop(
                                    wsym, default=TypeId.INVALID
                                )
                                ctx.shadow_local(wsym)
                cf_ctx.exec.runtime_arg_syms = wh_saved_rt^
                cf_ctx.exec.runtime_arg_types = wh_saved_types^
                ctx.pop_frame(wh_fdepth)
                if wh_err.is_valid():
                    return ComptimeCFResult.failed(wh_err)
                var w_scopes = (
                    dm.stmt_scope_map.find((file_id, sid))
                    .or_else(List[ScopeId]())
                    .copy()
                )
                var bscp = w_scopes[0] if len(w_scopes) > 0 else scope
                var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(body_span)
                var bs = List[StmtId](capacity=len(bview))
                for bi in range(len(bview)):
                    bs.append(bview[bi])
                var wr = _eval_runtime_scoped_block[_ComptimeCFDispatcher](
                    file_id,
                    ast_idx,
                    bs,
                    bscp,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    in_fn_body=in_fn_body,
                    loop_iter_idx=loop_iter_idx,
                    shadow_syms=with_shadow,
                )
                if case .error_poisoned(_) = wr.outcome:
                    return wr^

        case _:
            pass
    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_def_decl_params_args(
    file_id: FileId,
    ast_idx: UInt32,
    dd_idx: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut first_err: DiagId,
    mut done: Bool,
):
    var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
    var dd_pv = dm.files.asts[Int(ast_idx)].view_params(dd.sig.params)
    var dd_params = List[AstParamSpec](capacity=len(dd_pv))
    for dpi in range(len(dd_pv)):
        dd_params.append(dd_pv[dpi])
    var dd_def_fdepth = ctx.push_frame()
    var dd_def_saved_rt = cf_ctx.exec.runtime_arg_syms.copy()
    var dd_def_saved_rt_t = cf_ctx.exec.runtime_arg_types.copy()
    var dd_def_saved_vp = cf_ctx.exec.variadic_pack_syms.copy()
    var dd_def_err = DiagId.INVALID
    for dpi in range(len(dd_params)):
        if dd_params[dpi].type_expr.is_valid():
            if case .some(terr) = _scan_type_ann_runtime_params[
                _ComptimeCFDispatcher
            ](
                file_id,
                ast_idx,
                dd_params[dpi].type_expr,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                dd_params[dpi].span,
            ):
                dd_def_err = terr
                break
        if dd_params[dpi].ref_origin_expr.is_valid():
            if case .some(oerr) = _scan_type_ann_runtime_params[
                _ComptimeCFDispatcher
            ](
                file_id,
                ast_idx,
                dd_params[dpi].ref_origin_expr,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                dd_params[dpi].span,
            ):
                dd_def_err = oerr
                break
        if dd_params[dpi].default_expr.is_valid():
            if case .some(derr) = _scan_type_ann_runtime_params[
                _ComptimeCFDispatcher
            ](
                file_id,
                ast_idx,
                dd_params[dpi].default_expr,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                dd_params[dpi].span,
            ):
                dd_def_err = derr
                break
            if case .some(derr) = (
                _scan_comptime_cond_for_runtime_value[_ComptimeCFDispatcher](
                    file_id,
                    ast_idx,
                    dd_params[dpi].default_expr,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    dd_params[dpi].span,
                )
            ):
                dd_def_err = derr
                break
        var dpsym = dd_params[dpi].name_sym
        if dpsym != 0 and dpsym != StringInterner.SYM_WILDCARD:
            cf_ctx.exec.runtime_arg_syms.discard(dpsym)
            _ = cf_ctx.exec.runtime_arg_types.pop(dpsym, default=TypeId.INVALID)
            cf_ctx.exec.variadic_pack_syms.discard(dpsym)
            ctx.bind_local(dpsym, PValue.none_val())
    if not dd_def_err.is_valid():
        var dd_av = dm.files.asts[Int(ast_idx)].view_params(dd.sig.args)
        var dd_args = List[AstParamSpec](capacity=len(dd_av))
        for dai in range(len(dd_av)):
            dd_args.append(dd_av[dai])
        for dai in range(len(dd_args)):
            if dd_args[dai].type_expr.is_valid():
                if case .some(aerr) = (
                    _scan_type_ann_runtime_params[_ComptimeCFDispatcher](
                        file_id,
                        ast_idx,
                        dd_args[dai].type_expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        dd_args[dai].span,
                    )
                ):
                    dd_def_err = aerr
                    break
            if dd_args[dai].ref_origin_expr.is_valid():
                if case .some(aerr) = (
                    _scan_type_ann_runtime_params[_ComptimeCFDispatcher](
                        file_id,
                        ast_idx,
                        dd_args[dai].ref_origin_expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        dd_args[dai].span,
                    )
                ):
                    dd_def_err = aerr
                    break
            if dd_args[dai].default_expr.is_valid():
                if case .some(aerr) = (
                    _scan_type_ann_runtime_params[_ComptimeCFDispatcher](
                        file_id,
                        ast_idx,
                        dd_args[dai].default_expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        dd_args[dai].span,
                    )
                ):
                    dd_def_err = aerr
                    break
        if not dd_def_err.is_valid() and dd.sig.return_type.is_valid():
            if case .some(rerr) = _scan_type_ann_runtime_params[
                _ComptimeCFDispatcher
            ](
                file_id,
                ast_idx,
                dd.sig.return_type,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                dd.span,
            ):
                dd_def_err = rerr
        if not dd_def_err.is_valid() and dd.sig.error_type.is_valid():
            if case .some(eerr) = _scan_type_ann_runtime_params[
                _ComptimeCFDispatcher
            ](
                file_id,
                ast_idx,
                dd.sig.error_type,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                dd.span,
            ):
                dd_def_err = eerr
        if not dd_def_err.is_valid() and dd.sig.origin_set_expr.is_valid():
            if case .some(oerr) = _scan_type_ann_runtime_params[
                _ComptimeCFDispatcher
            ](
                file_id,
                ast_idx,
                dd.sig.origin_set_expr,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                dd.span,
            ):
                dd_def_err = oerr
    cf_ctx.exec.runtime_arg_syms = dd_def_saved_rt^
    cf_ctx.exec.runtime_arg_types = dd_def_saved_rt_t^
    cf_ctx.exec.variadic_pack_syms = dd_def_saved_vp^
    ctx.pop_frame(dd_def_fdepth)
    if dd_def_err.is_valid():
        if not first_err.is_valid():
            first_err = dd_def_err
        done = True
        return


@inline(.never)
def _eval_ct_def_decl_sig_and_body(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    dd_idx: UInt32,
    dd_decl: Optional[DeclId],
    dscp_in: ScopeId,
    bs: List[StmtId],
    scope: ScopeId,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    var dscp = dscp_in
    var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
    var saved_rt = cf_ctx.exec.runtime_arg_syms.copy()
    var saved_rt_t = cf_ctx.exec.runtime_arg_types.copy()
    var saved_vp = cf_ctx.exec.variadic_pack_syms.copy()
    var saved_enc = cf_ctx.exec.encountered_var_decls.copy()
    var saved_enc_alias = cf_ctx.exec.encountered_alias_decls.copy()
    var saved_imm = cf_ctx.exec.immutable_bindings.copy()
    var saved_uninst = cf_ctx.exec.in_uninstantiated_generic
    var scope_guard = ctx.push_assumption_scope()
    var fdepth = ctx.push_frame()
    if case .some(fn_d) = dd_decl:
        try:
            _ = dm.resolve_decl_signature(diag, fn_d, snode.span)
            _ = dm.materialize_decl_body(diag, fn_d, snode.span)
        except err:
            var did = ctx._emit_diag(
                diag,
                "decl-materialization-error",
                snode.span,
                String(err),
            )
            ctx.pop_frame(fdepth)
            ctx.pop_assumption_scope(scope_guard)
            cf_ctx.exec.in_uninstantiated_generic = saved_uninst
            cf_ctx.exec.immutable_bindings = saved_imm^
            cf_ctx.exec.encountered_alias_decls = saved_enc_alias^
            cf_ctx.exec.encountered_var_decls = saved_enc^
            cf_ctx.exec.variadic_pack_syms = saved_vp^
            cf_ctx.exec.runtime_arg_syms = saved_rt^
            cf_ctx.exec.runtime_arg_types = saved_rt_t^
            return ComptimeCFResult.failed(did)
        var fn_e_chk = dm.arenas.decls.get_entry(fn_d).copy()
        if fn_e_chk.is_erroneous:
            ctx.pop_frame(fdepth)
            ctx.pop_assumption_scope(scope_guard)
            cf_ctx.exec.in_uninstantiated_generic = saved_uninst
            cf_ctx.exec.immutable_bindings = saved_imm^
            cf_ctx.exec.encountered_alias_decls = saved_enc_alias^
            cf_ctx.exec.encountered_var_decls = saved_enc^
            cf_ctx.exec.variadic_pack_syms = saved_vp^
            cf_ctx.exec.runtime_arg_syms = saved_rt^
            cf_ctx.exec.runtime_arg_types = saved_rt_t^
            if not first_err.is_valid():
                first_err = fn_e_chk.primary_diag
            early_ret = False
            return ComptimeCFResult.ok(PValue.none_val())
        var fn_own_generic = _is_uninstantiated_generic_fn(
            fn_d, dm, check_ancestors=False
        )
        cf_ctx.exec.in_uninstantiated_generic = (
            cf_ctx.exec.in_uninstantiated_generic or fn_own_generic
        )
        if dm.arenas.decls.has_signature(fn_d):
            var fsig = dm.arenas.decls.get_signature(fn_d).copy()
            var fp_view = dm.arenas.decls.decl_ids_view(fsig.param_decls)
            for fpi in range(len(fp_view)):
                if dm.arenas.decls.is_valid_id(fp_view[fpi]):
                    var fpsym = dm.arenas.decls.get_entry(fp_view[fpi]).name_sym
                    if fpsym != 0:
                        cf_ctx.exec.immutable_bindings.add(fpsym)
                        cf_ctx.exec.runtime_arg_syms.discard(fpsym)
                        _ = cf_ctx.exec.runtime_arg_types.pop(
                            fpsym, default=TypeId.INVALID
                        )
                        cf_ctx.exec.variadic_pack_syms.discard(fpsym)
                        ctx.shadow_local(fpsym)
            if fsig.members_scope.is_valid():
                dscp = fsig.members_scope
            var ft = dm.arenas.types.resolve_canonical(fsig.type_id)
            if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
                var a_span = SliceSpan.EMPTY
                if case .fn_type(_, aspan, _, _) = (
                    dm.arenas.types.get(ft).kind
                ):
                    a_span = aspan
                elif case .generator_type(_, body_tid, _) = (
                    dm.arenas.types.get(ft).kind
                ):
                    var bt = dm.arenas.types.resolve_canonical(body_tid)
                    if bt.is_valid() and Int(bt.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .fn_type(_, aspan, _, _) = (
                            dm.arenas.types.get(bt).kind
                        ):
                            a_span = aspan
                var a_specs_v = dm.arenas.types.fn_param_slice_view(a_span)
                var a_specs = List[FnParamSpec](capacity=len(a_specs_v))
                for ai in range(len(a_specs_v)):
                    a_specs.append(a_specs_v[ai])
                var fn_e_for_self = dm.arenas.decls.get_entry(fn_d).copy()
                for ai in range(len(a_specs)):
                    if a_specs[ai].name_sym != 0:
                        cf_ctx.exec.runtime_arg_syms.add(a_specs[ai].name_sym)
                        _ = cf_ctx.exec.immutable_bindings.discard(
                            a_specs[ai].name_sym
                        )
                        ctx.shadow_local(a_specs[ai].name_sym)
                        var eff_rt_t = _effective_fn_arg_type(
                            a_specs[ai],
                            fn_e_for_self,
                            dm,
                            diag,
                            List[PValue](),
                        )
                        cf_ctx.exec.runtime_arg_types[
                            a_specs[ai].name_sym
                        ] = eff_rt_t
                        var is_vp_arg = (
                            a_specs[ai].passing == PassingKind.variadic_types
                        )
                        if not is_vp_arg and eff_rt_t.is_valid():
                            var eff_rtc = dm.arenas.types.resolve_canonical(
                                eff_rt_t
                            )
                            if eff_rtc.is_valid() and Int(eff_rtc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .ref_type(
                                    r_in_vp, _, _
                                ) = dm.arenas.types.get(eff_rtc).kind:
                                    eff_rtc = dm.arenas.types.resolve_canonical(
                                        r_in_vp
                                    )
                            if eff_rtc.is_valid() and Int(eff_rtc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(
                                    vp_sd_r, _
                                ) = dm.arenas.types.get(eff_rtc).kind:
                                    var vp_sd = _unwrap_import_decl(
                                        dm,
                                        diag,
                                        vp_sd_r,
                                        snode.span,
                                    )
                                    if dm.arenas.std_symbols.is_kind(
                                        vp_sd,
                                        StdSymbolKind.variadic_pack,
                                    ):
                                        is_vp_arg = True
                        if is_vp_arg:
                            cf_ctx.exec.variadic_pack_syms.add(
                                a_specs[ai].name_sym
                            )
                        else:
                            cf_ctx.exec.variadic_pack_syms.discard(
                                a_specs[ai].name_sym
                            )
            var wc = dm.arenas.decls.constraints_view(fsig.where_constraints)
            for wi in range(len(wc)):
                var cid = wc[wi]
                if dm.arenas.constraints.is_valid_id(cid):
                    var cnode = dm.arenas.constraints.get(cid)
                    ctx.assumptions.push_cond_assumptions(
                        cnode.proposition,
                        dm.arenas.param_exprs,
                        dm.arenas.traits,
                        invert=False,
                    )
    if case .some(sig_err) = _check_def_sig_ann_and_type_of[
        _ComptimeCFDispatcher
    ](file_id, ast_idx, dd, dscp, dm, diag, ctx, cf_ctx):
        ctx.pop_frame(fdepth)
        ctx.pop_assumption_scope(scope_guard)
        cf_ctx.exec.in_uninstantiated_generic = saved_uninst
        cf_ctx.exec.immutable_bindings = saved_imm^
        cf_ctx.exec.encountered_alias_decls = saved_enc_alias^
        cf_ctx.exec.encountered_var_decls = saved_enc^
        cf_ctx.exec.variadic_pack_syms = saved_vp^
        cf_ctx.exec.runtime_arg_syms = saved_rt^
        cf_ctx.exec.runtime_arg_types = saved_rt_t^
        if not first_err.is_valid():
            first_err = sig_err
        early_ret = False
        return ComptimeCFResult.ok(PValue.none_val())
    var dr = eval_comptime_block(
        file_id,
        ast_idx,
        bs,
        dscp,
        dm,
        diag,
        ctx,
        cf_ctx,
        in_fn_body=True,
        interpret_runtime=False,
        loop_iter_idx=loop_iter_idx,
    )
    ctx.pop_frame(fdepth)
    ctx.pop_assumption_scope(scope_guard)
    cf_ctx.exec.in_uninstantiated_generic = saved_uninst
    cf_ctx.exec.immutable_bindings = saved_imm^
    cf_ctx.exec.encountered_alias_decls = saved_enc_alias^
    cf_ctx.exec.encountered_var_decls = saved_enc^
    cf_ctx.exec.variadic_pack_syms = saved_vp^
    cf_ctx.exec.runtime_arg_syms = saved_rt^
    cf_ctx.exec.runtime_arg_types = saved_rt_t^
    if case .error_poisoned(ed) = dr.outcome:
        if not first_err.is_valid():
            first_err = ed

    early_ret = False
    return ComptimeCFResult.ok(PValue.none_val())


@inline(.never)
def _eval_ct_def_decl(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    dd_idx: UInt32,
    scope: ScopeId,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    if not interpret_runtime:
        var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
        var bv = dm.files.asts[Int(ast_idx)].view_stmt_ids(dd.body)
        var bs = List[StmtId](capacity=len(bv))
        for bi in range(len(bv)):
            bs.append(bv[bi])
        var dd_decl: Optional[DeclId] = None
        if dd.name_sym != 0:
            var dhits = dm.arenas.scopes.lookup_lexical(scope, dd.name_sym)
            for hi in range(len(dhits)):
                var cand = dhits[hi]
                if case .some(cref) = dm.decl_ast_ref.get(cand):
                    if cref[0] == file_id and cref[1] == sid:
                        dd_decl = cand
                        break
        var d_scopes = (
            dm.stmt_scope_map.find((file_id, sid))
            .or_else(List[ScopeId]())
            .copy()
        )
        var dscp = d_scopes[0] if len(d_scopes) > 0 else scope
        var pa_done = False
        _eval_ct_def_decl_params_args(
            file_id,
            ast_idx,
            dd_idx,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            first_err,
            pa_done,
        )
        if pa_done:
            early_ret = False
            return ComptimeCFResult.ok(PValue.none_val())
        return _eval_ct_def_decl_sig_and_body(
            file_id,
            ast_idx,
            sid,
            snode,
            dd_idx,
            dd_decl,
            dscp,
            bs,
            scope,
            loop_iter_idx,
            dm,
            diag,
            ctx,
            cf_ctx,
            first_err,
            early_ret,
        )
    early_ret = False
    return ComptimeCFResult.ok(PValue.none_val())


@inline(.never)
def _eval_ct_var_decl_p3_and_ann(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    target: ExprId,
    type_ann: ExprId,
    init_e: ExprId,
    scope: ScopeId,
    interpret_runtime: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut rt_leaves: List[Tuple[UInt32, FileSpan]],
    mut ann_tid: TypeId,
    mut bound_ann: Bool,
    mut first_err: DiagId,
    mut done: Bool,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    if cf_ctx.phase3.phase3_completed and not interpret_runtime:
        _collect_ast_target_syms(dm.files.asts[Int(ast_idx)], target, rt_leaves)
        var p3_var_poisoned = False
        if (
            init_e.is_valid()
            and ((UInt64(file_id.raw) << 32) | UInt64(init_e.raw))
            in cf_ctx.phase3.phase3_poisoned_exprs
        ) or (
            type_ann.is_valid()
            and ((UInt64(file_id.raw) << 32) | UInt64(type_ann.raw))
            in cf_ctx.phase3.phase3_poisoned_exprs
        ):
            p3_var_poisoned = True
        if not p3_var_poisoned:
            for rti in range(len(rt_leaves)):
                var rls = rt_leaves[rti][0]
                if rls != 0 and rls != StringInterner.SYM_WILDCARD:
                    var hits_p3 = dm.arenas.scopes.lookup_local(scope, rls)
                    for hi in range(len(hits_p3)):
                        var hd = hits_p3[hi]
                        if dm.arenas.decls.is_valid_id(hd):
                            if case .some(aref) = (dm.decl_ast_ref.find(hd)):
                                if (
                                    aref[0] == file_id
                                    and aref[1] == sid
                                    and dm.arenas.decls.get_entry(
                                        hd
                                    ).is_erroneous
                                ):
                                    p3_var_poisoned = True
                                    break
                    if p3_var_poisoned:
                        break
        if p3_var_poisoned:
            var p3_syms = List[UInt32](capacity=len(rt_leaves))
            for rti in range(len(rt_leaves)):
                var rsym_p = rt_leaves[rti][0]
                if rsym_p != 0 and rsym_p != StringInterner.SYM_WILDCARD:
                    cf_ctx.exec.runtime_arg_syms.add(rsym_p)
                    _ = cf_ctx.exec.immutable_bindings.discard(rsym_p)
                    ctx.shadow_local(rsym_p)
                    p3_syms.append(rsym_p)
            _mark_stmt_var_decls_encountered(
                dm, cf_ctx, scope, p3_syms, file_id, sid
            )
            done = True
            early_ret = False
            return ComptimeCFResult.ok(PValue.none_val())
    rt_leaves.clear()
    if not interpret_runtime:
        if type_ann.is_valid():
            if case .some(terr) = _check_type_of_container_mat(
                file_id,
                ast_idx,
                type_ann,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                snode.span,
            ):
                return ComptimeCFResult.failed(terr)
            if case .some(perr) = _scan_type_ann_runtime_params[
                _ComptimeCFDispatcher
            ](
                file_id,
                ast_idx,
                type_ann,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                snode.span,
            ):
                return ComptimeCFResult.failed(perr)
            if case .some(werr) = _check_type_ann_struct_where[
                _ComptimeCFDispatcher
            ](
                file_id,
                ast_idx,
                type_ann,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                snode.span,
            ):
                return ComptimeCFResult.failed(werr)
        _collect_ast_target_syms(dm.files.asts[Int(ast_idx)], target, rt_leaves)
        if len(rt_leaves) == 1:
            var rlsym = rt_leaves[0][0]
            if (
                rlsym != 0
                and rlsym != StringInterner.SYM_WILDCARD
                and type_ann.is_valid()
            ):
                var tr = eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    type_ann,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=True,
                )
                if tr.kind != EvalOutcomeKind.error_poisoned:
                    if case .type_val(tv) = tr.value:
                        ann_tid = tv
                    elif case .singleton_val(tv) = tr.value:
                        ann_tid = tv
                    if ann_tid.is_valid():
                        bound_ann = True
    early_ret = False
    return ComptimeCFResult.ok(PValue.none_val())


@inline(.never)
def _eval_ct_var_decl_init(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    target: ExprId,
    init_e: ExprId,
    scope: ScopeId,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    rt_leaves: List[Tuple[UInt32, FileSpan]],
    mut ann_tid: TypeId,
    mut bound_ann: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut done: Bool,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    if init_e.is_valid():
        var sd = _scan_expr_for_comptime_and_mut[_ComptimeCFDispatcher](
            file_id,
            ast_idx,
            init_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            loop_iter_idx,
            interpret_runtime,
        )
        if sd:
            if not interpret_runtime:
                var var_syms_err = List[UInt32](capacity=len(rt_leaves))
                for rti in range(len(rt_leaves)):
                    var rsym_e = rt_leaves[rti][0]
                    if rsym_e != 0 and rsym_e != StringInterner.SYM_WILDCARD:
                        cf_ctx.exec.runtime_arg_syms.add(rsym_e)
                        _ = cf_ctx.exec.immutable_bindings.discard(rsym_e)
                        ctx.shadow_local(rsym_e)
                        var_syms_err.append(rsym_e)
                _mark_stmt_var_decls_encountered(
                    dm, cf_ctx, scope, var_syms_err, file_id, sid
                )
            if interpret_runtime:
                return ComptimeCFResult.failed(sd.value())
            if not first_err.is_valid():
                first_err = sd.value()
            done = True
            early_ret = False
            return ComptimeCFResult.ok(last_val)
        # Check implicit materialization of non-ImplicitlyCopyable comptime alias
        if not interpret_runtime:
            var mat_err = _check_runtime_comptime_materialization[
                _ComptimeCFDispatcher
            ](
                file_id,
                ast_idx,
                init_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                snode.span,
            )
            if mat_err:
                return ComptimeCFResult.failed(mat_err.value())
        if not interpret_runtime and not bound_ann and len(rt_leaves) == 1:
            var rlsym = rt_leaves[0][0]
            if rlsym != 0 and rlsym != StringInterner.SYM_WILDCARD:
                var inf_tid = _infer_safe_var_init_type[_ComptimeCFDispatcher](
                    file_id,
                    ast_idx,
                    init_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    snode.span,
                )
                if inf_tid.is_valid():
                    ann_tid = inf_tid
                    bound_ann = True
                elif case .some(inf_val_tid) = (
                    _resolve_type_of_expr[_ComptimeCFDispatcher](
                        file_id,
                        ast_idx,
                        init_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        snode.span,
                    )
                ):
                    var ct_val = dm.arenas.types.resolve_canonical(inf_val_tid)
                    if ct_val.is_valid() and Int(ct_val.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(ct_val).kind:
                            case .struct_type(sd_raw, pspan):
                                var sd_raw_c = sd_raw
                                var pspan_c = pspan
                                var sd_u = _unwrap_import_decl(
                                    dm, diag, sd_raw_c, snode.span
                                )
                                var sd_ok = False
                                if dm.arenas.decls.is_valid_id(
                                    sd_u
                                ) and dm.arenas.decls.has_signature(sd_u):
                                    var sd_is_mojoc = (
                                        dm.arenas.decls.get_entry(
                                            sd_u
                                        ).source_kind
                                        != DeclOriginSource.mojo_source
                                    )
                                    var pdecl_v = dm.arenas.decls.decl_ids_view(
                                        dm.arenas.decls.get_signature(
                                            sd_u
                                        ).param_decls
                                    )
                                    var n_p = len(pdecl_v)
                                    var pv_c = dm.arenas.types.param_slice_view(
                                        pspan_c
                                    )
                                    if n_p == 0:
                                        sd_ok = True
                                    elif len(pv_c) >= n_p:
                                        var has_self_uninst = False
                                        for pi in range(len(pv_c)):
                                            var pe_i = pv_c[pi]
                                            if pe_i.is_valid() and Int(
                                                pe_i.raw
                                            ) < len(
                                                dm.arenas.param_exprs.nodes
                                            ):
                                                match dm.arenas.param_exprs.nodes[
                                                    Int(pe_i.raw)
                                                ]:
                                                    case .param_decl_ref(
                                                        pd_i, _
                                                    ):
                                                        for qi in range(n_p):
                                                            if (
                                                                pd_i
                                                                == pdecl_v[qi]
                                                            ):
                                                                has_self_uninst = (
                                                                    True
                                                                )
                                                                break
                                                    case .param_index_ref(
                                                        depth_i,
                                                        idx_i,
                                                        _,
                                                    ):
                                                        if (
                                                            sd_is_mojoc
                                                            and depth_i == 0
                                                            and Int(idx_i) < n_p
                                                        ):
                                                            has_self_uninst = (
                                                                True
                                                            )
                                                    case _:
                                                        pass
                                            if has_self_uninst:
                                                break
                                        if not has_self_uninst:
                                            sd_ok = True
                                if sd_ok:
                                    ann_tid = ct_val
                                    bound_ann = True
                            case (.mlir_int_type(_, _) | .mlir_index_type()):
                                ann_tid = ct_val
                                bound_ann = True
                            case _:
                                pass
        if interpret_runtime:
            var iv = eval_comptime_ast_expr(
                file_id,
                ast_idx,
                init_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
            )
            if iv.kind == EvalOutcomeKind.error_poisoned:
                return ComptimeCFResult.failed(_eval_diag_id(iv))
            var unpacked = List[Tuple[UInt32, FileSpan, PValue]]()
            var uerr = _unpack_ast_target_pvalue(
                ast_idx,
                target,
                iv.value,
                snode.span,
                dm,
                diag,
                ctx,
                cf_ctx,
                unpacked,
                emit_div_zero_error=False,
            )
            if uerr:
                return ComptimeCFResult.failed(uerr.value())
            for ui in range(len(unpacked)):
                ctx.bind_local(unpacked[ui][0], unpacked[ui][2])
            last_val = iv.value
    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_var_decl(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    target: ExprId,
    type_ann: ExprId,
    init_e: ExprId,
    scope: ScopeId,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    var rt_leaves = List[Tuple[UInt32, FileSpan]]()
    var ann_tid = TypeId.INVALID
    var bound_ann = False
    var ann_done = False
    var ann_r = _eval_ct_var_decl_p3_and_ann(
        file_id,
        ast_idx,
        sid,
        snode,
        target,
        type_ann,
        init_e,
        scope,
        interpret_runtime,
        dm,
        diag,
        ctx,
        cf_ctx,
        rt_leaves,
        ann_tid,
        bound_ann,
        first_err,
        ann_done,
        early_ret,
    )
    if early_ret:
        return ann_r^
    if ann_done:
        early_ret = False
        return ComptimeCFResult.ok(last_val)
    var init_done = False
    var init_r = _eval_ct_var_decl_init(
        file_id,
        ast_idx,
        sid,
        snode,
        target,
        init_e,
        scope,
        interpret_runtime,
        loop_iter_idx,
        rt_leaves,
        ann_tid,
        bound_ann,
        dm,
        diag,
        ctx,
        cf_ctx,
        last_val,
        first_err,
        init_done,
        early_ret,
    )
    if early_ret or init_done:
        return init_r^
    if not interpret_runtime:
        var var_syms_ok = List[UInt32](capacity=len(rt_leaves))
        for rti in range(len(rt_leaves)):
            var rsym_b = rt_leaves[rti][0]
            if rsym_b != 0 and rsym_b != StringInterner.SYM_WILDCARD:
                cf_ctx.exec.runtime_arg_syms.add(rsym_b)
                _ = cf_ctx.exec.immutable_bindings.discard(rsym_b)
                ctx.shadow_local(rsym_b)
                var_syms_ok.append(rsym_b)
        _mark_stmt_var_decls_encountered(
            dm, cf_ctx, scope, var_syms_ok, file_id, sid
        )
        if len(rt_leaves) == 1:
            var rlsym = rt_leaves[0][0]
            if rlsym != 0 and rlsym != StringInterner.SYM_WILDCARD:
                if bound_ann and ann_tid.is_valid():
                    cf_ctx.exec.runtime_arg_types[rlsym] = ann_tid
                elif rlsym in cf_ctx.exec.runtime_arg_types:
                    _ = cf_ctx.exec.runtime_arg_types.pop(
                        rlsym, default=TypeId.INVALID
                    )
        elif len(rt_leaves) > 1:
            for rti in range(len(rt_leaves)):
                var rsym_b = rt_leaves[rti][0]
                if rsym_b != 0 and rsym_b != StringInterner.SYM_WILDCARD:
                    _ = cf_ctx.exec.runtime_arg_types.pop(
                        rsym_b, default=TypeId.INVALID
                    )
            if init_e.is_valid():
                var tup_init_tid = _infer_safe_var_init_type[
                    _ComptimeCFDispatcher
                ](
                    file_id,
                    ast_idx,
                    init_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    snode.span,
                )
                if tup_init_tid.is_valid():
                    _bind_safe_tuple_pattern_types(
                        ast_idx,
                        target,
                        tup_init_tid,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        snode.span,
                    )

    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_assert_and_leaf_stmts(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    scope: ScopeId,
    in_fn_body: Bool,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    early_ret = True
    var skind = snode.kind
    match skind:
        case .assert_stmt(cond, msg, is_ct):
            if is_ct:
                var ar = eval_comptime_assert(
                    file_id,
                    ast_idx,
                    cond,
                    msg,
                    snode.span,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    in_fn_body,
                )
                if case .error_poisoned(_) = ar.outcome:
                    return ar^
                if case .diverged() = ar.outcome:
                    cf_ctx.summary.diverged_comptime_asserts.add(
                        phase4_stmt_key(file_id, sid)
                    )
                    if first_err.is_valid():
                        return ComptimeCFResult.failed(first_err)
                    return ar^
            elif not interpret_runtime:
                if cond.is_valid():
                    var sd_ac = _scan_expr_for_comptime_and_mut[
                        _ComptimeCFDispatcher
                    ](
                        file_id,
                        ast_idx,
                        cond,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        loop_iter_idx,
                    )
                    if sd_ac:
                        if not first_err.is_valid():
                            first_err = sd_ac.value()
                        early_ret = False
                        return ComptimeCFResult.ok(last_val)
                if msg.is_valid():
                    var sd_am = _scan_expr_for_comptime_and_mut[
                        _ComptimeCFDispatcher
                    ](
                        file_id,
                        ast_idx,
                        msg,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        loop_iter_idx,
                    )
                    if sd_am:
                        if not first_err.is_valid():
                            first_err = sd_am.value()
                        early_ret = False
                        return ComptimeCFResult.ok(last_val)

        case .expr_stmt(e):
            var sd = _scan_expr_for_comptime_and_mut[_ComptimeCFDispatcher](
                file_id,
                ast_idx,
                e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                loop_iter_idx,
                interpret_runtime,
            )
            if sd:
                if interpret_runtime:
                    return ComptimeCFResult.failed(sd.value())
                if not first_err.is_valid():
                    first_err = sd.value()
                early_ret = False
                return ComptimeCFResult.ok(last_val)
            if not interpret_runtime and _should_check_stmt_or_discard_mat(
                dm.files.asts[Int(ast_idx)], e
            ):
                var mat_err = _check_runtime_comptime_materialization[
                    _ComptimeCFDispatcher
                ](
                    file_id,
                    ast_idx,
                    e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    snode.span,
                )
                if mat_err:
                    if not first_err.is_valid():
                        first_err = mat_err.value()
                    early_ret = False
                    return ComptimeCFResult.ok(last_val)
            if interpret_runtime:
                var er = eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                )
                if er.kind == EvalOutcomeKind.error_poisoned:
                    return ComptimeCFResult.failed(_eval_diag_id(er))
                last_val = er.value

        case .return_stmt(ret_e):
            if ret_e.is_valid():
                var sd = _scan_expr_for_comptime_and_mut[_ComptimeCFDispatcher](
                    file_id,
                    ast_idx,
                    ret_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                    interpret_runtime,
                )
                if sd:
                    return ComptimeCFResult.failed(sd.value())
                if not interpret_runtime:
                    var mat_err = _check_runtime_comptime_materialization[
                        _ComptimeCFDispatcher
                    ](
                        file_id,
                        ast_idx,
                        ret_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        snode.span,
                    )
                    if mat_err:
                        return ComptimeCFResult.failed(mat_err.value())
                if interpret_runtime:
                    var rr = eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        ret_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime=False,
                    )
                    if rr.kind == EvalOutcomeKind.error_poisoned:
                        return ComptimeCFResult.failed(_eval_diag_id(rr))
                    var out = ComptimeCFResult.ok(rr.value)
                    out.outcome = ComptimeCFOutcomeKind.returned(rr.value)
                    return out^
            if interpret_runtime:
                var out = ComptimeCFResult.ok(PValue.none_val())
                out.outcome = ComptimeCFOutcomeKind.returned(PValue.none_val())
                return out^

        case .raise_stmt(exc_e):
            if not interpret_runtime and exc_e.is_valid():
                var sd_re = _scan_expr_for_comptime_and_mut[
                    _ComptimeCFDispatcher
                ](
                    file_id,
                    ast_idx,
                    exc_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                )
                if sd_re:
                    if not first_err.is_valid():
                        first_err = sd_re.value()
                    early_ret = False
                    return ComptimeCFResult.ok(last_val)

        case .yield_stmt(y_e):
            if not interpret_runtime and y_e.is_valid():
                var sd_ye = _scan_expr_for_comptime_and_mut[
                    _ComptimeCFDispatcher
                ](
                    file_id,
                    ast_idx,
                    y_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                )
                if sd_ye:
                    if not first_err.is_valid():
                        first_err = sd_ye.value()
                    early_ret = False
                    return ComptimeCFResult.ok(last_val)

        case .break_stmt():
            if interpret_runtime:
                var out = ComptimeCFResult.ok(last_val)
                out.outcome = ComptimeCFOutcomeKind.broke()
                return out^

        case .continue_stmt():
            if interpret_runtime:
                var out = ComptimeCFResult.ok(last_val)
                out.outcome = ComptimeCFOutcomeKind.continued()
                return out^

        case _:
            pass
    early_ret = False
    return ComptimeCFResult.ok(last_val)


@inline(.never)
def _eval_ct_stmt_cf(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    scope: ScopeId,
    in_fn_body: Bool,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    var skind = snode.kind
    match skind:
        case .if_stmt(arms_span, else_span, is_ct):
            return _eval_ct_if_stmt(
                file_id,
                ast_idx,
                sid,
                snode,
                arms_span,
                else_span,
                is_ct,
                scope,
                in_fn_body,
                interpret_runtime,
                loop_iter_idx,
                dm,
                diag,
                ctx,
                cf_ctx,
                last_val,
                first_err,
                early_ret,
            )
        case .match_stmt(subj, cases_span, is_ct):
            return _eval_ct_match_stmt(
                file_id,
                ast_idx,
                sid,
                snode,
                subj,
                cases_span,
                is_ct,
                scope,
                in_fn_body,
                interpret_runtime,
                loop_iter_idx,
                dm,
                diag,
                ctx,
                cf_ctx,
                last_val,
                first_err,
                early_ret,
            )
        case .guard_stmt(clauses_span, else_span, is_ct):
            return _eval_ct_guard_stmt(
                file_id,
                ast_idx,
                sid,
                snode,
                clauses_span,
                else_span,
                is_ct,
                scope,
                in_fn_body,
                interpret_runtime,
                loop_iter_idx,
                dm,
                diag,
                ctx,
                cf_ctx,
                last_val,
                first_err,
                early_ret,
            )
        case .for_stmt(tgt, it_e, bspan, espan, is_ct):
            return _eval_ct_for_stmt(
                file_id,
                ast_idx,
                sid,
                snode,
                tgt,
                it_e,
                bspan,
                espan,
                is_ct,
                scope,
                in_fn_body,
                interpret_runtime,
                loop_iter_idx,
                dm,
                diag,
                ctx,
                cf_ctx,
                last_val,
                first_err,
                early_ret,
            )
        case .while_stmt(clauses_span, bspan, espan):
            return _eval_ct_while_stmt(
                file_id,
                ast_idx,
                sid,
                snode,
                clauses_span,
                bspan,
                espan,
                scope,
                in_fn_body,
                interpret_runtime,
                loop_iter_idx,
                dm,
                diag,
                ctx,
                cf_ctx,
                last_val,
                first_err,
                early_ret,
            )
        case _:
            return _eval_ct_try_or_with_stmt(
                file_id,
                ast_idx,
                sid,
                snode,
                scope,
                in_fn_body,
                interpret_runtime,
                loop_iter_idx,
                dm,
                diag,
                ctx,
                cf_ctx,
                last_val,
                first_err,
                early_ret,
            )


@inline(.never)
def _eval_ct_stmt_decl_or_leaf(
    file_id: FileId,
    ast_idx: UInt32,
    sid: StmtId,
    snode: StmtNode,
    scope: ScopeId,
    in_fn_body: Bool,
    interpret_runtime: Bool,
    loop_iter_idx: Optional[UInt64],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_val: PValue,
    mut first_err: DiagId,
    mut early_ret: Bool,
) -> ComptimeCFResult:
    var skind = snode.kind
    match skind:
        case .comptime_decl(cd_idx):
            return _eval_ct_comptime_decl(
                file_id,
                ast_idx,
                sid,
                snode,
                cd_idx,
                scope,
                interpret_runtime,
                loop_iter_idx,
                dm,
                diag,
                ctx,
                cf_ctx,
                last_val,
                first_err,
                early_ret,
            )
        case .def_decl(dd_idx):
            return _eval_ct_def_decl(
                file_id,
                ast_idx,
                sid,
                snode,
                dd_idx,
                scope,
                interpret_runtime,
                loop_iter_idx,
                dm,
                diag,
                ctx,
                cf_ctx,
                first_err,
                early_ret,
            )
        case .var_decl(_, target, type_ann, init_e, _):
            return _eval_ct_var_decl(
                file_id,
                ast_idx,
                sid,
                snode,
                target,
                type_ann,
                init_e,
                scope,
                interpret_runtime,
                loop_iter_idx,
                dm,
                diag,
                ctx,
                cf_ctx,
                last_val,
                first_err,
                early_ret,
            )
        case _:
            return _eval_ct_assert_and_leaf_stmts(
                file_id,
                ast_idx,
                sid,
                snode,
                scope,
                in_fn_body,
                interpret_runtime,
                loop_iter_idx,
                dm,
                diag,
                ctx,
                cf_ctx,
                last_val,
                first_err,
                early_ret,
            )


def eval_comptime_block(
    file_id: FileId,
    ast_idx: UInt32,
    stmts: List[StmtId],
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    in_fn_body: Bool = True,
    interpret_runtime: Bool = False,
    loop_iter_idx: Optional[UInt64] = None,
) -> ComptimeCFResult:
    """Evaluates statements in source order (`MOCO-5221`, `MOCO-5088`, conservative M3 safety).
    """
    var last_val = PValue.none_val()
    var first_err = DiagId.INVALID
    for si in range(len(stmts)):
        var sid = stmts[si]
        var snode = dm.files.asts[Int(ast_idx)].get_stmt(sid)
        var skind = snode.kind
        var early_ret = False
        var sr: ComptimeCFResult
        match skind:
            case .if_stmt(_, _, _) | .match_stmt(_, _, _) | .guard_stmt(
                _, _, _
            ) | .for_stmt(_, _, _, _, _) | .while_stmt(_, _, _) | .try_stmt(
                _, _, _, _
            ) | .with_stmt(
                _, _
            ):
                sr = _eval_ct_stmt_cf(
                    file_id,
                    ast_idx,
                    sid,
                    snode,
                    scope,
                    in_fn_body,
                    interpret_runtime,
                    loop_iter_idx,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    last_val,
                    first_err,
                    early_ret,
                )
            case _:
                sr = _eval_ct_stmt_decl_or_leaf(
                    file_id,
                    ast_idx,
                    sid,
                    snode,
                    scope,
                    in_fn_body,
                    interpret_runtime,
                    loop_iter_idx,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    last_val,
                    first_err,
                    early_ret,
                )
        if early_ret:
            return sr^
    if first_err.is_valid():
        return ComptimeCFResult.failed(first_err)
    return ComptimeCFResult.ok(last_val)


def process_comptime_cf_hooks(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    scope: ScopeId,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    in_fn_body: Bool = False,
) -> ComptimeCFResult:
    """Processes `ScopeBuilder.comptime_cf_hooks` for module/type scopes, selectively promoting taken arms.
    """
    var hooks_opt = dm.comptime_cf_hooks.get(scope)
    if not hooks_opt:
        return ComptimeCFResult.ok()
    var hooks = hooks_opt.value().copy()
    var last_res = ComptimeCFResult.ok()
    var all_promoted = List[DeclId]()
    var all_pruned = List[Int]()

    for hi in range(len(hooks)):
        var hook = hooks[hi].copy()
        var skind = dm.files.asts[Int(hook.ast_idx)].get_stmt(hook.stmt_id).kind
        match skind:
            case .if_stmt(arms_span, else_span, _):
                var ir = eval_comptime_if(
                    hook.file_id,
                    hook.ast_idx,
                    hook.stmt_id,
                    arms_span,
                    else_span,
                    hook.parent_scope,
                    hook.arm_scopes,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    in_fn_body=in_fn_body,
                    promote_to_parent=not in_fn_body,
                )
                if case .error_poisoned(_) = ir.outcome:
                    return ir^
                for pi in range(len(ir.promoted_decls)):
                    all_promoted.append(ir.promoted_decls[pi])
                for ai in range(len(ir.pruned_arms)):
                    all_pruned.append(ir.pruned_arms[ai])
                last_res = ir^
            case .match_stmt(subj, cases_span, _):
                var mr = eval_comptime_match(
                    hook.file_id,
                    hook.ast_idx,
                    hook.stmt_id,
                    subj,
                    cases_span,
                    hook.parent_scope,
                    hook.arm_scopes,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    in_fn_body=in_fn_body,
                    promote_to_parent=not in_fn_body,
                )
                if case .error_poisoned(_) = mr.outcome:
                    return mr^
                for pi in range(len(mr.promoted_decls)):
                    all_promoted.append(mr.promoted_decls[pi])
                for ai in range(len(mr.pruned_arms)):
                    all_pruned.append(mr.pruned_arms[ai])
                last_res = mr^
            case .guard_stmt(clauses_span, else_span, _):
                var escp = (
                    hook.arm_scopes[0] if len(hook.arm_scopes)
                    > 0 else hook.parent_scope
                )
                var gr = eval_comptime_guard(
                    hook.file_id,
                    hook.ast_idx,
                    hook.stmt_id,
                    clauses_span,
                    else_span,
                    hook.parent_scope,
                    escp,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    in_fn_body=in_fn_body,
                )
                if case .error_poisoned(_) = gr.outcome:
                    return gr^
                for pi in range(len(gr.promoted_decls)):
                    all_promoted.append(gr.promoted_decls[pi])
                for ai in range(len(gr.pruned_arms)):
                    all_pruned.append(gr.pruned_arms[ai])
                last_res = gr^
            case .for_stmt(tgt, it_e, bspan, espan, _):
                var lscp = (
                    hook.arm_scopes[0] if len(hook.arm_scopes)
                    > 0 else hook.parent_scope
                )
                var escp = (
                    hook.arm_scopes[1] if len(hook.arm_scopes)
                    > 1 else hook.parent_scope
                )
                var fr = eval_comptime_for(
                    hook.file_id,
                    hook.ast_idx,
                    hook.stmt_id,
                    tgt,
                    it_e,
                    bspan,
                    espan,
                    hook.parent_scope,
                    lscp,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    in_fn_body=in_fn_body,
                    else_scope=escp,
                )
                if case .error_poisoned(_) = fr.outcome:
                    return fr^
                for pi in range(len(fr.promoted_decls)):
                    all_promoted.append(fr.promoted_decls[pi])
                for ai in range(len(fr.pruned_arms)):
                    all_pruned.append(fr.pruned_arms[ai])
                last_res = fr^
            case _:
                pass

    last_res.promoted_decls = all_promoted^
    last_res.pruned_arms = all_pruned^
    return last_res^


def _check_source_fn_decl(
    fn_decl: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
):
    _ = _check_source_fn_decl_ret[_ComptimeCFDispatcher](
        fn_decl, dm, diag, ctx, cf_ctx
    )


def _check_promoted_decls(
    promoted: List[DeclId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
):
    for pi in range(len(promoted)):
        var pd = promoted[pi]
        if not dm.arenas.decls.is_valid_id(pd):
            continue
        var pe = dm.arenas.decls.get_entry(pd).copy()
        if pe.is_erroneous or pe.source_kind != DeclOriginSource.mojo_source:
            continue
        if pe.kind == DeclKind.alias_decl:
            if pd not in cf_ctx.memo.evaluated_decls:
                cf_ctx.memo.evaluated_decls.add(pd)
                _ = _eval_alias_decl_value(pd, dm, diag, ctx, cf_ctx, pe.span)
        elif pe.kind == DeclKind.fn_decl:
            _check_source_fn_decl(pd, dm, diag, ctx, cf_ctx)
        elif (
            pe.kind == DeclKind.struct_decl
            or pe.kind == DeclKind.enum_decl
            or pe.kind == DeclKind.union_decl
            or pe.kind == DeclKind.trait_decl
            or pe.kind == DeclKind.extension_decl
        ):
            _check_source_type_decl(pd, dm, diag, ctx, cf_ctx)


def _check_source_type_decl(
    type_decl: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
):
    if (
        type_decl in cf_ctx.memo.evaluated_decls
        or not dm.arenas.decls.is_valid_id(type_decl)
    ):
        return
    cf_ctx.memo.evaluated_decls.add(type_decl)
    var te = dm.arenas.decls.get_entry(type_decl).copy()
    if te.is_erroneous or te.source_kind != DeclOriginSource.mojo_source:
        return
    try:
        _ = dm.resolve_decl_signature(diag, type_decl, te.span)
        _ = dm.materialize_decl_body(diag, type_decl, te.span)
    except err:
        _ = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            te.span,
            String(err),
        )
        return
    var te_after = dm.arenas.decls.get_entry(type_decl).copy()
    if te_after.is_erroneous:
        return

    var tscope = dm.arenas.decls.get_signature(
        type_decl
    ).members_scope if dm.arenas.decls.has_signature(
        type_decl
    ) else ScopeId.INVALID

    if case .some(tref) = dm.decl_ast_ref.get(type_decl):
        var tfid = tref[0]
        var tsid = tref[1]
        if dm.files.has_file(tfid):
            var tast_idx = dm.files.entries[Int(tfid.raw)].ast_idx
            var tsk = dm.files.asts[Int(tast_idx)].get_stmt(tsid).kind
            if case .type_decl(td_idx) = tsk:
                var td = dm.files.asts[Int(tast_idx)].get_type_decl(td_idx)
                var td_scope = tscope if tscope.is_valid() else te_after.scope
                var sv_hdr_decl = dm.active_struct_header_decl
                dm.active_struct_header_decl = type_decl
                if td.target_expr.is_valid():
                    _ = _check_type_of_container_mat(
                        tfid,
                        tast_idx,
                        td.target_expr,
                        td_scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        td.span,
                    )
                    _ = _check_type_ann_struct_where[_ComptimeCFDispatcher](
                        tfid,
                        tast_idx,
                        td.target_expr,
                        td_scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        td.span,
                    )
                var tpv = dm.files.asts[Int(tast_idx)].view_params(td.params)
                var tparams = List[AstParamSpec](capacity=len(tpv))
                for tpi in range(len(tpv)):
                    tparams.append(tpv[tpi])
                var tp_fdepth = ctx.push_frame()
                var tp_saved_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
                var tp_saved_rt_types = cf_ctx.exec.runtime_arg_types.copy()
                for tpi in range(len(tparams)):
                    var psym = tparams[tpi].name_sym
                    if psym != 0 and psym != StringInterner.SYM_WILDCARD:
                        cf_ctx.exec.runtime_arg_syms.discard(psym)
                        _ = cf_ctx.exec.runtime_arg_types.pop(
                            psym, default=TypeId.INVALID
                        )
                        ctx.shadow_local(psym)
                for tpi in range(len(tparams)):
                    var tp = tparams[tpi]
                    var tpspan = tp.span if tp.span.file.is_valid() else td.span
                    if tp.type_expr.is_valid():
                        _ = _check_type_of_container_mat(
                            tfid,
                            tast_idx,
                            tp.type_expr,
                            td_scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            tpspan,
                        )
                        _ = _check_type_ann_struct_where[_ComptimeCFDispatcher](
                            tfid,
                            tast_idx,
                            tp.type_expr,
                            td_scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            tpspan,
                        )
                    if tp.default_expr.is_valid():
                        _ = _check_type_of_container_mat(
                            tfid,
                            tast_idx,
                            tp.default_expr,
                            td_scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            tpspan,
                        )
                        _ = _check_type_ann_struct_where[_ComptimeCFDispatcher](
                            tfid,
                            tast_idx,
                            tp.default_expr,
                            td_scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            tpspan,
                        )
                    if tp.ref_origin_expr.is_valid():
                        _ = _check_type_of_container_mat(
                            tfid,
                            tast_idx,
                            tp.ref_origin_expr,
                            td_scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            tpspan,
                        )
                cf_ctx.exec.runtime_arg_syms = tp_saved_rt_syms^
                cf_ctx.exec.runtime_arg_types = tp_saved_rt_types^
                ctx.pop_frame(tp_fdepth)
                var twv = dm.files.asts[Int(tast_idx)].view_constraints(
                    td.where_clauses
                )
                var twheres = List[AstConstraint](capacity=len(twv))
                for twi in range(len(twv)):
                    twheres.append(twv[twi])
                for twi in range(len(twheres)):
                    if twheres[twi].condition.is_valid():
                        var twspan = (
                            twheres[twi]
                            .span if twheres[twi]
                            .span.file.is_valid() else td.span
                        )
                        _ = _check_type_of_container_mat(
                            tfid,
                            tast_idx,
                            twheres[twi].condition,
                            td_scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            twspan,
                        )
                dm.active_struct_header_decl = sv_hdr_decl
                var bv = dm.files.asts[Int(tast_idx)].view_stmt_ids(td.body)
                var bstmts = List[StmtId](capacity=len(bv))
                for bi in range(len(bv)):
                    bstmts.append(bv[bi])
                for bi in range(len(bstmts)):
                    var st = dm.files.asts[Int(tast_idx)].get_stmt(bstmts[bi])
                    if case .var_decl(_, _, f_type_ann, _, _) = st.kind:
                        if f_type_ann.is_valid():
                            _ = _check_type_of_container_mat(
                                tfid,
                                tast_idx,
                                f_type_ann,
                                td_scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                st.span,
                            )
                            _ = _check_type_ann_struct_where[
                                _ComptimeCFDispatcher
                            ](
                                tfid,
                                tast_idx,
                                f_type_ann,
                                td_scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                st.span,
                            )
                    elif case .assert_stmt(c, m, is_ct) = st.kind:
                        if is_ct:
                            _ = eval_comptime_assert(
                                tfid,
                                tast_idx,
                                c,
                                m,
                                st.span,
                                tscope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                in_fn_body=False,
                            )

    if tscope.is_valid():
        var thook_res = process_comptime_cf_hooks(
            dm, diag, tscope, ctx, cf_ctx, in_fn_body=False
        )
        _check_promoted_decls(thook_res.promoted_decls, dm, diag, ctx, cf_ctx)

    if dm.arenas.decls.has_body(type_decl):
        var tbody = dm.arenas.decls.get_body(type_decl).copy()
        var members = List[DeclId]()
        var mv = dm.arenas.decls.decl_ids_view(tbody.child_decls)
        for mi in range(len(mv)):
            members.append(mv[mi])
        for mi in range(len(members)):
            var md = members[mi]
            var me = dm.arenas.decls.get_entry(md).copy()
            if (
                me.is_erroneous
                or me.source_kind != DeclOriginSource.mojo_source
            ):
                continue
            if me.kind == DeclKind.alias_decl:
                if md not in cf_ctx.memo.evaluated_decls:
                    var is_redef = False
                    if me.name_sym != 0 and me.scope.is_valid():
                        var ahits = dm.arenas.scopes.lookup_local(
                            me.scope, me.name_sym
                        )
                        for ahi in range(len(ahits)):
                            var cand = ahits[ahi]
                            if (
                                cand != md
                                and cand in cf_ctx.memo.evaluated_decls
                                and dm.arenas.decls.is_valid_id(cand)
                                and dm.arenas.decls.get_entry(cand).kind
                                == DeclKind.alias_decl
                            ):
                                var aname = String(
                                    dm.arenas.interner.resolve_ref(me.name_sym)
                                )
                                _ = ctx._emit_diag(
                                    diag,
                                    "invalid-redefinition",
                                    me.span,
                                    "invalid redefinition of '" + aname + "'",
                                )
                                is_redef = True
                                break
                    cf_ctx.memo.evaluated_decls.add(md)
                    if not is_redef:
                        _ = _eval_alias_decl_value(
                            md, dm, diag, ctx, cf_ctx, me.span
                        )
            elif me.kind == DeclKind.fn_decl:
                _check_source_fn_decl(md, dm, diag, ctx, cf_ctx)
            elif (
                me.kind == DeclKind.struct_decl
                or me.kind == DeclKind.enum_decl
                or me.kind == DeclKind.union_decl
                or me.kind == DeclKind.trait_decl
                or me.kind == DeclKind.extension_decl
            ):
                _check_source_type_decl(md, dm, diag, ctx, cf_ctx)


@inline(.never)
def _run_phase4_eval_file_decls(
    fdecl: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
):
    ctx.budget.steps_used = 0
    if not dm.arenas.decls.is_valid_id(fdecl):
        return
    var fe = dm.arenas.decls.get_entry(fdecl).copy()
    if fe.source_kind != DeclOriginSource.mojo_source or fe.is_erroneous:
        return
    if not dm.arenas.decls.has_body(fdecl):
        return
    var mscope = dm.arenas.decls.get_signature(
        fdecl
    ).members_scope if dm.arenas.decls.has_signature(fdecl) else ScopeId.INVALID
    if (
        not dm.arenas.std_symbols.mounted
        and fe.owner_module.is_valid()
        and mscope.is_valid()
    ):
        if case .some(mp_p4) = dm.pg.module_mounts.find(fe.owner_module):
            if (
                mp_p4 == "std"
                or mp_p4.startswith("std.")
                or mp_p4 == "builtin"
                or mp_p4.startswith("builtin.")
            ):
                dm.arenas.std_symbols.mounted = True
                dm.arenas.std_symbols.populate_from_scope(
                    mscope,
                    dm.arenas.scopes,
                    dm.arenas.decls,
                    dm.arenas.interner,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                )
    var body = dm.arenas.decls.get_body(fdecl).copy()
    var children = List[DeclId]()
    var ch_view = dm.arenas.decls.decl_ids_view(body.child_decls)
    for ci in range(len(ch_view)):
        children.append(ch_view[ci])

    # Check top-level comptime asserts in file AST
    var fid_opt = dm.pg.file_of_decl.get(fdecl)
    if fid_opt:
        var fid = fid_opt.value()
        if dm.files.has_file(fid):
            var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
            var top_stmts = dm.files.asts[Int(ast_idx)].view_stmt_ids(
                dm.files.asts[Int(ast_idx)].module_stmts
            )
            var top_list = List[StmtId](capacity=len(top_stmts))
            for si in range(len(top_stmts)):
                top_list.append(top_stmts[si])
            for si in range(len(top_list)):
                var st = dm.files.asts[Int(ast_idx)].get_stmt(top_list[si])
                if case .assert_stmt(c, m, is_ct) = st.kind:
                    if is_ct:
                        _ = eval_comptime_assert(
                            fid,
                            ast_idx,
                            c,
                            m,
                            st.span,
                            mscope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            in_fn_body=False,
                        )
                elif case .comptime_decl(cd_idx) = st.kind:
                    var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(
                        cd_idx
                    )
                    if cd.name_sym == 0 and cd.init_expr.is_valid():
                        var named_leaves = List[Tuple[UInt32, FileSpan]]()
                        _collect_ast_target_syms(
                            dm.files.asts[Int(ast_idx)],
                            cd.target_expr,
                            named_leaves,
                        )
                        var has_named = False
                        for li in range(len(named_leaves)):
                            if (
                                named_leaves[li][0] != 0
                                and named_leaves[li][0]
                                != StringInterner.SYM_WILDCARD
                            ):
                                has_named = True
                                break
                        if not has_named:
                            if case .some(terr) = (
                                _check_type_of_container_mat(
                                    fid,
                                    ast_idx,
                                    cd.init_expr,
                                    mscope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    cd.span if cd.span.file.is_valid() else st.span,
                                )
                            ):
                                _ = terr
                            else:
                                var ev = eval_comptime_ast_expr(
                                    fid,
                                    ast_idx,
                                    cd.init_expr,
                                    mscope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    require_comptime=True,
                                )
                                if ev.kind != EvalOutcomeKind.error_poisoned:
                                    var unpacked = List[
                                        Tuple[UInt32, FileSpan, PValue]
                                    ]()
                                    _ = _unpack_ast_target_pvalue(
                                        ast_idx,
                                        cd.target_expr,
                                        ev.value,
                                        cd.span,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                        unpacked,
                                        emit_div_zero_error=True,
                                    )

    # Evaluate module-level comptime aliases in order
    for ci in range(len(children)):
        var cd = children[ci]
        var ce = dm.arenas.decls.get_entry(cd).copy()
        if ce.is_erroneous or ce.source_kind != DeclOriginSource.mojo_source:
            continue
        if ce.kind == DeclKind.alias_decl:
            if cd not in cf_ctx.memo.evaluated_decls:
                var is_redef = False
                if ce.name_sym != 0 and ce.scope.is_valid():
                    var ahits = dm.arenas.scopes.lookup_local(
                        ce.scope, ce.name_sym
                    )
                    for ahi in range(len(ahits)):
                        var cand = ahits[ahi]
                        if (
                            cand != cd
                            and cand in cf_ctx.memo.evaluated_decls
                            and dm.arenas.decls.is_valid_id(cand)
                            and dm.arenas.decls.get_entry(cand).kind
                            == DeclKind.alias_decl
                        ):
                            var aname = String(
                                dm.arenas.interner.resolve_ref(ce.name_sym)
                            )
                            _ = ctx._emit_diag(
                                diag,
                                "invalid-redefinition",
                                ce.span,
                                "invalid redefinition of '" + aname + "'",
                            )
                            is_redef = True
                            break
                cf_ctx.memo.evaluated_decls.add(cd)
                if not is_redef:
                    _ = _eval_alias_decl_value(
                        cd, dm, diag, ctx, cf_ctx, ce.span
                    )

    # Process module-level comptime_cf_hooks (comptime if/match/for at module scope)
    if mscope.is_valid():
        var mhook_res = process_comptime_cf_hooks(
            dm, diag, mscope, ctx, cf_ctx, in_fn_body=False
        )
        _check_promoted_decls(mhook_res.promoted_decls, dm, diag, ctx, cf_ctx)

    # Check type decl hooks/aliases and all source function/method bodies
    for ci in range(len(children)):
        var cd = children[ci]
        var ce = dm.arenas.decls.get_entry(cd).copy()
        if ce.is_erroneous or ce.source_kind != DeclOriginSource.mojo_source:
            continue
        if ce.kind == DeclKind.fn_decl:
            ctx.budget.steps_used = 0
            _check_source_fn_decl(cd, dm, diag, ctx, cf_ctx)
        elif (
            ce.kind == DeclKind.struct_decl
            or ce.kind == DeclKind.enum_decl
            or ce.kind == DeclKind.union_decl
            or ce.kind == DeclKind.trait_decl
            or ce.kind == DeclKind.extension_decl
        ):
            ctx.budget.steps_used = 0
            _check_source_type_decl(cd, dm, diag, ctx, cf_ctx)


def run_phase4_comptime_pass_with_summary(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    source_file_decls: List[DeclId],
    defines_list: List[String],
    loop_unroll_warn_threshold: UInt64,
    allow_comptime_ffi: Bool = False,
    interpreter_libs: List[String] = List[String](),
    phase3_completed: Bool = False,
    var phase3_poisoned_exprs: Set[UInt64] = Set[UInt64](),
    var phase3_handled_assign_exprs: Set[UInt64] = Set[UInt64](),
    target_triple: String = String(""),
    strict_target_asserts: Bool = False,
    ffi_policy: ComptimeFFIPolicy = ComptimeFFIPolicy.cli_opt_in_typed,
) -> Phase4Summary:
    """Phase 4 pass over target `.mojo_source` files returning `Phase4Summary` (G2/R15).
    """
    var budget = EvalBudget.default_checker()
    budget.loop_unroll_warn_threshold = loop_unroll_warn_threshold
    var defines = DefinesTable()
    for i in range(len(defines_list)):
        defines.parse_cli_define(defines_list[i])
    var target: TargetDescriptor
    if target_triple.byte_length() > 0:
        if case .some(parsed_t) = TargetDescriptor.from_triple(target_triple):
            target = parsed_t.copy()
        else:
            target = _get_host_target_descriptor()
    else:
        target = _get_host_target_descriptor()
    var ctx = EvalContext(budget^, WhereAssumptionSet.empty())
    var cf_ctx = ComptimeCFContext(
        defines^,
        target^,
        allow_comptime_ffi,
        interpreter_libs.copy(),
        phase3_completed,
        phase3_poisoned_exprs^,
        phase3_handled_assign_exprs^,
        strict_target_asserts,
        ffi_policy,
    )

    for fi in range(len(source_file_decls)):
        _run_phase4_eval_file_decls(
            source_file_decls[fi], dm, diag, ctx, cf_ctx
        )
    var deferred_mlir = dm.deferred_mlir_type_checks.copy()
    dm.deferred_mlir_type_checks.clear()
    for di in range(len(deferred_mlir)):
        var d_item = deferred_mlir[di]
        var d_fid = d_item[0]
        var d_ast_idx = d_item[1]
        var d_eid = d_item[2]
        var d_scope = d_item[3]
        var d_key = (UInt64(d_fid.raw) << 32) | UInt64(d_eid.raw)
        if d_key not in cf_ctx.memo.checked_mlir_exprs:
            _ = eval_comptime_ast_expr(
                d_fid,
                d_ast_idx,
                d_eid,
                d_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
                is_unevaluated=False,
            )

    # Emit deduplicated `E-ORIGIN-EQ-COMPTIME-IF` once cleanly in Phase 4 (`07` §2.2),
    # preferring tighter inner spans over overlapping outer condition spans (`F1`).
    var emitted_oeq = Set[Tuple[UInt32, UInt32, UInt32]]()
    var final_oeq_hits = List[FileSpan]()
    for hi in range(len(cf_ctx.summary.origin_eq_in_comptime_cf)):
        var sp = cf_ctx.summary.origin_eq_in_comptime_cf[hi]
        var key = (sp.file.raw, sp.start_byte, sp.end_byte)
        if key in emitted_oeq:
            continue
        var overlaps_existing = False
        for ei in range(len(final_oeq_hits)):
            var ex = final_oeq_hits[ei]
            if (
                ex.file == sp.file
                and sp.start_byte <= ex.end_byte
                and ex.start_byte <= sp.end_byte
            ):
                # Keep the tighter span when one contains the other
                if (sp.end_byte - sp.start_byte) < (
                    ex.end_byte - ex.start_byte
                ):
                    final_oeq_hits[ei] = sp
                overlaps_existing = True
                break
        if overlaps_existing:
            continue
        emitted_oeq.add(key)
        final_oeq_hits.append(sp)
    for hi in range(len(final_oeq_hits)):
        _ = diag.emit(
            "E-ORIGIN-EQ-COMPTIME-IF",
            final_oeq_hits[hi],
            "origin equality may only be tested in 'where' clauses",
        )

    var p4_summary = Phase4Summary()
    p4_summary.pruned_stmt_arms = cf_ctx.summary.pruned_stmt_arms.copy()
    p4_summary.taken_stmt_arm = cf_ctx.summary.taken_stmt_arm.copy()
    p4_summary.comptime_if_uncond_arm = (
        cf_ctx.summary.comptime_if_uncond_arm.copy()
    )
    p4_summary.comptime_guard_verdicts = (
        cf_ctx.summary.comptime_guard_verdicts.copy()
    )
    p4_summary.diverged_comptime_asserts = (
        cf_ctx.summary.diverged_comptime_asserts.copy()
    )
    p4_summary.comptime_for_trip_counts = (
        cf_ctx.summary.comptime_for_trip_counts.copy()
    )
    p4_summary.origin_eq_in_comptime_cf = final_oeq_hits^
    return p4_summary^


def run_phase4_comptime_pass(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    source_file_decls: List[DeclId],
    defines_list: List[String],
    loop_unroll_warn_threshold: UInt64,
    allow_comptime_ffi: Bool = False,
    interpreter_libs: List[String] = List[String](),
    phase3_completed: Bool = False,
    var phase3_poisoned_exprs: Set[UInt64] = Set[UInt64](),
    var phase3_handled_assign_exprs: Set[UInt64] = Set[UInt64](),
    target_triple: String = String(""),
    strict_target_asserts: Bool = False,
    ffi_policy: ComptimeFFIPolicy = ComptimeFFIPolicy.cli_opt_in_typed,
):
    """Compatibility wrapper discarding `Phase4Summary` (avoids unused-value warnings).
    """
    _ = run_phase4_comptime_pass_with_summary(
        dm,
        diag,
        source_file_decls,
        defines_list,
        loop_unroll_warn_threshold,
        allow_comptime_ffi,
        interpreter_libs,
        phase3_completed,
        phase3_poisoned_exprs^,
        phase3_handled_assign_exprs^,
        target_triple,
        strict_target_asserts,
        ffi_policy,
    )
