"""Phase 4 DAG frame types, alias startup helpers, and eval_expr step handlers."""

from std.collections import (
    ImmSpan,
    List,
    Optional,
)
from mo_check.diag.engine import DiagnosticEngine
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
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.std_symbols import (
    StdSymbolKind,
    StdSymbols,
)
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
    ReflectOpKind,
)
from mo_check.ir.types import (
    TypeKind,
    parse_mlir_attr_struct_int_val,
    parse_mlir_attr_type_and_val,
    resolve_mlir_primitive_type,
)
from mo_check.loader.bridge_ast_helpers import (
    _try_build_self_trait_assoc_projection,
)
from mo_check.loader.bridge_origins import (
    _named_origin_const_impl,
    _origin_mut_opt,
    extract_origin_from_pvalue,
    intern_origin_union_poc,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstCallArg,
    AstParamSpec,
    AstUnaryOp,
)
from .assumptions import (
    AssumptionGuard,
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    SpecToken,
)
from .stage1_fold import _pvalue_to_param_expr
from .variadics import (
    eval_reflect_query,
    sizeof_alignof_type_with_ctx,
)
from .comptime_core import (
    ComptimeCFContext,
    ComptimeEvalDispatch,
    _is_scalar_float_type,
    _lookup_failed_ct_decl,
    _lookup_self_attr_hits,
    _lookup_std_decl_by_name,
    _make_self_fn_gen_pval,
    _prune_spec_failed_ct_decls,
    _record_failed_ct_decl,
    _record_opaque_rt_expr,
    _unwrap_import_decl,
    _unwrap_ref_and_canon,
)
from .comptime_source_alias import (
    is_self_bound_to_concrete_impl_for_trait_scope,
)
from .comptime_params_where import _check_type_ann_struct_where
from .comptime_type_resolve import (
    _lookup_lexical_cf,
    _lookup_with_wildcards_cf,
    _resolve_type_of_expr,
)
from .comptime_param_lists import (
    _eval_param_list_member_op,
    _is_param_list_member_op_name,
    _is_param_list_static_op_name,
    _unwrap_param_list_pvalue,
)
from .comptime_mat_scan import _scan_type_ann_runtime_params
from .comptime_ast_leaf_calls import (
    _advance_fn_type_dag_idx,
    _eval_comptime_ast_expr_fallback,
    _finish_fn_type_dag_from_vals,
    _prepare_fn_type_dag_exprs,
    _remove_active_alias_inst_key,
)
from .comptime_ast_leaf import _eval_comptime_ast_expr_leaf


def _unwrap_import_decl_fast_dag(dm: DeclMaterializer, d: DeclId) -> DeclId:
    var cur = d
    for _ in range(8):
        if not dm.arenas.decls.is_valid_id(cur):
            return cur
        if dm.arenas.decls.get_entry(cur).kind != DeclKind.import_decl:
            return cur
        if case .some(nxt) = dm.import_resolved_target.find(cur):
            if nxt == cur or not nxt.is_valid():
                return cur
            cur = nxt
        else:
            return cur
    return cur


enum _AstDagFrameKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case eval_expr
    case sub_after_base
    case sub_list_idx_finish
    case sub_plist_idx_finish
    case sub_struct_collect
    case sub_alias_collect
    case alias_inst_finish
    case alias_nonparam_finish
    case attr_after_base
    case attr_alias_finish
    case if_after_cond
    case if_select_after_then
    case if_select_after_else
    case unary_finish
    case restore_in_comptime
    case bin_assign_finish
    case bin_aug_after_lhs
    case bin_aug_after_rhs
    case bin_bool_after_lhs
    case bin_bool_after_rhs
    case bin_after_lhs
    case bin_after_rhs
    case seq_lit_collect
    case fn_type_collect


struct _AstDagFrame(Copyable, Deinitable, Movable):
    var kind: _AstDagFrameKind
    var file_id: FileId
    var ast_idx: UInt32
    var expr_id: ExprId
    var expr_id_2: ExprId
    var expr_id_3: ExprId
    var sub_span: SliceSpan
    var scope: ScopeId
    var eff_site: FileSpan
    var require_comptime: Bool
    var is_unevaluated: Bool
    var idx: Int
    var sym: UInt32
    var decl_id: DeclId
    var type_id: TypeId
    var saved_int: Int
    var saved_u64: UInt64
    var saved_u64_2: UInt64
    var saved_u64_3: UInt64
    var saved_bool: Bool
    var saved_bool_2: Bool
    var uop: AstUnaryOp
    var bop: AstBinaryOp
    var snap_diag_rec: Int
    var snap_def_err: Int
    var snap_assump_ver: UInt64
    var snap_opaque: UInt64
    var snap_spec_len: Int
    var snap_spec_buf: Int
    var saved_val: PValue
    var exprs: List[ExprId]
    var call_args: List[AstCallArg]
    var kws: List[UInt32]
    var bools: List[Bool]
    var vals: List[PValue]
    var pes: List[ParamExprId]
    var kw_vals: List[Tuple[UInt32, PValue]]
    var types: List[TypeId]
    var spec_tok: SpecToken
    var assump_guard: AssumptionGuard

    def __init__(out self, kind: _AstDagFrameKind):
        self.kind = kind
        self.file_id = FileId.INVALID
        self.ast_idx = 0
        self.expr_id = ExprId.INVALID
        self.expr_id_2 = ExprId.INVALID
        self.expr_id_3 = ExprId.INVALID
        self.sub_span = SliceSpan.EMPTY
        self.scope = ScopeId.INVALID
        self.eff_site = FileSpan.INVALID
        self.require_comptime = False
        self.is_unevaluated = False
        self.idx = 0
        self.sym = 0
        self.decl_id = DeclId.INVALID
        self.type_id = TypeId.INVALID
        self.saved_int = 0
        self.saved_u64 = 0
        self.saved_u64_2 = 0
        self.saved_u64_3 = 0
        self.saved_bool = False
        self.saved_bool_2 = False
        self.uop = AstUnaryOp.pos
        self.bop = AstBinaryOp.add
        self.snap_diag_rec = 0
        self.snap_def_err = 0
        self.snap_assump_ver = 0
        self.snap_opaque = 0
        self.snap_spec_len = 0
        self.snap_spec_buf = 0
        self.saved_val = PValue.none_val()
        self.exprs = List[ExprId]()
        self.call_args = List[AstCallArg]()
        self.kws = List[UInt32]()
        self.bools = List[Bool]()
        self.vals = List[PValue]()
        self.pes = List[ParamExprId]()
        self.kw_vals = List[Tuple[UInt32, PValue]]()
        self.types = List[TypeId]()
        self.spec_tok = SpecToken(0)
        self.assump_guard = AssumptionGuard(0)

    @staticmethod
    def eval_expr(
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        require_comptime: Bool,
        is_unevaluated: Bool,
    ) -> Self:
        var f = Self(_AstDagFrameKind.eval_expr)
        f.file_id = file_id
        f.ast_idx = ast_idx
        f.expr_id = expr_id
        f.scope = scope
        f.require_comptime = require_comptime
        f.is_unevaluated = is_unevaluated
        return f^


def _unwind_ast_dag_frame(
    uf: _AstDagFrame,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    poison_diag: DiagId = DiagId.INVALID,
):
    match uf.kind:
        case .alias_inst_finish:
            _remove_active_alias_inst_key(
                cf_ctx, uf.saved_u64_2, uf.decl_id, UInt64(uf.sym), uf.vals
            )
            ctx.pop_frame(uf.saved_int)
        case .alias_nonparam_finish:
            cf_ctx.leave_ct_decl(uf.decl_id, uf.saved_u64)
            if uf.saved_u64 == 0:
                cf_ctx.recursion.last_failed_alias_chain.append(uf.decl_id)
                _record_failed_ct_decl(uf.decl_id, poison_diag, ctx, cf_ctx)
        case .attr_alias_finish:
            ctx.pop_frame(uf.saved_int)
        case .bin_bool_after_rhs:
            ctx.pop_assumption_scope(uf.assump_guard)
        case .if_select_after_then | .if_select_after_else:
            ctx.pop_assumption_scope(uf.assump_guard)
            ctx.end_speculative_diags(uf.spec_tok, diag, commit=False)
            _prune_spec_failed_ct_decls(len(ctx.active_spec_stack), cf_ctx)
        case .restore_in_comptime:
            cf_ctx.exec.in_comptime_expr = uf.saved_bool
        case .fn_type_collect:
            if uf.saved_int >= 0:
                ctx.pop_frame(uf.saved_int)
        case _:
            pass


def _unwind_ast_dag_stack(
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    poison_diag: DiagId = DiagId.INVALID,
):
    while len(stack) > 0:
        var uf = stack.pop()
        _unwind_ast_dag_frame(uf, dm, diag, ctx, cf_ctx, poison_diag)


def _dag_check_generic_alias_sig[
    H: ComptimeEvalDispatch
](
    decl_id: DeclId,
    sig: DeclSignature,
    e_after: DeclEntry,
    span: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> Optional[DiagId]:
    if decl_id in cf_ctx.memo.checked_generic_alias_sigs:
        return None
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
                    if case .some(e) = H.check_type_of_container_mat(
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
                    if case .some(e) = _scan_type_ann_runtime_params[H](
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
                    if case .some(e) = _check_type_ann_struct_where[H](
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
                    if case .some(e) = H.check_type_of_container_mat(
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
                    if case .some(e) = _scan_type_ann_runtime_params[H](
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
                    if case .some(e) = _check_type_ann_struct_where[H](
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
                if case .some(e) = H.check_type_of_container_mat(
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
                elif case .some(e) = _scan_type_ann_runtime_params[H](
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
                elif case .some(e) = _check_type_ann_struct_where[H](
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
                return param_err
    return None


def _abstract_trait_assoc_fallback_pval(
    mut dm: DeclMaterializer, decl_id: DeclId, e_after: DeclEntry
) -> PValue:
    """Returns `PValue.type_val(type_projection(...))` for an abstract or
    defaulted trait associated type alias (matching Phase 2 `decl_bridge` and
    Phase 3 `infer_attr_sub`), or a symbolic `param_decl_ref` for value aliases.
    """
    if (
        dm.arenas.decls.is_valid_id(e_after.parent_decl)
        and dm.arenas.decls.get_entry(e_after.parent_decl).kind
        == DeclKind.trait_decl
    ):
        var msig_tid = dm.arenas.decls.get_signature(decl_id).type_id if (
            dm.arenas.decls.has_signature(decl_id)
        ) else TypeId.INVALID
        var is_assoc_type_tr = not msig_tid.is_valid()
        if msig_tid.is_valid():
            var msc = dm.arenas.types.resolve_canonical(msig_tid)
            if msc.is_valid() and Int(msc.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(msc).kind:
                    case (
                        .trait_type(_)
                        | .trait_intersection(_)
                        | .some_trait(_)
                        | .meta_type(_)
                        | .type_type()
                    ):
                        is_assoc_type_tr = True
                    case _:
                        pass
        if is_assoc_type_tr:
            if case .some(proj_tid) = _try_build_self_trait_assoc_projection(
                dm.arenas, dm.files, dm.decl_ast_ref, decl_id, e_after, msig_tid
            ):
                return PValue.type_val(proj_tid)
    return PValue.symbolic_param_expr(
        dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(decl_id, dm.arenas.types.type_type())
        )
    )


def _dag_try_start_alias_decl[
    H: ComptimeEvalDispatch
](
    cand_decl: DeclId,
    span: FileSpan,
    bind_result: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut stack: List[_AstDagFrame],
    mut last_res: EvalResult,
) -> Bool:
    """Starts non-recursive evaluation of `alias_decl`. Returns `False` if error_poisoned was set in `last_res`.
    """
    var decl_id = _unwrap_import_decl(dm, diag, cand_decl, span)
    var fdid_cached = _lookup_failed_ct_decl(decl_id, dm, diag, ctx, cf_ctx)
    if fdid_cached.is_valid():
        last_res = EvalResult.failed(fdid_cached)
        return False
    if (
        not dm.arenas.decls.is_valid_id(decl_id)
        or dm.arenas.decls.get_entry(decl_id).kind != DeclKind.alias_decl
    ):
        last_res = EvalResult.ok(PValue.none_val())
        return True
    var entry = dm.arenas.decls.get_entry(decl_id).copy()
    if entry.is_erroneous:
        last_res = EvalResult.failed(entry.primary_diag)
        return False
    if entry.source_kind != DeclOriginSource.mojo_source:
        last_res = H.eval_alias_decl_value(
            decl_id, dm, diag, ctx, cf_ctx, span, bind_result=bind_result
        )
        return last_res.kind != EvalOutcomeKind.error_poisoned
    var mkey = cf_ctx.active_member_ct_key(decl_id, ctx, bind_result)
    if cf_ctx.is_ct_decl_active(decl_id, mkey):
        var did = ctx._emit_diag(
            diag,
            "recursive-decl-cycle",
            span,
            "cyclic comptime declaration reference",
        )
        last_res = EvalResult.failed(did)
        return False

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
        last_res = EvalResult.failed(did)
        return False

    var e_after = dm.arenas.decls.get_entry(decl_id).copy()
    if e_after.is_erroneous:
        cf_ctx.leave_ct_decl(decl_id, mkey)
        last_res = EvalResult.failed(e_after.primary_diag)
        return False

    if dm.arenas.decls.has_signature(decl_id):
        var sig = dm.arenas.decls.get_signature(decl_id).copy()
        if not sig.param_decls.is_empty():
            if case .some(perr) = _dag_check_generic_alias_sig[H](
                decl_id, sig, e_after, span, dm, diag, ctx, cf_ctx
            ):
                cf_ctx.leave_ct_decl(decl_id, mkey)
                last_res = EvalResult.failed(perr)
                return False
            cf_ctx.leave_ct_decl(decl_id, mkey)
            last_res = EvalResult.ok(
                PValue.generator_val(decl_id, SliceSpan.EMPTY)
            )
            return True

    var ref_opt = dm.decl_ast_ref.get(decl_id)
    if ref_opt:
        var ref_info = ref_opt.value()
        var fid = ref_info[0]
        var sid = ref_info[1]
        var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
        if case .comptime_decl(cd_idx) = (
            dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
        ):
            var cd_idx_val = Int(cd_idx)
            var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
            var cd_span = cd.span if cd.span.file.is_valid() else span
            var cd_init_expr = cd.init_expr
            if cd.type_ann.is_valid():
                if case .some(terr) = H.check_type_of_container_mat(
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
                    last_res = EvalResult.failed(terr)
                    return False
                if case .some(werr) = _check_type_ann_struct_where[H](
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
                    last_res = EvalResult.failed(werr)
                    return False
            var is_abstract_trait_default = (
                cd.type_ann.is_valid()
                and dm.arenas.decls.is_valid_id(e_after.parent_decl)
                and dm.arenas.decls.get_entry(e_after.parent_decl).kind
                == DeclKind.trait_decl
                and not is_self_bound_to_concrete_impl_for_trait_scope(
                    dm, ctx, e_after.scope
                )
            )
            if cd_init_expr.is_valid() and not is_abstract_trait_default:
                if case .some(terr) = H.check_type_of_container_mat(
                    fid,
                    ast_idx,
                    cd_init_expr,
                    e_after.scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    cd_span,
                ):
                    cf_ctx.leave_ct_decl(decl_id, mkey)
                    last_res = EvalResult.failed(terr)
                    return False
                var af = _AstDagFrame(_AstDagFrameKind.alias_nonparam_finish)
                af.decl_id = decl_id
                af.file_id = fid
                af.ast_idx = ast_idx
                af.scope = e_after.scope
                af.eff_site = cd_span
                af.saved_int = cd_idx_val
                af.saved_bool = bind_result
                af.saved_u64 = mkey
                stack.append(af^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        fid,
                        ast_idx,
                        cd_init_expr,
                        e_after.scope,
                        require_comptime=True,
                        is_unevaluated=False,
                    )
                )
                return True

    cf_ctx.leave_ct_decl(decl_id, mkey)
    last_res = EvalResult.ok(
        _abstract_trait_assoc_fallback_pval(dm, decl_id, e_after)
    )
    return True


@inline(.never)
def _dag_eval_expr_seq_lit[
    H: ComptimeEvalDispatch
](
    f_id: FileId,
    a_idx: UInt32,
    cur: ExprId,
    f_scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    var node = dm.files.asts[Int(a_idx)].get_expr(cur)
    match node.kind:
        case .tuple_lit(espan):
            var ev = dm.files.asts[Int(a_idx)].view_expr_ids(espan)
            var exprs = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                exprs.append(ev[i])
            if len(exprs) == 0:
                var tup_tid = dm.arenas.types.intern(
                    TypeKind.tuple_type(
                        dm.arenas.types.intern_type_slice(
                            ImmSpan(List[TypeId]())
                        )
                    )
                )
                last_res = EvalResult.ok(
                    PValue.param_list_val(
                        tup_tid,
                        dm.arenas.param_exprs.push_args(
                            ImmSpan(List[ParamExprId]())
                        ),
                    )
                )
            else:
                var sf = _AstDagFrame(_AstDagFrameKind.seq_lit_collect)
                sf.file_id = f_id
                sf.ast_idx = a_idx
                sf.scope = f_scope
                sf.eff_site = eff_site
                sf.require_comptime = f_req
                sf.is_unevaluated = f_uneval
                sf.saved_bool = False
                sf.idx = 0
                sf.exprs = exprs.copy()
                var first_e = exprs[0]
                stack.append(sf^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id,
                        a_idx,
                        first_e,
                        f_scope,
                        f_req,
                        f_uneval,
                    )
                )

        case .list_lit(espan):
            var ev = dm.files.asts[Int(a_idx)].view_expr_ids(espan)
            var exprs = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                exprs.append(ev[i])
            if len(exprs) == 0:
                var elem0_tid = dm.arenas.types.type_type()
                var sz_pe = dm.arenas.param_exprs.make_int(Int64(0), int_tid)
                var arr_tid: TypeId
                if case .some(arr_decl) = _lookup_std_decl_by_name(
                    "Array", f_scope, dm, diag, eff_site
                ):
                    var elem0_pe = dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.type_val(elem0_tid))
                    )
                    var arr_args: List[ParamExprId] = [
                        elem0_pe,
                        sz_pe,
                    ]
                    arr_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(
                            arr_decl,
                            dm.arenas.types.intern_param_slice(
                                ImmSpan(arr_args)
                            ),
                        )
                    )
                else:
                    arr_tid = dm.arenas.types.intern(
                        TypeKind.pop_array_type(sz_pe, elem0_tid)
                    )
                last_res = EvalResult.ok(
                    PValue.param_list_val(
                        arr_tid,
                        dm.arenas.param_exprs.push_args(
                            ImmSpan(List[ParamExprId]())
                        ),
                    )
                )
            else:
                var sf = _AstDagFrame(_AstDagFrameKind.seq_lit_collect)
                sf.file_id = f_id
                sf.ast_idx = a_idx
                sf.scope = f_scope
                sf.eff_site = eff_site
                sf.require_comptime = f_req
                sf.is_unevaluated = f_uneval
                sf.saved_bool = True
                sf.idx = 0
                sf.exprs = exprs.copy()
                var first_e = exprs[0]
                stack.append(sf^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id,
                        a_idx,
                        first_e,
                        f_scope,
                        f_req,
                        f_uneval,
                    )
                )

        case _:
            pass


@inline(.never)
def _dag_eval_expr_decl_ref_lookup[
    H: ComptimeEvalDispatch
](
    sym: UInt32,
    f_scope: ScopeId,
    eff_site: FileSpan,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut hits: List[DeclId],
    mut done: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    var sym_id: UInt32 = sym
    if (
        sym_id == StringInterner.SYM_SELF_TYPE
        and cf_ctx.exec.self_override_type.is_valid()
        and f_scope == cf_ctx.exec.self_override_match_scope
    ):
        last_res = EvalResult.ok(
            PValue.type_val(cf_ctx.exec.self_override_type)
        )
        done = True
        early_ret = False
        return EvalResult.ok(PValue.none_val())
    var cyc_err = DiagId.INVALID
    if len(cf_ctx.recursion.active_ct_decls) > 0:
        var act_hits = _lookup_lexical_cf(dm, cf_ctx, f_scope, sym_id)
        for ahi in range(len(act_hits)):
            var act_d = _unwrap_import_decl(dm, diag, act_hits[ahi], eff_site)
            if act_d in cf_ctx.recursion.active_ct_decls:
                var vname = String(dm.arenas.interner.resolve_ref(sym_id))
                cyc_err = ctx._emit_diag(
                    diag,
                    "recursive-decl-cycle",
                    eff_site,
                    "attempt to resolve a recursive reference to declaration '"
                    + vname
                    + "'",
                )
                break
    if cyc_err.is_valid():
        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
        return EvalResult.failed(cyc_err)
    if case .some(lv) = ctx.lookup_local(sym):
        last_res = EvalResult.ok(lv)
        done = True
        early_ret = False
        return EvalResult.ok(PValue.none_val())
    if (
        sym_id in cf_ctx.exec.runtime_arg_syms
        and sym_id not in cf_ctx.exec.variadic_pack_syms
    ):
        if f_req and not f_uneval:
            var vname = String(dm.arenas.interner.resolve_ref(sym_id))
            var did = ctx._emit_diag(
                diag,
                "non-comptime-value-in-comptime",
                eff_site,
                "non-comptime value '"
                + vname
                + "' cannot be used in comptime expression",
            )
            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
            return EvalResult.failed(did)
        var rt_tid = cf_ctx.exec.runtime_arg_types.find(sym_id).or_else(
            TypeId.INVALID
        )
        last_res = EvalResult.ok(
            _record_opaque_rt_expr(dm, cf_ctx, True, rt_tid)
        )
        done = True
        early_ret = False
        return EvalResult.ok(PValue.none_val())
    if f_req and not f_uneval and sym_id in cf_ctx.exec.runtime_arg_syms:
        var vname = String(dm.arenas.interner.resolve_ref(sym_id))
        var did = ctx._emit_diag(
            diag,
            "non-comptime-value-in-comptime",
            eff_site,
            "non-comptime value '"
            + vname
            + "' cannot be used in comptime expression",
        )
        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
        return EvalResult.failed(did)
    try:
        hits = _lookup_with_wildcards_cf(
            dm, diag, cf_ctx, f_scope, sym_id, eff_site
        )
    except err:
        var did = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            eff_site,
            String(err),
        )
        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
        return EvalResult.failed(did)
    if len(hits) == 0:
        hits = dm.lookup_prelude_symbol(diag, sym_id)
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_eval_expr_decl_ref_hit[
    H: ComptimeEvalDispatch
](
    sym: UInt32,
    f_id: FileId,
    a_idx: UInt32,
    cur: ExprId,
    f_scope: ScopeId,
    eff_site: FileSpan,
    f_req: Bool,
    f_uneval: Bool,
    hits: List[DeclId],
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    var sym_id: UInt32 = sym
    var handled_decl = False
    if len(hits) > 0:
        var d = _unwrap_import_decl(dm, diag, hits[0], eff_site)
        var e = dm.arenas.decls.get_entry(d).copy()
        if e.is_erroneous:
            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
            return EvalResult.failed(e.primary_diag)
        if case .some(dv) = ctx.lookup_decl(d):
            last_res = EvalResult.ok(dv)
            handled_decl = True
        elif e.kind == DeclKind.alias_decl:
            if (
                dm.is_std_package_decl(d)
                and dm.arenas.decls.get_param_specs(d).is_empty()
            ):
                if case .some(std_oid_d) = _named_origin_const_impl(
                    dm.arenas, e.name_sym
                ):
                    last_res = EvalResult.ok(PValue.origin_val(std_oid_d))
                    handled_decl = True
            if not handled_decl:
                if not _dag_try_start_alias_decl[H](
                    d,
                    eff_site,
                    True,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    stack,
                    last_res,
                ):
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return last_res.copy()
                handled_decl = True
        elif e.kind == DeclKind.param_decl:
            var ptid = dm.arenas.decls.get_signature(
                d
            ).type_id if dm.arenas.decls.has_signature(
                d
            ) else dm.arenas.types.type_type()
            if _is_scalar_float_type(ptid, dm, diag, eff_site):
                dm.arenas.param_exprs.mark_may_be_float_type(ptid)
            last_res = EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(d, ptid)
                    )
                )
            )
            handled_decl = True
        elif e.kind == DeclKind.var_decl:
            if f_req and not f_uneval:
                var vname = String(dm.arenas.interner.resolve_ref(sym))
                var did = ctx._emit_diag(
                    diag,
                    "non-comptime-value-in-comptime",
                    eff_site,
                    "non-comptime value '"
                    + vname
                    + "' cannot be used in comptime expression",
                )
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return EvalResult.failed(did)
            last_res = EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(
                            d, dm.arenas.types.type_type()
                        )
                    )
                )
            )
            handled_decl = True
        elif (
            e.kind == DeclKind.package_decl
            or e.kind == DeclKind.file_module_decl
            or (
                e.kind == DeclKind.import_decl
                and d in dm.import_resolved_module
            )
        ):
            try:
                _ = dm.resolve_decl_signature(diag, d, eff_site)
            except err:
                var did = ctx._emit_diag(
                    diag,
                    "decl-materialization-error",
                    eff_site,
                    String(err),
                )
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return EvalResult.failed(did)
            var mtid = dm.arenas.decls.get_signature(
                d
            ).type_id if dm.arenas.decls.has_signature(
                d
            ) else dm.arenas.types.type_type()
            last_res = EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(d, mtid)
                    )
                )
            )
            handled_decl = True
        elif (
            e.kind == DeclKind.struct_decl
            or e.kind == DeclKind.enum_decl
            or e.kind == DeclKind.union_decl
            or e.kind == DeclKind.trait_decl
        ):
            try:
                var tr = dm._resolve_expr_for_cycles_and_type(
                    diag,
                    f_id,
                    a_idx,
                    cur,
                    f_scope,
                    eff_site,
                )
                if tr[1]:
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return EvalResult.failed(tr[1].value())
                if tr[0]:
                    last_res = EvalResult.ok(PValue.type_val(tr[0].value()))
                    handled_decl = True
            except err:
                var did = ctx._emit_diag(
                    diag,
                    "decl-materialization-error",
                    eff_site,
                    String(err),
                )
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return EvalResult.failed(did)
        elif e.kind == DeclKind.fn_decl:
            last_res = EvalResult.ok(PValue.generator_val(d, SliceSpan.EMPTY))
            handled_decl = True
    elif (
        (not f_req or f_uneval)
        and sym_id in cf_ctx.exec.runtime_arg_syms
        and sym_id not in cf_ctx.exec.variadic_pack_syms
    ):
        var rt_tid = cf_ctx.exec.runtime_arg_types.find(sym_id).or_else(
            TypeId.INVALID
        )
        last_res = EvalResult.ok(
            _record_opaque_rt_expr(dm, cf_ctx, True, rt_tid)
        )
        handled_decl = True
    if not handled_decl:
        var prev_opq_decl = cf_ctx.exec.next_opaque_fallback_id
        last_res = _eval_comptime_ast_expr_fallback[H](
            f_id,
            a_idx,
            cur,
            f_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
            f_req,
        )
        if last_res.kind == EvalOutcomeKind.error_poisoned:
            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
            return last_res.copy()
        if (
            len(hits) == 0
            and f_req
            and not f_uneval
            and cf_ctx.exec.next_opaque_fallback_id != prev_opq_decl
        ):
            var u_name = String(dm.arenas.interner.resolve_ref(sym_id))
            var is_no_std_prelude_name = (
                not dm.arenas.std_symbols.mounted
                and StdSymbols.classify_sym(sym_id, dm.arenas.interner)[0]
                != StdSymbolKind.none
            )
            if (
                not u_name.startswith("__mlir_")
                and sym_id != StringInterner.SYM_SELF_TYPE
                and not is_no_std_prelude_name
                and sym_id not in cf_ctx.exec.runtime_arg_syms
            ):
                var did = ctx._emit_diag(
                    diag,
                    "undeclared-identifier",
                    eff_site,
                    "use of unknown declaration '" + u_name + "'",
                )
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return EvalResult.failed(did)

    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_eval_expr_decl_ref[
    H: ComptimeEvalDispatch
](
    sym: UInt32,
    f_id: FileId,
    a_idx: UInt32,
    cur: ExprId,
    f_scope: ScopeId,
    eff_site: FileSpan,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut early_ret: Bool,
) -> EvalResult:
    var hits = List[DeclId]()
    var done = False
    var lr = _dag_eval_expr_decl_ref_lookup[H](
        sym,
        f_scope,
        eff_site,
        f_req,
        f_uneval,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        hits,
        done,
        early_ret,
    )
    if early_ret or done:
        return lr^
    return _dag_eval_expr_decl_ref_hit[H](
        sym,
        f_id,
        a_idx,
        cur,
        f_scope,
        eff_site,
        f_req,
        f_uneval,
        hits,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        early_ret,
    )


@inline(.never)
def _dag_eval_expr_ops_if_fn[
    H: ComptimeEvalDispatch
](
    f_id: FileId,
    a_idx: UInt32,
    cur: ExprId,
    f_scope: ScopeId,
    eff_site: FileSpan,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    var node = dm.files.asts[Int(a_idx)].get_expr(cur)
    match node.kind:
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.comptime_expr:
                if cf_ctx.exec.in_comptime_expr:
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-nested-comptime",
                        eff_site,
                        (
                            "'comptime(...)' cannot be used inside"
                            " an already-comptime expression"
                        ),
                    )
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return EvalResult.failed(did)
                var rf = _AstDagFrame(_AstDagFrameKind.restore_in_comptime)
                rf.saved_bool = cf_ctx.exec.in_comptime_expr
                cf_ctx.exec.in_comptime_expr = True
                stack.append(rf^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id,
                        a_idx,
                        inner,
                        f_scope,
                        require_comptime=True,
                        is_unevaluated=False,
                    )
                )
            else:
                var uf = _AstDagFrame(_AstDagFrameKind.unary_finish)
                uf.file_id = f_id
                uf.ast_idx = a_idx
                uf.expr_id = cur
                uf.scope = f_scope
                uf.eff_site = eff_site
                uf.require_comptime = f_req
                uf.uop = uop
                stack.append(uf^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id, a_idx, inner, f_scope, f_req, f_uneval
                    )
                )

        case .binary_op(bop, lhs, rhs):
            if bop == AstBinaryOp.assign:
                var bf = _AstDagFrame(_AstDagFrameKind.bin_assign_finish)
                bf.ast_idx = a_idx
                bf.expr_id = lhs
                stack.append(bf^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id, a_idx, rhs, f_scope, f_req, f_uneval
                    )
                )
            elif (
                bop == AstBinaryOp.aug_add
                or bop == AstBinaryOp.aug_sub
                or bop == AstBinaryOp.aug_mul
                or bop == AstBinaryOp.aug_floor_div
                or bop == AstBinaryOp.aug_mod
            ):
                var bf = _AstDagFrame(_AstDagFrameKind.bin_aug_after_lhs)
                bf.file_id = f_id
                bf.ast_idx = a_idx
                bf.expr_id = lhs
                bf.expr_id_2 = rhs
                bf.scope = f_scope
                bf.require_comptime = f_req
                bf.is_unevaluated = f_uneval
                bf.bop = bop
                stack.append(bf^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id, a_idx, lhs, f_scope, f_req, f_uneval
                    )
                )
            elif bop == AstBinaryOp.bool_and or bop == AstBinaryOp.bool_or:
                var bf = _AstDagFrame(_AstDagFrameKind.bin_bool_after_lhs)
                bf.file_id = f_id
                bf.ast_idx = a_idx
                bf.expr_id = rhs
                bf.scope = f_scope
                bf.eff_site = eff_site
                bf.require_comptime = f_req
                bf.is_unevaluated = f_uneval
                bf.saved_bool = bop == AstBinaryOp.bool_and
                stack.append(bf^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id, a_idx, lhs, f_scope, f_req, f_uneval
                    )
                )
            else:
                var bf = _AstDagFrame(_AstDagFrameKind.bin_after_lhs)
                bf.file_id = f_id
                bf.ast_idx = a_idx
                bf.expr_id = cur
                bf.expr_id_2 = rhs
                bf.scope = f_scope
                bf.eff_site = eff_site
                bf.require_comptime = f_req
                bf.is_unevaluated = f_uneval
                bf.bop = bop
                stack.append(bf^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id, a_idx, lhs, f_scope, f_req, f_uneval
                    )
                )

        case .if_else(then_e, cond_e, else_e):
            var if_f = _AstDagFrame(_AstDagFrameKind.if_after_cond)
            if_f.file_id = f_id
            if_f.ast_idx = a_idx
            if_f.expr_id = then_e
            if_f.expr_id_2 = else_e
            if_f.scope = f_scope
            if_f.eff_site = eff_site
            if_f.require_comptime = f_req
            if_f.is_unevaluated = f_uneval
            stack.append(if_f^)
            stack.append(
                _AstDagFrame.eval_expr(
                    f_id, a_idx, cond_e, f_scope, f_req, f_uneval
                )
            )

        case .fn_type(fsig_idx):
            var prep = _prepare_fn_type_dag_exprs[H](
                f_id,
                a_idx,
                fsig_idx,
                f_scope,
                eff_site,
                dm,
                diag,
                ctx,
                cf_ctx,
            )
            if prep[0]:
                var p_res = EvalResult.failed(prep[0].value())
                _unwind_ast_dag_stack(
                    stack, dm, diag, ctx, cf_ctx, prep[0].value()
                )
                return p_res^
            var ft_f = _AstDagFrame(_AstDagFrameKind.fn_type_collect)
            ft_f.file_id = f_id
            ft_f.ast_idx = a_idx
            ft_f.scope = f_scope
            ft_f.eff_site = eff_site
            ft_f.require_comptime = f_req
            ft_f.is_unevaluated = not f_req
            ft_f.sym = fsig_idx
            var has_named_ft_param = False
            for fki in range(len(prep[2])):
                var fk_s = prep[2][fki]
                if fk_s != 0 and fk_s != StringInterner.SYM_WILDCARD:
                    has_named_ft_param = True
                    break
            ft_f.saved_int = ctx.push_frame() if has_named_ft_param else -1
            ft_f.exprs = prep[1].copy()
            ft_f.kws = prep[2].copy()
            ft_f.bools = prep[3].copy()
            var next_fi = _advance_fn_type_dag_idx(
                0,
                ft_f.exprs,
                ft_f.kws,
                ft_f.bools,
                ft_f.vals,
                dm,
                ctx,
            )
            if next_fi >= len(ft_f.exprs):
                if ft_f.saved_int >= 0:
                    ctx.pop_frame(ft_f.saved_int)
                last_res = _finish_fn_type_dag_from_vals(
                    f_id,
                    a_idx,
                    f_scope,
                    fsig_idx,
                    ft_f.vals,
                    dm,
                    diag,
                )
            else:
                ft_f.idx = next_fi
                var fe0 = ft_f.exprs[next_fi]
                stack.append(ft_f^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id,
                        a_idx,
                        fe0,
                        f_scope,
                        require_comptime=f_req,
                        is_unevaluated=not f_req,
                    )
                )

        case _:
            pass
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_eval_expr_sub_mlir_attr_tail[
    H: ComptimeEvalDispatch
](
    ma_txt: String,
    ma_arg1: ExprId,
    ma_last_expr: ExprId,
    ma_last_is_txt: Bool,
    f_id: FileId,
    a_idx: UInt32,
    f_scope: ScopeId,
    eff_site: FileSpan,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_pl_member: Bool,
    mut is_leaf_sub: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if ma_arg1.is_valid() and (
        ma_txt.startswith("#kgen.struct_field_types<")
        or ma_txt.startswith("#kgen.struct_field_names<")
    ):
        var is_fnames_ma = ma_txt.startswith("#kgen.struct_field_names<")
        var rf_ev = H.eval_comptime_ast_expr(
            f_id,
            a_idx,
            ma_arg1,
            f_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        if rf_ev.kind != EvalOutcomeKind.error_poisoned:
            var rf_tpe = _pvalue_to_param_expr(
                dm.arenas.param_exprs,
                rf_ev.value,
            )
            if rf_tpe.is_valid():
                var rf_el_t = dm.arenas.types.intern(
                    TypeKind.string_type()
                ) if is_fnames_ma else dm.arenas.types.type_type()
                var rf_res_t = dm.arenas.types.intern(
                    TypeKind.param_list_type(rf_el_t)
                )
                last_res = eval_reflect_query(
                    ReflectOpKind.struct_field_names if is_fnames_ma else ReflectOpKind.struct_field_types,
                    rf_tpe,
                    UInt32(0),
                    rf_res_t,
                    ctx,
                    dm,
                    diag,
                    cf_ctx.memo.inliner,
                    cf_ctx.config.target,
                    eff_site,
                )
                handled_pl_member = True
    elif "#lit.origin.element<" in ma_txt:
        is_leaf_sub = True
    elif (
        not ma_last_is_txt
        and ma_last_expr.is_valid()
        and ma_txt.strip().endswith(":")
    ):
        var ma_te = ma_last_expr
        if case .unary_op(uop_ma, in_ma) = (
            dm.files.asts[Int(a_idx)].get_expr(ma_te).kind
        ):
            if uop_ma == AstUnaryOp.pos:
                ma_te = dm.files.asts[Int(a_idx)].unwrap_parens(in_ma)
        if ma_te.is_valid():
            var ma_ev = H.eval_comptime_ast_expr(
                f_id,
                a_idx,
                ma_te,
                f_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=True,
            )
            if ma_ev.kind != EvalOutcomeKind.error_poisoned:
                var ma_res_t = TypeId.INVALID
                match ma_ev.value:
                    case (.type_val(mt_v) | .singleton_val(mt_v)):
                        ma_res_t = mt_v
                    case _:
                        pass
                if ma_res_t.is_valid():
                    var ma_rc = dm.arenas.types.resolve_canonical(ma_res_t)
                    if (
                        ma_rc.is_valid()
                        and Int(ma_rc.raw) < Int(dm.arenas.types.count())
                        and not dm.arenas.types.is_error_type(ma_rc)
                    ):
                        var is_ty_attr = False
                        match dm.arenas.types.get(ma_rc).kind:
                            case (
                                .trait_type(_)
                                | .trait_intersection(_)
                                | .type_type()
                                | .meta_type(_)
                            ):
                                is_ty_attr = True
                            case _:
                                pass
                        if not is_ty_attr:
                            var ma_sym_pe = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.struct_val(
                                        ma_rc,
                                        SliceSpan.EMPTY,
                                    )
                                )
                            )
                            last_res = EvalResult.ok(
                                PValue.symbolic_param_expr(ma_sym_pe)
                            )
                            handled_pl_member = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_eval_expr_sub_mlir_attr[
    H: ComptimeEvalDispatch
](
    sub_s: SliceSpan,
    f_id: FileId,
    a_idx: UInt32,
    f_scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_pl_member: Bool,
    mut is_leaf_sub: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    var av_ma = dm.files.asts[Int(a_idx)].view_call_args(sub_s)
    var ma_txt = String("")
    var ma_last_expr = ExprId.INVALID
    var ma_last_is_txt = False
    for mai in range(len(av_ma)):
        var mau = dm.files.asts[Int(a_idx)].unwrap_parens(av_ma[mai].value)
        if not mau.is_valid():
            continue
        var mak = dm.files.asts[Int(a_idx)].get_expr(mau).kind
        if case .decl_ref(ms_id, is_esc) = mak:
            if is_esc:
                ma_txt += String(dm.arenas.interner.resolve_ref(ms_id))
                ma_last_is_txt = True
            else:
                ma_last_expr = mau
                ma_last_is_txt = False
        elif case .string_lit(sp_ma, _) = mak:
            var sv_ma = dm.files.asts[Int(a_idx)].view_syms(sp_ma)
            for svi in range(len(sv_ma)):
                ma_txt += String(dm.arenas.interner.resolve_ref(sv_ma[svi]))
            ma_last_is_txt = True
        else:
            ma_last_expr = mau
            ma_last_is_txt = False
    var ma_arg1 = av_ma[1].value if len(av_ma) >= 2 else ExprId.INVALID
    if case .some(ma_iv) = (parse_mlir_attr_struct_int_val(ma_txt)):
        last_res = EvalResult.ok(PValue.int_val(ma_iv, int_tid))
        handled_pl_member = True
    elif ma_txt.startswith("#kgen.target<"):
        var tgt_sym_ev = dm.arenas.interner.intern(ma_txt)
        last_res = EvalResult.ok(PValue.target_val(tgt_sym_ev))
        handled_pl_member = True
    elif ma_arg1.is_valid() and ma_txt.startswith(
        "#kgen.param.expr<rebind, #kgen.type<!kgen.param<"
    ):
        var rb_ev = H.eval_comptime_ast_expr(
            f_id,
            a_idx,
            ma_arg1,
            f_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        if rb_ev.kind != EvalOutcomeKind.error_poisoned:
            last_res = rb_ev^
            handled_pl_member = True
    elif ma_arg1.is_valid() and (
        ma_txt.startswith("#kgen.param.expr<get_sizeof,")
        or ma_txt.startswith("#kgen.param.expr<get_alignof,")
    ):
        var is_al_ma = ma_txt.startswith("#kgen.param.expr<get_alignof,")
        var sz_e_ma = dm.files.asts[Int(a_idx)].unwrap_parens(ma_arg1)
        if sz_e_ma.is_valid():
            if case .unary_op(uop_sz, in_sz) = (
                dm.files.asts[Int(a_idx)].get_expr(sz_e_ma).kind
            ):
                if uop_sz == AstUnaryOp.pos:
                    sz_e_ma = dm.files.asts[Int(a_idx)].unwrap_parens(in_sz)
        if sz_e_ma.is_valid():
            var sz_ev = H.eval_comptime_ast_expr(
                f_id,
                a_idx,
                sz_e_ma,
                f_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=True,
            )
            if sz_ev.kind != EvalOutcomeKind.error_poisoned:
                var sz_ty = TypeId.INVALID
                match sz_ev.value:
                    case (.type_val(st_sz) | .singleton_val(st_sz)):
                        sz_ty = st_sz
                    case .symbolic_param_expr(spe_sz):
                        if spe_sz.is_valid() and Int(spe_sz.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(spe_sz.raw)]:
                                case .type_param(tp_sz, _):
                                    sz_ty = tp_sz
                                case .param_decl_ref(pd_sz, _):
                                    sz_ty = dm.arenas.types.intern(
                                        TypeKind.param_decl_type(pd_sz)
                                    )
                                case _:
                                    pass
                    case _:
                        pass
                var idx_tid_sz = dm.arenas.types.intern(
                    TypeKind.mlir_index_type()
                )
                var folded_sz = False
                if sz_ty.is_valid():
                    if case .some(sa_ma) = (
                        sizeof_alignof_type_with_ctx(
                            sz_ty,
                            cf_ctx.config.target,
                            dm,
                            diag,
                            ctx,
                            cf_ctx.memo.inliner,
                        )
                    ):
                        var sz_v = sa_ma[1] if is_al_ma else sa_ma[0]
                        last_res = EvalResult.ok(
                            PValue.int_val(
                                Int64(sz_v),
                                idx_tid_sz,
                            )
                        )
                        folded_sz = True
                        handled_pl_member = True
                if not folded_sz:
                    var sz_arg_pe = dm.arenas.param_exprs.make_type(
                        sz_ty
                    ) if sz_ty.is_valid() else _pvalue_to_param_expr(
                        dm.arenas.param_exprs,
                        sz_ev.value,
                    )
                    if sz_arg_pe.is_valid():
                        var sz_args_l: List[ParamExprId] = [sz_arg_pe]
                        var sz_op_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_op(
                                ParamOpCode.get_alignof if is_al_ma else ParamOpCode.get_sizeof,
                                dm.arenas.param_exprs.push_args(
                                    ImmSpan(sz_args_l)
                                ),
                                idx_tid_sz,
                            )
                        )
                        last_res = EvalResult.ok(
                            PValue.symbolic_param_expr(sz_op_pe)
                        )
                        handled_pl_member = True
    else:
        return _dag_eval_expr_sub_mlir_attr_tail[H](
            ma_txt,
            ma_arg1,
            ma_last_expr,
            ma_last_is_txt,
            f_id,
            a_idx,
            f_scope,
            eff_site,
            f_req,
            f_uneval,
            last_res,
            stack,
            dm,
            diag,
            ctx,
            cf_ctx,
            handled_pl_member,
            is_leaf_sub,
            early_ret,
        )
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_eval_expr_sub_attr_get_elem[
    H: ComptimeEvalDispatch
](
    pl_base: ExprId,
    sub_s: SliceSpan,
    f_id: FileId,
    a_idx: UInt32,
    f_scope: ScopeId,
    eff_site: FileSpan,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_pl_member: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    var ge_arg0_expr = ExprId.INVALID
    var ge_av = dm.files.asts[Int(a_idx)].view_call_args(sub_s)
    if len(ge_av) == 1:
        ge_arg0_expr = ge_av[0].value
    if ge_arg0_expr.is_valid():
        var ge_base_r = H.eval_comptime_ast_expr(
            f_id,
            a_idx,
            pl_base,
            f_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=f_uneval,
        )
        if ge_base_r.kind != EvalOutcomeKind.error_poisoned:
            if case .some(ge_base_oid) = (
                extract_origin_from_pvalue(
                    dm.arenas,
                    dm.pg,
                    dm.import_resolved_target,
                    ge_base_r.value,
                )
            ):
                var ge_idx_r = H.eval_comptime_ast_expr(
                    f_id,
                    a_idx,
                    ge_arg0_expr,
                    f_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=f_uneval,
                )
                if ge_idx_r.kind != EvalOutcomeKind.error_poisoned:
                    var ge_idx_tid = dm.arenas.types.intern(
                        TypeKind.mlir_index_type()
                    )
                    var ge_idx_pe: ParamExprId
                    if case .int_val(ge_iv, _) = ge_idx_r.value:
                        ge_idx_pe = dm.arenas.param_exprs.make_int(
                            ge_iv, ge_idx_tid
                        )
                    elif case .struct_val(_, ge_fsp) = ge_idx_r.value:
                        var ge_flds = dm.arenas.param_exprs._snapshot_args(
                            ge_fsp
                        )
                        var ge_ext = Optional[Int64](None)
                        if (
                            len(ge_flds) == 1
                            and ge_flds[0].is_valid()
                            and Int(ge_flds[0].raw)
                            < len(dm.arenas.param_exprs.nodes)
                        ):
                            if case .value(.int_val(ge_fv, _)) = (
                                dm.arenas.param_exprs.nodes[Int(ge_flds[0].raw)]
                            ):
                                ge_ext = ge_fv
                        if ge_ext:
                            ge_idx_pe = dm.arenas.param_exprs.make_int(
                                ge_ext.value(),
                                ge_idx_tid,
                            )
                        else:
                            ge_idx_pe = _pvalue_to_param_expr(
                                dm.arenas.param_exprs,
                                ge_idx_r.value,
                            )
                    else:
                        ge_idx_pe = _pvalue_to_param_expr(
                            dm.arenas.param_exprs,
                            ge_idx_r.value,
                        )
                    var ge_out = ge_base_oid
                    if not dm.arenas.origins._origin_is_subtree_for_field(
                        ge_base_oid
                    ):
                        try:
                            ge_out = dm.arenas.origins.intern_element(
                                ge_base_oid,
                                ge_idx_pe,
                            )
                        except:
                            ge_out = ge_base_oid
                    last_res = EvalResult.ok(PValue.origin_val(ge_out))
                    handled_pl_member = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_eval_expr_sub_attr_owned_int[
    H: ComptimeEvalDispatch
](
    pl_op: String,
    pl_base: ExprId,
    sub_s: SliceSpan,
    f_id: FileId,
    a_idx: UInt32,
    f_scope: ScopeId,
    eff_site: FileSpan,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_pl_member: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if pl_op == "_get_owned_interior":
        var oi_arg0_expr = ExprId.INVALID
        var oi_av = dm.files.asts[Int(a_idx)].view_call_args(sub_s)
        if len(oi_av) == 1:
            oi_arg0_expr = oi_av[0].value
        if oi_arg0_expr.is_valid():
            var oi_base_r = H.eval_comptime_ast_expr(
                f_id,
                a_idx,
                pl_base,
                f_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=f_uneval,
            )
            if oi_base_r.kind != EvalOutcomeKind.error_poisoned:
                if case .some(oi_base_oid) = (
                    extract_origin_from_pvalue(
                        dm.arenas,
                        dm.pg,
                        dm.import_resolved_target,
                        oi_base_r.value,
                    )
                ):
                    var oi_tag_r = H.eval_comptime_ast_expr(
                        f_id,
                        a_idx,
                        oi_arg0_expr,
                        f_scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime=False,
                        is_unevaluated=f_uneval,
                    )
                    var oi_tag_sym = UInt32(0)
                    var oi_is_param_tag = False
                    if oi_tag_r.kind != EvalOutcomeKind.error_poisoned:
                        if case .string_val(ts_oi) = oi_tag_r.value:
                            oi_tag_sym = ts_oi
                    if oi_tag_sym == 0:
                        oi_is_param_tag = True
                        var oiu = dm.files.asts[Int(a_idx)].unwrap_parens(
                            oi_arg0_expr
                        )
                        var otn = String("")
                        if oiu.is_valid():
                            if case .decl_ref(oasym, _) = (
                                dm.files.asts[Int(a_idx)].get_expr(oiu).kind
                            ):
                                otn = (
                                    "<parametric:sym:"
                                    + String(
                                        dm.arenas.interner.resolve_ref(oasym)
                                    )
                                    + ">"
                                )
                        if otn.byte_length() == 0:
                            otn = (
                                "<parametric:" + String(oi_arg0_expr.raw) + ">"
                            )
                        oi_tag_sym = dm.arenas.interner.intern(otn)
                    var oi_out = oi_base_oid
                    if not dm.arenas.origins._origin_is_subtree_for_field(
                        oi_base_oid
                    ):
                        try:
                            oi_out = dm.arenas.origins.intern_interior(
                                oi_base_oid,
                                oi_tag_sym,
                            )
                            if oi_is_param_tag:
                                dm.parametric_interior_origins.add(oi_out)
                        except:
                            oi_out = oi_base_oid
                    last_res = EvalResult.ok(PValue.origin_val(oi_out))
                    handled_pl_member = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_eval_expr_sub_attr_orig_eq[
    H: ComptimeEvalDispatch
](
    pl_op: String,
    pl_base: ExprId,
    sub_s: SliceSpan,
    f_id: FileId,
    a_idx: UInt32,
    f_scope: ScopeId,
    eff_site: FileSpan,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_pl_member: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if pl_op == "equals" or pl_op == "contains":
        var oe_arg0_expr = ExprId.INVALID
        var oe_av = dm.files.asts[Int(a_idx)].view_call_args(sub_s)
        if len(oe_av) == 1:
            oe_arg0_expr = oe_av[0].value
        if oe_arg0_expr.is_valid():
            var oe_tok_d = ctx.begin_speculative_diags()
            var oe_base_r = H.eval_comptime_ast_expr(
                f_id,
                a_idx,
                pl_base,
                f_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=f_uneval,
            )
            var oe_lo_opt = Optional[OriginId](None)
            if oe_base_r.kind != EvalOutcomeKind.error_poisoned:
                oe_lo_opt = extract_origin_from_pvalue(
                    dm.arenas,
                    dm.pg,
                    dm.import_resolved_target,
                    oe_base_r.value,
                )
                if not oe_lo_opt:
                    if case .symbolic_param_expr(lo_spe) = oe_base_r.value:
                        if lo_spe.is_valid() and Int(lo_spe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .param_decl_ref(
                                lo_pd, lo_pt
                            ) = dm.arenas.param_exprs.nodes[Int(lo_spe.raw)]:
                                var eff_lt = lo_pt
                                if (
                                    not eff_lt.is_valid()
                                    and dm.arenas.decls.is_valid_id(lo_pd)
                                    and dm.arenas.decls.has_signature(lo_pd)
                                ):
                                    eff_lt = dm.arenas.decls.get_signature(
                                        lo_pd
                                    ).type_id
                                if case .some(lo_om) = _origin_mut_opt(
                                    dm.arenas,
                                    dm.pg,
                                    dm.import_resolved_target,
                                    eff_lt,
                                ):
                                    oe_lo_opt = (
                                        dm.arenas.origins.intern_param_decl_ref(
                                            lo_pd, lo_om
                                        )
                                    )
            if case .some(oe_lo) = oe_lo_opt:
                var oe_rhs_r = H.eval_comptime_ast_expr(
                    f_id,
                    a_idx,
                    oe_arg0_expr,
                    f_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=f_uneval,
                )
                var oe_ro_opt = Optional[OriginId](None)
                if oe_rhs_r.kind != EvalOutcomeKind.error_poisoned:
                    oe_ro_opt = extract_origin_from_pvalue(
                        dm.arenas,
                        dm.pg,
                        dm.import_resolved_target,
                        oe_rhs_r.value,
                    )
                    if not oe_ro_opt:
                        if case .symbolic_param_expr(ro_spe) = oe_rhs_r.value:
                            if ro_spe.is_valid() and Int(ro_spe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .param_decl_ref(
                                    ro_pd, ro_pt
                                ) = dm.arenas.param_exprs.nodes[
                                    Int(ro_spe.raw)
                                ]:
                                    var eff_rt = ro_pt
                                    if (
                                        not eff_rt.is_valid()
                                        and dm.arenas.decls.is_valid_id(ro_pd)
                                        and dm.arenas.decls.has_signature(ro_pd)
                                    ):
                                        eff_rt = dm.arenas.decls.get_signature(
                                            ro_pd
                                        ).type_id
                                    if case .some(ro_om) = _origin_mut_opt(
                                        dm.arenas,
                                        dm.pg,
                                        dm.import_resolved_target,
                                        eff_rt,
                                    ):
                                        oe_ro_opt = dm.arenas.origins.intern_param_decl_ref(
                                            ro_pd,
                                            ro_om,
                                        )
                if case .some(oe_ro_raw) = (oe_ro_opt):
                    var oe_ro = oe_ro_raw
                    if pl_op == "contains":
                        oe_ro = intern_origin_union_poc(
                            dm.arenas.origins,
                            dm.arenas.param_exprs,
                            dm.arenas.types,
                            [oe_lo, oe_ro],
                        )
                    var oe_pid = dm.arenas.param_exprs.intern(
                        ParamExprNode.origin_eq(oe_lo, oe_ro)
                    )
                    last_res = EvalResult.ok(PValue.symbolic_param_expr(oe_pid))
                    handled_pl_member = True
            ctx.discard_speculative_diags(oe_tok_d, diag)
            ctx.end_speculative_diags(oe_tok_d, diag, commit=False)
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_eval_expr_sub_attr_pl_op[
    H: ComptimeEvalDispatch
](
    pl_op: String,
    pl_base: ExprId,
    sub_s: SliceSpan,
    f_id: FileId,
    a_idx: UInt32,
    f_scope: ScopeId,
    eff_site: FileSpan,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_pl_member: Bool,
    mut is_leaf_sub: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if not handled_pl_member and _is_param_list_static_op_name(pl_op):
        var pl_bu = dm.files.asts[Int(a_idx)].unwrap_parens(pl_base)
        if pl_bu.is_valid():
            if case .decl_ref(pl_tsym, _) = (
                dm.files.asts[Int(a_idx)].get_expr(pl_bu).kind
            ):
                var pl_sk = StdSymbolKind.none
                if dm.arenas.std_symbols.mounted:
                    var pl_hits = _lookup_lexical_cf(
                        dm,
                        cf_ctx,
                        f_scope,
                        pl_tsym,
                    )
                    if len(pl_hits) == 0:
                        pl_hits = dm.lookup_prelude_symbol(diag, pl_tsym)
                    if len(pl_hits) > 0:
                        var pl_hd = _unwrap_import_decl_fast_dag(dm, pl_hits[0])
                        pl_sk = dm.arenas.std_symbols.kind_of_decl(pl_hd)
                else:
                    pl_sk = StdSymbols.classify_sym(
                        pl_tsym, dm.arenas.interner
                    )[0]
                if (
                    pl_sk == StdSymbolKind.type_list
                    or pl_sk == StdSymbolKind.parameter_list
                ):
                    is_leaf_sub = True
    if not is_leaf_sub and _is_param_list_member_op_name(pl_op):
        var pl_rec = H.eval_comptime_ast_expr(
            f_id,
            a_idx,
            pl_base,
            f_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=f_uneval,
        )
        if pl_rec.kind != EvalOutcomeKind.error_poisoned:
            if case .some(pl_unw) = (
                _unwrap_param_list_pvalue(pl_rec.value, dm, cf_ctx)
            ):
                var mres = _eval_param_list_member_op[H](
                    pl_unw[0],
                    pl_unw[1],
                    pl_op,
                    sub_s,
                    List[ExprId](),
                    f_id,
                    a_idx,
                    f_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                )
                if mres.kind == EvalOutcomeKind.error_poisoned:
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return mres^
                last_res = mres^
                handled_pl_member = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_eval_expr_subscript[
    H: ComptimeEvalDispatch
](
    frame_expr_id: ExprId,
    sub_b: ExprId,
    sub_s: SliceSpan,
    f_id: FileId,
    a_idx: UInt32,
    cur: ExprId,
    f_scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    var is_leaf_sub = False
    var handled_pl_member = False
    var sbu0 = dm.files.asts[Int(a_idx)].unwrap_parens(sub_b)
    if sbu0.is_valid():
        var sbu0_kind = dm.files.asts[Int(a_idx)].get_expr(sbu0).kind
        if case .decl_ref(bsym, _) = sbu0_kind:
            var bnm_s = dm.arenas.interner.resolve_ref(bsym)
            if bnm_s == "__mlir_type":
                is_leaf_sub = True
            elif bnm_s == "__mlir_attr" or bnm_s == "__mlir_deferred_attr":
                var r_ma = _dag_eval_expr_sub_mlir_attr[H](
                    sub_s,
                    f_id,
                    a_idx,
                    f_scope,
                    eff_site,
                    int_tid,
                    f_req,
                    f_uneval,
                    last_res,
                    stack,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    handled_pl_member,
                    is_leaf_sub,
                    early_ret,
                )
                if early_ret:
                    return r_ma^
        elif case .attr_ref(pl_base, pl_msym, _) = sbu0_kind:
            var pl_op = String(dm.arenas.interner.resolve_ref(pl_msym))
            if pl_op == "_get_element":
                var r_ge = _dag_eval_expr_sub_attr_get_elem[H](
                    pl_base,
                    sub_s,
                    f_id,
                    a_idx,
                    f_scope,
                    eff_site,
                    f_uneval,
                    last_res,
                    stack,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    handled_pl_member,
                    early_ret,
                )
                if early_ret:
                    return r_ge^
            elif pl_op == "_get_owned_interior":
                var r_oi = _dag_eval_expr_sub_attr_owned_int[H](
                    pl_op,
                    pl_base,
                    sub_s,
                    f_id,
                    a_idx,
                    f_scope,
                    eff_site,
                    f_uneval,
                    last_res,
                    stack,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    handled_pl_member,
                    early_ret,
                )
                if early_ret:
                    return r_oi^
            elif pl_op == "equals" or pl_op == "contains":
                var r_eq = _dag_eval_expr_sub_attr_orig_eq[H](
                    pl_op,
                    pl_base,
                    sub_s,
                    f_id,
                    a_idx,
                    f_scope,
                    eff_site,
                    f_uneval,
                    last_res,
                    stack,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    handled_pl_member,
                    early_ret,
                )
                if early_ret:
                    return r_eq^
            var r_pl = _dag_eval_expr_sub_attr_pl_op[H](
                pl_op,
                pl_base,
                sub_s,
                f_id,
                a_idx,
                f_scope,
                eff_site,
                f_req,
                f_uneval,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                handled_pl_member,
                is_leaf_sub,
                early_ret,
            )
            if early_ret:
                return r_pl^
    early_ret = True
    if handled_pl_member:
        pass
    elif is_leaf_sub:
        var res = _eval_comptime_ast_expr_leaf[H](
            f_id,
            a_idx,
            frame_expr_id,
            cur,
            f_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            f_req,
            f_uneval,
        )
        if res.kind == EvalOutcomeKind.error_poisoned:
            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
            return res^
        last_res = res^
    else:
        var sf = _AstDagFrame(_AstDagFrameKind.sub_after_base)
        sf.file_id = f_id
        sf.ast_idx = a_idx
        sf.expr_id = cur
        sf.expr_id_2 = sub_b
        sf.sub_span = sub_s
        sf.scope = f_scope
        sf.eff_site = eff_site
        sf.require_comptime = f_req
        sf.is_unevaluated = f_uneval
        stack.append(sf^)
        stack.append(
            _AstDagFrame.eval_expr(f_id, a_idx, sub_b, f_scope, f_req, f_uneval)
        )

    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_eval_expr_attr_ref_decl_rt(
    bsym0: UInt32,
    msym: UInt32,
    eff_site: FileSpan,
    mut last_res: EvalResult,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut cf_ctx: ComptimeCFContext,
    mut fast_done: Bool,
):
    var bsym0_c: UInt32 = bsym0
    if case .some(rt_tid0) = (cf_ctx.exec.runtime_arg_types.find(bsym0_c)):
        var rt_c0 = _unwrap_ref_and_canon(rt_tid0, dm)
        for _ in range(4):
            if not rt_c0.is_valid() or Int(rt_c0.raw) >= Int(
                dm.arenas.types.count()
            ):
                break
            if case .generator_type(_, rt_gb, _) = dm.arenas.types.get(
                rt_c0
            ).kind:
                var rt_gbc = _unwrap_ref_and_canon(rt_gb, dm)
                if rt_gbc.is_valid() and Int(rt_gbc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(rt_gm) = dm.arenas.types.get(
                        rt_gbc
                    ).kind:
                        rt_c0 = _unwrap_ref_and_canon(rt_gm, dm)
                        continue
                    rt_c0 = rt_gbc
                    continue
            break
        if rt_c0.is_valid() and Int(rt_c0.raw) < Int(dm.arenas.types.count()):
            if case .simd_type(dt_pe_r, sz_pe_r) = dm.arenas.types.get(
                rt_c0
            ).kind:
                var mnm_simd = dm.arenas.interner.resolve_ref(msym)
                var pick_simd_pe = ParamExprId.INVALID
                if mnm_simd == "dtype":
                    pick_simd_pe = dt_pe_r
                elif mnm_simd == "size" or mnm_simd == "length":
                    pick_simd_pe = sz_pe_r
                if pick_simd_pe.is_valid() and Int(pick_simd_pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(spv_r) = (
                        dm.arenas.param_exprs.nodes[Int(pick_simd_pe.raw)]
                    ):
                        match spv_r:
                            case .ellipsis_val():
                                pass
                            case _:
                                last_res = EvalResult.ok(spv_r)
                                fast_done = True
                    else:
                        last_res = EvalResult.ok(
                            PValue.symbolic_param_expr(pick_simd_pe)
                        )
                        fast_done = True
            elif case .struct_type(rt_sd_r, rt_psp) = dm.arenas.types.get(
                rt_c0
            ).kind:
                var rt_psp_c = rt_psp
                var rt_sd = _unwrap_import_decl(dm, diag, rt_sd_r, eff_site)
                if dm.arenas.decls.is_valid_id(
                    rt_sd
                ) and dm.arenas.decls.has_signature(rt_sd):
                    var rt_pds_v = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(rt_sd).param_decls
                    )
                    var rt_pv = dm.arenas.types.param_slice_view(rt_psp_c)
                    for rpi in range(len(rt_pds_v)):
                        var rpd_i = rt_pds_v[rpi]
                        if (
                            dm.arenas.decls.is_valid_id(rpd_i)
                            and dm.arenas.decls.get_entry(rpd_i).name_sym
                            == msym
                        ):
                            if rpi < len(rt_pv):
                                var rpe = rt_pv[rpi]
                                if rpe.is_valid() and Int(rpe.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    var is_rpe_ell = False
                                    if case .value(
                                        rpv
                                    ) = dm.arenas.param_exprs.nodes[
                                        Int(rpe.raw)
                                    ]:
                                        match rpv:
                                            case .ellipsis_val():
                                                is_rpe_ell = True
                                            case _:
                                                last_res = EvalResult.ok(rpv)
                                                fast_done = True
                                    else:
                                        last_res = EvalResult.ok(
                                            PValue.symbolic_param_expr(rpe)
                                        )
                                        fast_done = True
                                    if is_rpe_ell:
                                        var rpd_t_e = dm.arenas.decls.get_signature(
                                            rpd_i
                                        ).type_id if dm.arenas.decls.has_signature(
                                            rpd_i
                                        ) else dm.arenas.types.type_type()
                                        last_res = EvalResult.ok(
                                            PValue.symbolic_param_expr(
                                                dm.arenas.param_exprs.intern(
                                                    ParamExprNode.param_decl_ref(
                                                        rpd_i,
                                                        rpd_t_e,
                                                    )
                                                )
                                            )
                                        )
                                        fast_done = True
                            else:
                                var rpd_t = dm.arenas.decls.get_signature(
                                    rpd_i
                                ).type_id if dm.arenas.decls.has_signature(
                                    rpd_i
                                ) else dm.arenas.types.type_type()
                                last_res = EvalResult.ok(
                                    PValue.symbolic_param_expr(
                                        dm.arenas.param_exprs.intern(
                                            ParamExprNode.param_decl_ref(
                                                rpd_i,
                                                rpd_t,
                                            )
                                        )
                                    )
                                )
                                fast_done = True
                            break


@inline(.never)
def _dag_eval_expr_attr_ref[
    H: ComptimeEvalDispatch
](
    base_e: ExprId,
    msym: UInt32,
    f_id: FileId,
    a_idx: UInt32,
    cur: ExprId,
    f_scope: ScopeId,
    eff_site: FileSpan,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    var bu0 = dm.files.asts[Int(a_idx)].unwrap_parens(base_e)
    var fast_done = False
    if bu0.is_valid():
        var bkind0 = dm.files.asts[Int(a_idx)].get_expr(bu0).kind
        var is_self0 = False
        if case .decl_ref(bsym0, _) = bkind0:
            if dm.arenas.interner.resolve_ref(bsym0) == "__mlir_type":
                var attr_str = String(dm.arenas.interner.resolve_ref(msym))
                if case .some(mtid) = (
                    resolve_mlir_primitive_type(
                        attr_str,
                        dm.arenas.types,
                        dm.arenas.interner,
                    )
                ):
                    last_res = EvalResult.ok(PValue.type_val(mtid))
                    fast_done = True
                else:
                    var did = ctx._emit_diag(
                        diag,
                        "invalid-mlir-type",
                        eff_site,
                        "invalid MLIR type: " + attr_str,
                    )
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return EvalResult.failed(did)
            elif (
                dm.arenas.interner.resolve_ref(bsym0) == "__mlir_attr"
                or dm.arenas.interner.resolve_ref(bsym0)
                == "__mlir_deferred_attr"
            ):
                var attr_s0 = dm.arenas.interner.resolve_ref(msym)
                var ma_parsed = parse_mlir_attr_type_and_val(
                    attr_s0,
                    dm.arenas.types,
                    dm.arenas.interner,
                )
                if ma_parsed[1] == 1:
                    last_res = EvalResult.ok(
                        PValue.dtype_val(UInt16(ma_parsed[2]))
                    )
                    fast_done = True
                elif ma_parsed[1] == 2:
                    last_res = EvalResult.ok(PValue.bool_val(ma_parsed[2] != 0))
                    fast_done = True
                elif ma_parsed[1] == 3:
                    last_res = EvalResult.ok(
                        PValue.int_val(ma_parsed[2], ma_parsed[0])
                    )
                    fast_done = True
                elif attr_s0.startswith("#kgen.param.expr<current_target>"):
                    var tgt_tid_ct = dm.arenas.types.intern(
                        TypeKind.mlir_opaque_type(
                            dm.arenas.interner.intern("!kgen.target")
                        )
                    )
                    var ct_op_pe = dm.arenas.param_exprs.intern(
                        ParamExprNode.param_op(
                            ParamOpCode.current_target,
                            SliceSpan.EMPTY,
                            tgt_tid_ct,
                        )
                    )
                    last_res = EvalResult.ok(
                        PValue.symbolic_param_expr(ct_op_pe)
                    )
                    fast_done = True
            elif bsym0 == StringInterner.SYM_SELF_TYPE:
                is_self0 = True
            elif bsym0 in cf_ctx.exec.runtime_arg_syms and not ctx.lookup_local(
                bsym0
            ):
                _dag_eval_expr_attr_ref_decl_rt(
                    bsym0, msym, eff_site, last_res, dm, diag, cf_ctx, fast_done
                )
        elif case .self_type_lit() = bkind0:
            is_self0 = True
        if (
            is_self0
            and not fast_done
            and not is_self_bound_to_concrete_impl_for_trait_scope(
                dm, ctx, f_scope
            )
        ):
            var self_h_res = _lookup_self_attr_hits(
                dm, diag, cf_ctx, f_scope, msym, eff_site
            )
            if self_h_res[1].byte_length() > 0:
                var did = ctx._emit_diag(
                    diag,
                    "decl-materialization-error",
                    eff_site,
                    self_h_res[1],
                )
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return EvalResult.failed(did)
            var mhits0 = self_h_res[0].copy()
            if len(mhits0) > 0:
                var md0 = _unwrap_import_decl(dm, diag, mhits0[0], eff_site)
                var me0 = dm.arenas.decls.get_entry(md0).copy()
                if me0.is_erroneous:
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return EvalResult.failed(me0.primary_diag)
                if me0.kind == DeclKind.param_decl:
                    if case .some(bv) = ctx.lookup_decl(md0):
                        last_res = EvalResult.ok(bv)
                    elif case .some(lv) = ctx.lookup_local(msym):
                        last_res = EvalResult.ok(lv)
                    else:
                        var ptid = dm.arenas.decls.get_signature(
                            md0
                        ).type_id if dm.arenas.decls.has_signature(
                            md0
                        ) else dm.arenas.types.type_type()
                        last_res = EvalResult.ok(
                            PValue.symbolic_param_expr(
                                dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_decl_ref(md0, ptid)
                                )
                            )
                        )
                    fast_done = True
                elif me0.kind == DeclKind.alias_decl:
                    if not _dag_try_start_alias_decl[H](
                        md0,
                        eff_site,
                        True,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        stack,
                        last_res,
                    ):
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return last_res.copy()
                    fast_done = True
                elif me0.kind == DeclKind.fn_decl:
                    last_res = EvalResult.ok(
                        _make_self_fn_gen_pval(
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            f_scope,
                            md0,
                            eff_site,
                        )
                    )
                    fast_done = True
    if not fast_done:
        var pre_bt_opt: Optional[TypeId] = None
        if not f_req and f_uneval:
            var bu_pre = dm.files.asts[Int(a_idx)].unwrap_parens(base_e)
            if bu_pre.is_valid():
                if case .call(_, _) | .if_else(_, _, _) = (
                    dm.files.asts[Int(a_idx)].get_expr(bu_pre).kind
                ):
                    if case .some(ctid_pre) = (
                        _resolve_type_of_expr[H](
                            f_id,
                            a_idx,
                            bu_pre,
                            f_scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                        )
                    ):
                        var u_pre = _unwrap_ref_and_canon(ctid_pre, dm)
                        if (
                            u_pre.is_valid()
                            and u_pre != dm.arenas.types.type_type()
                        ):
                            pre_bt_opt = u_pre
        var af = _AstDagFrame(_AstDagFrameKind.attr_after_base)
        af.file_id = f_id
        af.ast_idx = a_idx
        af.expr_id = cur
        af.expr_id_2 = base_e
        af.sym = msym
        af.scope = f_scope
        af.eff_site = eff_site
        af.require_comptime = f_req
        af.is_unevaluated = f_uneval
        if pre_bt_opt:
            last_res = EvalResult.ok(PValue.type_val(pre_bt_opt.value()))
            stack.append(af^)
        else:
            stack.append(af^)
            stack.append(
                _AstDagFrame.eval_expr(
                    f_id,
                    a_idx,
                    base_e,
                    f_scope,
                    require_comptime=False,
                    is_unevaluated=True,
                )
            )

    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_eval_expr_primary_or_ops[
    H: ComptimeEvalDispatch
](
    f_id: FileId,
    a_idx: UInt32,
    cur: ExprId,
    f_scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut early_ret: Bool,
) -> EvalResult:
    var node = dm.files.asts[Int(a_idx)].get_expr(cur)
    match node.kind:
        case .tuple_lit(_) | .list_lit(_):
            _dag_eval_expr_seq_lit[H](
                f_id,
                a_idx,
                cur,
                f_scope,
                eff_site,
                int_tid,
                f_req,
                f_uneval,
                last_res,
                stack,
                dm,
                diag,
            )
            early_ret = False
            return EvalResult.ok(PValue.none_val())
        case .decl_ref(sym, _):
            return _dag_eval_expr_decl_ref[H](
                sym,
                f_id,
                a_idx,
                cur,
                f_scope,
                eff_site,
                f_req,
                f_uneval,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                early_ret,
            )
        case _:
            return _dag_eval_expr_ops_if_fn[H](
                f_id,
                a_idx,
                cur,
                f_scope,
                eff_site,
                f_req,
                f_uneval,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                early_ret,
            )


@inline(.never)
def _dag_eval_expr_sub_attr_or_leaf[
    H: ComptimeEvalDispatch
](
    frame_expr_id: ExprId,
    f_id: FileId,
    a_idx: UInt32,
    cur: ExprId,
    f_scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut early_ret: Bool,
) -> EvalResult:
    var node = dm.files.asts[Int(a_idx)].get_expr(cur)
    match node.kind:
        case .subscript(sub_b, sub_s):
            return _dag_eval_expr_subscript[H](
                frame_expr_id,
                sub_b,
                sub_s,
                f_id,
                a_idx,
                cur,
                f_scope,
                eff_site,
                int_tid,
                f_req,
                f_uneval,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                early_ret,
            )
        case .attr_ref(base_e, msym, _):
            return _dag_eval_expr_attr_ref[H](
                base_e,
                msym,
                f_id,
                a_idx,
                cur,
                f_scope,
                eff_site,
                f_req,
                f_uneval,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                early_ret,
            )
        case _:
            early_ret = True
            var res = _eval_comptime_ast_expr_leaf[H](
                f_id,
                a_idx,
                frame_expr_id,
                cur,
                f_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                f_req,
                f_uneval,
            )
            if res.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return res^
            last_res = res^

            early_ret = False
            return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_eval_expr[
    H: ComptimeEvalDispatch
](
    var frame: _AstDagFrame,
    int_tid: TypeId,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut early_ret: Bool,
) -> EvalResult:
    if not ctx.budget.consume_step():
        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
        early_ret = True
        if ctx.budget.was_cancelled:
            return EvalResult.failed(DiagId.INVALID)
        var sp = dm.files.asts[Int(frame.ast_idx)].expr_span(
            frame.expr_id
        ) if frame.expr_id.is_valid() else FileSpan.INVALID
        var did = ctx._emit_diag(
            diag,
            "comptime-step-limit",
            sp,
            "comptime evaluation exceeded step limit",
        )
        return EvalResult.failed(did)
    if not frame.expr_id.is_valid():
        last_res = EvalResult.ok(PValue.none_val())
        early_ret = False
        return EvalResult.ok(PValue.none_val())
    var cur = dm.files.asts[Int(frame.ast_idx)].unwrap_parens(frame.expr_id)
    if not cur.is_valid():
        last_res = EvalResult.ok(PValue.none_val())
        early_ret = False
        return EvalResult.ok(PValue.none_val())
    var f_id = frame.file_id
    var a_idx = frame.ast_idx
    var f_scope = frame.scope
    var f_req = frame.require_comptime
    var f_uneval = frame.is_unevaluated
    var node = dm.files.asts[Int(a_idx)].get_expr(cur)
    var eff_site = node.span
    match node.kind:
        case .tuple_lit(_) | .list_lit(_) | .decl_ref(_, _) | .unary_op(
            _, _
        ) | .binary_op(_, _, _) | .if_else(_, _, _) | .fn_type(_):
            return _dag_eval_expr_primary_or_ops[H](
                f_id,
                a_idx,
                cur,
                f_scope,
                eff_site,
                int_tid,
                f_req,
                f_uneval,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                early_ret,
            )
        case _:
            return _dag_eval_expr_sub_attr_or_leaf[H](
                frame.expr_id,
                f_id,
                a_idx,
                cur,
                f_scope,
                eff_site,
                int_tid,
                f_req,
                f_uneval,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                early_ret,
            )
