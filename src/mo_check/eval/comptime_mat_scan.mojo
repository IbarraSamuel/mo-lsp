"""Phase 4 compile-time materialization and runtime-value boundary scanners."""

from std.collections import (
    ImmSpan,
    List,
    Optional,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclKind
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
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import TypeKind
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import (
    AstCompClause,
    AstConstraint,
    AstDefDecl,
    AstMagicKind,
    AstParamSpec,
    AstUnaryOp,
)
from .assumptions import (
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
)
from .comptime_mem import materialize_pvalue
from .stage1_fold import eval_param_expr_with_inliner
from .comptime_core import (
    ComptimeCFContext,
    ComptimeCFResult,
    ComptimeEvalDispatch,
    _CT_LIST_BLOB_TAG,
    _collect_ast_target_syms,
    _eval_diag_id,
    _extract_tuple_elem_types,
    _is_safe_std_container_or_tuple_type,
    _lookup_std_decl_by_name,
    _shadow_runtime_syms_in_frame,
    _unwrap_import_decl,
    _unwrap_ref_and_canon,
)
from .comptime_params_where import (
    _check_type_ann_struct_where,
    _is_implicitly_copyable_struct_impl,
)
from .comptime_type_resolve import (
    _is_call_resolved_to_staticmethod,
    _is_comptime_alias_attr_or_sub,
    _is_param_subscript_base,
    _is_runtime_var_expr,
    _is_staticmethod_fn_decl,
    _lookup_lexical_cf,
    _lookup_with_wildcards_cf,
    _resolve_attr_callee,
    _resolve_comptime_field_type_for_mat,
    _select_fn_candidate,
    _should_scan_static_receiver,
)


def _eval_runtime_scoped_block[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    stmts: List[StmtId],
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    in_fn_body: Bool,
    loop_iter_idx: Optional[UInt64] = None,
    interpret_runtime: Bool = False,
    shadow_syms: List[UInt32] = List[UInt32](),
) -> ComptimeCFResult:
    var fdepth = ctx.push_frame()
    var saved_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
    var saved_rt_types = cf_ctx.exec.runtime_arg_types.copy()
    var saved_enc = cf_ctx.exec.encountered_var_decls.copy()
    var saved_enc_alias = cf_ctx.exec.encountered_alias_decls.copy()
    var saved_imm = cf_ctx.exec.immutable_bindings.copy()
    for si in range(len(shadow_syms)):
        var ssym = shadow_syms[si]
        if ssym != 0 and ssym != StringInterner.SYM_WILDCARD:
            cf_ctx.exec.runtime_arg_syms.add(ssym)
            _ = cf_ctx.exec.runtime_arg_types.pop(ssym, default=TypeId.INVALID)
            _ = cf_ctx.exec.immutable_bindings.discard(ssym)
            ctx.shadow_local(ssym)
    var res = H.eval_comptime_block(
        file_id,
        ast_idx,
        stmts,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        in_fn_body=in_fn_body,
        interpret_runtime=interpret_runtime,
        loop_iter_idx=loop_iter_idx,
    )
    cf_ctx.exec.immutable_bindings = saved_imm^
    cf_ctx.exec.encountered_alias_decls = saved_enc_alias^
    cf_ctx.exec.encountered_var_decls = saved_enc^
    cf_ctx.exec.runtime_arg_syms = saved_rt_syms^
    cf_ctx.exec.runtime_arg_types = saved_rt_types^
    ctx.pop_frame(fdepth)
    return res^


def _struct_type_name(dm: DeclMaterializer, stid: TypeId) -> String:
    var ct = dm.arenas.types.resolve_canonical(stid)
    if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(ct).kind:
            case .struct_type(sdecl, _):
                if dm.arenas.decls.is_valid_id(sdecl):
                    return String(
                        dm.arenas.interner.resolve_ref(
                            dm.arenas.decls.get_entry(sdecl).name_sym
                        )
                    )
            case .tuple_type(_):
                return String("Tuple")
            case _:
                pass
    return String("Value")


def _find_non_implicitly_copyable_in_pvalue[
    H: ComptimeEvalDispatch
](
    pv: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> Optional[Tuple[TypeId, String]]:
    if depth > 16:
        return None
    match pv:
        case .struct_val(stid, _) | .enum_val(stid, _, _):
            var ic_opt = _is_implicitly_copyable_struct_impl[H](
                dm, diag, stid, ctx, cf_ctx, span
            )
            if case .some(is_ic) = ic_opt:
                if not is_ic:
                    return (stid, _struct_type_name(dm, stid))
            return None
        case .mem_ref_val(raw_id, ltid):
            if (raw_id & _CT_LIST_BLOB_TAG) != 0:
                var lname = _struct_type_name(dm, ltid) if (
                    ltid.is_valid() and ltid != dm.arenas.types.type_type()
                ) else String("")
                if lname.byte_length() == 0 or lname == "Value":
                    var lidx = Int(raw_id & UInt32(0x3FFF_FFFF))
                    if lidx < len(cf_ctx.exec.ct_list_kind_names):
                        lname = cf_ctx.exec.ct_list_kind_names[lidx]
                    else:
                        lname = String("List")
                return (ltid, lname)
            return None
        case .param_list_val(pl_tid, espan):
            if pl_tid.is_valid() and pl_tid != dm.arenas.types.type_type():
                var cpl = dm.arenas.types.resolve_canonical(pl_tid)
                if cpl.is_valid() and Int(cpl.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(cpl).kind:
                        case .struct_type(_, _):
                            if case .some(is_ic) = (
                                _is_implicitly_copyable_struct_impl[H](
                                    dm, diag, cpl, ctx, cf_ctx, span
                                )
                            ):
                                if not is_ic:
                                    return (cpl, _struct_type_name(dm, cpl))
                        case .pop_array_type(_, _):
                            return (cpl, String("Array"))
                        case _:
                            pass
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
                    span,
                    emit_div_zero_error=False,
                )
                if eev.kind != EvalOutcomeKind.error_poisoned:
                    if case .some(
                        hit
                    ) = _find_non_implicitly_copyable_in_pvalue[H](
                        eev.value, dm, diag, ctx, cf_ctx, span, depth + 1
                    ):
                        return hit
            return None
        case .symbolic_param_expr(spe):
            if spe.is_valid() and Int(spe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .param_decl_ref(ad_raw, pt) = (
                    dm.arenas.param_exprs.nodes[Int(spe.raw)]
                ):
                    var ad_raw_id = ad_raw
                    var pt_id = pt
                    var ad = _unwrap_import_decl(dm, diag, ad_raw_id, span)
                    if (
                        dm.arenas.decls.is_valid_id(ad)
                        and dm.arenas.decls.get_entry(ad).kind
                        == DeclKind.alias_decl
                        and pt_id.is_valid()
                    ):
                        var ic_opt = _is_implicitly_copyable_struct_impl[H](
                            dm, diag, pt_id, ctx, cf_ctx, span
                        )
                        if case .some(is_ic) = ic_opt:
                            if not is_ic:
                                return (pt_id, _struct_type_name(dm, pt_id))
            return None
        case _:
            return None


def _scan_comptime_cond_for_runtime_value[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    fallback_span: FileSpan,
    depth: Int = 0,
) -> Optional[DiagId]:
    """Scans short-circuited or untaken comptime condition ASTs for runtime variables without evaluating values/division.
    """
    if depth > 24 or not expr_id.is_valid():
        return None
    var cur = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not cur.is_valid():
        return None
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    var eff_site = node.span if node.span.file.is_valid() else fallback_span
    match node.kind:
        case .decl_ref(sym, _):
            if ctx.lookup_local(sym):
                return None
            var sym_id: UInt32 = sym
            if (
                sym_id in cf_ctx.exec.runtime_arg_syms
                and sym_id not in cf_ctx.exec.variadic_pack_syms
            ):
                var vname = String(dm.arenas.interner.resolve_ref(sym_id))
                return ctx._emit_diag(
                    diag,
                    "non-comptime-value-in-comptime",
                    eff_site,
                    "non-comptime value '"
                    + vname
                    + "' cannot be used in comptime expression",
                )
            var hits = _lookup_lexical_cf(dm, cf_ctx, scope, sym_id)
            if len(hits) == 0:
                try:
                    hits = _lookup_with_wildcards_cf(
                        dm, diag, cf_ctx, scope, sym_id, eff_site
                    )
                except:
                    hits = List[DeclId]()
            if len(hits) > 0:
                var d = _unwrap_import_decl(dm, diag, hits[0], eff_site)
                if ctx.lookup_decl(d):
                    return None
                var e = dm.arenas.decls.get_entry(d).copy()
                if (
                    e.kind == DeclKind.var_decl
                    and sym_id not in cf_ctx.exec.variadic_pack_syms
                ):
                    var vname = String(dm.arenas.interner.resolve_ref(sym_id))
                    return ctx._emit_diag(
                        diag,
                        "non-comptime-value-in-comptime",
                        eff_site,
                        "non-comptime value '"
                        + vname
                        + "' cannot be used in comptime expression",
                    )
            return None
        case .unary_op(_, inner):
            return _scan_comptime_cond_for_runtime_value[H](
                file_id,
                ast_idx,
                inner,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                depth + 1,
            )
        case .binary_op(_, lhs, rhs):
            var ld = _scan_comptime_cond_for_runtime_value[H](
                file_id,
                ast_idx,
                lhs,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                depth + 1,
            )
            if ld:
                return ld
            return _scan_comptime_cond_for_runtime_value[H](
                file_id,
                ast_idx,
                rhs,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                depth + 1,
            )
        case .chained_cmp(ops_span, _):
            var ov = dm.files.asts[Int(ast_idx)].view_expr_ids(ops_span)
            var ops = List[ExprId](capacity=len(ov))
            for i in range(len(ov)):
                ops.append(ov[i])
            for i in range(len(ops)):
                var od = _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    ops[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    depth + 1,
                )
                if od:
                    return od
            return None
        case .if_else(then_e, cond_e, else_e):
            var cd = _scan_comptime_cond_for_runtime_value[H](
                file_id,
                ast_idx,
                cond_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                depth + 1,
            )
            if cd:
                return cd
            var td = _scan_comptime_cond_for_runtime_value[H](
                file_id,
                ast_idx,
                then_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                depth + 1,
            )
            if td:
                return td
            return _scan_comptime_cond_for_runtime_value[H](
                file_id,
                ast_idx,
                else_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                depth + 1,
            )
        case .tuple_lit(espan) | .list_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var subs = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                subs.append(ev[i])
            for i in range(len(subs)):
                var sd = _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    subs[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    depth + 1,
                )
                if sd:
                    return sd
            return None
        case .dict_lit(espan) | .set_init_lit(espan):
            var dv = dm.files.asts[Int(ast_idx)].view_dict_entries(espan)
            var entries = List[Tuple[ExprId, ExprId]](capacity=len(dv))
            for i in range(len(dv)):
                entries.append((dv[i].key, dv[i].value))
            for i in range(len(entries)):
                if entries[i][0].is_valid():
                    var kd = _scan_comptime_cond_for_runtime_value[H](
                        file_id,
                        ast_idx,
                        entries[i][0],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_site,
                        depth + 1,
                    )
                    if kd:
                        return kd
                if entries[i][1].is_valid():
                    var vd = _scan_comptime_cond_for_runtime_value[H](
                        file_id,
                        ast_idx,
                        entries[i][1],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_site,
                        depth + 1,
                    )
                    if vd:
                        return vd
            return None
        case .slice_lit(start_e, stop_e, step_e):
            if start_e.is_valid():
                var d1 = _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    start_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    depth + 1,
                )
                if d1:
                    return d1
            if stop_e.is_valid():
                var d2 = _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    stop_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    depth + 1,
                )
                if d2:
                    return d2
            if step_e.is_valid():
                return _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    step_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    depth + 1,
                )
            return None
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
                    if case .some(tmat_err) = _check_container_or_comp_mat[H](
                        file_id,
                        ast_idx,
                        alist[i],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_site,
                        in_type_of=True,
                        check_leaf_mat=False,
                    ):
                        return tmat_err
                return None
            for i in range(len(alist)):
                var ad = _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    alist[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    depth + 1,
                )
                if ad:
                    return ad
            return None
        case .attr_ref(base_e, msym_a, _):
            var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
            if bu.is_valid():
                var bk = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
                if case .self_type_lit() = bk:
                    return None
                if case .decl_ref(bsym, _) = bk:
                    if bsym == StringInterner.SYM_SELF_TYPE:
                        return None
                    var bsym_u: UInt32 = bsym
                    if (
                        bsym_u in cf_ctx.exec.runtime_arg_syms
                        and not ctx.lookup_local(bsym_u)
                    ):
                        if case .some(rt_tid_a) = (
                            cf_ctx.exec.runtime_arg_types.find(bsym_u)
                        ):
                            var rt_ca = _unwrap_ref_and_canon(rt_tid_a, dm)
                            for _ in range(4):
                                if not rt_ca.is_valid() or Int(
                                    rt_ca.raw
                                ) >= Int(dm.arenas.types.count()):
                                    break
                                if case .generator_type(_, rt_gba, _) = (
                                    dm.arenas.types.get(rt_ca).kind
                                ):
                                    var rt_gbca = _unwrap_ref_and_canon(
                                        rt_gba, dm
                                    )
                                    if rt_gbca.is_valid() and Int(
                                        rt_gbca.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .meta_type(rt_gma) = (
                                            dm.arenas.types.get(rt_gbca).kind
                                        ):
                                            rt_ca = _unwrap_ref_and_canon(
                                                rt_gma, dm
                                            )
                                            continue
                                        rt_ca = rt_gbca
                                        continue
                                break
                            if rt_ca.is_valid() and Int(rt_ca.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(rt_sd_ar, _) = (
                                    dm.arenas.types.get(rt_ca).kind
                                ):
                                    var rt_sd_a = _unwrap_import_decl(
                                        dm, diag, rt_sd_ar, eff_site
                                    )
                                    if dm.arenas.decls.is_valid_id(
                                        rt_sd_a
                                    ) and dm.arenas.decls.has_signature(
                                        rt_sd_a
                                    ):
                                        var rt_sig_a = (
                                            dm.arenas.decls.get_signature(
                                                rt_sd_a
                                            ).copy()
                                        )
                                        var rt_pds_a = (
                                            dm.arenas.decls.decl_ids_view(
                                                rt_sig_a.param_decls
                                            )
                                        )
                                        for rpi_a in range(len(rt_pds_a)):
                                            if (
                                                dm.arenas.decls.is_valid_id(
                                                    rt_pds_a[rpi_a]
                                                )
                                                and dm.arenas.decls.get_entry(
                                                    rt_pds_a[rpi_a]
                                                ).name_sym
                                                == msym_a
                                            ):
                                                return None
                                        if rt_sig_a.members_scope.is_valid():
                                            var mhits_a = (
                                                dm.arenas.scopes.lookup_local(
                                                    rt_sig_a.members_scope,
                                                    msym_a,
                                                )
                                            )
                                            for mhi_a in range(len(mhits_a)):
                                                var mhd_a = _unwrap_import_decl(
                                                    dm,
                                                    diag,
                                                    mhits_a[mhi_a],
                                                    eff_site,
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    mhd_a
                                                ):
                                                    var mhk_a = dm.arenas.decls.get_entry(
                                                        mhd_a
                                                    ).kind
                                                    if (
                                                        mhk_a
                                                        == DeclKind.param_decl
                                                        or mhk_a
                                                        == DeclKind.alias_decl
                                                    ):
                                                        return None
            if _is_comptime_alias_attr_or_sub[H](
                file_id, ast_idx, cur, scope, dm, diag, ctx, cf_ctx, eff_site
            ):
                return _scan_type_ann_runtime_params[H](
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
            return _scan_comptime_cond_for_runtime_value[H](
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
        case .subscript(sub_b, sub_s):
            var bd = _scan_comptime_cond_for_runtime_value[H](
                file_id,
                ast_idx,
                sub_b,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                depth + 1,
            )
            if bd:
                return bd
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s)
            var slist = List[ExprId](capacity=len(sview))
            for i in range(len(sview)):
                slist.append(sview[i].value)
            for i in range(len(slist)):
                var sd = _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    slist[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    depth + 1,
                )
                if sd:
                    return sd
            return None
        case .call(callee, args_span):
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
            var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
            var alist = List[ExprId](capacity=len(aview))
            for i in range(len(aview)):
                alist.append(aview[i].value)
            if cu.is_valid():
                if case .decl_ref(csym, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                ):
                    if (
                        is_builtin_type_of_callee(
                            dm.arenas,
                            dm.pg,
                            dm.import_resolved_target,
                            scope,
                            csym,
                        )
                        or csym == StringInterner.SYM_ORIGIN_OF
                        or csym == StringInterner.SYM_DUNDER_ORIGIN_OF
                    ):
                        for i in range(len(alist)):
                            if case .some(tmat_err) = (
                                _check_container_or_comp_mat[H](
                                    file_id,
                                    ast_idx,
                                    alist[i],
                                    scope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    eff_site,
                                    in_type_of=True,
                                    check_leaf_mat=False,
                                )
                            ):
                                return tmat_err
                        return None
            var skip_attr_rec = False
            var attr_sargs = List[ExprId]()
            if cu.is_valid():
                var ckind = dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                var attr_rec_e = ExprId.INVALID
                var attr_msym = UInt32(0)
                var has_attr_callee = False
                var sarg_kws = List[UInt32]()
                if case .attr_ref(rec_e, msym, _) = ckind:
                    attr_rec_e = rec_e
                    attr_msym = msym
                    has_attr_callee = True
                elif case .subscript(sb, sargs_span) = ckind:
                    var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sb)
                    if sbu.is_valid():
                        if case .attr_ref(rec_e, msym, _) = (
                            dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
                        ):
                            attr_rec_e = rec_e
                            attr_msym = msym
                            has_attr_callee = True
                            var sv = dm.files.asts[Int(ast_idx)].view_call_args(
                                sargs_span
                            )
                            for si in range(len(sv)):
                                attr_sargs.append(sv[si].value)
                                sarg_kws.append(sv[si].keyword_sym)
                if has_attr_callee:
                    var resolved = _resolve_attr_callee[H](
                        file_id,
                        ast_idx,
                        attr_rec_e,
                        attr_msym,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_site,
                    )
                    if resolved.matched and len(resolved.fn_hits) > 0:
                        if case .some(cand_fd) = _select_fn_candidate(
                            resolved.fn_hits,
                            len(attr_sargs),
                            sarg_kws,
                            len(alist),
                            dm,
                            diag,
                            eff_site,
                            receiver_is_instance=resolved.receiver_is_instance,
                        ):
                            var cand_is_static = _is_staticmethod_fn_decl(
                                cand_fd, dm, diag, eff_site
                            )
                            if (
                                not cand_is_static
                                and resolved.receiver_is_instance
                                and len(resolved.fn_hits) > 1
                            ):
                                if case .some(
                                    st_cand_fd
                                ) = _select_fn_candidate(
                                    resolved.fn_hits,
                                    len(attr_sargs),
                                    sarg_kws,
                                    len(alist),
                                    dm,
                                    diag,
                                    eff_site,
                                    receiver_is_instance=False,
                                ):
                                    if _is_staticmethod_fn_decl(
                                        st_cand_fd, dm, diag, eff_site
                                    ):
                                        cand_is_static = True
                            if cand_is_static:
                                skip_attr_rec = (
                                    not _should_scan_static_receiver[H](
                                        file_id,
                                        ast_idx,
                                        attr_rec_e,
                                        scope,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                    )
                                )
                        else:
                            var all_static = True
                            for fhi in range(len(resolved.fn_hits)):
                                if not _is_staticmethod_fn_decl(
                                    resolved.fn_hits[fhi], dm, diag, eff_site
                                ):
                                    all_static = False
                                    break
                            if all_static:
                                skip_attr_rec = (
                                    not _should_scan_static_receiver[H](
                                        file_id,
                                        ast_idx,
                                        attr_rec_e,
                                        scope,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                    )
                                )
            if skip_attr_rec:
                for si in range(len(attr_sargs)):
                    var sd = _scan_comptime_cond_for_runtime_value[H](
                        file_id,
                        ast_idx,
                        attr_sargs[si],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_site,
                        depth + 1,
                    )
                    if sd:
                        return sd
            else:
                var cd = _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    callee,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    depth + 1,
                )
                if cd:
                    return cd
            for i in range(len(alist)):
                var ad = _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    alist[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                    depth + 1,
                )
                if ad:
                    return ad
            return None
        case .list_comp(_, _) | .set_comp(_, _) | .dict_comp(_, _, _):
            return ctx._emit_diag(
                diag,
                "non-comptime-value-in-comptime",
                eff_site,
                "comprehension must execute in runtime contexts",
            )
        case _:
            return None


def _check_comp_runtime_materialization[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_a: ExprId,
    expr_b: ExprId,
    clauses_span: SliceSpan,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int,
) -> Optional[DiagId]:
    var cview = dm.files.asts[Int(ast_idx)].view_comp_clauses(clauses_span)
    var clauses = List[AstCompClause](capacity=len(cview))
    for i in range(len(cview)):
        clauses.append(cview[i])
    var fdepth = ctx.push_frame()
    var saved_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
    var saved_rt_types = cf_ctx.exec.runtime_arg_types.copy()
    var err: Optional[DiagId] = None
    for ci in range(len(clauses)):
        var cl = clauses[ci]
        if cl.is_for:
            if cl.expr.is_valid():
                err = _check_runtime_comptime_materialization[H](
                    file_id,
                    ast_idx,
                    cl.expr,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if err:
                    break
            if cl.target.is_valid():
                var tleaves = List[Tuple[UInt32, FileSpan]]()
                _collect_ast_target_syms(
                    dm.files.asts[Int(ast_idx)], cl.target, tleaves
                )
                var tsyms = List[UInt32](capacity=len(tleaves))
                for ti in range(len(tleaves)):
                    tsyms.append(tleaves[ti][0])
                _shadow_runtime_syms_in_frame(tsyms, ctx, cf_ctx)
        else:
            if cl.expr.is_valid():
                err = _check_runtime_comptime_materialization[H](
                    file_id,
                    ast_idx,
                    cl.expr,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if err:
                    break
    if not err and expr_a.is_valid():
        err = _check_runtime_comptime_materialization[H](
            file_id,
            ast_idx,
            expr_a,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            depth + 1,
        )
    if not err and expr_b.is_valid():
        err = _check_runtime_comptime_materialization[H](
            file_id,
            ast_idx,
            expr_b,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            depth + 1,
        )
    cf_ctx.exec.runtime_arg_syms = saved_rt_syms^
    cf_ctx.exec.runtime_arg_types = saved_rt_types^
    ctx.pop_frame(fdepth)
    return err


def _check_runtime_comptime_materialization[
    H: ComptimeEvalDispatch
](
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
    if depth > 128:
        return None
    var iu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not iu.is_valid():
        return None
    var ekind = dm.files.asts[Int(ast_idx)].get_expr(iu).kind
    if case .list_comp(elem, cspan) = ekind:
        return _check_comp_runtime_materialization[H](
            file_id,
            ast_idx,
            elem,
            ExprId.INVALID,
            cspan,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            depth,
        )
    if case .set_comp(elem, cspan) = ekind:
        return _check_comp_runtime_materialization[H](
            file_id,
            ast_idx,
            elem,
            ExprId.INVALID,
            cspan,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            depth,
        )
    if case .dict_comp(k_e, v_e, cspan) = ekind:
        return _check_comp_runtime_materialization[H](
            file_id,
            ast_idx,
            k_e,
            v_e,
            cspan,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            depth,
        )
    if case .tuple_lit(espan) = ekind:
        var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
        var subs = List[ExprId](capacity=len(ev))
        for i in range(len(ev)):
            subs.append(ev[i])
        for i in range(len(subs)):
            var d = _check_runtime_comptime_materialization[H](
                file_id,
                ast_idx,
                subs[i],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
            if d:
                return d
        return None
    if case .list_lit(espan) = ekind:
        var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
        var subs = List[ExprId](capacity=len(ev))
        for i in range(len(ev)):
            subs.append(ev[i])
        for i in range(len(subs)):
            var d = _check_runtime_comptime_materialization[H](
                file_id,
                ast_idx,
                subs[i],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
            if d:
                return d
        return None
    if case .dict_lit(espan) = ekind:
        var dv = dm.files.asts[Int(ast_idx)].view_dict_entries(espan)
        var entries = List[Tuple[ExprId, ExprId]](capacity=len(dv))
        for i in range(len(dv)):
            entries.append((dv[i].key, dv[i].value))
        for i in range(len(entries)):
            if entries[i][0].is_valid():
                var kd = _check_runtime_comptime_materialization[H](
                    file_id,
                    ast_idx,
                    entries[i][0],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if kd:
                    return kd
            if entries[i][1].is_valid():
                var vd = _check_runtime_comptime_materialization[H](
                    file_id,
                    ast_idx,
                    entries[i][1],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if vd:
                    return vd
        return None
    if case .set_init_lit(espan) = ekind:
        var dv = dm.files.asts[Int(ast_idx)].view_dict_entries(espan)
        var entries = List[Tuple[ExprId, ExprId]](capacity=len(dv))
        for i in range(len(dv)):
            entries.append((dv[i].key, dv[i].value))
        for i in range(len(entries)):
            if entries[i][0].is_valid():
                var kd = _check_runtime_comptime_materialization[H](
                    file_id,
                    ast_idx,
                    entries[i][0],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if kd:
                    return kd
            if entries[i][1].is_valid():
                var vd = _check_runtime_comptime_materialization[H](
                    file_id,
                    ast_idx,
                    entries[i][1],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if vd:
                    return vd
        return None
    if case .slice_lit(s_start, s_stop, s_step) = ekind:
        if s_start.is_valid():
            var d1 = _check_runtime_comptime_materialization[H](
                file_id,
                ast_idx,
                s_start,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
            if d1:
                return d1
        if s_stop.is_valid():
            var d2 = _check_runtime_comptime_materialization[H](
                file_id,
                ast_idx,
                s_stop,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
            if d2:
                return d2
        if s_step.is_valid():
            return _check_runtime_comptime_materialization[H](
                file_id,
                ast_idx,
                s_step,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
        return None
    if case .if_else(then_e, cond_e, else_e) = ekind:
        var cd = _check_runtime_comptime_materialization[H](
            file_id,
            ast_idx,
            cond_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            depth + 1,
        )
        if cd:
            return cd
        var td = _check_runtime_comptime_materialization[H](
            file_id,
            ast_idx,
            then_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            depth + 1,
        )
        if td:
            return td
        return _check_runtime_comptime_materialization[H](
            file_id,
            ast_idx,
            else_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            depth + 1,
        )
    if case .binary_op(_, lhs, rhs) = ekind:
        var ld = _check_runtime_comptime_materialization[H](
            file_id,
            ast_idx,
            lhs,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            depth + 1,
        )
        if ld:
            return ld
        return _check_runtime_comptime_materialization[H](
            file_id,
            ast_idx,
            rhs,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            depth + 1,
        )
    if case .chained_cmp(ops_span, _) = ekind:
        var ov = dm.files.asts[Int(ast_idx)].view_expr_ids(ops_span)
        var ops = List[ExprId](capacity=len(ov))
        for i in range(len(ov)):
            ops.append(ov[i])
        for i in range(len(ops)):
            var d = _check_runtime_comptime_materialization[H](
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
            )
            if d:
                return d
        return None
    if case .magic_call(mk, args_span) = ekind:
        var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
        var alist = List[ExprId](capacity=len(aview))
        for i in range(len(aview)):
            alist.append(aview[i].value)
        if (
            mk == AstMagicKind.magic_type_of
            or mk == AstMagicKind.magic_origin_of
        ):
            for i in range(len(alist)):
                if case .some(tmat_err) = _check_container_or_comp_mat[H](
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
                    return tmat_err
            return None
        for i in range(len(alist)):
            var d = _check_runtime_comptime_materialization[H](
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
            )
            if d:
                return d
        return None
    if case .call(callee, args_span) = ekind:
        var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
        var alist = List[ExprId](capacity=len(aview))
        for i in range(len(aview)):
            alist.append(aview[i].value)
        var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
        var skip_call_mat = False
        var skip_callee_mat = False
        var rec_mat_expr = ExprId.INVALID
        var callee_is_sub_attr = False
        var callee_is_sub = False
        var sub_args_for_mat = List[ExprId]()
        var callee_target = cu
        if cu.is_valid():
            var cnode = dm.files.asts[Int(ast_idx)].get_expr(cu)
            if case .subscript(sb_m, sargs_span_m) = cnode.kind:
                callee_is_sub = True
                callee_target = dm.files.asts[Int(ast_idx)].unwrap_parens(sb_m)
                var sview_m = dm.files.asts[Int(ast_idx)].view_call_args(
                    sargs_span_m
                )
                for si in range(len(sview_m)):
                    sub_args_for_mat.append(sview_m[si].value)
            if callee_target.is_valid():
                var ct_kind = (
                    dm.files.asts[Int(ast_idx)].get_expr(callee_target).kind
                )
                if case .decl_ref(fsym_m, _) = ct_kind:
                    if (
                        is_builtin_type_of_callee(
                            dm.arenas,
                            dm.pg,
                            dm.import_resolved_target,
                            scope,
                            fsym_m,
                        )
                        or fsym_m == StringInterner.SYM_ORIGIN_OF
                        or fsym_m == StringInterner.SYM_DUNDER_ORIGIN_OF
                    ):
                        for i in range(len(alist)):
                            if case .some(tmat_err) = (
                                _check_container_or_comp_mat[H](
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
                                )
                            ):
                                return tmat_err
                        return None
                    if (
                        fsym_m == StringInterner.SYM_MATERIALIZE
                        or fsym_m == StringInterner.SYM_GETITEM_PARAM
                        or fsym_m == StringInterner.SYM_IS_DEFINED
                        or fsym_m == StringInterner.SYM_GET_DEFINED_INT
                        or fsym_m == StringInterner.SYM_GET_DEFINED_BOOL
                        or fsym_m == StringInterner.SYM_GET_DEFINED_STRING
                    ):
                        skip_call_mat = True
                elif case .attr_ref(rec_e_m, _, _) = ct_kind:
                    if callee_is_sub:
                        callee_is_sub_attr = True
                    var rmu = dm.files.asts[Int(ast_idx)].unwrap_parens(rec_e_m)
                    var is_ct_ns = False
                    if rmu.is_valid():
                        var rmk = dm.files.asts[Int(ast_idx)].get_expr(rmu).kind
                        if case .decl_ref(rsym_m, _) = rmk:
                            var rk_m = StdSymbols.classify_sym(
                                rsym_m, dm.arenas.interner
                            )[0]
                            if (
                                rk_m == StdSymbolKind.compilation_target
                                or rk_m == StdSymbolKind.type_list
                                or rk_m == StdSymbolKind.parameter_list
                                or rsym_m == StringInterner.SYM_REFLECT
                                or rk_m == StdSymbolKind.reflected
                            ):
                                is_ct_ns = True
                        elif case .subscript(rsb_m, _) = rmk:
                            var rsbu_m = dm.files.asts[
                                Int(ast_idx)
                            ].unwrap_parens(rsb_m)
                            if rsbu_m.is_valid():
                                if case .decl_ref(rsym_m, _) = (
                                    dm.files.asts[Int(ast_idx)]
                                    .get_expr(rsbu_m)
                                    .kind
                                ):
                                    if (
                                        rsym_m == StringInterner.SYM_REFLECT
                                        or StdSymbols.classify_sym(
                                            rsym_m, dm.arenas.interner
                                        )[0]
                                        == StdSymbolKind.reflected
                                    ):
                                        is_ct_ns = True
                    if is_ct_ns:
                        skip_call_mat = True
                    elif _is_call_resolved_to_staticmethod[H](
                        file_id,
                        ast_idx,
                        cu,
                        len(alist),
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                    ):
                        skip_callee_mat = True
                    elif _is_comptime_alias_attr_or_sub[H](
                        file_id,
                        ast_idx,
                        callee_target,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                    ):
                        var atr_tok = ctx.begin_speculative_diags()
                        var atr = H.eval_comptime_ast_expr(
                            file_id,
                            ast_idx,
                            callee_target,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            require_comptime=False,
                            is_unevaluated=True,
                        )
                        ctx.discard_speculative_diags(atr_tok, diag)
                        ctx.end_speculative_diags(atr_tok, diag, commit=False)
                        var is_alias_ctor = False
                        if atr.kind != EvalOutcomeKind.error_poisoned:
                            match atr.value:
                                case .type_val(_) | .singleton_val(
                                    _
                                ) | .generator_val(_, _):
                                    is_alias_ctor = True
                                case _:
                                    pass
                        if is_alias_ctor:
                            skip_callee_mat = True
                        else:
                            rec_mat_expr = rec_e_m
                    else:
                        rec_mat_expr = rec_e_m
        if skip_call_mat:
            return None
        if rec_mat_expr.is_valid():
            var rmat = _check_runtime_comptime_materialization[H](
                file_id,
                ast_idx,
                rec_mat_expr,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
            if rmat:
                return rmat
        elif not callee_is_sub_attr and not skip_callee_mat and cu.is_valid():
            var cmat = _check_runtime_comptime_materialization[H](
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
            )
            if cmat:
                return cmat
        if callee_is_sub_attr and not _is_param_subscript_base[H](
            file_id, ast_idx, callee_target, scope, dm, diag, ctx, cf_ctx, span
        ):
            for si in range(len(sub_args_for_mat)):
                var smat = _check_runtime_comptime_materialization[H](
                    file_id,
                    ast_idx,
                    sub_args_for_mat[si],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if smat:
                    return smat
        for i in range(len(alist)):
            var amat = _check_runtime_comptime_materialization[H](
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
            )
            if amat:
                return amat
        return None
    var val_name = String("value")
    var av_opt: Optional[EvalResult] = None
    var attr_base_e = ExprId.INVALID
    var attr_msym = UInt32(0)
    if case .unary_op(uop, inner) = ekind:
        if uop == AstUnaryOp.comptime_expr:
            av_opt = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                inner,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
        else:
            return _check_runtime_comptime_materialization[H](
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
    elif case .decl_ref(asym, _) = ekind:
        var asym_id: UInt32 = asym
        val_name = String(dm.arenas.interner.resolve_ref(asym_id))
        if case .some(lv) = ctx.lookup_local(asym_id):
            av_opt = EvalResult.ok(lv)
        elif asym_id not in cf_ctx.exec.runtime_arg_syms:
            var ahits = _lookup_lexical_cf(dm, cf_ctx, scope, asym_id)
            if len(ahits) == 0:
                try:
                    ahits = _lookup_with_wildcards_cf(
                        dm, diag, cf_ctx, scope, asym_id, span
                    )
                except:
                    ahits = List[DeclId]()
            if len(ahits) > 0:
                var ad = _unwrap_import_decl(dm, diag, ahits[0], span)
                if (
                    dm.arenas.decls.is_valid_id(ad)
                    and dm.arenas.decls.get_entry(ad).kind
                    == DeclKind.alias_decl
                ):
                    av_opt = H.eval_alias_decl_value(
                        ad, dm, diag, ctx, cf_ctx, span
                    )
    elif case .attr_ref(base_e, msym, _) = ekind:
        var base_u = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
        if base_u.is_valid():
            if case .subscript(sub_inner_b, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(base_u).kind
            ):
                var is_gen_sub = False
                var sbr_tok0 = ctx.begin_speculative_diags()
                var sbr = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    sub_inner_b,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=True,
                )
                ctx.discard_speculative_diags(sbr_tok0, diag)
                ctx.end_speculative_diags(sbr_tok0, diag, commit=False)
                if sbr.kind != EvalOutcomeKind.error_poisoned:
                    if case .generator_val(_, _) = sbr.value:
                        is_gen_sub = True
                if not is_gen_sub and _is_comptime_alias_attr_or_sub[H](
                    file_id, ast_idx, base_u, scope, dm, diag, ctx, cf_ctx, span
                ):
                    var bmat = _check_runtime_comptime_materialization[H](
                        file_id,
                        ast_idx,
                        base_u,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    )
                    if bmat:
                        return bmat
        if _is_comptime_alias_attr_or_sub[H](
            file_id, ast_idx, iu, scope, dm, diag, ctx, cf_ctx, span
        ):
            attr_base_e = base_e
            attr_msym = msym
            val_name = String(dm.arenas.interner.resolve_ref(msym))
            var ga_tok = ctx.begin_speculative_diags()
            var ga_ev = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                iu,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            var ga_is_partial_unbound = False
            if ga_ev.kind == EvalOutcomeKind.error_poisoned:
                if case .error_pval(ga_ed) = ga_ev.value:
                    if diag.has_record(ga_ed):
                        if (
                            diag.get_record(ga_ed).code
                            == "undeclared-identifier"
                        ):
                            ga_is_partial_unbound = True
            if ga_is_partial_unbound:
                ctx.discard_speculative_diags(ga_tok, diag)
                ctx.end_speculative_diags(ga_tok, diag, commit=False)
            else:
                ctx.end_speculative_diags(ga_tok, diag, commit=True)
                av_opt = ga_ev^
    elif case .subscript(sub_b, sub_s) = ekind:
        var sub_bu_chk = dm.files.asts[Int(ast_idx)].unwrap_parens(sub_b)
        var sub_b_is_call = False
        if sub_bu_chk.is_valid():
            if case .call(_, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(sub_bu_chk).kind
            ):
                sub_b_is_call = True
        var is_gen_alias = False
        if not sub_b_is_call:
            var sbr_tok = ctx.begin_speculative_diags()
            var sbr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                sub_b,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=True,
            )
            ctx.discard_speculative_diags(sbr_tok, diag)
            ctx.end_speculative_diags(sbr_tok, diag, commit=False)
            if sbr.kind != EvalOutcomeKind.error_poisoned:
                if case .generator_val(gd_raw, _) = sbr.value:
                    var gd = _unwrap_import_decl(dm, diag, gd_raw, span)
                    if (
                        dm.arenas.decls.is_valid_id(gd)
                        and dm.arenas.decls.get_entry(gd).kind
                        == DeclKind.alias_decl
                    ):
                        is_gen_alias = True
        if is_gen_alias:
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s)
            var sargs = List[ExprId](capacity=len(sview))
            for i in range(len(sview)):
                sargs.append(sview[i].value)
            for i in range(len(sargs)):
                if case .some(serr) = H.check_type_of_container_mat(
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
            var ga_tok = ctx.begin_speculative_diags()
            var ga_ev = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                iu,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            var ga_is_partial_unbound = False
            if ga_ev.kind == EvalOutcomeKind.error_poisoned:
                if case .error_pval(ga_ed) = ga_ev.value:
                    if diag.has_record(ga_ed):
                        if (
                            diag.get_record(ga_ed).code
                            == "undeclared-identifier"
                        ):
                            ga_is_partial_unbound = True
            if ga_is_partial_unbound:
                ctx.discard_speculative_diags(ga_tok, diag)
                ctx.end_speculative_diags(ga_tok, diag, commit=False)
            else:
                ctx.end_speculative_diags(ga_tok, diag, commit=True)
                av_opt = ga_ev^
        elif _is_comptime_alias_attr_or_sub[H](
            file_id, ast_idx, iu, scope, dm, diag, ctx, cf_ctx, span
        ):
            var bmat = _check_runtime_comptime_materialization[H](
                file_id,
                ast_idx,
                sub_b,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
            if bmat:
                return bmat
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s)
            var sargs = List[ExprId](capacity=len(sview))
            for i in range(len(sview)):
                sargs.append(sview[i].value)
            if _is_param_subscript_base[H](
                file_id, ast_idx, sub_b, scope, dm, diag, ctx, cf_ctx, span
            ):
                for i in range(len(sargs)):
                    if case .some(serr) = H.check_type_of_container_mat(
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
            else:
                for i in range(len(sargs)):
                    var sd = _check_runtime_comptime_materialization[H](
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
                    )
                    if sd:
                        return sd
            return None
        elif _is_param_subscript_base[H](
            file_id, ast_idx, sub_b, scope, dm, diag, ctx, cf_ctx, span
        ):
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s)
            var sargs = List[ExprId](capacity=len(sview))
            for i in range(len(sview)):
                sargs.append(sview[i].value)
            for i in range(len(sargs)):
                if case .some(serr) = H.check_type_of_container_mat(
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
            return None
        else:
            var bmat = _check_runtime_comptime_materialization[H](
                file_id,
                ast_idx,
                sub_b,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
            if bmat:
                return bmat
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s)
            var sargs = List[ExprId](capacity=len(sview))
            for i in range(len(sview)):
                sargs.append(sview[i].value)
            for i in range(len(sargs)):
                var sd = _check_runtime_comptime_materialization[H](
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
                )
                if sd:
                    return sd
            return None
    if not av_opt:
        return None
    var av = av_opt.take()
    if av.kind == EvalOutcomeKind.error_poisoned:
        return _eval_diag_id(av)
    var mat_hit: Optional[Tuple[TypeId, String]] = None
    var resolved_field_ic: Optional[Bool] = None
    if attr_base_e.is_valid():
        if case .some(ftid) = _resolve_comptime_field_type_for_mat[H](
            file_id,
            ast_idx,
            attr_base_e,
            attr_msym,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
        ):
            resolved_field_ic = _is_implicitly_copyable_struct_impl[H](
                dm, diag, ftid, ctx, cf_ctx, span
            )
            if case .some(is_ic) = resolved_field_ic:
                if not is_ic:
                    mat_hit = (ftid, _struct_type_name(dm, ftid))
    if not mat_hit and not resolved_field_ic:
        mat_hit = _find_non_implicitly_copyable_in_pvalue[H](
            av.value, dm, diag, ctx, cf_ctx, span
        )
    if case .some(hit) = mat_hit:
        var mr = materialize_pvalue(
            av.value,
            hit[0],
            is_explicit_materialize=False,
            is_implicitly_copyable=False,
            type_name=hit[1],
            val_name=val_name,
            state=cf_ctx.exec.vm_state,
            self_storage_blob=0xFFFF_FFFF,
            self_storage_offset=0,
            ctx=ctx,
            type_arena=dm.arenas.types,
            origin_arena=dm.arenas.origins,
            expr_store=dm.arenas.param_exprs,
            diag=diag,
            span=span,
        )
        if mr.kind == EvalOutcomeKind.error_poisoned:
            return _eval_diag_id(mr)
    return None


def _infer_safe_decl_ref_type[
    H: ComptimeEvalDispatch
](
    rsym: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[TypeId]:
    if case .some(lv) = ctx.lookup_local(rsym):
        if case .param_list_val(pl_tid, _) = lv:
            if pl_tid.is_valid() and _is_safe_std_container_or_tuple_type(
                pl_tid, dm, diag, span
            ):
                return pl_tid
        elif case .struct_val(sv_tid, _) = lv:
            if sv_tid.is_valid() and _is_safe_std_container_or_tuple_type(
                sv_tid, dm, diag, span
            ):
                return sv_tid
        return None
    if (
        rsym in cf_ctx.exec.runtime_arg_syms
        and rsym not in cf_ctx.exec.variadic_pack_syms
    ):
        if case .some(rt_tid) = cf_ctx.exec.runtime_arg_types.find(rsym):
            var crt = _unwrap_ref_and_canon(rt_tid, dm)
            if crt.is_valid() and _is_safe_std_container_or_tuple_type(
                crt, dm, diag, span
            ):
                return crt
        return None
    var ahits = _lookup_lexical_cf(dm, cf_ctx, scope, rsym)
    if len(ahits) > 0:
        var ad = _unwrap_import_decl(dm, diag, ahits[0], span)
        if dm.arenas.decls.is_valid_id(ad):
            var ak = dm.arenas.decls.get_entry(ad).kind
            if ak == DeclKind.alias_decl:
                var av = H.eval_alias_decl_value(
                    ad, dm, diag, ctx, cf_ctx, span
                )
                if av.kind != EvalOutcomeKind.error_poisoned:
                    if case .param_list_val(pl_tid, _) = av.value:
                        if (
                            pl_tid.is_valid()
                            and _is_safe_std_container_or_tuple_type(
                                pl_tid, dm, diag, span
                            )
                        ):
                            return pl_tid
                    elif case .struct_val(sv_tid, _) = av.value:
                        if (
                            sv_tid.is_valid()
                            and _is_safe_std_container_or_tuple_type(
                                sv_tid, dm, diag, span
                            )
                        ):
                            return sv_tid
            elif ak == DeclKind.var_decl and dm.arenas.decls.has_signature(ad):
                var vtid = _unwrap_ref_and_canon(
                    dm.arenas.decls.get_signature(ad).type_id, dm
                )
                if vtid.is_valid() and _is_safe_std_container_or_tuple_type(
                    vtid, dm, diag, span
                ):
                    return vtid
    return None


def _compatible_safe_ternary_type(
    tt: TypeId,
    et: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> TypeId:
    if not tt.is_valid() or not et.is_valid():
        return TypeId.INVALID
    if not _is_safe_std_container_or_tuple_type(
        tt, dm, diag, span
    ) or not _is_safe_std_container_or_tuple_type(et, dm, diag, span):
        return TypeId.INVALID
    var ctt = dm.arenas.types.resolve_canonical(tt)
    var cet = dm.arenas.types.resolve_canonical(et)
    if ctt == cet:
        return tt
    if case .some(t_elems) = _extract_tuple_elem_types(
        tt, dm, diag, ctx, cf_ctx, span
    ):
        if case .some(e_elems) = _extract_tuple_elem_types(
            et, dm, diag, ctx, cf_ctx, span
        ):
            if len(t_elems) == len(e_elems):
                return tt
    var tn = _struct_type_name(dm, tt)
    var en = _struct_type_name(dm, et)
    if tn.byte_length() > 0 and tn == en:
        return tt
    return TypeId.INVALID


def _infer_safe_expr_elem_type[
    H: ComptimeEvalDispatch
](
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
) -> TypeId:
    if depth > 8 or not expr_id.is_valid():
        return dm.arenas.types.type_type()
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return dm.arenas.types.type_type()
    match dm.files.asts[Int(ast_idx)].get_expr(eu).kind:
        case .tuple_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var exprs = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                exprs.append(ev[i])
            var elem_tids = List[TypeId](capacity=len(exprs))
            for i in range(len(exprs)):
                elem_tids.append(
                    _infer_safe_expr_elem_type[H](
                        file_id,
                        ast_idx,
                        exprs[i],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    )
                )
            return dm.arenas.types.intern(
                TypeKind.tuple_type(
                    dm.arenas.types.intern_type_slice(ImmSpan(elem_tids))
                )
            )
        case .int_lit(_, _, _):
            return dm.arenas.types.intern(TypeKind.mlir_int_type(64, True))
        case .float_lit(_):
            return dm.arenas.types.intern(TypeKind.pop_float_literal_type())
        case .bool_lit(_):
            return dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
        case .none_lit():
            return dm.arenas.types.none_type()
        case .call(callee, args_span):
            var c_args_span = args_span
            var c_callee = callee
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(c_callee)
            if cu.is_valid():
                var ckind = dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                if case .decl_ref(fsym, _) = ckind:
                    if (
                        StdSymbols.classify_sym(fsym, dm.arenas.interner)[0]
                        == StdSymbolKind.tuple
                    ):
                        var aview = dm.files.asts[Int(ast_idx)].view_call_args(
                            c_args_span
                        )
                        var arg_es = List[ExprId](capacity=len(aview))
                        for ai in range(len(aview)):
                            arg_es.append(aview[ai].value)
                        var elem_tids = List[TypeId](capacity=len(arg_es))
                        for ai in range(len(arg_es)):
                            elem_tids.append(
                                _infer_safe_expr_elem_type[H](
                                    file_id,
                                    ast_idx,
                                    arg_es[ai],
                                    scope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    span,
                                    depth + 1,
                                )
                            )
                        return dm.arenas.types.intern(
                            TypeKind.tuple_type(
                                dm.arenas.types.intern_type_slice(
                                    ImmSpan(elem_tids)
                                )
                            )
                        )
                elif case .subscript(sb, _) = ckind:
                    var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sb)
                    var is_safe_ct_base = False
                    if sbu.is_valid():
                        if case .decl_ref(sbsym, _) = (
                            dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
                        ):
                            var sb_k = StdSymbols.classify_sym(
                                sbsym, dm.arenas.interner
                            )[0]
                            if (
                                sb_k == StdSymbolKind.tuple
                                or sb_k == StdSymbolKind.list
                                or sb_k == StdSymbolKind.array
                                or StdSymbols.is_span_kind(sb_k)
                                or sb_k == StdSymbolKind.dict
                            ):
                                is_safe_ct_base = True
                    if is_safe_ct_base:
                        var cr_tok = ctx.begin_speculative_diags()
                        var cr = H.eval_comptime_ast_expr(
                            file_id,
                            ast_idx,
                            cu,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            require_comptime=False,
                            is_unevaluated=True,
                        )
                        ctx.discard_speculative_diags(cr_tok, diag)
                        ctx.end_speculative_diags(cr_tok, diag, commit=False)
                        if cr.kind != EvalOutcomeKind.error_poisoned:
                            var ct_opt: Optional[TypeId] = None
                            if case .type_val(tv) = cr.value:
                                ct_opt = tv
                            elif case .singleton_val(tv) = cr.value:
                                ct_opt = tv
                            if ct_opt and _is_safe_std_container_or_tuple_type(
                                ct_opt.value(), dm, diag, span
                            ):
                                return ct_opt.value()
        case .decl_ref(rsym, _):
            if case .some(rt) = _infer_safe_decl_ref_type[H](
                rsym, scope, dm, diag, ctx, cf_ctx, span
            ):
                return rt
        case .subscript(_, _) | .attr_ref(_, _, _):
            var er_tok = ctx.begin_speculative_diags()
            var er = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                eu,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=True,
            )
            ctx.discard_speculative_diags(er_tok, diag)
            ctx.end_speculative_diags(er_tok, diag, commit=False)
            if er.kind != EvalOutcomeKind.error_poisoned:
                if case .symbolic_param_expr(spe) = er.value:
                    if case .some(
                        rt_info
                    ) = cf_ctx.exec.runtime_expr_types.find(spe):
                        if rt_info[0] and rt_info[1].is_valid():
                            return rt_info[1]
                elif case .struct_val(sv_tid, _) = er.value:
                    return sv_tid
                elif case .param_list_val(pl_tid, _) = er.value:
                    if pl_tid.is_valid():
                        return pl_tid
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.transfer_caret:
                return _infer_safe_expr_elem_type[H](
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
        case .if_else(then_e, _, else_e):
            var ie_then = then_e
            var ie_else = else_e
            var tt = _infer_safe_expr_elem_type[H](
                file_id,
                ast_idx,
                ie_then,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
            var et = _infer_safe_expr_elem_type[H](
                file_id,
                ast_idx,
                ie_else,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
            var compat = _compatible_safe_ternary_type(
                tt, et, dm, diag, ctx, cf_ctx, span
            )
            if compat.is_valid():
                return compat
        case _:
            pass
    return dm.arenas.types.type_type()


def _infer_safe_var_init_type[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    init_e: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> TypeId:
    var iu = dm.files.asts[Int(ast_idx)].unwrap_parens(init_e)
    if not iu.is_valid():
        return TypeId.INVALID
    var iu_kind = dm.files.asts[Int(ast_idx)].get_expr(iu).kind
    if case .unary_op(uop_init, tr_in) = iu_kind:
        if uop_init == AstUnaryOp.transfer_caret:
            iu = dm.files.asts[Int(ast_idx)].unwrap_parens(tr_in)
            if not iu.is_valid():
                return TypeId.INVALID
    match dm.files.asts[Int(ast_idx)].get_expr(iu).kind:
        case .tuple_lit(_):
            return _infer_safe_expr_elem_type[H](
                file_id, ast_idx, iu, scope, dm, diag, ctx, cf_ctx, span
            )
        case .list_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            if len(ev) > 0:
                var first_e = ev[0]
                var elem0_tid = _infer_safe_expr_elem_type[H](
                    file_id,
                    ast_idx,
                    first_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                )
                var c0 = dm.arenas.types.resolve_canonical(elem0_tid)
                var is_tup_elem = False
                if c0.is_valid() and Int(c0.raw) < Int(dm.arenas.types.count()):
                    if case .tuple_type(_) = dm.arenas.types.get(c0).kind:
                        is_tup_elem = True
                    elif case .struct_type(sd_raw, _) = dm.arenas.types.get(
                        c0
                    ).kind:
                        var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
                        if dm.arenas.std_symbols.is_kind(
                            sd, StdSymbolKind.tuple
                        ):
                            is_tup_elem = True
                if is_tup_elem:
                    if case .some(list_d) = _lookup_std_decl_by_name(
                        StdSymbols.canonical_name(StdSymbolKind.list),
                        scope,
                        dm,
                        diag,
                        span,
                    ):
                        var p_pe = dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.type_val(elem0_tid))
                        )
                        var p_list: List[ParamExprId] = [p_pe]
                        return dm.arenas.types.intern(
                            TypeKind.struct_type(
                                list_d,
                                dm.arenas.types.intern_param_slice(
                                    ImmSpan(p_list)
                                ),
                            )
                        )
            return TypeId.INVALID
        case .call(callee, _):
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
            if cu.is_valid():
                var ckind = dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                if case .decl_ref(fsym, _) = ckind:
                    if (
                        StdSymbols.classify_sym(fsym, dm.arenas.interner)[0]
                        == StdSymbolKind.tuple
                    ):
                        if case .some(tup_d) = _lookup_std_decl_by_name(
                            StdSymbols.canonical_name(StdSymbolKind.tuple),
                            scope,
                            dm,
                            diag,
                            span,
                        ):
                            _ = tup_d
                            return _infer_safe_expr_elem_type[H](
                                file_id,
                                ast_idx,
                                iu,
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                span,
                            )
                elif case .subscript(sb, _) = ckind:
                    var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sb)
                    var is_safe_ct_base = False
                    if sbu.is_valid():
                        if case .decl_ref(sbsym, _) = (
                            dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
                        ):
                            var sb_k = StdSymbols.classify_sym(
                                sbsym, dm.arenas.interner
                            )[0]
                            if (
                                sb_k == StdSymbolKind.tuple
                                or sb_k == StdSymbolKind.list
                                or sb_k == StdSymbolKind.array
                                or StdSymbols.is_span_kind(sb_k)
                                or sb_k == StdSymbolKind.dict
                            ):
                                is_safe_ct_base = True
                    if is_safe_ct_base:
                        var cr_tok = ctx.begin_speculative_diags()
                        var cr = H.eval_comptime_ast_expr(
                            file_id,
                            ast_idx,
                            cu,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            require_comptime=False,
                            is_unevaluated=True,
                        )
                        ctx.discard_speculative_diags(cr_tok, diag)
                        ctx.end_speculative_diags(cr_tok, diag, commit=False)
                        if cr.kind != EvalOutcomeKind.error_poisoned:
                            var ct_opt: Optional[TypeId] = None
                            if case .type_val(tv) = cr.value:
                                ct_opt = tv
                            elif case .singleton_val(tv) = cr.value:
                                ct_opt = tv
                            if ct_opt and _is_safe_std_container_or_tuple_type(
                                ct_opt.value(), dm, diag, span
                            ):
                                return ct_opt.value()
            return TypeId.INVALID
        case .decl_ref(rsym, _):
            var rsym_c = rsym
            if case .some(rt) = _infer_safe_decl_ref_type[H](
                rsym_c, scope, dm, diag, ctx, cf_ctx, span
            ):
                return rt
            if case .some(rt_init_tid) = cf_ctx.exec.runtime_arg_types.find(
                rsym_c
            ):
                if rt_init_tid.is_valid():
                    return rt_init_tid
            return TypeId.INVALID
        case .subscript(_, _) | .attr_ref(_, _, _):
            var er_tok2 = ctx.begin_speculative_diags()
            var er = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                iu,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=True,
            )
            ctx.discard_speculative_diags(er_tok2, diag)
            ctx.end_speculative_diags(er_tok2, diag, commit=False)
            if er.kind != EvalOutcomeKind.error_poisoned:
                if case .symbolic_param_expr(spe) = er.value:
                    if case .some(
                        rt_info
                    ) = cf_ctx.exec.runtime_expr_types.find(spe):
                        if (
                            rt_info[0]
                            and rt_info[1].is_valid()
                            and _is_safe_std_container_or_tuple_type(
                                rt_info[1], dm, diag, span
                            )
                        ):
                            return rt_info[1]
                elif case .struct_val(sv_tid, _) = er.value:
                    if _is_safe_std_container_or_tuple_type(
                        sv_tid, dm, diag, span
                    ):
                        return sv_tid
                elif case .param_list_val(pl_tid, _) = er.value:
                    if _is_safe_std_container_or_tuple_type(
                        pl_tid, dm, diag, span
                    ):
                        return pl_tid
            return TypeId.INVALID
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.transfer_caret:
                return _infer_safe_var_init_type[H](
                    file_id, ast_idx, inner, scope, dm, diag, ctx, cf_ctx, span
                )
            return TypeId.INVALID
        case .if_else(then_e, _, else_e):
            var ie_then = then_e
            var ie_else = else_e
            var tt = _infer_safe_var_init_type[H](
                file_id, ast_idx, ie_then, scope, dm, diag, ctx, cf_ctx, span
            )
            var et = _infer_safe_var_init_type[H](
                file_id, ast_idx, ie_else, scope, dm, diag, ctx, cf_ctx, span
            )
            return _compatible_safe_ternary_type(
                tt, et, dm, diag, ctx, cf_ctx, span
            )
        case _:
            return TypeId.INVALID


def _bind_safe_tuple_pattern_types(
    ast_idx: UInt32,
    target: ExprId,
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
):
    if depth > 8 or not target.is_valid() or not tid.is_valid():
        return
    var tu = dm.files.asts[Int(ast_idx)].unwrap_parens(target)
    if not tu.is_valid():
        return
    var tkind = dm.files.asts[Int(ast_idx)].get_expr(tu).kind
    match tkind:
        case .decl_ref(sym, _):
            if (
                sym != 0
                and sym != StringInterner.SYM_WILDCARD
                and _is_safe_std_container_or_tuple_type(tid, dm, diag, span)
            ):
                cf_ctx.exec.runtime_arg_types[sym] = tid
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.var_pat or uop == AstUnaryOp.ref_pat:
                _bind_safe_tuple_pattern_types(
                    ast_idx, inner, tid, dm, diag, ctx, cf_ctx, span, depth + 1
                )
        case .tuple_lit(espan):
            if case .some(elem_tids) = _extract_tuple_elem_types(
                tid, dm, diag, ctx, cf_ctx, span
            ):
                var tv = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
                var tes = List[ExprId](capacity=len(tv))
                for i in range(len(tv)):
                    tes.append(tv[i])
                if len(tes) == len(elem_tids):
                    for i in range(len(tes)):
                        _bind_safe_tuple_pattern_types(
                            ast_idx,
                            tes[i],
                            elem_tids[i],
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            span,
                            depth + 1,
                        )
        case _:
            pass


def _check_container_or_comp_mat[
    H: ComptimeEvalDispatch
](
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
    in_type_of: Bool = False,
    check_leaf_mat: Bool = True,
) -> Optional[DiagId]:
    if depth > 16 or not expr_id.is_valid():
        return None
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return None
    match dm.files.asts[Int(ast_idx)].get_expr(eu).kind:
        case (
            .list_comp(_, _)
            | .set_comp(_, _)
            | .dict_comp(_, _, _)
            | .list_lit(_)
            | .tuple_lit(_)
            | .dict_lit(_)
            | .set_init_lit(_)
        ):
            return _check_runtime_comptime_materialization[H](
                file_id, ast_idx, eu, scope, dm, diag, ctx, cf_ctx, span
            )
        case .decl_ref(_, _):
            if check_leaf_mat and not in_type_of:
                return _check_runtime_comptime_materialization[H](
                    file_id,
                    ast_idx,
                    eu,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth,
                )
        case .slice_lit(s_start, s_stop, s_step):
            var s_start_c = s_start
            var s_stop_c = s_stop
            var s_step_c = s_step
            if s_start_c.is_valid():
                if case .some(serr) = _check_container_or_comp_mat[H](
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
                    in_type_of=False,
                    check_leaf_mat=True,
                ):
                    return serr
            if s_stop_c.is_valid():
                if case .some(serr) = _check_container_or_comp_mat[H](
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
                    in_type_of=False,
                    check_leaf_mat=True,
                ):
                    return serr
            if s_step_c.is_valid():
                return _check_container_or_comp_mat[H](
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
                    in_type_of=False,
                    check_leaf_mat=True,
                )
        case .chained_cmp(ops_span, _):
            var ov = dm.files.asts[Int(ast_idx)].view_expr_ids(ops_span)
            var ops = List[ExprId](capacity=len(ov))
            for i in range(len(ov)):
                ops.append(ov[i])
            for i in range(len(ops)):
                if case .some(oerr) = _check_container_or_comp_mat[H](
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
                    in_type_of=False,
                    check_leaf_mat=True,
                ):
                    return oerr
        case .attr_ref(base_e, _, _):
            var base_c = base_e
            if check_leaf_mat and not in_type_of:
                if case .some(merr) = _check_runtime_comptime_materialization[
                    H
                ](
                    file_id,
                    ast_idx,
                    eu,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth,
                ):
                    return merr
            return _check_container_or_comp_mat[H](
                file_id,
                ast_idx,
                base_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
                in_type_of=in_type_of,
                check_leaf_mat=False,
            )
        case .subscript(sub_b, sub_s):
            var sub_b_c = sub_b
            var sub_s_c = sub_s
            var is_param_sub = _is_param_subscript_base[H](
                file_id, ast_idx, sub_b_c, scope, dm, diag, ctx, cf_ctx, span
            )
            if is_param_sub:
                if case .some(berr) = _check_container_or_comp_mat[H](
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
                    in_type_of=in_type_of,
                    check_leaf_mat=False,
                ):
                    return berr
                var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s_c)
                var sargs = List[ExprId](capacity=len(sview))
                for i in range(len(sview)):
                    sargs.append(sview[i].value)
                for i in range(len(sargs)):
                    if case .some(serr) = H.check_type_of_container_mat(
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
            else:
                if case .some(berr) = _check_container_or_comp_mat[H](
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
                    in_type_of=False,
                    check_leaf_mat=True,
                ):
                    return berr
                var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s_c)
                var sargs = List[ExprId](capacity=len(sview))
                for i in range(len(sview)):
                    sargs.append(sview[i].value)
                for i in range(len(sargs)):
                    if case .some(
                        serr
                    ) = _check_runtime_comptime_materialization[H](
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
        case .call(callee, args_span):
            var callee_c = callee
            var args_span_c = args_span
            var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span_c)
            var alist = List[ExprId](capacity=len(aview))
            for i in range(len(aview)):
                alist.append(aview[i].value)
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee_c)
            var skip_call_mat = False
            var is_type_of_call = False
            var attr_rec_e = ExprId.INVALID
            var is_attr_call = False
            var skip_attr_leaf_mat = False
            var callee_is_sub = False
            var sub_args_for_mat = List[ExprId]()
            var callee_target = cu
            if cu.is_valid():
                var cnode = dm.files.asts[Int(ast_idx)].get_expr(cu)
                if case .subscript(sb_m, sargs_span_m) = cnode.kind:
                    callee_is_sub = True
                    callee_target = dm.files.asts[Int(ast_idx)].unwrap_parens(
                        sb_m
                    )
                    var sview_m = dm.files.asts[Int(ast_idx)].view_call_args(
                        sargs_span_m
                    )
                    for si in range(len(sview_m)):
                        sub_args_for_mat.append(sview_m[si].value)
                if callee_target.is_valid():
                    var ct_kind = (
                        dm.files.asts[Int(ast_idx)].get_expr(callee_target).kind
                    )
                    if case .decl_ref(fsym_m, _) = ct_kind:
                        if (
                            is_builtin_type_of_callee(
                                dm.arenas,
                                dm.pg,
                                dm.import_resolved_target,
                                scope,
                                fsym_m,
                            )
                            or fsym_m == StringInterner.SYM_ORIGIN_OF
                            or fsym_m == StringInterner.SYM_DUNDER_ORIGIN_OF
                        ):
                            is_type_of_call = True
                        elif (
                            fsym_m == StringInterner.SYM_MATERIALIZE
                            or fsym_m == StringInterner.SYM_GETITEM_PARAM
                            or fsym_m == StringInterner.SYM_IS_DEFINED
                            or fsym_m == StringInterner.SYM_GET_DEFINED_INT
                            or fsym_m == StringInterner.SYM_GET_DEFINED_BOOL
                            or fsym_m == StringInterner.SYM_GET_DEFINED_STRING
                        ):
                            skip_call_mat = True
                    elif case .attr_ref(rec_e_m, _, _) = ct_kind:
                        var rmu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            rec_e_m
                        )
                        var is_ct_ns = False
                        if rmu.is_valid():
                            var rmk = (
                                dm.files.asts[Int(ast_idx)].get_expr(rmu).kind
                            )
                            if case .decl_ref(rsym_m, _) = rmk:
                                var rk_m = StdSymbols.classify_sym(
                                    rsym_m, dm.arenas.interner
                                )[0]
                                if (
                                    rk_m == StdSymbolKind.compilation_target
                                    or rk_m == StdSymbolKind.type_list
                                    or rk_m == StdSymbolKind.parameter_list
                                    or rsym_m == StringInterner.SYM_REFLECT
                                    or rk_m == StdSymbolKind.reflected
                                ):
                                    is_ct_ns = True
                            elif case .subscript(rsb_m, _) = rmk:
                                var rsbu_m = dm.files.asts[
                                    Int(ast_idx)
                                ].unwrap_parens(rsb_m)
                                if rsbu_m.is_valid():
                                    if case .decl_ref(rsym_m, _) = (
                                        dm.files.asts[Int(ast_idx)]
                                        .get_expr(rsbu_m)
                                        .kind
                                    ):
                                        if (
                                            rsym_m == StringInterner.SYM_REFLECT
                                            or StdSymbols.classify_sym(
                                                rsym_m, dm.arenas.interner
                                            )[0]
                                            == StdSymbolKind.reflected
                                        ):
                                            is_ct_ns = True
                        if is_ct_ns:
                            skip_call_mat = True
                        else:
                            is_attr_call = True
                            attr_rec_e = rec_e_m
                            if _is_call_resolved_to_staticmethod[H](
                                file_id,
                                ast_idx,
                                cu,
                                len(alist),
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                span,
                            ):
                                skip_attr_leaf_mat = True
                            elif _is_comptime_alias_attr_or_sub[H](
                                file_id,
                                ast_idx,
                                callee_target,
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                span,
                            ):
                                var atr = H.eval_comptime_ast_expr(
                                    file_id,
                                    ast_idx,
                                    callee_target,
                                    scope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    require_comptime=False,
                                    is_unevaluated=True,
                                )
                                if atr.kind != EvalOutcomeKind.error_poisoned:
                                    match atr.value:
                                        case .type_val(_) | .singleton_val(
                                            _
                                        ) | .generator_val(_, _):
                                            skip_attr_leaf_mat = True
                                        case _:
                                            pass
            if is_type_of_call:
                for i in range(len(alist)):
                    if case .some(aerr) = _check_container_or_comp_mat[H](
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
                        in_type_of=True,
                        check_leaf_mat=False,
                    ):
                        return aerr
                return None
            if skip_call_mat:
                return None
            if is_attr_call:
                if attr_rec_e.is_valid():
                    if case .some(rerr) = _check_container_or_comp_mat[H](
                        file_id,
                        ast_idx,
                        attr_rec_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                        in_type_of=False,
                        check_leaf_mat=not skip_attr_leaf_mat,
                    ):
                        return rerr
                if callee_is_sub:
                    if _is_param_subscript_base[H](
                        file_id,
                        ast_idx,
                        callee_target,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                    ):
                        for si in range(len(sub_args_for_mat)):
                            if case .some(serr) = H.check_type_of_container_mat(
                                file_id,
                                ast_idx,
                                sub_args_for_mat[si],
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                span,
                                depth + 1,
                            ):
                                return serr
                    else:
                        for si in range(len(sub_args_for_mat)):
                            if case .some(
                                serr
                            ) = _check_runtime_comptime_materialization[H](
                                file_id,
                                ast_idx,
                                sub_args_for_mat[si],
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                span,
                                depth + 1,
                            ):
                                return serr
            elif cu.is_valid():
                if case .some(cerr) = _check_container_or_comp_mat[H](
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
                    in_type_of=False,
                    check_leaf_mat=True,
                ):
                    return cerr
            for i in range(len(alist)):
                if case .some(aerr) = _check_container_or_comp_mat[H](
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
                    in_type_of=False,
                    check_leaf_mat=True,
                ):
                    return aerr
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
                    if case .some(aerr) = _check_container_or_comp_mat[H](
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
                        in_type_of=True,
                        check_leaf_mat=False,
                    ):
                        return aerr
                return None
            for i in range(len(alist)):
                if case .some(aerr) = _check_container_or_comp_mat[H](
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
                    in_type_of=False,
                    check_leaf_mat=True,
                ):
                    return aerr
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.comptime_expr:
                if case .some(terr) = H.check_type_of_container_mat(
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
                ):
                    return terr
                if not in_type_of:
                    return _check_runtime_comptime_materialization[H](
                        file_id,
                        ast_idx,
                        eu,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    )
                return None
            return _check_container_or_comp_mat[H](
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
                in_type_of=False,
                check_leaf_mat=True,
            )
        case .binary_op(_, lhs, rhs):
            var lhs_c = lhs
            var rhs_c = rhs
            if case .some(lerr) = _check_container_or_comp_mat[H](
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
                in_type_of=False,
                check_leaf_mat=True,
            ):
                return lerr
            return _check_container_or_comp_mat[H](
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
                in_type_of=False,
                check_leaf_mat=True,
            )
        case .if_else(then_e, cond_e, else_e):
            var then_c = then_e
            var cond_c = cond_e
            var else_c = else_e
            if case .some(cerr) = _check_container_or_comp_mat[H](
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
                in_type_of=False,
                check_leaf_mat=True,
            ):
                return cerr
            if case .some(terr) = _check_container_or_comp_mat[H](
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
                in_type_of=False,
                check_leaf_mat=True,
            ):
                return terr
            return _check_container_or_comp_mat[H](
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
                in_type_of=False,
                check_leaf_mat=True,
            )
        case _:
            pass
    return None


def _scan_type_ann_runtime_params[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    fallback_span: FileSpan,
    depth: Int = 0,
) -> Optional[DiagId]:
    if depth > 24 or not expr_id.is_valid():
        return None
    var cur = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not cur.is_valid():
        return None
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    var eff_span = node.span if node.span.file.is_valid() else fallback_span
    match node.kind:
        case .subscript(sub_b, sub_s):
            var sub_b_c = sub_b
            var sub_s_c = sub_s
            if case .some(berr) = _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                sub_b_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_span,
                depth + 1,
            ):
                return berr
            var is_psub = _is_param_subscript_base[H](
                file_id,
                ast_idx,
                sub_b_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_span,
            )
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s_c)
            var sargs = List[ExprId](capacity=len(sview))
            for i in range(len(sview)):
                sargs.append(sview[i].value)
            for i in range(len(sargs)):
                var au = dm.files.asts[Int(ast_idx)].unwrap_parens(sargs[i])
                if au.is_valid():
                    var ak = dm.files.asts[Int(ast_idx)].get_expr(au).kind
                    if case .ellipsis_lit() = ak:
                        continue
                    elif case .discard_lit() = ak:
                        continue
                    elif case .decl_ref(hsym, _) = ak:
                        if hsym == StringInterner.SYM_WILDCARD:
                            continue
                if case .some(serr) = _scan_type_ann_runtime_params[H](
                    file_id,
                    ast_idx,
                    sargs[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_span,
                    depth + 1,
                ):
                    return serr
                if is_psub:
                    var rchk = _is_runtime_var_expr[H](
                        file_id,
                        ast_idx,
                        sargs[i],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_span,
                    )
                    if rchk[0]:
                        return ctx._emit_diag(
                            diag,
                            "non-comptime-value-in-comptime",
                            eff_span,
                            "cannot use a dynamic value '"
                            + rchk[1]
                            + "' in parameter list",
                        )
        case .attr_ref(base_e, _, _):
            return _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                base_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_span,
                depth + 1,
            )
        case .call(callee, args_span):
            var callee_c = callee
            var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
            var alist = List[ExprId](capacity=len(aview))
            for i in range(len(aview)):
                alist.append(aview[i].value)
            if callee_c.is_valid():
                if case .some(cerr) = _scan_type_ann_runtime_params[H](
                    file_id,
                    ast_idx,
                    callee_c,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_span,
                    depth + 1,
                ):
                    return cerr
            for i in range(len(alist)):
                if case .some(aerr) = _scan_type_ann_runtime_params[H](
                    file_id,
                    ast_idx,
                    alist[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_span,
                    depth + 1,
                ):
                    return aerr
        case .magic_call(_, args_span):
            var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
            var alist = List[ExprId](capacity=len(aview))
            for i in range(len(aview)):
                alist.append(aview[i].value)
            for i in range(len(alist)):
                if case .some(aerr) = _scan_type_ann_runtime_params[H](
                    file_id,
                    ast_idx,
                    alist[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_span,
                    depth + 1,
                ):
                    return aerr
        case .tuple_lit(espan) | .list_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var elems = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                elems.append(ev[i])
            for i in range(len(elems)):
                if case .some(eerr) = _scan_type_ann_runtime_params[H](
                    file_id,
                    ast_idx,
                    elems[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_span,
                    depth + 1,
                ):
                    return eerr
        case .unary_op(_, inner):
            return _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                inner,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_span,
                depth + 1,
            )
        case .binary_op(_, lhs, rhs):
            var lhs_c = lhs
            var rhs_c = rhs
            if case .some(lerr) = _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                lhs_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_span,
                depth + 1,
            ):
                return lerr
            return _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                rhs_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_span,
                depth + 1,
            )
        case .if_else(then_e, cond_e, else_e):
            var then_c = then_e
            var cond_c = cond_e
            var else_c = else_e
            if case .some(cerr) = _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                cond_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_span,
                depth + 1,
            ):
                return cerr
            if case .some(terr) = _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                then_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_span,
                depth + 1,
            ):
                return terr
            return _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                else_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_span,
                depth + 1,
            )
        case .fn_type(fsig_idx):
            var fsig = dm.files.asts[Int(ast_idx)].get_fn_sig(fsig_idx)
            var pv = dm.files.asts[Int(ast_idx)].view_params(fsig.params)
            var params = List[AstParamSpec](capacity=len(pv))
            for i in range(len(pv)):
                params.append(pv[i])
            var av = dm.files.asts[Int(ast_idx)].view_params(fsig.args)
            var args = List[AstParamSpec](capacity=len(av))
            for i in range(len(av)):
                args.append(av[i])
            var gf = ctx.push_frame()
            var saved_rt = cf_ctx.exec.runtime_arg_syms.copy()
            var saved_rt_t = cf_ctx.exec.runtime_arg_types.copy()
            var ferr: Optional[DiagId] = None
            for i in range(len(params)):
                if params[i].type_expr.is_valid():
                    ferr = _scan_type_ann_runtime_params[H](
                        file_id,
                        ast_idx,
                        params[i].type_expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        params[i].span,
                        depth + 1,
                    )
                    if ferr:
                        break
                if params[i].ref_origin_expr.is_valid():
                    ferr = _scan_type_ann_runtime_params[H](
                        file_id,
                        ast_idx,
                        params[i].ref_origin_expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        params[i].span,
                        depth + 1,
                    )
                    if ferr:
                        break
                var psym = params[i].name_sym
                if psym != 0 and psym != StringInterner.SYM_WILDCARD:
                    cf_ctx.exec.runtime_arg_syms.discard(psym)
                    _ = cf_ctx.exec.runtime_arg_types.pop(
                        psym, default=TypeId.INVALID
                    )
                    ctx.bind_local(psym, PValue.none_val())
            if not ferr:
                for i in range(len(args)):
                    if args[i].type_expr.is_valid():
                        ferr = _scan_type_ann_runtime_params[H](
                            file_id,
                            ast_idx,
                            args[i].type_expr,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            args[i].span,
                            depth + 1,
                        )
                        if ferr:
                            break
                    if args[i].ref_origin_expr.is_valid():
                        ferr = _scan_type_ann_runtime_params[H](
                            file_id,
                            ast_idx,
                            args[i].ref_origin_expr,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            args[i].span,
                            depth + 1,
                        )
                        if ferr:
                            break
            if not ferr and fsig.return_type.is_valid():
                ferr = _scan_type_ann_runtime_params[H](
                    file_id,
                    ast_idx,
                    fsig.return_type,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_span,
                    depth + 1,
                )
            if not ferr and fsig.error_type.is_valid():
                ferr = _scan_type_ann_runtime_params[H](
                    file_id,
                    ast_idx,
                    fsig.error_type,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_span,
                    depth + 1,
                )
            if not ferr and fsig.origin_set_expr.is_valid():
                ferr = _scan_type_ann_runtime_params[H](
                    file_id,
                    ast_idx,
                    fsig.origin_set_expr,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_span,
                    depth + 1,
                )
            cf_ctx.exec.runtime_arg_syms = saved_rt^
            cf_ctx.exec.runtime_arg_types = saved_rt_t^
            ctx.pop_frame(gf)
            return ferr
        case .generator_type(pspan, body_t):
            var body_c = body_t
            var pv = dm.files.asts[Int(ast_idx)].view_params(pspan)
            var params = List[AstParamSpec](capacity=len(pv))
            for i in range(len(pv)):
                params.append(pv[i])
            var gf = ctx.push_frame()
            var saved_rt = cf_ctx.exec.runtime_arg_syms.copy()
            var saved_rt_t = cf_ctx.exec.runtime_arg_types.copy()
            var gerr: Optional[DiagId] = None
            for i in range(len(params)):
                if params[i].type_expr.is_valid():
                    gerr = _scan_type_ann_runtime_params[H](
                        file_id,
                        ast_idx,
                        params[i].type_expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        params[i].span,
                        depth + 1,
                    )
                    if gerr:
                        break
                var psym = params[i].name_sym
                if psym != 0 and psym != StringInterner.SYM_WILDCARD:
                    cf_ctx.exec.runtime_arg_syms.discard(psym)
                    _ = cf_ctx.exec.runtime_arg_types.pop(
                        psym, default=TypeId.INVALID
                    )
                    ctx.bind_local(psym, PValue.none_val())
            if not gerr and body_c.is_valid():
                gerr = _scan_type_ann_runtime_params[H](
                    file_id,
                    ast_idx,
                    body_c,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_span,
                    depth + 1,
                )
            cf_ctx.exec.runtime_arg_syms = saved_rt^
            cf_ctx.exec.runtime_arg_types = saved_rt_t^
            ctx.pop_frame(gf)
            return gerr
        case .decl_ref(sym, _):
            var sym_id: UInt32 = sym
            if len(cf_ctx.recursion.active_ct_decls) > 0:
                var act_hits = _lookup_lexical_cf(dm, cf_ctx, scope, sym_id)
                for ahi in range(len(act_hits)):
                    var act_d = _unwrap_import_decl(
                        dm, diag, act_hits[ahi], eff_span
                    )
                    if act_d in cf_ctx.recursion.active_ct_decls:
                        var vname = String(
                            dm.arenas.interner.resolve_ref(sym_id)
                        )
                        return ctx._emit_diag(
                            diag,
                            "recursive-decl-cycle",
                            eff_span,
                            "attempt to resolve a recursive reference to"
                            " declaration '"
                            + vname
                            + "'",
                        )
        case _:
            pass
    return None


def _check_def_sig_ann_and_type_of[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    dd: AstDefDecl,
    fn_scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> Optional[DiagId]:
    var pv = dm.files.asts[Int(ast_idx)].view_params(dd.sig.params)
    var params = List[AstParamSpec](capacity=len(pv))
    for i in range(len(pv)):
        params.append(pv[i])
    for i in range(len(params)):
        var ps = params[i]
        var pspan = ps.span if ps.span.file.is_valid() else dd.span
        if ps.type_expr.is_valid():
            if case .some(e) = H.check_type_of_container_mat(
                file_id,
                ast_idx,
                ps.type_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                pspan,
            ):
                return e
            if case .some(e) = _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                ps.type_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                pspan,
            ):
                return e
            if case .some(e) = _check_type_ann_struct_where[H](
                file_id,
                ast_idx,
                ps.type_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                pspan,
            ):
                return e
        if ps.default_expr.is_valid():
            if case .some(e) = H.check_type_of_container_mat(
                file_id,
                ast_idx,
                ps.default_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                pspan,
            ):
                return e
            if case .some(e) = _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                ps.default_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                pspan,
            ):
                return e
            if case .some(e) = _check_type_ann_struct_where[H](
                file_id,
                ast_idx,
                ps.default_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                pspan,
            ):
                return e
        if ps.ref_origin_expr.is_valid():
            if case .some(e) = H.check_type_of_container_mat(
                file_id,
                ast_idx,
                ps.ref_origin_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                pspan,
            ):
                return e
            if case .some(e) = _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                ps.ref_origin_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                pspan,
            ):
                return e
    var av = dm.files.asts[Int(ast_idx)].view_params(dd.sig.args)
    var args = List[AstParamSpec](capacity=len(av))
    for i in range(len(av)):
        args.append(av[i])
    for i in range(len(args)):
        var ag = args[i]
        var aspan = ag.span if ag.span.file.is_valid() else dd.span
        if ag.type_expr.is_valid():
            if case .some(e) = H.check_type_of_container_mat(
                file_id,
                ast_idx,
                ag.type_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                aspan,
            ):
                return e
            if case .some(e) = _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                ag.type_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                aspan,
            ):
                return e
            if case .some(e) = _check_type_ann_struct_where[H](
                file_id,
                ast_idx,
                ag.type_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                aspan,
            ):
                return e
        if ag.default_expr.is_valid():
            if case .some(e) = H.check_type_of_container_mat(
                file_id,
                ast_idx,
                ag.default_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                aspan,
            ):
                return e
            if case .some(e) = _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                ag.default_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                aspan,
            ):
                return e
        if ag.ref_origin_expr.is_valid():
            if case .some(e) = H.check_type_of_container_mat(
                file_id,
                ast_idx,
                ag.ref_origin_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                aspan,
            ):
                return e
            if case .some(e) = _scan_type_ann_runtime_params[H](
                file_id,
                ast_idx,
                ag.ref_origin_expr,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                aspan,
            ):
                return e
    if dd.sig.return_type.is_valid():
        if case .some(e) = H.check_type_of_container_mat(
            file_id,
            ast_idx,
            dd.sig.return_type,
            fn_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            dd.span,
        ):
            return e
        if case .some(e) = _scan_type_ann_runtime_params[H](
            file_id,
            ast_idx,
            dd.sig.return_type,
            fn_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            dd.span,
        ):
            return e
        if case .some(e) = _check_type_ann_struct_where[H](
            file_id,
            ast_idx,
            dd.sig.return_type,
            fn_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            dd.span,
        ):
            return e
    if dd.sig.error_type.is_valid():
        if case .some(e) = H.check_type_of_container_mat(
            file_id,
            ast_idx,
            dd.sig.error_type,
            fn_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            dd.span,
        ):
            return e
        if case .some(e) = _scan_type_ann_runtime_params[H](
            file_id,
            ast_idx,
            dd.sig.error_type,
            fn_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            dd.span,
        ):
            return e
        if case .some(e) = _check_type_ann_struct_where[H](
            file_id,
            ast_idx,
            dd.sig.error_type,
            fn_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            dd.span,
        ):
            return e
    if dd.sig.origin_set_expr.is_valid():
        if case .some(e) = H.check_type_of_container_mat(
            file_id,
            ast_idx,
            dd.sig.origin_set_expr,
            fn_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            dd.span,
        ):
            return e
        if case .some(e) = _scan_type_ann_runtime_params[H](
            file_id,
            ast_idx,
            dd.sig.origin_set_expr,
            fn_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            dd.span,
        ):
            return e
    var wv = dm.files.asts[Int(ast_idx)].view_constraints(dd.sig.where_clauses)
    var wheres = List[AstConstraint](capacity=len(wv))
    for i in range(len(wv)):
        wheres.append(wv[i])
    for i in range(len(wheres)):
        if wheres[i].condition.is_valid():
            var wspan = (
                wheres[i].span if wheres[i].span.file.is_valid() else dd.span
            )
            if case .some(e) = H.check_type_of_container_mat(
                file_id,
                ast_idx,
                wheres[i].condition,
                fn_scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                wspan,
            ):
                return e
    return None
