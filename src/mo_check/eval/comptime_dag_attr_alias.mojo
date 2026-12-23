"""Phase 4 DAG attribute resolution and alias finish step handlers."""

from std.collections import (
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import (
    DeclEntry,
    DeclKind,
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
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
)
from mo_check.ir.std_symbols import StdSymbolKind
from mo_check.ir.types import TypeKind
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import AstMagicKind
from .assumptions import (
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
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
    _AliasInstEntry,
    _make_empty_struct_type_pval,
    _make_struct_fn_gen_pval,
    _record_failed_ct_decl,
    _record_opaque_rt_expr,
    _try_eval_some_trait_type_of_attr,
    _unpack_ast_target_pvalue,
    _unwrap_import_decl,
    _wrap_outer_bound_gen_pval,
    lookup_module_member_in_comptime,
    _unwrap_ref_and_canon,
)
from .comptime_source_alias import (
    align_struct_pv_to_pdecls_for_comptime,
    eval_struct_param_slot_or_pe_for_comptime,
    find_unbound_outer_param_in_member_alias,
    is_self_bound_to_concrete_impl_for_trait_scope,
    lookup_trait_default_alias_for_struct,
)
from .comptime_params_where import (
    _coerce_comptime_decl_init_pvalue,
    _substitute_field_type,
)
from .comptime_type_resolve import _resolve_type_of_expr
from .comptime_param_lists import (
    _extract_param_list_elem_tid_from_base,
    _unwrap_param_list_pvalue,
    _wrap_param_list_as_type_val,
)
from .comptime_ast_leaf_calls import (
    _eval_comptime_ast_expr_fallback,
    _remove_active_alias_inst_key,
)
from .comptime_dag_ctrl import (
    _AstDagFrame,
    _AstDagFrameKind,
    _dag_try_start_alias_decl,
    _unwind_ast_dag_stack,
)


def _preserve_abstract_trait_assoc_type_alias_pval(
    decl_id: DeclId,
    scope: ScopeId,
    res_val: PValue,
    mut dm: DeclMaterializer,
    ctx: EvalContext,
) -> PValue:
    """Preserves canonical `type_projection(trait_type(Trait), decl_id, INVALID)`
    when a trait's associated type `comptime` alias (e.g.
    `comptime _NichedField: UnsafeNicheable = downcast[reflect[Self].field[...].T, ...]`)
    cannot fold while `Self` is abstract and degrades to an opaque fallback."""
    if not dm.arenas.decls.is_valid_id(decl_id):
        return res_val
    var ent = dm.arenas.decls.get_entry(decl_id).copy()
    if ent.kind != DeclKind.alias_decl or not dm.arenas.decls.is_valid_id(
        ent.parent_decl
    ):
        return res_val
    if dm.arenas.decls.get_entry(ent.parent_decl).kind != DeclKind.trait_decl:
        return res_val
    if is_self_bound_to_concrete_impl_for_trait_scope(dm, ctx, scope):
        return res_val
    var is_trait_bounded_type_alias = False
    if dm.arenas.decls.has_signature(decl_id):
        var st = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(decl_id).type_id
        )
        if st.is_valid() and Int(st.raw) < Int(dm.arenas.types.count()):
            if case .meta_type(mi) = dm.arenas.types.get(st).kind:
                st = dm.arenas.types.resolve_canonical(mi)
        if st.is_valid() and Int(st.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(st).kind:
                case (
                    .trait_type(_)
                    | .trait_intersection(_)
                    | .some_trait(_)
                    | .type_type()
                ):
                    is_trait_bounded_type_alias = True
                case _:
                    pass
    if not is_trait_bounded_type_alias:
        return res_val
    var is_opaque_fallback = False
    match res_val:
        case .none_val():
            is_opaque_fallback = True
        case .type_val(tv) | .singleton_val(tv):
            if (
                not tv.is_valid()
                or tv == dm.arenas.types.type_type()
                or tv == dm.arenas.types.non_struct_type()
            ):
                is_opaque_fallback = True
        case .symbolic_param_expr(spe):
            var cur = spe
            var saw_dc = False
            var cur_hops = 0
            while (
                cur_hops < 8
                and cur.is_valid()
                and Int(cur.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                cur_hops += 1
                var cn = dm.arenas.param_exprs.nodes[Int(cur.raw)]
                if case .downcast(inn, _) = cn:
                    saw_dc = True
                    cur = inn
                elif case .upcast(inn, _) = cn:
                    cur = inn
                else:
                    break
            if cur.is_valid() and Int(cur.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
                    case .quote_node(_):
                        is_opaque_fallback = True
                    case .value(.type_val(_)) | .value(
                        .singleton_val(_)
                    ) | .type_param(_, _):
                        pass
                    case _:
                        if saw_dc:
                            is_opaque_fallback = True
        case _:
            pass
    if not is_opaque_fallback:
        return res_val
    var tref_p = dm.arenas.traits.intern_simple(ent.parent_decl)
    var tr_tid = dm.arenas.types.intern(TypeKind.trait_type(tref_p))
    var proj_t = dm.arenas.types.intern(
        TypeKind.type_projection(tr_tid, decl_id, ParamExprId.INVALID)
    )
    return PValue.type_val(proj_t)


@inline(.never)
def _dag_step_alias_finishes[
    H: ComptimeEvalDispatch
](
    var frame: _AstDagFrame,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    var k = frame.kind
    match k:
        case .alias_inst_finish:
            var ev_a = last_res.copy()
            if ev_a.kind != EvalOutcomeKind.error_poisoned:
                if case .some(af_ref) = dm.decl_ast_ref.get(frame.decl_id):
                    var af_fid = af_ref[0]
                    var af_sid = af_ref[1]
                    var af_ast = dm.files.entries[Int(af_fid.raw)].ast_idx
                    if case .comptime_decl(af_cd_idx) = (
                        dm.files.asts[Int(af_ast)].get_stmt(af_sid).kind
                    ):
                        var af_cd = dm.files.asts[
                            Int(af_ast)
                        ].get_comptime_decl(af_cd_idx)
                        if af_cd.name_sym != 0 and af_cd.type_ann.is_valid():
                            var af_scope = dm.arenas.decls.get_entry(
                                frame.decl_id
                            ).scope
                            ev_a = EvalResult.ok(
                                _coerce_comptime_decl_init_pvalue[H](
                                    ev_a.value,
                                    af_cd.type_ann,
                                    af_fid,
                                    af_ast,
                                    af_scope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    frame.eff_site,
                                )
                            )
            _remove_active_alias_inst_key(
                cf_ctx,
                frame.saved_u64_2,
                frame.decl_id,
                UInt64(frame.sym),
                frame.vals,
            )
            ctx.pop_frame(frame.saved_int)
            if ev_a.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return ev_a^
            var spec_buf_after = len(
                ctx.spec_buffers[
                    Int(ctx.active_spec_stack[len(ctx.active_spec_stack) - 1])
                ]
            ) if (
                len(ctx.active_spec_stack) > 0
                and len(ctx.active_spec_stack) == frame.snap_spec_len
            ) else 0
            if (
                len(diag.records) == frame.snap_diag_rec
                and len(ctx.deferred_errors) == frame.snap_def_err
                and len(ctx.active_spec_stack) == frame.snap_spec_len
                and spec_buf_after == frame.snap_spec_buf
                and ctx.assumptions.mutation_version == frame.snap_assump_ver
                and cf_ctx.exec.next_opaque_fallback_id == frame.snap_opaque
                and frame.decl_id not in cf_ctx.recursion.active_ct_decls
                and not frame.type_id.is_valid()
            ):
                ref m_bucket = cf_ctx.memo.alias_inst_memo.setdefault(
                    frame.saved_u64, List[_AliasInstEntry]()
                )
                m_bucket.append(
                    _AliasInstEntry(
                        frame.decl_id,
                        frame.saved_bool,
                        frame.saved_bool_2,
                        frame.saved_u64_3,
                        frame.vals.copy(),
                        ev_a.kind,
                        ev_a.value,
                    )
                )
            last_res = ev_a^

        case .alias_nonparam_finish:
            var ev = last_res.copy()
            cf_ctx.leave_ct_decl(frame.decl_id, frame.saved_u64)
            if ev.kind == EvalOutcomeKind.error_poisoned:
                var ev_did = DiagId.INVALID
                if case .error_pval(ed) = ev.value:
                    ev_did = ed
                if ev_did.is_valid() and frame.saved_u64 == 0:
                    cf_ctx.recursion.last_failed_alias_chain.append(
                        frame.decl_id
                    )
                    _record_failed_ct_decl(frame.decl_id, ev_did, ctx, cf_ctx)
                _unwind_ast_dag_stack(
                    stack, dm, diag, ctx, cf_ctx, poison_diag=ev_did
                )
                return ev^
            var res_val = ev.value
            var cd = dm.files.asts[Int(frame.ast_idx)].get_comptime_decl(
                UInt32(frame.saved_int)
            )
            if cd.name_sym != 0 and cd.type_ann.is_valid():
                res_val = _coerce_comptime_decl_init_pvalue[H](
                    res_val,
                    cd.type_ann,
                    frame.file_id,
                    frame.ast_idx,
                    frame.scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    frame.eff_site,
                )
            res_val = _preserve_abstract_trait_assoc_type_alias_pval(
                frame.decl_id, frame.scope, res_val, dm, ctx
            )
            var ovr_opt = dm.decl_var_sym_override.get(frame.decl_id)
            if cd.name_sym == 0 and ovr_opt:
                var target_sym = ovr_opt.value()
                var unpacked = List[Tuple[UInt32, FileSpan, PValue]]()
                var uerr = _unpack_ast_target_pvalue(
                    frame.ast_idx,
                    cd.target_expr,
                    res_val,
                    frame.eff_site,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    unpacked,
                    emit_div_zero_error=True,
                )
                if uerr:
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return EvalResult.failed(uerr.value())
                for bi in range(len(unpacked)):
                    if (
                        target_sym != StringInterner.SYM_WILDCARD
                        and unpacked[bi][0] == target_sym
                    ):
                        res_val = unpacked[bi][2]
                        break
            if frame.saved_bool:
                ctx.bind_decl(frame.decl_id, res_val)
            last_res = EvalResult.ok(res_val)

        case .attr_alias_finish:
            ctx.pop_frame(frame.saved_int)
            if last_res.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return last_res.copy()
            if frame.type_id.is_valid():
                if case .generator_val(gd_m, gb_m) = last_res.value:
                    if gb_m.is_empty():
                        last_res = EvalResult.ok(
                            _wrap_outer_bound_gen_pval(
                                dm, diag, gd_m, frame.type_id
                            )
                        )

        case _:
            pass
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_attr_plist(
    br: EvalResult,
    attr_mname: String,
    f_scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    f_req: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_attr: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if (
        attr_mname == "length"
        or attr_mname == "size"
        or attr_mname == "reverse"
        or attr_mname == "values"
    ):
        if case .some(pl_unw) = _unwrap_param_list_pvalue(br.value, dm, cf_ctx):
            if attr_mname == "values":
                last_res = EvalResult.ok(pl_unw[0])
            elif attr_mname == "reverse":
                var src_eid = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, pl_unw[0]
                )
                var rev_elem_tid = _extract_param_list_elem_tid_from_base(
                    br.value, pl_unw[0], pl_unw[1], dm
                )
                last_res = _wrap_param_list_as_type_val(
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
                    f_scope,
                    eff_site,
                )
                if last_res.kind == EvalOutcomeKind.error_poisoned:
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return last_res.copy()
            elif case .param_list_val(_, espan) = pl_unw[0]:
                var has_sym_unp = False
                var pl_elems = dm.arenas.param_exprs._snapshot_args(espan)
                var pei = 0
                while pei < len(pl_elems) and not has_sym_unp:
                    var epe = pl_elems[pei]
                    pei += 1
                    if not epe.is_valid() or Int(epe.raw) >= len(
                        dm.arenas.param_exprs.nodes
                    ):
                        has_sym_unp = True
                    else:
                        var en = dm.arenas.param_exprs.nodes[Int(epe.raw)]
                        if case .value(.symbolic_param_expr(se_p)) = (en):
                            if se_p.is_valid() and Int(se_p.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                en = dm.arenas.param_exprs.nodes[Int(se_p.raw)]
                        if case .unpacked(_) = en:
                            has_sym_unp = True
                        elif case .value(.ellipsis_val()) = en:
                            has_sym_unp = True
                        elif case .param_decl_ref(pd_unp_e, _) = en:
                            var pd_unp_u = _unwrap_import_decl(
                                dm, diag, pd_unp_e, eff_site
                            )
                            if pd_unp_u in dm.variadic_param_decls:
                                has_sym_unp = True
                        elif case .value(.type_val(tv_unp_e)) = en:
                            var tv_unp_c = dm.arenas.types.resolve_canonical(
                                tv_unp_e
                            )
                            if tv_unp_c.is_valid() and Int(tv_unp_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .param_decl_type(
                                    pdt_unp_e
                                ) = dm.arenas.types.get(tv_unp_c).kind:
                                    var pdt_unp_u = _unwrap_import_decl(
                                        dm,
                                        diag,
                                        pdt_unp_e,
                                        eff_site,
                                    )
                                    if pdt_unp_u in dm.variadic_param_decls:
                                        has_sym_unp = True
                if not has_sym_unp:
                    last_res = EvalResult.ok(
                        PValue.int_val(Int64(espan.count), int_tid)
                    )
                else:
                    var spe = _pvalue_to_param_expr(
                        dm.arenas.param_exprs, pl_unw[0]
                    )
                    last_res = eval_param_list_size(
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
                    if last_res.kind == EvalOutcomeKind.error_poisoned:
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return last_res.copy()
                    if case .int_val(_, _) = last_res.value:
                        last_res = EvalResult.ok(
                            PValue.symbolic_param_expr(
                                dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_list_size(spe)
                                )
                            )
                        )
            else:
                var spe = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, pl_unw[0]
                )
                last_res = eval_param_list_size(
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
                if last_res.kind == EvalOutcomeKind.error_poisoned:
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return last_res.copy()
            handled_attr = True
        elif attr_mname == "length" or attr_mname == "size":
            var sym_tl_pe = ParamExprId.INVALID
            var is_sym_tl_base = False
            var raw_tl_pe = _pvalue_to_param_expr(
                dm.arenas.param_exprs, br.value
            )
            if raw_tl_pe.is_valid() and Int(raw_tl_pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var tl_pd = DeclId.INVALID
                var tl_ty = TypeId.INVALID
                match dm.arenas.param_exprs.nodes[Int(raw_tl_pe.raw)]:
                    case .param_decl_ref(p_tl, pt_tl):
                        tl_pd = p_tl
                        tl_ty = pt_tl
                        sym_tl_pe = raw_tl_pe
                    case .value(.type_val(tv_tl)) | .type_param(tv_tl, _):
                        var tvc_tl = dm.arenas.types.resolve_canonical(tv_tl)
                        if tvc_tl.is_valid() and Int(tvc_tl.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(tvc_tl).kind:
                                case .param_decl_type(p_tl2):
                                    var p_tl2_c = p_tl2
                                    tl_pd = p_tl2_c
                                    var tt_tl = dm.arenas.types.type_type()
                                    sym_tl_pe = dm.arenas.param_exprs.intern(
                                        ParamExprNode.param_decl_ref(
                                            p_tl2_c, tt_tl
                                        )
                                    )
                                case .param_list_type(_):
                                    is_sym_tl_base = True
                                    sym_tl_pe = raw_tl_pe
                                case _:
                                    pass
                    case _:
                        pass
                if not is_sym_tl_base and dm.arenas.decls.is_valid_id(tl_pd):
                    var tl_pdu = _unwrap_import_decl(dm, diag, tl_pd, eff_site)
                    if tl_pdu in dm.variadic_param_decls:
                        is_sym_tl_base = True
                    else:
                        if (
                            not tl_ty.is_valid()
                            and dm.arenas.decls.has_signature(tl_pdu)
                        ):
                            tl_ty = dm.arenas.decls.get_signature(
                                tl_pdu
                            ).type_id
                        if tl_ty.is_valid():
                            var tl_tc = dm.arenas.types.resolve_canonical(tl_ty)
                            if tl_tc.is_valid() and Int(tl_tc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(tl_tc).kind:
                                    case .param_list_type(_):
                                        is_sym_tl_base = True
                                    case .struct_type(tl_sd_r, _):
                                        var tl_sdu = _unwrap_import_decl(
                                            dm, diag, tl_sd_r, eff_site
                                        )
                                        var tl_sk = (
                                            dm.arenas.std_symbols.kind_of_decl(
                                                tl_sdu
                                            )
                                        )
                                        if (
                                            tl_sk == StdSymbolKind.type_list
                                            or tl_sk
                                            == StdSymbolKind.parameter_list
                                            or tl_sk
                                            == StdSymbolKind.variadic_list
                                        ):
                                            is_sym_tl_base = True
                                    case _:
                                        pass
            if is_sym_tl_base and sym_tl_pe.is_valid():
                last_res = EvalResult.ok(
                    PValue.symbolic_param_expr(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_list_size(sym_tl_pe)
                        )
                    )
                )
                handled_attr = True

    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_attr_classify_base(
    br: EvalResult,
    a_idx: UInt32,
    base_e: ExprId,
    f_scope: ScopeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ctx: EvalContext,
    cf_ctx: ComptimeCFContext,
    mut bt_opt: Optional[TypeId],
    mut mod_decl_opt: Optional[DeclId],
    mut is_rt_var_base: Bool,
    mut is_type_of_base: Bool,
    mut is_confirmed_rt_base: Bool,
):
    if case .type_val(bt) = br.value:
        bt_opt = bt
    elif case .singleton_val(bt) = br.value:
        bt_opt = bt
    elif case .symbolic_param_expr(spe) = br.value:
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
                            var pd_val_bt = TypeId.INVALID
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
                                        pd_val_bt = pd_sig_c
                            if pd_val_bt.is_valid():
                                bt_opt = pd_val_bt
                            else:
                                bt_opt = dm.arenas.types.intern(
                                    TypeKind.param_decl_type(md_b)
                                )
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
                case .param_list_get(_, _, _):
                    bt_opt = dm.arenas.types.intern(
                        TypeKind.type_projection(
                            TypeId.INVALID, DeclId.INVALID, spe
                        )
                    )
                case _:
                    pass
    var bu_rt = dm.files.asts[Int(a_idx)].unwrap_parens(base_e)
    var bu_to_root = bu_rt
    for _ in range(8):
        if not bu_to_root.is_valid():
            break
        var btk = dm.files.asts[Int(a_idx)].get_expr(bu_to_root).kind
        if case .attr_ref(bt_in, _, _) = btk:
            bu_to_root = dm.files.asts[Int(a_idx)].unwrap_parens(bt_in)
        elif case .subscript(bt_in, _) = btk:
            bu_to_root = dm.files.asts[Int(a_idx)].unwrap_parens(bt_in)
        else:
            break
    if bu_to_root.is_valid():
        var btr_k = dm.files.asts[Int(a_idx)].get_expr(bu_to_root).kind
        if case .magic_call(mk_rt, _) = btr_k:
            if mk_rt == AstMagicKind.magic_type_of:
                is_type_of_base = True
        elif case .call(ce_rt, _) = btr_k:
            var ceu_rt = dm.files.asts[Int(a_idx)].unwrap_parens(ce_rt)
            if ceu_rt.is_valid():
                if case .decl_ref(csym_rt, _) = (
                    dm.files.asts[Int(a_idx)].get_expr(ceu_rt).kind
                ):
                    if is_builtin_type_of_callee(
                        dm.arenas,
                        dm.pg,
                        dm.import_resolved_target,
                        f_scope,
                        csym_rt,
                    ):
                        is_type_of_base = True
    if bu_rt.is_valid():
        var bu_rt_k = dm.files.asts[Int(a_idx)].get_expr(bu_rt).kind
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


@inline(.never)
def _dag_step_attr_mod_and_call[
    H: ComptimeEvalDispatch
](
    f_id: FileId,
    a_idx: UInt32,
    base_e: ExprId,
    msym: UInt32,
    f_scope: ScopeId,
    eff_site: FileSpan,
    f_uneval: Bool,
    mod_decl_opt: Optional[DeclId],
    mut bt_opt: Optional[TypeId],
    mut is_rt_var_base: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_attr: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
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
            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
            return EvalResult.failed(did)
        var mhits: List[DeclId]
        try:
            mhits = lookup_module_member_in_comptime(
                dm, diag, f_scope, mod_d, msym, eff_site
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
        if len(mhits) > 0:
            var md = _unwrap_import_decl(dm, diag, mhits[0], eff_site)
            var me = dm.arenas.decls.get_entry(md).copy()
            if me.is_erroneous:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return EvalResult.failed(me.primary_diag)
            if me.kind == DeclKind.alias_decl:
                if not _dag_try_start_alias_decl[H](
                    md,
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
                handled_attr = True
            elif (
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
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return EvalResult.failed(did)
                last_res = EvalResult.ok(_make_empty_struct_type_pval(dm, md))
                handled_attr = True
            elif me.kind == DeclKind.fn_decl:
                last_res = EvalResult.ok(
                    PValue.generator_val(md, SliceSpan.EMPTY)
                )
                handled_attr = True
            elif (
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
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return EvalResult.failed(did)
                var sub_mtid = dm.arenas.decls.get_signature(
                    md
                ).type_id if dm.arenas.decls.has_signature(
                    md
                ) else dm.arenas.types.type_type()
                last_res = EvalResult.ok(
                    PValue.symbolic_param_expr(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(md, sub_mtid)
                        )
                    )
                )
                handled_attr = True
        elif not dm.arenas.decls.get_entry(
            mod_d
        ).is_erroneous and not dm.active_decls.contains(mod_d):
            var mname = String(dm.arenas.interner.resolve_ref(msym))
            var did = ctx._emit_diag(
                diag,
                "undefined-member",
                eff_site,
                String(
                    "module has no member '",
                    mname,
                    "'",
                ),
            )
            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
            return EvalResult.failed(did)
    if not handled_attr and not bt_opt and not mod_decl_opt:
        var bu_call = dm.files.asts[Int(a_idx)].unwrap_parens(base_e)
        if bu_call.is_valid():
            if case .call(_, _) = (
                dm.files.asts[Int(a_idx)].get_expr(bu_call).kind
            ):
                if case .some(ctid_call) = _resolve_type_of_expr[H](
                    f_id,
                    a_idx,
                    bu_call,
                    f_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                ):
                    bt_opt = _unwrap_ref_and_canon(ctid_call, dm)
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_attr_st_non_alias(
    ct: TypeId,
    sd: DeclId,
    ssig: DeclSignature,
    st_pspan: SliceSpan,
    md: DeclId,
    me: DeclEntry,
    msym: UInt32,
    eff_site: FileSpan,
    f_req: Bool,
    is_rt_var_base: Bool,
    is_type_of_base: Bool,
    mut is_confirmed_rt_field: Bool,
    mut confirmed_field_decl: DeclId,
    mut confirmed_sd: DeclId,
    mut confirmed_pspan: SliceSpan,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_attr: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if me.is_erroneous:
        _unwind_ast_dag_stack(
            stack,
            dm,
            diag,
            ctx,
            cf_ctx,
        )
        return EvalResult.failed(me.primary_diag)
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
            last_res = EvalResult.ok(
                eval_struct_param_slot_or_pe_for_comptime(
                    sd,
                    found_p_idx,
                    st_pspan,
                    hit_pe,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                )
            )
            handled_attr = True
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
            _unwind_ast_dag_stack(
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
            )
            return EvalResult.failed(did_u)
    if not handled_attr and me.kind == DeclKind.field_decl:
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
        last_res = EvalResult.ok(
            PValue.enum_val(
                ct,
                case_tag,
                SliceSpan.EMPTY,
            )
        )
        handled_attr = True
    elif me.kind == DeclKind.fn_decl and not is_rt_var_base:
        last_res = EvalResult.ok(
            _make_struct_fn_gen_pval(
                dm,
                diag,
                md,
                sd,
                st_pspan,
            )
        )
        handled_attr = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_attr_st_alias[
    H: ComptimeEvalDispatch
](
    ct: TypeId,
    sd: DeclId,
    ssig: DeclSignature,
    st_pspan: SliceSpan,
    md: DeclId,
    msym: UInt32,
    eff_site: FileSpan,
    is_rt_var_base: Bool,
    is_type_of_base: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_attr: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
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
            _unwind_ast_dag_stack(
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
            )
            return EvalResult.failed(did_u)
    if st_pspan.is_empty():
        if not _dag_try_start_alias_decl[H](
            md,
            eff_site,
            True,
            dm,
            diag,
            ctx,
            cf_ctx,
            stack,
            last_res,
        ):
            _unwind_ast_dag_stack(
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
            )
            return last_res.copy()
    else:
        var pdecls_v = dm.arenas.decls.decl_ids_view(ssig.param_decls)
        var pdecls = List[DeclId](capacity=len(pdecls_v))
        for pi in range(len(pdecls_v)):
            pdecls.append(pdecls_v[pi])
        var pv_s = dm.arenas.types.param_slice_view(st_pspan)
        var pv = List[ParamExprId](capacity=len(pv_s))
        for pi in range(len(pv_s)):
            pv.append(pv_s[pi])
        var af = ctx.push_frame()
        var self_sym_da = dm.arenas.interner.intern("Self")
        ctx.bind_local(
            self_sym_da,
            PValue.type_val(ct),
        )
        pv = align_struct_pv_to_pdecls_for_comptime(sd, pdecls, pv, dm)
        var nb = min(len(pdecls), len(pv))
        for pi in range(nb):
            var bval = eval_struct_param_slot_or_pe_for_comptime(
                sd,
                pi,
                st_pspan,
                pv[pi],
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            )
            ctx.bind_decl(pdecls[pi], bval)
            var psym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
            if psym != 0:
                ctx.bind_local(psym, bval)
        if nb < len(pdecls):
            var def_pspecs_a = dm.arenas.decls.get_param_specs(sd)
            var n_def_a = Int(def_pspecs_a.count)
            for pi in range(nb, len(pdecls)):
                if pi >= n_def_a:
                    break
                var sp_da = dm.arenas.types.fn_param_slice_view(def_pspecs_a)[
                    pi
                ]
                if not sp_da.has_default or not sp_da.default_expr.is_valid():
                    continue
                var dpv_a = eval_param_expr_with_inliner(
                    sp_da.default_expr,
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
                var dval_a = (
                    dpv_a.value if dpv_a.kind
                    != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                        sp_da.default_expr
                    )
                )
                ctx.bind_decl(
                    pdecls[pi],
                    dval_a,
                )
                var dpsym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
                if dpsym != 0:
                    ctx.bind_local(
                        dpsym,
                        dval_a,
                    )
        var aaf = _AstDagFrame(_AstDagFrameKind.attr_alias_finish)
        aaf.saved_int = af
        aaf.type_id = ct
        stack.append(aaf^)
        if not _dag_try_start_alias_decl[H](
            md,
            eff_site,
            False,
            dm,
            diag,
            ctx,
            cf_ctx,
            stack,
            last_res,
        ):
            _unwind_ast_dag_stack(
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
            )
            return last_res.copy()
    handled_attr = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_attr_struct_type[
    H: ComptimeEvalDispatch
](
    bt_opt: Optional[TypeId],
    msym: UInt32,
    eff_site: FileSpan,
    f_req: Bool,
    is_rt_var_base: Bool,
    is_type_of_base: Bool,
    mut is_confirmed_rt_field: Bool,
    mut confirmed_field_decl: DeclId,
    mut confirmed_sd: DeclId,
    mut confirmed_pspan: SliceSpan,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_attr: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if not handled_attr and bt_opt:
        var ct = dm.arenas.types.resolve_canonical(bt_opt.value())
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
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return EvalResult.failed(did)
                    if dm.arenas.decls.has_signature(sd):
                        var ssig = dm.arenas.decls.get_signature(sd).copy()
                        var mscope = ssig.members_scope
                        if mscope.is_valid():
                            var mhits = dm.arenas.scopes.lookup_local(
                                mscope, msym
                            )
                            if len(mhits) == 0:
                                try:
                                    mhits = dm.lookup_local_with_wildcards(
                                        diag,
                                        mscope,
                                        msym,
                                        eff_site,
                                    )
                                except err:
                                    var did = ctx._emit_diag(
                                        diag,
                                        "decl-materialization-error",
                                        eff_site,
                                        String(err),
                                    )
                                    _unwind_ast_dag_stack(
                                        stack,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                    )
                                    return EvalResult.failed(did)
                            if len(mhits) == 0:
                                var td_alias = (
                                    lookup_trait_default_alias_for_struct(
                                        dm, diag, sd, msym, eff_site
                                    )
                                )
                                if td_alias.is_valid():
                                    mhits.append(td_alias)
                            if len(mhits) > 0:
                                var md = _unwrap_import_decl(
                                    dm, diag, mhits[0], eff_site
                                )
                                var me = dm.arenas.decls.get_entry(md).copy()
                                var nh_r = _dag_step_attr_st_non_alias(
                                    ct,
                                    sd,
                                    ssig,
                                    st_pspan,
                                    md,
                                    me,
                                    msym,
                                    eff_site,
                                    f_req,
                                    is_rt_var_base,
                                    is_type_of_base,
                                    is_confirmed_rt_field,
                                    confirmed_field_decl,
                                    confirmed_sd,
                                    confirmed_pspan,
                                    last_res,
                                    stack,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    handled_attr,
                                    early_ret,
                                )
                                if early_ret:
                                    return nh_r^
                                if (
                                    not handled_attr
                                    and me.kind == DeclKind.alias_decl
                                ):
                                    var al_r = _dag_step_attr_st_alias[H](
                                        ct,
                                        sd,
                                        ssig,
                                        st_pspan,
                                        md,
                                        msym,
                                        eff_site,
                                        is_rt_var_base,
                                        is_type_of_base,
                                        last_res,
                                        stack,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                        handled_attr,
                                        early_ret,
                                    )
                                    if early_ret:
                                        return al_r^
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_attr_sv_fields[
    H: ComptimeEvalDispatch
](
    sd: DeclId,
    sv_pspan: SliceSpan,
    fspan: SliceSpan,
    msym: UInt32,
    eff_site: FileSpan,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_attr: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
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
                        last_res = eval_param_expr_with_inliner(
                            fields[f_idx],
                            ctx,
                            dm.arenas.types,
                            dm.arenas.param_exprs,
                            dm.arenas.origins,
                            dm.arenas.traits,
                            cf_ctx.memo.inliner,
                            diag,
                            eff_site,
                            emit_div_zero_error=f_req,
                        )
                        if last_res.kind == EvalOutcomeKind.error_poisoned:
                            _unwind_ast_dag_stack(
                                stack,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                            )
                            return last_res.copy()
                        var field_tv_fix = TypeId.INVALID
                        if case .type_val(ftv_r) = last_res.value:
                            field_tv_fix = ftv_r
                        elif case .singleton_val(ftv_r) = last_res.value:
                            field_tv_fix = ftv_r
                        elif case .symbolic_param_expr(fspe_r) = last_res.value:
                            if fspe_r.is_valid() and Int(fspe_r.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(fspe_r.raw)
                                ]:
                                    case (
                                        .value(.type_val(ftv_r2))
                                        | .value(.singleton_val(ftv_r2))
                                        | .type_param(ftv_r2, _)
                                    ):
                                        field_tv_fix = ftv_r2
                                    case _:
                                        pass
                        if field_tv_fix.is_valid():
                            if f_req and not f_uneval:
                                var sv_base_t = dm.arenas.types.intern(
                                    TypeKind.struct_type(sd, sv_pspan)
                                )
                                var sv_base_pe = _pvalue_to_param_expr(
                                    dm.arenas.param_exprs,
                                    PValue.struct_val(sv_base_t, fspan),
                                )
                                last_res = EvalResult.ok(
                                    PValue.symbolic_param_expr(
                                        dm.arenas.param_exprs.intern(
                                            ParamExprNode.struct_extract_named(
                                                sv_base_pe,
                                                msym,
                                                field_tv_fix,
                                            )
                                        )
                                    )
                                )
                            else:
                                last_res = EvalResult.ok(
                                    _record_opaque_rt_expr(
                                        dm,
                                        cf_ctx,
                                        False,
                                        field_tv_fix,
                                    )
                                )
                        handled_attr = True
                        break
                    elif not f_req or f_uneval:
                        var fdecl = ch[ci]
                        if not dm.arenas.decls.has_signature(fdecl):
                            try:
                                _ = dm.resolve_decl_signature(
                                    diag,
                                    fdecl,
                                    eff_site,
                                )
                            except err:
                                var did = ctx._emit_diag(
                                    diag,
                                    "decl-materialization-error",
                                    eff_site,
                                    String(err),
                                )
                                _unwind_ast_dag_stack(
                                    stack,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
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
                        last_res = EvalResult.ok(
                            _record_opaque_rt_expr(
                                dm,
                                cf_ctx,
                                False,
                                sub_ftid,
                            )
                        )
                        handled_attr = True
                        break
                f_idx += 1
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_attr_struct_val[
    H: ComptimeEvalDispatch
](
    br: EvalResult,
    msym: UInt32,
    eff_site: FileSpan,
    f_req: Bool,
    f_uneval: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_attr: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if not handled_attr:
        if case .struct_val(sv_tid, fspan) = br.value:
            var ct = dm.arenas.types.resolve_canonical(sv_tid)
            if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
                var ctkind = dm.arenas.types.get(ct).kind
                if case .struct_type(sd_raw, sv_pspan) = (ctkind):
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
                            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                            return EvalResult.failed(did)
                        var fr = _dag_step_attr_sv_fields[H](
                            sd,
                            sv_pspan,
                            fspan,
                            msym,
                            eff_site,
                            f_req,
                            f_uneval,
                            last_res,
                            stack,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            handled_attr,
                            early_ret,
                        )
                        if early_ret:
                            return fr^
                        early_ret = True
                        if not handled_attr and dm.arenas.decls.has_signature(
                            sd
                        ):
                            var ssig_sv = dm.arenas.decls.get_signature(
                                sd
                            ).copy()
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
                                        dm,
                                        diag,
                                        mhits_sv[0],
                                        eff_site,
                                    )
                                    if (
                                        dm.arenas.decls.is_valid_id(md_sv)
                                        and dm.arenas.decls.get_entry(
                                            md_sv
                                        ).kind
                                        == DeclKind.alias_decl
                                    ):
                                        if sv_pspan.is_empty():
                                            if not _dag_try_start_alias_decl[H](
                                                md_sv,
                                                eff_site,
                                                True,
                                                dm,
                                                diag,
                                                ctx,
                                                cf_ctx,
                                                stack,
                                                last_res,
                                            ):
                                                _unwind_ast_dag_stack(
                                                    stack,
                                                    dm,
                                                    diag,
                                                    ctx,
                                                    cf_ctx,
                                                )
                                                return last_res.copy()
                                        else:
                                            var pdecls_sv_v = (
                                                dm.arenas.decls.decl_ids_view(
                                                    ssig_sv.param_decls
                                                )
                                            )
                                            var pdecls_sv = List[DeclId](
                                                capacity=len(pdecls_sv_v)
                                            )
                                            for pi in range(len(pdecls_sv_v)):
                                                pdecls_sv.append(
                                                    pdecls_sv_v[pi]
                                                )
                                            var pv_sv_s = dm.arenas.types.param_slice_view(
                                                sv_pspan
                                            )
                                            var pv_sv = List[ParamExprId](
                                                capacity=len(pv_sv_s)
                                            )
                                            for pi in range(len(pv_sv_s)):
                                                pv_sv.append(pv_sv_s[pi])
                                            var af_sv = ctx.push_frame()
                                            var nb_sv = min(
                                                len(pdecls_sv),
                                                len(pv_sv),
                                            )
                                            for pi in range(nb_sv):
                                                var pev_sv = eval_param_expr_with_inliner(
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
                                                var bval_sv = (
                                                    pev_sv.value if pev_sv.kind
                                                    != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                                                        pv_sv[pi]
                                                    )
                                                )
                                                ctx.bind_decl(
                                                    pdecls_sv[pi],
                                                    bval_sv,
                                                )
                                                var psym_sv = (
                                                    dm.arenas.decls.get_entry(
                                                        pdecls_sv[pi]
                                                    ).name_sym
                                                )
                                                if psym_sv != 0:
                                                    ctx.bind_local(
                                                        psym_sv,
                                                        bval_sv,
                                                    )
                                            var aaf_sv = _AstDagFrame(
                                                _AstDagFrameKind.attr_alias_finish
                                            )
                                            aaf_sv.saved_int = af_sv
                                            stack.append(aaf_sv^)
                                            if not _dag_try_start_alias_decl[H](
                                                md_sv,
                                                eff_site,
                                                False,
                                                dm,
                                                diag,
                                                ctx,
                                                cf_ctx,
                                                stack,
                                                last_res,
                                            ):
                                                _unwind_ast_dag_stack(
                                                    stack,
                                                    dm,
                                                    diag,
                                                    ctx,
                                                    cf_ctx,
                                                )
                                                return last_res.copy()
                                        handled_attr = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_attr_rt_var[
    H: ComptimeEvalDispatch
](
    msym: UInt32,
    eff_site: FileSpan,
    f_req: Bool,
    f_uneval: Bool,
    is_rt_var_base: Bool,
    is_confirmed_rt_field: Bool,
    is_confirmed_rt_base: Bool,
    confirmed_field_decl: DeclId,
    confirmed_sd: DeclId,
    confirmed_pspan: SliceSpan,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_attr: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if not handled_attr and is_rt_var_base:
        if (
            (is_confirmed_rt_field or is_confirmed_rt_base)
            and f_req
            and not f_uneval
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
            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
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
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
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
            last_res = EvalResult.ok(
                _record_opaque_rt_expr(dm, cf_ctx, True, sub_ftid)
            )
            handled_attr = True
        elif is_confirmed_rt_base:
            last_res = EvalResult.ok(
                _record_opaque_rt_expr(
                    dm,
                    cf_ctx,
                    True,
                    TypeId.INVALID,
                    is_confirmed_rt=True,
                )
            )
            handled_attr = True
        else:
            cf_ctx.exec.next_opaque_fallback_id += 1
            var opaque_tid = dm.arenas.types.non_struct_type()
            var opq_pid = dm.arenas.param_exprs.intern(
                ParamExprNode.quote_node(
                    dm.arenas.param_exprs.make_int(
                        Int64(cf_ctx.exec.next_opaque_fallback_id),
                        opaque_tid,
                    )
                )
            )
            last_res = EvalResult.ok(PValue.symbolic_param_expr(opq_pid))
            handled_attr = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_attr_sym_trait_collect(
    sym_bt: TypeId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut sym_tr_q: List[DeclId],
    mut is_sym_type_base: Bool,
):
    match dm.arenas.types.get(sym_bt).kind:
        case .param_decl_type(sym_pd_r):
            is_sym_type_base = True
            var sym_pd = _unwrap_import_decl(dm, diag, sym_pd_r, eff_site)
            if dm.arenas.decls.is_valid_id(
                sym_pd
            ) and dm.arenas.decls.has_signature(sym_pd):
                var sym_pt = dm.arenas.types.resolve_canonical(
                    dm.arenas.decls.get_signature(sym_pd).type_id
                )
                if sym_pt.is_valid() and Int(sym_pt.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(sym_pt).kind:
                        case .trait_type(sym_tr):
                            if sym_tr.is_valid() and Int(sym_tr.raw) < len(
                                dm.arenas.traits._nodes
                            ):
                                sym_tr_q.append(
                                    dm.arenas.traits.get(sym_tr).decl
                                )
                        case .trait_intersection(sym_tsp):
                            var stv = dm.arenas.types.trait_ref_slice_view(
                                sym_tsp
                            )
                            for sti in range(len(stv)):
                                if stv[sti].is_valid() and Int(
                                    stv[sti].raw
                                ) < len(dm.arenas.traits._nodes):
                                    sym_tr_q.append(
                                        dm.arenas.traits.get(stv[sti]).decl
                                    )
                        case _:
                            pass
        case .trait_type(sym_tr2):
            is_sym_type_base = True
            if sym_tr2.is_valid() and Int(sym_tr2.raw) < len(
                dm.arenas.traits._nodes
            ):
                sym_tr_q.append(dm.arenas.traits.get(sym_tr2).decl)
        case .trait_intersection(sym_tsp2):
            is_sym_type_base = True
            var stv2 = dm.arenas.types.trait_ref_slice_view(sym_tsp2)
            for sti2 in range(len(stv2)):
                if stv2[sti2].is_valid() and Int(stv2[sti2].raw) < len(
                    dm.arenas.traits._nodes
                ):
                    sym_tr_q.append(dm.arenas.traits.get(stv2[sti2]).decl)
        case .some_trait(sym_st_in):
            is_sym_type_base = True
            var st_in_c = dm.arenas.types.resolve_canonical(sym_st_in)
            if st_in_c.is_valid() and Int(st_in_c.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(st_in_c).kind:
                    case .trait_type(sym_tr_s):
                        if sym_tr_s.is_valid() and Int(sym_tr_s.raw) < len(
                            dm.arenas.traits._nodes
                        ):
                            sym_tr_q.append(dm.arenas.traits.get(sym_tr_s).decl)
                    case .trait_intersection(sym_tsp_s):
                        var stv_s = dm.arenas.types.trait_ref_slice_view(
                            sym_tsp_s
                        )
                        for stis in range(len(stv_s)):
                            if stv_s[stis].is_valid() and Int(
                                stv_s[stis].raw
                            ) < len(dm.arenas.traits._nodes):
                                sym_tr_q.append(
                                    dm.arenas.traits.get(stv_s[stis]).decl
                                )
                    case _:
                        pass
        case .type_projection(_, sym_tp_md, sym_tp_pe):
            var sym_tp_md_c = sym_tp_md
            var sym_tp_pe_c = sym_tp_pe
            if not sym_tp_pe_c.is_valid():
                is_sym_type_base = True
                var sym_md_u = _unwrap_import_decl(
                    dm, diag, sym_tp_md_c, eff_site
                )
                if dm.arenas.decls.is_valid_id(
                    sym_md_u
                ) and dm.arenas.decls.has_signature(sym_md_u):
                    var md_bt = dm.arenas.types.resolve_canonical(
                        dm.arenas.decls.get_signature(sym_md_u).type_id
                    )
                    if md_bt.is_valid() and Int(md_bt.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(md_bt).kind:
                            case .trait_type(md_tr):
                                if md_tr.is_valid() and Int(md_tr.raw) < len(
                                    dm.arenas.traits._nodes
                                ):
                                    sym_tr_q.append(
                                        dm.arenas.traits.get(md_tr).decl
                                    )
                            case .trait_intersection(md_tsp):
                                var mdv = dm.arenas.types.trait_ref_slice_view(
                                    md_tsp
                                )
                                for mdi in range(len(mdv)):
                                    if mdv[mdi].is_valid() and Int(
                                        mdv[mdi].raw
                                    ) < len(dm.arenas.traits._nodes):
                                        sym_tr_q.append(
                                            dm.arenas.traits.get(mdv[mdi]).decl
                                        )
                            case _:
                                pass
            if sym_tp_pe_c.is_valid() and Int(sym_tp_pe_c.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .param_list_get(
                    sym_pl_b, _, sym_pl_rt
                ) = dm.arenas.param_exprs.nodes[Int(sym_tp_pe_c.raw)]:
                    is_sym_type_base = True
                    var eff_el_bt = dm.arenas.types.resolve_canonical(
                        sym_pl_rt
                    ) if sym_pl_rt.is_valid() else TypeId.INVALID
                    if (
                        (
                            not eff_el_bt.is_valid()
                            or eff_el_bt == dm.arenas.types.type_type()
                        )
                        and sym_pl_b.is_valid()
                        and Int(sym_pl_b.raw) < len(dm.arenas.param_exprs.nodes)
                    ):
                        if case .param_decl_ref(
                            spb_pd, spb_pt
                        ) = dm.arenas.param_exprs.nodes[Int(sym_pl_b.raw)]:
                            var spb_ptc = dm.arenas.types.resolve_canonical(
                                spb_pt
                            ) if spb_pt.is_valid() else TypeId.INVALID
                            if (
                                (
                                    not spb_ptc.is_valid()
                                    or spb_ptc == dm.arenas.types.type_type()
                                )
                                and dm.arenas.decls.is_valid_id(spb_pd)
                                and dm.arenas.decls.has_signature(spb_pd)
                            ):
                                spb_ptc = dm.arenas.types.resolve_canonical(
                                    dm.arenas.decls.get_signature(
                                        spb_pd
                                    ).type_id
                                )
                            if spb_ptc.is_valid() and Int(spb_ptc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(spb_ptc).kind:
                                    case .param_list_type(el_bt_p):
                                        eff_el_bt = (
                                            dm.arenas.types.resolve_canonical(
                                                el_bt_p
                                            )
                                        )
                                    case (
                                        .trait_type(_) | .trait_intersection(_)
                                    ):
                                        eff_el_bt = spb_ptc
                                    case _:
                                        pass
                    if eff_el_bt.is_valid() and Int(eff_el_bt.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(eff_el_bt).kind:
                            case .trait_type(sym_tr3):
                                if sym_tr3.is_valid() and Int(
                                    sym_tr3.raw
                                ) < len(dm.arenas.traits._nodes):
                                    sym_tr_q.append(
                                        dm.arenas.traits.get(sym_tr3).decl
                                    )
                            case .trait_intersection(sym_tsp3):
                                var stv3 = dm.arenas.types.trait_ref_slice_view(
                                    sym_tsp3
                                )
                                for sti3 in range(len(stv3)):
                                    if stv3[sti3].is_valid() and Int(
                                        stv3[sti3].raw
                                    ) < len(dm.arenas.traits._nodes):
                                        sym_tr_q.append(
                                            dm.arenas.traits.get(
                                                stv3[sti3]
                                            ).decl
                                        )
                            case _:
                                pass
        case _:
            pass


@inline(.never)
def _dag_step_attr_sym_trait[
    H: ComptimeEvalDispatch
](
    bt_opt: Optional[TypeId],
    msym: UInt32,
    eff_site: FileSpan,
    is_rt_var_base: Bool,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_attr: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if not handled_attr and bt_opt and not is_rt_var_base:
        var sym_bt = dm.arenas.types.resolve_canonical(bt_opt.value())
        if sym_bt.is_valid() and Int(sym_bt.raw) < Int(dm.arenas.types.count()):
            var sym_tr_q = List[DeclId]()
            var is_sym_type_base = False
            _dag_step_attr_sym_trait_collect(
                sym_bt, eff_site, dm, diag, sym_tr_q, is_sym_type_base
            )
            if ctx.assumptions.has_assumptions():
                var allow_assump_proj = False
                match dm.arenas.types.get(sym_bt).kind:
                    case (
                        .type_projection(_, _, _)
                        | .some_trait(_)
                        | .trait_type(_)
                        | .trait_intersection(_)
                    ):
                        allow_assump_proj = True
                    case _:
                        pass
                if allow_assump_proj:
                    var assump_trs = ctx.assumptions.effective_trait_bounds(
                        dm.arenas.param_exprs.make_type(sym_bt),
                        dm.arenas.traits,
                    )
                    for atr_ref in assump_trs:
                        if atr_ref.is_valid() and Int(atr_ref.raw) < len(
                            dm.arenas.traits._nodes
                        ):
                            is_sym_type_base = True
                            sym_tr_q.append(dm.arenas.traits.get(atr_ref).decl)
            if is_sym_type_base and len(sym_tr_q) > 0:
                var sym_tr_seen = Set[DeclId]()
                var sym_tr_i = 0
                var sym_found_md = DeclId.INVALID
                while sym_tr_i < len(sym_tr_q) and sym_tr_i < 16:
                    var cur_std = _unwrap_import_decl(
                        dm, diag, sym_tr_q[sym_tr_i], eff_site
                    )
                    sym_tr_i += 1
                    if not dm.arenas.decls.is_valid_id(cur_std) or (
                        cur_std in sym_tr_seen
                    ):
                        continue
                    sym_tr_seen.add(cur_std)
                    if not dm.arenas.decls.has_signature(cur_std):
                        continue
                    var c_stsig = dm.arenas.decls.get_signature(cur_std).copy()
                    if c_stsig.members_scope.is_valid():
                        var c_shits = dm.arenas.scopes.lookup_local(
                            c_stsig.members_scope, msym
                        )
                        if len(c_shits) > 0:
                            var c_smd = _unwrap_import_decl(
                                dm, diag, c_shits[0], eff_site
                            )
                            if (
                                dm.arenas.decls.is_valid_id(c_smd)
                                and dm.arenas.decls.get_entry(c_smd).kind
                                == DeclKind.alias_decl
                            ):
                                sym_found_md = c_smd
                                break
                    var c_sconfs = dm.arenas.decls.conformance_specs_view(
                        c_stsig.conformances
                    )
                    for csi in range(len(c_sconfs)):
                        var cstr = c_sconfs[csi].trait_ref
                        if cstr.is_valid() and Int(cstr.raw) < len(
                            dm.arenas.traits._nodes
                        ):
                            sym_tr_q.append(dm.arenas.traits.get(cstr).decl)
                if dm.arenas.decls.is_valid_id(sym_found_md):
                    var proj_sym = dm.arenas.types.intern(
                        TypeKind.type_projection(
                            sym_bt,
                            sym_found_md,
                            ParamExprId.INVALID,
                        )
                    )
                    last_res = EvalResult.ok(PValue.type_val(proj_sym))
                    handled_attr = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_attr_resolve_non_plist[
    H: ComptimeEvalDispatch
](
    br: EvalResult,
    f_id: FileId,
    a_idx: UInt32,
    cur: ExprId,
    base_e: ExprId,
    msym: UInt32,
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
    mut handled_attr: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    var bt_opt: Optional[TypeId] = None
    var mod_decl_opt: Optional[DeclId] = None
    var is_rt_var_base = False
    var is_type_of_base = False
    var is_confirmed_rt_field = False
    var is_confirmed_rt_base = False
    var confirmed_field_decl = DeclId.INVALID
    var confirmed_sd = DeclId.INVALID
    var confirmed_pspan = SliceSpan.EMPTY
    if case .origin_val(ov_attr) = br.value:
        if dm.arenas.interner.resolve_ref(msym) == "_mlir_origin":
            last_res = EvalResult.ok(PValue.origin_val(ov_attr))
            handled_attr = True
            early_ret = False
            return EvalResult.ok(PValue.none_val())
        if (
            msym == StringInterner.SYM_MUT
            and ov_attr.is_valid()
            and Int(ov_attr.raw) < Int(dm.arenas.origins.count())
        ):
            var om_attr = dm.arenas.origins.mutability_of(ov_attr)
            if om_attr == OriginMutability.mut():
                last_res = EvalResult.ok(PValue.bool_val(True))
                handled_attr = True
                early_ret = False
                return EvalResult.ok(PValue.none_val())
            if om_attr == OriginMutability.imm():
                last_res = EvalResult.ok(PValue.bool_val(False))
                handled_attr = True
                early_ret = False
                return EvalResult.ok(PValue.none_val())
            if case .parametric(om_pe_a) = om_attr:
                if om_pe_a.is_valid():
                    last_res = EvalResult.ok(
                        PValue.symbolic_param_expr(om_pe_a)
                    )
                else:
                    var bdecl_a = dm.arenas.std_symbols.primary_decl_for_kind(
                        StdSymbolKind.bool_type
                    )
                    var bool_tid_a = dm.arenas.types.intern(
                        TypeKind.struct_type(bdecl_a, SliceSpan.EMPTY)
                    ) if bdecl_a.is_valid() else dm.arenas.types.intern(
                        TypeKind.mlir_int_type(1, False)
                    )
                    var ov_pe_a = dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.origin_val(ov_attr))
                    )
                    last_res = EvalResult.ok(
                        PValue.symbolic_param_expr(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.struct_extract_named(
                                    ov_pe_a, StringInterner.SYM_MUT, bool_tid_a
                                )
                            )
                        )
                    )
                handled_attr = True
                early_ret = False
                return EvalResult.ok(PValue.none_val())
    _dag_step_attr_classify_base(
        br,
        a_idx,
        base_e,
        f_scope,
        eff_site,
        dm,
        diag,
        ctx,
        cf_ctx,
        bt_opt,
        mod_decl_opt,
        is_rt_var_base,
        is_type_of_base,
        is_confirmed_rt_base,
    )
    var r_mod = _dag_step_attr_mod_and_call[H](
        f_id,
        a_idx,
        base_e,
        msym,
        f_scope,
        eff_site,
        f_uneval,
        mod_decl_opt,
        bt_opt,
        is_rt_var_base,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled_attr,
        early_ret,
    )
    if early_ret or handled_attr:
        return r_mod^
    var r_st = _dag_step_attr_struct_type[H](
        bt_opt,
        msym,
        eff_site,
        f_req,
        is_rt_var_base,
        is_type_of_base,
        is_confirmed_rt_field,
        confirmed_field_decl,
        confirmed_sd,
        confirmed_pspan,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled_attr,
        early_ret,
    )
    if early_ret or handled_attr:
        return r_st^
    var r_sv = _dag_step_attr_struct_val[H](
        br,
        msym,
        eff_site,
        f_req,
        f_uneval,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled_attr,
        early_ret,
    )
    if early_ret or handled_attr:
        return r_sv^
    var r_rt = _dag_step_attr_rt_var[H](
        msym,
        eff_site,
        f_req,
        f_uneval,
        is_rt_var_base,
        is_confirmed_rt_field,
        is_confirmed_rt_base,
        confirmed_field_decl,
        confirmed_sd,
        confirmed_pspan,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled_attr,
        early_ret,
    )
    if early_ret or handled_attr:
        return r_rt^
    var is_call_base_cf = False
    if (
        a_idx != 0xFFFF_FFFF
        and Int(a_idx) < len(dm.files.asts)
        and base_e.is_valid()
    ):
        var bu_cf0 = dm.files.asts[Int(a_idx)].unwrap_parens(base_e)
        if bu_cf0.is_valid():
            if case .call(_, _) = (
                dm.files.asts[Int(a_idx)].get_expr(bu_cf0).kind
            ):
                is_call_base_cf = True
    if (
        not handled_attr
        and not is_rt_var_base
        and not is_call_base_cf
        and is_confirmed_rt_field
        and confirmed_field_decl.is_valid()
    ):
        if not dm.arenas.decls.has_signature(confirmed_field_decl):
            try:
                _ = dm.resolve_decl_signature(
                    diag, confirmed_field_decl, eff_site
                )
            except:
                pass
        if dm.arenas.decls.has_signature(confirmed_field_decl):
            var raw_cf_tid = dm.arenas.decls.get_signature(
                confirmed_field_decl
            ).type_id
            var sub_cf_tid = _substitute_field_type[H](
                raw_cf_tid,
                confirmed_sd,
                confirmed_pspan,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            )
            if sub_cf_tid.is_valid() and Int(sub_cf_tid.raw) < Int(
                dm.arenas.types.count()
            ):
                var sub_cf_c = dm.arenas.types.resolve_canonical(sub_cf_tid)
                if sub_cf_c.is_valid() and Int(sub_cf_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(mi_cf) = dm.arenas.types.get(
                        sub_cf_c
                    ).kind:
                        sub_cf_tid = mi_cf
            if sub_cf_tid.is_valid() and not dm.arenas.types.is_error_type(
                sub_cf_tid
            ):
                var br_cf_pe = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, br.value
                )
                if br_cf_pe.is_valid():
                    var ext_cf_pe = dm.arenas.param_exprs.intern(
                        ParamExprNode.struct_extract_named(
                            br_cf_pe, msym, sub_cf_tid
                        )
                    )
                    last_res = EvalResult.ok(
                        PValue.symbolic_param_expr(ext_cf_pe)
                    )
                    handled_attr = True
    if handled_attr:
        early_ret = False
        return EvalResult.ok(PValue.none_val())
    if case .some(st_to_pv) = _try_eval_some_trait_type_of_attr(
        a_idx,
        base_e,
        msym,
        f_scope,
        bt_opt,
        is_type_of_base,
        eff_site,
        dm,
        diag,
    ):
        last_res = EvalResult.ok(st_to_pv)
        handled_attr = True
        early_ret = False
        return EvalResult.ok(PValue.none_val())
    var r_sym = _dag_step_attr_sym_trait[H](
        bt_opt,
        msym,
        eff_site,
        is_rt_var_base,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled_attr,
        early_ret,
    )
    if early_ret or handled_attr:
        return r_sym^
    early_ret = True
    if not handled_attr:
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
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_attr_after_base[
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
    var br = last_res.copy()
    if br.kind == EvalOutcomeKind.error_poisoned:
        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
        early_ret = True
        return br^
    var f_id = frame.file_id
    var a_idx = frame.ast_idx
    var cur = frame.expr_id
    var base_e = frame.expr_id_2
    var msym = frame.sym
    var f_scope = frame.scope
    var eff_site = frame.eff_site
    var f_req = frame.require_comptime
    var f_uneval = frame.is_unevaluated
    var attr_mname = String(dm.arenas.interner.resolve_ref(msym))
    var handled_attr = False
    var r_pl = _dag_step_attr_plist(
        br,
        attr_mname,
        f_scope,
        eff_site,
        int_tid,
        f_req,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled_attr,
        early_ret,
    )
    if early_ret or handled_attr:
        return r_pl^
    return _dag_step_attr_resolve_non_plist[H](
        br,
        f_id,
        a_idx,
        cur,
        base_e,
        msym,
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
        handled_attr,
        early_ret,
    )


@inline(.never)
def _dag_step_attr_alias[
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
    if frame.kind == _AstDagFrameKind.attr_after_base:
        return _dag_step_attr_after_base[H](
            frame^, int_tid, last_res, stack, dm, diag, ctx, cf_ctx, early_ret
        )
    return _dag_step_alias_finishes[H](
        frame^, last_res, stack, dm, diag, ctx, cf_ctx, early_ret
    )
