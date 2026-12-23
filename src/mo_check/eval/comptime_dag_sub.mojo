"""Phase 4 DAG subscript and alias instantiation step handlers."""

from std.collections import (
    ImmSpan,
    List,
    Optional,
    Set,
)
from std.hash import hash
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import (
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclSignature,
)
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileId,
    FileSpan,
    ParamExprId,
    ScopeId,
    SliceSpan,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
)
from mo_check.ir.types import (
    ArgConvention,
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.loader.bridge_ast_helpers import make_some_trait_type
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import (
    AstArgUnpackStyle,
    AstCallArg,
    AstUnaryOp,
)
from .assumptions import (
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
)
from .stage1_fold import (
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)
from .variadics import eval_param_list_get
from .comptime_core import (
    ComptimeCFContext,
    ComptimeEvalDispatch,
    _ActiveAliasInstKey,
    _CT_LIST_BLOB_TAG,
    _extract_container_elem_type,
    _extract_leading_outer_struct_gen_info,
    _extract_tuple_elem_types,
    _record_opaque_rt_expr,
    _unwrap_import_decl,
    _unwrap_ref_and_canon,
)
from .comptime_source_alias import (
    append_unpacked_alias_sub_arg,
    eval_mojoc_alias_body_for_dag,
    narrow_mut_origin_pval_for_imm_param,
)
from .comptime_params_where import (
    _check_decl_param_bounds_and_types_ct,
    _check_struct_param_trait_bounds_ct,
    _check_type_struct_where_recursive,
    _discharge_struct_where_constraints,
    _resolve_param_slots_core,
)
from .comptime_param_lists import (
    _is_symbolic_param_list_pvalue,
    _unwrap_param_list_instance_for_subscript,
    _unwrap_param_list_pvalue,
)
from .comptime_ast_leaf_calls import (
    _eval_comptime_ast_expr_fallback,
    _hash_alias_cycle_key,
    _pvalues_list_eq,
)
from .comptime_ast_leaf import _eval_fn_decl_subscript_gen
from .comptime_dag_ctrl import (
    _AstDagFrame,
    _AstDagFrameKind,
    _unwind_ast_dag_stack,
)


def _dag_finish_struct_subscript[
    H: ComptimeEvalDispatch
](
    sd_raw: DeclId,
    ct: TypeId,
    old_pspan: SliceSpan,
    has_staged_holes: Bool,
    s_items: List[AstCallArg],
    s_is_hole: List[Bool],
    has_ellipsis_or_star: Bool,
    has_ellipsis: Bool,
    var s_pes_in: List[ParamExprId],
    s_kw_vals: List[Tuple[UInt32, PValue]],
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    allow_partial_for_attr: Bool = False,
) -> EvalResult:
    var s_pes = s_pes_in^
    var sd = _unwrap_import_decl(dm, diag, sd_raw, eff_site)
    if dm.arenas.decls.is_valid_id(sd):
        if not dm.arenas.decls.has_signature(sd):
            try:
                _ = dm.resolve_decl_signature(diag, sd, eff_site)
            except err:
                var did = ctx._emit_diag(
                    diag,
                    "decl-materialization-error",
                    eff_site,
                    String(err),
                )
                return EvalResult.failed(did)
        var se_chk = dm.arenas.decls.get_entry(sd).copy()
        if se_chk.is_erroneous:
            return EvalResult.failed(se_chk.primary_diag)
    var new_holes = List[Int]()
    if dm.arenas.decls.is_valid_id(sd) and dm.arenas.decls.has_signature(sd):
        var ssig = dm.arenas.decls.get_signature(sd).copy()
        var pdecls_v = dm.arenas.decls.decl_ids_view(ssig.param_decls)
        var pdecls = List[DeclId](capacity=len(pdecls_v))
        for pi in range(len(pdecls_v)):
            pdecls.append(pdecls_v[pi])
        var np = len(pdecls)
        if np > 0:
            var p_span = dm.arenas.decls.get_param_specs(sd)
            var p_specs_v = dm.arenas.types.fn_param_slice_view(p_span)
            var p_specs = List[FnParamSpec](capacity=len(p_specs_v))
            for pi in range(len(p_specs_v)):
                p_specs.append(p_specs_v[pi])
            var se = dm.arenas.decls.get_entry(sd).copy()
            var enforce_arity = (
                se.source_kind == DeclOriginSource.mojo_source
            ) or (len(p_specs) == np)
            if has_staged_holes:
                var old_holes = List[Int]()
                if case .some(oh) = cf_ctx.memo.struct_hole_slots.find(ct):
                    old_holes = oh.copy()
                else:
                    var opv_h = dm.arenas.types.param_slice_view(old_pspan)
                    for ohi in range(len(opv_h)):
                        var ope_h = opv_h[ohi]
                        var is_ell_h = not ope_h.is_valid()
                        if not is_ell_h and Int(ope_h.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(.ellipsis_val()) = (
                                dm.arenas.param_exprs.nodes[Int(ope_h.raw)]
                            ):
                                is_ell_h = True
                        if is_ell_h:
                            old_holes.append(ohi)
                    for ohi in range(len(opv_h), np):
                        old_holes.append(ohi)
                var old_pv = dm.arenas.types.param_slice_view(old_pspan)
                var merged_pes = List[ParamExprId](
                    capacity=max(len(old_pv), np)
                )
                for oi in range(len(old_pv)):
                    merged_pes.append(old_pv[oi])
                while len(merged_pes) < np:
                    merged_pes.append(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.ellipsis_val())
                        )
                    )
                var sub_pdecls = List[DeclId](capacity=len(old_holes))
                var sub_p_specs = List[FnParamSpec](capacity=len(old_holes))
                for hi in range(len(old_holes)):
                    var opi = old_holes[hi]
                    if opi < len(pdecls):
                        sub_pdecls.append(pdecls[opi])
                    if opi < len(p_specs):
                        sub_p_specs.append(p_specs[opi])
                var slot_res = _resolve_param_slots_core[H](
                    sd,
                    sub_pdecls,
                    sub_p_specs,
                    s_kw_vals,
                    allow_infer_from_call=has_ellipsis_or_star
                    or allow_partial_for_attr,
                    enforce_pos_arity=enforce_arity,
                    enforce_kw_names=True,
                    is_struct_sub=True,
                    dm=dm,
                    diag=diag,
                    ctx=ctx,
                    cf_ctx=cf_ctx,
                    call_span=eff_site,
                    defer_trailing_defaults=has_ellipsis,
                )
                if slot_res.err_diag:
                    return EvalResult.failed(slot_res.err_diag.value())
                for hi in range(len(old_holes)):
                    var opi = old_holes[hi]
                    var is_h = False
                    if (
                        hi < len(slot_res.slot_arg_idx)
                        and slot_res.slot_arg_idx[hi] >= 0
                        and slot_res.slot_arg_idx[hi] < len(s_is_hole)
                    ):
                        is_h = s_is_hole[slot_res.slot_arg_idx[hi]]
                    elif (
                        hi < len(slot_res.slot_filled)
                        and not slot_res.slot_filled[hi]
                    ):
                        var h_pk = (
                            sub_p_specs[hi].passing if hi
                            < len(sub_p_specs) else PassingKind.pos_or_kw
                        )
                        if (
                            h_pk != PassingKind.implicit
                            and h_pk != PassingKind.infer_only
                        ):
                            is_h = True
                    if is_h:
                        if opi < len(merged_pes):
                            merged_pes[opi] = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.ellipsis_val())
                            )
                        new_holes.append(opi)
                    elif (
                        hi < len(slot_res.slot_filled)
                        and slot_res.slot_filled[hi]
                        and opi < len(merged_pes)
                    ):
                        merged_pes[opi] = _pvalue_to_param_expr(
                            dm.arenas.param_exprs, slot_res.sub_vals[hi]
                        )
                s_pes = merged_pes^
            else:
                var slot_res = _resolve_param_slots_core[H](
                    sd,
                    pdecls,
                    p_specs,
                    s_kw_vals,
                    allow_infer_from_call=has_ellipsis_or_star
                    or allow_partial_for_attr,
                    enforce_pos_arity=enforce_arity,
                    enforce_kw_names=True,
                    is_struct_sub=True,
                    dm=dm,
                    diag=diag,
                    ctx=ctx,
                    cf_ctx=cf_ctx,
                    call_span=eff_site,
                    defer_trailing_defaults=has_ellipsis,
                    deduce_infer_only=True,
                )
                if slot_res.err_diag:
                    return EvalResult.failed(slot_res.err_diag.value())
                for pi in range(len(slot_res.slot_arg_idx)):
                    var sai = slot_res.slot_arg_idx[pi]
                    if sai >= 0 and sai < len(s_is_hole) and s_is_hole[sai]:
                        new_holes.append(pi)
                    elif (
                        pi < len(slot_res.slot_filled)
                        and not slot_res.slot_filled[pi]
                    ):
                        var h_pk = (
                            p_specs[pi].passing if pi
                            < len(p_specs) else PassingKind.pos_or_kw
                        )
                        if (
                            h_pk != PassingKind.implicit
                            and h_pk != PassingKind.infer_only
                        ):
                            new_holes.append(pi)
                var ordered = List[ParamExprId](capacity=np)
                for pi in range(np):
                    var pi_is_hole = False
                    if pi < len(slot_res.slot_arg_idx):
                        var sai2 = slot_res.slot_arg_idx[pi]
                        if (
                            sai2 >= 0
                            and sai2 < len(s_is_hole)
                            and s_is_hole[sai2]
                        ):
                            pi_is_hole = True
                    if (
                        not pi_is_hole
                        and pi < len(slot_res.slot_filled)
                        and slot_res.slot_filled[pi]
                    ):
                        ordered.append(
                            _pvalue_to_param_expr(
                                dm.arenas.param_exprs, slot_res.sub_vals[pi]
                            )
                        )
                    else:
                        ordered.append(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.ellipsis_val())
                            )
                        )
                if (
                    slot_res.all_slots_filled
                    and not enforce_arity
                    and len(p_specs) == 0
                ):
                    for xi in range(len(slot_res.extra_vals)):
                        ordered.append(
                            _pvalue_to_param_expr(
                                dm.arenas.param_exprs, slot_res.extra_vals[xi]
                            )
                        )
                s_pes = ordered^
        elif not has_staged_holes:
            var has_getitem_param = False
            if not dm.arenas.decls.has_body(sd):
                try:
                    _ = dm.materialize_decl_body(diag, sd, eff_site)
                except err:
                    var did = ctx._emit_diag(
                        diag,
                        "decl-materialization-error",
                        eff_site,
                        String(err),
                    )
                    return EvalResult.failed(did)
            var ssig2 = dm.arenas.decls.get_signature(sd).copy()
            if ssig2.members_scope.is_valid():
                var gi_sym = dm.arenas.interner.intern("__getitem_param__")
                if (
                    len(
                        dm.arenas.scopes.lookup_local(
                            ssig2.members_scope, gi_sym
                        )
                    )
                    > 0
                ):
                    has_getitem_param = True
            if not has_getitem_param:
                var did = ctx._emit_diag(
                    diag,
                    "invalid-param-args",
                    eff_site,
                    (
                        "type has no free parameters; remove extra parameter"
                        " binding"
                    ),
                )
                return EvalResult.failed(did)
    var nps = dm.arenas.types.intern_param_slice(ImmSpan(s_pes))
    var res_tid = dm.arenas.types.intern(TypeKind.struct_type(sd, nps))
    if len(new_holes) > 0:
        cf_ctx.memo.struct_hole_slots[res_tid] = new_holes^
    else:
        if case .some(werr) = _discharge_struct_where_constraints[H](
            sd, res_tid, dm, diag, ctx, cf_ctx, eff_site
        ):
            return EvalResult.failed(werr)
        if case .some(berr) = _check_struct_param_trait_bounds_ct(
            sd, res_tid, dm, diag, ctx, cf_ctx, eff_site
        ):
            return EvalResult.failed(berr)
    return EvalResult.ok(PValue.type_val(res_tid))


def _dag_finish_subscript_fallback[
    H: ComptimeEvalDispatch
](
    br_val: PValue,
    file_id: FileId,
    ast_idx: UInt32,
    cur: ExprId,
    sub_b: ExprId,
    sub_s: SliceSpan,
    scope: ScopeId,
    eff_site: FileSpan,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> EvalResult:
    if (
        is_unevaluated
        and not require_comptime
        and not _is_symbolic_param_list_pvalue(br_val, dm, cf_ctx)
    ):
        if case .symbolic_param_expr(spe) = br_val:
            var is_rt_sub_base = False
            var base_tid = TypeId.INVALID
            var base_confirmed_rt = False
            if case .some(rt_info) = cf_ctx.exec.runtime_expr_types.find(spe):
                is_rt_sub_base = rt_info[0]
                base_tid = rt_info[1]
                base_confirmed_rt = rt_info[2]
            elif spe.is_valid() and Int(spe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .param_decl_ref(md_raw, _) = (
                    dm.arenas.param_exprs.nodes[Int(spe.raw)]
                ):
                    var md_b = _unwrap_import_decl(dm, diag, md_raw, eff_site)
                    if (
                        dm.arenas.decls.is_valid_id(md_b)
                        and dm.arenas.decls.get_entry(md_b).kind
                        == DeclKind.var_decl
                    ):
                        is_rt_sub_base = True
                        if dm.arenas.decls.has_signature(md_b):
                            base_tid = _unwrap_ref_and_canon(
                                dm.arenas.decls.get_signature(md_b).type_id, dm
                            )
            if not is_rt_sub_base or not base_tid.is_valid():
                var sub_bu = dm.files.asts[Int(ast_idx)].unwrap_parens(sub_b)
                if sub_bu.is_valid():
                    if case .decl_ref(bsym, _) = (
                        dm.files.asts[Int(ast_idx)].get_expr(sub_bu).kind
                    ):
                        var bsym_u: UInt32 = bsym
                        if (
                            not ctx.lookup_local(bsym_u)
                            and bsym_u in cf_ctx.exec.runtime_arg_syms
                            and bsym_u not in cf_ctx.exec.variadic_pack_syms
                        ):
                            is_rt_sub_base = True
                            if not base_tid.is_valid():
                                if case .some(rt_t) = (
                                    cf_ctx.exec.runtime_arg_types.find(bsym_u)
                                ):
                                    base_tid = _unwrap_ref_and_canon(rt_t, dm)
            if is_rt_sub_base:
                var elem_tid = TypeId.INVALID
                var is_confirmed_dyn_tup = base_confirmed_rt
                if base_tid.is_valid():
                    if case .some(tup_elems) = _extract_tuple_elem_types(
                        base_tid, dm, diag, ctx, cf_ctx, eff_site
                    ):
                        var sview = dm.files.asts[Int(ast_idx)].view_call_args(
                            sub_s
                        )
                        if len(sview) == 1 and sview[0].keyword_sym == 0:
                            var ir = H.eval_comptime_ast_expr(
                                file_id,
                                ast_idx,
                                sview[0].value,
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                require_comptime=False,
                                is_unevaluated=False,
                            )
                            if ir.kind != EvalOutcomeKind.error_poisoned:
                                if case .int_val(iv, _) = ir.value:
                                    var idx = Int(iv)
                                    if idx < 0:
                                        idx += len(tup_elems)
                                    if idx >= 0 and idx < len(tup_elems):
                                        elem_tid = tup_elems[idx]
                        if not elem_tid.is_valid():
                            is_confirmed_dyn_tup = True
                    elif case .some(ct_elem) = _extract_container_elem_type(
                        base_tid, dm, diag, ctx, cf_ctx, eff_site
                    ):
                        elem_tid = ct_elem
                return EvalResult.ok(
                    _record_opaque_rt_expr(
                        dm,
                        cf_ctx,
                        True,
                        elem_tid,
                        is_confirmed_rt=is_confirmed_dyn_tup,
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
    if case .symbolic_param_expr(spe_ct) = br_val:
        if spe_ct.is_valid() and Int(spe_ct.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            var spe_val_tid = TypeId.INVALID
            match dm.arenas.param_exprs.nodes[Int(spe_ct.raw)]:
                case .apply(_, _, r_tid):
                    spe_val_tid = r_tid
                case .struct_extract_named(_, _, r_tid):
                    spe_val_tid = r_tid
                case .param_decl_ref(pdr_ct, r_tid):
                    spe_val_tid = r_tid
                    if (
                        not spe_val_tid.is_valid()
                        and dm.arenas.decls.is_valid_id(pdr_ct)
                        and dm.arenas.decls.has_signature(pdr_ct)
                    ):
                        spe_val_tid = dm.arenas.decls.get_signature(
                            pdr_ct
                        ).type_id
                case _:
                    pass
            if spe_val_tid.is_valid():
                var spe_vt_c = _unwrap_ref_and_canon(spe_val_tid, dm)
                if spe_vt_c.is_valid() and Int(spe_vt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .tuple_type(_) = dm.arenas.types.get(spe_vt_c).kind:
                        if case .some(tup_ct_els) = _extract_tuple_elem_types(
                            spe_vt_c, dm, diag, ctx, cf_ctx, eff_site
                        ):
                            var ct_tup_el = TypeId.INVALID
                            var sview_ct = dm.files.asts[
                                Int(ast_idx)
                            ].view_call_args(sub_s)
                            if (
                                len(sview_ct) == 1
                                and sview_ct[0].keyword_sym == 0
                            ):
                                var ir_ct = H.eval_comptime_ast_expr(
                                    file_id,
                                    ast_idx,
                                    sview_ct[0].value,
                                    scope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    require_comptime=False,
                                    is_unevaluated=False,
                                )
                                if ir_ct.kind != EvalOutcomeKind.error_poisoned:
                                    if case .int_val(iv_ct, _) = ir_ct.value:
                                        var idx_ct = Int(iv_ct)
                                        if idx_ct < 0:
                                            idx_ct += len(tup_ct_els)
                                        if idx_ct >= 0 and idx_ct < len(
                                            tup_ct_els
                                        ):
                                            ct_tup_el = tup_ct_els[idx_ct]
                            if ct_tup_el.is_valid():
                                return EvalResult.ok(
                                    _record_opaque_rt_expr(
                                        dm,
                                        cf_ctx,
                                        False,
                                        ct_tup_el,
                                        is_confirmed_rt=False,
                                    )
                                )
                    if case .struct_type(sv_sd_ct, _) = dm.arenas.types.get(
                        spe_vt_c
                    ).kind:
                        var sv_sdu_ct = _unwrap_import_decl(
                            dm, diag, sv_sd_ct, eff_site
                        )
                        var sv_ct_is_vl = (
                            dm.arenas.std_symbols.is_kind(
                                sv_sdu_ct, StdSymbolKind.type_list
                            )
                            or dm.arenas.std_symbols.is_kind(
                                sv_sdu_ct, StdSymbolKind.parameter_list
                            )
                            or (
                                dm.arenas.decls.is_valid_id(sv_sdu_ct)
                                and StdSymbols.is_variadic_list_kind(
                                    StdSymbols.classify_sym(
                                        dm.arenas.decls.get_entry(
                                            sv_sdu_ct
                                        ).name_sym,
                                        dm.arenas.interner,
                                    )[0]
                                )
                            )
                        )
                        if not sv_ct_is_vl:
                            if case .some(ct_el) = _extract_container_elem_type(
                                spe_vt_c, dm, diag, ctx, cf_ctx, eff_site
                            ):
                                return EvalResult.ok(
                                    _record_opaque_rt_expr(
                                        dm,
                                        cf_ctx,
                                        False,
                                        ct_el,
                                        is_confirmed_rt=False,
                                    )
                                )
    elif case .struct_val(sv_tid_ct, _) = br_val:
        if sv_tid_ct.is_valid():
            var sv_vt_c = _unwrap_ref_and_canon(sv_tid_ct, dm)
            if sv_vt_c.is_valid() and Int(sv_vt_c.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(sv_sd_ct2, _) = dm.arenas.types.get(
                    sv_vt_c
                ).kind:
                    var sv_sdu_ct2 = _unwrap_import_decl(
                        dm, diag, sv_sd_ct2, eff_site
                    )
                    var sv_ct2_is_vl = (
                        dm.arenas.std_symbols.is_kind(
                            sv_sdu_ct2, StdSymbolKind.type_list
                        )
                        or dm.arenas.std_symbols.is_kind(
                            sv_sdu_ct2, StdSymbolKind.parameter_list
                        )
                        or (
                            dm.arenas.decls.is_valid_id(sv_sdu_ct2)
                            and StdSymbols.is_variadic_list_kind(
                                StdSymbols.classify_sym(
                                    dm.arenas.decls.get_entry(
                                        sv_sdu_ct2
                                    ).name_sym,
                                    dm.arenas.interner,
                                )[0]
                            )
                        )
                    )
                    if not sv_ct2_is_vl:
                        if case .some(ct_el2) = _extract_container_elem_type(
                            sv_vt_c, dm, diag, ctx, cf_ctx, eff_site
                        ):
                            return EvalResult.ok(
                                _record_opaque_rt_expr(
                                    dm,
                                    cf_ctx,
                                    False,
                                    ct_el2,
                                    is_confirmed_rt=False,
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


def _try_eval_inferred_attr_sub_arg(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    a_idx: UInt32,
    target_decl_raw: DeclId,
    call_args: List[AstCallArg],
    arg_idx: Int,
    eff_site: FileSpan,
) -> Optional[PValue]:
    """Evaluates contextual `.member` subscript parameter args (e.g. `SIMD[.uint64, 2]`)
    against the target declaration's parameter slot type."""
    if (
        arg_idx < 0
        or arg_idx >= len(call_args)
        or Int(a_idx) >= len(dm.files.asts)
    ):
        return None
    var arg_e = call_args[arg_idx].value
    if not arg_e.is_valid():
        return None
    var au = dm.files.asts[Int(a_idx)].unwrap_parens(arg_e)
    if not au.is_valid():
        return None
    var au_kind = dm.files.asts[Int(a_idx)].get_expr(au).kind
    if case .inferred_attr_ref(_, _) = au_kind:
        pass
    else:
        return None
    var td = _unwrap_import_decl(dm, diag, target_decl_raw, eff_site)
    if not dm.arenas.decls.is_valid_id(td):
        return None
    if not dm.arenas.decls.has_signature(td) and not dm.active_decls.contains(
        td
    ):
        try:
            _ = dm.resolve_decl_signature(diag, td, eff_site)
        except:
            pass
    var ps_sp = dm.arenas.decls.get_param_specs(td)
    if ps_sp.is_empty() and dm.arenas.decls.has_signature(td):
        var st = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(td).type_id
        )
        if st.is_valid() and Int(st.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(st).kind:
                case .type_signature(ts):
                    ps_sp = ts
                case .generator_type(gp, _, _):
                    ps_sp = gp
                case _:
                    pass
    if ps_sp.is_empty():
        return None
    var pv = dm.arenas.types.fn_param_slice_view(ps_sp)
    var exp_tid = TypeId.INVALID
    var kw = call_args[arg_idx].keyword_sym
    if kw != 0:
        for pi in range(len(pv)):
            if pv[pi].name_sym == kw:
                exp_tid = pv[pi].type_id
                break
    else:
        var pos_k = 0
        for ai in range(arg_idx):
            if call_args[ai].keyword_sym == 0:
                pos_k += 1
        var seen_pos = 0
        for pi in range(len(pv)):
            if pv[pi].passing == PassingKind.infer_only:
                continue
            if pv[pi].passing == PassingKind.kw_only:
                break
            if seen_pos == pos_k:
                exp_tid = pv[pi].type_id
                break
            seen_pos += 1
    if not exp_tid.is_valid():
        return None
    var ia_pe = dm._lower_inferred_attr_for_param_type(
        diag, a_idx, arg_e, exp_tid, eff_site
    )
    if not ia_pe.is_valid() or Int(ia_pe.raw) >= len(
        dm.arenas.param_exprs.nodes
    ):
        return None
    if case .value(iv) = dm.arenas.param_exprs.nodes[Int(ia_pe.raw)]:
        return Optional[PValue](iv)
    return Optional[PValue](PValue.symbolic_param_expr(ia_pe))


@inline(.never)
def _dag_alias_inst_special_std(
    gd: DeclId,
    ge: DeclEntry,
    has_g_ellipsis: Bool,
    g_vals: List[PValue],
    eff_site: FileSpan,
    prior_bound_span: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut last_res: EvalResult,
    mut handled: Bool,
) -> Bool:
    handled = True
    if (
        dm.is_std_package_decl(gd)
        and (
            dm.arenas.interner.resolve_ref(ge.name_sym) == "downcast"
            or dm.arenas.interner.resolve_ref(ge.name_sym) == "upcast"
        )
        and len(g_vals) >= 2
        and not has_g_ellipsis
        and prior_bound_span.is_empty()
    ):
        var dc_inner = TypeId.INVALID
        var dc_pe_init = ParamExprId.INVALID
        match g_vals[0]:
            case .type_val(tv) | .singleton_val(tv):
                dc_inner = dm.arenas.types.resolve_canonical(tv)
            case .symbolic_param_expr(spe_dc):
                dc_pe_init = spe_dc
            case _:
                pass
        if dc_inner.is_valid() and Int(dc_inner.raw) < Int(
            dm.arenas.types.count()
        ):
            if case .meta_type(mi) = dm.arenas.types.get(dc_inner).kind:
                dc_inner = dm.arenas.types.resolve_canonical(mi)
            dc_pe_init = dm.arenas.param_exprs.make_type(dc_inner)
        if dc_pe_init.is_valid():
            if (
                dm.arenas.interner.resolve_ref(ge.name_sym) == "downcast"
                and len(g_vals) >= 2
            ):
                var dc_tr_tid = TypeId.INVALID
                match g_vals[1]:
                    case .type_val(trv) | .singleton_val(trv):
                        dc_tr_tid = dm.arenas.types.resolve_canonical(trv)
                    case _:
                        pass
                if dc_tr_tid.is_valid() and Int(dc_tr_tid.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(tmi) = dm.arenas.types.get(
                        dc_tr_tid
                    ).kind:
                        dc_tr_tid = dm.arenas.types.resolve_canonical(tmi)
                if dc_tr_tid.is_valid() and Int(dc_tr_tid.raw) < Int(
                    dm.arenas.types.count()
                ):
                    var dc_pe = dc_pe_init
                    var wrapped_dc = False
                    match dm.arenas.types.get(dc_tr_tid).kind:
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
                        last_res = EvalResult.ok(
                            PValue.symbolic_param_expr(dc_pe)
                        )
                        return True
            if dc_inner.is_valid():
                last_res = EvalResult.ok(PValue.type_val(dc_inner))
                return True
            last_res = EvalResult.ok(PValue.symbolic_param_expr(dc_pe_init))
            return True
    if (
        dm.arenas.std_symbols.is_kind(gd, StdSymbolKind.some)
        and len(g_vals) == 1
        and not has_g_ellipsis
        and prior_bound_span.is_empty()
    ):
        var some_inner = TypeId.INVALID
        match g_vals[0]:
            case .type_val(tv) | .singleton_val(tv):
                some_inner = dm.arenas.types.resolve_canonical(tv)
            case _:
                pass
        if some_inner.is_valid() and Int(some_inner.raw) < Int(
            dm.arenas.types.count()
        ):
            var some_t = make_some_trait_type(dm.arenas, some_inner)
            last_res = EvalResult.ok(PValue.type_val(some_t))
            return True
    if not has_g_ellipsis and prior_bound_span.is_empty():
        var g_sk = dm.arenas.std_symbols.kind_of_decl(gd)
        if (
            g_sk == StdSymbolKind.any_origin
            or g_sk == StdSymbolKind.untracked_origin
        ):
            var om_gd = OriginMutability.imm()
            if len(g_vals) > 0:
                var mut_v = g_vals[0]
                if case .symbolic_param_expr(mspe) = mut_v:
                    if mspe.is_valid() and Int(mspe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(mv_in) = dm.arenas.param_exprs.nodes[
                            Int(mspe.raw)
                        ]:
                            mut_v = mv_in
                match mut_v:
                    case .bool_val(gb):
                        om_gd = (
                            OriginMutability.mut() if gb else OriginMutability.imm()
                        )
                    case .int_val(giv, _):
                        om_gd = (
                            OriginMutability.mut() if giv
                            != 0 else OriginMutability.imm()
                        )
                    case .struct_val(_, mfsp):
                        var mfv = dm.arenas.param_exprs._snapshot_args(mfsp)
                        var resolved_bm = False
                        if (
                            len(mfv) == 1
                            and mfv[0].is_valid()
                            and Int(mfv[0].raw)
                            < len(dm.arenas.param_exprs.nodes)
                        ):
                            if case .value(mf_pv) = dm.arenas.param_exprs.nodes[
                                Int(mfv[0].raw)
                            ]:
                                if case .bool_val(fb) = mf_pv:
                                    om_gd = (
                                        OriginMutability.mut() if fb else OriginMutability.imm()
                                    )
                                    resolved_bm = True
                                elif case .int_val(fi, _) = mf_pv:
                                    om_gd = (
                                        OriginMutability.mut() if fi
                                        != 0 else OriginMutability.imm()
                                    )
                                    resolved_bm = True
                        if not resolved_bm:
                            om_gd = OriginMutability.parametric(
                                _pvalue_to_param_expr(
                                    dm.arenas.param_exprs, mut_v
                                )
                            )
                    case _:
                        om_gd = OriginMutability.parametric(
                            _pvalue_to_param_expr(dm.arenas.param_exprs, mut_v)
                        )
            var oid_gd = dm.arenas.origins.intern_untracked_origin(om_gd) if (
                g_sk == StdSymbolKind.untracked_origin
            ) else dm.arenas.origins.intern_any_origin(om_gd)
            last_res = EvalResult.ok(PValue.origin_val(oid_gd))
            return True
    handled = False
    return True


@inline(.never)
def _dag_alias_inst_mojo_prep(
    gd: DeclId,
    gsig: DeclSignature,
    g_is_hole: List[Bool],
    has_g_ellipsis: Bool,
    g_kws: List[UInt32],
    g_vals: List[PValue],
    g_kw_vals: List[Tuple[UInt32, PValue]],
    eff_site: FileSpan,
    is_unevaluated: Bool,
    prior_bound_span: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_res: EvalResult,
    mut bound_outer_ct: TypeId,
    mut eff_prior_bound_span: SliceSpan,
    mut env_sig: UInt64,
    mut in_uninst: Bool,
    mut ak_h: UInt64,
    mut cyc_h: UInt64,
    mut diag_rec_before: Int,
    mut def_err_before: Int,
    mut assump_ver_before: UInt64,
    mut opaque_before: UInt64,
    mut spec_stack_len_before: Int,
    mut spec_buf_before: Int,
    mut gp_specs_list: List[FnParamSpec],
    mut sanitized_g_kw_vals: List[Tuple[UInt32, PValue]],
    mut has_any_hole: Bool,
    mut has_any_kw: Bool,
    mut done: Bool,
) -> Bool:
    done = True
    if not prior_bound_span.is_empty():
        var pb_args = dm.arenas.param_exprs._snapshot_args(prior_bound_span)
        if len(pb_args) == 1:
            var o_info = _extract_leading_outer_struct_gen_info(
                dm, diag, gd, pb_args, eff_site
            )
            if o_info[0]:
                bound_outer_ct = dm.arenas.types.intern(
                    TypeKind.struct_type(o_info[1], o_info[2])
                )
                eff_prior_bound_span = SliceSpan.EMPTY
    env_sig = ctx.current_env_sig()
    in_uninst = cf_ctx.exec.in_uninstantiated_generic
    ak_h = 14695981039346656037
    ak_h = (ak_h ^ UInt64(gd.raw)) * 1099511628211
    ak_h = (ak_h ^ (UInt64(1) if is_unevaluated else UInt64(0))) * 1099511628211
    ak_h = (ak_h ^ (UInt64(1) if in_uninst else UInt64(0))) * 1099511628211
    ak_h = (ak_h ^ env_sig) * 1099511628211
    ak_h = (ak_h ^ UInt64(len(g_vals))) * 1099511628211
    for ai in range(len(g_vals)):
        ak_h = (ak_h ^ UInt64(hash(g_vals[ai]))) * 1099511628211
    if prior_bound_span.is_empty():
        if case .some(bucket) = cf_ctx.memo.alias_inst_memo.find(ak_h):
            for bi in range(len(bucket)):
                ref ent = bucket[bi]
                if (
                    ent.gd == gd
                    and ent.is_uneval == is_unevaluated
                    and ent.in_uninst_generic == in_uninst
                    and ent.env_sig == env_sig
                    and _pvalues_list_eq(ent.args, g_vals)
                ):
                    last_res = EvalResult(ent.outcome_kind, ent.val)
                    return last_res.kind != EvalOutcomeKind.error_poisoned

    var cyc_outer = UInt64(
        bound_outer_ct.raw
    ) if bound_outer_ct.is_valid() else UInt64(0)
    cyc_h = _hash_alias_cycle_key(gd, cyc_outer, g_vals)
    if case .some(cbucket) = cf_ctx.recursion.active_alias_inst_keys.find(
        cyc_h
    ):
        for ci in range(len(cbucket)):
            if (
                cbucket[ci].gd == gd
                and cbucket[ci].env_sig == cyc_outer
                and _pvalues_list_eq(cbucket[ci].args, g_vals)
            ):
                var did = ctx._emit_diag(
                    diag,
                    "recursive-decl-cycle",
                    eff_site,
                    "cyclic comptime alias instantiation",
                )
                last_res = EvalResult.failed(did)
                return False
    if len(ctx.frames) >= 1024:
        if is_unevaluated:
            cf_ctx.exec.next_opaque_fallback_id += 1
            var depth_tid = dm.arenas.types.non_struct_type()
            var depth_pid = dm.arenas.param_exprs.intern(
                ParamExprNode.quote_node(
                    dm.arenas.param_exprs.make_int(
                        Int64(cf_ctx.exec.next_opaque_fallback_id), depth_tid
                    )
                )
            )
            last_res = EvalResult.ok(PValue.symbolic_param_expr(depth_pid))
            return True
        var did = ctx._emit_diag(
            diag,
            "comptime-recursion-limit",
            eff_site,
            "comptime alias instantiation exceeded recursion limit",
        )
        last_res = EvalResult.failed(did)
        return False

    diag_rec_before = len(diag.records)
    def_err_before = len(ctx.deferred_errors)
    assump_ver_before = ctx.assumptions.mutation_version
    opaque_before = cf_ctx.exec.next_opaque_fallback_id
    spec_stack_len_before = len(ctx.active_spec_stack)
    spec_buf_before = (
        len(
            ctx.spec_buffers[
                Int(ctx.active_spec_stack[spec_stack_len_before - 1])
            ]
        ) if spec_stack_len_before
        > 0 else 0
    )

    var gct_p = dm.arenas.types.resolve_canonical(gsig.type_id)
    if gct_p.is_valid() and Int(gct_p.raw) < Int(dm.arenas.types.count()):
        if case .generator_type(gp_span, _, _) = (
            dm.arenas.types.get(gct_p).kind
        ):
            var gp_v = dm.arenas.types.fn_param_slice_view(gp_span)
            for gi in range(len(gp_v)):
                gp_specs_list.append(gp_v[gi])

    for si in range(len(g_kw_vals)):
        var kw = g_kw_vals[si][0]
        var pv = g_kw_vals[si][1]
        var is_h = si < len(g_is_hole) and g_is_hole[si]
        if is_h:
            var is_genuine_ellipsis = False
            if has_g_ellipsis and kw == 0:
                if case .ellipsis_val() = pv:
                    var has_later_pos = False
                    for sj in range(si + 1, len(g_kw_vals)):
                        if g_kw_vals[sj][0] == 0:
                            has_later_pos = True
                            break
                    if not has_later_pos:
                        is_genuine_ellipsis = True
            if is_genuine_ellipsis:
                sanitized_g_kw_vals.append((kw, PValue.ellipsis_val()))
            else:
                sanitized_g_kw_vals.append((kw, PValue.none_val()))
        else:
            sanitized_g_kw_vals.append((kw, pv))

    has_any_hole = has_g_ellipsis
    if not has_any_hole:
        for hi in range(len(g_is_hole)):
            if g_is_hole[hi]:
                has_any_hole = True
                break
    has_any_kw = False
    for ki in range(len(g_kws)):
        if g_kws[ki] != 0:
            has_any_kw = True
            break
    done = False
    return True


@inline(.never)
def _dag_alias_inst_mojo_staged[
    H: ComptimeEvalDispatch
](
    gd: DeclId,
    pdecls: List[DeclId],
    gp_specs_list: List[FnParamSpec],
    sanitized_g_kw_vals: List[Tuple[UInt32, PValue]],
    g_is_hole: List[Bool],
    has_g_ellipsis: Bool,
    eff_prior_bound_span: SliceSpan,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_res: EvalResult,
    mut eff_g_vals: List[PValue],
    mut has_any_hole: Bool,
    mut has_any_kw: Bool,
    mut skip_ellipsis_bind: Bool,
    mut done: Bool,
) -> Bool:
    done = True
    var prior_pes = dm.arenas.param_exprs._snapshot_args(eff_prior_bound_span)
    var merged_pes = prior_pes.copy()
    var ellipsis_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.ellipsis_val())
    )
    while len(merged_pes) < len(pdecls):
        merged_pes.append(ellipsis_pe)
    var old_holes = List[Int]()
    for pi in range(len(merged_pes)):
        var bpe = merged_pes[pi]
        var was_hole = not bpe.is_valid()
        if (
            not was_hole
            and bpe.is_valid()
            and Int(bpe.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            if case .value(pv) = dm.arenas.param_exprs.nodes[Int(bpe.raw)]:
                if case .ellipsis_val() = pv:
                    was_hole = True
        if was_hole:
            old_holes.append(pi)
    var sub_pdecls = List[DeclId](capacity=len(old_holes))
    var sub_gp_specs = List[FnParamSpec](capacity=len(old_holes))
    for hi in range(len(old_holes)):
        var opi = old_holes[hi]
        sub_pdecls.append(pdecls[opi] if opi < len(pdecls) else DeclId.INVALID)
        if opi < len(gp_specs_list):
            sub_gp_specs.append(gp_specs_list[opi])
        elif len(gp_specs_list) > 0:
            sub_gp_specs.append(
                FnParamSpec(
                    0,
                    TypeId.INVALID,
                    ArgConvention.imm,
                    PassingKind.pos_or_kw,
                    False,
                    ParamExprId.INVALID,
                )
            )
    var slot_res = _resolve_param_slots_core[H](
        gd,
        sub_pdecls,
        sub_gp_specs,
        sanitized_g_kw_vals,
        allow_infer_from_call=True,
        enforce_pos_arity=False,
        enforce_kw_names=True,
        is_struct_sub=True,
        dm=dm,
        diag=diag,
        ctx=ctx,
        cf_ctx=cf_ctx,
        call_span=eff_site,
        defer_trailing_defaults=has_g_ellipsis,
    )
    if slot_res.err_diag:
        last_res = EvalResult.failed(slot_res.err_diag.value())
        return False
    for hi in range(len(old_holes)):
        var opi = old_holes[hi]
        var sai = (
            slot_res.slot_arg_idx[hi] if hi < len(slot_res.slot_arg_idx) else -1
        )
        var is_h = sai >= 0 and sai < len(g_is_hole) and g_is_hole[sai]
        if (
            hi < len(slot_res.slot_filled)
            and slot_res.slot_filled[hi]
            and not is_h
            and opi < len(merged_pes)
        ):
            merged_pes[opi] = _pvalue_to_param_expr(
                dm.arenas.param_exprs, slot_res.sub_vals[hi]
            )
    var still_has_hole = has_g_ellipsis
    if not still_has_hole:
        for pi in range(len(merged_pes)):
            var mpe = merged_pes[pi]
            var is_eh = not mpe.is_valid()
            if (
                not is_eh
                and mpe.is_valid()
                and Int(mpe.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .value(pv) = dm.arenas.param_exprs.nodes[Int(mpe.raw)]:
                    if case .ellipsis_val() = pv:
                        is_eh = True
            if is_eh:
                var h_pk = (
                    gp_specs_list[pi].passing if pi
                    < len(gp_specs_list) else PassingKind.pos_or_kw
                )
                if (
                    h_pk != PassingKind.implicit
                    and h_pk != PassingKind.infer_only
                ):
                    still_has_hole = True
                    break
    if still_has_hole:
        last_res = EvalResult.ok(
            PValue.generator_val(
                gd,
                dm.arenas.param_exprs.push_args(ImmSpan(merged_pes)),
            )
        )
        return True
    var merged_vals = List[PValue](capacity=len(merged_pes))
    for pi in range(len(merged_pes)):
        var mpe = merged_pes[pi]
        if mpe.is_valid() and Int(mpe.raw) < len(dm.arenas.param_exprs.nodes):
            if case .value(pv) = dm.arenas.param_exprs.nodes[Int(mpe.raw)]:
                merged_vals.append(pv)
                continue
        merged_vals.append(PValue.symbolic_param_expr(mpe))
    eff_g_vals = merged_vals^
    has_any_hole = False
    has_any_kw = False
    skip_ellipsis_bind = True
    done = False
    return True


@inline(.never)
def _dag_alias_inst_mojo_partial[
    H: ComptimeEvalDispatch
](
    gd: DeclId,
    pdecls: List[DeclId],
    gp_specs_list: List[FnParamSpec],
    sanitized_g_kw_vals: List[Tuple[UInt32, PValue]],
    g_is_hole: List[Bool],
    has_g_ellipsis: Bool,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_res: EvalResult,
) -> Bool:
    var n_slots = max(len(pdecls), len(gp_specs_list))
    var eff_pdecls = List[DeclId](capacity=n_slots)
    var eff_gp_specs = List[FnParamSpec](capacity=n_slots)
    for pi in range(n_slots):
        eff_pdecls.append(pdecls[pi] if pi < len(pdecls) else DeclId.INVALID)
        if pi < len(gp_specs_list):
            eff_gp_specs.append(gp_specs_list[pi])
        else:
            eff_gp_specs.append(
                FnParamSpec(
                    0,
                    TypeId.INVALID,
                    ArgConvention.imm,
                    PassingKind.pos_or_kw,
                    False,
                    ParamExprId.INVALID,
                )
            )
    var slot_res = _resolve_param_slots_core[H](
        gd,
        eff_pdecls,
        eff_gp_specs,
        sanitized_g_kw_vals,
        allow_infer_from_call=True,
        enforce_pos_arity=False,
        enforce_kw_names=True,
        is_struct_sub=True,
        dm=dm,
        diag=diag,
        ctx=ctx,
        cf_ctx=cf_ctx,
        call_span=eff_site,
        defer_trailing_defaults=has_g_ellipsis,
        deduce_infer_only=True,
    )
    if slot_res.err_diag:
        last_res = EvalResult.failed(slot_res.err_diag.value())
        return False
    var ellipsis_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.ellipsis_val())
    )
    var partial_pes = List[ParamExprId](capacity=n_slots)
    for pi in range(n_slots):
        var sai = (
            slot_res.slot_arg_idx[pi] if pi < len(slot_res.slot_arg_idx) else -1
        )
        var is_h = sai >= 0 and sai < len(g_is_hole) and g_is_hole[sai]
        if (
            pi < len(slot_res.slot_filled)
            and slot_res.slot_filled[pi]
            and not is_h
        ):
            partial_pes.append(
                _pvalue_to_param_expr(
                    dm.arenas.param_exprs,
                    slot_res.sub_vals[pi],
                )
            )
        else:
            partial_pes.append(ellipsis_pe)
    last_res = EvalResult.ok(
        PValue.generator_val(
            gd,
            dm.arenas.param_exprs.push_args(ImmSpan(partial_pes)),
        )
    )
    return True


@inline(.never)
def _dag_alias_inst_mojo_bind_outer(
    bound_outer_ct: TypeId,
    gp_specs_list: List[FnParamSpec],
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> Bool:
    if bound_outer_ct.is_valid():
        var self_sym_dg = dm.arenas.interner.intern("Self")
        ctx.bind_local(self_sym_dg, PValue.type_val(bound_outer_ct))
        if case .struct_type(osd_b_raw, o_pspan) = (
            dm.arenas.types.get(bound_outer_ct).kind
        ):
            var o_pspan_c = o_pspan
            var osd_b = _unwrap_import_decl(dm, diag, osd_b_raw, eff_site)
            if dm.arenas.decls.has_signature(osd_b):
                var osig_b = dm.arenas.decls.get_signature(osd_b).copy()
                var opd_v = dm.arenas.decls.decl_ids_view(osig_b.param_decls)
                var opd_list = List[DeclId](capacity=len(opd_v))
                for opi in range(len(opd_v)):
                    opd_list.append(opd_v[opi])
                var opv_v = dm.arenas.types.param_slice_view(o_pspan_c)
                var opv_list = List[ParamExprId](capacity=len(opv_v))
                for opi in range(len(opv_v)):
                    opv_list.append(opv_v[opi])
                var onb = min(len(opd_list), len(opv_list))
                for opi in range(onb):
                    var opev = eval_param_expr_with_inliner(
                        opv_list[opi],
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
                    var obval = (
                        opev.value if opev.kind
                        != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                            opv_list[opi]
                        )
                    )
                    ctx.bind_decl(opd_list[opi], obval)
                    var opsym = dm.arenas.decls.get_entry(
                        opd_list[opi]
                    ).name_sym
                    if opsym != 0:
                        ctx.bind_local(opsym, obval)
    var has_var_gp = False
    for gi_v in range(len(gp_specs_list)):
        if (
            gp_specs_list[gi_v].passing == PassingKind.variadic_types
            or gp_specs_list[gi_v].passing == PassingKind.variadic_vals
        ):
            has_var_gp = True
            break
    return has_var_gp


@inline(.never)
def _dag_alias_inst_mojo_bind_and_push[
    H: ComptimeEvalDispatch
](
    gd: DeclId,
    ge: DeclEntry,
    gsig: DeclSignature,
    pdecls: List[DeclId],
    gp_specs_list: List[FnParamSpec],
    g_vals: List[PValue],
    prior_bound_span: SliceSpan,
    g_file_id: FileId,
    g_ast: UInt32,
    gcd_init_expr: ExprId,
    bound_outer_ct: TypeId,
    eff_g_vals: List[PValue],
    eff_g_kw_vals: List[Tuple[UInt32, PValue]],
    has_any_hole: Bool,
    has_any_kw: Bool,
    has_var_gp: Bool,
    has_g_ellipsis: Bool,
    skip_ellipsis_bind: Bool,
    gf: Int,
    env_sig: UInt64,
    in_uninst: Bool,
    ak_h: UInt64,
    cyc_h: UInt64,
    diag_rec_before: Int,
    def_err_before: Int,
    assump_ver_before: UInt64,
    opaque_before: UInt64,
    spec_stack_len_before: Int,
    spec_buf_before: Int,
    eff_site: FileSpan,
    is_unevaluated: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut stack: List[_AstDagFrame],
    mut last_res: EvalResult,
) -> Bool:
    if not has_any_hole and (
        len(eff_g_vals) < len(pdecls) or has_any_kw or has_var_gp
    ):
        var gct0 = dm.arenas.types.resolve_canonical(gsig.type_id)
        var handled_slots = False
        if gct0.is_valid() and Int(gct0.raw) < Int(dm.arenas.types.count()):
            if case .generator_type(gp_span, _, _) = (
                dm.arenas.types.get(gct0).kind
            ):
                var gp_specs = dm.arenas.types.fn_param_slice_view(gp_span)
                var n_gp = len(gp_specs)
                if n_gp > 0:
                    handled_slots = True
                    var eff_pdecls = List[DeclId](capacity=n_gp)
                    for gi in range(n_gp):
                        eff_pdecls.append(
                            pdecls[gi] if gi < len(pdecls) else DeclId.INVALID
                        )
                    var gp_specs_list = List[FnParamSpec](capacity=n_gp)
                    for gi in range(n_gp):
                        gp_specs_list.append(gp_specs[gi])
                    var slot_res = _resolve_param_slots_core[H](
                        gd,
                        eff_pdecls,
                        gp_specs_list,
                        eff_g_kw_vals,
                        allow_infer_from_call=False,
                        enforce_pos_arity=False,
                        enforce_kw_names=True,
                        is_struct_sub=True,
                        dm=dm,
                        diag=diag,
                        ctx=ctx,
                        cf_ctx=cf_ctx,
                        call_span=eff_site,
                        defer_trailing_defaults=False,
                        deduce_infer_only=True,
                    )
                    if slot_res.err_diag:
                        ctx.pop_frame(gf)
                        last_res = EvalResult.failed(slot_res.err_diag.value())
                        return False
                    for pi in range(n_gp):
                        if (
                            pi < len(slot_res.slot_filled)
                            and slot_res.slot_filled[pi]
                        ):
                            if eff_pdecls[pi].is_valid():
                                ctx.bind_decl(
                                    eff_pdecls[pi],
                                    slot_res.sub_vals[pi],
                                )
                                var psym = dm.arenas.decls.get_entry(
                                    eff_pdecls[pi]
                                ).name_sym
                                if psym != 0:
                                    ctx.bind_local(
                                        psym,
                                        slot_res.sub_vals[pi],
                                    )
                            var is_def_filled = (
                                pi >= len(slot_res.slot_arg_idx)
                                or slot_res.slot_arg_idx[pi] < 0
                            )
                            if is_def_filled:
                                var def_tid = TypeId.INVALID
                                if case .type_val(t0) = (slot_res.sub_vals[pi]):
                                    def_tid = t0
                                elif case .singleton_val(t0) = (
                                    slot_res.sub_vals[pi]
                                ):
                                    def_tid = t0
                                if def_tid.is_valid():
                                    var vis_def = Set[TypeId]()
                                    if case .some(werr) = (
                                        _check_type_struct_where_recursive[H](
                                            def_tid,
                                            dm,
                                            diag,
                                            ctx,
                                            cf_ctx,
                                            eff_site,
                                            vis_def,
                                        )
                                    ):
                                        ctx.pop_frame(gf)
                                        last_res = EvalResult.failed(werr)
                                        return False
        if not handled_slots:
            var nb = min(len(pdecls), len(eff_g_vals))
            for pi in range(nb):
                var bv_n = narrow_mut_origin_pval_for_imm_param(
                    eff_g_vals[pi],
                    gp_specs_list[pi].type_id if pi
                    < len(gp_specs_list) else TypeId.INVALID,
                    dm,
                    pdecls[pi],
                )
                ctx.bind_decl(pdecls[pi], bv_n)
                var psym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
                if psym != 0:
                    ctx.bind_local(psym, bv_n)
    else:
        var nb = min(len(pdecls), len(eff_g_vals))
        for pi in range(nb):
            if skip_ellipsis_bind:
                if case .ellipsis_val() = eff_g_vals[pi]:
                    continue
            var bv_n = narrow_mut_origin_pval_for_imm_param(
                eff_g_vals[pi],
                gp_specs_list[pi].type_id if pi
                < len(gp_specs_list) else TypeId.INVALID,
                dm,
                pdecls[pi],
            )
            ctx.bind_decl(pdecls[pi], bv_n)
            var psym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
            if psym != 0:
                ctx.bind_local(psym, bv_n)

    var dag_alias_chk_pes = List[ParamExprId]()
    for pi in range(len(pdecls)):
        if case .some(bv) = ctx.lookup_decl(pdecls[pi]):
            dag_alias_chk_pes.append(
                _pvalue_to_param_expr(dm.arenas.param_exprs, bv)
            )
        elif pi < len(eff_g_vals):
            dag_alias_chk_pes.append(
                _pvalue_to_param_expr(dm.arenas.param_exprs, eff_g_vals[pi])
            )
    if case .some(dag_a_berr) = (
        _check_decl_param_bounds_and_types_ct(
            gd,
            dag_alias_chk_pes,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
        )
    ):
        ctx.pop_frame(gf)
        last_res = EvalResult.failed(dag_a_berr)
        return False

    var cyc_outer_b = UInt64(
        bound_outer_ct.raw
    ) if bound_outer_ct.is_valid() else UInt64(0)
    ref c_bucket = cf_ctx.recursion.active_alias_inst_keys.setdefault(
        cyc_h, List[_ActiveAliasInstKey]()
    )
    c_bucket.append(_ActiveAliasInstKey(gd, cyc_outer_b, g_vals.copy()))

    var af = _AstDagFrame(_AstDagFrameKind.alias_inst_finish)
    af.decl_id = gd
    af.sym = bound_outer_ct.raw if bound_outer_ct.is_valid() else UInt32(0)
    af.type_id = bound_outer_ct if bound_outer_ct.is_valid() else (
        dm.arenas.types.type_type() if not prior_bound_span.is_empty() else TypeId.INVALID
    )
    af.saved_int = gf
    af.saved_u64 = ak_h
    af.saved_u64_2 = cyc_h
    af.saved_u64_3 = env_sig
    af.saved_bool = is_unevaluated
    af.saved_bool_2 = in_uninst
    af.vals = g_vals.copy()
    af.snap_diag_rec = diag_rec_before
    af.snap_def_err = def_err_before
    af.snap_assump_ver = assump_ver_before
    af.snap_opaque = opaque_before
    af.snap_spec_len = spec_stack_len_before
    af.snap_spec_buf = spec_buf_before
    var alias_eval_scope = ge.scope
    if (
        dm.arenas.decls.is_valid_id(ge.parent_decl)
        and dm.arenas.decls.get_entry(ge.parent_decl).kind
        == DeclKind.extension_decl
        and dm.arenas.decls.has_signature(ge.parent_decl)
    ):
        var ext_ms_a = dm.arenas.decls.get_signature(
            ge.parent_decl
        ).members_scope
        if ext_ms_a.is_valid():
            alias_eval_scope = ext_ms_a
    stack.append(af^)
    stack.append(
        _AstDagFrame.eval_expr(
            g_file_id,
            g_ast,
            gcd_init_expr,
            alias_eval_scope,
            require_comptime=True,
            is_unevaluated=is_unevaluated,
        )
    )
    return True


@inline(.never)
def _dag_alias_inst_mojoc[
    H: ComptimeEvalDispatch
](
    gd: DeclId,
    gsig: DeclSignature,
    pdecls: List[DeclId],
    g_is_hole: List[Bool],
    has_g_ellipsis: Bool,
    g_pes: List[ParamExprId],
    g_kw_vals: List[Tuple[UInt32, PValue]],
    prior_bound_span: SliceSpan,
    eff_site: FileSpan,
    require_comptime: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut last_res: EvalResult,
) -> Bool:
    var eff_pes = g_pes.copy()
    var is_partial = False
    for si in range(len(g_is_hole)):
        if g_is_hole[si]:
            is_partial = True
            break
    var partial_binds = List[ParamExprId]()
    var gct0 = dm.arenas.types.resolve_canonical(gsig.type_id)
    if gct0.is_valid() and Int(gct0.raw) < Int(dm.arenas.types.count()):
        if case .generator_type(gp_span, _, _) = dm.arenas.types.get(gct0).kind:
            var gp_specs = dm.arenas.types.fn_param_slice_view(gp_span)
            var n_gp = len(gp_specs)
            if n_gp > 0:
                var eff_pdecls = List[DeclId](capacity=n_gp)
                for gi in range(n_gp):
                    eff_pdecls.append(
                        pdecls[gi] if gi < len(pdecls) else DeclId.INVALID
                    )
                var gp_specs_list = List[FnParamSpec](capacity=n_gp)
                for gi in range(n_gp):
                    gp_specs_list.append(gp_specs[gi])
                var slot_res = _resolve_param_slots_core[H](
                    gd,
                    eff_pdecls,
                    gp_specs_list,
                    g_kw_vals,
                    allow_infer_from_call=has_g_ellipsis,
                    enforce_pos_arity=True,
                    enforce_kw_names=True,
                    is_struct_sub=True,
                    dm=dm,
                    diag=diag,
                    ctx=ctx,
                    cf_ctx=cf_ctx,
                    call_span=eff_site,
                    defer_trailing_defaults=has_g_ellipsis,
                    deduce_infer_only=True,
                )
                if slot_res.err_diag:
                    last_res = EvalResult.failed(slot_res.err_diag.value())
                    return False
                partial_binds = List[ParamExprId](capacity=n_gp)
                var ell_wild_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.ellipsis_val())
                )
                var has_hole_slot = False
                for gi in range(n_gp):
                    var sai = (
                        slot_res.slot_arg_idx[gi] if gi
                        < len(slot_res.slot_arg_idx) else -1
                    )
                    var is_h = (
                        sai >= 0 and sai < len(g_is_hole) and g_is_hole[sai]
                    )
                    if (
                        gi < len(slot_res.slot_filled)
                        and slot_res.slot_filled[gi]
                        and not is_h
                    ):
                        partial_binds.append(
                            _pvalue_to_param_expr(
                                dm.arenas.param_exprs,
                                slot_res.sub_vals[gi],
                            )
                        )
                    elif not has_g_ellipsis:
                        partial_binds.append(ell_wild_pe)
                    else:
                        has_hole_slot = True
                        partial_binds.append(ParamExprId.INVALID)
                if (
                    slot_res.all_slots_filled or not has_g_ellipsis
                ) and not has_hole_slot:
                    is_partial = False
                    eff_pes = partial_binds.copy()
                else:
                    is_partial = True
    var mojoc_chk_pes = partial_binds.copy() if (
        is_partial and len(partial_binds) > 0
    ) else eff_pes.copy()
    if len(mojoc_chk_pes) > 0:
        if case .some(ma_berr) = _check_decl_param_bounds_and_types_ct(
            gd, mojoc_chk_pes, dm, diag, ctx, cf_ctx, eff_site
        ):
            last_res = EvalResult.failed(ma_berr)
            return False
    if case .some(mres) = eval_mojoc_alias_body_for_dag(
        gd,
        gsig.type_id,
        is_partial,
        partial_binds,
        eff_pes,
        prior_bound_span,
        dm,
        diag,
        ctx,
        cf_ctx,
        eff_site,
        require_comptime,
    ):
        last_res = mres.copy()
        return last_res.kind != EvalOutcomeKind.error_poisoned
    last_res = EvalResult.ok(PValue.none_val())
    return True


@inline(.never)
def _dag_alias_inst_mojo_source[
    H: ComptimeEvalDispatch
](
    gd: DeclId,
    ge: DeclEntry,
    gsig: DeclSignature,
    pdecls: List[DeclId],
    g_file_id: FileId,
    g_ast: UInt32,
    gcd_init_expr: ExprId,
    g_is_hole: List[Bool],
    has_g_ellipsis: Bool,
    g_kws: List[UInt32],
    g_vals: List[PValue],
    g_kw_vals: List[Tuple[UInt32, PValue]],
    eff_site: FileSpan,
    is_unevaluated: Bool,
    prior_bound_span: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut stack: List[_AstDagFrame],
    mut last_res: EvalResult,
) -> Bool:
    var bound_outer_ct = TypeId.INVALID
    var eff_prior_bound_span = prior_bound_span
    var env_sig = UInt64(0)
    var in_uninst = False
    var ak_h = UInt64(0)
    var cyc_h = UInt64(0)
    var diag_rec_before = 0
    var def_err_before = 0
    var assump_ver_before = UInt64(0)
    var opaque_before = UInt64(0)
    var spec_stack_len_before = 0
    var spec_buf_before = 0
    var gp_specs_list = List[FnParamSpec]()
    var sanitized_g_kw_vals = List[Tuple[UInt32, PValue]](
        capacity=len(g_kw_vals)
    )
    var has_any_hole = False
    var has_any_kw = False
    var done = False
    var prep_ok = _dag_alias_inst_mojo_prep(
        gd,
        gsig,
        g_is_hole,
        has_g_ellipsis,
        g_kws,
        g_vals,
        g_kw_vals,
        eff_site,
        is_unevaluated,
        prior_bound_span,
        dm,
        diag,
        ctx,
        cf_ctx,
        last_res,
        bound_outer_ct,
        eff_prior_bound_span,
        env_sig,
        in_uninst,
        ak_h,
        cyc_h,
        diag_rec_before,
        def_err_before,
        assump_ver_before,
        opaque_before,
        spec_stack_len_before,
        spec_buf_before,
        gp_specs_list,
        sanitized_g_kw_vals,
        has_any_hole,
        has_any_kw,
        done,
    )
    if done:
        return prep_ok
    var eff_g_vals = g_vals.copy()
    var eff_g_kw_vals = g_kw_vals.copy()
    var skip_ellipsis_bind = False
    if not eff_prior_bound_span.is_empty():
        var st_done = False
        var st_ok = _dag_alias_inst_mojo_staged[H](
            gd,
            pdecls,
            gp_specs_list,
            sanitized_g_kw_vals,
            g_is_hole,
            has_g_ellipsis,
            eff_prior_bound_span,
            eff_site,
            dm,
            diag,
            ctx,
            cf_ctx,
            last_res,
            eff_g_vals,
            has_any_hole,
            has_any_kw,
            skip_ellipsis_bind,
            st_done,
        )
        if st_done:
            return st_ok
    elif has_any_hole:
        return _dag_alias_inst_mojo_partial[H](
            gd,
            pdecls,
            gp_specs_list,
            sanitized_g_kw_vals,
            g_is_hole,
            has_g_ellipsis,
            eff_site,
            dm,
            diag,
            ctx,
            cf_ctx,
            last_res,
        )
    var gf = ctx.push_frame()
    var has_var_gp = _dag_alias_inst_mojo_bind_outer(
        bound_outer_ct, gp_specs_list, eff_site, dm, diag, ctx, cf_ctx
    )
    return _dag_alias_inst_mojo_bind_and_push[H](
        gd,
        ge,
        gsig,
        pdecls,
        gp_specs_list,
        g_vals,
        prior_bound_span,
        g_file_id,
        g_ast,
        gcd_init_expr,
        bound_outer_ct,
        eff_g_vals,
        eff_g_kw_vals,
        has_any_hole,
        has_any_kw,
        has_var_gp,
        has_g_ellipsis,
        skip_ellipsis_bind,
        gf,
        env_sig,
        in_uninst,
        ak_h,
        cyc_h,
        diag_rec_before,
        def_err_before,
        assump_ver_before,
        opaque_before,
        spec_stack_len_before,
        spec_buf_before,
        eff_site,
        is_unevaluated,
        dm,
        diag,
        ctx,
        cf_ctx,
        stack,
        last_res,
    )


@inline(.never)
def _dag_start_alias_inst_from_args[
    H: ComptimeEvalDispatch
](
    gd: DeclId,
    ge: DeclEntry,
    g_is_hole: List[Bool],
    has_g_ellipsis: Bool,
    g_kws: List[UInt32],
    g_vals: List[PValue],
    g_pes: List[ParamExprId],
    g_kw_vals: List[Tuple[UInt32, PValue]],
    eff_site: FileSpan,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut stack: List[_AstDagFrame],
    mut last_res: EvalResult,
    prior_bound_span: SliceSpan = SliceSpan.EMPTY,
) -> Bool:
    """Returns False if error_poisoned was set in last_res."""
    if not dm.arenas.decls.has_signature(gd):
        last_res = EvalResult.ok(PValue.none_val())
        return True
    var std_h = False
    var std_ok = _dag_alias_inst_special_std(
        gd,
        ge,
        has_g_ellipsis,
        g_vals,
        eff_site,
        prior_bound_span,
        dm,
        diag,
        last_res,
        std_h,
    )
    if std_h:
        return std_ok
    var gsig = dm.arenas.decls.get_signature(gd).copy()
    var pv_d = dm.arenas.decls.decl_ids_view(gsig.param_decls)
    var pdecls = List[DeclId](capacity=len(pv_d))
    for pi in range(len(pv_d)):
        pdecls.append(pv_d[pi])
    if ge.source_kind == DeclOriginSource.mojo_source:
        var g_ref = dm.decl_ast_ref.get(gd)
        if g_ref:
            var gr = g_ref.value()
            var g_ast = dm.files.entries[Int(gr[0].raw)].ast_idx
            if case .comptime_decl(gcd_idx) = (
                dm.files.asts[Int(g_ast)].get_stmt(gr[1]).kind
            ):
                var gcd = dm.files.asts[Int(g_ast)].get_comptime_decl(gcd_idx)
                if gcd.init_expr.is_valid():
                    return _dag_alias_inst_mojo_source[H](
                        gd,
                        ge,
                        gsig,
                        pdecls,
                        gr[0],
                        g_ast,
                        gcd.init_expr,
                        g_is_hole,
                        has_g_ellipsis,
                        g_kws,
                        g_vals,
                        g_kw_vals,
                        eff_site,
                        is_unevaluated,
                        prior_bound_span,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        stack,
                        last_res,
                    )
        last_res = EvalResult.ok(PValue.none_val())
        return True
    return _dag_alias_inst_mojoc[H](
        gd,
        gsig,
        pdecls,
        g_is_hole,
        has_g_ellipsis,
        g_pes,
        g_kw_vals,
        prior_bound_span,
        eff_site,
        require_comptime,
        dm,
        diag,
        ctx,
        cf_ctx,
        last_res,
    )


@inline(.never)
def _dag_step_sub_ab_list_and_sel(
    frame: _AstDagFrame,
    br: EvalResult,
    a_idx: UInt32,
    f_id: FileId,
    f_scope: ScopeId,
    f_req: Bool,
    f_uneval: Bool,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_sub: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if case .mem_ref_val(raw_id, _) = br.value:
        if (raw_id & _CT_LIST_BLOB_TAG) != 0:
            var sview = dm.files.asts[Int(a_idx)].view_call_args(frame.sub_span)
            if len(sview) >= 1:
                var iv_e = sview[0].value
                var sf = _AstDagFrame(_AstDagFrameKind.sub_list_idx_finish)
                sf.file_id = f_id
                sf.ast_idx = a_idx
                sf.expr_id = frame.expr_id
                sf.expr_id_2 = frame.expr_id_2
                sf.sub_span = frame.sub_span
                sf.scope = f_scope
                sf.eff_site = eff_site
                sf.require_comptime = f_req
                sf.is_unevaluated = f_uneval
                sf.saved_int = Int(raw_id & UInt32(0x3FFF_FFFF))
                sf.saved_bool = False
                sf.saved_val = br.value
                stack.append(sf^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id, a_idx, iv_e, f_scope, f_req, f_uneval
                    )
                )
                handled_sub = True
    elif case .symbolic_param_expr(sel_pe) = br.value:
        if sel_pe.is_valid() and Int(sel_pe.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .param_op(
                ParamOpCode.select, sel_asp, sel_rtid
            ) = dm.arenas.param_exprs.nodes[Int(sel_pe.raw)]:
                var sel_av = dm.arenas.param_exprs._snapshot_args(sel_asp)
                if (
                    len(sel_av) == 3
                    and sel_av[1].is_valid()
                    and sel_av[2].is_valid()
                    and Int(sel_av[1].raw) < len(dm.arenas.param_exprs.nodes)
                    and Int(sel_av[2].raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    if case .value(
                        .mem_ref_val(raw_t, _)
                    ) = dm.arenas.param_exprs.nodes[Int(sel_av[1].raw)]:
                        if case .value(
                            .mem_ref_val(raw_e, _)
                        ) = dm.arenas.param_exprs.nodes[Int(sel_av[2].raw)]:
                            if (raw_t & _CT_LIST_BLOB_TAG) != 0 and (
                                raw_e & _CT_LIST_BLOB_TAG
                            ) != 0:
                                var sview = dm.files.asts[
                                    Int(a_idx)
                                ].view_call_args(frame.sub_span)
                                if len(sview) >= 1:
                                    var iv_e = sview[0].value
                                    var sf = _AstDagFrame(
                                        _AstDagFrameKind.sub_list_idx_finish
                                    )
                                    sf.file_id = f_id
                                    sf.ast_idx = a_idx
                                    sf.expr_id = frame.expr_id
                                    sf.expr_id_2 = frame.expr_id_2
                                    sf.sub_span = frame.sub_span
                                    sf.scope = f_scope
                                    sf.eff_site = eff_site
                                    sf.require_comptime = f_req
                                    sf.is_unevaluated = f_uneval
                                    sf.saved_int = Int(
                                        raw_t & UInt32(0x3FFF_FFFF)
                                    )
                                    sf.saved_u64 = UInt64(sel_av[0].raw)
                                    sf.saved_u64_2 = UInt64(
                                        raw_e & UInt32(0x3FFF_FFFF)
                                    )
                                    sf.saved_bool = True
                                    sf.saved_val = br.value
                                    stack.append(sf^)
                                    stack.append(
                                        _AstDagFrame.eval_expr(
                                            f_id,
                                            a_idx,
                                            iv_e,
                                            f_scope,
                                            f_req,
                                            f_uneval,
                                        )
                                    )
                                    handled_sub = True
                    elif case .value(
                        .param_list_val(pl_t_tid, _)
                    ) = dm.arenas.param_exprs.nodes[Int(sel_av[1].raw)]:
                        if case .value(
                            .param_list_val(_, _)
                        ) = dm.arenas.param_exprs.nodes[Int(sel_av[2].raw)]:
                            var sview_pl = dm.files.asts[
                                Int(a_idx)
                            ].view_call_args(frame.sub_span)
                            if len(sview_pl) >= 1:
                                var iv_pl = sview_pl[0].value
                                var sf_pl = _AstDagFrame(
                                    _AstDagFrameKind.sub_plist_idx_finish
                                )
                                sf_pl.file_id = f_id
                                sf_pl.ast_idx = a_idx
                                sf_pl.expr_id = frame.expr_id
                                sf_pl.expr_id_2 = frame.expr_id_2
                                sf_pl.scope = f_scope
                                sf_pl.eff_site = eff_site
                                sf_pl.require_comptime = f_req
                                sf_pl.is_unevaluated = f_uneval
                                sf_pl.type_id = (
                                    sel_rtid if sel_rtid.is_valid() else pl_t_tid
                                )
                                sf_pl.sub_span = SliceSpan.EMPTY
                                sf_pl.saved_val = br.value
                                sf_pl.saved_bool = True
                                sf_pl.saved_u64 = UInt64(frame.sub_span.start)
                                sf_pl.saved_u64_2 = UInt64(frame.sub_span.count)
                                stack.append(sf_pl^)
                                stack.append(
                                    _AstDagFrame.eval_expr(
                                        f_id,
                                        a_idx,
                                        iv_pl,
                                        f_scope,
                                        f_req,
                                        f_uneval,
                                    )
                                )
                                handled_sub = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_sub_ab_plist_and_type[
    H: ComptimeEvalDispatch
](
    frame: _AstDagFrame,
    br: EvalResult,
    a_idx: UInt32,
    f_id: FileId,
    f_scope: ScopeId,
    f_req: Bool,
    f_uneval: Bool,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_sub: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if case .some(pl_unw) = (
        _unwrap_param_list_instance_for_subscript(br.value, dm, cf_ctx)
    ):
        var sview = dm.files.asts[Int(a_idx)].view_call_args(frame.sub_span)
        if len(sview) >= 1:
            var iv_e = sview[0].value
            var sf = _AstDagFrame(_AstDagFrameKind.sub_plist_idx_finish)
            sf.file_id = f_id
            sf.ast_idx = a_idx
            sf.expr_id = frame.expr_id
            sf.expr_id_2 = frame.expr_id_2
            sf.scope = f_scope
            sf.eff_site = eff_site
            sf.require_comptime = f_req
            sf.is_unevaluated = f_uneval
            if case .param_list_val(pl_tid, espan) = pl_unw[0]:
                sf.type_id = pl_tid
                sf.sub_span = espan
            else:
                sf.type_id = dm.arenas.types.type_type() if pl_unw[
                    1
                ] else int_tid
                sf.sub_span = SliceSpan.EMPTY
            sf.saved_val = pl_unw[0]
            sf.saved_u64 = UInt64(frame.sub_span.start)
            sf.saved_u64_2 = UInt64(frame.sub_span.count)
            stack.append(sf^)
            stack.append(
                _AstDagFrame.eval_expr(
                    f_id, a_idx, iv_e, f_scope, f_req, f_uneval
                )
            )
            handled_sub = True
    elif case .type_val(bt) = br.value:
        var ct = dm.arenas.types.resolve_canonical(bt)
        if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
            var ctkind = dm.arenas.types.get(ct).kind
            if case .struct_type(sd_raw, old_pspan) = ctkind:
                var has_staged_holes = (not old_pspan.is_empty()) and (
                    ct in cf_ctx.memo.struct_hole_slots
                )
                if not has_staged_holes and not old_pspan.is_empty():
                    var opv_chk = dm.arenas.types.param_slice_view(old_pspan)
                    for oci in range(len(opv_chk)):
                        var ope_c = opv_chk[oci]
                        if not ope_c.is_valid():
                            has_staged_holes = True
                            break
                        if Int(ope_c.raw) < len(dm.arenas.param_exprs.nodes):
                            if case .value(.ellipsis_val()) = (
                                dm.arenas.param_exprs.nodes[Int(ope_c.raw)]
                            ):
                                has_staged_holes = True
                                break
                if old_pspan.is_empty() or has_staged_holes:
                    var sview = dm.files.asts[Int(a_idx)].view_call_args(
                        frame.sub_span
                    )
                    var s_items = List[AstCallArg](capacity=len(sview))
                    for si in range(len(sview)):
                        s_items.append(sview[si])
                    var has_ellipsis_or_star = False
                    var has_ellipsis = False
                    var s_is_hole = List[Bool](capacity=len(s_items))
                    for si in range(len(s_items)):
                        var item_hole = False
                        if s_items[si].unpack_style == AstArgUnpackStyle.star:
                            has_ellipsis_or_star = True
                        var su = dm.files.asts[Int(a_idx)].unwrap_parens(
                            s_items[si].value
                        )
                        if su.is_valid():
                            var sk = dm.files.asts[Int(a_idx)].get_expr(su).kind
                            if case .ellipsis_lit() = sk:
                                has_ellipsis_or_star = True
                                has_ellipsis = True
                                item_hole = True
                            elif case .discard_lit() = sk:
                                item_hole = True
                            elif case .decl_ref(wsym, _) = sk:
                                if wsym == StringInterner.SYM_WILDCARD:
                                    item_hole = True
                            elif case .unary_op(uop, _) = sk:
                                if uop == AstUnaryOp.unpack_star:
                                    has_ellipsis_or_star = True
                        s_is_hole.append(item_hole)
                    if len(s_items) == 0:
                        var parent_is_attr_base0 = (
                            len(stack) > 0
                            and stack[len(stack) - 1].kind
                            == _AstDagFrameKind.attr_after_base
                        )
                        last_res = _dag_finish_struct_subscript[H](
                            sd_raw,
                            ct,
                            old_pspan,
                            has_staged_holes,
                            s_items,
                            s_is_hole,
                            has_ellipsis_or_star,
                            has_ellipsis,
                            List[ParamExprId](),
                            List[Tuple[UInt32, PValue]](),
                            eff_site,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            allow_partial_for_attr=parent_is_attr_base0,
                        )
                        if last_res.kind == EvalOutcomeKind.error_poisoned:
                            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                            return last_res.copy()
                    else:
                        var sf = _AstDagFrame(
                            _AstDagFrameKind.sub_struct_collect
                        )
                        sf.file_id = f_id
                        sf.ast_idx = a_idx
                        sf.scope = f_scope
                        sf.eff_site = eff_site
                        sf.is_unevaluated = f_uneval
                        sf.decl_id = sd_raw
                        sf.type_id = ct
                        sf.sub_span = old_pspan
                        sf.saved_bool = has_staged_holes
                        sf.saved_bool_2 = has_ellipsis_or_star
                        sf.snap_spec_len = 1 if has_ellipsis else 0
                        sf.call_args = s_items.copy()
                        sf.bools = s_is_hole^
                        sf.idx = 0
                        var first_e = s_items[0].value
                        var ia_pv0 = _try_eval_inferred_attr_sub_arg(
                            dm,
                            diag,
                            a_idx,
                            sd_raw,
                            sf.call_args,
                            0,
                            eff_site,
                        )
                        stack.append(sf^)
                        if ia_pv0:
                            last_res = EvalResult.ok(ia_pv0.value())
                        else:
                            stack.append(
                                _AstDagFrame.eval_expr(
                                    f_id,
                                    a_idx,
                                    first_e,
                                    f_scope,
                                    require_comptime=True,
                                    is_unevaluated=f_uneval,
                                )
                            )
                    handled_sub = True
                else:
                    var did = ctx._emit_diag(
                        diag,
                        "invalid-param-args",
                        eff_site,
                        (
                            "type has no free parameters;"
                            " remove extra parameter binding"
                        ),
                    )
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return EvalResult.failed(did)
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_sub_ab_gen_and_fallback[
    H: ComptimeEvalDispatch
](
    frame: _AstDagFrame,
    br: EvalResult,
    a_idx: UInt32,
    f_id: FileId,
    f_scope: ScopeId,
    f_req: Bool,
    f_uneval: Bool,
    eff_site: FileSpan,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled_sub: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if case .generator_val(gd_raw, bound_span) = br.value:
        var gd = _unwrap_import_decl(dm, diag, gd_raw, eff_site)
        if dm.arenas.decls.is_valid_id(gd):
            var ge = dm.arenas.decls.get_entry(gd).copy()
            if ge.kind == DeclKind.alias_decl:
                try:
                    _ = dm.resolve_decl_signature(diag, gd, eff_site)
                    _ = dm.materialize_decl_body(diag, gd, eff_site)
                except err:
                    var did = ctx._emit_diag(
                        diag,
                        "decl-materialization-error",
                        eff_site,
                        String(err),
                    )
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return EvalResult.failed(did)
                var ge_chk = dm.arenas.decls.get_entry(gd).copy()
                if ge_chk.is_erroneous:
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return EvalResult.failed(ge_chk.primary_diag)
                var sview = dm.files.asts[Int(a_idx)].view_call_args(
                    frame.sub_span
                )
                var g_items = List[ExprId](capacity=len(sview))
                var g_call_args = List[AstCallArg](capacity=len(sview))
                var has_g_ellipsis = False
                for si in range(len(sview)):
                    var ca_i = sview[si]
                    var ev_i = ca_i.value
                    var gu = dm.files.asts[Int(a_idx)].unwrap_parens(ev_i)
                    if gu.is_valid():
                        var gk = dm.files.asts[Int(a_idx)].get_expr(gu).kind
                        if case .ellipsis_lit() = gk:
                            has_g_ellipsis = True
                        elif case .unary_op(uop_g, inn_g) = gk:
                            if uop_g == AstUnaryOp.unpack_star:
                                ca_i.unpack_style = AstArgUnpackStyle.star
                                ev_i = inn_g
                    g_items.append(ev_i)
                    g_call_args.append(ca_i)
                if len(g_items) == 0:
                    if not _dag_start_alias_inst_from_args[H](
                        gd,
                        ge,
                        List[Bool](),
                        has_g_ellipsis,
                        List[UInt32](),
                        List[PValue](),
                        List[ParamExprId](),
                        List[Tuple[UInt32, PValue]](),
                        eff_site,
                        f_req,
                        f_uneval,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        stack,
                        last_res,
                        prior_bound_span=bound_span,
                    ):
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return last_res.copy()
                else:
                    var sf = _AstDagFrame(_AstDagFrameKind.sub_alias_collect)
                    sf.file_id = f_id
                    sf.ast_idx = a_idx
                    sf.scope = f_scope
                    sf.eff_site = eff_site
                    sf.require_comptime = f_req
                    sf.is_unevaluated = f_uneval
                    sf.decl_id = gd
                    sf.sub_span = bound_span
                    sf.saved_bool = has_g_ellipsis
                    sf.exprs = g_items.copy()
                    sf.call_args = g_call_args^
                    sf.idx = 0
                    var first_e = g_items[0]
                    var ia_pv_g0 = _try_eval_inferred_attr_sub_arg(
                        dm,
                        diag,
                        a_idx,
                        gd,
                        sf.call_args,
                        0,
                        eff_site,
                    )
                    stack.append(sf^)
                    if ia_pv_g0:
                        last_res = EvalResult.ok(ia_pv_g0.value())
                    else:
                        stack.append(
                            _AstDagFrame.eval_expr(
                                f_id,
                                a_idx,
                                first_e,
                                f_scope,
                                require_comptime=True,
                                is_unevaluated=f_uneval,
                            )
                        )
                handled_sub = True
            elif ge.kind == DeclKind.fn_decl:
                last_res = _eval_fn_decl_subscript_gen[H](
                    gd,
                    bound_span,
                    f_id,
                    a_idx,
                    frame.sub_span,
                    f_scope,
                    eff_site,
                    f_uneval,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                )
                if last_res.kind == EvalOutcomeKind.error_poisoned:
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return last_res.copy()
                handled_sub = True

    if not handled_sub:
        last_res = _dag_finish_subscript_fallback[H](
            br.value,
            f_id,
            a_idx,
            frame.expr_id,
            frame.expr_id_2,
            frame.sub_span,
            f_scope,
            eff_site,
            f_req,
            f_uneval,
            dm,
            diag,
            ctx,
            cf_ctx,
        )
        if last_res.kind == EvalOutcomeKind.error_poisoned:
            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
            return last_res.copy()

    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_sub_after_base[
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
    var a_idx = frame.ast_idx
    var f_id = frame.file_id
    var f_scope = frame.scope
    var f_req = frame.require_comptime
    var f_uneval = frame.is_unevaluated
    var eff_site = frame.eff_site
    var handled_sub = False
    var r1 = _dag_step_sub_ab_list_and_sel(
        frame,
        br,
        a_idx,
        f_id,
        f_scope,
        f_req,
        f_uneval,
        eff_site,
        int_tid,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled_sub,
        early_ret,
    )
    if early_ret or handled_sub:
        return r1^
    var r2 = _dag_step_sub_ab_plist_and_type[H](
        frame,
        br,
        a_idx,
        f_id,
        f_scope,
        f_req,
        f_uneval,
        eff_site,
        int_tid,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled_sub,
        early_ret,
    )
    if early_ret or handled_sub:
        return r2^
    return _dag_step_sub_ab_gen_and_fallback[H](
        frame,
        br,
        a_idx,
        f_id,
        f_scope,
        f_req,
        f_uneval,
        eff_site,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled_sub,
        early_ret,
    )


@inline(.never)
def _dag_step_sub_list_idx_finish[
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
    var ir = last_res.copy()
    if ir.kind == EvalOutcomeKind.error_poisoned:
        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
        return ir^
    var lidx = frame.saved_int
    var handled = False
    if case .int_val(idx_v, _) = ir.value:
        if frame.saved_bool:
            var lidx2 = Int(frame.saved_u64_2)
            if lidx < len(cf_ctx.exec.ct_lists) and lidx2 < len(
                cf_ctx.exec.ct_lists
            ):
                var ii1 = Int(idx_v)
                if ii1 < 0:
                    ii1 += len(cf_ctx.exec.ct_lists[lidx])
                var ii2 = Int(idx_v)
                if ii2 < 0:
                    ii2 += len(cf_ctx.exec.ct_lists[lidx2])
                if (
                    ii1 >= 0
                    and ii1 < len(cf_ctx.exec.ct_lists[lidx])
                    and ii2 >= 0
                    and ii2 < len(cf_ctx.exec.ct_lists[lidx2])
                ):
                    var v1 = cf_ctx.exec.ct_lists[lidx][ii1]
                    var v2 = cf_ctx.exec.ct_lists[lidx2][ii2]
                    var sel_el_t = dm.arenas.types.type_type()
                    if (
                        lidx < len(cf_ctx.exec.ct_list_elem_types)
                        and cf_ctx.exec.ct_list_elem_types[lidx].is_valid()
                    ):
                        sel_el_t = cf_ctx.exec.ct_list_elem_types[lidx]
                    elif (
                        lidx2 < len(cf_ctx.exec.ct_list_elem_types)
                        and cf_ctx.exec.ct_list_elem_types[lidx2].is_valid()
                    ):
                        sel_el_t = cf_ctx.exec.ct_list_elem_types[lidx2]
                    var sel_c_pe = ParamExprId(UInt32(frame.saved_u64))
                    var sel_el_args: List[ParamExprId] = [
                        sel_c_pe,
                        _pvalue_to_param_expr(dm.arenas.param_exprs, v1),
                        _pvalue_to_param_expr(dm.arenas.param_exprs, v2),
                    ]
                    last_res = EvalResult.ok(
                        PValue.symbolic_param_expr(
                            dm.arenas.param_exprs.fold_param_op(
                                ParamOpCode.select,
                                dm.arenas.param_exprs.push_args(
                                    ImmSpan(sel_el_args)
                                ),
                                sel_el_t,
                            )
                        )
                    )
                    handled = True
        elif lidx < len(cf_ctx.exec.ct_lists):
            var ii = Int(idx_v)
            if ii < 0:
                ii += len(cf_ctx.exec.ct_lists[lidx])
            if ii >= 0 and ii < len(cf_ctx.exec.ct_lists[lidx]):
                last_res = EvalResult.ok(cf_ctx.exec.ct_lists[lidx][ii])
                handled = True
    if not handled:
        var fb_el_t = TypeId.INVALID
        if (
            lidx < len(cf_ctx.exec.ct_list_elem_types)
            and cf_ctx.exec.ct_list_elem_types[lidx].is_valid()
        ):
            fb_el_t = cf_ctx.exec.ct_list_elem_types[lidx]
        elif frame.saved_bool:
            var lidx2_fb = Int(frame.saved_u64_2)
            if (
                lidx2_fb < len(cf_ctx.exec.ct_list_elem_types)
                and cf_ctx.exec.ct_list_elem_types[lidx2_fb].is_valid()
            ):
                fb_el_t = cf_ctx.exec.ct_list_elem_types[lidx2_fb]
        if fb_el_t.is_valid():
            last_res = EvalResult.ok(
                _record_opaque_rt_expr(
                    dm,
                    cf_ctx,
                    True,
                    fb_el_t,
                )
            )
        else:
            last_res = _dag_finish_subscript_fallback[H](
                frame.saved_val,
                frame.file_id,
                frame.ast_idx,
                frame.expr_id,
                frame.expr_id_2,
                frame.sub_span,
                frame.scope,
                frame.eff_site,
                frame.require_comptime,
                frame.is_unevaluated,
                dm,
                diag,
                ctx,
                cf_ctx,
            )
            if last_res.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return last_res.copy()

    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_sub_plist_sel_and_sym(
    frame: _AstDagFrame,
    ir: EvalResult,
    pl_tid: TypeId,
    espan: SliceSpan,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if frame.saved_bool:
        if case .symbolic_param_expr(sel_pl_pe) = frame.saved_val:
            if sel_pl_pe.is_valid() and Int(sel_pl_pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .param_op(
                    ParamOpCode.select, sel_pl_asp, sel_pl_rt
                ) = dm.arenas.param_exprs.nodes[Int(sel_pl_pe.raw)]:
                    var sel_pl_av = dm.arenas.param_exprs._snapshot_args(
                        sel_pl_asp
                    )
                    if len(sel_pl_av) == 3:
                        var t_sp_pl = SliceSpan.EMPTY
                        var e_sp_pl = SliceSpan.EMPTY
                        var t_ok_pl = False
                        var e_ok_pl = False
                        var t_ct_pl = TypeId.INVALID
                        if sel_pl_av[1].is_valid() and Int(
                            sel_pl_av[1].raw
                        ) < len(dm.arenas.param_exprs.nodes):
                            if case .value(
                                .param_list_val(pt_c, pt_s)
                            ) = dm.arenas.param_exprs.nodes[
                                Int(sel_pl_av[1].raw)
                            ]:
                                t_sp_pl = pt_s
                                t_ct_pl = pt_c
                                t_ok_pl = True
                        if sel_pl_av[2].is_valid() and Int(
                            sel_pl_av[2].raw
                        ) < len(dm.arenas.param_exprs.nodes):
                            if case .value(
                                .param_list_val(_, pe_s)
                            ) = dm.arenas.param_exprs.nodes[
                                Int(sel_pl_av[2].raw)
                            ]:
                                e_sp_pl = pe_s
                                e_ok_pl = True
                        if t_ok_pl and e_ok_pl:
                            var el_t_spl = TypeId.INVALID
                            var cont_t_spl = (
                                sel_pl_rt if sel_pl_rt.is_valid() else (
                                    pl_tid if pl_tid.is_valid() else t_ct_pl
                                )
                            )
                            if cont_t_spl.is_valid() and Int(
                                cont_t_spl.raw
                            ) < Int(dm.arenas.types.count()):
                                var c_spl = dm.arenas.types.resolve_canonical(
                                    cont_t_spl
                                )
                                if c_spl.is_valid() and Int(c_spl.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .struct_type(
                                        _, spl_psp
                                    ) = dm.arenas.types.get(c_spl).kind:
                                        var spl_pv = (
                                            dm.arenas.types.param_slice_view(
                                                spl_psp
                                            )
                                        )
                                        if len(spl_pv) >= 1:
                                            var lp0_spl = spl_pv[0]
                                            if lp0_spl.is_valid() and Int(
                                                lp0_spl.raw
                                            ) < len(
                                                dm.arenas.param_exprs.nodes
                                            ):
                                                match dm.arenas.param_exprs.nodes[
                                                    Int(lp0_spl.raw)
                                                ]:
                                                    case .value(
                                                        .type_val(et_spl)
                                                    ) | .type_param(et_spl, _):
                                                        el_t_spl = et_spl
                                                    case _:
                                                        pass
                            if case .int_val(idx_spl, _) = ir.value:
                                var te_spl = (
                                    dm.arenas.param_exprs._snapshot_args(
                                        t_sp_pl
                                    )
                                )
                                var ee_spl = (
                                    dm.arenas.param_exprs._snapshot_args(
                                        e_sp_pl
                                    )
                                )
                                var ii1_s = Int(idx_spl)
                                if ii1_s < 0:
                                    ii1_s += len(te_spl)
                                var ii2_s = Int(idx_spl)
                                if ii2_s < 0:
                                    ii2_s += len(ee_spl)
                                if (
                                    ii1_s >= 0
                                    and ii1_s < len(te_spl)
                                    and ii2_s >= 0
                                    and ii2_s < len(ee_spl)
                                ):
                                    if not el_t_spl.is_valid():
                                        el_t_spl = dm.arenas.types.type_type()
                                    var sel_a_pl: List[ParamExprId] = [
                                        sel_pl_av[0],
                                        te_spl[ii1_s],
                                        ee_spl[ii2_s],
                                    ]
                                    last_res = EvalResult.ok(
                                        PValue.symbolic_param_expr(
                                            dm.arenas.param_exprs.fold_param_op(
                                                ParamOpCode.select,
                                                dm.arenas.param_exprs.push_args(
                                                    ImmSpan(sel_a_pl)
                                                ),
                                                el_t_spl,
                                            )
                                        )
                                    )
                                    handled = True
                            elif el_t_spl.is_valid():
                                last_res = EvalResult.ok(
                                    _record_opaque_rt_expr(
                                        dm, cf_ctx, True, el_t_spl
                                    )
                                )
                                handled = True
    if not handled:
        if case .symbolic_param_expr(sym_list_eid) = frame.saved_val:
            var idx_eid = _pvalue_to_param_expr(dm.arenas.param_exprs, ir.value)
            last_res = eval_param_list_get(
                sym_list_eid,
                idx_eid,
                pl_tid,
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cf_ctx.memo.inliner,
                diag,
                frame.eff_site,
            )
            if last_res.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return last_res.copy()
            handled = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_sub_plist_int_idx(
    frame: _AstDagFrame,
    ir: EvalResult,
    pl_tid: TypeId,
    espan: SliceSpan,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled: Bool,
    mut early_ret: Bool,
) -> EvalResult:
    early_ret = True
    if case .int_val(idx_v, _) = ir.value:
        var elems = dm.arenas.param_exprs._snapshot_args(espan)
        var has_sym_pack_d = False
        var single_pack_d = ParamExprId.INVALID
        var check_lim_d = Int(idx_v) + 1 if (
            idx_v >= 0 and Int(idx_v) + 1 < len(elems)
        ) else len(elems)
        for edi in range(check_lim_d):
            var ep_d = elems[edi]
            if ep_d.is_valid() and Int(ep_d.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var is_pk_d = False
                var unw_pk_d = ep_d
                match dm.arenas.param_exprs.nodes[Int(ep_d.raw)]:
                    case .unpacked(u_in_d):
                        is_pk_d = True
                        unw_pk_d = u_in_d
                    case .param_decl_ref(pd_d, pt_d):
                        var pt_dc = dm.arenas.types.resolve_canonical(
                            pt_d
                        ) if pt_d.is_valid() else TypeId.INVALID
                        if (
                            (
                                not pt_dc.is_valid()
                                or pt_dc == dm.arenas.types.type_type()
                            )
                            and dm.arenas.decls.is_valid_id(pd_d)
                            and dm.arenas.decls.has_signature(pd_d)
                        ):
                            pt_dc = dm.arenas.types.resolve_canonical(
                                dm.arenas.decls.get_signature(pd_d).type_id
                            )
                        if pt_dc.is_valid() and Int(pt_dc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .param_list_type(_) = (
                                dm.arenas.types.get(pt_dc).kind
                            ):
                                is_pk_d = True
                        if not is_pk_d and dm.arenas.decls.is_valid_id(pd_d):
                            var pd_du = _unwrap_import_decl(
                                dm, diag, pd_d, frame.eff_site
                            )
                            if pd_du in dm.variadic_param_decls:
                                is_pk_d = True
                            elif dm.arenas.decls.is_valid_id(pd_du):
                                var d_par = _unwrap_import_decl(
                                    dm,
                                    diag,
                                    dm.arenas.decls.get_entry(
                                        pd_du
                                    ).parent_decl,
                                    frame.eff_site,
                                )
                                if dm.arenas.decls.is_valid_id(
                                    d_par
                                ) and dm.arenas.decls.has_signature(d_par):
                                    var dp_pds = dm.arenas.decls.decl_ids_view(
                                        dm.arenas.decls.get_signature(
                                            d_par
                                        ).param_decls
                                    )
                                    var dp_sp = dm.arenas.decls.get_param_specs(
                                        d_par
                                    )
                                    if not dp_sp.is_empty():
                                        var dp_sv = (
                                            dm.arenas.types.fn_param_slice_view(
                                                dp_sp
                                            )
                                        )
                                        for dpi in range(
                                            min(
                                                len(dp_pds),
                                                len(dp_sv),
                                            )
                                        ):
                                            if dp_pds[dpi] == pd_du:
                                                var dpk = dp_sv[dpi].passing
                                                if (
                                                    dpk
                                                    == PassingKind.variadic_types
                                                    or dpk
                                                    == PassingKind.variadic_vals
                                                ):
                                                    is_pk_d = True
                                                break
                    case .param_index_ref(_, _, pt_d):
                        var pt_dc2 = dm.arenas.types.resolve_canonical(
                            pt_d
                        ) if pt_d.is_valid() else TypeId.INVALID
                        if pt_dc2.is_valid() and Int(pt_dc2.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .param_list_type(_) = (
                                dm.arenas.types.get(pt_dc2).kind
                            ):
                                is_pk_d = True
                    case _:
                        pass
                if is_pk_d:
                    has_sym_pack_d = True
                    if len(elems) == 1:
                        single_pack_d = unw_pk_d
                    break
        if has_sym_pack_d:
            var idx_pe_d = dm.arenas.param_exprs.make_int(
                idx_v,
                dm.arenas.types.intern(TypeKind.mlir_index_type()),
            )
            var base_pk_d = single_pack_d if single_pack_d.is_valid() else _pvalue_to_param_expr(
                dm.arenas.param_exprs, frame.saved_val
            )
            var elem_rt_d = pl_tid
            if (
                (
                    not elem_rt_d.is_valid()
                    or elem_rt_d == dm.arenas.types.type_type()
                )
                and base_pk_d.is_valid()
                and Int(base_pk_d.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .param_decl_ref(bpd_d, bpt_d) = (
                    dm.arenas.param_exprs.nodes[Int(base_pk_d.raw)]
                ):
                    var bpt_dc = dm.arenas.types.resolve_canonical(
                        bpt_d
                    ) if bpt_d.is_valid() else TypeId.INVALID
                    if (
                        (
                            not bpt_dc.is_valid()
                            or bpt_dc == dm.arenas.types.type_type()
                        )
                        and dm.arenas.decls.is_valid_id(bpd_d)
                        and dm.arenas.decls.has_signature(bpd_d)
                    ):
                        bpt_dc = dm.arenas.types.resolve_canonical(
                            dm.arenas.decls.get_signature(bpd_d).type_id
                        )
                    if bpt_dc.is_valid() and Int(bpt_dc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .param_list_type(el_dt) = (
                            dm.arenas.types.get(bpt_dc).kind
                        ):
                            elem_rt_d = el_dt
                        elif bpt_dc != dm.arenas.types.type_type():
                            elem_rt_d = bpt_dc
            last_res = EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_list_get(
                            base_pk_d, idx_pe_d, elem_rt_d
                        )
                    )
                )
            )
            handled = True
        else:
            if idx_v < 0 or idx_v >= Int64(len(elems)):
                var did = ctx._emit_diag(
                    diag,
                    "param-list-oob",
                    frame.eff_site,
                    "parameter list index "
                    + String(idx_v)
                    + " out of bounds for length "
                    + String(len(elems)),
                )
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return EvalResult.failed(did)
            last_res = eval_param_expr_with_inliner(
                elems[Int(idx_v)],
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cf_ctx.memo.inliner,
                diag,
                frame.eff_site,
                emit_div_zero_error=frame.require_comptime,
            )
            if last_res.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return last_res.copy()
            handled = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_sub_plist_idx_finish[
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
    var ir = last_res.copy()
    if ir.kind == EvalOutcomeKind.error_poisoned:
        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
        return ir^
    var pl_tid = frame.type_id
    var espan = frame.sub_span
    var orig_sub_span = SliceSpan(
        UInt32(frame.saved_u64), UInt32(frame.saved_u64_2)
    )
    var handled = False
    var r1 = _dag_step_sub_plist_sel_and_sym(
        frame,
        ir,
        pl_tid,
        espan,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled,
        early_ret,
    )
    if early_ret:
        return r1^
    if not handled:
        var r2 = _dag_step_sub_plist_int_idx(
            frame,
            ir,
            pl_tid,
            espan,
            last_res,
            stack,
            dm,
            diag,
            ctx,
            cf_ctx,
            handled,
            early_ret,
        )
        if early_ret:
            return r2^
    early_ret = True
    if not handled:
        if (
            frame.is_unevaluated
            and not frame.require_comptime
            and pl_tid.is_valid()
        ):
            var cpl = dm.arenas.types.resolve_canonical(pl_tid)
            if cpl.is_valid() and Int(cpl.raw) < Int(dm.arenas.types.count()):
                if case .tuple_type(_) = dm.arenas.types.get(cpl).kind:
                    last_res = EvalResult.ok(
                        _record_opaque_rt_expr(
                            dm,
                            cf_ctx,
                            True,
                            TypeId.INVALID,
                            is_confirmed_rt=True,
                        )
                    )
                    handled = True
    if not handled:
        last_res = _dag_finish_subscript_fallback[H](
            frame.saved_val,
            frame.file_id,
            frame.ast_idx,
            frame.expr_id,
            frame.expr_id_2,
            orig_sub_span,
            frame.scope,
            frame.eff_site,
            frame.require_comptime,
            frame.is_unevaluated,
            dm,
            diag,
            ctx,
            cf_ctx,
        )
        if last_res.kind == EvalOutcomeKind.error_poisoned:
            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
            return last_res.copy()

    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_sub_collect[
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
        case .sub_struct_collect:
            var sr = last_res.copy()
            if sr.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return sr^
            var si = frame.idx
            var eff_sr_val = sr.value
            if frame.call_args[si].unpack_style == AstArgUnpackStyle.star:
                if case .some(pl_unw) = _unwrap_param_list_pvalue(
                    sr.value, dm, cf_ctx
                ):
                    if case .param_list_val(_, _) = pl_unw[0]:
                        eff_sr_val = pl_unw[0]
                    elif case .symbolic_param_expr(spe_u) = pl_unw[0]:
                        var is_already_unp = False
                        if spe_u.is_valid() and Int(spe_u.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .unpacked(_) = (
                                dm.arenas.param_exprs.nodes[Int(spe_u.raw)]
                            ):
                                is_already_unp = True
                        eff_sr_val = pl_unw[
                            0
                        ] if is_already_unp else PValue.symbolic_param_expr(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.unpacked(spe_u)
                            )
                        )
                elif case .type_val(tv_st) = sr.value:
                    var tv_stc = dm.arenas.types.resolve_canonical(tv_st)
                    if tv_stc.is_valid() and Int(tv_stc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .param_decl_type(pd_st) = (
                            dm.arenas.types.get(tv_stc).kind
                        ):
                            var pd_stu = _unwrap_import_decl(
                                dm, diag, pd_st, frame.eff_site
                            )
                            if pd_stu in dm.variadic_param_decls:
                                var pd_st_t = dm.arenas.decls.get_signature(
                                    pd_stu
                                ).type_id if dm.arenas.decls.has_signature(
                                    pd_stu
                                ) else dm.arenas.types.type_type()
                                var pd_ref_pe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.param_decl_ref(
                                        pd_stu, pd_st_t
                                    )
                                )
                                eff_sr_val = PValue.symbolic_param_expr(
                                    dm.arenas.param_exprs.intern(
                                        ParamExprNode.unpacked(pd_ref_pe)
                                    )
                                )
                var is_pl_or_unp = False
                if case .param_list_val(_, _) = eff_sr_val:
                    is_pl_or_unp = True
                elif case .symbolic_param_expr(spe_chk) = eff_sr_val:
                    if spe_chk.is_valid() and Int(spe_chk.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .unpacked(_) = (
                            dm.arenas.param_exprs.nodes[Int(spe_chk.raw)]
                        ):
                            is_pl_or_unp = True
                if not is_pl_or_unp:
                    var unp_pe_fb = _pvalue_to_param_expr(
                        dm.arenas.param_exprs, eff_sr_val
                    )
                    eff_sr_val = PValue.symbolic_param_expr(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.unpacked(unp_pe_fb)
                        )
                    )
            frame.kw_vals.append((frame.call_args[si].keyword_sym, eff_sr_val))
            frame.pes.append(
                _pvalue_to_param_expr(dm.arenas.param_exprs, eff_sr_val)
            )
            var next_si = si + 1
            if next_si < len(frame.call_args):
                var next_e = frame.call_args[next_si].value
                var f_id = frame.file_id
                var a_idx = frame.ast_idx
                var f_scope = frame.scope
                var f_uneval = frame.is_unevaluated
                var ia_pvn = _try_eval_inferred_attr_sub_arg(
                    dm,
                    diag,
                    a_idx,
                    frame.decl_id,
                    frame.call_args,
                    next_si,
                    frame.eff_site,
                )
                frame.idx = next_si
                stack.append(frame^)
                if ia_pvn:
                    last_res = EvalResult.ok(ia_pvn.value())
                else:
                    stack.append(
                        _AstDagFrame.eval_expr(
                            f_id,
                            a_idx,
                            next_e,
                            f_scope,
                            require_comptime=True,
                            is_unevaluated=f_uneval,
                        )
                    )
            else:
                var parent_is_attr_base = (
                    len(stack) > 0
                    and stack[len(stack) - 1].kind
                    == _AstDagFrameKind.attr_after_base
                )
                last_res = _dag_finish_struct_subscript[H](
                    frame.decl_id,
                    frame.type_id,
                    frame.sub_span,
                    frame.saved_bool,
                    frame.call_args,
                    frame.bools,
                    frame.saved_bool_2,
                    frame.snap_spec_len != 0,
                    frame.pes.copy(),
                    frame.kw_vals,
                    frame.eff_site,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    allow_partial_for_attr=parent_is_attr_base,
                )
                if last_res.kind == EvalOutcomeKind.error_poisoned:
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return last_res.copy()

        case .sub_alias_collect:
            var sr = last_res.copy()
            if sr.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return sr^
            var si = frame.idx
            var ca_s = frame.call_args[si]
            var is_star_s = ca_s.unpack_style == AstArgUnpackStyle.star
            var pl_unw_opt: Optional[PValue] = None
            if is_star_s:
                if case .some(pl_u) = _unwrap_param_list_pvalue(
                    sr.value, dm, cf_ctx
                ):
                    pl_unw_opt = pl_u[0]
            append_unpacked_alias_sub_arg(
                sr.value,
                pl_unw_opt,
                ca_s.keyword_sym,
                frame.exprs[si],
                frame.ast_idx,
                is_star_s,
                frame.vals,
                frame.pes,
                frame.kw_vals,
                frame.kws,
                frame.bools,
                dm,
                diag,
                ctx,
                cf_ctx,
                frame.eff_site,
            )
            var next_si = si + 1
            if next_si < len(frame.exprs):
                var next_e = frame.exprs[next_si]
                var f_id = frame.file_id
                var a_idx = frame.ast_idx
                var f_scope = frame.scope
                var f_uneval = frame.is_unevaluated
                var ia_pv_gn = _try_eval_inferred_attr_sub_arg(
                    dm,
                    diag,
                    a_idx,
                    frame.decl_id,
                    frame.call_args,
                    next_si,
                    frame.eff_site,
                )
                frame.idx = next_si
                stack.append(frame^)
                if ia_pv_gn:
                    last_res = EvalResult.ok(ia_pv_gn.value())
                else:
                    stack.append(
                        _AstDagFrame.eval_expr(
                            f_id,
                            a_idx,
                            next_e,
                            f_scope,
                            require_comptime=True,
                            is_unevaluated=f_uneval,
                        )
                    )
            else:
                var gd = frame.decl_id
                var ge = dm.arenas.decls.get_entry(gd).copy()
                if not _dag_start_alias_inst_from_args[H](
                    gd,
                    ge,
                    frame.bools,
                    frame.saved_bool,
                    frame.kws,
                    frame.vals,
                    frame.pes,
                    frame.kw_vals,
                    frame.eff_site,
                    frame.require_comptime,
                    frame.is_unevaluated,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    stack,
                    last_res,
                    prior_bound_span=frame.sub_span,
                ):
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return last_res.copy()

        case _:
            pass
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_sub[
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
    var k = frame.kind
    match k:
        case .sub_after_base:
            return _dag_step_sub_after_base[H](
                frame^,
                int_tid,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                early_ret,
            )
        case .sub_list_idx_finish:
            return _dag_step_sub_list_idx_finish[H](
                frame^, last_res, stack, dm, diag, ctx, cf_ctx, early_ret
            )
        case .sub_plist_idx_finish:
            return _dag_step_sub_plist_idx_finish[H](
                frame^, last_res, stack, dm, diag, ctx, cf_ctx, early_ret
            )
        case _:
            return _dag_step_sub_collect[H](
                frame^, last_res, stack, dm, diag, ctx, cf_ctx, early_ret
            )
