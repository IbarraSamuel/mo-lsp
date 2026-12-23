"""Phase 4 mojo_source alias/member-alias/projection DAG resolution."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
)
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileSpan,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.transform import (
    DAG_KIND_ORIGIN,
    DAG_KIND_PE,
    DAG_KIND_TRAIT_REF,
    DAG_KIND_TYPE,
    DagWorkItem,
    DeclMapSubstHook,
    IndexToDeclHook,
    dag_push_origin_children,
    dag_push_pe_children,
    dag_push_trait_ref_children,
    dag_push_type_children,
    dag_visit_key,
    pe_contains_error,
    run_ir_transform,
    run_ir_transform_pe,
    run_ir_transform_type,
)
from mo_check.ir.origins import OriginMutability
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
    parse_kgen_dtype_constant_code,
)
from mo_check.loader.bridge_origins import extract_origin_from_pvalue
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstUnaryOp,
)
from .comptime_where_guard import is_std_bool_struct_type_wg
from .assumptions import (
    EvalBudget,
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    WhereAssumptionSet,
    _unwrap_builtin_dtype_scalar,
    _unwrap_builtin_int_scalar,
)
from .target_env import DefinesTable
from .dag_walk import (
    DmDagResolveHook,
    resolve_mojo_source_dag_iter,
)
from .stage1_fold import (
    ApplyInlinerMemo,
    IndexParameterReplacer,
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)
from .comptime_core import (
    ComptimeCFContext,
    ComptimeEvalDispatch,
    _extract_ast_string,
    _extract_leading_outer_struct_gen_info,
    _get_host_target_descriptor,
    _strip_quotes,
)
from .variadics import eval_reflect_query


def _eval_mojo_source_struct_extract_alias[
    H: ComptimeEvalDispatch
](
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    base_pe: ParamExprId,
    msym: UInt32,
    pe: ParamExprId,
    depth: Int,
) -> ParamExprId:
    """Evaluates a `mojo_source` parameterized struct-scoped comptime alias
    reference (`struct_extract_named(type_val(Cfg[3]), "N", ...)`) by binding
    the struct's parameter slots from `Cfg[3]` in a speculative `EvalContext`.
    """
    if (
        depth > 16
        or not base_pe.is_valid()
        or Int(base_pe.raw) >= len(dm.arenas.param_exprs.nodes)
        or msym == 0
    ):
        return pe
    var btid_raw: TypeId
    match dm.arenas.param_exprs.nodes[Int(base_pe.raw)]:
        case .value(.type_val(tv)) | .value(.singleton_val(tv)) | .type_param(
            tv, _
        ):
            btid_raw = tv
        case _:
            return pe
    if not btid_raw.is_valid():
        return pe
    var ct = dm.arenas.types.resolve_canonical(btid_raw)
    var ct_hops = 0
    while (
        ct_hops < 4
        and ct.is_valid()
        and Int(ct.raw) < Int(dm.arenas.types.count())
    ):
        ct_hops += 1
        var ctk_sa = dm.arenas.types.get(ct).kind
        if case .meta_type(mi_sa) = ctk_sa:
            ct = dm.arenas.types.resolve_canonical(mi_sa)
        elif case .generator_type(_, gb_sa, _) = ctk_sa:
            ct = dm.arenas.types.resolve_canonical(gb_sa)
        else:
            break
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return pe
    var sd_raw: DeclId
    var st_pspan: SliceSpan
    if case .struct_type(sd_v, ps_v) = dm.arenas.types.get(ct).kind:
        sd_raw = sd_v
        st_pspan = ps_v
    else:
        return pe
    var sd = sd_raw
    for _ in range(8):
        if (
            dm.arenas.decls.is_valid_id(sd)
            and dm.arenas.decls.get_entry(sd).kind == DeclKind.import_decl
        ):
            if case .some(ntd) = dm.import_resolved_target.get(sd):
                sd = ntd
                continue
        break
    if not dm.arenas.decls.is_valid_id(sd):
        return pe
    var sd_ent = dm.arenas.decls.get_entry(sd).copy()
    if sd_ent.is_erroneous:
        return pe
    if not dm.arenas.decls.has_signature(sd) and not dm.active_decls.contains(
        sd
    ):
        try:
            _ = dm.resolve_decl_signature(diag, sd, sd_ent.span)
        except:
            pass
    if not dm.arenas.decls.has_signature(sd):
        return pe
    var ssig = dm.arenas.decls.get_signature(sd).copy()
    # Direct struct-parameter extraction (`SIMD[D, W].dtype -> D`,
    # `sa_family_t.dtype -> DType.uint16`, `IndexList[W].size -> W`).
    if not ssig.param_decls.is_empty() and not st_pspan.is_empty():
        var sp_pdv = dm.arenas.decls.decl_ids_view(ssig.param_decls)
        var sp_pv = dm.arenas.types.param_slice_view(st_pspan)
        var sp_pds = List[DeclId](capacity=len(sp_pdv))
        for spi in range(len(sp_pdv)):
            sp_pds.append(sp_pdv[spi])
        var sp_args = List[ParamExprId](capacity=len(sp_pv))
        for spi in range(len(sp_pv)):
            sp_args.append(sp_pv[spi])
        var sp_n = min(len(sp_pds), len(sp_args))
        for spi in range(sp_n):
            if (
                dm.arenas.decls.is_valid_id(sp_pds[spi])
                and dm.arenas.decls.get_entry(sp_pds[spi]).name_sym == msym
            ):
                var sp_val = sp_args[spi]
                if sp_val.is_valid() and Int(sp_val.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    var is_ell_sp = False
                    if case .value(.ellipsis_val()) = (
                        dm.arenas.param_exprs.nodes[Int(sp_val.raw)]
                    ):
                        is_ell_sp = True
                    if not is_ell_sp:
                        return resolve_mojo_source_alias_refs_in_pe_impl[H](
                            dm, diag, sp_val, depth + 1
                        )
    if not ssig.members_scope.is_valid():
        return pe
    var mhits = dm.arenas.scopes.lookup_local(ssig.members_scope, msym)
    var md: DeclId
    if len(mhits) > 0:
        md = mhits[0]
    else:
        md = lookup_trait_default_alias_for_struct(
            dm, diag, sd, msym, sd_ent.span
        )
    if not md.is_valid():
        return pe
    for _ in range(8):
        if (
            dm.arenas.decls.is_valid_id(md)
            and dm.arenas.decls.get_entry(md).kind == DeclKind.import_decl
        ):
            if case .some(mtd) = dm.import_resolved_target.get(md):
                md = mtd
                continue
        break
    if not dm.arenas.decls.is_valid_id(md):
        return pe
    var a_ent = dm.arenas.decls.get_entry(md).copy()
    if a_ent.kind != DeclKind.alias_decl or a_ent.is_erroneous:
        return pe
    # Precompiled `.mojoc` non-generic struct member alias expansion
    # (e.g. `FPUtils[dtype].integral_type -> _integral_type_of[dtype]()`).
    if a_ent.source_kind != DeclOriginSource.mojo_source:
        if not dm.arenas.decls.has_signature(
            md
        ) and not dm.active_decls.contains(md):
            try:
                _ = dm.resolve_decl_signature(diag, md, a_ent.span)
            except:
                pass
        if (
            dm.arenas.decls.has_signature(md)
            and dm.arenas.decls.get_signature(md).param_decls.is_empty()
        ):
            if not dm.arenas.decls.has_body(
                md
            ) and not dm.active_decls.contains(md):
                try:
                    _ = dm.materialize_decl_body(diag, md, a_ent.span)
                except:
                    pass
            if dm.arenas.decls.has_body(md):
                var mb = dm.arenas.decls.get_body(md).copy()
                var bpe_m = ParamExprId.INVALID
                if case .some(mcv) = mb.comptime_value:
                    bpe_m = _pvalue_to_param_expr(dm.arenas.param_exprs, mcv)
                if bpe_m.is_valid() and not st_pspan.is_empty():
                    var sp_pdv_m = dm.arenas.decls.decl_ids_view(
                        ssig.param_decls
                    )
                    var sp_pv_m = dm.arenas.types.param_slice_view(st_pspan)
                    var sp_args_m = List[ParamExprId](capacity=len(sp_pv_m))
                    var sp_dmap_m = Dict[DeclId, ParamExprId]()
                    var any_unb_m = False
                    for spi_m in range(len(sp_pv_m)):
                        var arg_m = sp_pv_m[spi_m]
                        sp_args_m.append(arg_m)
                        if not arg_m.is_valid():
                            any_unb_m = True
                        elif (
                            spi_m < len(sp_pdv_m) and sp_pdv_m[spi_m].is_valid()
                        ):
                            sp_dmap_m[sp_pdv_m[spi_m]] = arg_m
                    if len(sp_dmap_m) > 0:
                        bpe_m = _subst_decl_refs_in_pe_eval(
                            bpe_m, sp_dmap_m, dm
                        )
                    var repl_m = IndexParameterReplacer.partial(
                        ImmSpan(sp_args_m)
                    ) if any_unb_m else IndexParameterReplacer.full(
                        ImmSpan(sp_args_m)
                    )
                    var sub_m = repl_m.replace_expr(
                        bpe_m,
                        dm.arenas.param_exprs,
                        dm.arenas.types,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        diag,
                        a_ent.span,
                    )
                    if sub_m.is_valid() and sub_m != pe:
                        return resolve_mojo_source_alias_refs_in_pe_impl[H](
                            dm, diag, sub_m, depth + 1
                        )
        return pe
    if sd_ent.source_kind != DeclOriginSource.mojo_source:
        return pe
    if case .some(aref) = dm.decl_ast_ref.find(md):
        var afid = aref[0]
        var asid = aref[1]
        if not dm.files.has_file(afid):
            return pe
        var aai = dm.files.entries[Int(afid.raw)].ast_idx
        if aai == 0xFFFF_FFFF or Int(aai) >= len(dm.files.asts):
            return pe
        if case .comptime_decl(cd_i) = (
            dm.files.asts[Int(aai)].get_stmt(asid).kind
        ):
            var cd = dm.files.asts[Int(aai)].get_comptime_decl(cd_i)
            if not cd.init_expr.is_valid():
                return pe
            if not cd.params.is_empty():
                if not dm.arenas.decls.has_signature(
                    md
                ) and not dm.active_decls.contains(md):
                    try:
                        _ = dm.resolve_decl_signature(diag, md, a_ent.span)
                    except:
                        pass
                if not dm.arenas.decls.has_signature(md):
                    return pe
                var msig_g = dm.arenas.decls.get_signature(md).copy()
                if not msig_g.type_id.is_valid():
                    return pe
                var pdecls_gv = dm.arenas.decls.decl_ids_view(ssig.param_decls)
                var pdecls_g = List[DeclId](capacity=len(pdecls_gv))
                for pi in range(len(pdecls_gv)):
                    pdecls_g.append(pdecls_gv[pi])
                var pv_gs = dm.arenas.types.param_slice_view(st_pspan)
                var pv_g = List[ParamExprId](capacity=len(pv_gs))
                for pi in range(len(pv_gs)):
                    pv_g.append(pv_gs[pi])
                if find_unbound_outer_param_in_member_alias(
                    sd,
                    ImmSpan(pv_g),
                    md,
                    ParamExprId.INVALID,
                    True,
                    dm,
                    diag,
                    a_ent.span,
                ):
                    return pe
                var norm_pv_g = List[ParamExprId](capacity=len(pdecls_g))
                var bound_d_g = Dict[DeclId, ParamExprId]()
                var any_unbound_g = False
                for pi in range(len(pdecls_g)):
                    if pi < len(pv_g) and pv_g[pi].is_valid():
                        var npv_g = (
                            normalize_mojo_source_default_string_pe_impl[H](
                                dm, diag, sd, pv_g[pi], depth + 1
                            )
                        )
                        npv_g = resolve_mojo_source_alias_refs_in_pe_impl[H](
                            dm, diag, npv_g, depth + 1
                        )
                        norm_pv_g.append(npv_g)
                        bound_d_g[pdecls_g[pi]] = npv_g
                    else:
                        norm_pv_g.append(ParamExprId.INVALID)
                        any_unbound_g = True
                var repl_g = IndexParameterReplacer.partial(
                    ImmSpan(norm_pv_g)
                ) if any_unbound_g else IndexParameterReplacer.full(
                    ImmSpan(norm_pv_g)
                )
                var sub_gtid = repl_g.replace_type(
                    msig_g.type_id,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    diag,
                    a_ent.span,
                )
                if len(bound_d_g) > 0 and sub_gtid.is_valid():
                    sub_gtid = _subst_decl_refs_in_type_eval(
                        sub_gtid, bound_d_g, dm
                    )
                if sub_gtid.is_valid():
                    return dm.arenas.param_exprs.make_type(sub_gtid)
                return pe
            var pdecls_v = dm.arenas.decls.decl_ids_view(ssig.param_decls)
            var pdecls = List[DeclId](capacity=len(pdecls_v))
            for pi in range(len(pdecls_v)):
                pdecls.append(pdecls_v[pi])
            var pv_s = dm.arenas.types.param_slice_view(st_pspan)
            var pv = List[ParamExprId](capacity=len(pv_s))
            for pi in range(len(pv_s)):
                pv.append(pv_s[pi])
            var norm_pv = List[ParamExprId](capacity=len(pv))
            var any_pv_ch = False
            for pi in range(len(pv)):
                var npv = normalize_mojo_source_default_string_pe_impl[H](
                    dm, diag, sd, pv[pi], depth + 1
                )
                npv = resolve_mojo_source_alias_refs_in_pe_impl[H](
                    dm, diag, npv, depth + 1
                )
                if npv != pv[pi]:
                    any_pv_ch = True
                norm_pv.append(npv)
            var eff_ct = ct
            if any_pv_ch:
                eff_ct = dm.arenas.types.intern(
                    TypeKind.struct_type(
                        sd, dm.arenas.types.intern_param_slice(ImmSpan(norm_pv))
                    )
                )
            var tmp_ctx = EvalContext(
                EvalBudget.default_checker(),
                WhereAssumptionSet.empty(),
            )
            var tmp_cf = ComptimeCFContext(
                DefinesTable(), _get_host_target_descriptor()
            )
            var sp_tok = tmp_ctx.begin_speculative_diags()
            var af = tmp_ctx.push_frame()
            tmp_ctx.bind_local(
                StringInterner.SYM_SELF_TYPE, PValue.type_val(eff_ct)
            )
            var nb = min(len(pdecls), len(norm_pv))
            var bound_d_map = Dict[DeclId, ParamExprId]()
            if ssig.members_scope.is_valid():
                var self_hits_sa = dm.arenas.scopes.lookup_local(
                    ssig.members_scope, StringInterner.SYM_SELF_TYPE
                )
                var self_pe_sa = dm.arenas.param_exprs.make_type(eff_ct)
                for shi_sa in range(len(self_hits_sa)):
                    bound_d_map[self_hits_sa[shi_sa]] = self_pe_sa
            var bound_slot_pes = List[ParamExprId](capacity=len(pdecls))
            for pi in range(nb):
                var var_slot_opt = eval_struct_param_slot_for_comptime(
                    sd,
                    pi,
                    norm_pv,
                    dm,
                    diag,
                    tmp_ctx,
                    tmp_cf,
                    a_ent.span,
                )
                var bval: PValue
                if var_slot_opt:
                    bval = var_slot_opt.value()
                else:
                    var pev = eval_param_expr_with_inliner(
                        norm_pv[pi],
                        tmp_ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        tmp_cf.memo.inliner,
                        diag,
                        a_ent.span,
                        emit_div_zero_error=False,
                    )
                    bval = (
                        pev.value if pev.kind
                        != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                            norm_pv[pi]
                        )
                    )
                if case .symbolic_param_expr(b_spe) = bval:
                    if (
                        b_spe.is_valid()
                        and Int(b_spe.raw) < len(dm.arenas.param_exprs.nodes)
                        and dm.arenas.decls.has_signature(pdecls[pi])
                    ):
                        var p_tk = dm.arenas.decls.get_signature(
                            pdecls[pi]
                        ).type_id
                        var p_tk_c = dm.arenas.types.get(p_tk).kind if (
                            p_tk.is_valid()
                            and Int(p_tk.raw) < Int(dm.arenas.types.count())
                        ) else TypeKind.never_type()
                        var is_type_kinded_p = False
                        match p_tk_c:
                            case (
                                .type_type()
                                | .trait_type(_)
                                | .trait_intersection(_)
                                | .meta_type(_)
                            ):
                                is_type_kinded_p = True
                            case _:
                                pass
                        if is_type_kinded_p:
                            match dm.arenas.param_exprs.nodes[Int(b_spe.raw)]:
                                case .param_decl_ref(arg_pd, _):
                                    bval = PValue.type_val(
                                        dm.arenas.types.intern(
                                            TypeKind.param_decl_type(arg_pd)
                                        )
                                    )
                                case .param_index_ref(arg_dep, arg_idx, _):
                                    bval = PValue.type_val(
                                        dm.arenas.types.intern(
                                            TypeKind.param_index_type(
                                                arg_dep, arg_idx
                                            )
                                        )
                                    )
                                case _:
                                    pass
                tmp_ctx.bind_decl(pdecls[pi], bval)
                var bpe = _pvalue_to_param_expr(dm.arenas.param_exprs, bval)
                bound_d_map[pdecls[pi]] = bpe
                bound_slot_pes.append(bpe)
                var psym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
                if psym != 0:
                    tmp_ctx.bind_local(psym, bval)
            if nb < len(pdecls):
                var s_pspecs_span = dm.arenas.decls.get_param_specs(sd)
                var n_s_pspecs = Int(s_pspecs_span.count)
                for pi in range(nb, len(pdecls)):
                    if pi < n_s_pspecs:
                        var sp_i = dm.arenas.types.fn_param_slice_view(
                            s_pspecs_span
                        )[pi]
                        if not sp_i.has_default:
                            continue
                        var dval_opt: Optional[PValue] = None
                        if sp_i.default_expr.is_valid():
                            var d_pe = (
                                normalize_mojo_source_default_string_pe_impl[H](
                                    dm, diag, sd, sp_i.default_expr, depth + 1
                                )
                            )
                            if len(bound_d_map) > 0:
                                d_pe = _subst_decl_refs_in_pe_eval(
                                    d_pe, bound_d_map, dm
                                )
                            d_pe = resolve_mojo_source_alias_refs_in_pe_impl[H](
                                dm, diag, d_pe, depth + 1
                            )
                            var dpv = eval_param_expr_with_inliner(
                                d_pe,
                                tmp_ctx,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                tmp_cf.memo.inliner,
                                diag,
                                a_ent.span,
                                emit_div_zero_error=False,
                            )
                            dval_opt = (
                                dpv.value if dpv.kind
                                != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                                    d_pe
                                )
                            )
                        elif case .some(sd_ref) = dm.decl_ast_ref.find(sd):
                            if dm.files.has_file(sd_ref[0]):
                                var sd_ai = dm.files.entries[
                                    Int(sd_ref[0].raw)
                                ].ast_idx
                                if sd_ai != 0xFFFF_FFFF and Int(sd_ai) < len(
                                    dm.files.asts
                                ):
                                    if case .type_decl(sd_tdi) = (
                                        dm.files.asts[Int(sd_ai)]
                                        .get_stmt(sd_ref[1])
                                        .kind
                                    ):
                                        var sd_td = dm.files.asts[
                                            Int(sd_ai)
                                        ].get_type_decl(sd_tdi)
                                        var sd_pv = dm.files.asts[
                                            Int(sd_ai)
                                        ].view_params(sd_td.params)
                                        if (
                                            pi < len(sd_pv)
                                            and sd_pv[
                                                pi
                                            ].default_expr.is_valid()
                                        ):
                                            var def_sc_s = (
                                                ssig.members_scope if ssig.members_scope.is_valid() else sd_ent.scope
                                            )
                                            var ev_sd = (
                                                H.eval_comptime_ast_expr(
                                                    sd_ref[0],
                                                    sd_ai,
                                                    sd_pv[pi].default_expr,
                                                    def_sc_s,
                                                    dm,
                                                    diag,
                                                    tmp_ctx,
                                                    tmp_cf,
                                                    require_comptime=True,
                                                )
                                            )
                                            if (
                                                ev_sd.kind
                                                != EvalOutcomeKind.error_poisoned
                                            ):
                                                dval_opt = ev_sd.value
                        if case .some(dval) = dval_opt:
                            tmp_ctx.bind_decl(pdecls[pi], dval)
                            var dbpe = _pvalue_to_param_expr(
                                dm.arenas.param_exprs, dval
                            )
                            bound_d_map[pdecls[pi]] = dbpe
                            bound_slot_pes.append(dbpe)
                            var psym = dm.arenas.decls.get_entry(
                                pdecls[pi]
                            ).name_sym
                            if psym != 0:
                                tmp_ctx.bind_local(psym, dval)
            var opq_before_alias = tmp_cf.exec.next_opaque_fallback_id
            var ev = H.eval_alias_decl_value(
                md,
                dm,
                diag,
                tmp_ctx,
                tmp_cf,
                a_ent.span,
                bind_result=False,
            )
            tmp_ctx.pop_frame(af)
            tmp_ctx.discard_speculative_diags(sp_tok, diag)
            tmp_ctx.end_speculative_diags(sp_tok, diag, commit=False)
            if ev.kind != EvalOutcomeKind.error_poisoned:
                match ev.value:
                    case .string_val(ssym_e):
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.string_val(ssym_e))
                        )
                    case .int_val(iv_e, it_e):
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.int_val(iv_e, it_e))
                        )
                    case .bool_val(bv_e):
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.bool_val(bv_e))
                        )
                    case .dtype_val(dv_e):
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.dtype_val(dv_e))
                        )
                    case .float_val(fv_e, ft_e):
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.float_val(fv_e, ft_e))
                        )
                    case .struct_val(sv_te, sv_spe):
                        if case .some(i_unw) = _unwrap_builtin_int_scalar(
                            ev.value,
                            dm.arenas.types,
                            dm.arenas.param_exprs,
                        ):
                            return dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.int_val(
                                        i_unw,
                                        dm.arenas.types.intern(
                                            TypeKind.mlir_index_type()
                                        ),
                                    )
                                )
                            )
                        if is_std_bool_struct_type_wg(dm, sv_te):
                            var sv_fe = dm.arenas.param_exprs._snapshot_args(
                                sv_spe
                            )
                            if (
                                len(sv_fe) == 1
                                and sv_fe[0].is_valid()
                                and Int(sv_fe[0].raw)
                                < len(dm.arenas.param_exprs.nodes)
                            ):
                                if case .value(sv_fv) = (
                                    dm.arenas.param_exprs.nodes[
                                        Int(sv_fe[0].raw)
                                    ]
                                ):
                                    if case .bool_val(sbv) = sv_fv:
                                        return dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.bool_val(sbv)
                                            )
                                        )
                                    if case .int_val(siv, sit) = sv_fv:
                                        var sic = (
                                            dm.arenas.types.resolve_canonical(
                                                sit
                                            )
                                        )
                                        if sic.is_valid() and Int(
                                            sic.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .mlir_int_type(sbw, _) = (
                                                dm.arenas.types.get(sic).kind
                                            ):
                                                if sbw == 1:
                                                    return dm.arenas.param_exprs.intern(
                                                        ParamExprNode.value(
                                                            PValue.bool_val(
                                                                siv != 0
                                                            )
                                                        )
                                                    )
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(
                                PValue.struct_val(sv_te, sv_spe)
                            )
                        )
                    case .type_val(tv_e) | .singleton_val(tv_e):
                        if (
                            tmp_cf.exec.next_opaque_fallback_id
                            == opq_before_alias
                            and tv_e.is_valid()
                            and not dm.arenas.types.is_error_type(tv_e)
                            and tv_e != dm.arenas.types.non_struct_type()
                            and tv_e != dm.arenas.types.type_type()
                        ):
                            return dm.arenas.param_exprs.make_type(tv_e)
                    case .symbolic_param_expr(spe_e):
                        if (
                            tmp_cf.exec.next_opaque_fallback_id
                            == opq_before_alias
                            and spe_e.is_valid()
                            and Int(spe_e.raw)
                            < len(dm.arenas.param_exprs.nodes)
                            and not pe_contains_error(
                                spe_e,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                dm.arenas.constraints,
                            )
                        ):
                            return spe_e
                    case _:
                        pass
            # Structural IR fallback when symbolic evaluation hit an opaque
            # branch inside a pure helper call (e.g. `FPUtils[dtype].integral_type
            # = _integral_type_of[Self.dtype]()`): mirror `.mojoc` member alias
            # substitution so both `mojo_source` and `.mojoc` canonicalize to
            # the exact same `ParamExprNode.apply(...)`.
            if not dm.arenas.decls.has_body(
                md
            ) and not dm.active_decls.contains(md):
                try:
                    _ = dm.materialize_decl_body(diag, md, a_ent.span)
                except:
                    pass
            var bpe_ms = ParamExprId.INVALID
            if dm.arenas.decls.has_body(md):
                if case .some(mcv_ms) = dm.arenas.decls.get_body(
                    md
                ).comptime_value:
                    bpe_ms = _pvalue_to_param_expr(
                        dm.arenas.param_exprs, mcv_ms
                    )
            if not bpe_ms.is_valid() and dm.arenas.decls.has_signature(md):
                var md_st = dm.arenas.types.resolve_canonical(
                    dm.arenas.decls.get_signature(md).type_id
                )
                if md_st.is_valid() and Int(md_st.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(md_mi) = dm.arenas.types.get(md_st).kind:
                        md_st = dm.arenas.types.resolve_canonical(md_mi)
                    if md_st.is_valid() and Int(md_st.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .type_projection(_, _, _) = dm.arenas.types.get(
                            md_st
                        ).kind:
                            bpe_ms = dm.arenas.param_exprs.make_type(md_st)
            if not bpe_ms.is_valid() and cd.init_expr.is_valid():
                try:
                    var lres_ms = dm._lower_ast_to_param_expr(
                        diag, afid, aai, cd.init_expr, a_ent.scope, a_ent.span
                    )
                    if lres_ms[0].is_valid() and not lres_ms[1]:
                        bpe_ms = lres_ms[0]
                except:
                    pass
            if bpe_ms.is_valid() and Int(bpe_ms.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var is_struct_apply = False
                match dm.arenas.param_exprs.nodes[Int(bpe_ms.raw)]:
                    case (
                        .apply(_, _, _)
                        | .struct_extract_named(_, _, _)
                        | .get_witness(_, _, _, _)
                    ):
                        is_struct_apply = True
                    case .value(.type_val(tp_ms)) | .type_param(tp_ms, _):
                        var tp_msc = dm.arenas.types.resolve_canonical(tp_ms)
                        if tp_msc.is_valid() and Int(tp_msc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .type_projection(_, _, _) = (
                                dm.arenas.types.get(tp_msc).kind
                            ):
                                is_struct_apply = True
                    case _:
                        pass
                if is_struct_apply:
                    if len(bound_d_map) > 0:
                        bpe_ms = _subst_decl_refs_in_pe_eval(
                            bpe_ms, bound_d_map, dm
                        )
                    if len(bound_slot_pes) > 0:
                        var any_unb_ms = False
                        for bsi in range(len(bound_slot_pes)):
                            if not bound_slot_pes[bsi].is_valid():
                                any_unb_ms = True
                                break
                        var repl_ms = IndexParameterReplacer.partial(
                            ImmSpan(bound_slot_pes)
                        ) if any_unb_ms else IndexParameterReplacer.full(
                            ImmSpan(bound_slot_pes)
                        )
                        bpe_ms = repl_ms.replace_expr(
                            bpe_ms,
                            dm.arenas.param_exprs,
                            dm.arenas.types,
                            dm.arenas.origins,
                            dm.arenas.traits,
                            dm.arenas.constraints,
                            diag,
                            a_ent.span,
                        )
                    if (
                        bpe_ms.is_valid()
                        and bpe_ms != pe
                        and not pe_contains_error(
                            bpe_ms,
                            dm.arenas.types,
                            dm.arenas.param_exprs,
                            dm.arenas.origins,
                            dm.arenas.traits,
                            dm.arenas.constraints,
                        )
                    ):
                        return resolve_mojo_source_alias_refs_in_pe_impl[H](
                            dm, diag, bpe_ms, depth + 1
                        )
            if bpe_ms.is_valid() and Int(bpe_ms.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var tv_fb_opt = TypeId.INVALID
                match dm.arenas.param_exprs.nodes[Int(bpe_ms.raw)]:
                    case .value(.type_val(tv_fb)) | .type_param(tv_fb, _):
                        tv_fb_opt = tv_fb
                    case _:
                        pass
                if tv_fb_opt.is_valid():
                    var tv_fb_res = (
                        resolve_mojo_source_struct_type_projection_impl[H](
                            tv_fb_opt, dm, diag, depth + 1
                        )
                    )
                    if tv_fb_res.is_valid() and tv_fb_res != tv_fb_opt:
                        return dm.arenas.param_exprs.make_type(tv_fb_res)
    return pe


def normalize_mojo_source_default_string_pe_impl[
    H: ComptimeEvalDispatch
](
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    decl: DeclId,
    pe: ParamExprId,
    depth: Int = 0,
) -> ParamExprId:
    """Normalizes `mojo_source` default parameter values:
    1. Strips outer literal quotes from Phase-2 string literals
       (`struct TagD[S: String = \"a\"]` / `'a'`).
    2. Resolves `param_decl_ref` referencing a `mojo_source` non-parametric
       `comptime` alias (`comptime DEF_S: String = \"a\"; struct TagRef[S: String = DEF_S]`,
       `struct Cfg: comptime S: String = \"a\"; struct TagCfg[S: String = Cfg.S]`).
    3. Folds `param_op` expressions over normalized string/int/bool defaults
       (e.g., `\"a\" + \"b\"`, `Cfg.S + \"b\"`).
    """
    if (
        depth > 16
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
        or not dm.arenas.decls.is_valid_id(decl)
        or dm.arenas.decls.get_entry(decl).source_kind
        != DeclOriginSource.mojo_source
    ):
        return pe
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.string_val(ssym)):
            var raw_s = String(dm.arenas.interner.resolve_ref(ssym))
            var stripped = _strip_quotes(raw_s)
            if stripped != raw_s:
                var new_sym = dm.arenas.interner.intern(stripped)
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.string_val(new_sym))
                )
            return pe
        case .param_op(op_d, args_sp_d, rtid_d):
            var op_dc = op_d
            var rtid_dc = rtid_d
            var raw_args_d = dm.arenas.param_exprs._snapshot_args(args_sp_d)
            var norm_args_d = List[ParamExprId](capacity=len(raw_args_d))
            var any_ch_d = False
            for ai in range(len(raw_args_d)):
                var na = normalize_mojo_source_default_string_pe_impl[H](
                    dm, diag, decl, raw_args_d[ai], depth + 1
                )
                if na != raw_args_d[ai]:
                    any_ch_d = True
                norm_args_d.append(na)
            if op_dc == ParamOpCode.add and len(norm_args_d) == 2:
                var a0 = norm_args_d[0]
                var a1 = norm_args_d[1]
                if (
                    a0.is_valid()
                    and a1.is_valid()
                    and Int(a0.raw) < len(dm.arenas.param_exprs.nodes)
                    and Int(a1.raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    if case .value(.string_val(lsym_d)) = (
                        dm.arenas.param_exprs.nodes[Int(a0.raw)]
                    ):
                        if case .value(.string_val(rsym_d)) = (
                            dm.arenas.param_exprs.nodes[Int(a1.raw)]
                        ):
                            var cat_s = String(
                                dm.arenas.interner.resolve_ref(lsym_d)
                            ) + String(dm.arenas.interner.resolve_ref(rsym_d))
                            return dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.string_val(
                                        dm.arenas.interner.intern(cat_s)
                                    )
                                )
                            )
            if any_ch_d:
                var nsp_d = dm.arenas.param_exprs.push_args(
                    ImmSpan(norm_args_d)
                )
                return dm.arenas.param_exprs.fold_param_op(
                    op_dc, nsp_d, rtid_dc
                )
            return pe
        case .param_decl_ref(ad0, _):
            var cur_ad = ad0
            var visited = Set[DeclId]()
            var alias_hop = 0
            while alias_hop < 8:
                alias_hop += 1
                var imp_hop = 0
                while imp_hop < 8:
                    imp_hop += 1
                    if (
                        dm.arenas.decls.is_valid_id(cur_ad)
                        and dm.arenas.decls.get_entry(cur_ad).kind
                        == DeclKind.import_decl
                    ):
                        if case .some(ntd) = dm.import_resolved_target.get(
                            cur_ad
                        ):
                            cur_ad = ntd
                            continue
                    break
                if not dm.arenas.decls.is_valid_id(cur_ad) or cur_ad in visited:
                    break
                visited.add(cur_ad)
                var a_ent = dm.arenas.decls.get_entry(cur_ad).copy()
                if a_ent.kind != DeclKind.alias_decl or a_ent.is_erroneous:
                    break
                if (
                    dm.arenas.decls.is_valid_id(a_ent.parent_decl)
                    and dm.arenas.decls.get_entry(a_ent.parent_decl).kind
                    == DeclKind.trait_decl
                ):
                    break
                if dm.arenas.decls.has_body(cur_ad):
                    if case .some(cv) = dm.arenas.decls.get_body(
                        cur_ad
                    ).comptime_value:
                        match cv:
                            case .string_val(ssym_c):
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.string_val(ssym_c)
                                    )
                                )
                            case .int_val(iv_c, it_c):
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.int_val(iv_c, it_c)
                                    )
                                )
                            case .bool_val(bv_c):
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(PValue.bool_val(bv_c))
                                )
                            case .dtype_val(dv_c):
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(PValue.dtype_val(dv_c))
                                )
                            case .float_val(fv_c, ft_c):
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.float_val(fv_c, ft_c)
                                    )
                                )
                            case .struct_val(sv_t, sv_sp):
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.struct_val(sv_t, sv_sp)
                                    )
                                )
                            case .type_val(tv_c):
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(PValue.type_val(tv_c))
                                )
                            case .singleton_val(tv_c):
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.singleton_val(tv_c)
                                    )
                                )
                            case .symbolic_param_expr(spe_c):
                                var uw_c = spe_c
                                var uw_sc = 0
                                while (
                                    uw_sc < 4
                                    and uw_c.is_valid()
                                    and Int(uw_c.raw)
                                    < len(dm.arenas.param_exprs.nodes)
                                ):
                                    uw_sc += 1
                                    if case .downcast(inn_dc, _) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(uw_c.raw)
                                        ]
                                    ):
                                        uw_c = inn_dc
                                    elif case .upcast(inn_uc, _) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(uw_c.raw)
                                        ]
                                    ):
                                        uw_c = inn_uc
                                    else:
                                        break
                                if uw_c.is_valid() and uw_c != pe:
                                    var is_self_ref_c = False
                                    if Int(uw_c.raw) < len(
                                        dm.arenas.param_exprs.nodes
                                    ):
                                        if case .param_decl_ref(
                                            ur_pdc, _
                                        ) = dm.arenas.param_exprs.nodes[
                                            Int(uw_c.raw)
                                        ]:
                                            if ur_pdc == cur_ad:
                                                is_self_ref_c = True
                                    if not is_self_ref_c:
                                        return uw_c
                            case _:
                                pass
                if a_ent.source_kind != DeclOriginSource.mojo_source:
                    break
                if case .some(aref) = dm.decl_ast_ref.find(cur_ad):
                    var afid = aref[0]
                    var asid = aref[1]
                    if not dm.files.has_file(afid):
                        break
                    var aai = dm.files.entries[Int(afid.raw)].ast_idx
                    if aai == 0xFFFF_FFFF or Int(aai) >= len(dm.files.asts):
                        break
                    if case .comptime_decl(cd_i) = (
                        dm.files.asts[Int(aai)].get_stmt(asid).kind
                    ):
                        var cd = dm.files.asts[Int(aai)].get_comptime_decl(cd_i)
                        if (
                            not cd.params.is_empty()
                            or not cd.init_expr.is_valid()
                        ):
                            break
                        if case .some(str_lit) = _extract_ast_string(
                            dm.files.asts[Int(aai)],
                            cd.init_expr,
                            dm.arenas.interner,
                        ):
                            var s_sym = dm.arenas.interner.intern(str_lit)
                            return dm.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.string_val(s_sym))
                            )
                        var init_u = dm.files.asts[Int(aai)].unwrap_parens(
                            cd.init_expr
                        )
                        if init_u.is_valid():
                            var ik = (
                                dm.files.asts[Int(aai)].get_expr(init_u).kind
                            )
                            if case .decl_ref(nsym_r, _) = ik:
                                if a_ent.scope.is_valid():
                                    var nhits = dm.arenas.scopes.lookup_lexical(
                                        a_ent.scope, nsym_r
                                    )
                                    if len(nhits) > 0:
                                        cur_ad = nhits[0]
                                        continue
                        if dm.arenas.decls.is_valid_id(a_ent.parent_decl):
                            var par_ent = dm.arenas.decls.get_entry(
                                a_ent.parent_decl
                            ).copy()
                            var par_is_parametric_owner = (
                                par_ent.kind == DeclKind.trait_decl
                            )
                            if (
                                not par_is_parametric_owner
                                and par_ent.kind == DeclKind.struct_decl
                            ):
                                if (
                                    dm.arenas.decls.has_signature(
                                        a_ent.parent_decl
                                    )
                                    and not dm.arenas.decls.get_signature(
                                        a_ent.parent_decl
                                    ).param_decls.is_empty()
                                ) or not dm.arenas.decls.get_param_specs(
                                    a_ent.parent_decl
                                ).is_empty():
                                    par_is_parametric_owner = True
                            if par_is_parametric_owner:
                                var is_plain_lit_init = False
                                if init_u.is_valid():
                                    match dm.files.asts[Int(aai)].get_expr(
                                        init_u
                                    ).kind:
                                        case .int_lit(_, _, _) | .bool_lit(
                                            _
                                        ) | .float_lit(_):
                                            is_plain_lit_init = True
                                        case _:
                                            pass
                                if not is_plain_lit_init:
                                    break
                        var tmp_ctx = EvalContext(
                            EvalBudget.default_checker(),
                            WhereAssumptionSet.empty(),
                        )
                        var tmp_cf = ComptimeCFContext(
                            DefinesTable(), _get_host_target_descriptor()
                        )
                        var sp_tok = tmp_ctx.begin_speculative_diags()
                        var sf_p = tmp_ctx.push_frame()
                        if (
                            dm.arenas.decls.is_valid_id(a_ent.parent_decl)
                            and dm.arenas.decls.get_entry(
                                a_ent.parent_decl
                            ).kind
                            == DeclKind.struct_decl
                            and (
                                not dm.arenas.decls.has_signature(
                                    a_ent.parent_decl
                                )
                                or dm.arenas.decls.get_signature(
                                    a_ent.parent_decl
                                ).param_decls.is_empty()
                            )
                        ):
                            var par_st = dm.arenas.types.intern(
                                TypeKind.struct_type(
                                    a_ent.parent_decl, SliceSpan.EMPTY
                                )
                            )
                            tmp_ctx.bind_local(
                                StringInterner.SYM_SELF_TYPE,
                                PValue.type_val(par_st),
                            )
                        var ev = H.eval_comptime_ast_expr(
                            afid,
                            aai,
                            cd.init_expr,
                            a_ent.scope,
                            dm,
                            diag,
                            tmp_ctx,
                            tmp_cf,
                            require_comptime=True,
                        )
                        tmp_ctx.pop_frame(sf_p)
                        tmp_ctx.discard_speculative_diags(sp_tok, diag)
                        tmp_ctx.end_speculative_diags(
                            sp_tok, diag, commit=False
                        )
                        if ev.kind != EvalOutcomeKind.error_poisoned:
                            match ev.value:
                                case .string_val(ssym_e):
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.string_val(ssym_e)
                                        )
                                    )
                                case .int_val(iv_e, it_e):
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.int_val(iv_e, it_e)
                                        )
                                    )
                                case .bool_val(bv_e):
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.bool_val(bv_e)
                                        )
                                    )
                                case .dtype_val(dv_e):
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.dtype_val(dv_e)
                                        )
                                    )
                                case .float_val(fv_e, ft_e):
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.float_val(fv_e, ft_e)
                                        )
                                    )
                                case .struct_val(sv_te, sv_spe):
                                    return dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.struct_val(sv_te, sv_spe)
                                        )
                                    )
                                case .type_val(tv_e) | .singleton_val(tv_e):
                                    if (
                                        tmp_cf.exec.next_opaque_fallback_id == 0
                                        and tv_e.is_valid()
                                        and not dm.arenas.types.is_error_type(
                                            tv_e
                                        )
                                        and tv_e
                                        != dm.arenas.types.non_struct_type()
                                        and tv_e != dm.arenas.types.type_type()
                                    ):
                                        return dm.arenas.param_exprs.make_type(
                                            tv_e
                                        )
                                case .symbolic_param_expr(spe_e):
                                    var uw_e = spe_e
                                    var uw_se = 0
                                    while (
                                        uw_se < 4
                                        and uw_e.is_valid()
                                        and Int(uw_e.raw)
                                        < len(dm.arenas.param_exprs.nodes)
                                    ):
                                        uw_se += 1
                                        if case .downcast(inn_de, _) = (
                                            dm.arenas.param_exprs.nodes[
                                                Int(uw_e.raw)
                                            ]
                                        ):
                                            uw_e = inn_de
                                        elif case .upcast(inn_ue, _) = (
                                            dm.arenas.param_exprs.nodes[
                                                Int(uw_e.raw)
                                            ]
                                        ):
                                            uw_e = inn_ue
                                        else:
                                            break
                                    if uw_e.is_valid() and uw_e != pe:
                                        var is_self_ref_pe = False
                                        if Int(uw_e.raw) < len(
                                            dm.arenas.param_exprs.nodes
                                        ):
                                            if case .param_decl_ref(
                                                ur_pd, _
                                            ) = dm.arenas.param_exprs.nodes[
                                                Int(uw_e.raw)
                                            ]:
                                                if ur_pd == cur_ad:
                                                    is_self_ref_pe = True
                                        if not is_self_ref_pe and (
                                            uw_e != spe_e
                                            or tmp_cf.exec.next_opaque_fallback_id
                                            == 0
                                        ):
                                            return uw_e
                                case _:
                                    pass
                break
            return pe
        case .struct_extract_named(base_pe, msym, rtid_se):
            var base_c = base_pe
            var msym_c = msym
            var rtid_c = rtid_se
            var nb = resolve_mojo_source_alias_refs_in_pe_impl[H](
                dm, diag, base_c, depth + 1
            )
            var eff_pe = pe
            if nb != base_c:
                eff_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.struct_extract_named(nb, msym_c, rtid_c)
                )
            return _eval_mojo_source_struct_extract_alias[H](
                dm, diag, nb, msym_c, eff_pe, depth
            )
        case _:
            return pe


@fieldwise_init
struct _MojoSourceDagResolveHook[H: ComptimeEvalDispatch](
    DmDagResolveHook, TrivialRegisterPassable
):
    def on_param_decl_ref(
        self,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        cur_pe: ParamExprId,
        alias_decl: DeclId,
    ) -> ParamExprId:
        return normalize_mojo_source_default_string_pe_impl[Self.H](
            dm, diag, alias_decl, cur_pe
        )

    def on_struct_extract_named(
        self,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        base_pe: ParamExprId,
        member_sym: UInt32,
        fallback_pe: ParamExprId,
        alias_depth: Int,
    ) -> ParamExprId:
        return _eval_mojo_source_struct_extract_alias[Self.H](
            dm, diag, base_pe, member_sym, fallback_pe, alias_depth
        )

    def on_type_projection(
        self,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        cur_ct: TypeId,
        base_t: TypeId,
        member_decl: DeclId,
        arg_pe: ParamExprId,
        alias_depth: Int,
    ) -> Optional[TypeId]:
        if not dm.arenas.decls.is_valid_id(member_decl):
            return None
        var md_eff = member_decl
        for _ in range(8):
            if (
                dm.arenas.decls.is_valid_id(md_eff)
                and dm.arenas.decls.get_entry(md_eff).kind
                == DeclKind.import_decl
            ):
                if case .some(mtd) = dm.import_resolved_target.get(md_eff):
                    md_eff = mtd
                    continue
            break
        if not dm.arenas.decls.is_valid_id(md_eff):
            return None
        var me = dm.arenas.decls.get_entry(md_eff).copy()
        if not (
            me.kind == DeclKind.alias_decl
            and me.source_kind == DeclOriginSource.mojo_source
            and not me.is_erroneous
            and me.name_sym != 0
        ):
            return None
        var bpe = dm.arenas.param_exprs.make_type(base_t)
        var ev_pe = _eval_mojo_source_struct_extract_alias[Self.H](
            dm,
            diag,
            bpe,
            me.name_sym,
            ParamExprId.INVALID,
            alias_depth + 1,
        )
        if not ev_pe.is_valid() or Int(ev_pe.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return None
        var ev_u = ev_pe
        var ev_had_downcast = False
        var ev_hops = 0
        while (
            ev_hops < 8
            and ev_u.is_valid()
            and Int(ev_u.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            ev_hops += 1
            var ev_nk = dm.arenas.param_exprs.nodes[Int(ev_u.raw)]
            if case .downcast(dc_in, _) = ev_nk:
                ev_had_downcast = True
                ev_u = dc_in
            elif case .upcast(uc_in, _) = ev_nk:
                ev_u = uc_in
            elif case .value(.symbolic_param_expr(sp_in)) = ev_nk:
                ev_u = sp_in
            else:
                break
        if not ev_u.is_valid() or Int(ev_u.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return None
        match dm.arenas.param_exprs.nodes[Int(ev_u.raw)]:
            case .value(.type_val(rt0)) | .value(
                .singleton_val(rt0)
            ) | .type_param(rt0, _):
                if (
                    rt0.is_valid()
                    and rt0 != cur_ct
                    and rt0 != dm.arenas.types.type_type()
                ):
                    if ev_had_downcast:
                        var rt0_c = dm.arenas.types.resolve_canonical(rt0)
                        if rt0_c.is_valid() and Int(rt0_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(rt0_c).kind:
                                case (
                                    .type_type()
                                    | .type_projection(_, _, _)
                                    | .param_decl_type(_)
                                    | .param_index_type(_, _)
                                    | .trait_type(_)
                                    | .trait_intersection(_)
                                ):
                                    return None
                                case _:
                                    pass
                    if not arg_pe.is_valid():
                        return resolve_mojo_source_struct_type_projection_impl[
                            Self.H
                        ](rt0, dm, diag, alias_depth + 1)
                    var inst_md = md_eff
                    var b_ct_i = dm.arenas.types.resolve_canonical(base_t)
                    if b_ct_i.is_valid() and Int(b_ct_i.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(bsd_i, _) = dm.arenas.types.get(
                            b_ct_i
                        ).kind:
                            var bsd_iu = _unwrap_import_decl_sa(dm, bsd_i)
                            if dm.arenas.decls.is_valid_id(
                                bsd_iu
                            ) and dm.arenas.decls.has_signature(bsd_iu):
                                var bms_i = dm.arenas.decls.get_signature(
                                    bsd_iu
                                ).members_scope
                                if bms_i.is_valid():
                                    var bhits_i = dm.arenas.scopes.lookup_local(
                                        bms_i, me.name_sym
                                    )
                                    for bhi in range(len(bhits_i)):
                                        var bhd = _unwrap_import_decl_sa(
                                            dm, bhits_i[bhi]
                                        )
                                        if (
                                            dm.arenas.decls.is_valid_id(bhd)
                                            and dm.arenas.decls.get_entry(
                                                bhd
                                            ).kind
                                            == DeclKind.alias_decl
                                        ):
                                            inst_md = bhd
                                            break
                    if case .some(
                        inst_t
                    ) = _instantiate_mojo_source_member_alias_generator[Self.H](
                        rt0, inst_md, arg_pe, dm, diag, me.span, alias_depth + 1
                    ):
                        if inst_t.is_valid() and inst_t != cur_ct:
                            return (
                                resolve_mojo_source_struct_type_projection_impl[
                                    Self.H
                                ](inst_t, dm, diag, alias_depth + 1)
                            )
            case (
                .param_list_get(_, _, _)
                | .struct_extract_named(_, _, _)
                | .get_witness(_, _, _, _)
            ):
                if not arg_pe.is_valid() and not ev_had_downcast:
                    var plg_tid = dm.arenas.types.intern(
                        TypeKind.type_projection(
                            TypeId.INVALID, DeclId.INVALID, ev_u
                        )
                    )
                    if plg_tid != cur_ct:
                        return plg_tid
            case _:
                pass
        return None

    def on_apply(
        self,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        fn_pe: ParamExprId,
        args_span: SliceSpan,
        fallback_pe: ParamExprId,
        alias_depth: Int,
    ) -> ParamExprId:
        return _eval_mojo_source_apply_pe[Self.H](
            dm, diag, fn_pe, args_span, fallback_pe, alias_depth
        )


def _eval_mojo_source_apply_pe[
    H: ComptimeEvalDispatch
](
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    fn_pe: ParamExprId,
    args_span: SliceSpan,
    fallback_pe: ParamExprId,
    depth: Int,
) -> ParamExprId:
    """Evaluates closed `ParamExprNode.apply` calls in type parameter expressions:
    (1) `std` `CompilationTarget.is_*()` queries via host `TargetDescriptor`, and
    (2) closed `mojo_source` functions (e.g. `_c_char_dtype()`, `_c_long_dtype()`).
    """
    if (
        depth > 12
        or not fn_pe.is_valid()
        or Int(fn_pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return fallback_pe
    var fd_raw = DeclId.INVALID
    var bound_masks = List[ParamExprId]()
    var bound_pes = List[ParamExprId]()
    match dm.arenas.param_exprs.nodes[Int(fn_pe.raw)]:
        case .param_decl_ref(d0, _):
            fd_raw = d0
        case .bind_params(bp_in, bm_sp, bv_sp):
            if bp_in.is_valid() and Int(bp_in.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .param_decl_ref(d1, _) = dm.arenas.param_exprs.nodes[
                    Int(bp_in.raw)
                ]:
                    fd_raw = d1
                    bound_masks = dm.arenas.param_exprs._snapshot_args(bm_sp)
                    bound_pes = dm.arenas.param_exprs._snapshot_args(bv_sp)
        case _:
            return fallback_pe
    if not dm.arenas.decls.is_valid_id(fd_raw):
        return fallback_pe
    var fd = _unwrap_import_decl_sa(dm, fd_raw)
    if not dm.arenas.decls.is_valid_id(fd):
        return fallback_pe
    var fe = dm.arenas.decls.get_entry(fd).copy()
    if fe.is_erroneous or fe.kind != DeclKind.fn_decl:
        return fallback_pe
    var raw_args = dm.arenas.param_exprs._snapshot_args(args_span)
    # 1. `std.sys.info.CompilationTarget` zero-arg static target queries
    if (
        len(raw_args) == 0
        and len(bound_pes) == 0
        and dm.is_std_package_decl(fd)
        and dm.arenas.decls.is_valid_id(fe.parent_decl)
    ):
        var par_d = _unwrap_import_decl_sa(dm, fe.parent_decl)
        if dm.arenas.std_symbols.is_kind(
            par_d, StdSymbolKind.compilation_target
        ):
            var msym = fe.name_sym
            var tgt = _get_host_target_descriptor()
            if msym == StringInterner.SYM_IS_MACOS:
                return dm.arenas.param_exprs.make_bool(tgt.is_macos())
            if msym == StringInterner.SYM_IS_LINUX:
                return dm.arenas.param_exprs.make_bool(tgt.is_linux())
            if msym == StringInterner.SYM_IS_WINDOWS:
                return dm.arenas.param_exprs.make_bool(tgt.is_windows())
            if msym == StringInterner.SYM_IS_ARM:
                return dm.arenas.param_exprs.make_bool(tgt.is_arm())
            if msym == StringInterner.SYM_IS_X86:
                return dm.arenas.param_exprs.make_bool(tgt.is_x86())
            if msym == StringInterner.SYM_IS_RISCV:
                return dm.arenas.param_exprs.make_bool(tgt.is_riscv())
            if msym == StringInterner.SYM_IS_APPLE_SILICON:
                return dm.arenas.param_exprs.make_bool(tgt.is_apple_silicon())
            if msym == StringInterner.SYM_IS_64BIT:
                return dm.arenas.param_exprs.make_bool(tgt.is_64bit())
            if msym == StringInterner.SYM_IS_32BIT:
                return dm.arenas.param_exprs.make_bool(tgt.is_32bit())
            if msym == StringInterner.SYM_IS_CPU:
                return dm.arenas.param_exprs.make_bool(tgt.is_cpu())
            if msym == StringInterner.SYM_IS_GPU:
                return dm.arenas.param_exprs.make_bool(tgt.is_gpu())
            if (
                msym == StringInterner.SYM_HAS_ACCEL
                or msym == StringInterner.SYM_IS_ACCELERATOR
            ):
                return dm.arenas.param_exprs.make_bool(tgt.has_accelerator())
            if msym == StringInterner.SYM_IS_NVIDIA_GPU:
                return dm.arenas.param_exprs.make_bool(tgt.is_nvidia_gpu())
            if msym == StringInterner.SYM_IS_AMD_GPU:
                return dm.arenas.param_exprs.make_bool(tgt.is_amd_gpu())
            if msym == StringInterner.SYM_IS_APPLE_GPU:
                return dm.arenas.param_exprs.make_bool(tgt.is_apple_gpu())
            if msym == StringInterner.SYM_IS_METAL:
                return dm.arenas.param_exprs.make_bool(tgt.is_metal())
            if dm.arenas.interner.resolve_ref(msym) == "_os":
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(
                        PValue.string_val(
                            dm.arenas.interner.intern(tgt.mlir_os_name())
                        )
                    )
                )
    # 2. Closed `std` `mojo_source` top-level/static functions (e.g. `_c_char_dtype()`, `_c_long_dtype()`)
    if (
        fe.source_kind != DeclOriginSource.mojo_source
        or not dm.is_std_package_decl(fd)
        or dm.active_decls.contains(fd)
    ):
        return fallback_pe
    if dm.arenas.decls.is_valid_id(fe.parent_decl):
        var par_fn = _unwrap_import_decl_sa(dm, fe.parent_decl)
        if dm.arenas.decls.is_valid_id(par_fn):
            var pk = dm.arenas.decls.get_entry(par_fn).kind
            if (
                pk != DeclKind.module_decl
                and pk != DeclKind.package_decl
                and pk != DeclKind.file_module_decl
            ):
                return fallback_pe
    if not dm.arenas.decls.has_signature(fd):
        try:
            _ = dm.resolve_decl_signature(diag, fd, fe.span)
        except:
            return fallback_pe
    if not dm.arenas.decls.has_signature(fd):
        return fallback_pe
    var fsig = dm.arenas.decls.get_signature(fd).copy()
    var n_fp = Int(fsig.param_decls.count)
    var sub_vals = List[Tuple[UInt32, PValue]](capacity=len(bound_pes))
    if len(bound_masks) > 0 and len(bound_masks) == n_fp:
        var fp_decls = dm.arenas.decls.decl_ids_view(fsig.param_decls)
        var bi = 0
        for mi in range(len(bound_masks)):
            var mpe = bound_masks[mi]
            var is_bound = False
            if mpe.is_valid() and Int(mpe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.bool_val(mb)) = dm.arenas.param_exprs.nodes[
                    Int(mpe.raw)
                ]:
                    is_bound = mb
            if not is_bound:
                continue
            if bi >= len(bound_pes):
                return fallback_pe
            var bpe = bound_pes[bi]
            bi += 1
            if not bpe.is_valid() or Int(bpe.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                return fallback_pe
            if case .value(bv) = dm.arenas.param_exprs.nodes[Int(bpe.raw)]:
                match bv:
                    case .ellipsis_val() | .error_pval(
                        _
                    ) | .symbolic_param_expr(_):
                        return fallback_pe
                    case _:
                        var psym = UInt32(0)
                        if mi < len(fp_decls) and dm.arenas.decls.is_valid_id(
                            fp_decls[mi]
                        ):
                            psym = dm.arenas.decls.get_entry(
                                fp_decls[mi]
                            ).name_sym
                        sub_vals.append((psym, bv))
            else:
                return fallback_pe
    else:
        for bi in range(len(bound_pes)):
            var bpe = bound_pes[bi]
            if not bpe.is_valid() or Int(bpe.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                return fallback_pe
            if case .value(bv) = dm.arenas.param_exprs.nodes[Int(bpe.raw)]:
                match bv:
                    case .ellipsis_val() | .error_pval(
                        _
                    ) | .symbolic_param_expr(_):
                        return fallback_pe
                    case _:
                        sub_vals.append((UInt32(0), bv))
            else:
                return fallback_pe
    var call_vals = List[PValue](capacity=len(raw_args))
    for ai in range(len(raw_args)):
        var ape = raw_args[ai]
        if not ape.is_valid() or Int(ape.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return fallback_pe
        if case .value(av) = dm.arenas.param_exprs.nodes[Int(ape.raw)]:
            match av:
                case .ellipsis_val() | .error_pval(_) | .symbolic_param_expr(_):
                    return fallback_pe
                case _:
                    call_vals.append(av)
        else:
            return fallback_pe
    if len(sub_vals) == 0 and len(call_vals) > 0 and n_fp > 0:
        var ft_c = dm.arenas.types.resolve_canonical(fsig.type_id)
        var n_rt_args = 0
        if ft_c.is_valid() and Int(ft_c.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(ft_c).kind:
                case .fn_type(_, asp_f, _, _):
                    n_rt_args = Int(asp_f.count)
                case .generator_type(_, bt_f, _):
                    var bt_fc = dm.arenas.types.resolve_canonical(bt_f)
                    if bt_fc.is_valid() and Int(bt_fc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .fn_type(_, asp_g, _, _) = dm.arenas.types.get(
                            bt_fc
                        ).kind:
                            n_rt_args = Int(asp_g.count)
                case _:
                    pass
        if n_rt_args == 0 and len(call_vals) <= n_fp:
            for ci in range(len(call_vals)):
                sub_vals.append((UInt32(0), call_vals[ci]))
            call_vals = List[PValue]()
    var tmp_ctx = EvalContext(
        EvalBudget.default_checker(),
        WhereAssumptionSet.empty(),
    )
    var tmp_cf = ComptimeCFContext(
        DefinesTable(), _get_host_target_descriptor()
    )
    var sp_tok = tmp_ctx.begin_speculative_diags()
    var ev = H.eval_comptime_fn_call(
        fd, sub_vals, call_vals, False, dm, diag, tmp_ctx, tmp_cf, fe.span
    )
    tmp_ctx.discard_speculative_diags(sp_tok, diag)
    tmp_ctx.end_speculative_diags(sp_tok, diag, commit=False)
    if ev.kind == EvalOutcomeKind.error_poisoned:
        return fallback_pe
    match ev.value:
        case .dtype_val(dv_e):
            return dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.dtype_val(dv_e))
            )
        case .int_val(iv_e, it_e):
            return dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.int_val(iv_e, it_e))
            )
        case .bool_val(bv_e):
            return dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.bool_val(bv_e))
            )
        case .string_val(ssym_e):
            return dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.string_val(ssym_e))
            )
        case .float_val(fv_e, ft_e):
            return dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.float_val(fv_e, ft_e))
            )
        case .origin_val(ov_e):
            return dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.origin_val(ov_e))
            )
        case .struct_val(sv_te, sv_spe):
            if case .some(dt_u) = _unwrap_builtin_dtype_scalar(
                ev.value, dm.arenas.types, dm.arenas.param_exprs
            ):
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.dtype_val(dt_u))
                )
            var is_std_dtype_sv = False
            var sv_ct = dm.arenas.types.resolve_canonical(sv_te)
            if sv_ct.is_valid() and Int(sv_ct.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(sv_sd_r, _) = dm.arenas.types.get(
                    sv_ct
                ).kind:
                    var sv_sd = _unwrap_import_decl_sa(dm, sv_sd_r)
                    if dm.arenas.std_symbols.is_kind(
                        sv_sd, StdSymbolKind.dtype
                    ):
                        is_std_dtype_sv = True
            if not is_std_dtype_sv:
                if case .some(i_unw) = _unwrap_builtin_int_scalar(
                    ev.value, dm.arenas.types, dm.arenas.param_exprs
                ):
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(
                            PValue.int_val(
                                i_unw,
                                dm.arenas.types.intern(
                                    TypeKind.mlir_index_type()
                                ),
                            )
                        )
                    )
            if is_std_bool_struct_type_wg(dm, sv_te):
                var sv_fe = dm.arenas.param_exprs._snapshot_args(sv_spe)
                if (
                    len(sv_fe) == 1
                    and sv_fe[0].is_valid()
                    and Int(sv_fe[0].raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    if case .value(.bool_val(sbv)) = (
                        dm.arenas.param_exprs.nodes[Int(sv_fe[0].raw)]
                    ):
                        return dm.arenas.param_exprs.make_bool(sbv)
            return dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.struct_val(sv_te, sv_spe))
            )
        case .symbolic_param_expr(spe_e):
            if spe_e.is_valid() and Int(spe_e.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(spe_e.raw)]:
                    case .value(.dtype_val(dt_s)):
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.dtype_val(dt_s))
                        )
                    case .param_decl_ref(dt_d_r, _):
                        var dt_d = _unwrap_import_decl_sa(dm, dt_d_r)
                        if dm.arenas.decls.is_valid_id(
                            dt_d
                        ) and dm.is_std_package_decl(dt_d):
                            var dt_e = dm.arenas.decls.get_entry(dt_d).copy()
                            if dm.arenas.decls.is_valid_id(dt_e.parent_decl):
                                var dt_par = _unwrap_import_decl_sa(
                                    dm, dt_e.parent_decl
                                )
                                if dm.arenas.std_symbols.is_kind(
                                    dt_par, StdSymbolKind.dtype
                                ):
                                    if case .some(dt_c) = (
                                        parse_kgen_dtype_constant_code(
                                            dm.arenas.interner.resolve_ref(
                                                dt_e.name_sym
                                            )
                                        )
                                    ):
                                        return dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.dtype_val(dt_c)
                                            )
                                        )
                    case _:
                        pass
        case .type_val(tv_e) | .singleton_val(tv_e):
            if (
                tmp_cf.exec.next_opaque_fallback_id == 0
                and tv_e.is_valid()
                and not dm.arenas.types.is_error_type(tv_e)
                and tv_e != dm.arenas.types.non_struct_type()
                and tv_e != dm.arenas.types.type_type()
            ):
                return dm.arenas.param_exprs.make_type(tv_e)
        case _:
            pass
    return fallback_pe


def _resolve_mojo_source_dag_iter[
    H: ComptimeEvalDispatch
](
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    start_is_type: Bool,
    start_raw: UInt32,
    alias_depth: Int = 0,
) -> Tuple[TypeId, ParamExprId]:
    return resolve_mojo_source_dag_iter(
        dm,
        diag,
        start_is_type,
        start_raw,
        _MojoSourceDagResolveHook[H](),
        alias_depth,
    )


def resolve_mojo_source_alias_refs_in_pe_impl[
    H: ComptimeEvalDispatch
](
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    pe: ParamExprId,
    depth: Int = 0,
) -> ParamExprId:
    """Replaces `param_decl_ref` nodes referencing `mojo_source` non-parametric
    `comptime` value aliases and `struct_extract_named` projections inside a
    parameter expression DAG in O(|V|) time."""
    if not pe.is_valid():
        return pe
    return _resolve_mojo_source_dag_iter[H](dm, diag, False, pe.raw, depth)[1]


def _instantiate_mojo_source_member_alias_generator[
    H: ComptimeEvalDispatch
](
    gen_tid: TypeId,
    member_decl: DeclId,
    arg_pe: ParamExprId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    depth: Int,
) -> Optional[TypeId]:
    """Instantiates an explicitly parameterized `mojo_source` member alias
    (e.g. `Outer2[Int].M[String]`, `Outer2[Int].M[Float64]`, `Outer2[Int].M[]`,
    or multi-arg `Outer2[Int].M[A, B]`) from its outer-substituted
    `TypeKind.generator_type` using the argument(s) stored in `arg_pe`."""
    if depth > 16 or not gen_tid.is_valid() or not arg_pe.is_valid():
        return None
    var cur_t = dm.arenas.types.resolve_canonical(gen_tid)
    for _ in range(4):
        if not cur_t.is_valid() or Int(cur_t.raw) >= Int(
            dm.arenas.types.count()
        ):
            return None
        if case .meta_type(mi) = dm.arenas.types.get(cur_t).kind:
            cur_t = dm.arenas.types.resolve_canonical(mi)
        else:
            break
    if not cur_t.is_valid() or Int(cur_t.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(cur_t).kind:
        case .generator_type(gp_span, body_tid, gt_cspan):
            var gp_span_c = gp_span
            var body_c = body_tid
            var gt_cspan_c = gt_cspan
            var gp_v = dm.arenas.types.fn_param_slice_view(gp_span_c)
            var n_gp = len(gp_v)
            if n_gp == 0:
                return None
            var gp_specs = List[FnParamSpec](capacity=n_gp)
            for gi in range(n_gp):
                gp_specs.append(gp_v[gi])
            var m_pdecls = List[DeclId]()
            if dm.arenas.decls.is_valid_id(
                member_decl
            ) and dm.arenas.decls.has_signature(member_decl):
                var mp_v = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(member_decl).param_decls
                )
                for mi in range(len(mp_v)):
                    m_pdecls.append(mp_v[mi])
            var raw_args = List[ParamExprId]()
            var unpack_list = False
            if Int(arg_pe.raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(.param_list_val(_, espan)) = (
                    dm.arenas.param_exprs.nodes[Int(arg_pe.raw)]
                ):
                    var single_var_slot = n_gp == 1 and (
                        gp_specs[0].passing == PassingKind.variadic_vals
                        or gp_specs[0].passing == PassingKind.variadic_types
                    )
                    if not single_var_slot:
                        raw_args = dm.arenas.param_exprs._snapshot_args(espan)
                        unpack_list = True
            if not unpack_list:
                raw_args.append(arg_pe)
            if len(raw_args) > n_gp:
                return None
            var n_lead_inf = 0
            while (
                n_lead_inf < n_gp
                and gp_specs[n_lead_inf].passing == PassingKind.infer_only
            ):
                n_lead_inf += 1
            var shift_inf = n_lead_inf if (
                n_lead_inf > 0 and len(raw_args) + n_lead_inf <= n_gp
            ) else 0
            var gen_args = List[ParamExprId](capacity=n_gp)
            var gen_bound_d = Dict[DeclId, ParamExprId]()
            var any_unbound = False
            for gi in range(n_gp):
                var has_explicit = False
                var is_hole = False
                var raw_i = gi - shift_inf
                if (
                    raw_i >= 0
                    and raw_i < len(raw_args)
                    and raw_args[raw_i].is_valid()
                ):
                    if Int(raw_args[raw_i].raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[
                                Int(raw_args[raw_i].raw)
                            ]
                        ):
                            is_hole = True
                    if not is_hole:
                        has_explicit = True
                if has_explicit:
                    var ga = normalize_mojo_source_default_string_pe_impl[H](
                        dm, diag, member_decl, raw_args[raw_i], depth + 1
                    )
                    ga = resolve_mojo_source_alias_refs_in_pe_impl[H](
                        dm, diag, ga, depth + 1
                    )
                    gen_args.append(ga)
                    if gi < len(m_pdecls):
                        gen_bound_d[m_pdecls[gi]] = ga
                elif not is_hole and gp_specs[gi].default_expr.is_valid():
                    var def_pe = gp_specs[gi].default_expr
                    if gi > 0:
                        var part_args = List[ParamExprId](capacity=n_gp)
                        for pj in range(gi):
                            part_args.append(gen_args[pj])
                        for _ in range(gi, n_gp):
                            part_args.append(ParamExprId.INVALID)
                        var def_repl = IndexParameterReplacer.partial(
                            ImmSpan(part_args)
                        )
                        def_pe = def_repl.replace_expr(
                            def_pe,
                            dm.arenas.param_exprs,
                            dm.arenas.types,
                            dm.arenas.origins,
                            dm.arenas.traits,
                            dm.arenas.constraints,
                            diag,
                            span,
                        )
                        if len(gen_bound_d) > 0 and def_pe.is_valid():
                            def_pe = _subst_decl_refs_in_pe_eval(
                                def_pe, gen_bound_d, dm
                            )
                    def_pe = normalize_mojo_source_default_string_pe_impl[H](
                        dm, diag, member_decl, def_pe, depth + 1
                    )
                    def_pe = resolve_mojo_source_alias_refs_in_pe_impl[H](
                        dm, diag, def_pe, depth + 1
                    )
                    gen_args.append(def_pe)
                    if gi < len(m_pdecls):
                        gen_bound_d[m_pdecls[gi]] = def_pe
                else:
                    gen_args.append(ParamExprId.INVALID)
                    if gp_specs[gi].passing != PassingKind.infer_only:
                        any_unbound = True
            if shift_inf > 0:
                for gi in range(shift_inf):
                    if (
                        not gen_args[gi].is_valid()
                        and gp_specs[gi].passing == PassingKind.infer_only
                    ):
                        for gj in range(shift_inf, n_gp):
                            var gpe = gen_args[gj]
                            if not gpe.is_valid() or Int(gpe.raw) >= len(
                                dm.arenas.param_exprs.nodes
                            ):
                                continue
                            var oid_opt: Optional[OriginId] = None
                            if case .value(gpv) = dm.arenas.param_exprs.nodes[
                                Int(gpe.raw)
                            ]:
                                oid_opt = extract_origin_from_pvalue(
                                    dm.arenas,
                                    dm.pg,
                                    dm.import_resolved_target,
                                    gpv,
                                )
                            if case .some(g_oid) = oid_opt:
                                if g_oid.is_valid() and Int(g_oid.raw) < Int(
                                    dm.arenas.origins.count()
                                ):
                                    var g_om = dm.arenas.origins.mutability_of(
                                        g_oid
                                    )
                                    var inf_mpe = ParamExprId.INVALID
                                    match g_om:
                                        case .mut():
                                            inf_mpe = (
                                                dm.arenas.param_exprs.intern(
                                                    ParamExprNode.value(
                                                        PValue.bool_val(True)
                                                    )
                                                )
                                            )
                                        case .imm():
                                            inf_mpe = (
                                                dm.arenas.param_exprs.intern(
                                                    ParamExprNode.value(
                                                        PValue.bool_val(False)
                                                    )
                                                )
                                            )
                                        case .parametric(mp_c):
                                            if mp_c.is_valid():
                                                inf_mpe = mp_c
                                    if inf_mpe.is_valid():
                                        gen_args[gi] = inf_mpe
                                        if gi < len(m_pdecls):
                                            gen_bound_d[m_pdecls[gi]] = inf_mpe
                                        break
            var repl_m = IndexParameterReplacer.partial(
                ImmSpan(gen_args)
            ) if any_unbound else IndexParameterReplacer.full(ImmSpan(gen_args))
            var sub_bt = repl_m.replace_type(
                body_c,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                diag,
                span,
            )
            if len(gen_bound_d) > 0 and sub_bt.is_valid():
                sub_bt = _subst_decl_refs_in_type_eval(sub_bt, gen_bound_d, dm)
            if not sub_bt.is_valid():
                return None
            if any_unbound:
                return dm.arenas.types.intern(
                    TypeKind.generator_type(gp_span_c, sub_bt, gt_cspan_c)
                )
            var sub_c = dm.arenas.types.resolve_canonical(sub_bt)
            for _ in range(4):
                if not sub_c.is_valid() or Int(sub_c.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    break
                if case .meta_type(mi2) = dm.arenas.types.get(sub_c).kind:
                    sub_c = dm.arenas.types.resolve_canonical(mi2)
                else:
                    break
            return sub_c
        case .struct_type(sd_r, ps_r):
            var sd_rc = sd_r
            if ps_r.is_empty():
                var raw_s = List[ParamExprId]()
                var unpacked_s = False
                if Int(arg_pe.raw) < len(dm.arenas.param_exprs.nodes):
                    if case .value(.param_list_val(_, espan)) = (
                        dm.arenas.param_exprs.nodes[Int(arg_pe.raw)]
                    ):
                        raw_s = dm.arenas.param_exprs._snapshot_args(espan)
                        unpacked_s = True
                if not unpacked_s:
                    raw_s.append(arg_pe)
                if len(raw_s) > 0:
                    return dm.arenas.types.intern(
                        TypeKind.struct_type(
                            sd_rc,
                            dm.arenas.types.intern_param_slice(ImmSpan(raw_s)),
                        )
                    )
        case _:
            pass
    return None


def resolve_mojo_source_struct_type_projection_impl[
    H: ComptimeEvalDispatch
](
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    depth: Int = 0,
) -> TypeId:
    """Evaluates `mojo_source` parameterized struct-scoped type aliases
    (`TypeKind.type_projection(CfgT[Int], Elem, INVALID)` / `CfgCond[1].Elem`)
    and normalizes `struct_extract_named` inside compound type DAGs in O(|V|) time.
    """
    if not tid.is_valid():
        return tid
    return _resolve_mojo_source_dag_iter[H](dm, diag, True, tid.raw, depth)[0]


def _subst_decl_refs_in_type_eval(
    tid: TypeId,
    d_map: Dict[DeclId, ParamExprId],
    mut dm: DeclMaterializer,
) -> TypeId:
    if not tid.is_valid() or len(d_map) == 0:
        return tid
    var hook = DeclMapSubstHook(d_map, fold_ops=True, unwrap_upcast=False)
    return TypeId(
        run_ir_transform(
            DAG_KIND_TYPE,
            tid.raw,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            hook,
        )
    )


def _subst_decl_refs_in_pe_eval(
    pid: ParamExprId,
    d_map: Dict[DeclId, ParamExprId],
    mut dm: DeclMaterializer,
) -> ParamExprId:
    if not pid.is_valid() or len(d_map) == 0:
        return pid
    var hook = DeclMapSubstHook(d_map, fold_ops=True, unwrap_upcast=False)
    return ParamExprId(
        run_ir_transform(
            DAG_KIND_PE,
            pid.raw,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            hook,
        )
    )


def _unwrap_import_decl_sa(dm: DeclMaterializer, d_in: DeclId) -> DeclId:
    var d = d_in
    for _ in range(8):
        if (
            dm.arenas.decls.is_valid_id(d)
            and dm.arenas.decls.get_entry(d).kind == DeclKind.import_decl
        ):
            if case .some(nd) = dm.import_resolved_target.get(d):
                d = nd
                continue
        break
    return d


def _is_exempt_deduce_struct(dm: DeclMaterializer, sd_in: DeclId) -> Bool:
    var sd = _unwrap_import_decl_sa(dm, sd_in)
    if not dm.arenas.decls.is_valid_id(sd):
        return True
    var sk = dm.arenas.std_symbols.kind_of_decl(sd)
    return (
        sk == StdSymbolKind.origin
        or sk == StdSymbolKind.imm_origin
        or sk == StdSymbolKind.mut_origin
        or sk == StdSymbolKind.any_origin
        or sk == StdSymbolKind.type_list
        or sk == StdSymbolKind.parameter_list
        or sk == StdSymbolKind.variadic_list
        or sk == StdSymbolKind.variadic_pack
        or sk == StdSymbolKind.simd
        or sk == StdSymbolKind.scalar
        or sk == StdSymbolKind.int_type
        or sk == StdSymbolKind.uint_type
        or sk == StdSymbolKind.bool_type
        or sk == StdSymbolKind.string
        or sk == StdSymbolKind.string_literal
        or sk == StdSymbolKind.static_string
        or sk == StdSymbolKind.dtype
    )


def _pe_is_definitely_mismatched_for_param_type(
    bpe: ParamExprId,
    param_tid: TypeId,
    dm: DeclMaterializer,
) -> Bool:
    """Returns True when explicit bound argument `bpe` is a concrete value whose
    type is definitely incompatible with `param_tid` (e.g. `123` for `y: Box[T]`).
    """
    if not bpe.is_valid() or not param_tid.is_valid():
        return False
    if Int(param_tid.raw) >= Int(dm.arenas.types.count()):
        return False
    var cur = bpe
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return False
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(iu, _) | .downcast(iu, _) | .value(
                .symbolic_param_expr(iu)
            ):
                cur = iu
            case _:
                break
    var pc = dm.arenas.types.resolve_canonical(param_tid)
    if not pc.is_valid() or Int(pc.raw) >= Int(dm.arenas.types.count()):
        return False
    var pk = dm.arenas.types.get(pc).kind
    var bnode = dm.arenas.param_exprs.nodes[Int(cur.raw)]
    if case .struct_type(psd_r, _) = pk:
        var psd = _unwrap_import_decl_sa(dm, psd_r)
        if _is_exempt_deduce_struct(dm, psd):
            return False
        match bnode:
            case (
                .value(.int_val(_, _))
                | .value(.float_val(_, _))
                | .value(.bool_val(_))
                | .value(.string_val(_))
                | .value(.dtype_val(_))
                | .value(.type_val(_))
                | .type_param(_, _)
            ):
                return True
            case .value(.struct_val(sv_t, _)):
                var svc = dm.arenas.types.resolve_canonical(sv_t)
                if svc.is_valid() and Int(svc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(asd_r, _) = dm.arenas.types.get(
                        svc
                    ).kind:
                        if _unwrap_import_decl_sa(dm, asd_r) != psd:
                            return True
            case _:
                pass
    elif case .fn_type(_, _, _, _) = pk:
        match bnode:
            case (
                .value(.int_val(_, _))
                | .value(.float_val(_, _))
                | .value(.bool_val(_))
                | .value(.string_val(_))
                | .value(.dtype_val(_))
                | .value(.struct_val(_, _))
            ):
                return True
            case .value(.type_val(tv_f)) | .type_param(tv_f, _):
                var tvc_f = dm.arenas.types.resolve_canonical(tv_f)
                if tvc_f.is_valid() and Int(tvc_f.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(tvc_f).kind:
                        case .fn_type(_, _, _, _) | .generator_type(
                            _, _, _
                        ) | .fn_literal(_, _):
                            return False
                        case _:
                            pass
                return True
            case _:
                pass
    return False


def _mark_infer_only_bound_from_param_types(
    outer_decl: DeclId,
    pdecl_list: List[DeclId],
    s_psp: SliceSpan,
    is_infer_only_slot: List[Bool],
    slot_explicitly_bound: List[Bool],
    dm: DeclMaterializer,
    outer_bound_exprs: ImmSpan[ParamExprId, _],
    n_lead_infer: Int,
) -> List[Bool]:
    """Marks `//` `infer_only` parameter slots as bound ONLY when transitively
    referenced in the declared parameter type of at least one bound explicit
    parameter whose argument is not concretely type-mismatched (e.g.
    `TypeList.values: KGENParamListType[Trait]` mentions `Trait`,
    `MyWrap3.y: Box[T]` mentions `T` when given a `Box`, while `MyWrap3[1, 123]`
    and `MyWrap3[1]` do not)."""
    var n = len(pdecl_list)
    var bound = slot_explicitly_bound.copy()
    if s_psp.is_empty() or n == 0:
        return bound^
    var sp_v = dm.arenas.types.fn_param_slice_view(s_psp)
    var decl_to_idx = Dict[DeclId, Int]()
    var sym_to_idx = Dict[UInt32, Int]()
    for i in range(n):
        decl_to_idx[pdecl_list[i]] = i
        if dm.arenas.decls.is_valid_id(pdecl_list[i]):
            var psym = dm.arenas.decls.get_entry(pdecl_list[i]).name_sym
            if psym != 0:
                sym_to_idx[psym] = i

    # Optional AST fallback for `mojo_source` structs whose param type wasn't lowered
    var ast_idx_opt: Optional[UInt32] = None
    var ast_param_type_exprs = List[ExprId]()
    if case .some(aref) = dm.decl_ast_ref.find(outer_decl):
        if dm.files.has_file(aref[0]):
            var aai = dm.files.entries[Int(aref[0].raw)].ast_idx
            if aai != 0xFFFF_FFFF and Int(aai) < len(dm.files.asts):
                if case .type_decl(tdi) = (
                    dm.files.asts[Int(aai)].get_stmt(aref[1]).kind
                ):
                    ast_idx_opt = aai
                    var td = dm.files.asts[Int(aai)].get_type_decl(tdi)
                    var apv = dm.files.asts[Int(aai)].view_params(td.params)
                    for api in range(len(apv)):
                        ast_param_type_exprs.append(apv[api].type_expr)

    var pj = min(n, len(sp_v)) - 1
    while pj >= 0:
        if bound[pj]:
            var ptid = sp_v[pj].type_id
            var b_bi = pj - n_lead_infer
            if (
                b_bi >= 0
                and b_bi < len(outer_bound_exprs)
                and _pe_is_definitely_mismatched_for_param_type(
                    outer_bound_exprs[b_bi], ptid, dm
                )
            ):
                pj -= 1
                continue
            if ptid.is_valid() and Int(ptid.raw) < Int(dm.arenas.types.count()):
                var visited = Set[UInt64]()
                var work: List[DagWorkItem] = [
                    DagWorkItem(DAG_KIND_TYPE, UInt16(0), ptid.raw, False)
                ]
                while len(work) > 0:
                    var item = work.pop()
                    if item.kind == DAG_KIND_TYPE:
                        var t_in = TypeId(item.raw_id)
                        if not t_in.is_valid() or Int(t_in.raw) >= Int(
                            dm.arenas.types.count()
                        ):
                            continue
                        var ct = dm.arenas.types.resolve_canonical(t_in)
                        if not ct.is_valid() or Int(ct.raw) >= Int(
                            dm.arenas.types.count()
                        ):
                            continue
                        var vk = dag_visit_key(
                            DAG_KIND_TYPE, item.depth, ct.raw, True
                        )
                        if vk in visited:
                            continue
                        visited.add(vk)
                        match dm.arenas.types.get(ct).kind:
                            case .param_decl_type(pd):
                                if case .some(k) = decl_to_idx.find(pd):
                                    if is_infer_only_slot[k]:
                                        bound[k] = True
                            case .param_index_type(d, idx):
                                if (
                                    d == item.depth
                                    and Int(idx) < n
                                    and is_infer_only_slot[Int(idx)]
                                ):
                                    bound[Int(idx)] = True
                            case _:
                                dag_push_type_children(
                                    ct,
                                    item.depth,
                                    dm.arenas.types,
                                    dm.arenas.constraints,
                                    work,
                                )
                    elif item.kind == DAG_KIND_PE:
                        var pid = ParamExprId(item.raw_id)
                        if not pid.is_valid() or Int(pid.raw) >= len(
                            dm.arenas.param_exprs.nodes
                        ):
                            continue
                        var vk = dag_visit_key(
                            DAG_KIND_PE, item.depth, pid.raw, True
                        )
                        if vk in visited:
                            continue
                        visited.add(vk)
                        match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
                            case .param_decl_ref(pd, _):
                                if case .some(k) = decl_to_idx.find(pd):
                                    if is_infer_only_slot[k]:
                                        bound[k] = True
                            case .param_index_ref(d, idx, _):
                                if (
                                    d == item.depth
                                    and Int(idx) < n
                                    and is_infer_only_slot[Int(idx)]
                                ):
                                    bound[Int(idx)] = True
                            case _:
                                pass
                        dag_push_pe_children(
                            pid,
                            item.depth,
                            dm.arenas.param_exprs,
                            dm.arenas.origins,
                            work,
                        )
                    elif item.kind == DAG_KIND_ORIGIN:
                        var oid = OriginId(item.raw_id)
                        if not oid.is_valid() or Int(oid.raw) >= Int(
                            dm.arenas.origins.count()
                        ):
                            continue
                        var vk = dag_visit_key(
                            DAG_KIND_ORIGIN, item.depth, oid.raw, True
                        )
                        if vk in visited:
                            continue
                        visited.add(vk)
                        match dm.arenas.origins.get(oid):
                            case .param_decl_ref(pd, _):
                                if case .some(k) = decl_to_idx.find(pd):
                                    if is_infer_only_slot[k]:
                                        bound[k] = True
                            case .param_index_ref(d, idx, _):
                                if (
                                    d == item.depth
                                    and Int(idx) < n
                                    and is_infer_only_slot[Int(idx)]
                                ):
                                    bound[Int(idx)] = True
                            case _:
                                pass
                        dag_push_origin_children(
                            oid, item.depth, dm.arenas.origins, work
                        )
                    elif item.kind == DAG_KIND_TRAIT_REF:
                        var tref = TraitRefId(item.raw_id)
                        if not tref.is_valid() or Int(tref.raw) >= Int(
                            dm.arenas.traits.count()
                        ):
                            continue
                        var vk = dag_visit_key(
                            DAG_KIND_TRAIT_REF, item.depth, tref.raw, True
                        )
                        if vk in visited:
                            continue
                        visited.add(vk)
                        dag_push_trait_ref_children(
                            tref,
                            item.depth,
                            dm.arenas.types,
                            dm.arenas.traits,
                            work,
                        )
            var pt_unres = not ptid.is_valid()
            if not pt_unres and Int(ptid.raw) < Int(dm.arenas.types.count()):
                var pt_c = dm.arenas.types.resolve_canonical(ptid)
                if pt_c.is_valid() and Int(pt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .type_type() = dm.arenas.types.get(pt_c).kind:
                        pt_unres = True
            if pt_unres and ast_idx_opt and pj < len(ast_param_type_exprs):
                var ate = ast_param_type_exprs[pj]
                if ate.is_valid():
                    ref ast = dm.files.asts[Int(ast_idx_opt.value())]
                    var ew: List[ExprId] = [ate]
                    var steps = 0
                    while len(ew) > 0 and steps < 256:
                        steps += 1
                        var cur_e = ast.unwrap_parens(ew.pop())
                        if not cur_e.is_valid():
                            continue
                        match ast.get_expr(cur_e).kind:
                            case .decl_ref(rsym, _):
                                if case .some(k) = sym_to_idx.find(rsym):
                                    if is_infer_only_slot[k]:
                                        bound[k] = True
                            case .subscript(sb, sargs):
                                ew.append(sb)
                                var sv = ast.view_call_args(sargs)
                                for si in range(len(sv)):
                                    ew.append(sv[si].value)
                            case .attr_ref(ab, _, _):
                                ew.append(ab)
                            case .binary_op(_, bl, br):
                                ew.append(bl)
                                ew.append(br)
                            case .unary_op(_, uin):
                                ew.append(uin)
                            case .tuple_lit(tsp):
                                var tv = ast.view_expr_ids(tsp)
                                for ti in range(len(tv)):
                                    ew.append(tv[ti])
                            case _:
                                pass
        pj -= 1
    return bound^


def _type_mentions_infer_only_slot(
    tid: TypeId,
    decl_to_idx: Dict[DeclId, Int],
    p_specs: List[FnParamSpec],
    n: Int,
    dm: DeclMaterializer,
) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    var visited = Set[UInt64]()
    var work: List[DagWorkItem] = [
        DagWorkItem(DAG_KIND_TYPE, UInt16(0), tid.raw, False)
    ]
    while len(work) > 0:
        var item = work.pop()
        if item.kind == DAG_KIND_TYPE:
            var t_in = TypeId(item.raw_id)
            if not t_in.is_valid() or Int(t_in.raw) >= Int(
                dm.arenas.types.count()
            ):
                continue
            var ct = dm.arenas.types.resolve_canonical(t_in)
            if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
                continue
            var vk = dag_visit_key(DAG_KIND_TYPE, item.depth, ct.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.types.get(ct).kind:
                case .param_decl_type(pd):
                    if case .some(k) = decl_to_idx.find(pd):
                        if (
                            p_specs[k].passing == PassingKind.infer_only
                            or p_specs[k].passing == PassingKind.implicit
                        ):
                            return True
                case .param_index_type(d, idx):
                    if (
                        d == item.depth
                        and Int(idx) < n
                        and (
                            p_specs[Int(idx)].passing == PassingKind.infer_only
                            or p_specs[Int(idx)].passing == PassingKind.implicit
                        )
                    ):
                        return True
                case .generator_type(gp_m, gi_m, _):
                    if gp_m.is_empty():
                        work.append(
                            DagWorkItem(
                                DAG_KIND_TYPE, item.depth, gi_m.raw, False
                            )
                        )
                    else:
                        dag_push_type_children(
                            ct,
                            item.depth,
                            dm.arenas.types,
                            dm.arenas.constraints,
                            work,
                        )
                case _:
                    dag_push_type_children(
                        ct,
                        item.depth,
                        dm.arenas.types,
                        dm.arenas.constraints,
                        work,
                    )
        elif item.kind == DAG_KIND_PE:
            var pid = ParamExprId(item.raw_id)
            if not pid.is_valid() or Int(pid.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            var vk = dag_visit_key(DAG_KIND_PE, item.depth, pid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
                case .param_decl_ref(pd, _):
                    if case .some(k) = decl_to_idx.find(pd):
                        if (
                            p_specs[k].passing == PassingKind.infer_only
                            or p_specs[k].passing == PassingKind.implicit
                        ):
                            return True
                case .param_index_ref(d, idx, _):
                    if (
                        d == item.depth
                        and Int(idx) < n
                        and (
                            p_specs[Int(idx)].passing == PassingKind.infer_only
                            or p_specs[Int(idx)].passing == PassingKind.implicit
                        )
                    ):
                        return True
                case _:
                    pass
            dag_push_pe_children(
                pid, item.depth, dm.arenas.param_exprs, dm.arenas.origins, work
            )
        elif item.kind == DAG_KIND_ORIGIN:
            var oid = OriginId(item.raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(
                dm.arenas.origins.count()
            ):
                continue
            var vk = dag_visit_key(DAG_KIND_ORIGIN, item.depth, oid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.origins.get(oid):
                case .param_decl_ref(pd, _):
                    if case .some(k) = decl_to_idx.find(pd):
                        if (
                            p_specs[k].passing == PassingKind.infer_only
                            or p_specs[k].passing == PassingKind.implicit
                        ):
                            return True
                case .param_index_ref(d, idx, _):
                    if (
                        d == item.depth
                        and Int(idx) < n
                        and (
                            p_specs[Int(idx)].passing == PassingKind.infer_only
                            or p_specs[Int(idx)].passing == PassingKind.implicit
                        )
                    ):
                        return True
                case _:
                    pass
            dag_push_origin_children(oid, item.depth, dm.arenas.origins, work)
        elif item.kind == DAG_KIND_TRAIT_REF:
            var tref = TraitRefId(item.raw_id)
            if not tref.is_valid() or Int(tref.raw) >= Int(
                dm.arenas.traits.count()
            ):
                continue
            var vk = dag_visit_key(
                DAG_KIND_TRAIT_REF, item.depth, tref.raw, True
            )
            if vk in visited:
                continue
            visited.add(vk)
            dag_push_trait_ref_children(
                tref, item.depth, dm.arenas.types, dm.arenas.traits, work
            )
    return False


def _ct_is_never_type_sa(tid: TypeId, dm: DeclMaterializer) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .never_type():
            return True
        case .mlir_deferred_type(dsym):
            return (
                StdSymbols.classify_sym(dsym, dm.arenas.interner)[0]
                == StdSymbolKind.never
            )
        case .struct_type(sd_r, _):
            var sd = _unwrap_import_decl_sa(dm, sd_r)
            if dm.arenas.std_symbols.is_kind(sd, StdSymbolKind.never):
                return True
        case _:
            pass
    return False


def _ct_normalize_default_error_type_sa(
    tid: TypeId, mut dm: DeclMaterializer, mut diag: DiagnosticEngine
) -> TypeId:
    """Resolves bare `raises` (`TypeId.INVALID` or `mlir_deferred_type("Error")`)
    to `std.Error` (strictly `dm.is_std_package_decl`-gated), falling back to
    `mlir_deferred_type("Error")` when prebuilt `std` is disabled."""
    var is_default_err = False
    var ct = TypeId.INVALID
    if not tid.is_valid():
        is_default_err = True
    elif Int(tid.raw) < Int(dm.arenas.types.count()):
        ct = dm.arenas.types.resolve_canonical(tid)
        if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
            if case .mlir_deferred_type(esym) = dm.arenas.types.get(ct).kind:
                if (
                    StdSymbols.classify_sym(esym, dm.arenas.interner)[0]
                    == StdSymbolKind.error
                ):
                    is_default_err = True
    if is_default_err:
        if dm.arenas.std_symbols.meta.error_tid.is_valid():
            return dm.arenas.std_symbols.meta.error_tid
        if dm.arenas.std_symbols.meta.error_decl.is_valid():
            return dm.arenas.types.intern(
                TypeKind.struct_type(
                    dm.arenas.std_symbols.meta.error_decl, SliceSpan.EMPTY
                )
            )
        var esym = dm.arenas.interner.intern(
            StdSymbols.canonical_name(StdSymbolKind.error)
        )
        var hits = dm.lookup_prelude_symbol(diag, esym)
        for i in range(len(hits)):
            var hd = _unwrap_import_decl_sa(dm, hits[i])
            if (
                dm.arenas.decls.is_valid_id(hd)
                and dm.is_std_package_decl(hd)
                and dm.arenas.decls.get_entry(hd).kind == DeclKind.struct_decl
            ):
                return dm.arenas.types.intern(
                    TypeKind.struct_type(hd, SliceSpan.EMPTY)
                )
        return dm.arenas.types.intern(TypeKind.mlir_deferred_type(esym))
    return ct if ct.is_valid() else tid


def _ct_specialize_gen_fn_sig_type(
    gd: DeclId,
    g_psp: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_site: FileSpan,
) -> TypeId:
    """Specializes a `generator_val(gd, g_psp)` function signature using
    `dm.arenas.param_exprs._snapshot_args(g_psp)` and strips bound `fn_type`
    parameter specs so concrete specialized functions match non-generic `def(...)`.
    """
    if not dm.arenas.decls.is_valid_id(gd):
        return TypeId.INVALID
    if not dm.arenas.decls.has_signature(gd) and not dm.active_decls.contains(
        gd
    ):
        try:
            _ = dm.resolve_decl_signature(diag, gd, call_site)
        except:
            pass
    if not dm.arenas.decls.has_signature(gd):
        return TypeId.INVALID
    var g_sig_t = dm.arenas.decls.get_signature(gd).type_id
    if g_psp.is_empty() or not g_sig_t.is_valid():
        return g_sig_t
    var gpv = dm.arenas.param_exprs._snapshot_args(g_psp)
    var outer_info = _extract_leading_outer_struct_gen_info(
        dm, diag, gd, gpv, call_site
    )
    var g_dmap = Dict[DeclId, ParamExprId]()
    var outer_pds = List[DeclId]()
    var outer_pes = List[ParamExprId]()
    var pv_offset = 0
    if outer_info[0]:
        pv_offset = 1
        var osd = outer_info[1]
        var opspan = outer_info[2]
        if not dm.arenas.decls.has_signature(
            osd
        ) and not dm.active_decls.contains(osd):
            try:
                _ = dm.resolve_decl_signature(diag, osd, call_site)
            except:
                pass
        if dm.arenas.decls.has_signature(osd) and not opspan.is_empty():
            var o_pds_v = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(osd).param_decls
            )
            var o_pv = dm.arenas.types.param_slice_view(opspan)
            var n_o = min(len(o_pds_v), len(o_pv))
            for oi in range(len(o_pds_v)):
                outer_pds.append(o_pds_v[oi])
            for oi in range(n_o):
                g_dmap[o_pds_v[oi]] = o_pv[oi]
            for oi in range(len(o_pv)):
                outer_pes.append(o_pv[oi])
    var g_pds_v = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(gd).param_decls
    )
    var g_pds = List[DeclId](capacity=len(g_pds_v))
    for i in range(len(g_pds_v)):
        g_pds.append(g_pds_v[i])
    var g_sc = dm.arenas.types.resolve_canonical(g_sig_t)
    var f_psp_specs = List[FnParamSpec]()
    var g_inner = g_sig_t
    var is_fn_with_params = False
    var fn_asp = SliceSpan.EMPTY
    var fn_ret = TypeId.INVALID
    var fn_midx: UInt32 = 0
    if g_sc.is_valid() and Int(g_sc.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(g_sc).kind:
            case .generator_type(gp_sp, g_bt, _):
                g_inner = g_bt
                var fpv = dm.arenas.types.fn_param_slice_view(gp_sp)
                for fi in range(len(fpv)):
                    f_psp_specs.append(fpv[fi])
            case .fn_type(f_psp, f_asp, f_ret, f_midx):
                if not f_psp.is_empty():
                    is_fn_with_params = True
                    fn_asp = f_asp
                    fn_ret = f_ret
                    fn_midx = f_midx
                    var fpv = dm.arenas.types.fn_param_slice_view(f_psp)
                    for fi in range(len(fpv)):
                        f_psp_specs.append(fpv[fi])
            case _:
                pass
    var fn_gpv_len = len(gpv) - pv_offset
    var n_slots = max(fn_gpv_len, len(f_psp_specs))
    var g_pes = List[ParamExprId](capacity=n_slots)
    var g_has_unb = False
    for gi in range(n_slots):
        if gi < fn_gpv_len:
            var src_pe = gpv[gi + pv_offset]
            var g_ell = False
            if src_pe.is_valid() and Int(src_pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                    Int(src_pe.raw)
                ]:
                    g_ell = True
            if src_pe.is_valid() and not g_ell:
                var eff_pe = src_pe
                if len(g_dmap) > 0:
                    eff_pe = _subst_decl_refs_in_pe_eval(eff_pe, g_dmap, dm)
                if len(g_pes) > 0:
                    var d_repl = IndexParameterReplacer.partial(ImmSpan(g_pes))
                    eff_pe = d_repl.replace_expr(
                        eff_pe,
                        dm.arenas.param_exprs,
                        dm.arenas.types,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        diag,
                        call_site,
                    )
                g_pes.append(eff_pe)
                if gi < len(g_pds):
                    g_dmap[g_pds[gi]] = eff_pe
            else:
                g_pes.append(ParamExprId.INVALID)
                g_has_unb = True
        elif (
            gi < len(f_psp_specs)
            and f_psp_specs[gi].has_default
            and f_psp_specs[gi].default_expr.is_valid()
        ):
            var def_pe = f_psp_specs[gi].default_expr
            if len(g_dmap) > 0:
                def_pe = _subst_decl_refs_in_pe_eval(def_pe, g_dmap, dm)
            if len(g_pes) > 0:
                var d_repl = IndexParameterReplacer.partial(ImmSpan(g_pes))
                def_pe = d_repl.replace_expr(
                    def_pe,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    diag,
                    call_site,
                )
            g_pes.append(def_pe)
            if gi < len(g_pds):
                g_dmap[g_pds[gi]] = def_pe
        else:
            g_pes.append(ParamExprId.INVALID)
            g_has_unb = True
    if is_fn_with_params and not g_has_unb:
        g_inner = dm.arenas.types.intern(
            TypeKind.fn_type(SliceSpan.EMPTY, fn_asp, fn_ret, fn_midx)
        )
    var out_t = g_inner
    if len(outer_pds) > 0 and out_t.is_valid():
        var o_idx_hook = IndexToDeclHook(
            ImmSpan(outer_pds), target_depth=0, track_depth=True
        )
        out_t = run_ir_transform_type(
            out_t,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            o_idx_hook,
        )
    if len(g_pes) > 0:
        var g_repl = IndexParameterReplacer.partial(
            ImmSpan(g_pes)
        ) if g_has_unb else IndexParameterReplacer.full(ImmSpan(g_pes))
        out_t = g_repl.replace_type(
            out_t,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            diag,
            call_site,
        )
    elif (
        len(outer_pes) > 0
        and dm.arenas.decls.get_entry(gd).source_kind
        != DeclOriginSource.mojo_source
    ):
        var o_repl = IndexParameterReplacer.partial(ImmSpan(outer_pes))
        out_t = o_repl.replace_type(
            out_t,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            diag,
            call_site,
        )
    if len(g_dmap) > 0 and out_t.is_valid():
        out_t = _subst_decl_refs_in_type_eval(out_t, g_dmap, dm)
    return out_t


def pe_is_variadic_pack_node(dm: DeclMaterializer, pe: ParamExprId) -> Bool:
    """Returns True if `pe` unwraps to `.unpacked`, `.param_list_val`,
    `.param_list_concat`, or a `std.TypeList`/`std.ParameterList` `struct_val`.
    """
    var cur = pe
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return False
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(iu, _) | .downcast(iu, _) | .value(
                .symbolic_param_expr(iu)
            ):
                cur = iu
            case _:
                break
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case (
            .unpacked(_)
            | .value(.param_list_val(_, _))
            | .param_list_concat(_, _)
        ):
            return True
        case .value(.struct_val(sv_tid, _)):
            var svc = dm.arenas.types.resolve_canonical(sv_tid)
            if svc.is_valid() and Int(svc.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(sv_sd_r, _) = dm.arenas.types.get(
                    svc
                ).kind:
                    var sv_sd = _unwrap_import_decl_sa(dm, sv_sd_r)
                    var sv_sk = dm.arenas.std_symbols.kind_of_decl(sv_sd)
                    return (
                        sv_sk == StdSymbolKind.type_list
                        or sv_sk == StdSymbolKind.parameter_list
                    )
            return False
        case _:
            return False


def _struct_decl_param_specs_span_sa(
    dm: DeclMaterializer, sd: DeclId
) -> SliceSpan:
    var psp = dm.arenas.decls.get_param_specs(sd)
    if not psp.is_empty():
        return psp
    if not dm.arenas.decls.has_signature(sd):
        return SliceSpan.EMPTY
    var st = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(sd).type_id
    )
    if not st.is_valid() or Int(st.raw) >= Int(dm.arenas.types.count()):
        return SliceSpan.EMPTY
    match dm.arenas.types.get(st).kind:
        case .type_signature(ps) | .generator_type(ps, _, _) | .fn_type(
            ps, _, _, _
        ):
            return ps
        case _:
            return SliceSpan.EMPTY


def struct_decl_has_variadic_param(dm: DeclMaterializer, sd: DeclId) -> Bool:
    """Returns True if `sd` declares a variadic parameter (`*Ts` / `*vals`) or
    is `std.Tuple` / `std.Variant` / `std.TypeList` / `std.ParameterList`."""
    if not dm.arenas.decls.is_valid_id(sd):
        return False
    var sk = dm.arenas.std_symbols.kind_of_decl(sd)
    if (
        sk == StdSymbolKind.tuple
        or sk == StdSymbolKind.variant
        or sk == StdSymbolKind.type_list
        or sk == StdSymbolKind.parameter_list
    ):
        return True
    var psp = _struct_decl_param_specs_span_sa(dm, sd)
    if psp.is_empty():
        return False
    var pv = dm.arenas.types.fn_param_slice_view(psp)
    for i in range(len(pv)):
        if (
            pv[i].passing == PassingKind.variadic_types
            or pv[i].passing == PassingKind.variadic_vals
        ):
            return True
    return False


def _pe_unwrap_cast_sym_sa(
    dm: DeclMaterializer, pe: ParamExprId
) -> ParamExprId:
    var cur = pe
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            break
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(iu, _) | .downcast(iu, _) | .value(
                .symbolic_param_expr(iu)
            ):
                cur = iu
            case _:
                break
    return cur


def _pe_is_ellipsis_sa(dm: DeclMaterializer, pe: ParamExprId) -> Bool:
    var cur = _pe_unwrap_cast_sym_sa(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        return True
    return False


def _pe_std_typelist_or_paramlist_decl_sa(
    dm: DeclMaterializer, pe: ParamExprId
) -> DeclId:
    var cur = _pe_unwrap_cast_sym_sa(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return DeclId.INVALID
    if case .value(.struct_val(sv_tid, _)) = dm.arenas.param_exprs.nodes[
        Int(cur.raw)
    ]:
        var svc = dm.arenas.types.resolve_canonical(sv_tid)
        if svc.is_valid() and Int(svc.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(sv_sd_r, _) = dm.arenas.types.get(svc).kind:
                var sv_sd = _unwrap_import_decl_sa(dm, sv_sd_r)
                var sv_sk = dm.arenas.std_symbols.kind_of_decl(sv_sd)
                if (
                    sv_sk == StdSymbolKind.type_list
                    or sv_sk == StdSymbolKind.parameter_list
                ):
                    return sv_sd
    return DeclId.INVALID


def struct_decl_variadic_prefix_info(
    dm: DeclMaterializer, sd: DeclId
) -> Tuple[Bool, Int, Int]:
    """Returns `(is_variadic, variadic_idx, n_fixed_non_infer)` for `sd`.
    Returns `(False, -1, 0)` for non-variadic structs (including structs with
    fixed `TypeList`/`ParameterList` parameters like `TwoTL[A, B]`).
    Returns `(True, 0, 0)` for `std.Tuple` and `std.Variant`.
    """
    if not dm.arenas.decls.is_valid_id(sd):
        return (False, -1, 0)
    var sk = dm.arenas.std_symbols.kind_of_decl(sd)
    if sk == StdSymbolKind.tuple or sk == StdSymbolKind.variant:
        return (True, 0, 0)
    if sk == StdSymbolKind.type_list or sk == StdSymbolKind.parameter_list:
        return (False, -1, 0)
    var psp = _struct_decl_param_specs_span_sa(dm, sd)
    if psp.is_empty():
        return (False, -1, 0)
    var pv = dm.arenas.types.fn_param_slice_view(psp)
    var n_fixed = 0
    for i in range(len(pv)):
        if (
            pv[i].passing == PassingKind.variadic_types
            or pv[i].passing == PassingKind.variadic_vals
        ):
            return (True, i, n_fixed)
        if pv[i].passing != PassingKind.infer_only:
            n_fixed += 1
    return (False, -1, 0)


def split_variadic_struct_pes_for_decl(
    dm: DeclMaterializer,
    sd: DeclId,
    raw_a: List[ParamExprId],
    raw_b: List[ParamExprId],
    keep_fixed_if_symbolic_tail: Bool = False,
) -> Tuple[Bool, List[ParamExprId], List[ParamExprId], Bool]:
    """Aligns parameter lists of a variadic struct `sd` while strictly preserving
    boundaries between fixed leading parameters and the variadic tail.
    Returns `(handled, aligned_a, aligned_b, length_mismatch)`.
    Non-variadic structs (e.g. `TwoTL[A, B]`, `TwoPL[A, B]`) return `handled=False`
    so callers compare parameters slot-by-slot instead of cross-flattening.
    """
    var vinfo = struct_decl_variadic_prefix_info(dm, sd)
    if not vinfo[0]:
        var sk_v = dm.arenas.std_symbols.kind_of_decl(sd)
        if (
            sk_v == StdSymbolKind.type_list
            or sk_v == StdSymbolKind.parameter_list
        ) and len(raw_a) != len(raw_b):
            if (
                len(raw_a) >= 1
                and len(raw_b) >= 1
                and pe_is_variadic_pack_node(dm, raw_a[len(raw_a) - 1])
                and pe_is_variadic_pack_node(dm, raw_b[len(raw_b) - 1])
            ):
                var pa_only: List[ParamExprId] = [raw_a[len(raw_a) - 1]]
                var pb_only: List[ParamExprId] = [raw_b[len(raw_b) - 1]]
                return (True, pa_only^, pb_only^, False)
        return (False, List[ParamExprId](), List[ParamExprId](), False)

    var v_idx = vinfo[1]
    var n_fixed = vinfo[2]
    if n_fixed == 0:
        var use_a = raw_a.copy()
        var use_b = raw_b.copy()
        if v_idx <= 1:
            if (
                len(use_a) == 2
                and pe_is_variadic_pack_node(dm, use_a[0])
                and pe_is_variadic_pack_node(dm, use_a[1])
            ):
                use_a = [use_a[1]]
            if (
                len(use_b) == 2
                and pe_is_variadic_pack_node(dm, use_b[0])
                and pe_is_variadic_pack_node(dm, use_b[1])
            ):
                use_b = [use_b[1]]
        var fl_a = flatten_variadic_struct_pes(dm, use_a)
        var fl_b = flatten_variadic_struct_pes(dm, use_b)
        if fl_a[1] or fl_b[1]:
            return (False, List[ParamExprId](), List[ParamExprId](), False)
        if len(fl_a[0]) != len(fl_b[0]):
            return (True, List[ParamExprId](), List[ParamExprId](), True)
        return (True, fl_a[0].copy(), fl_b[0].copy(), False)

    var n_infer_before = v_idx - n_fixed
    var a_start = 0
    var b_start = 0
    if n_infer_before > 0:
        while (
            a_start < n_infer_before
            and a_start < len(raw_a)
            and _pe_is_ellipsis_sa(dm, raw_a[a_start])
        ):
            a_start += 1
        while (
            b_start < n_infer_before
            and b_start < len(raw_b)
            and _pe_is_ellipsis_sa(dm, raw_b[b_start])
        ):
            b_start += 1
    var prefix_len = v_idx if (a_start == 0 and b_start == 0) else n_fixed
    if len(raw_a) - a_start < prefix_len or len(raw_b) - b_start < prefix_len:
        return (False, List[ParamExprId](), List[ParamExprId](), False)

    var a_fixed = List[ParamExprId](capacity=prefix_len)
    var b_fixed = List[ParamExprId](capacity=prefix_len)
    for fi in range(prefix_len):
        a_fixed.append(raw_a[a_start + fi])
        b_fixed.append(raw_b[b_start + fi])

    var a_tail_raw = List[ParamExprId](
        capacity=max(0, len(raw_a) - a_start - prefix_len)
    )
    for ti in range(a_start + prefix_len, len(raw_a)):
        a_tail_raw.append(raw_a[ti])
    var b_tail_raw = List[ParamExprId](
        capacity=max(0, len(raw_b) - b_start - prefix_len)
    )
    for ti in range(b_start + prefix_len, len(raw_b)):
        b_tail_raw.append(raw_b[ti])

    var fl_a_tail = flatten_variadic_struct_pes(dm, a_tail_raw)
    var fl_b_tail = flatten_variadic_struct_pes(dm, b_tail_raw)
    if fl_a_tail[1] or fl_b_tail[1]:
        if keep_fixed_if_symbolic_tail:
            return (True, a_fixed^, b_fixed^, False)
        return (False, List[ParamExprId](), List[ParamExprId](), False)
    if len(fl_a_tail[0]) != len(fl_b_tail[0]):
        return (True, List[ParamExprId](), List[ParamExprId](), True)

    var out_a = List[ParamExprId](capacity=len(a_fixed) + len(fl_a_tail[0]))
    var out_b = List[ParamExprId](capacity=len(b_fixed) + len(fl_b_tail[0]))
    for fi in range(len(a_fixed)):
        out_a.append(a_fixed[fi])
        out_b.append(b_fixed[fi])
    for ti in range(len(fl_a_tail[0])):
        out_a.append(fl_a_tail[0][ti])
        out_b.append(fl_b_tail[0][ti])
    return (True, out_a^, out_b^, False)


def flatten_variadic_struct_pes(
    dm: DeclMaterializer, raw_pes: List[ParamExprId]
) -> Tuple[List[ParamExprId], Bool]:
    """Iterative O(|V|) flattener for concrete variadic struct parameter lists
    (`.unpacked`, `.param_list_val`, `.param_list_concat`, `std.TypeList`).
    Returns `(flat_pes, has_symbolic_pack)`."""
    var work = List[Tuple[ParamExprId, Bool]]()
    var start_idx = 0
    if len(raw_pes) == 2 and pe_is_variadic_pack_node(dm, raw_pes[1]):
        var p0 = raw_pes[0]
        for _ in range(4):
            if not p0.is_valid() or Int(p0.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                break
            match dm.arenas.param_exprs.nodes[Int(p0.raw)]:
                case .upcast(iu, _) | .downcast(iu, _) | .value(
                    .symbolic_param_expr(iu)
                ):
                    p0 = iu
                case _:
                    break
        if p0.is_valid() and Int(p0.raw) < len(dm.arenas.param_exprs.nodes):
            if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                Int(p0.raw)
            ]:
                start_idx = 1
    for i in range(len(raw_pes) - 1, start_idx - 1, -1):
        work.append((raw_pes[i], False))
    var out = List[ParamExprId]()
    var has_sym = False
    var steps = 0
    while len(work) > 0 and steps < 4096:
        steps += 1
        var item = work.pop()
        var cur = item[0]
        var in_pack = item[1]
        for _ in range(4):
            if not cur.is_valid() or Int(cur.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                break
            match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
                case .upcast(iu, _) | .downcast(iu, _) | .value(
                    .symbolic_param_expr(iu)
                ):
                    cur = iu
                case _:
                    break
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            has_sym = True
            continue
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .unpacked(iu):
                work.append((iu, True))
            case .value(.param_list_val(_, lspan)):
                var lvs = dm.arenas.param_exprs._snapshot_args(lspan)
                for li in range(len(lvs) - 1, -1, -1):
                    work.append((lvs[li], False))
            case .param_list_concat(cspan, _):
                var cvs = dm.arenas.param_exprs._snapshot_args(cspan)
                for ci in range(len(cvs) - 1, -1, -1):
                    work.append((cvs[ci], True))
            case .value(.struct_val(sv_tid, _)):
                var expanded_tl = False
                var svc = dm.arenas.types.resolve_canonical(sv_tid)
                if svc.is_valid() and Int(svc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(sv_sd_r, sv_ps) = dm.arenas.types.get(
                        svc
                    ).kind:
                        var sv_sd = _unwrap_import_decl_sa(dm, sv_sd_r)
                        var sv_sk = dm.arenas.std_symbols.kind_of_decl(sv_sd)
                        if (
                            sv_sk == StdSymbolKind.type_list
                            or sv_sk == StdSymbolKind.parameter_list
                        ):
                            var sv_pv = dm.arenas.types.param_slice_view(sv_ps)
                            for svi in range(len(sv_pv) - 1, -1, -1):
                                if pe_is_variadic_pack_node(dm, sv_pv[svi]):
                                    work.append((sv_pv[svi], True))
                                    expanded_tl = True
                            if not expanded_tl and len(sv_pv) > 0:
                                var tail_pe = _pe_unwrap_cast_sym_sa(
                                    dm, sv_pv[len(sv_pv) - 1]
                                )
                                if tail_pe.is_valid() and Int(
                                    tail_pe.raw
                                ) < len(dm.arenas.param_exprs.nodes):
                                    match dm.arenas.param_exprs.nodes[
                                        Int(tail_pe.raw)
                                    ]:
                                        case (
                                            .value(.ellipsis_val())
                                            | .param_decl_ref(_, _)
                                            | .param_index_ref(_, _, _)
                                            | .param_op(_, _, _)
                                            | .apply(_, _, _)
                                            | .param_list_tabulate(_, _, _)
                                            | .param_list_reduce(_, _, _, _)
                                        ):
                                            has_sym = True
                                            expanded_tl = True
                                        case _:
                                            pass
                if not expanded_tl:
                    out.append(cur)
            case .param_decl_ref(_, ptid) | .param_index_ref(_, _, ptid):
                var is_pl_t = False
                var pc = dm.arenas.types.resolve_canonical(ptid)
                if pc.is_valid() and Int(pc.raw) < Int(dm.arenas.types.count()):
                    if case .param_list_type(_) = dm.arenas.types.get(pc).kind:
                        is_pl_t = True
                if in_pack or is_pl_t:
                    has_sym = True
                else:
                    out.append(cur)
            case .value(.ellipsis_val()):
                has_sym = True
            case (
                .param_op(_, _, _)
                | .apply(_, _, _)
                | .param_list_tabulate(_, _, _)
                | .param_list_reduce(_, _, _, _)
            ):
                if in_pack:
                    has_sym = True
                else:
                    out.append(cur)
            case _:
                out.append(cur)
    if len(work) > 0:
        has_sym = True
    return (out^, has_sym)


def _ct_deduced_types_conflict(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    t1_in: TypeId,
    t2_in: TypeId,
    pe1_in: ParamExprId = ParamExprId.INVALID,
    pe2_in: ParamExprId = ParamExprId.INVALID,
) -> Bool:
    """Iterative O(|V|) DAG-memoized structural disjointness check for two
    deduced types or parameter expressions on the same `//` `infer_only` slot.
    """
    var work = List[Tuple[TypeId, TypeId]]()
    if t1_in.is_valid() or t2_in.is_valid():
        work.append((t1_in, t2_in))
    var pe_work = List[Tuple[ParamExprId, ParamExprId]]()
    if pe1_in.is_valid() and pe2_in.is_valid():
        pe_work.append((pe1_in, pe2_in))
    var seen = Set[UInt64]()
    var seen_pe = Set[UInt64]()
    var steps = 0
    while (len(work) > 0 or len(pe_work) > 0) and steps < 4096:
        steps += 1
        if len(work) > 0:
            var pair = work.pop()
            if not pair[0].is_valid() or not pair[1].is_valid():
                continue
            if Int(pair[0].raw) >= Int(dm.arenas.types.count()) or Int(
                pair[1].raw
            ) >= Int(dm.arenas.types.count()):
                continue
            var c1 = dm.arenas.types.resolve_canonical(pair[0])
            var c2 = dm.arenas.types.resolve_canonical(pair[1])
            if c1 == c2:
                continue
            if not c1.is_valid() or not c2.is_valid():
                continue
            var vk = (UInt64(c1.raw) << 32) | UInt64(c2.raw)
            if vk in seen:
                continue
            seen.add(vk)
            var k1 = dm.arenas.types.get(c1).kind
            var k2 = dm.arenas.types.get(c2).kind
            match (k1, k2):
                case (.struct_type(sd1_r, p1), .struct_type(sd2_r, p2)):
                    var sd1 = _unwrap_import_decl_sa(dm, sd1_r)
                    var sd2 = _unwrap_import_decl_sa(dm, sd2_r)
                    if sd1 != sd2:
                        return True
                    var pv1 = dm.arenas.types.param_slice_view(p1)
                    var pv2 = dm.arenas.types.param_slice_view(p2)
                    var raw1 = List[ParamExprId](capacity=len(pv1))
                    for i in range(len(pv1)):
                        raw1.append(pv1[i])
                    var raw2 = List[ParamExprId](capacity=len(pv2))
                    for i in range(len(pv2)):
                        raw2.append(pv2[i])
                    var spl = split_variadic_struct_pes_for_decl(
                        dm,
                        sd1,
                        raw1,
                        raw2,
                        keep_fixed_if_symbolic_tail=True,
                    )
                    if spl[0]:
                        if spl[3]:
                            return True
                        for i in range(len(spl[1])):
                            var ai_s = spl[1][i]
                            var bi_s = spl[2][i]
                            if ai_s != bi_s:
                                pe_work.append((ai_s, bi_s))
                    elif len(raw1) == len(raw2):
                        for i in range(len(raw1)):
                            if raw1[i] != raw2[i]:
                                pe_work.append((raw1[i], raw2[i]))
                case (.tuple_type(ts1), .tuple_type(ts2)):
                    var v1 = dm.arenas.types.type_slice_view(ts1)
                    var v2 = dm.arenas.types.type_slice_view(ts2)
                    if len(v1) != len(v2):
                        return True
                    for i in range(len(v1)):
                        work.append((v1[i], v2[i]))
                case (
                    .fn_type(fp1, fa1, fr1, fm1),
                    .fn_type(fp2, fa2, fr2, fm2),
                ):
                    if fp1.is_empty() and fp2.is_empty():
                        if dm.arenas.types.has_fn_metadata(
                            fm1
                        ) and dm.arenas.types.has_fn_metadata(fm2):
                            var m1 = dm.arenas.types.fn_metadata(fm1)
                            var m2 = dm.arenas.types.fn_metadata(fm2)
                            if m1.is_thin != m2.is_thin or (
                                m1.is_async != m2.is_async
                            ):
                                return True
                            var r1_b = m1.is_raising and not (
                                _ct_is_never_type_sa(m1.error_type, dm)
                            )
                            var r2_b = m2.is_raising and not (
                                _ct_is_never_type_sa(m2.error_type, dm)
                            )
                            if r1_b != r2_b:
                                return True
                            if r1_b and r2_b:
                                var e1 = _ct_normalize_default_error_type_sa(
                                    m1.error_type, dm, diag
                                )
                                var e2 = _ct_normalize_default_error_type_sa(
                                    m2.error_type, dm, diag
                                )
                                if e1.is_valid() and e2.is_valid():
                                    work.append((e1, e2))
                        var av1 = dm.arenas.types.fn_param_slice_view(fa1)
                        var av2 = dm.arenas.types.fn_param_slice_view(fa2)
                        var eff1 = List[FnParamSpec](capacity=len(av1))
                        var eff2 = List[FnParamSpec](capacity=len(av2))
                        for fi in range(len(av1)):
                            if (
                                av1[fi].name_sym
                                != StringInterner.SYM_ERROR_FIELD
                                and av1[fi].name_sym
                                != StringInterner.SYM_RESULT_FIELD
                            ):
                                eff1.append(av1[fi])
                        for fi in range(len(av2)):
                            if (
                                av2[fi].name_sym
                                != StringInterner.SYM_ERROR_FIELD
                                and av2[fi].name_sym
                                != StringInterner.SYM_RESULT_FIELD
                            ):
                                eff2.append(av2[fi])
                        if len(eff1) != len(eff2):
                            return True
                        for fi in range(len(eff1)):
                            if eff1[fi].convention != eff2[fi].convention:
                                return True
                            var ft1 = dm.arenas.types.resolve_canonical(
                                eff1[fi].type_id
                            )
                            var ft2 = dm.arenas.types.resolve_canonical(
                                eff2[fi].type_id
                            )
                            if (
                                eff1[fi].convention != ArgConvention.ref_arg
                                and ft1.is_valid()
                                and Int(ft1.raw) < Int(dm.arenas.types.count())
                            ):
                                if case .ref_type(
                                    ri, _, _
                                ) = dm.arenas.types.get(ft1).kind:
                                    ft1 = ri
                            if (
                                eff2[fi].convention != ArgConvention.ref_arg
                                and ft2.is_valid()
                                and Int(ft2.raw) < Int(dm.arenas.types.count())
                            ):
                                if case .ref_type(
                                    ri, _, _
                                ) = dm.arenas.types.get(ft2).kind:
                                    ft2 = ri
                            work.append((ft1, ft2))
                        work.append((fr1, fr2))
                case (.meta_type(i1), .meta_type(i2)) | (
                    .param_list_type(i1),
                    .param_list_type(i2),
                ):
                    work.append((i1, i2))
                case (
                    .pointer_type(i1, a1, n1),
                    .pointer_type(i2, a2, n2),
                ):
                    if a1 != a2 or n1 != n2:
                        return True
                    work.append((i1, i2))
                case (.ref_type(i1, _, a1), .ref_type(i2, _, a2)):
                    if a1 != a2:
                        return True
                    work.append((i1, i2))
                case (.simd_type(dt1, sz1), .simd_type(dt2, sz2)):
                    pe_work.append((dt1, dt2))
                    pe_work.append((sz1, sz2))
                case (.struct_type(sd_r, psp), .tuple_type(ts)):
                    var sd = _unwrap_import_decl_sa(dm, sd_r)
                    if dm.arenas.std_symbols.is_kind(sd, StdSymbolKind.tuple):
                        var pv = dm.arenas.types.param_slice_view(psp)
                        var raw = List[ParamExprId](capacity=len(pv))
                        for i in range(len(pv)):
                            raw.append(pv[i])
                        var fl = flatten_variadic_struct_pes(dm, raw)
                        var tv = dm.arenas.types.type_slice_view(ts)
                        if not fl[1]:
                            if len(fl[0]) != len(tv):
                                return True
                            for i in range(len(tv)):
                                pe_work.append(
                                    (
                                        fl[0][i],
                                        dm.arenas.param_exprs.make_type(tv[i]),
                                    )
                                )
                    else:
                        return True
                case (.tuple_type(ts), .struct_type(sd_r, psp)):
                    var sd = _unwrap_import_decl_sa(dm, sd_r)
                    if dm.arenas.std_symbols.is_kind(sd, StdSymbolKind.tuple):
                        var pv = dm.arenas.types.param_slice_view(psp)
                        var raw = List[ParamExprId](capacity=len(pv))
                        for i in range(len(pv)):
                            raw.append(pv[i])
                        var fl = flatten_variadic_struct_pes(dm, raw)
                        var tv = dm.arenas.types.type_slice_view(ts)
                        if not fl[1]:
                            if len(fl[0]) != len(tv):
                                return True
                            for i in range(len(tv)):
                                pe_work.append(
                                    (
                                        dm.arenas.param_exprs.make_type(tv[i]),
                                        fl[0][i],
                                    )
                                )
                    else:
                        return True
                case (.struct_type(sd_r, psp), .none_type()) | (
                    .none_type(),
                    .struct_type(sd_r, psp),
                ):
                    var sd = _unwrap_import_decl_sa(dm, sd_r)
                    var is_std_none = psp.is_empty() and (
                        dm.arenas.std_symbols.is_kind(
                            sd, StdSymbolKind.none_type
                        )
                    )
                    if not is_std_none:
                        return True
                case (
                    (.struct_type(_, _), .fn_type(_, _, _, _))
                    | (.fn_type(_, _, _, _), .struct_type(_, _))
                    | (.tuple_type(_), .fn_type(_, _, _, _))
                    | (.fn_type(_, _, _, _), .tuple_type(_))
                    | (.tuple_type(_), .none_type())
                    | (.none_type(), .tuple_type(_))
                    | (.fn_type(_, _, _, _), .none_type())
                    | (.none_type(), .fn_type(_, _, _, _))
                    | (.simd_type(_, _), .none_type())
                    | (.none_type(), .simd_type(_, _))
                    | (.pointer_type(_, _, _), .none_type())
                    | (.none_type(), .pointer_type(_, _, _))
                    | (.ref_type(_, _, _), .none_type())
                    | (.none_type(), .ref_type(_, _, _))
                ):
                    return True
                case _:
                    pass
        else:
            var pep = pe_work.pop()
            var p1 = pep[0]
            var p2 = pep[1]
            for _ in range(4):
                if not p1.is_valid() or Int(p1.raw) >= len(
                    dm.arenas.param_exprs.nodes
                ):
                    break
                match dm.arenas.param_exprs.nodes[Int(p1.raw)]:
                    case .upcast(iu, _) | .downcast(iu, _) | .value(
                        .symbolic_param_expr(iu)
                    ):
                        p1 = iu
                    case _:
                        break
            for _ in range(4):
                if not p2.is_valid() or Int(p2.raw) >= len(
                    dm.arenas.param_exprs.nodes
                ):
                    break
                match dm.arenas.param_exprs.nodes[Int(p2.raw)]:
                    case .upcast(iu, _) | .downcast(iu, _) | .value(
                        .symbolic_param_expr(iu)
                    ):
                        p2 = iu
                    case _:
                        break
            if (
                not p1.is_valid()
                or not p2.is_valid()
                or p1 == p2
                or Int(p1.raw) >= len(dm.arenas.param_exprs.nodes)
                or Int(p2.raw) >= len(dm.arenas.param_exprs.nodes)
            ):
                continue
            var pvk = (UInt64(p1.raw) << 32) | UInt64(p2.raw)
            if pvk in seen_pe:
                continue
            seen_pe.add(pvk)
            var n1 = dm.arenas.param_exprs.nodes[Int(p1.raw)]
            var n2 = dm.arenas.param_exprs.nodes[Int(p2.raw)]
            if case .value(.ellipsis_val()) = n1:
                continue
            if case .value(.ellipsis_val()) = n2:
                continue
            var nt1 = TypeId.INVALID
            var nt2 = TypeId.INVALID
            match n1:
                case .value(.type_val(t)) | .value(
                    .singleton_val(t)
                ) | .type_param(t, _):
                    nt1 = t
                case _:
                    pass
            match n2:
                case .value(.type_val(t)) | .value(
                    .singleton_val(t)
                ) | .type_param(t, _):
                    nt2 = t
                case _:
                    pass
            if nt1.is_valid() and nt2.is_valid():
                work.append((nt1, nt2))
                continue
            if pe_is_variadic_pack_node(dm, p1) or pe_is_variadic_pack_node(
                dm, p2
            ):
                var tl_d1 = _pe_std_typelist_or_paramlist_decl_sa(dm, p1)
                var tl_d2 = _pe_std_typelist_or_paramlist_decl_sa(dm, p2)
                if tl_d1.is_valid() and tl_d2.is_valid() and tl_d1 != tl_d2:
                    return True
                var fl1 = flatten_variadic_struct_pes(dm, [p1])
                var fl2 = flatten_variadic_struct_pes(dm, [p2])
                if not fl1[1] and not fl2[1]:
                    if len(fl1[0]) != len(fl2[0]):
                        return True
                    for pi in range(len(fl1[0])):
                        if fl1[0][pi] != fl2[0][pi]:
                            pe_work.append((fl1[0][pi], fl2[0][pi]))
                continue
            if case .value(v1) = n1:
                if case .error_pval(_) = v1:
                    continue
                if case .value(v2) = n2:
                    if case .error_pval(_) = v2:
                        continue
                    if case .some(i1) = _unwrap_builtin_int_scalar(
                        v1, dm.arenas.types, dm.arenas.param_exprs
                    ):
                        if case .some(i2) = _unwrap_builtin_int_scalar(
                            v2, dm.arenas.types, dm.arenas.param_exprs
                        ):
                            if i1 != i2:
                                return True
                            continue
                    if case .some(d1) = _unwrap_builtin_dtype_scalar(
                        v1, dm.arenas.types, dm.arenas.param_exprs
                    ):
                        if case .some(d2) = _unwrap_builtin_dtype_scalar(
                            v2, dm.arenas.types, dm.arenas.param_exprs
                        ):
                            if d1 != d2:
                                return True
                            continue
                    var b1_opt = _ct_sa_unwrap_bool_scalar(v1, dm)
                    var b2_opt = _ct_sa_unwrap_bool_scalar(v2, dm)
                    if b1_opt and b2_opt:
                        if b1_opt.value() != b2_opt.value():
                            return True
                        continue
                    var o1_opt = _ct_sa_unwrap_origin_scalar(v1, dm)
                    var o2_opt = _ct_sa_unwrap_origin_scalar(v2, dm)
                    if o1_opt and o2_opt:
                        var o1 = o1_opt.value()
                        var o2 = o2_opt.value()
                        if o1 != o2 and (
                            dm.arenas.origins.strip_mut_cast(o1)
                            != dm.arenas.origins.strip_mut_cast(o2)
                            or dm.arenas.origins.mutability_of(o1)
                            != dm.arenas.origins.mutability_of(o2)
                        ):
                            return True
                        continue
                    match v1:
                        case .int_val(i1, _):
                            if case .int_val(i2, _) = v2:
                                if i1 != i2:
                                    return True
                            else:
                                return True
                        case .dtype_val(d1):
                            if case .dtype_val(d2) = v2:
                                if d1 != d2:
                                    return True
                            else:
                                return True
                        case .bool_val(b1):
                            if case .bool_val(b2) = v2:
                                if b1 != b2:
                                    return True
                            else:
                                return True
                        case .string_val(s1):
                            if case .string_val(s2) = v2:
                                if s1 != s2:
                                    return True
                            else:
                                return True
                        case .float_val(f1, _):
                            if case .float_val(f2, _) = v2:
                                if f1 != f2:
                                    return True
                            else:
                                return True
                        case .origin_val(o1):
                            if case .origin_val(o2) = v2:
                                if o1 != o2 and (
                                    dm.arenas.origins.strip_mut_cast(o1)
                                    != dm.arenas.origins.strip_mut_cast(o2)
                                    or dm.arenas.origins.mutability_of(o1)
                                    != dm.arenas.origins.mutability_of(o2)
                                ):
                                    return True
                            else:
                                return True
                        case .generator_val(d1, sp1):
                            if case .generator_val(d2, sp2) = v2:
                                if _unwrap_import_decl_sa(
                                    dm, d1
                                ) != _unwrap_import_decl_sa(dm, d2):
                                    return True
                                var l1 = dm.arenas.param_exprs._snapshot_args(
                                    sp1
                                )
                                var l2 = dm.arenas.param_exprs._snapshot_args(
                                    sp2
                                )
                                if len(l1) != len(l2):
                                    return True
                                for pi in range(len(l1)):
                                    pe_work.append((l1[pi], l2[pi]))
                            else:
                                return True
                        case .param_list_val(_, sp1):
                            if case .param_list_val(_, sp2) = v2:
                                var l1 = dm.arenas.param_exprs._snapshot_args(
                                    sp1
                                )
                                var l2 = dm.arenas.param_exprs._snapshot_args(
                                    sp2
                                )
                                if len(l1) != len(l2):
                                    return True
                                for pi in range(len(l1)):
                                    pe_work.append((l1[pi], l2[pi]))
                            else:
                                return True
                        case .struct_val(st1, fsp1):
                            if case .struct_val(st2, fsp2) = v2:
                                work.append((st1, st2))
                                var f1s = dm.arenas.param_exprs._snapshot_args(
                                    fsp1
                                )
                                var f2s = dm.arenas.param_exprs._snapshot_args(
                                    fsp2
                                )
                                if len(f1s) != len(f2s):
                                    return True
                                for fi in range(len(f1s)):
                                    pe_work.append((f1s[fi], f2s[fi]))
                            else:
                                return True
                        case .enum_val(et1, t1, fsp1):
                            if case .enum_val(et2, t2, fsp2) = v2:
                                if t1 != t2:
                                    return True
                                work.append((et1, et2))
                                var f1s = dm.arenas.param_exprs._snapshot_args(
                                    fsp1
                                )
                                var f2s = dm.arenas.param_exprs._snapshot_args(
                                    fsp2
                                )
                                if len(f1s) != len(f2s):
                                    return True
                                for fi in range(len(f1s)):
                                    pe_work.append((f1s[fi], f2s[fi]))
                            else:
                                return True
                        case .simd_val(fsp1, st1):
                            if case .simd_val(fsp2, st2) = v2:
                                work.append((st1, st2))
                                var f1s = dm.arenas.param_exprs._snapshot_args(
                                    fsp1
                                )
                                var f2s = dm.arenas.param_exprs._snapshot_args(
                                    fsp2
                                )
                                if len(f1s) != len(f2s):
                                    return True
                                for fi in range(len(f1s)):
                                    pe_work.append((f1s[fi], f2s[fi]))
                            else:
                                return True
                        case .origin_set_val(os1):
                            if case .origin_set_val(os2) = v2:
                                if os1 != os2:
                                    return True
                            else:
                                return True
                        case .none_val():
                            if case .none_val() = v2:
                                pass
                            else:
                                return True
                        case .type_val(_) | .singleton_val(_):
                            return True
                        case _:
                            pass
                else:
                    if case .param_decl_ref(d2, _) = n2:
                        var d2u = _unwrap_import_decl_sa(dm, d2)
                        if (
                            dm.arenas.decls.is_valid_id(d2u)
                            and dm.arenas.decls.get_entry(d2u).kind
                            == DeclKind.param_decl
                        ):
                            return True
                    elif case .param_op(_, _, _) = n2:
                        return True
                    elif case .param_index_ref(_, _, _) = n2:
                        return True
            else:
                match n1:
                    case .param_decl_ref(d1, _):
                        var d1u = _unwrap_import_decl_sa(dm, d1)
                        var d1_is_param = (
                            dm.arenas.decls.is_valid_id(d1u)
                            and dm.arenas.decls.get_entry(d1u).kind
                            == DeclKind.param_decl
                        )
                        if case .param_decl_ref(d2, _) = n2:
                            var d2u = _unwrap_import_decl_sa(dm, d2)
                            if d1u != d2u:
                                return True
                        elif case .value(v2) = n2:
                            if case .error_pval(_) = v2:
                                continue
                            if d1_is_param:
                                return True
                        elif case .param_op(_, _, _) = n2:
                            if d1_is_param:
                                return True
                        elif case .param_index_ref(_, _, _) = n2:
                            if d1_is_param:
                                return True
                    case .param_index_ref(d1, i1, _):
                        if case .param_index_ref(d2, i2, _) = n2:
                            if d1 != d2 or i1 != i2:
                                return True
                        elif case .value(v2) = n2:
                            if case .error_pval(_) = v2:
                                continue
                            return True
                        elif case .param_decl_ref(d2, _) = n2:
                            var d2u = _unwrap_import_decl_sa(dm, d2)
                            if (
                                dm.arenas.decls.is_valid_id(d2u)
                                and dm.arenas.decls.get_entry(d2u).kind
                                == DeclKind.param_decl
                            ):
                                return True
                        elif case .param_op(_, _, _) = n2:
                            return True
                    case .param_op(o1, a1, _):
                        if case .param_op(o2, a2, _) = n2:
                            if o1 != o2 or a1.count != a2.count:
                                return True
                            var l1 = dm.arenas.param_exprs._snapshot_args(a1)
                            var l2 = dm.arenas.param_exprs._snapshot_args(a2)
                            for pi in range(len(l1)):
                                pe_work.append((l1[pi], l2[pi]))
                        elif case .value(v2) = n2:
                            if case .error_pval(_) = v2:
                                continue
                            return True
                        elif case .param_decl_ref(d2, _) = n2:
                            var d2u = _unwrap_import_decl_sa(dm, d2)
                            if (
                                dm.arenas.decls.is_valid_id(d2u)
                                and dm.arenas.decls.get_entry(d2u).kind
                                == DeclKind.param_decl
                            ):
                                return True
                        elif case .param_index_ref(_, _, _) = n2:
                            return True
                    case _:
                        pass
    return False


def _ct_sa_unwrap_bool_scalar(
    pv: PValue, dm: DeclMaterializer
) -> Optional[Bool]:
    if case .bool_val(b) = pv:
        return b
    if case .struct_val(sv_tid, fspan) = pv:
        if is_std_bool_struct_type_wg(dm, sv_tid) and fspan.count == 1:
            var fields = dm.arenas.param_exprs._snapshot_args(fspan)
            if (
                len(fields) == 1
                and fields[0].is_valid()
                and Int(fields[0].raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .value(.bool_val(b)) = dm.arenas.param_exprs.nodes[
                    Int(fields[0].raw)
                ]:
                    return b
    return None


def _ct_sa_unwrap_origin_scalar(
    pv: PValue, dm: DeclMaterializer
) -> Optional[OriginId]:
    if case .origin_val(o) = pv:
        return o
    if case .struct_val(_, fspan) = pv:
        if fspan.count == 1:
            var fields = dm.arenas.param_exprs._snapshot_args(fspan)
            if (
                len(fields) == 1
                and fields[0].is_valid()
                and Int(fields[0].raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .value(.origin_val(o)) = dm.arenas.param_exprs.nodes[
                    Int(fields[0].raw)
                ]:
                    return o
    return None


def _ct_deduced_pe_pair_conflicts(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    p1_in: ParamExprId,
    p2_in: ParamExprId,
) -> Bool:
    return _ct_deduced_types_conflict(
        dm, diag, TypeId.INVALID, TypeId.INVALID, p1_in, p2_in
    )


def _ct_deduced_pvals_conflict(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    prev_pv: PValue,
    new_pv: PValue,
) -> Bool:
    if case .error_pval(_) = prev_pv:
        return False
    if case .error_pval(_) = new_pv:
        return False
    if case .ellipsis_val() = prev_pv:
        return False
    if case .ellipsis_val() = new_pv:
        return False
    match (prev_pv, new_pv):
        case (.type_val(t1), .type_val(t2)) | (
            .type_val(t1),
            .singleton_val(t2),
        ) | (.singleton_val(t1), .type_val(t2)) | (
            .singleton_val(t1),
            .singleton_val(t2),
        ):
            return _ct_deduced_types_conflict(dm, diag, t1, t2)
        case (.int_val(i1, _), .int_val(i2, _)):
            return i1 != i2
        case (.bool_val(b1), .bool_val(b2)):
            return b1 != b2
        case (.string_val(s1), .string_val(s2)):
            return s1 != s2
        case (.dtype_val(d1), .dtype_val(d2)):
            return d1 != d2
        case (.origin_val(o1), .origin_val(o2)):
            return o1 != o2 and (
                dm.arenas.origins.strip_mut_cast(o1)
                != dm.arenas.origins.strip_mut_cast(o2)
                or dm.arenas.origins.mutability_of(o1)
                != dm.arenas.origins.mutability_of(o2)
            )
        case (.generator_val(d1, sp1), .generator_val(d2, sp2)):
            if _unwrap_import_decl_sa(dm, d1) != _unwrap_import_decl_sa(dm, d2):
                return True
            if sp1.count != sp2.count:
                return True
            var l1 = dm.arenas.param_exprs._snapshot_args(sp1)
            var l2 = dm.arenas.param_exprs._snapshot_args(sp2)
            for i in range(len(l1)):
                if l1[i] != l2[i] and _ct_deduced_pe_pair_conflicts(
                    dm, diag, l1[i], l2[i]
                ):
                    return True
            return False
        case (.symbolic_param_expr(p1), .symbolic_param_expr(p2)):
            return _ct_deduced_pe_pair_conflicts(dm, diag, p1, p2)
        case (.symbolic_param_expr(p1), _):
            var p2 = dm.arenas.param_exprs.intern(ParamExprNode.value(new_pv))
            return _ct_deduced_pe_pair_conflicts(dm, diag, p1, p2)
        case (_, .symbolic_param_expr(p2)):
            var p1 = dm.arenas.param_exprs.intern(ParamExprNode.value(prev_pv))
            return _ct_deduced_pe_pair_conflicts(dm, diag, p1, p2)
        case (.struct_val(_, _), _) | (_, .struct_val(_, _)) | (
            .enum_val(_, _, _),
            _,
        ) | (_, .enum_val(_, _, _)):
            var p1 = dm.arenas.param_exprs.intern(ParamExprNode.value(prev_pv))
            var p2 = dm.arenas.param_exprs.intern(ParamExprNode.value(new_pv))
            return _ct_deduced_pe_pair_conflicts(dm, diag, p1, p2)
        case _:
            return False


def _is_definite_type_mismatch_for_deduce(
    pat_c: TypeId, act_c: TypeId, dm: DeclMaterializer
) -> Bool:
    var pk = dm.arenas.types.get(pat_c).kind
    var ak = dm.arenas.types.get(act_c).kind
    if case .struct_type(psd_r, _) = pk:
        var psd = _unwrap_import_decl_sa(dm, psd_r)
        if _is_exempt_deduce_struct(dm, psd):
            return False
        match ak:
            case .struct_type(asd_r, _):
                return _unwrap_import_decl_sa(dm, asd_r) != psd
            case (
                .pop_int_literal_type()
                | .pop_float_literal_type()
                | .mlir_int_type(_, _)
                | .mlir_index_type()
                | .string_type()
                | .tuple_type(_)
                | .fn_type(_, _, _, _)
            ):
                return True
            case _:
                return False
    if case .fn_type(_, _, _, _) = pk:
        match ak:
            case (
                .struct_type(_, _)
                | .pop_int_literal_type()
                | .pop_float_literal_type()
                | .mlir_int_type(_, _)
                | .mlir_index_type()
                | .string_type()
                | .tuple_type(_)
            ):
                return True
            case _:
                return False
    return False


def deduce_infer_only_struct_slots(
    pdecls: List[DeclId],
    p_specs: List[FnParamSpec],
    mut slot_filled: List[Bool],
    mut sub_vals: List[PValue],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_site: FileSpan = FileSpan.INVALID,
) -> Optional[String]:
    """Infers unbound `//` `infer_only` struct parameter slots by matching the
    concrete type of each bound explicit parameter value against its declared
    parameter type (e.g. `MyWrap3[1, Box[Int]()]` with `y: Box[T]` infers `T = Int`,
    `FnInfer[take_str]` with `F: def(T) thin -> Int` infers `T = String`).

    Uses O(|V|) DAG memoization with `pat_c == act_c` short-circuiting, detects
    wrong explicit argument types and conflicting `//` deductions across multiple
    explicit parameters, and returns an error message on conflict/mismatch.
    """
    var n = min(len(pdecls), len(p_specs))
    var any_unbound_infer = False
    for i in range(n):
        if (
            (
                p_specs[i].passing == PassingKind.infer_only
                or p_specs[i].passing == PassingKind.implicit
            )
            and i < len(slot_filled)
            and not slot_filled[i]
        ):
            any_unbound_infer = True
            break
    if not any_unbound_infer:
        return None

    var decl_to_idx = Dict[DeclId, Int]()
    for i in range(n):
        decl_to_idx[pdecls[i]] = i

    # Deduce `.mojoc` lowered `<param>.values` infer-only slots from bound variadic/list slots
    for i in range(n):
        if (
            (
                p_specs[i].passing == PassingKind.infer_only
                or p_specs[i].passing == PassingKind.implicit
            )
            and i < len(slot_filled)
            and not slot_filled[i]
            and p_specs[i].name_sym != 0
        ):
            var inm = dm.arenas.interner.resolve_ref(p_specs[i].name_sym)
            if ".values" in inm:
                for j in range(n):
                    if (
                        j != i
                        and j < len(slot_filled)
                        and slot_filled[j]
                        and j < len(sub_vals)
                        and p_specs[j].name_sym != 0
                    ):
                        var jnm = dm.arenas.interner.resolve_ref(
                            p_specs[j].name_sym
                        )
                        var is_var_next = j == i + 1 and (
                            p_specs[j].passing == PassingKind.variadic_vals
                            or p_specs[j].passing == PassingKind.variadic_types
                        )
                        if String(jnm, ".values") in inm or is_var_next:
                            var v_bind = sub_vals[j]
                            var v_tid_opt = TypeId.INVALID
                            match v_bind:
                                case .struct_val(vt_u, _) | .type_val(
                                    vt_u
                                ) | .singleton_val(vt_u):
                                    v_tid_opt = vt_u
                                case _:
                                    pass
                            if v_tid_opt.is_valid():
                                var vtc = dm.arenas.types.resolve_canonical(
                                    v_tid_opt
                                )
                                if vtc.is_valid() and Int(vtc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .struct_type(vsd_r, vpsp) = (
                                        dm.arenas.types.get(vtc).kind
                                    ):
                                        var vsd = _unwrap_import_decl_sa(
                                            dm, vsd_r
                                        )
                                        var vsk = (
                                            dm.arenas.std_symbols.kind_of_decl(
                                                vsd
                                            )
                                        )
                                        if (
                                            vsk == StdSymbolKind.type_list
                                            or vsk
                                            == StdSymbolKind.parameter_list
                                        ) and not vpsp.is_empty():
                                            var vpv = dm.arenas.types.param_slice_view(
                                                vpsp
                                            )
                                            var vpe = vpv[len(vpv) - 1]
                                            if vpe.is_valid() and Int(
                                                vpe.raw
                                            ) < len(
                                                dm.arenas.param_exprs.nodes
                                            ):
                                                if case .value(
                                                    .param_list_val(
                                                        pl_et, pl_sp
                                                    )
                                                ) = dm.arenas.param_exprs.nodes[
                                                    Int(vpe.raw)
                                                ]:
                                                    v_bind = (
                                                        PValue.param_list_val(
                                                            pl_et, pl_sp
                                                        )
                                                    )
                            sub_vals[i] = v_bind
                            slot_filled[i] = True
                            break

    var t_work = List[Tuple[TypeId, TypeId, UInt16]]()
    var pe_work = List[Tuple[ParamExprId, ParamExprId, UInt16]]()
    var seen_t0 = Set[UInt64]()
    var seen_pe0 = Set[UInt64]()
    var seen_t_deep = Set[UInt64]()
    var seen_pe_deep = Set[UInt64]()

    var pj = n - 1
    while pj >= 0:
        if (
            pj < len(slot_filled)
            and slot_filled[pj]
            and pj < len(sub_vals)
            and p_specs[pj].passing != PassingKind.infer_only
            and p_specs[pj].passing != PassingKind.implicit
            and p_specs[pj].type_id.is_valid()
        ):
            var pj_mentions = _type_mentions_infer_only_slot(
                p_specs[pj].type_id, decl_to_idx, p_specs, n, dm
            )
            if not pj_mentions:
                var pat_o_c = dm.arenas.types.resolve_canonical(
                    p_specs[pj].type_id
                )
                var is_unlowered_orig_pat = False
                if pat_o_c.is_valid() and Int(pat_o_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(pat_o_c).kind:
                        case .origin_type(.parametric(om_p)):
                            if not om_p.is_valid():
                                is_unlowered_orig_pat = True
                        case .struct_type(osd_p, _):
                            var osd_pu = _unwrap_import_decl_sa(dm, osd_p)
                            if dm.arenas.std_symbols.is_kind(
                                osd_pu, StdSymbolKind.origin
                            ):
                                is_unlowered_orig_pat = True
                        case _:
                            pass
                if is_unlowered_orig_pat:
                    var mut_slot = -1
                    for mi in range(n):
                        if (
                            (
                                p_specs[mi].passing == PassingKind.infer_only
                                or p_specs[mi].passing == PassingKind.implicit
                            )
                            and mi < len(slot_filled)
                            and not slot_filled[mi]
                            and p_specs[mi].name_sym == StringInterner.SYM_MUT
                        ):
                            mut_slot = mi
                            break
                    if mut_slot >= 0:
                        var deduced_m: Optional[Bool] = None
                        if case .origin_val(oid_d) = sub_vals[pj]:
                            if oid_d.is_valid() and Int(oid_d.raw) < Int(
                                dm.arenas.origins.count()
                            ):
                                var om_d = dm.arenas.origins.mutability_of(
                                    oid_d
                                )
                                if om_d == OriginMutability.mut():
                                    deduced_m = True
                                elif om_d == OriginMutability.imm():
                                    deduced_m = False
                        elif case .struct_val(sv_od, _) = sub_vals[pj]:
                            var sv_oc = dm.arenas.types.resolve_canonical(sv_od)
                            if sv_oc.is_valid() and Int(sv_oc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .origin_type(om_d2) = (
                                    dm.arenas.types.get(sv_oc).kind
                                ):
                                    if om_d2 == OriginMutability.mut():
                                        deduced_m = True
                                    elif om_d2 == OriginMutability.imm():
                                        deduced_m = False
                        elif case .symbolic_param_expr(spe_d) = sub_vals[pj]:
                            if spe_d.is_valid() and Int(spe_d.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                var spe_pt = TypeId.INVALID
                                match dm.arenas.param_exprs.nodes[
                                    Int(spe_d.raw)
                                ]:
                                    case .param_decl_ref(
                                        _, pt_d
                                    ) | .param_index_ref(_, _, pt_d):
                                        spe_pt = pt_d
                                    case _:
                                        pass
                                if spe_pt.is_valid():
                                    var spe_pc = (
                                        dm.arenas.types.resolve_canonical(
                                            spe_pt
                                        )
                                    )
                                    if spe_pc.is_valid() and Int(
                                        spe_pc.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .origin_type(om_d3) = (
                                            dm.arenas.types.get(spe_pc).kind
                                        ):
                                            if om_d3 == OriginMutability.mut():
                                                deduced_m = True
                                            elif (
                                                om_d3 == OriginMutability.imm()
                                            ):
                                                deduced_m = False
                        if case .some(dm_b) = deduced_m:
                            sub_vals[mut_slot] = PValue.bool_val(dm_b)
                            slot_filled[mut_slot] = True
                pj -= 1
                continue
            var act_tid = TypeId.INVALID
            match sub_vals[pj]:
                case .struct_val(sv_t, _):
                    act_tid = sv_t
                case .enum_val(ev_t, _, _):
                    act_tid = ev_t
                case .int_val(_, iv_t):
                    act_tid = iv_t
                case .float_val(_, fv_t):
                    act_tid = fv_t
                case .bool_val(_):
                    act_tid = dm.arenas.types.intern(
                        TypeKind.mlir_int_type(1, False)
                    )
                case .string_val(sv_sym):
                    var sv_sym_v = sv_sym
                    act_tid = dm.arenas.types.string_type()
                    var pat_sl = dm.arenas.types.resolve_canonical(
                        p_specs[pj].type_id
                    )
                    if pat_sl.is_valid() and Int(pat_sl.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(sl_sd_r, sl_psp) = (
                            dm.arenas.types.get(pat_sl).kind
                        ):
                            var sl_psp_v = sl_psp
                            var sl_sd = _unwrap_import_decl_sa(dm, sl_sd_r)
                            if not sl_psp_v.is_empty() and (
                                dm.arenas.std_symbols.is_kind(
                                    sl_sd, StdSymbolKind.string_literal
                                )
                            ):
                                var sl_v0 = dm.arenas.types.param_slice_view(
                                    sl_psp_v
                                )[0]
                                var sv_pe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.string_val(sv_sym_v)
                                    )
                                )
                                pe_work.append((sl_v0, sv_pe, UInt16(0)))
                case .singleton_val(st_t):
                    act_tid = st_t
                case .origin_val(oid):
                    if oid.is_valid() and Int(oid.raw) < Int(
                        dm.arenas.origins.count()
                    ):
                        act_tid = dm.arenas.types.intern(
                            TypeKind.origin_type(
                                dm.arenas.origins.mutability_of(oid)
                            )
                        )
                case .type_val(tv_f):
                    var tvc_f = dm.arenas.types.resolve_canonical(tv_f)
                    var is_fn_tv = False
                    if tvc_f.is_valid() and Int(tvc_f.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(tvc_f).kind:
                            case .fn_type(_, _, _, _) | .generator_type(
                                _, _, _
                            ):
                                act_tid = tvc_f
                                is_fn_tv = True
                            case .fn_literal(fl_d, fl_sp):
                                var fl_u = _unwrap_import_decl_sa(dm, fl_d)
                                var fl_sig = _ct_specialize_gen_fn_sig_type(
                                    fl_u, fl_sp, dm, diag, call_site
                                )
                                if fl_sig.is_valid():
                                    act_tid = fl_sig
                                    is_fn_tv = True
                            case _:
                                pass
                    if not is_fn_tv:
                        var pat_pc = dm.arenas.types.resolve_canonical(
                            p_specs[pj].type_id
                        )
                        var tv_is_err = (
                            tvc_f.is_valid()
                            and Int(tvc_f.raw) < Int(dm.arenas.types.count())
                            and dm.arenas.types.is_error_type(tvc_f)
                        )
                        if (
                            not tv_is_err
                            and pat_pc.is_valid()
                            and Int(pat_pc.raw) < Int(dm.arenas.types.count())
                        ):
                            match dm.arenas.types.get(pat_pc).kind:
                                case .struct_type(psd_r, _):
                                    if not _is_exempt_deduce_struct(dm, psd_r):
                                        return String(
                                            "value passed to parameter has"
                                            " incompatible type for inferring"
                                            " struct parameters"
                                        )
                                case .fn_type(_, _, _, _) | .tuple_type(_):
                                    return String(
                                        "value passed to parameter has"
                                        " incompatible type for inferring"
                                        " struct parameters"
                                    )
                                case _:
                                    pass
                case .generator_val(gd_raw, g_psp):
                    var gd = _unwrap_import_decl_sa(dm, gd_raw)
                    var g_sig_t = _ct_specialize_gen_fn_sig_type(
                        gd, g_psp, dm, diag, call_site
                    )
                    if g_sig_t.is_valid():
                        act_tid = g_sig_t
                case .symbolic_param_expr(spe):
                    if spe.is_valid() and Int(spe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                            case .param_decl_ref(pd_act, pt):
                                var norm_pt = pt
                                var pd_act_u = _unwrap_import_decl_sa(
                                    dm, pd_act
                                )
                                if dm.arenas.decls.is_valid_id(pd_act_u):
                                    var par_act = _unwrap_import_decl_sa(
                                        dm,
                                        dm.arenas.decls.get_entry(
                                            pd_act_u
                                        ).parent_decl,
                                    )
                                    if dm.arenas.decls.is_valid_id(
                                        par_act
                                    ) and dm.arenas.decls.has_signature(
                                        par_act
                                    ):
                                        var pv_act = (
                                            dm.arenas.decls.decl_ids_view(
                                                dm.arenas.decls.get_signature(
                                                    par_act
                                                ).param_decls
                                            )
                                        )
                                        if len(pv_act) > 0:
                                            var act_pds = List[DeclId](
                                                capacity=len(pv_act)
                                            )
                                            for api in range(len(pv_act)):
                                                act_pds.append(pv_act[api])
                                            var act_hk = IndexToDeclHook(
                                                ImmSpan(act_pds),
                                                target_depth=0,
                                                track_depth=True,
                                                unwrap_upcast_downcast=False,
                                            )
                                            norm_pt = run_ir_transform_type(
                                                norm_pt,
                                                dm.arenas.types,
                                                dm.arenas.param_exprs,
                                                dm.arenas.origins,
                                                dm.arenas.traits,
                                                dm.arenas.constraints,
                                                act_hk,
                                            )
                                        var gp_act = _unwrap_import_decl_sa(
                                            dm,
                                            dm.arenas.decls.get_entry(
                                                par_act
                                            ).parent_decl,
                                        )
                                        if dm.arenas.decls.is_valid_id(
                                            gp_act
                                        ) and dm.arenas.decls.has_signature(
                                            gp_act
                                        ):
                                            var gpv_act = dm.arenas.decls.decl_ids_view(
                                                dm.arenas.decls.get_signature(
                                                    gp_act
                                                ).param_decls
                                            )
                                            if len(gpv_act) > 0:
                                                var gact_pds = List[DeclId](
                                                    capacity=len(gpv_act)
                                                )
                                                for gpi in range(len(gpv_act)):
                                                    gact_pds.append(
                                                        gpv_act[gpi]
                                                    )
                                                var gact_hk = IndexToDeclHook(
                                                    ImmSpan(gact_pds),
                                                    target_depth=1,
                                                    track_depth=True,
                                                    unwrap_upcast_downcast=False,
                                                )
                                                norm_pt = run_ir_transform_type(
                                                    norm_pt,
                                                    dm.arenas.types,
                                                    dm.arenas.param_exprs,
                                                    dm.arenas.origins,
                                                    dm.arenas.traits,
                                                    dm.arenas.constraints,
                                                    gact_hk,
                                                )
                                act_tid = norm_pt
                            case .param_index_ref(_, _, pt):
                                act_tid = pt
                            case _:
                                pass
                case _:
                    pass
            if act_tid.is_valid():
                t_work.append((p_specs[pj].type_id, act_tid, UInt16(0)))
        pj -= 1

    var err_sym_d = dm.arenas.interner.intern("__error__")
    var res_sym_d = dm.arenas.interner.intern("__result__")
    var steps = 0
    while (len(t_work) > 0 or len(pe_work) > 0) and steps < 8192:
        steps += 1
        if len(t_work) > 0:
            var item = t_work.pop()
            var pat_raw = item[0]
            var act_raw = item[1]
            var pat_depth = item[2]
            if (
                not pat_raw.is_valid()
                or not act_raw.is_valid()
                or Int(pat_raw.raw) >= Int(dm.arenas.types.count())
                or Int(act_raw.raw) >= Int(dm.arenas.types.count())
            ):
                continue
            var pat_c = dm.arenas.types.resolve_canonical(pat_raw)
            var act_c = dm.arenas.types.resolve_canonical(act_raw)
            if (
                not pat_c.is_valid()
                or not act_c.is_valid()
                or Int(pat_c.raw) >= Int(dm.arenas.types.count())
                or Int(act_c.raw) >= Int(dm.arenas.types.count())
            ):
                continue
            var pk = dm.arenas.types.get(pat_c).kind
            var ak = dm.arenas.types.get(act_c).kind
            if case .generator_type(gp_p, gi_p, _) = pk:
                if gp_p.is_empty():
                    pat_c = dm.arenas.types.resolve_canonical(gi_p)
                    if not pat_c.is_valid() or Int(pat_c.raw) >= Int(
                        dm.arenas.types.count()
                    ):
                        continue
                    pk = dm.arenas.types.get(pat_c).kind
            if case .generator_type(gp_a, gi_a, _) = ak:
                if gp_a.is_empty():
                    act_c = dm.arenas.types.resolve_canonical(gi_a)
                    if not act_c.is_valid() or Int(act_c.raw) >= Int(
                        dm.arenas.types.count()
                    ):
                        continue
                    ak = dm.arenas.types.get(act_c).kind
            var bind_k = -1
            if case .param_decl_type(pd) = pk:
                if case .some(k) = decl_to_idx.find(pd):
                    bind_k = k
            elif case .param_index_type(d, idx) = pk:
                if Int(idx) < n and (
                    d == pat_depth
                    or (
                        d == 0
                        and pat_depth == 1
                        and dm.arenas.decls.is_valid_id(pdecls[Int(idx)])
                        and dm.arenas.decls.get_entry(
                            pdecls[Int(idx)]
                        ).source_kind
                        == DeclOriginSource.mojo_source
                    )
                ):
                    bind_k = Int(idx)
            if bind_k >= 0:
                if bind_k < len(slot_filled) and (
                    p_specs[bind_k].passing == PassingKind.infer_only
                    or p_specs[bind_k].passing == PassingKind.implicit
                ):
                    var new_tv = PValue.type_val(act_c)
                    if not slot_filled[bind_k]:
                        sub_vals[bind_k] = new_tv
                        slot_filled[bind_k] = True
                    elif _ct_deduced_pvals_conflict(
                        dm, diag, sub_vals[bind_k], new_tv
                    ):
                        var pnm = String(
                            dm.arenas.interner.resolve_ref(
                                p_specs[bind_k].name_sym
                            )
                        )
                        return String(
                            "conflicting deduction for inferred parameter '",
                            pnm,
                            "'",
                        )
                continue
            if (
                pat_c == act_c
                and pat_depth == 0
                and not _type_mentions_infer_only_slot(
                    pat_c, decl_to_idx, p_specs, n, dm
                )
            ):
                continue
            var tvk = (UInt64(pat_c.raw) << 32) | UInt64(act_c.raw)
            if pat_depth == 0:
                if tvk in seen_t0:
                    continue
                seen_t0.add(tvk)
            else:
                var tvkd = tvk ^ (
                    UInt64(pat_depth) * UInt64(0x9E37_79B9_7F4A_7C15)
                )
                if tvkd in seen_t_deep:
                    continue
                seen_t_deep.add(tvkd)
            if _is_definite_type_mismatch_for_deduce(pat_c, act_c, dm):
                return String(
                    "value passed to parameter has incompatible type for",
                    " inferring struct parameters",
                )
            match (pk, ak):
                case (.struct_type(psd_r, ppsp), .struct_type(asd_r, apsp)):
                    var psd = _unwrap_import_decl_sa(dm, psd_r)
                    var asd = _unwrap_import_decl_sa(dm, asd_r)
                    if psd == asd:
                        var pv = dm.arenas.types.param_slice_view(ppsp)
                        var av = dm.arenas.types.param_slice_view(apsp)
                        var mlen = min(len(pv), len(av))
                        for mi in range(mlen - 1, -1, -1):
                            pe_work.append((pv[mi], av[mi], pat_depth))
                case (.struct_type(psd_r, ppsp), .origin_type(a_om)):
                    var psd = _unwrap_import_decl_sa(dm, psd_r)
                    if (
                        dm.arenas.std_symbols.is_kind(psd, StdSymbolKind.origin)
                        and not ppsp.is_empty()
                    ):
                        var pv = dm.arenas.types.param_slice_view(ppsp)
                        if a_om == OriginMutability.mut():
                            pe_work.append(
                                (
                                    pv[0],
                                    dm.arenas.param_exprs.make_bool(True),
                                    pat_depth,
                                )
                            )
                        elif a_om == OriginMutability.imm():
                            pe_work.append(
                                (
                                    pv[0],
                                    dm.arenas.param_exprs.make_bool(False),
                                    pat_depth,
                                )
                            )
                case (.origin_type(p_om), .struct_type(asd_r, apsp)):
                    var asd = _unwrap_import_decl_sa(dm, asd_r)
                    if (
                        dm.arenas.std_symbols.is_kind(asd, StdSymbolKind.origin)
                        and not apsp.is_empty()
                    ):
                        if case .parametric(mp_f) = p_om:
                            if mp_f.is_valid():
                                var av = dm.arenas.types.param_slice_view(apsp)
                                pe_work.append((mp_f, av[0], pat_depth))
                case (.origin_type(p_om), .origin_type(a_om)):
                    if case .parametric(mp_f) = p_om:
                        if mp_f.is_valid():
                            if a_om == OriginMutability.mut():
                                pe_work.append(
                                    (
                                        mp_f,
                                        dm.arenas.param_exprs.make_bool(True),
                                        pat_depth,
                                    )
                                )
                            elif a_om == OriginMutability.imm():
                                pe_work.append(
                                    (
                                        mp_f,
                                        dm.arenas.param_exprs.make_bool(False),
                                        pat_depth,
                                    )
                                )
                case (.tuple_type(ptsp), .tuple_type(atsp)):
                    var ptv = dm.arenas.types.type_slice_view(ptsp)
                    var atv = dm.arenas.types.type_slice_view(atsp)
                    if len(ptv) == len(atv):
                        for mi in range(len(ptv) - 1, -1, -1):
                            t_work.append((ptv[mi], atv[mi], pat_depth))
                case (
                    .fn_type(p_fsp, p_asp, p_ret, p_midx),
                    .fn_type(a_fsp, a_asp, a_ret, a_midx),
                ):
                    if p_fsp.is_empty() and a_fsp.is_empty():
                        var next_d = pat_depth + 1
                        if dm.arenas.types.has_fn_metadata(
                            p_midx
                        ) and dm.arenas.types.has_fn_metadata(a_midx):
                            var pm = dm.arenas.types.fn_metadata(p_midx)
                            var am = dm.arenas.types.fn_metadata(a_midx)
                            if (
                                pm.is_raising
                                and am.is_raising
                                and pm.error_type.is_valid()
                                and am.error_type.is_valid()
                            ):
                                t_work.append(
                                    (pm.error_type, am.error_type, next_d)
                                )
                        var p_av = dm.arenas.types.fn_param_slice_view(p_asp)
                        var a_av = dm.arenas.types.fn_param_slice_view(a_asp)
                        var p_eff = List[TypeId](capacity=len(p_av))
                        var a_eff = List[TypeId](capacity=len(a_av))
                        var p_out_ret = TypeId.INVALID
                        var a_out_ret = TypeId.INVALID
                        for fi in range(len(p_av)):
                            if p_av[fi].name_sym == err_sym_d:
                                continue
                            if p_av[fi].name_sym == res_sym_d or (
                                p_av[fi].convention == ArgConvention.out
                                and p_av[fi].name_sym != StringInterner.SYM_SELF
                            ):
                                var rt_p = p_av[fi].type_id
                                if rt_p.is_valid() and Int(rt_p.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    var rt_pc = (
                                        dm.arenas.types.resolve_canonical(rt_p)
                                    )
                                    if rt_pc.is_valid() and Int(
                                        rt_pc.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .ref_type(
                                            ri, _, _
                                        ) = dm.arenas.types.get(rt_pc).kind:
                                            rt_p = ri
                                if not p_out_ret.is_valid():
                                    p_out_ret = rt_p
                                continue
                            var ft_p = p_av[fi].type_id
                            if (
                                p_av[fi].convention != ArgConvention.ref_arg
                                and ft_p.is_valid()
                                and Int(ft_p.raw) < Int(dm.arenas.types.count())
                            ):
                                var ft_pc = dm.arenas.types.resolve_canonical(
                                    ft_p
                                )
                                if ft_pc.is_valid() and Int(ft_pc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .ref_type(
                                        ri, _, _
                                    ) = dm.arenas.types.get(ft_pc).kind:
                                        ft_p = ri
                            p_eff.append(ft_p)
                        for fi in range(len(a_av)):
                            if a_av[fi].name_sym == err_sym_d:
                                continue
                            if a_av[fi].name_sym == res_sym_d or (
                                a_av[fi].convention == ArgConvention.out
                                and a_av[fi].name_sym != StringInterner.SYM_SELF
                            ):
                                var rt_a = a_av[fi].type_id
                                if rt_a.is_valid() and Int(rt_a.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    var rt_ac = (
                                        dm.arenas.types.resolve_canonical(rt_a)
                                    )
                                    if rt_ac.is_valid() and Int(
                                        rt_ac.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .ref_type(
                                            ri, _, _
                                        ) = dm.arenas.types.get(rt_ac).kind:
                                            rt_a = ri
                                if not a_out_ret.is_valid():
                                    a_out_ret = rt_a
                                continue
                            var ft_a = a_av[fi].type_id
                            if (
                                a_av[fi].convention != ArgConvention.ref_arg
                                and ft_a.is_valid()
                                and Int(ft_a.raw) < Int(dm.arenas.types.count())
                            ):
                                var ft_ac = dm.arenas.types.resolve_canonical(
                                    ft_a
                                )
                                if ft_ac.is_valid() and Int(ft_ac.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .ref_type(
                                        ri, _, _
                                    ) = dm.arenas.types.get(ft_ac).kind:
                                        ft_a = ri
                            a_eff.append(ft_a)
                        var eff_p_ret = p_ret
                        if p_out_ret.is_valid():
                            var p_ret_is_none = not eff_p_ret.is_valid()
                            if not p_ret_is_none and Int(eff_p_ret.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                var prc = dm.arenas.types.resolve_canonical(
                                    eff_p_ret
                                )
                                if prc.is_valid() and Int(prc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(prc).kind:
                                        case .none_type():
                                            p_ret_is_none = True
                                        case .struct_type(nsd_r, npsp):
                                            var nsd = _unwrap_import_decl_sa(
                                                dm, nsd_r
                                            )
                                            if npsp.is_empty() and (
                                                dm.arenas.std_symbols.is_kind(
                                                    nsd,
                                                    StdSymbolKind.none_type,
                                                )
                                            ):
                                                p_ret_is_none = True
                                        case _:
                                            pass
                            if p_ret_is_none:
                                eff_p_ret = p_out_ret
                        var eff_a_ret = a_ret
                        if a_out_ret.is_valid():
                            var a_ret_is_none = not eff_a_ret.is_valid()
                            if not a_ret_is_none and Int(eff_a_ret.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                var arc = dm.arenas.types.resolve_canonical(
                                    eff_a_ret
                                )
                                if arc.is_valid() and Int(arc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(arc).kind:
                                        case .none_type():
                                            a_ret_is_none = True
                                        case .struct_type(nsd_r, npsp):
                                            var nsd = _unwrap_import_decl_sa(
                                                dm, nsd_r
                                            )
                                            if npsp.is_empty() and (
                                                dm.arenas.std_symbols.is_kind(
                                                    nsd,
                                                    StdSymbolKind.none_type,
                                                )
                                            ):
                                                a_ret_is_none = True
                                        case _:
                                            pass
                            if a_ret_is_none:
                                eff_a_ret = a_out_ret
                        if eff_p_ret.is_valid() and eff_a_ret.is_valid():
                            t_work.append((eff_p_ret, eff_a_ret, next_d))
                        if len(p_eff) == len(a_eff):
                            for fi in range(len(p_eff) - 1, -1, -1):
                                t_work.append((p_eff[fi], a_eff[fi], next_d))
                case (.meta_type(pi), .meta_type(ai)) | (
                    .param_list_type(pi),
                    .param_list_type(ai),
                ) | (.ref_type(pi, _, _), .ref_type(ai, _, _)) | (
                    .pointer_type(pi, _, _),
                    .pointer_type(ai, _, _),
                ):
                    t_work.append((pi, ai, pat_depth))
                case (.simd_type(pdt, psz), .simd_type(adt, asz)):
                    pe_work.append((pdt, adt, pat_depth))
                    pe_work.append((psz, asz, pat_depth))
                case (.origin_type(p_om), .origin_type(a_om)):
                    if case .parametric(p_mpe) = p_om:
                        var a_mpe = ParamExprId.INVALID
                        if case .mut() = a_om:
                            a_mpe = dm.arenas.param_exprs.make_bool(True)
                        elif case .imm() = a_om:
                            a_mpe = dm.arenas.param_exprs.make_bool(False)
                        elif case .parametric(am) = a_om:
                            a_mpe = am
                        if a_mpe.is_valid():
                            pe_work.append((p_mpe, a_mpe, pat_depth))
                case (.struct_type(psd_r, ppsp), .origin_type(a_om)):
                    var psd = _unwrap_import_decl_sa(dm, psd_r)
                    if dm.arenas.std_symbols.is_kind(psd, StdSymbolKind.origin):
                        var pv = dm.arenas.types.param_slice_view(ppsp)
                        var a_mpe = ParamExprId.INVALID
                        if case .mut() = a_om:
                            a_mpe = dm.arenas.param_exprs.make_bool(True)
                        elif case .imm() = a_om:
                            a_mpe = dm.arenas.param_exprs.make_bool(False)
                        elif case .parametric(am) = a_om:
                            a_mpe = am
                        if len(pv) > 0 and a_mpe.is_valid():
                            pe_work.append((pv[0], a_mpe, pat_depth))
                case (.origin_type(p_om), .struct_type(asd_r, apsp)):
                    if case .parametric(p_mpe) = p_om:
                        var asd = _unwrap_import_decl_sa(dm, asd_r)
                        if dm.arenas.std_symbols.is_kind(
                            asd, StdSymbolKind.origin
                        ):
                            var av = dm.arenas.types.param_slice_view(apsp)
                            if len(av) > 0:
                                pe_work.append((p_mpe, av[0], pat_depth))
                case _:
                    pass
        else:
            var pp = pe_work.pop()
            var p_pe = pp[0]
            var a_pe = pp[1]
            var pat_depth = pp[2]
            if (
                not p_pe.is_valid()
                or not a_pe.is_valid()
                or Int(p_pe.raw) >= len(dm.arenas.param_exprs.nodes)
                or Int(a_pe.raw) >= len(dm.arenas.param_exprs.nodes)
            ):
                continue
            for _ in range(4):
                match dm.arenas.param_exprs.nodes[Int(p_pe.raw)]:
                    case .upcast(iu, _) | .downcast(iu, _) | .value(
                        .symbolic_param_expr(iu)
                    ):
                        if iu.is_valid() and Int(iu.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            p_pe = iu
                            continue
                    case _:
                        pass
                break
            for _ in range(4):
                match dm.arenas.param_exprs.nodes[Int(a_pe.raw)]:
                    case .upcast(iu, _) | .downcast(iu, _) | .value(
                        .symbolic_param_expr(iu)
                    ):
                        if iu.is_valid() and Int(iu.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            a_pe = iu
                            continue
                    case _:
                        pass
                break
            var p_node = dm.arenas.param_exprs.nodes[Int(p_pe.raw)]
            var a_node = dm.arenas.param_exprs.nodes[Int(a_pe.raw)]
            var target_slot = -1
            if case .param_decl_ref(pd, _) = p_node:
                if case .some(k) = decl_to_idx.find(pd):
                    target_slot = k
            elif case .param_index_ref(d, idx, _) = p_node:
                if Int(idx) < n and (
                    d == pat_depth
                    or (
                        d == 0
                        and pat_depth == 1
                        and dm.arenas.decls.is_valid_id(pdecls[Int(idx)])
                        and dm.arenas.decls.get_entry(
                            pdecls[Int(idx)]
                        ).source_kind
                        == DeclOriginSource.mojo_source
                    )
                ):
                    target_slot = Int(idx)
            if (
                target_slot >= 0
                and target_slot < len(slot_filled)
                and (
                    p_specs[target_slot].passing == PassingKind.infer_only
                    or p_specs[target_slot].passing == PassingKind.implicit
                )
            ):
                var new_pv_opt = Optional[PValue](None)
                match a_node:
                    case .value(av):
                        if case .ellipsis_val() = av:
                            pass
                        else:
                            new_pv_opt = Optional[PValue](av)
                    case .type_param(tv, _):
                        new_pv_opt = Optional[PValue](PValue.type_val(tv))
                    case _:
                        new_pv_opt = Optional[PValue](
                            PValue.symbolic_param_expr(a_pe)
                        )
                if new_pv_opt:
                    var new_pv = new_pv_opt.value()
                    if not slot_filled[target_slot]:
                        sub_vals[target_slot] = new_pv
                        slot_filled[target_slot] = True
                    elif _ct_deduced_pvals_conflict(
                        dm, diag, sub_vals[target_slot], new_pv
                    ):
                        var pnm = String(
                            dm.arenas.interner.resolve_ref(
                                p_specs[target_slot].name_sym
                            )
                        )
                        return String(
                            "conflicting deduction for inferred parameter '",
                            pnm,
                            "'",
                        )
                continue
            if p_pe == a_pe and pat_depth == 0:
                continue
            var pvk = (UInt64(p_pe.raw) << 32) | UInt64(a_pe.raw)
            if pat_depth == 0:
                if pvk in seen_pe0:
                    continue
                seen_pe0.add(pvk)
            else:
                var pvkd = pvk ^ (
                    UInt64(pat_depth) * UInt64(0x9E37_79B9_7F4A_7C15)
                )
                if pvkd in seen_pe_deep:
                    continue
                seen_pe_deep.add(pvkd)
            var pt_sub = TypeId.INVALID
            var at_sub = TypeId.INVALID
            match p_node:
                case .value(.type_val(tv)) | .value(
                    .singleton_val(tv)
                ) | .type_param(tv, _):
                    pt_sub = tv
                case _:
                    pass
            match a_node:
                case .value(.type_val(tv)) | .value(
                    .singleton_val(tv)
                ) | .type_param(tv, _):
                    at_sub = tv
                case _:
                    pass
            if pt_sub.is_valid() and at_sub.is_valid():
                t_work.append((pt_sub, at_sub, pat_depth))
    for gi in range(n):
        if (
            gi < len(slot_filled)
            and not slot_filled[gi]
            and (
                p_specs[gi].passing == PassingKind.implicit
                or p_specs[gi].passing == PassingKind.infer_only
            )
        ):
            var gnm = dm.arenas.interner.resolve_ref(p_specs[gi].name_sym)
            if "._mlir_origin" in gnm:
                var matched_oj = -1
                var fallback_oj = -1
                for oj in range(n):
                    if (
                        oj < len(slot_filled)
                        and slot_filled[oj]
                        and oj < len(sub_vals)
                    ):
                        var onm = dm.arenas.interner.resolve_ref(
                            p_specs[oj].name_sym
                        )
                        if onm.byte_length() > 0 and gnm.startswith(onm):
                            matched_oj = oj
                            break
                        if fallback_oj < 0:
                            if case .origin_val(_) = sub_vals[oj]:
                                fallback_oj = oj
                            elif case .struct_val(sv_t, _) = sub_vals[oj]:
                                var stc = dm.arenas.types.resolve_canonical(
                                    sv_t
                                )
                                if stc.is_valid() and Int(stc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .struct_type(osd_r, _) = (
                                        dm.arenas.types.get(stc).kind
                                    ):
                                        var osd = _unwrap_import_decl_sa(
                                            dm, osd_r
                                        )
                                        if dm.arenas.std_symbols.is_kind(
                                            osd, StdSymbolKind.origin
                                        ):
                                            fallback_oj = oj
                var use_oj = matched_oj if matched_oj >= 0 else fallback_oj
                if use_oj >= 0:
                    slot_filled[gi] = True
                    sub_vals[gi] = sub_vals[use_oj]
    return None


def find_unbound_outer_param_in_member_alias(
    outer_decl: DeclId,
    outer_bound_exprs: ImmSpan[ParamExprId, _],
    member_decl: DeclId,
    member_body_expr_in: ParamExprId,
    member_has_own_params_in: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[String]:
    """Returns the first unbound outer parameter name referenced by `member_decl`,
    or `None` if all referenced outer parameters are bound (or none are referenced).

    Handles both `.mojoc` and `.mojo` member aliases with exact De Bruijn depth
    tracking so parameterized static aliases like `ParameterList.of` / `TypeList.of`
    (which reference only their own params at depth 0) never false-positive, while
    genuine unbound outer refs (`Outer.Alias`, `Outer2.M`, `Pair2[Int].M`) always
    report the unbound outer parameter name.
    """
    if not dm.arenas.decls.is_valid_id(outer_decl):
        return None
    if not dm.arenas.decls.has_signature(outer_decl):
        return None
    var ssig = dm.arenas.decls.get_signature(outer_decl).copy()
    if ssig.param_decls.is_empty():
        return None
    var pdecls_v = dm.arenas.decls.decl_ids_view(ssig.param_decls)
    var pdecl_list = List[DeclId](capacity=len(pdecls_v))
    for i in range(len(pdecls_v)):
        pdecl_list.append(pdecls_v[i])

    # Inspect `PassingKind.infer_only` (`//`) parameters on `outer_decl` so both
    # unpadded spans (`Span[Int, o]`) and ellipsis-padded normalized spans
    # (`TypeList[Args.values]` -> `[ellipsis_val(), Args.values]`) treat `//`
    # infer-only params as bound whenever the determining explicit params after
    # `//` are bound, while still flagging genuinely unbound explicit params!
    var is_infer_only_slot = List[Bool](capacity=len(pdecl_list))
    for _ in range(len(pdecl_list)):
        is_infer_only_slot.append(False)
    var s_psp = dm.arenas.decls.get_param_specs(outer_decl)
    if s_psp.is_empty() and ssig.type_id.is_valid():
        var st_c = dm.arenas.types.resolve_canonical(ssig.type_id)
        if st_c.is_valid() and Int(st_c.raw) < Int(dm.arenas.types.count()):
            if case .type_signature(ts_sp) = dm.arenas.types.get(st_c).kind:
                s_psp = ts_sp
    var n_lead_infer = 0
    if not s_psp.is_empty():
        var sp_v = dm.arenas.types.fn_param_slice_view(s_psp)
        for si in range(min(len(sp_v), len(pdecl_list))):
            if sp_v[si].passing == PassingKind.infer_only:
                is_infer_only_slot[si] = True
        var lead_cnt = 0
        for si in range(len(pdecl_list)):
            if is_infer_only_slot[si]:
                lead_cnt += 1
            else:
                break
        var first_is_ell = False
        if len(outer_bound_exprs) > 0:
            var b0 = outer_bound_exprs[0]
            if b0.is_valid() and Int(b0.raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                    Int(b0.raw)
                ]:
                    first_is_ell = True
        if (
            lead_cnt > 0
            and len(outer_bound_exprs) > 0
            and len(outer_bound_exprs) <= len(pdecl_list) - lead_cnt
            and not first_is_ell
        ):
            n_lead_infer = lead_cnt

    var slot_explicitly_bound = List[Bool](capacity=len(pdecl_list))
    var sp_has_default = List[Bool](capacity=len(pdecl_list))
    for _ in range(len(pdecl_list)):
        sp_has_default.append(False)
    if not s_psp.is_empty():
        var sp_dv = dm.arenas.types.fn_param_slice_view(s_psp)
        for si_d in range(min(len(sp_dv), len(pdecl_list))):
            if sp_dv[si_d].has_default:
                sp_has_default[si_d] = True
    for i in range(len(pdecl_list)):
        var is_b = False
        if len(outer_bound_exprs) > 0:
            var bi = i - n_lead_infer
            if bi >= 0 and bi < len(outer_bound_exprs):
                var bpe = outer_bound_exprs[bi]
                if bpe.is_valid():
                    var is_ell = False
                    if Int(bpe.raw) < len(dm.arenas.param_exprs.nodes):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(bpe.raw)]
                        ):
                            is_ell = True
                    if not is_ell:
                        is_b = True
            if not is_b and sp_has_default[i]:
                is_b = True
        slot_explicitly_bound.append(is_b)

    var eff_bound_slots = _mark_infer_only_bound_from_param_types(
        outer_decl,
        pdecl_list,
        s_psp,
        is_infer_only_slot,
        slot_explicitly_bound,
        dm,
        outer_bound_exprs,
        n_lead_infer,
    )

    var unbound_outer = Set[DeclId]()
    var unbound_names = Set[UInt32]()
    for i in range(len(pdecl_list)):
        if not eff_bound_slots[i]:
            unbound_outer.add(pdecl_list[i])
            if dm.arenas.decls.is_valid_id(pdecl_list[i]):
                var psym = dm.arenas.decls.get_entry(pdecl_list[i]).name_sym
                if psym != 0:
                    unbound_names.add(psym)
    if len(unbound_outer) == 0:
        return None

    var member_has_own_params = member_has_own_params_in
    var member_body_expr = member_body_expr_in
    if dm.arenas.decls.is_valid_id(member_decl):
        if not dm.arenas.decls.has_signature(
            member_decl
        ) and not dm.active_decls.contains(member_decl):
            try:
                _ = dm.resolve_decl_signature(diag, member_decl, span)
            except:
                pass
        if not dm.arenas.decls.has_body(
            member_decl
        ) and not dm.active_decls.contains(member_decl):
            try:
                _ = dm.materialize_decl_body(diag, member_decl, span)
            except:
                pass
        if dm.arenas.decls.has_signature(member_decl):
            var hsig = dm.arenas.decls.get_signature(member_decl).copy()
            if not hsig.param_decls.is_empty():
                member_has_own_params = True
            elif hsig.type_id.is_valid():
                var hst = dm.arenas.types.resolve_canonical(hsig.type_id)
                for _ in range(4):
                    if not hst.is_valid() or Int(hst.raw) >= Int(
                        dm.arenas.types.count()
                    ):
                        break
                    if case .meta_type(mi) = dm.arenas.types.get(hst).kind:
                        hst = dm.arenas.types.resolve_canonical(mi)
                    else:
                        break
                if hst.is_valid() and Int(hst.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .generator_type(_, _, _) = dm.arenas.types.get(
                        hst
                    ).kind:
                        member_has_own_params = True
        if not member_body_expr.is_valid():
            if dm.arenas.decls.has_body(member_decl):
                if case .some(cv_pv) = dm.arenas.decls.get_body(
                    member_decl
                ).comptime_value:
                    if case .symbolic_param_expr(spe) = cv_pv:
                        member_body_expr = spe
                    elif case .type_val(tv) = cv_pv:
                        member_body_expr = dm.arenas.param_exprs.make_type(tv)
                    elif case .singleton_val(tv) = cv_pv:
                        member_body_expr = dm.arenas.param_exprs.make_type(tv)
            if (
                not member_body_expr.is_valid()
                and dm.arenas.decls.has_signature(member_decl)
            ):
                var htid = dm.arenas.decls.get_signature(member_decl).type_id
                if htid.is_valid():
                    member_body_expr = dm.arenas.param_exprs.make_type(htid)

    if member_body_expr.is_valid():
        var top_is_generator = False
        if Int(member_body_expr.raw) < len(dm.arenas.param_exprs.nodes):
            var mt_top = TypeId.INVALID
            match dm.arenas.param_exprs.nodes[Int(member_body_expr.raw)]:
                case .value(.type_val(tv)) | .value(
                    .singleton_val(tv)
                ) | .type_param(tv, _):
                    mt_top = tv
                case _:
                    pass
            if mt_top.is_valid():
                var mt_c = dm.arenas.types.resolve_canonical(mt_top)
                for _ in range(4):
                    if not mt_c.is_valid() or Int(mt_c.raw) >= Int(
                        dm.arenas.types.count()
                    ):
                        break
                    if case .meta_type(mi) = dm.arenas.types.get(mt_c).kind:
                        mt_c = dm.arenas.types.resolve_canonical(mi)
                    else:
                        break
                if mt_c.is_valid() and Int(mt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .generator_type(_, _, _) = dm.arenas.types.get(
                        mt_c
                    ).kind:
                        top_is_generator = True

        var init_rel_d: UInt16 = UInt16(1) if (
            member_has_own_params and not top_is_generator
        ) else UInt16(0)
        var work: List[Tuple[UInt8, UInt32, UInt16]] = [
            (UInt8(0), member_body_expr.raw, init_rel_d)
        ]
        var seen = Set[Tuple[UInt8, UInt32, UInt16]]()
        while len(work) > 0:
            var item = work.pop()
            if item in seen:
                continue
            seen.add(item)
            var k = item[0]
            var rel_d = item[2]
            if k == 0:
                var eid = ParamExprId(item[1])
                if not eid.is_valid() or Int(eid.raw) >= len(
                    dm.arenas.param_exprs.nodes
                ):
                    continue
                match dm.arenas.param_exprs.nodes[Int(eid.raw)]:
                    case .param_decl_ref(pd, ptid):
                        if pd in unbound_outer:
                            return String(
                                dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(pd).name_sym
                                )
                            )
                        work.append((UInt8(1), ptid.raw, rel_d))
                    case .param_index_ref(d, idx, ptid):
                        if (
                            d == rel_d
                            and Int(idx) < len(pdecl_list)
                            and pdecl_list[Int(idx)] in unbound_outer
                        ):
                            var pd = pdecl_list[Int(idx)]
                            return String(
                                dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(pd).name_sym
                                )
                            )
                        work.append((UInt8(1), ptid.raw, rel_d))
                    case .quote_node(inner):
                        work.append((UInt8(0), inner.raw, rel_d + 1))
                    case .value(pv):
                        match pv:
                            case .type_val(tid) | .int_val(
                                _, tid
                            ) | .bigint_val(_, _, tid) | .float_val(
                                _, tid
                            ) | .mem_ref_val(
                                _, tid
                            ) | .singleton_val(
                                tid
                            ):
                                work.append((UInt8(1), tid.raw, rel_d))
                            case .origin_val(oid):
                                work.append((UInt8(2), oid.raw, rel_d))
                            case .symbolic_param_expr(se):
                                work.append((UInt8(0), se.raw, rel_d))
                            case .struct_val(tid, sspan) | .param_list_val(
                                tid, sspan
                            ) | .enum_val(tid, _, sspan) | .simd_val(
                                sspan, tid
                            ):
                                work.append((UInt8(1), tid.raw, rel_d))
                                var args = dm.arenas.param_exprs._snapshot_args(
                                    sspan
                                )
                                for ai in range(len(args)):
                                    work.append((UInt8(0), args[ai].raw, rel_d))
                            case .origin_set_val(sspan):
                                var elems = (
                                    dm.arenas.origins.snapshot_origin_set(sspan)
                                )
                                for ei in range(len(elems)):
                                    work.append(
                                        (UInt8(2), elems[ei].origin.raw, rel_d)
                                    )
                                    if case .parametric(pe) = elems[
                                        ei
                                    ].mutability:
                                        work.append((UInt8(0), pe.raw, rel_d))
                            case .ref_pack_val(sspan, oid):
                                work.append((UInt8(2), oid.raw, rel_d))
                                var elems = (
                                    dm.arenas.origins.snapshot_origin_set(sspan)
                                )
                                for ei in range(len(elems)):
                                    work.append(
                                        (UInt8(2), elems[ei].origin.raw, rel_d)
                                    )
                                    if case .parametric(pe) = elems[
                                        ei
                                    ].mutability:
                                        work.append((UInt8(0), pe.raw, rel_d))
                            case .generator_val(_, sspan):
                                var args = dm.arenas.param_exprs._snapshot_args(
                                    sspan
                                )
                                for ai in range(len(args)):
                                    work.append((UInt8(0), args[ai].raw, rel_d))
                            case _:
                                pass
                    case .param_op(_, args_span, rtid) | .param_list_concat(
                        args_span, rtid
                    ):
                        work.append((UInt8(1), rtid.raw, rel_d))
                        var args = dm.arenas.param_exprs._snapshot_args(
                            args_span
                        )
                        for ai in range(len(args)):
                            work.append((UInt8(0), args[ai].raw, rel_d))
                    case .param_identical(args_span):
                        var args = dm.arenas.param_exprs._snapshot_args(
                            args_span
                        )
                        for ai in range(len(args)):
                            work.append((UInt8(0), args[ai].raw, rel_d))
                    case .apply(fe, args_span, rtid):
                        work.append((UInt8(0), fe.raw, rel_d))
                        work.append((UInt8(1), rtid.raw, rel_d))
                        var args = dm.arenas.param_exprs._snapshot_args(
                            args_span
                        )
                        for ai in range(len(args)):
                            work.append((UInt8(0), args[ai].raw, rel_d))
                    case .bind_params(fe, _, vals_span):
                        work.append((UInt8(0), fe.raw, rel_d))
                        var args = dm.arenas.param_exprs._snapshot_args(
                            vals_span
                        )
                        for ai in range(len(args)):
                            work.append((UInt8(0), args[ai].raw, rel_d))
                    case .type_conforms_to_trait(te, _) | .upcast(
                        te, _
                    ) | .downcast(te, _) | .is_refined_type(
                        te, _
                    ) | .origin_set_union(
                        te
                    ) | .unpacked(
                        te
                    ) | .param_list_size(
                        te
                    ):
                        work.append((UInt8(0), te.raw, rel_d))
                    case .struct_extract(te, _, rtid) | .struct_extract_named(
                        te, _, rtid
                    ) | .get_witness(te, _, _, rtid):
                        work.append((UInt8(0), te.raw, rel_d))
                        work.append((UInt8(1), rtid.raw, rel_d))
                    case .reflect_query(_, te, _, aux_e, rtid):
                        work.append((UInt8(0), te.raw, rel_d))
                        if aux_e.is_valid():
                            work.append((UInt8(0), aux_e.raw, rel_d))
                        work.append((UInt8(1), rtid.raw, rel_d))
                    case .param_list_get(e0, e1, rtid) | .param_list_tabulate(
                        e0, e1, rtid
                    ):
                        work.append((UInt8(0), e0.raw, rel_d))
                        work.append((UInt8(0), e1.raw, rel_d))
                        work.append((UInt8(1), rtid.raw, rel_d))
                    case .param_list_reduce(e0, e1, e2, rtid):
                        work.append((UInt8(0), e0.raw, rel_d))
                        work.append((UInt8(0), e1.raw, rel_d))
                        work.append((UInt8(0), e2.raw, rel_d))
                        work.append((UInt8(1), rtid.raw, rel_d))
                    case .type_param(t0, t1):
                        work.append((UInt8(1), t0.raw, rel_d))
                        work.append((UInt8(1), t1.raw, rel_d))
                    case .origin_eq(oa, ob):
                        work.append((UInt8(2), oa.raw, rel_d))
                        work.append((UInt8(2), ob.raw, rel_d))
            elif k == 1:
                var tid = TypeId(item[1])
                var ct = dm.arenas.types.resolve_canonical(tid)
                if not ct.is_valid() or Int(ct.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                match dm.arenas.types.get(ct).kind:
                    case .param_decl_type(pd):
                        if pd in unbound_outer:
                            return String(
                                dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(pd).name_sym
                                )
                            )
                    case .param_index_type(d, idx):
                        if (
                            d == rel_d
                            and Int(idx) < len(pdecl_list)
                            and pdecl_list[Int(idx)] in unbound_outer
                        ):
                            var pd = pdecl_list[Int(idx)]
                            return String(
                                dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(pd).name_sym
                                )
                            )
                    case .struct_type(_, pspan) | .fn_literal(_, pspan):
                        var pv = dm.arenas.types.param_slice_view(pspan)
                        for pi in range(len(pv)):
                            work.append((UInt8(0), pv[pi].raw, rel_d))
                    case .tuple_type(tspan):
                        var tv = dm.arenas.types.type_slice_view(tspan)
                        for ti in range(len(tv)):
                            work.append((UInt8(1), tv[ti].raw, rel_d))
                    case .trait_type(trid):
                        if trid.is_valid() and Int(trid.raw) < Int(
                            dm.arenas.traits.count()
                        ):
                            var tp = dm.arenas.traits.get(trid).params
                            if not tp.is_empty():
                                var tpv = dm.arenas.types.param_slice_view(tp)
                                for pi in range(len(tpv)):
                                    work.append((UInt8(0), tpv[pi].raw, rel_d))
                    case .trait_intersection(tspan):
                        var trv = dm.arenas.types.trait_ref_slice_view(tspan)
                        for ti in range(len(trv)):
                            if trv[ti].is_valid() and Int(trv[ti].raw) < Int(
                                dm.arenas.traits.count()
                            ):
                                var tp = dm.arenas.traits.get(trv[ti]).params
                                if not tp.is_empty():
                                    var tpv = dm.arenas.types.param_slice_view(
                                        tp
                                    )
                                    for pi in range(len(tpv)):
                                        work.append(
                                            (UInt8(0), tpv[pi].raw, rel_d)
                                        )
                    case .pointer_type(inner, _, _) | .meta_type(
                        inner
                    ) | .some_trait(inner) | .param_list_type(inner):
                        work.append((UInt8(1), inner.raw, rel_d))
                    case .ref_type(inner, oid, _):
                        work.append((UInt8(1), inner.raw, rel_d))
                        work.append((UInt8(2), oid.raw, rel_d))
                    case .ref_pack(pe, oid, _):
                        work.append((UInt8(0), pe.raw, rel_d))
                        work.append((UInt8(2), oid.raw, rel_d))
                    case .simd_type(de, se):
                        work.append((UInt8(0), de.raw, rel_d))
                        work.append((UInt8(0), se.raw, rel_d))
                    case .pop_array_type(se, inner):
                        work.append((UInt8(0), se.raw, rel_d))
                        work.append((UInt8(1), inner.raw, rel_d))
                    case .variant_type(pe) | .untagged_union_type(
                        pe
                    ) | .pop_union_type(pe):
                        work.append((UInt8(0), pe.raw, rel_d))
                    case .kgen_struct_type(a, b, c, _):
                        work.append((UInt8(0), a.raw, rel_d))
                        work.append((UInt8(0), b.raw, rel_d))
                        work.append((UInt8(0), c.raw, rel_d))
                    case .func_gen_type_builder(a, b, c, d_e, e_e, f_e):
                        work.append((UInt8(0), a.raw, rel_d))
                        work.append((UInt8(0), b.raw, rel_d))
                        work.append((UInt8(0), c.raw, rel_d))
                        work.append((UInt8(0), d_e.raw, rel_d))
                        work.append((UInt8(0), e_e.raw, rel_d))
                        work.append((UInt8(0), f_e.raw, rel_d))
                    case .type_projection(bt, _, ae):
                        work.append((UInt8(1), bt.raw, rel_d))
                        work.append((UInt8(0), ae.raw, rel_d))
                    case .fn_type(pspan, aspan, rtid, _):
                        var nd = rel_d + 1
                        work.append((UInt8(1), rtid.raw, nd))
                        var pv = dm.arenas.types.fn_param_slice_view(pspan)
                        for pi in range(len(pv)):
                            work.append((UInt8(1), pv[pi].type_id.raw, nd))
                        var av = dm.arenas.types.fn_param_slice_view(aspan)
                        for ai in range(len(av)):
                            work.append((UInt8(1), av[ai].type_id.raw, nd))
                    case .generator_type(pspan, btid, _):
                        var nd = rel_d + 1
                        work.append((UInt8(1), btid.raw, nd))
                        var pv = dm.arenas.types.fn_param_slice_view(pspan)
                        for pi in range(len(pv)):
                            work.append((UInt8(1), pv[pi].type_id.raw, nd))
                    case _:
                        pass
            else:
                var oid = OriginId(item[1])
                if not oid.is_valid() or Int(oid.raw) >= Int(
                    dm.arenas.origins.count()
                ):
                    continue
                if case .parametric(pe) = dm.arenas.origins.mutability_of(oid):
                    work.append((UInt8(0), pe.raw, rel_d))
                match dm.arenas.origins.get(oid):
                    case .param_decl_ref(pd, _):
                        if pd in unbound_outer:
                            return String(
                                dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(pd).name_sym
                                )
                            )
                    case .param_index_ref(d, idx, _):
                        if (
                            d == rel_d
                            and Int(idx) < len(pdecl_list)
                            and pdecl_list[Int(idx)] in unbound_outer
                        ):
                            var pd = pdecl_list[Int(idx)]
                            return String(
                                dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(pd).name_sym
                                )
                            )
                    case .origin_mut_cast(_, inner) | .origin_subtree(
                        inner, _
                    ) | .origin_field(inner, _, _, _) | .interior_origin(
                        inner, _, _
                    ):
                        work.append((UInt8(2), inner.raw, rel_d))
                    case .origin_element(inner, idx_pe, _):
                        work.append((UInt8(2), inner.raw, rel_d))
                        if idx_pe.is_valid():
                            work.append((UInt8(0), idx_pe.raw, rel_d))
                    case .witness_origin(bt, _, _, _):
                        if bt.is_valid():
                            work.append((UInt8(1), bt.raw, rel_d))
                    case .origin_union(uspan, _):
                        var members = dm.arenas.origins.snapshot_union_ids(
                            uspan
                        )
                        for mi in range(len(members)):
                            work.append((UInt8(2), members[mi].raw, rel_d))
                    case _:
                        pass

    # For Mojo source member aliases (including value aliases whose `init_expr`
    # wasn't encoded into `sig.type_id`, e.g. `comptime X = Self.N + 1`), also
    # inspect the alias's AST `init_expr` / `type_ann` for `Self.<unbound>` or
    # unshadowed `<unbound>` references.
    if (
        dm.arenas.decls.is_valid_id(member_decl)
        and dm.arenas.decls.get_entry(member_decl).source_kind
        == DeclOriginSource.mojo_source
        and len(unbound_names) > 0
    ):
        if case .some(aref) = dm.decl_ast_ref.find(member_decl):
            var afid = aref[0]
            var asid = aref[1]
            if dm.files.has_file(afid):
                var a_idx = dm.files.entries[Int(afid.raw)].ast_idx
                if a_idx != 0xFFFF_FFFF and Int(a_idx) < len(dm.files.asts):
                    ref ast = dm.files.asts[Int(a_idx)]
                    if case .comptime_decl(cd_idx) = ast.get_stmt(asid).kind:
                        var cd = ast.get_comptime_decl(cd_idx)
                        var own_names = Set[UInt32]()
                        var ap_v = ast.view_params(cd.params)
                        for pi in range(len(ap_v)):
                            if ap_v[pi].name_sym != 0:
                                own_names.add(ap_v[pi].name_sym)
                        var ework = List[ExprId]()
                        if cd.init_expr.is_valid():
                            ework.append(cd.init_expr)
                        if cd.type_ann.is_valid():
                            ework.append(cd.type_ann)
                        var eseen = Set[ExprId]()
                        while len(ework) > 0:
                            var cur_e = ework.pop()
                            if not cur_e.is_valid() or cur_e in eseen:
                                continue
                            eseen.add(cur_e)
                            match ast.get_expr(cur_e).kind:
                                case .paren(inner):
                                    ework.append(inner)
                                case .decl_ref(sym, _):
                                    if (
                                        sym in unbound_names
                                        and sym not in own_names
                                    ):
                                        return String(
                                            dm.arenas.interner.resolve_ref(sym)
                                        )
                                case .attr_ref(b_e, asym, _):
                                    var bu = ast.unwrap_parens(b_e)
                                    var is_self_b = False
                                    if bu.is_valid():
                                        var bk = ast.get_expr(bu).kind
                                        if case .self_type_lit() = bk:
                                            is_self_b = True
                                        elif case .decl_ref(bsym, _) = bk:
                                            if (
                                                bsym
                                                == StringInterner.SYM_SELF_TYPE
                                            ):
                                                is_self_b = True
                                    if is_self_b:
                                        if asym in unbound_names:
                                            return String(
                                                dm.arenas.interner.resolve_ref(
                                                    asym
                                                )
                                            )
                                    else:
                                        ework.append(b_e)
                                case .call(cal_e, asp) | .subscript(cal_e, asp):
                                    ework.append(cal_e)
                                    var av = ast.view_call_args(asp)
                                    for ai in range(len(av)):
                                        ework.append(av[ai].value)
                                case .magic_call(_, asp):
                                    var av = ast.view_call_args(asp)
                                    for ai in range(len(av)):
                                        ework.append(av[ai].value)
                                case .unary_op(_, inner):
                                    ework.append(inner)
                                case .binary_op(_, lhs, rhs):
                                    ework.append(lhs)
                                    ework.append(rhs)
                                case .if_else(c_e, t_e, f_e):
                                    ework.append(c_e)
                                    ework.append(t_e)
                                    ework.append(f_e)
                                case .slice_lit(s0, s1, s2):
                                    ework.append(s0)
                                    ework.append(s1)
                                    ework.append(s2)
                                case .tuple_lit(esp) | .list_lit(esp):
                                    var ev = ast.view_expr_ids(esp)
                                    for ei in range(len(ev)):
                                        ework.append(ev[ei])
                                case .chained_cmp(esp, _):
                                    var ev = ast.view_expr_ids(esp)
                                    for ei in range(len(ev)):
                                        ework.append(ev[ei])
                                case .dict_lit(dsp) | .set_init_lit(dsp):
                                    var dv = ast.view_dict_entries(dsp)
                                    for di in range(len(dv)):
                                        ework.append(dv[di].key)
                                        ework.append(dv[di].value)
                                case .fn_type(fsi):
                                    var fs = ast.get_fn_sig(fsi)
                                    if fs.return_type.is_valid():
                                        ework.append(fs.return_type)
                                    if fs.error_type.is_valid():
                                        ework.append(fs.error_type)
                                    var fp = ast.view_params(fs.params)
                                    for fi in range(len(fp)):
                                        if fp[fi].type_expr.is_valid():
                                            ework.append(fp[fi].type_expr)
                                    var fa = ast.view_params(fs.args)
                                    for fi in range(len(fa)):
                                        if fa[fi].type_expr.is_valid():
                                            ework.append(fa[fi].type_expr)
                                case .generator_type(psp, bt_e):
                                    ework.append(bt_e)
                                    var gp = ast.view_params(psp)
                                    for gi in range(len(gp)):
                                        if gp[gi].type_expr.is_valid():
                                            ework.append(gp[gi].type_expr)
                                case _:
                                    pass
    return None


def eval_struct_param_slot_for_comptime(
    sd: DeclId,
    pi: Int,
    pv: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[PValue]:
    """Evaluates a variadic struct parameter slot (`*Ts: Trait` / `*vals: T`)
    as a subscriptable `PValue.param_list_val` (packing unpacked trailing args
    `pv[pi:]` or unwrapping a `std.TypeList`/`std.ParameterList` wrapper).
    Returns `None` for non-variadic slots."""
    if not dm.arenas.decls.is_valid_id(sd):
        return None
    var s_psp = dm.arenas.decls.get_param_specs(sd)
    if s_psp.is_empty() and dm.arenas.decls.has_signature(sd):
        var st_c = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(sd).type_id
        )
        if st_c.is_valid() and Int(st_c.raw) < Int(dm.arenas.types.count()):
            if case .type_signature(ts_sp) = dm.arenas.types.get(st_c).kind:
                s_psp = ts_sp
    if s_psp.is_empty():
        return None
    var sp_v = dm.arenas.types.fn_param_slice_view(s_psp)
    if pi < 0 or pi >= len(sp_v):
        return None
    var sp = sp_v[pi]
    if (
        sp.passing != PassingKind.variadic_types
        and sp.passing != PassingKind.variadic_vals
    ):
        return None
    var elem_tid = dm.arenas.types.type_type()
    if sp.type_id.is_valid():
        var pt_c = dm.arenas.types.resolve_canonical(sp.type_id)
        if pt_c.is_valid() and Int(pt_c.raw) < Int(dm.arenas.types.count()):
            if case .param_list_type(inner_t) = dm.arenas.types.get(pt_c).kind:
                elem_tid = inner_t
            else:
                elem_tid = pt_c
    if pi < len(pv) and pi == len(pv) - 1:
        var pev0 = eval_param_expr_with_inliner(
            pv[pi],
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
        if pev0.kind != EvalOutcomeKind.error_poisoned:
            if case .param_list_val(_, _) = pev0.value:
                return pev0.value
            if case .symbolic_param_expr(spe0) = pev0.value:
                if pe_is_variadic_pack_node(dm, spe0):
                    return pev0.value
            var tv_opt: Optional[TypeId] = None
            if case .type_val(tv0) = pev0.value:
                tv_opt = tv0
            elif case .singleton_val(tv0) = pev0.value:
                tv_opt = tv0
            elif case .struct_val(tv0, _) = pev0.value:
                tv_opt = tv0
            if tv_opt:
                var ct0 = dm.arenas.types.resolve_canonical(tv_opt.value())
                if ct0.is_valid() and Int(ct0.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(tsd_r, tpsp) = dm.arenas.types.get(
                        ct0
                    ).kind:
                        var tsd = tsd_r
                        for _ in range(8):
                            if (
                                dm.arenas.decls.is_valid_id(tsd)
                                and dm.arenas.decls.get_entry(tsd).kind
                                == DeclKind.import_decl
                            ):
                                if case .some(ntd) = (
                                    dm.import_resolved_target.get(tsd)
                                ):
                                    tsd = ntd
                                    continue
                            break
                        var tsk = dm.arenas.std_symbols.kind_of_decl(tsd)
                        if (
                            tsk == StdSymbolKind.type_list
                            or tsk == StdSymbolKind.parameter_list
                            or tsk == StdSymbolKind.variadic_list
                        ):
                            var tpv = dm.arenas.types.param_slice_view(tpsp)
                            var val_pe = ParamExprId.INVALID
                            if len(tpv) >= 2:
                                val_pe = tpv[1]
                            elif len(tpv) == 1:
                                val_pe = tpv[0]
                            if val_pe.is_valid():
                                var vev = eval_param_expr_with_inliner(
                                    val_pe,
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
                                if vev.kind != EvalOutcomeKind.error_poisoned:
                                    return vev.value
                                return PValue.symbolic_param_expr(val_pe)
    var elems = List[ParamExprId]()
    for j in range(pi, len(pv)):
        var ev_j = eval_param_expr_with_inliner(
            pv[j],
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
        var el_pe = (
            _pvalue_to_param_expr(
                dm.arenas.param_exprs, ev_j.value
            ) if ev_j.kind
            != EvalOutcomeKind.error_poisoned else pv[j]
        )
        elems.append(el_pe)
    var espan = dm.arenas.param_exprs.push_args(ImmSpan(elems))
    return PValue.param_list_val(elem_tid, espan)


def eval_struct_param_slot_or_pe_for_comptime(
    sd: DeclId,
    pi: Int,
    st_pspan: SliceSpan,
    fallback_pe: ParamExprId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> PValue:
    """Evaluates struct parameter slot `pi` (packing variadic `*Ts`/`*vals`
    slots when applicable, otherwise evaluating `fallback_pe` with symbolic
    fallback on error)."""
    var pv_v = dm.arenas.types.param_slice_view(st_pspan)
    var pv = List[ParamExprId](capacity=len(pv_v))
    for i in range(len(pv_v)):
        pv.append(pv_v[i])
    if case .some(vp) = eval_struct_param_slot_for_comptime(
        sd, pi, pv, dm, diag, ctx, cf_ctx, span
    ):
        return vp
    var pev = eval_param_expr_with_inliner(
        fallback_pe,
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
    return (
        pev.value if pev.kind
        != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
            fallback_pe
        )
    )


def is_self_bound_to_concrete_impl_for_trait_scope(
    dm: DeclMaterializer, ctx: EvalContext, scope: ScopeId
) -> Bool:
    """Returns True when evaluating a default trait comptime alias inside a
    `trait_decl` scope while `Self` is bound in `ctx` to a concrete conforming
    `struct_decl` (e.g. `TensorLayout.all_dims_known` on `Layout[...]`)."""
    var self_bound = ctx.lookup_local(StringInterner.SYM_SELF_TYPE)
    if not self_bound:
        return False
    var stid = TypeId.INVALID
    if case .type_val(tv) = self_bound.value():
        stid = tv
    elif case .singleton_val(tv) = self_bound.value():
        stid = tv
    if not stid.is_valid():
        return False
    var sct = dm.arenas.types.resolve_canonical(stid)
    if not sct.is_valid() or Int(sct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .struct_type(sd_r, _) = dm.arenas.types.get(sct).kind:
        var sd = _unwrap_import_decl_sa(dm, sd_r)
        if not dm.arenas.decls.is_valid_id(sd):
            return False
        if dm.arenas.decls.get_entry(sd).kind != DeclKind.struct_decl:
            return False
    else:
        return False
    var cur = scope
    var steps = 0
    while cur.is_valid() and steps < 8:
        steps += 1
        var od = dm.arenas.scopes.owner_decl_of(cur)
        if dm.arenas.decls.is_valid_id(od):
            var okind = dm.arenas.decls.get_entry(od).kind
            if okind == DeclKind.trait_decl:
                return True
            if (
                okind == DeclKind.struct_decl
                or okind == DeclKind.enum_decl
                or okind == DeclKind.union_decl
            ):
                return False
        cur = dm.arenas.scopes.lexical_parent_of(cur)
    return False


def align_struct_pv_to_pdecls_for_comptime(
    sd: DeclId,
    pdecls: List[DeclId],
    pv: List[ParamExprId],
    mut dm: DeclMaterializer,
) -> List[ParamExprId]:
    """Shifts short struct parameter slices past leading `//` (`infer_only`)
    slots (e.g. `Pointer[Self.Ts[idx]]._mlir_type` binds `Self.T = Self.Ts[idx]`
    at slot 1 instead of `Self.mut` at slot 0)."""
    if len(pv) == 0 or not dm.arenas.decls.is_valid_id(sd):
        return pv.copy()
    var s_psp = dm.arenas.decls.get_param_specs(sd)
    if s_psp.is_empty() and dm.arenas.decls.has_signature(sd):
        var st_c = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(sd).type_id
        )
        if st_c.is_valid() and Int(st_c.raw) < Int(dm.arenas.types.count()):
            if case .type_signature(ts_sp) = dm.arenas.types.get(st_c).kind:
                s_psp = ts_sp
    if s_psp.is_empty():
        return pv.copy()
    var sp_v = dm.arenas.types.fn_param_slice_view(s_psp)
    if (
        len(sp_v) == 2
        and len(pdecls) == 2
        and sp_v[0].passing == PassingKind.infer_only
        and sp_v[0].name_sym != 0
        and ".values" in dm.arenas.interner.resolve_ref(sp_v[0].name_sym)
        and (
            sp_v[1].passing == PassingKind.variadic_vals
            or sp_v[1].passing == PassingKind.variadic_types
        )
    ):
        var b0_pl = pv[0]
        var already_packed = False
        if b0_pl.is_valid() and Int(b0_pl.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            match dm.arenas.param_exprs.nodes[Int(b0_pl.raw)]:
                case .value(.param_list_val(_, _)) | .value(.ellipsis_val()):
                    already_packed = True
                case _:
                    pass
        if not already_packed:
            var pl_pe = dm.arenas.param_exprs.intern(
                ParamExprNode.value(
                    PValue.param_list_val(
                        dm.arenas.types.type_type(),
                        dm.arenas.param_exprs.push_args(ImmSpan(pv)),
                    )
                )
            )
            var packed_out = List[ParamExprId](capacity=2)
            packed_out.append(pl_pe)
            packed_out.append(pl_pe)
            return packed_out^
    if len(pv) >= len(pdecls):
        return pv.copy()
    var lead_cnt = 0
    while lead_cnt < min(len(sp_v), len(pdecls)):
        if sp_v[lead_cnt].passing == PassingKind.infer_only:
            lead_cnt += 1
        else:
            break
    if lead_cnt <= 0 or len(pv) > len(pdecls) - lead_cnt:
        return pv.copy()
    var b0 = pv[0]
    if b0.is_valid() and Int(b0.raw) < len(dm.arenas.param_exprs.nodes):
        match dm.arenas.param_exprs.nodes[Int(b0.raw)]:
            case .value(.ellipsis_val()) | .value(.bool_val(_)):
                return pv.copy()
            case _:
                pass
    var ell = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.ellipsis_val())
    )
    var out = List[ParamExprId](capacity=lead_cnt + len(pv))
    for _ in range(lead_cnt):
        out.append(ell)
    for i in range(len(pv)):
        out.append(pv[i])
    return out^


def lookup_trait_default_alias_for_struct(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sd: DeclId,
    msym: UInt32,
    eff_site: FileSpan,
) -> DeclId:
    """Looks up an inherited default member `alias_decl` (e.g.
    `TensorLayout.all_dims_known`, `CoordLike.is_tuple`) on traits conformed to
    by `sd` (transitively over supertraits)."""
    if (
        not dm.arenas.decls.is_valid_id(sd)
        or not dm.arenas.decls.has_signature(sd)
        or msym == 0
    ):
        return DeclId.INVALID
    var work = List[DeclId]()
    var visited = Set[DeclId]()
    var conf_ids = dm.arenas.conformances.conformances_for_target(sd)
    for ci in range(len(conf_ids)):
        var cspec = dm.arenas.conformances.get(conf_ids[ci]).spec
        if (
            not cspec.is_negated
            and cspec.trait_ref.is_valid()
            and Int(cspec.trait_ref.raw) < Int(dm.arenas.traits.count())
        ):
            var td = _unwrap_import_decl_sa(
                dm, dm.arenas.traits.get(cspec.trait_ref).decl
            )
            if dm.arenas.decls.is_valid_id(td) and not (td in visited):
                visited.add(td)
                work.append(td)
    var ssig = dm.arenas.decls.get_signature(sd).copy()
    if not ssig.conformances.is_empty():
        var c_specs = dm.arenas.decls.conformance_specs_view(ssig.conformances)
        for ci in range(len(c_specs)):
            var cspec = c_specs[ci]
            if (
                not cspec.is_negated
                and cspec.trait_ref.is_valid()
                and Int(cspec.trait_ref.raw) < Int(dm.arenas.traits.count())
            ):
                var td = _unwrap_import_decl_sa(
                    dm, dm.arenas.traits.get(cspec.trait_ref).decl
                )
                if dm.arenas.decls.is_valid_id(td) and not (td in visited):
                    visited.add(td)
                    work.append(td)
    var head = 0
    while head < len(work) and head < 32:
        var td = work[head]
        head += 1
        try:
            _ = dm.resolve_decl_signature(diag, td, eff_site)
            _ = dm.materialize_decl_body(diag, td, eff_site)
        except:
            pass
        if not dm.arenas.decls.has_signature(td):
            continue
        var tsig = dm.arenas.decls.get_signature(td).copy()
        if tsig.members_scope.is_valid():
            var thits = dm.arenas.scopes.lookup_local(tsig.members_scope, msym)
            for ti in range(len(thits)):
                var md = _unwrap_import_decl_sa(dm, thits[ti])
                if not dm.arenas.decls.is_valid_id(md):
                    continue
                if dm.arenas.decls.get_entry(md).kind != DeclKind.alias_decl:
                    continue
                if dm.arenas.decls.has_body(md):
                    var mb = dm.arenas.decls.get_body(md).copy()
                    if mb.init_expr.is_valid() or mb.comptime_value.__bool__():
                        return md
                elif (
                    dm.arenas.decls.get_entry(md).source_kind
                    != DeclOriginSource.mojo_source
                ):
                    return md
                elif case .some(mref) = dm.decl_ast_ref.find(md):
                    if dm.files.has_file(mref[0]):
                        var mai = dm.files.entries[Int(mref[0].raw)].ast_idx
                        if mai != 0xFFFF_FFFF and Int(mai) < len(dm.files.asts):
                            if case .comptime_decl(mcdi) = (
                                dm.files.asts[Int(mai)].get_stmt(mref[1]).kind
                            ):
                                if (
                                    dm.files.asts[Int(mai)]
                                    .get_comptime_decl(mcdi)
                                    .init_expr.is_valid()
                                ):
                                    return md
        if not tsig.conformances.is_empty():
            var sup_c = dm.arenas.decls.conformance_specs_view(
                tsig.conformances
            )
            for si in range(len(sup_c)):
                var scspec = sup_c[si]
                if (
                    not scspec.is_negated
                    and scspec.trait_ref.is_valid()
                    and Int(scspec.trait_ref.raw)
                    < Int(dm.arenas.traits.count())
                ):
                    var std = _unwrap_import_decl_sa(
                        dm, dm.arenas.traits.get(scspec.trait_ref).decl
                    )
                    if dm.arenas.decls.is_valid_id(std) and not (
                        std in visited
                    ):
                        visited.add(std)
                        work.append(std)
    return DeclId.INVALID


def _pe_needs_mojoc_inliner(root_pe: ParamExprId, dm: DeclMaterializer) -> Bool:
    """Fast bounded BFS checking whether `root_pe` contains any `.apply`,
    `.bind_params`, `.get_witness`, `.param_list_tabulate`, `.param_list_reduce`,
    or `.param_list_concat` node that could benefit from `.mojoc` inlining."""
    if not root_pe.is_valid():
        return False
    var seen = Set[UInt32]()
    var seen_t = Set[UInt32]()
    var q = List[ParamExprId]()
    var tq = List[TypeId]()
    q.append(root_pe)
    var head = 0
    var thead = 0
    while (head < len(q) or thead < len(tq)) and (
        len(seen) + len(seen_t)
    ) < 128:
        if head < len(q):
            var cur = q[head]
            head += 1
            if (
                not cur.is_valid()
                or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes)
                or cur.raw in seen
            ):
                continue
            seen.add(cur.raw)
            match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
                case (
                    .apply(_, _, _)
                    | .bind_params(_, _, _)
                    | .get_witness(_, _, _, _)
                    | .param_list_tabulate(_, _, _)
                    | .param_list_reduce(_, _, _, _)
                    | .param_list_concat(_, _)
                ):
                    return True
                case .value(pv):
                    match pv:
                        case .symbolic_param_expr(se):
                            q.append(se)
                        case .type_val(tv) | .singleton_val(tv):
                            tq.append(tv)
                        case .struct_val(sv_t, fsp):
                            tq.append(sv_t)
                            var fa = dm.arenas.param_exprs._snapshot_args(fsp)
                            for fi in range(len(fa)):
                                q.append(fa[fi])
                        case .param_list_val(_, fsp):
                            var fa = dm.arenas.param_exprs._snapshot_args(fsp)
                            for fi in range(len(fa)):
                                q.append(fa[fi])
                        case _:
                            pass
                case .type_param(t0, t1):
                    tq.append(t0)
                    tq.append(t1)
                case .param_op(_, asp, _):
                    var oa = dm.arenas.param_exprs._snapshot_args(asp)
                    for oi in range(len(oa)):
                        q.append(oa[oi])
                case .param_identical(asp):
                    var oa = dm.arenas.param_exprs._snapshot_args(asp)
                    for oi in range(len(oa)):
                        q.append(oa[oi])
                case .struct_extract(b, _, _) | .struct_extract_named(
                    b, _, _
                ) | .upcast(b, _) | .downcast(b, _) | .param_list_size(
                    b
                ) | .quote_node(
                    b
                ) | .unpacked(
                    b
                ):
                    q.append(b)
                case .param_list_get(le, ie, _):
                    q.append(le)
                    q.append(ie)
                case _:
                    pass
        else:
            var tc_raw = tq[thead]
            thead += 1
            if not tc_raw.is_valid() or Int(tc_raw.raw) >= Int(
                dm.arenas.types.count()
            ):
                continue
            var tc = dm.arenas.types.resolve_canonical(tc_raw)
            if (
                not tc.is_valid()
                or Int(tc.raw) >= Int(dm.arenas.types.count())
                or tc.raw in seen_t
            ):
                continue
            seen_t.add(tc.raw)
            match dm.arenas.types.get(tc).kind:
                case .struct_type(_, psp):
                    var pv_s = dm.arenas.types.param_slice_view(psp)
                    for pi in range(len(pv_s)):
                        q.append(pv_s[pi])
                case .meta_type(it) | .ref_type(it, _, _) | .param_list_type(
                    it
                ):
                    tq.append(it)
                case .type_projection(bt, _, ape):
                    tq.append(bt)
                    q.append(ape)
                case _:
                    pass
    return False


def preload_mojoc_inliner_for_pe(
    root_pe: ParamExprId,
    ctx: EvalContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut inliner: ApplyInlinerMemo,
    span: FileSpan,
):
    """Preloads transitive `.mojoc` alias `body_templates` and struct/trait
    member `witness_templates` reachable from `root_pe` into `inliner`
    so `eval_param_expr_with_inliner` can reduce `.mojoc` variadic/witness
    expressions (`_AllStatic`, `_Flattened`, `_IsStaticPredicate`, etc.)."""
    if not root_pe.is_valid():
        return
    var seen_pes = Set[UInt32]()
    var seen_types = Set[UInt32]()
    var seen_structs = List[DeclId]()
    var seen_structs_set = Set[UInt32]()
    var seen_witnesses = List[DeclId]()
    var seen_witnesses_set = Set[UInt32]()
    var pe_queue = List[ParamExprId]()
    var type_queue = List[TypeId]()
    pe_queue.append(root_pe)
    var total_nodes = 0
    var round = 0
    while round < 4 and total_nodes < 1024:
        round += 1
        var pq_head = 0
        var tq_head = 0
        while (
            pq_head < len(pe_queue) or tq_head < len(type_queue)
        ) and total_nodes < 1024:
            if pq_head < len(pe_queue):
                var cur = pe_queue[pq_head]
                pq_head += 1
                if (
                    not cur.is_valid()
                    or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes)
                    or cur.raw in seen_pes
                ):
                    continue
                seen_pes.add(cur.raw)
                total_nodes += 1
                var nd = dm.arenas.param_exprs.nodes[Int(cur.raw)]
                match nd:
                    case .param_decl_ref(gd_r, pt):
                        if pt.is_valid():
                            type_queue.append(pt)
                        var gd = _unwrap_import_decl_sa(dm, gd_r)
                        if case .some(bound_pv) = ctx.lookup_decl(gd_r):
                            pe_queue.append(
                                _pvalue_to_param_expr(
                                    dm.arenas.param_exprs, bound_pv
                                )
                            )
                        elif gd != gd_r:
                            if case .some(bound_pv2) = ctx.lookup_decl(gd):
                                pe_queue.append(
                                    _pvalue_to_param_expr(
                                        dm.arenas.param_exprs, bound_pv2
                                    )
                                )
                        if (
                            dm.arenas.decls.is_valid_id(gd)
                            and dm.arenas.decls.get_entry(gd).kind
                            == DeclKind.alias_decl
                            and dm.arenas.decls.get_entry(gd).source_kind
                            != DeclOriginSource.mojo_source
                        ):
                            if gd not in inliner.body_templates:
                                try:
                                    _ = dm.resolve_decl_signature(
                                        diag, gd, span
                                    )
                                    _ = dm.materialize_decl_body(diag, gd, span)
                                except:
                                    pass
                                if dm.arenas.decls.has_body(gd):
                                    if case .some(cv) = (
                                        dm.arenas.decls.get_body(
                                            gd
                                        ).comptime_value
                                    ):
                                        var tpe = _pvalue_to_param_expr(
                                            dm.arenas.param_exprs, cv
                                        )
                                        inliner.body_templates[gd] = tpe
                                        if gd_r != gd:
                                            inliner.body_templates[gd_r] = tpe
                                        pe_queue.append(tpe)
                            else:
                                if case .some(ex_tpe) = (
                                    inliner.body_templates.find(gd)
                                ):
                                    pe_queue.append(ex_tpe)
                    case .value(pv):
                        match pv:
                            case .generator_val(gd_r, gsp):
                                var gargs = (
                                    dm.arenas.param_exprs._snapshot_args(gsp)
                                )
                                for gi in range(len(gargs)):
                                    pe_queue.append(gargs[gi])
                                var gd = _unwrap_import_decl_sa(dm, gd_r)
                                if (
                                    dm.arenas.decls.is_valid_id(gd)
                                    and dm.arenas.decls.get_entry(gd).kind
                                    == DeclKind.alias_decl
                                    and dm.arenas.decls.get_entry(
                                        gd
                                    ).source_kind
                                    != DeclOriginSource.mojo_source
                                ):
                                    if gd not in inliner.body_templates:
                                        try:
                                            _ = dm.resolve_decl_signature(
                                                diag, gd, span
                                            )
                                            _ = dm.materialize_decl_body(
                                                diag, gd, span
                                            )
                                        except:
                                            pass
                                        if dm.arenas.decls.has_body(gd):
                                            if case .some(cv) = (
                                                dm.arenas.decls.get_body(
                                                    gd
                                                ).comptime_value
                                            ):
                                                var tpe = _pvalue_to_param_expr(
                                                    dm.arenas.param_exprs, cv
                                                )
                                                inliner.body_templates[gd] = tpe
                                                if gd_r != gd:
                                                    inliner.body_templates[
                                                        gd_r
                                                    ] = tpe
                                                pe_queue.append(tpe)
                                    else:
                                        if case .some(ex_tpe) = (
                                            inliner.body_templates.find(gd)
                                        ):
                                            pe_queue.append(ex_tpe)
                            case .type_val(tv) | .singleton_val(tv):
                                type_queue.append(tv)
                            case .struct_val(sv_t, fsp):
                                type_queue.append(sv_t)
                                var fargs = (
                                    dm.arenas.param_exprs._snapshot_args(fsp)
                                )
                                for fi in range(len(fargs)):
                                    pe_queue.append(fargs[fi])
                            case .param_list_val(et, lsp):
                                type_queue.append(et)
                                var largs = (
                                    dm.arenas.param_exprs._snapshot_args(lsp)
                                )
                                for li in range(len(largs)):
                                    pe_queue.append(largs[li])
                            case .symbolic_param_expr(se):
                                pe_queue.append(se)
                            case _:
                                pass
                    case .get_witness(b, _, mdecl, rtid):
                        pe_queue.append(b)
                        type_queue.append(rtid)
                        if mdecl.is_valid() and not (
                            mdecl.raw in seen_witnesses_set
                        ):
                            seen_witnesses_set.add(mdecl.raw)
                            seen_witnesses.append(mdecl)
                    case .apply(fn_e, aspan, rtid):
                        pe_queue.append(fn_e)
                        type_queue.append(rtid)
                        var aargs = dm.arenas.param_exprs._snapshot_args(aspan)
                        for ai in range(len(aargs)):
                            pe_queue.append(aargs[ai])
                    case .bind_params(fn_e, _, bspan):
                        pe_queue.append(fn_e)
                        var bargs = dm.arenas.param_exprs._snapshot_args(bspan)
                        for bi in range(len(bargs)):
                            pe_queue.append(bargs[bi])
                    case .param_op(_, aspan, rtid):
                        type_queue.append(rtid)
                        var oargs = dm.arenas.param_exprs._snapshot_args(aspan)
                        for oi in range(len(oargs)):
                            pe_queue.append(oargs[oi])
                    case .param_identical(aspan):
                        var oargs = dm.arenas.param_exprs._snapshot_args(aspan)
                        for oi in range(len(oargs)):
                            pe_queue.append(oargs[oi])
                    case .param_list_concat(lspan, rtid):
                        type_queue.append(rtid)
                        var largs = dm.arenas.param_exprs._snapshot_args(lspan)
                        for li in range(len(largs)):
                            pe_queue.append(largs[li])
                    case .param_list_size(le):
                        pe_queue.append(le)
                    case .param_list_get(le, ie, rtid):
                        pe_queue.append(le)
                        pe_queue.append(ie)
                        type_queue.append(rtid)
                    case .param_list_tabulate(ce, me, rtid):
                        pe_queue.append(ce)
                        pe_queue.append(me)
                        type_queue.append(rtid)
                    case .param_list_reduce(ie, le, re, rtid):
                        pe_queue.append(ie)
                        pe_queue.append(le)
                        pe_queue.append(re)
                        type_queue.append(rtid)
                    case .struct_extract(b, _, rtid) | .struct_extract_named(
                        b, _, rtid
                    ):
                        pe_queue.append(b)
                        type_queue.append(rtid)
                    case .upcast(b, _) | .downcast(b, _):
                        pe_queue.append(b)
                    case .quote_node(b) | .unpacked(b):
                        pe_queue.append(b)
                    case .type_param(t0, t1):
                        type_queue.append(t0)
                        type_queue.append(t1)
                    case _:
                        pass
            elif tq_head < len(type_queue):
                var t_cur = type_queue[tq_head]
                tq_head += 1
                if not t_cur.is_valid() or Int(t_cur.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                var tc = dm.arenas.types.resolve_canonical(t_cur)
                if (
                    not tc.is_valid()
                    or Int(tc.raw) >= Int(dm.arenas.types.count())
                    or tc.raw in seen_types
                ):
                    continue
                seen_types.add(tc.raw)
                total_nodes += 1
                match dm.arenas.types.get(tc).kind:
                    case .struct_type(sd_r, psp):
                        var sd_rv = sd_r
                        var psp_v = psp
                        var pv_s = dm.arenas.types.param_slice_view(psp_v)
                        for pi in range(len(pv_s)):
                            pe_queue.append(pv_s[pi])
                        var sd = _unwrap_import_decl_sa(dm, sd_rv)
                        if dm.arenas.decls.is_valid_id(sd) and not (
                            sd.raw in seen_structs_set
                        ):
                            seen_structs_set.add(sd.raw)
                            seen_structs.append(sd)
                        if sd_rv.is_valid() and not (
                            sd_rv.raw in seen_structs_set
                        ):
                            seen_structs_set.add(sd_rv.raw)
                            seen_structs.append(sd_rv)
                    case .meta_type(in_t) | .ref_type(
                        in_t, _, _
                    ) | .param_list_type(in_t):
                        type_queue.append(in_t)
                    case .generator_type(_, bt, _):
                        type_queue.append(bt)
                    case .type_projection(bt, _, ape):
                        type_queue.append(bt)
                        pe_queue.append(ape)
                    case .tuple_type(tsp):
                        var tv = dm.arenas.types.type_slice_view(tsp)
                        for ti in range(len(tv)):
                            type_queue.append(tv[ti])
                    case _:
                        pass
        pe_queue.clear()
        type_queue.clear()
        var added_w = False
        for si in range(len(seen_structs)):
            var sd_raw = seen_structs[si]
            var sd = _unwrap_import_decl_sa(dm, sd_raw)
            if not dm.arenas.decls.is_valid_id(sd):
                continue
            for wi in range(len(seen_witnesses)):
                var mdecl = seen_witnesses[wi]
                var wkey = (UInt64(sd_raw.raw) << 32) | UInt64(mdecl.raw)
                if wkey in inliner.witness_templates:
                    continue
                if not dm.arenas.decls.is_valid_id(mdecl):
                    continue
                var msym = dm.arenas.decls.get_entry(mdecl).name_sym
                if msym == 0:
                    continue
                try:
                    _ = dm.resolve_decl_signature(diag, sd, span)
                    _ = dm.materialize_decl_body(diag, sd, span)
                except:
                    pass
                var target_md = DeclId.INVALID
                if dm.arenas.decls.has_signature(sd):
                    var msc = dm.arenas.decls.get_signature(sd).members_scope
                    if msc.is_valid():
                        var mhits = dm.arenas.scopes.lookup_local(msc, msym)
                        for hi in range(len(mhits)):
                            var hm = _unwrap_import_decl_sa(dm, mhits[hi])
                            if (
                                dm.arenas.decls.is_valid_id(hm)
                                and dm.arenas.decls.get_entry(hm).kind
                                == DeclKind.alias_decl
                            ):
                                target_md = hm
                                break
                if not target_md.is_valid():
                    target_md = lookup_trait_default_alias_for_struct(
                        dm, diag, sd, msym, span
                    )
                if not target_md.is_valid():
                    continue
                try:
                    _ = dm.resolve_decl_signature(diag, target_md, span)
                    _ = dm.materialize_decl_body(diag, target_md, span)
                except:
                    pass
                if dm.arenas.decls.has_body(target_md):
                    if case .some(wcv) = dm.arenas.decls.get_body(
                        target_md
                    ).comptime_value:
                        var wpe = _pvalue_to_param_expr(
                            dm.arenas.param_exprs, wcv
                        )
                        if dm.arenas.decls.has_signature(sd):
                            var sd_pds = dm.arenas.decls.decl_ids_view(
                                dm.arenas.decls.get_signature(sd).param_decls
                            )
                            if len(sd_pds) > 0:
                                var sd_dmap = Dict[DeclId, ParamExprId]()
                                for spi in range(len(sd_pds)):
                                    var spd = sd_pds[spi]
                                    if dm.arenas.decls.is_valid_id(spd):
                                        var spt = dm.arenas.decls.get_signature(
                                            spd
                                        ).type_id if dm.arenas.decls.has_signature(
                                            spd
                                        ) else dm.arenas.types.type_type()
                                        sd_dmap[
                                            spd
                                        ] = dm.arenas.param_exprs.intern(
                                            ParamExprNode.param_index_ref(
                                                0, UInt16(spi), spt
                                            )
                                        )
                                if len(sd_dmap) > 0:
                                    wpe = _subst_decl_refs_in_pe_eval(
                                        wpe, sd_dmap, dm
                                    )
                        inliner.witness_templates[wkey] = wpe
                        var wkey_u = (UInt64(sd.raw) << 32) | UInt64(mdecl.raw)
                        inliner.witness_templates[wkey_u] = wpe
                        pe_queue.append(wpe)
                        added_w = True
        if not added_w:
            break


def _fold_reflect_queries_in_ct_result(
    res: EvalResult,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> EvalResult:
    if res.kind == EvalOutcomeKind.error_poisoned:
        return res.copy()
    var tid = TypeId.INVALID
    var is_singleton = False
    if case .type_val(t0) = res.value:
        tid = t0
    elif case .singleton_val(t0) = res.value:
        tid = t0
        is_singleton = True
    if not tid.is_valid():
        return res.copy()
    var tc = dm.arenas.types.resolve_canonical(tid)
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return res.copy()
    if case .struct_type(sd_r, psp_r) = dm.arenas.types.get(tc).kind:
        var sd_v = sd_r
        var psp_v = psp_r
        if psp_v.is_empty():
            return res.copy()
        var pv_s = dm.arenas.types.param_slice_view(psp_v)
        var pv = List[ParamExprId](capacity=len(pv_s))
        var has_rq = False
        for k in range(len(pv_s)):
            pv.append(pv_s[k])
            if pv_s[k].is_valid() and Int(pv_s[k].raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .reflect_query(_, _, _, _, _) = (
                    dm.arenas.param_exprs.nodes[Int(pv_s[k].raw)]
                ):
                    has_rq = True
        if not has_rq:
            return res.copy()
        var new_pes = List[ParamExprId](capacity=len(pv))
        var any_ch = False
        for k in range(len(pv)):
            var pk = pv[k]
            if pk.is_valid() and Int(pk.raw) < len(dm.arenas.param_exprs.nodes):
                if case .reflect_query(
                    rop, tgt_pe, aux_idx, aux_expr, res_tid
                ) = (dm.arenas.param_exprs.nodes[Int(pk.raw)]):
                    var rop_v = rop
                    var tgt_v = tgt_pe
                    var aux_v = aux_idx
                    var aux_e_v = aux_expr
                    var rtid_v = res_tid
                    var rr = eval_reflect_query(
                        rop_v,
                        tgt_v,
                        aux_v,
                        rtid_v,
                        ctx,
                        dm,
                        diag,
                        cf_ctx.memo.inliner,
                        cf_ctx.config.target,
                        span,
                        aux_e_v,
                    )
                    if rr.kind == EvalOutcomeKind.error_poisoned:
                        return rr^
                    if rr.kind == EvalOutcomeKind.folded:
                        new_pes.append(
                            _pvalue_to_param_expr(
                                dm.arenas.param_exprs, rr.value
                            )
                        )
                        any_ch = True
                        continue
            new_pes.append(pk)
        if any_ch:
            var new_t = dm.arenas.types.intern(
                TypeKind.struct_type(
                    sd_v, dm.arenas.types.intern_param_slice(ImmSpan(new_pes))
                )
            )
            return EvalResult.ok(
                PValue.singleton_val(
                    new_t
                ) if is_singleton else PValue.type_val(new_t)
            )
    return res.copy()


def _subst_outer_bound_pe_for_mojoc_alias(
    pe_in: ParamExprId,
    gd: DeclId,
    prior_bound_span: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> ParamExprId:
    var pe = pe_in
    if not gd.is_valid() or prior_bound_span.is_empty():
        return pe
    var pb_args = dm.arenas.param_exprs._snapshot_args(prior_bound_span)
    var outer_sd = DeclId.INVALID
    var outer_pes = List[ParamExprId]()
    var o_info = _extract_leading_outer_struct_gen_info(
        dm, diag, gd, pb_args, span
    )
    if o_info[0]:
        outer_sd = o_info[1]
        var ov = dm.arenas.types.param_slice_view(o_info[2])
        for oi in range(len(ov)):
            outer_pes.append(ov[oi])
    else:
        var ge_p = dm.arenas.decls.get_entry(gd).parent_decl
        var pu = _unwrap_import_decl_sa(dm, ge_p)
        if dm.arenas.decls.is_valid_id(pu):
            outer_sd = pu
            outer_pes = pb_args.copy()
    if len(outer_pes) == 0:
        return pe
    var all_o = True
    for oi in range(len(outer_pes)):
        if not outer_pes[oi].is_valid():
            all_o = False
            break
    var orepl = IndexParameterReplacer.full(
        ImmSpan(outer_pes)
    ) if all_o else IndexParameterReplacer.partial(ImmSpan(outer_pes))
    var q_in = dm.arenas.param_exprs.intern(ParamExprNode.quote_node(pe))
    var q_sub = orepl.replace_expr(
        q_in,
        dm.arenas.param_exprs,
        dm.arenas.types,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        diag,
        span,
    )
    if q_sub.is_valid() and Int(q_sub.raw) < len(dm.arenas.param_exprs.nodes):
        if case .quote_node(unq) = dm.arenas.param_exprs.nodes[Int(q_sub.raw)]:
            pe = unq
    if dm.arenas.decls.is_valid_id(outer_sd) and dm.arenas.decls.has_signature(
        outer_sd
    ):
        var opds = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(outer_sd).param_decls
        )
        var odmap = Dict[DeclId, ParamExprId]()
        for oi in range(min(len(opds), len(outer_pes))):
            if opds[oi].is_valid() and outer_pes[oi].is_valid():
                odmap[opds[oi]] = outer_pes[oi]
        if len(odmap) > 0:
            var dhook = DeclMapSubstHook(
                odmap,
                fold_ops=False,
                unwrap_upcast=False,
            )
            pe = run_ir_transform_pe(
                pe,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                dhook,
            )
    return pe


def eval_mojoc_pe_with_preloaded_inliner(
    pe: ParamExprId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    """Evaluates a `.mojoc` `ParamExprId`, isolating transitive `.mojoc`
    `body_templates`/`witness_templates` inside a bounded local `ApplyInlinerMemo`
    and bounded local `EvalBudget` so recursive symbolic `.mojoc` templates can
    never pollute `cf_ctx.memo.inliner` or exhaust the caller's step budget."""
    if _pe_needs_mojoc_inliner(pe, dm):
        var local_inliner = ApplyInlinerMemo()
        preload_mojoc_inliner_for_pe(pe, ctx, dm, diag, local_inliner, span)
        var saved_budget = ctx.budget.copy()
        ctx.budget = EvalBudget(
            max_steps=4096,
            steps_used=0,
            max_loop_iters=4096,
            loop_unroll_warn_threshold=4096,
            max_vmem_bytes=saved_budget.max_vmem_bytes,
            vmem_bytes_used=saved_budget.vmem_bytes_used,
            max_call_depth=24,
            call_depth=0,
            cancel=saved_budget.cancel,
            was_cancelled=saved_budget.was_cancelled,
        )
        var sp_tok = ctx.begin_speculative_diags()
        var loc_ev = eval_param_expr_with_inliner(
            pe,
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            local_inliner,
            diag,
            span,
            emit_div_zero_error=emit_div_zero_error,
        )
        ctx.budget = saved_budget^
        if loc_ev.kind != EvalOutcomeKind.error_poisoned:
            ctx.end_speculative_diags(sp_tok, diag, commit=True)
            return _fold_reflect_queries_in_ct_result(
                loc_ev, dm, diag, ctx, cf_ctx, span
            )
        ctx.discard_speculative_diags(sp_tok, diag)
        ctx.end_speculative_diags(sp_tok, diag, commit=False)
    var ev_f = eval_param_expr_with_inliner(
        pe,
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        cf_ctx.memo.inliner,
        diag,
        span,
        emit_div_zero_error=emit_div_zero_error,
    )
    return _fold_reflect_queries_in_ct_result(ev_f, dm, diag, ctx, cf_ctx, span)


def eval_mojoc_alias_body_for_dag(
    gd: DeclId,
    gsig_type_id: TypeId,
    is_partial: Bool,
    partial_binds: List[ParamExprId],
    eff_pes: List[ParamExprId],
    prior_bound_span: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
    require_comptime: Bool,
) -> Optional[EvalResult]:
    """Substitutes and evaluates a `.mojoc` parametric alias body (both
    `comptime_value` and `meta_type` signature fallback), returning `None` if
    neither applies."""
    if dm.arenas.decls.has_body(gd):
        if case .some(cv) = dm.arenas.decls.get_body(gd).comptime_value:
            var cv_pe = _subst_outer_bound_pe_for_mojoc_alias(
                _pvalue_to_param_expr(dm.arenas.param_exprs, cv),
                gd,
                prior_bound_span,
                dm,
                diag,
                eff_site,
            )
            var repl = IndexParameterReplacer.partial(
                ImmSpan(partial_binds)
            ) if is_partial and len(
                partial_binds
            ) > 0 else IndexParameterReplacer.full(
                ImmSpan(eff_pes)
            )
            var sub_pe = repl.replace_expr(
                cv_pe,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                diag,
                eff_site,
            )
            if dm.arenas.decls.is_valid_id(
                gd
            ) and dm.arenas.decls.has_signature(gd):
                var gpds = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(gd).param_decls
                )
                ref use_gpes = partial_binds if (
                    is_partial and len(partial_binds) > 0
                ) else eff_pes
                var gdmap = Dict[DeclId, ParamExprId]()
                for gi in range(min(len(gpds), len(use_gpes))):
                    if gpds[gi].is_valid() and use_gpes[gi].is_valid():
                        gdmap[gpds[gi]] = use_gpes[gi]
                if len(gdmap) > 0:
                    var ghook = DeclMapSubstHook(
                        gdmap,
                        fold_ops=False,
                        unwrap_upcast=False,
                    )
                    sub_pe = run_ir_transform_pe(
                        sub_pe,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        ghook,
                    )
            return eval_mojoc_pe_with_preloaded_inliner(
                sub_pe,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                require_comptime,
            )
    if gsig_type_id.is_valid():
        var gct = dm.arenas.types.resolve_canonical(gsig_type_id)
        if gct.is_valid() and Int(gct.raw) < Int(dm.arenas.types.count()):
            if case .meta_type(inner_t) = dm.arenas.types.get(gct).kind:
                var repl = IndexParameterReplacer.partial(
                    ImmSpan(partial_binds)
                ) if is_partial and len(
                    partial_binds
                ) > 0 else IndexParameterReplacer.full(
                    ImmSpan(eff_pes)
                )
                var sub_t = repl.replace_type(
                    inner_t,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    diag,
                    eff_site,
                )
                return EvalResult.ok(PValue.type_val(sub_t))
    return None


def append_unpacked_alias_sub_arg(
    sr_val: PValue,
    pl_unw_opt: Optional[PValue],
    kw: UInt32,
    expr_id: ExprId,
    ast_idx: UInt32,
    is_star: Bool,
    mut vals: List[PValue],
    mut pes: List[ParamExprId],
    mut kw_vals: List[Tuple[UInt32, PValue]],
    mut kws: List[UInt32],
    mut bools: List[Bool],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
):
    """Appends an evaluated subscript argument to a `sub_alias_collect` frame,
    expanding `*pack` (`AstArgUnpackStyle.star` / `AstUnaryOp.unpack_star`) into
    individual elements when `pl_unw_opt` yields a concrete `param_list_val`."""
    if is_star:
        var pl_val = pl_unw_opt.value() if pl_unw_opt else sr_val
        for _ in range(3):
            if case .symbolic_param_expr(pl_spe) = pl_val:
                var pl_spe_v = pl_spe
                var pl_ev = eval_mojoc_pe_with_preloaded_inliner(
                    pl_spe_v, dm, diag, ctx, cf_ctx, span, False
                )
                if pl_ev.kind != EvalOutcomeKind.error_poisoned:
                    pl_val = pl_ev.value
                    if case .symbolic_param_expr(pl_spe2) = pl_val:
                        if pl_spe2.is_valid() and Int(pl_spe2.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(pl_inner) = (
                                dm.arenas.param_exprs.nodes[Int(pl_spe2.raw)]
                            ):
                                pl_val = pl_inner
                else:
                    break
            elif case .struct_val(sv_t, _) = pl_val:
                var sv_c = dm.arenas.types.resolve_canonical(sv_t)
                var unwrapped_sv = False
                if sv_c.is_valid() and Int(sv_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(sv_sd_r, sv_psp) = dm.arenas.types.get(
                        sv_c
                    ).kind:
                        var sv_sd = _unwrap_import_decl_sa(dm, sv_sd_r)
                        var sv_sk = dm.arenas.std_symbols.kind_of_decl(sv_sd)
                        if (
                            sv_sk == StdSymbolKind.type_list
                            or sv_sk == StdSymbolKind.parameter_list
                        ):
                            var sv_pv = dm.arenas.types.param_slice_view(sv_psp)
                            var vpe = sv_pv[1] if len(sv_pv) >= 2 else (
                                sv_pv[0] if len(sv_pv)
                                == 1 else ParamExprId.INVALID
                            )
                            if vpe.is_valid() and Int(vpe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .value(vpv) = (
                                    dm.arenas.param_exprs.nodes[Int(vpe.raw)]
                                ):
                                    pl_val = vpv
                                else:
                                    pl_val = PValue.symbolic_param_expr(vpe)
                                unwrapped_sv = True
                if not unwrapped_sv:
                    break
            else:
                break
        if case .param_list_val(_, el_span) = pl_val:
            var els = dm.arenas.param_exprs._snapshot_args(el_span)
            for ei in range(len(els)):
                var eev = eval_param_expr_with_inliner(
                    els[ei],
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
                var epv = (
                    eev.value if eev.kind
                    != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                        els[ei]
                    )
                )
                vals.append(epv)
                kw_vals.append((UInt32(0), epv))
                pes.append(_pvalue_to_param_expr(dm.arenas.param_exprs, epv))
                kws.append(UInt32(0))
                bools.append(False)
            return
    var is_hole = False
    var gu_s = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if gu_s.is_valid():
        match dm.files.asts[Int(ast_idx)].get_expr(gu_s).kind:
            case .ellipsis_lit() | .discard_lit():
                is_hole = True
            case .decl_ref(gsym_s, _):
                if gsym_s == StringInterner.SYM_WILDCARD:
                    is_hole = True
            case _:
                pass
    vals.append(sr_val)
    kw_vals.append((kw, sr_val))
    pes.append(_pvalue_to_param_expr(dm.arenas.param_exprs, sr_val))
    kws.append(kw)
    bools.append(is_hole)


def narrow_mut_origin_pval_for_imm_param(
    pval: PValue,
    param_ty_in: TypeId,
    mut dm: DeclMaterializer,
    pdecl: DeclId = DeclId.INVALID,
) -> PValue:
    """Narrows a `MutOrigin` or parametric `Origin` `PValue.origin_val` to
    `OriginMutability.imm()` via `intern_mut_cast` when the parameter type
    explicitly requires `ImmOrigin` (`Origin[mut=False]`)."""
    var param_ty = param_ty_in
    if (
        not param_ty.is_valid()
        and pdecl.is_valid()
        and dm.arenas.decls.has_signature(pdecl)
    ):
        param_ty = dm.arenas.decls.get_signature(pdecl).type_id
    if not param_ty.is_valid():
        return pval
    var pv_copy = pval
    if case .origin_val(oid_in) = pv_copy:
        var oid_v = oid_in
        if (
            not oid_v.is_valid()
            or Int(oid_v.raw) >= Int(dm.arenas.origins.count())
            or dm.arenas.origins.mutability_of(oid_v) == OriginMutability.imm()
        ):
            return pval
        var pt_c = dm.arenas.types.resolve_canonical(param_ty)
        var pt_hops = 0
        while pt_hops < 6:
            pt_hops += 1
            if not pt_c.is_valid() or Int(pt_c.raw) >= Int(
                dm.arenas.types.count()
            ):
                return pval
            var pt_k0 = dm.arenas.types.get(pt_c).kind
            if case .generator_type(_, bt_o, _) = pt_k0:
                pt_c = dm.arenas.types.resolve_canonical(bt_o)
            elif case .meta_type(mt_o) = pt_k0:
                pt_c = dm.arenas.types.resolve_canonical(mt_o)
            elif case .ref_type(rt_o, _, _) = pt_k0:
                pt_c = dm.arenas.types.resolve_canonical(rt_o)
            elif case .type_projection(_, proj_md_o, proj_pe_o) = pt_k0:
                if (
                    not dm.arenas.decls.is_valid_id(proj_md_o)
                    and proj_pe_o.is_valid()
                    and Int(proj_pe_o.raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    var u_tp_o = TypeId.INVALID
                    var pnd_o = dm.arenas.param_exprs.nodes[Int(proj_pe_o.raw)]
                    match pnd_o:
                        case .type_param(itv_o, _):
                            u_tp_o = itv_o
                        case .value(.type_val(itv_o)) | .value(
                            .singleton_val(itv_o)
                        ):
                            u_tp_o = itv_o
                        case _:
                            pass
                    if u_tp_o.is_valid():
                        var next_c_o = dm.arenas.types.resolve_canonical(u_tp_o)
                        if next_c_o != pt_c:
                            pt_c = next_c_o
                            continue
                break
            else:
                break
        var req_imm = False
        if pt_c.is_valid() and Int(pt_c.raw) < Int(dm.arenas.types.count()):
            var pt_k = dm.arenas.types.get(pt_c).kind
            match pt_k:
                case .origin_type(om_p):
                    req_imm = om_p == OriginMutability.imm()
                case .struct_type(osd_p, opsp_p):
                    var osd_v = osd_p
                    var opsp_v = opsp_p
                    var osd_u = _unwrap_import_decl_sa(dm, osd_v)
                    var osk = dm.arenas.std_symbols.kind_of_decl(osd_u)
                    if osk == StdSymbolKind.imm_origin:
                        req_imm = True
                    elif (
                        osk == StdSymbolKind.origin
                        or osk == StdSymbolKind.origin_set
                    ) and not opsp_v.is_empty():
                        var opv_all = dm.arenas.types.param_slice_view(opsp_v)
                        var ok_i = 0
                        var ok_done = False
                        while ok_i < len(opv_all) and not ok_done:
                            var opv0 = opv_all[ok_i]
                            ok_i += 1
                            var uw_o = 0
                            while (
                                uw_o < 4
                                and opv0.is_valid()
                                and Int(opv0.raw)
                                < len(dm.arenas.param_exprs.nodes)
                            ):
                                uw_o += 1
                                var opk = dm.arenas.param_exprs.nodes[
                                    Int(opv0.raw)
                                ]
                                if case .upcast(uo, _) = opk:
                                    opv0 = uo
                                elif case .downcast(uo, _) = opk:
                                    opv0 = uo
                                else:
                                    break
                            if opv0.is_valid() and Int(opv0.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                var opv_nd = dm.arenas.param_exprs.nodes[
                                    Int(opv0.raw)
                                ]
                                if case .value(.bool_val(bv_o)) = opv_nd:
                                    req_imm = not bv_o
                                    ok_done = True
                                elif case .value(
                                    .struct_val(sv_t_o, bfspan_o)
                                ) = opv_nd:
                                    var sv_c_o = (
                                        dm.arenas.types.resolve_canonical(
                                            sv_t_o
                                        )
                                    )
                                    var is_std_b_o = False
                                    if sv_c_o.is_valid() and Int(
                                        sv_c_o.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .struct_type(bsd_o, _) = (
                                            dm.arenas.types.get(sv_c_o).kind
                                        ):
                                            var bsd_ou = _unwrap_import_decl_sa(
                                                dm, bsd_o
                                            )
                                            if dm.arenas.std_symbols.is_kind(
                                                bsd_ou, StdSymbolKind.bool_type
                                            ):
                                                is_std_b_o = True
                                    if is_std_b_o:
                                        var bflds_o = dm.arenas.param_exprs._snapshot_args(
                                            bfspan_o
                                        )
                                        if (
                                            len(bflds_o) == 1
                                            and bflds_o[0].is_valid()
                                            and Int(bflds_o[0].raw)
                                            < len(dm.arenas.param_exprs.nodes)
                                        ):
                                            var bf0_nd = (
                                                dm.arenas.param_exprs.nodes[
                                                    Int(bflds_o[0].raw)
                                                ]
                                            )
                                            if case .value(
                                                .bool_val(bv_o2)
                                            ) = bf0_nd:
                                                req_imm = not bv_o2
                                                ok_done = True
                                    elif case .value(
                                        .origin_val(oid_p)
                                    ) = opv_nd:
                                        if oid_p.is_valid() and Int(
                                            oid_p.raw
                                        ) < Int(dm.arenas.origins.count()):
                                            var om_p2 = (
                                                dm.arenas.origins.mutability_of(
                                                    oid_p
                                                )
                                            )
                                            if om_p2 == OriginMutability.imm():
                                                req_imm = True
                                                ok_done = True
                                            elif (
                                                om_p2 == OriginMutability.mut()
                                            ):
                                                req_imm = False
                                                ok_done = True
                case _:
                    pass
        if req_imm:
            return PValue.origin_val(
                dm.arenas.origins.intern_mut_cast(oid_v, OriginMutability.imm())
            )
    return pval
