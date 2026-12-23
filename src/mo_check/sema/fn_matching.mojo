"""Unified non-generic `FnWitnessMatcher` and de-genericized trait conformance witness resolution."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import (
    EvalContext,
    EvalOutcomeKind,
)
from mo_check.eval.sig_finalize import materialize_and_finalize_decl_sig
from mo_check.eval.comptime_cf import (
    is_floating_dtype_code,
    resolve_mojo_source_alias_refs_in_pe,
)
from mo_check.eval.propositions import discharge_constraint_list
from mo_check.eval.stage1_fold import (
    ApplyInlinerMemo,
    eval_param_expr_with_inliner,
)
from mo_check.ir.decls import (
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclSignature,
)
from mo_check.ir.ids import (
    ConformanceId,
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import (
    ConformanceSourceKind,
    WitnessKind,
    WitnessRecord,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.param_helpers import (
    _fn_metadata_or_default,
    _is_self_decl_type,
    _norm_unrepaired_self_arg,
    _snapshot_fn_params,
    _subst_witness_trait_type,
    _unpack_fn_or_generator_sig,
    is_origin_struct_type,
    is_std_none_or_none_struct_type,
    pre_align_param,
    subst_trait_self_type,
    unwrap_import_decl_fast,
)
from mo_check.sema.solver_ctx import (
    M4InferenceState,
    are_fn_access_contracts_compatible,
    canonicalize_simd_type_for_unify,
    is_effectively_raising_eval,
    unify_types,
)
from mo_check.sema.traits import (
    _check_strict_assoc_origin_coverage,
    _classify_param_decl_is_type,
    _is_defaulted_associated_alias,
    _is_origin_req_type_for_coverage,
    _is_trait_method_default_impl,
    _resolve_attr_ref_for_alias_chase,
    _trait_name,
    _type_name_for_diag,
    _unwrap_import_decl_safe,
    _unwrap_meta_tid,
    check_synthesized_copy_fields_conform,
    check_trait_conformance_sema,
)
from mo_check.sema.traits_cond import _tr_unwrap_dtype_pe
from mo_check.syntax.ast import AstBinaryOp, AstMagicKind


enum FnWitnessMatchVerdict(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case matched
    case mismatch_signature
    case mismatch_staticness
    case mismatch_async
    case mismatch_mutability_or_convention
    case inconclusive


def _conventions_compatible_for_witness(
    impl_conv: ArgConvention, trait_conv: ArgConvention
) -> Bool:
    if impl_conv == trait_conv:
        return True
    match (impl_conv, trait_conv):
        case (.imm, .imm):
            return True
        case (.owned_var, .deinit_arg) | (.deinit_arg, .owned_var):
            return True
        case _:
            return False


def _resolve_closed_type_proj_for_witness(
    tid: TypeId,
    mut eval_ctx: EvalContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    """Resolves closed `.mojoc` `TypeKind.type_projection(type_type, INVALID, pe)`
    type-alias nodes (e.g. `Int` / `Float64` return types in `Sized.__len__`,
    `Intable.__int__`, `Floatable.__float__`) via `eval_param_expr_with_inliner`.
    """
    var cur = tid
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= Int(dm.arenas.types.count()):
            break
        var ct = dm.arenas.types.resolve_canonical(cur)
        if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
            break
        var nxt = cur
        if case .type_projection(base_t, member_d, pe) = dm.arenas.types.get(
            ct
        ).kind:
            var base_c = base_t
            var member_c = member_d
            var pe_c = pe
            if not dm.arenas.decls.is_valid_id(member_c) and pe_c.is_valid():
                var is_type_base = not base_c.is_valid()
                if base_c.is_valid() and Int(base_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    var bc = dm.arenas.types.resolve_canonical(base_c)
                    if bc.is_valid() and Int(bc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .type_type() = dm.arenas.types.get(bc).kind:
                            is_type_base = True
                if is_type_base:
                    var inliner = ApplyInlinerMemo()
                    var _sp_tmp_diag = diag.begin_spec_scope()
                    var sv_steps = eval_ctx.budget.steps_used
                    var ev = eval_param_expr_with_inliner(
                        pe_c,
                        eval_ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        inliner,
                        diag,
                        use_site,
                        emit_div_zero_error=False,
                    )
                    diag.end_spec_scope_rollback(_sp_tmp_diag)
                    eval_ctx.budget.steps_used = sv_steps
                    if ev.kind == EvalOutcomeKind.folded:
                        match ev.value:
                            case .type_val(tv) | .singleton_val(tv):
                                if tv.is_valid() and tv != cur:
                                    nxt = tv
                            case _:
                                pass
                    elif Int(pe_c.raw) < len(dm.arenas.param_exprs.nodes):
                        if case .type_param(
                            inner_tv, _
                        ) = dm.arenas.param_exprs.nodes[Int(pe_c.raw)]:
                            if inner_tv.is_valid() and inner_tv != cur:
                                nxt = inner_tv
        if nxt == cur:
            break
        cur = nxt
    return cur


def _bind_trait_assoc_alias_witness_assumptions(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    trait_decl: DeclId,
    target_type: TypeId,
    mut self_map: Dict[DeclId, ParamExprId],
    use_site: FileSpan,
):
    """Binds each trait associated `alias_decl` (e.g. `CoordLike.DTYPE`,
    `CoordLike.ParamListType`) to the target struct's implementing alias (and
    its direct `Self.<param>` target, e.g. `SIMD.DTYPE = Self.dtype`) inside
    `self_map` and `eval_ctx.assumptions` for witness signature matching."""
    if not dm.arenas.decls.is_valid_id(
        trait_decl
    ) or not dm.arenas.decls.has_signature(trait_decl):
        return
    var tc = pre_align_param(target_type, dm.arenas.types)
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return
    var target_sd = DeclId.INVALID
    if case .struct_type(tsd_r, _) = dm.arenas.types.get(tc).kind:
        target_sd = unwrap_import_decl_fast(dm, tsd_r)
    if not dm.arenas.decls.is_valid_id(
        target_sd
    ) or not dm.arenas.decls.has_signature(target_sd):
        return
    var tr_scope = dm.arenas.decls.get_signature(trait_decl).members_scope
    var imp_scope = dm.arenas.decls.get_signature(target_sd).members_scope
    if not tr_scope.is_valid() or not imp_scope.is_valid():
        return
    if Int(tr_scope.raw) >= len(dm.arenas.scopes._scopes):
        return
    var tr_alias_decls = List[DeclId]()
    for kv in dm.arenas.scopes._scopes[Int(tr_scope.raw)].bindings.items():
        var dlist = dm.arenas.scopes.lookup_local(tr_scope, kv.key)
        for di in range(len(dlist)):
            var ad = unwrap_import_decl_fast(dm, dlist[di])
            if (
                dm.arenas.decls.is_valid_id(ad)
                and dm.arenas.decls.get_entry(ad).kind == DeclKind.alias_decl
            ):
                tr_alias_decls.append(ad)
    if len(tr_alias_decls) == 0:
        return
    var type_t = dm.arenas.types.type_type()
    var imp_pds = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(target_sd).param_decls
    )
    var imp_pds_copy = List[DeclId](capacity=len(imp_pds))
    for ipi in range(len(imp_pds)):
        var ipd = imp_pds[ipi]
        imp_pds_copy.append(ipd)
        if dm.arenas.decls.is_valid_id(ipd):
            var ipd_t = dm.arenas.decls.get_signature(
                ipd
            ).type_id if dm.arenas.decls.has_signature(ipd) else type_t
            var ipd_pe = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(ipd, ipd_t)
            )
            var ipd_pe_ty = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(ipd, type_t)
            )
            var pir1_pe = dm.arenas.param_exprs.intern(
                ParamExprNode.param_index_ref(1, UInt16(ipi), ipd_t)
            )
            var pir1_pe_ty = dm.arenas.param_exprs.intern(
                ParamExprNode.param_index_ref(1, UInt16(ipi), type_t)
            )
            eval_ctx.assumptions.union_eq(ipd_pe, pir1_pe)
            eval_ctx.assumptions.union_eq(ipd_pe_ty, pir1_pe_ty)
            eval_ctx.assumptions.union_eq(ipd_pe, ipd_pe_ty)
            eval_ctx.assumptions.union_eq(pir1_pe, pir1_pe_ty)
    for ti in range(len(tr_alias_decls)):
        var tr_ad = tr_alias_decls[ti]
        var tr_sym = dm.arenas.decls.get_entry(tr_ad).name_sym
        var ihits = dm.arenas.scopes.lookup_local(imp_scope, tr_sym)
        var imp_ad = DeclId.INVALID
        for ii in range(len(ihits)):
            var cand_i = unwrap_import_decl_fast(dm, ihits[ii])
            if (
                dm.arenas.decls.is_valid_id(cand_i)
                and dm.arenas.decls.get_entry(cand_i).kind
                == DeclKind.alias_decl
            ):
                imp_ad = cand_i
                break
        if not imp_ad.is_valid():
            continue
        if not dm.arenas.decls.has_signature(imp_ad):
            try:
                _ = dm.resolve_decl_signature(diag, imp_ad, use_site)
            except:
                pass
        var tr_ad_t = dm.arenas.decls.get_signature(
            tr_ad
        ).type_id if dm.arenas.decls.has_signature(tr_ad) else type_t
        var imp_ad_t = dm.arenas.decls.get_signature(
            imp_ad
        ).type_id if dm.arenas.decls.has_signature(imp_ad) else type_t
        var tr_pe_ty = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(tr_ad, type_t)
        )
        var imp_pe_ty = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(imp_ad, type_t)
        )
        var tr_pe_sig = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(tr_ad, tr_ad_t)
        )
        var imp_pe_sig = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(imp_ad, imp_ad_t)
        )
        eval_ctx.assumptions.union_eq(tr_pe_ty, imp_pe_ty)
        eval_ctx.assumptions.union_eq(tr_pe_sig, imp_pe_sig)
        eval_ctx.assumptions.union_eq(tr_pe_ty, tr_pe_sig)
        eval_ctx.assumptions.union_eq(imp_pe_ty, imp_pe_sig)
        var target_pe = imp_pe_sig
        var imp_ent = dm.arenas.decls.get_entry(imp_ad).copy()
        if imp_ent.source_kind == DeclOriginSource.mojo_source:
            if case .some(aref) = dm.decl_ast_ref.find(imp_ad):
                if dm.files.has_file(aref[0]):
                    var a_idx = dm.files.entries[Int(aref[0].raw)].ast_idx
                    if a_idx != 0xFFFF_FFFF and Int(a_idx) < len(dm.files.asts):
                        if case .comptime_decl(cd_i) = (
                            dm.files.asts[Int(a_idx)].get_stmt(aref[1]).kind
                        ):
                            var cd_n = dm.files.asts[
                                Int(a_idx)
                            ].get_comptime_decl(cd_i)
                            if (
                                cd_n.params.is_empty()
                                and cd_n.init_expr.is_valid()
                            ):
                                var iu = dm.files.asts[
                                    Int(a_idx)
                                ].unwrap_parens(cd_n.init_expr)
                                if iu.is_valid():
                                    var ik = (
                                        dm.files.asts[Int(a_idx)]
                                        .get_expr(iu)
                                        .kind
                                    )
                                    var p_sym_r = UInt32(0)
                                    if case .decl_ref(ds_r, _) = ik:
                                        p_sym_r = ds_r
                                    elif case .attr_ref(ab_r, ms_r, _) = ik:
                                        var abu_r = dm.files.asts[
                                            Int(a_idx)
                                        ].unwrap_parens(ab_r)
                                        if abu_r.is_valid():
                                            var abk_r = (
                                                dm.files.asts[Int(a_idx)]
                                                .get_expr(abu_r)
                                                .kind
                                            )
                                            if case .self_type_lit() = abk_r:
                                                p_sym_r = ms_r
                                            elif case .decl_ref(
                                                abs_r, _
                                            ) = abk_r:
                                                if (
                                                    abs_r
                                                    == StringInterner.SYM_SELF_TYPE
                                                ):
                                                    p_sym_r = ms_r
                                    if p_sym_r != 0:
                                        for ipi in range(len(imp_pds_copy)):
                                            var pd_c = imp_pds_copy[ipi]
                                            if (
                                                dm.arenas.decls.is_valid_id(
                                                    pd_c
                                                )
                                                and dm.arenas.decls.get_entry(
                                                    pd_c
                                                ).name_sym
                                                == p_sym_r
                                            ):
                                                var pd_t = dm.arenas.decls.get_signature(
                                                    pd_c
                                                ).type_id if dm.arenas.decls.has_signature(
                                                    pd_c
                                                ) else type_t
                                                var pd_pe = dm.arenas.param_exprs.intern(
                                                    ParamExprNode.param_decl_ref(
                                                        pd_c, pd_t
                                                    )
                                                )
                                                var pd_pe_ty = dm.arenas.param_exprs.intern(
                                                    ParamExprNode.param_decl_ref(
                                                        pd_c, type_t
                                                    )
                                                )
                                                eval_ctx.assumptions.union_eq(
                                                    tr_pe_sig, pd_pe
                                                )
                                                eval_ctx.assumptions.union_eq(
                                                    imp_pe_sig, pd_pe
                                                )
                                                eval_ctx.assumptions.union_eq(
                                                    tr_pe_ty, pd_pe_ty
                                                )
                                                target_pe = pd_pe
                                                self_map[imp_ad] = pd_pe
                                                break
        self_map[tr_ad] = target_pe


def _normalize_witness_assoc_pe(
    pe: ParamExprId,
    self_map: Dict[DeclId, ParamExprId],
    mut dm: DeclMaterializer,
    depth: Int = 0,
) -> ParamExprId:
    """Recursively rewrites bound trait associated alias projections inside `pe`
    using `self_map` (e.g. `Self._shape_types[i]` -> `Self.shape_types[i]`,
    `*_NestedDynamicCoord[out_dtype, *Self._shape_types]`)."""
    if (
        depth > 6
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return pe
    var nk = dm.arenas.param_exprs.nodes[Int(pe.raw)]
    match nk:
        case .param_decl_ref(pd, _):
            if case .some(mapped_pe) = self_map.find(pd):
                return mapped_pe
            return pe
        case .unpacked(in_pe):
            var n_in = _normalize_witness_assoc_pe(
                in_pe, self_map, dm, depth + 1
            )
            if n_in != in_pe:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.unpacked(n_in)
                )
            return pe
        case .type_param(it_p, _):
            var itc = pre_align_param(it_p, dm.arenas.types)
            if itc.is_valid() and Int(itc.raw) < Int(dm.arenas.types.count()):
                if case .type_projection(_, md_tp, _) = dm.arenas.types.get(
                    itc
                ).kind:
                    if case .some(mapped_pe) = self_map.find(md_tp):
                        return mapped_pe
            var n_it = _normalize_witness_assoc_projections_in_type(
                it_p, self_map, dm, depth + 1
            )
            if n_it != it_p:
                return dm.arenas.param_exprs.make_type(n_it)
            return pe
        case .value(.type_val(it_p)) | .value(.singleton_val(it_p)):
            var itc = pre_align_param(it_p, dm.arenas.types)
            if itc.is_valid() and Int(itc.raw) < Int(dm.arenas.types.count()):
                if case .type_projection(_, md_tp, _) = dm.arenas.types.get(
                    itc
                ).kind:
                    if case .some(mapped_pe) = self_map.find(md_tp):
                        return mapped_pe
            var n_it = _normalize_witness_assoc_projections_in_type(
                it_p, self_map, dm, depth + 1
            )
            if n_it != it_p:
                return dm.arenas.param_exprs.make_type(n_it)
            return pe
        case .param_list_get(b_pe, i_pe, rt_p):
            var nb = _normalize_witness_assoc_pe(b_pe, self_map, dm, depth + 1)
            var ni = _normalize_witness_assoc_pe(i_pe, self_map, dm, depth + 1)
            var nrt = _normalize_witness_assoc_projections_in_type(
                rt_p, self_map, dm, depth + 1
            )
            if nb != b_pe or ni != i_pe or nrt != rt_p:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.param_list_get(nb, ni, nrt)
                )
            return pe
        case .apply(c_pe, args_sp, rt_p):
            var nc = _normalize_witness_assoc_pe(c_pe, self_map, dm, depth + 1)
            var av_raw = dm.arenas.param_exprs.args_view(args_sp)
            var av = List[ParamExprId](capacity=len(av_raw))
            for ai in range(len(av_raw)):
                av.append(av_raw[ai])
            var nav = List[ParamExprId](capacity=len(av))
            var a_chg = False
            for ai in range(len(av)):
                var na = _normalize_witness_assoc_pe(
                    av[ai], self_map, dm, depth + 1
                )
                if na != av[ai]:
                    a_chg = True
                nav.append(na)
            var nrt = _normalize_witness_assoc_projections_in_type(
                rt_p, self_map, dm, depth + 1
            )
            if nc != c_pe or a_chg or nrt != rt_p:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.apply(
                        nc,
                        dm.arenas.param_exprs.push_args(ImmSpan(nav)),
                        nrt,
                    )
                )
            return pe
        case .struct_extract_named(b_pe, msym_s, rt_p):
            var nb = _normalize_witness_assoc_pe(b_pe, self_map, dm, depth + 1)
            if nb != b_pe:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.struct_extract_named(nb, msym_s, rt_p)
                )
            return pe
        case _:
            return pe


def _normalize_witness_assoc_projections_in_type(
    tid: TypeId,
    self_map: Dict[DeclId, ParamExprId],
    mut dm: DeclMaterializer,
    depth: Int = 0,
) -> TypeId:
    """Recursively rewrites bound trait associated alias projections inside `tid`
    (e.g. `Coord[*Self.ParamListType]`, `Self._shape_types[i]`,
    `Coord[*_NestedDynamicCoord[out_dtype, *Self._shape_types]]`) using `self_map`.
    """
    if depth > 6:
        return tid
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid
    match dm.arenas.types.get(ct).kind:
        case .struct_type(sd_r, pspan):
            var sd_r_v = sd_r
            var pspan_v = pspan
            if pspan_v.is_empty():
                return tid
            var pv_raw = dm.arenas.types.param_slice_view(pspan_v)
            var pv = List[ParamExprId](capacity=len(pv_raw))
            for pi_s in range(len(pv_raw)):
                pv.append(pv_raw[pi_s])
            var new_pv = List[ParamExprId](capacity=len(pv))
            var changed = False
            for pi in range(len(pv)):
                var npe = _normalize_witness_assoc_pe(
                    pv[pi], self_map, dm, depth + 1
                )
                if npe != pv[pi]:
                    changed = True
                new_pv.append(npe)
            if changed:
                return dm.arenas.types.intern(
                    TypeKind.struct_type(
                        sd_r_v,
                        dm.arenas.types.intern_param_slice(ImmSpan(new_pv)),
                    )
                )
        case .type_projection(tp_base, tp_md, tp_pe):
            var tp_base_v = tp_base
            var tp_md_v = tp_md
            var tp_pe_v = tp_pe
            if dm.arenas.decls.is_valid_id(tp_md_v):
                if case .some(mapped_pe) = self_map.find(tp_md_v):
                    if mapped_pe.is_valid() and Int(mapped_pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(mapped_pe.raw)]:
                            case .param_decl_ref(mpd, _):
                                if (
                                    dm.arenas.decls.is_valid_id(mpd)
                                    and dm.arenas.decls.get_entry(mpd).kind
                                    == DeclKind.param_decl
                                ):
                                    return dm.arenas.types.intern(
                                        TypeKind.param_decl_type(mpd)
                                    )
                            case .value(.type_val(mtv)) | .value(
                                .singleton_val(mtv)
                            ) | .type_param(mtv, _):
                                return mtv
                            case _:
                                pass
            var n_tpb = _normalize_witness_assoc_projections_in_type(
                tp_base_v, self_map, dm, depth + 1
            ) if tp_base_v.is_valid() else tp_base_v
            var n_tpe = _normalize_witness_assoc_pe(
                tp_pe_v, self_map, dm, depth + 1
            ) if tp_pe_v.is_valid() else tp_pe_v
            if n_tpb != tp_base_v or n_tpe != tp_pe_v:
                return dm.arenas.types.intern(
                    TypeKind.type_projection(n_tpb, tp_md_v, n_tpe)
                )
        case .ref_type(r_in, r_o, r_as):
            var r_in_v = r_in
            var r_o_v = r_o
            var r_as_v = r_as
            var n_rin = _normalize_witness_assoc_projections_in_type(
                r_in_v, self_map, dm, depth + 1
            )
            if n_rin != r_in_v:
                return dm.arenas.types.intern(
                    TypeKind.ref_type(n_rin, r_o_v, r_as_v)
                )
        case .simd_type(s_dt, s_sz):
            var s_dt_v = s_dt
            var s_sz_v = s_sz
            var n_dt = _normalize_witness_assoc_pe(
                s_dt_v, self_map, dm, depth + 1
            )
            var n_sz = _normalize_witness_assoc_pe(
                s_sz_v, self_map, dm, depth + 1
            )
            if n_dt != s_dt_v or n_sz != s_sz_v:
                return dm.arenas.types.intern(TypeKind.simd_type(n_dt, n_sz))
        case _:
            pass
    return tid


def _is_type_or_trait_bound_kind(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .type_type()
            | .trait_type(_)
            | .trait_intersection(_)
            | .some_trait(_)
            | .type_projection(_, _, _)
            | .param_decl_type(_)
            | .param_index_type(_, _)
        ):
            return True
        case _:
            return False


def _param_types_compatible_for_witness(
    sub_imp_param_t: TypeId,
    sub_param_t: TypeId,
    mut m4: M4InferenceState,
    mut eval_ctx: EvalContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> Bool:
    """Checks `[...]` parameter type compatibility between an impl method and a trait method.
    """
    if not sub_imp_param_t.is_valid() or not sub_param_t.is_valid():
        return True
    var imp_t = _resolve_closed_type_proj_for_witness(
        sub_imp_param_t, eval_ctx, dm, diag, use_site
    )
    var tr_t = _resolve_closed_type_proj_for_witness(
        sub_param_t, eval_ctx, dm, diag, use_site
    )
    if unify_types(
        m4,
        eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        imp_t,
        tr_t,
    ):
        return True
    var c_imp = canonicalize_simd_type_for_unify(dm, imp_t)
    var c_tr = canonicalize_simd_type_for_unify(dm, tr_t)
    if (c_imp != imp_t or c_tr != tr_t) and unify_types(
        m4,
        eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        c_imp,
        c_tr,
    ):
        return True
    # Allow trait/type-kind parameter bounds (e.g. `.mojoc` `type_type` vs `AnyType`,
    # or contravariant/refined trait bounds), while strictly rejecting mismatched value
    # parameter kinds like `[S: String]` vs `[N: Int]`.
    if _is_type_or_trait_bound_kind(dm, imp_t) and _is_type_or_trait_bound_kind(
        dm, tr_t
    ):
        return True
    if is_origin_struct_type(dm, imp_t) and is_origin_struct_type(dm, tr_t):
        return True
    return False


def _normalize_assoc_proj_or_index_to_param_decl(
    tid: TypeId,
    tt_sd: DeclId,
    self_depth: UInt16,
    mut dm: DeclMaterializer,
) -> TypeId:
    """Normalizes `type_projection` / `param_index_type` against `tt_sd.param_decls`.
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return tid
    match dm.arenas.types.get(tid).kind:
        case .type_projection(_, md, pe):
            var md_c = md
            var pe_c = pe
            if (
                dm.arenas.decls.is_valid_id(md_c)
                and dm.arenas.decls.get_entry(md_c).kind == DeclKind.param_decl
            ):
                return dm.arenas.types.intern(TypeKind.param_decl_type(md_c))
            if (
                not dm.arenas.decls.is_valid_id(md_c)
                and pe_c.is_valid()
                and Int(pe_c.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .value(.string_val(msym)) = dm.arenas.param_exprs.nodes[
                    Int(pe_c.raw)
                ]:
                    var tt_pds = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(tt_sd).param_decls
                    )
                    for i in range(len(tt_pds)):
                        if (
                            dm.arenas.decls.is_valid_id(tt_pds[i])
                            and dm.arenas.decls.get_entry(tt_pds[i]).name_sym
                            == msym
                        ):
                            return dm.arenas.types.intern(
                                TypeKind.param_decl_type(tt_pds[i])
                            )
        case .param_index_type(pi_d, pi_i):
            if pi_d <= 1 or pi_d == self_depth:
                var tt_pds = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(tt_sd).param_decls
                )
                if Int(pi_i) < len(tt_pds) and dm.arenas.decls.is_valid_id(
                    tt_pds[Int(pi_i)]
                ):
                    return dm.arenas.types.intern(
                        TypeKind.param_decl_type(tt_pds[Int(pi_i)])
                    )
        case _:
            pass
    return tid


@inline(.never)
def _collect_assoc_alias_candidate_types(
    mhd: DeclId,
    tt_sd: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    mut al_cands: List[TypeId],
) -> Tuple[ExprId, UInt32]:
    """Collects candidate resolved types from an associated alias's signature,
    comptime value, and optional `.mojo_source` AST RHS."""
    var al_t = pre_align_param(
        dm.arenas.decls.get_signature(mhd).type_id, dm.arenas.types
    )
    if al_t.is_valid() and Int(al_t.raw) < Int(dm.arenas.types.count()):
        if case .generator_type(_, al_bt, _) = dm.arenas.types.get(al_t).kind:
            al_t = pre_align_param(al_bt, dm.arenas.types)
    al_t = _unwrap_meta_tid(dm.arenas.types, al_t)
    if al_t.is_valid() and Int(al_t.raw) < Int(dm.arenas.types.count()):
        al_cands.append(al_t)

    if not dm.arenas.decls.has_body(mhd) and not dm.active_decls.contains(mhd):
        try:
            _ = dm.materialize_decl_body(diag, mhd, use_site)
        except:
            pass
    if dm.arenas.decls.has_body(mhd):
        if case .some(mhd_cv) = dm.arenas.decls.get_body(mhd).comptime_value:
            match mhd_cv:
                case .type_val(mbt) | .singleton_val(mbt):
                    var mbt_c = pre_align_param(mbt, dm.arenas.types)
                    if mbt_c.is_valid() and Int(mbt_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .generator_type(_, mbt_gb, _) = (
                            dm.arenas.types.get(mbt_c).kind
                        ):
                            mbt_c = pre_align_param(mbt_gb, dm.arenas.types)
                    mbt_c = _unwrap_meta_tid(dm.arenas.types, mbt_c)
                    if mbt_c.is_valid() and Int(mbt_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        al_cands.append(mbt_c)
                case .symbolic_param_expr(mhd_spe):
                    if mhd_spe.is_valid() and Int(mhd_spe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(mhd_spe.raw)]:
                            case .param_decl_ref(mpd, _):
                                al_cands.append(
                                    dm.arenas.types.intern(
                                        TypeKind.param_decl_type(mpd)
                                    )
                                )
                            case .param_index_ref(mp_d, mp_i, _):
                                al_cands.append(
                                    dm.arenas.types.intern(
                                        TypeKind.param_index_type(mp_d, mp_i)
                                    )
                                )
                            case .struct_extract_named(_, msen_s, _):
                                var tt_pds_m = dm.arenas.decls.decl_ids_view(
                                    dm.arenas.decls.get_signature(
                                        tt_sd
                                    ).param_decls
                                )
                                for tpm_i in range(len(tt_pds_m)):
                                    if (
                                        dm.arenas.decls.is_valid_id(
                                            tt_pds_m[tpm_i]
                                        )
                                        and dm.arenas.decls.get_entry(
                                            tt_pds_m[tpm_i]
                                        ).name_sym
                                        == msen_s
                                    ):
                                        al_cands.append(
                                            dm.arenas.types.intern(
                                                TypeKind.param_decl_type(
                                                    tt_pds_m[tpm_i]
                                                )
                                            )
                                        )
                                        break
                            case _:
                                pass
                case _:
                    pass

    # Optional AST RHS resolution for `.mojo_source` aliases (`comptime Element = Self.T` / `Foo[...]`)
    var mhd_init_expr = ExprId.INVALID
    var mhd_ai = UInt32(0xFFFF_FFFF)
    if (
        dm.arenas.decls.get_entry(mhd).source_kind
        == DeclOriginSource.mojo_source
    ):
        if case .some(mhd_aref) = dm.decl_ast_ref.find(mhd):
            if dm.files.has_file(mhd_aref[0]):
                mhd_ai = dm.files.entries[Int(mhd_aref[0].raw)].ast_idx
                if mhd_ai != 0xFFFF_FFFF and Int(mhd_ai) < len(dm.files.asts):
                    if case .comptime_decl(mhd_cdi) = (
                        dm.files.asts[Int(mhd_ai)].get_stmt(mhd_aref[1]).kind
                    ):
                        mhd_init_expr = (
                            dm.files.asts[Int(mhd_ai)]
                            .get_comptime_decl(mhd_cdi)
                            .init_expr
                        )

    if mhd_init_expr.is_valid():
        var mhd_iu = dm.files.asts[Int(mhd_ai)].unwrap_parens(mhd_init_expr)
        if mhd_iu.is_valid():
            var mhd_ek = dm.files.asts[Int(mhd_ai)].get_expr(mhd_iu).kind
            var mhd_bsym = UInt32(0)
            var mhd_is_self_attr = False
            match mhd_ek:
                case .attr_ref(_, as_m, _):
                    mhd_bsym = as_m
                    mhd_is_self_attr = True
                case .decl_ref(ds_m, _):
                    mhd_bsym = ds_m
                case .subscript(sub_b_m, _):
                    var sbu_m = dm.files.asts[Int(mhd_ai)].unwrap_parens(
                        sub_b_m
                    )
                    if sbu_m.is_valid():
                        if case .decl_ref(sb_ds, _) = (
                            dm.files.asts[Int(mhd_ai)].get_expr(sbu_m).kind
                        ):
                            mhd_bsym = sb_ds
                case _:
                    pass
            if mhd_bsym != 0:
                var tt_pds_a = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(tt_sd).param_decls
                )
                for tp_ai in range(len(tt_pds_a)):
                    if (
                        dm.arenas.decls.is_valid_id(tt_pds_a[tp_ai])
                        and dm.arenas.decls.get_entry(tt_pds_a[tp_ai]).name_sym
                        == mhd_bsym
                    ):
                        al_cands.append(
                            dm.arenas.types.intern(
                                TypeKind.param_decl_type(tt_pds_a[tp_ai])
                            )
                        )
                        break
                if not mhd_is_self_attr:
                    var rh_m = dm.arenas.scopes.lookup_lexical(
                        dm.arenas.decls.get_entry(mhd).scope, mhd_bsym
                    )
                    for rhi_m in range(len(rh_m)):
                        var rd_m = _unwrap_import_decl_safe(dm, rh_m[rhi_m])
                        if (
                            dm.arenas.decls.is_valid_id(rd_m)
                            and dm.arenas.decls.get_entry(rd_m).kind
                            == DeclKind.struct_decl
                        ):
                            al_cands.append(
                                dm.arenas.types.intern(
                                    TypeKind.struct_type(rd_m, SliceSpan.EMPTY)
                                )
                            )
                            break

    return (mhd_init_expr, mhd_ai)


@inline(.never)
def _match_assoc_alias_fallback_ast_head(
    sir_eff: TypeId,
    mhd: DeclId,
    tt_sd: DeclId,
    mhd_init_expr: ExprId,
    mhd_ai: UInt32,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> Bool:
    """Fallback AST head comparison (`comptime Iter = MyIter[...]` vs `-> MyIter[...]`).
    """
    var ir_sd2 = DeclId.INVALID
    var ir_pd2 = DeclId.INVALID
    match dm.arenas.types.get(sir_eff).kind:
        case .struct_type(ir_sd_r2, _):
            ir_sd2 = _unwrap_import_decl_safe(dm, ir_sd_r2)
        case .param_decl_type(ir_pd_r2):
            ir_pd2 = _unwrap_import_decl_safe(dm, ir_pd_r2)
        case _:
            pass
    if not ir_sd2.is_valid() and not ir_pd2.is_valid():
        return False

    var mu = dm.files.asts[Int(mhd_ai)].unwrap_parens(mhd_init_expr)
    if mu.is_valid():
        var mu_kind = dm.files.asts[Int(mhd_ai)].get_expr(mu).kind
        if case .subscript(msb, _) = mu_kind:
            mu = dm.files.asts[Int(mhd_ai)].unwrap_parens(msb)
    if not mu.is_valid():
        return False

    var muk = dm.files.asts[Int(mhd_ai)].get_expr(mu).kind
    var mhd_sc = dm.arenas.decls.get_entry(mhd).scope
    if ir_pd2.is_valid() and dm.arenas.decls.is_valid_id(ir_pd2):
        var ir_p_sym = dm.arenas.decls.get_entry(ir_pd2).name_sym
        if case .attr_ref(_, am_sym, _) = muk:
            if am_sym == ir_p_sym:
                return True
        elif case .decl_ref(dr_p_sym, _) = muk:
            if dr_p_sym == ir_p_sym:
                return True
    elif ir_sd2.is_valid():
        match muk:
            case .self_type_lit():
                if tt_sd == ir_sd2:
                    return True
            case .decl_ref(rh_sym, _):
                var rh_sym_v = rh_sym
                if rh_sym_v == StringInterner.SYM_SELF_TYPE:
                    if tt_sd == ir_sd2:
                        return True
                elif mhd_sc.is_valid():
                    var rh_hits: List[DeclId]
                    try:
                        rh_hits = dm.lookup_in_scope_with_wildcards(
                            diag, mhd_sc, rh_sym_v, use_site
                        )
                    except:
                        rh_hits = dm.arenas.scopes.lookup_lexical(
                            mhd_sc, rh_sym_v
                        )
                    for rhi in range(len(rh_hits)):
                        if _unwrap_import_decl_safe(dm, rh_hits[rhi]) == ir_sd2:
                            return True
            case _:
                pass
    return False


@inline(.never)
def _match_witness_assoc_return_alias(
    ir_c: TypeId,
    tr_c: TypeId,
    target_type: TypeId,
    self_depth: UInt16,
    mut m4: M4InferenceState,
    mut eval_ctx: EvalContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> Bool:
    """Matches an impl return type against a trait associated-type return
    (e.g. `Self.Element`, `Self.IteratorType[...]`) by consulting `target_type`'s
    implementing `alias_decl` signature, `comptime_value`, and AST RHS."""
    if (
        not ir_c.is_valid()
        or not tr_c.is_valid()
        or Int(ir_c.raw) >= Int(dm.arenas.types.count())
        or Int(tr_c.raw) >= Int(dm.arenas.types.count())
    ):
        return False

    # 1. Both sides are associated projections referencing the same member name.
    if case .type_projection(_, ir_md, _) = dm.arenas.types.get(ir_c).kind:
        var ir_md_c = ir_md
        if case .type_projection(_, tr_md, _) = dm.arenas.types.get(tr_c).kind:
            var tr_md_c = tr_md
            if ir_md_c == tr_md_c:
                return True
            if dm.arenas.decls.is_valid_id(
                ir_md_c
            ) and dm.arenas.decls.is_valid_id(tr_md_c):
                if (
                    dm.arenas.decls.get_entry(ir_md_c).name_sym
                    == dm.arenas.decls.get_entry(tr_md_c).name_sym
                ):
                    return True

    # 2. Extract trait associated member name from `tr_c`.
    var tr_msym = UInt32(0)
    match dm.arenas.types.get(tr_c).kind:
        case .type_projection(_, tr_md2, tr_pe2):
            var tr_md2_c = tr_md2
            var tr_pe2_c = tr_pe2
            if dm.arenas.decls.is_valid_id(tr_md2_c):
                tr_msym = dm.arenas.decls.get_entry(tr_md2_c).name_sym
            elif tr_pe2_c.is_valid() and Int(tr_pe2_c.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.string_val(ps_msym)) = (
                    dm.arenas.param_exprs.nodes[Int(tr_pe2_c.raw)]
                ):
                    tr_msym = ps_msym
        case .struct_type(tr_al_sd_r, _):
            var tr_al_sd = _unwrap_import_decl_safe(dm, tr_al_sd_r)
            if (
                dm.arenas.decls.is_valid_id(tr_al_sd)
                and dm.arenas.decls.get_entry(tr_al_sd).kind
                == DeclKind.alias_decl
            ):
                tr_msym = dm.arenas.decls.get_entry(tr_al_sd).name_sym
        case _:
            pass
    if tr_msym == 0:
        return False

    var tt_c = pre_align_param(target_type, dm.arenas.types)
    if not tt_c.is_valid() or Int(tt_c.raw) >= Int(dm.arenas.types.count()):
        return False
    var tt_sd = DeclId.INVALID
    if case .struct_type(tt_sd_r, _) = dm.arenas.types.get(tt_c).kind:
        tt_sd = _unwrap_import_decl_safe(dm, tt_sd_r)
    if not dm.arenas.decls.is_valid_id(
        tt_sd
    ) or not dm.arenas.decls.has_signature(tt_sd):
        return False
    var tt_mscope = dm.arenas.decls.get_signature(tt_sd).members_scope
    if not tt_mscope.is_valid():
        return False

    # Normalize impl return type once.
    var sir_eff = ir_c
    if case .generator_type(_, sir_gb, _) = dm.arenas.types.get(sir_eff).kind:
        sir_eff = pre_align_param(sir_gb, dm.arenas.types)
    sir_eff = _unwrap_meta_tid(dm.arenas.types, sir_eff)
    sir_eff = _normalize_assoc_proj_or_index_to_param_decl(
        sir_eff, tt_sd, self_depth, dm
    )

    var m_hits = dm.arenas.scopes.lookup_local(tt_mscope, tr_msym)
    for mhi in range(len(m_hits)):
        var mhd = _unwrap_import_decl_safe(dm, m_hits[mhi])
        if (
            not dm.arenas.decls.is_valid_id(mhd)
            or dm.arenas.decls.get_entry(mhd).kind != DeclKind.alias_decl
        ):
            continue
        if not dm.arenas.decls.has_signature(
            mhd
        ) and not dm.active_decls.contains(mhd):
            try:
                _ = dm.resolve_decl_signature(diag, mhd, use_site)
            except:
                pass
        if not dm.arenas.decls.has_signature(mhd):
            continue

        if case .struct_type(ir_sd_dir, _) = dm.arenas.types.get(sir_eff).kind:
            if _unwrap_import_decl_safe(dm, ir_sd_dir) == mhd:
                return True

        var al_cands = List[TypeId]()
        var rhs_info = _collect_assoc_alias_candidate_types(
            mhd, tt_sd, dm, diag, use_site, al_cands
        )
        var mhd_init_expr = rhs_info[0]
        var mhd_ai = rhs_info[1]

        for aci in range(len(al_cands)):
            var ac_t = _normalize_assoc_proj_or_index_to_param_decl(
                al_cands[aci], tt_sd, self_depth, dm
            )
            if unify_types(
                m4,
                eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                sir_eff,
                ac_t,
            ):
                return True
            if case .struct_type(al_sd_r, _) = dm.arenas.types.get(ac_t).kind:
                var al_sd = _unwrap_import_decl_safe(dm, al_sd_r)
                if case .struct_type(ir_sd_r, _) = dm.arenas.types.get(
                    sir_eff
                ).kind:
                    var ir_sd = _unwrap_import_decl_safe(dm, ir_sd_r)
                    if al_sd.is_valid() and al_sd == ir_sd:
                        return True

        if mhd_init_expr.is_valid():
            if _match_assoc_alias_fallback_ast_head(
                sir_eff, mhd, tt_sd, mhd_init_expr, mhd_ai, dm, diag, use_site
            ):
                return True
    return False


@inline(.never)
def _filter_witness_params_and_args(
    imp_entry: DeclEntry,
    tr_entry: DeclEntry,
    imp_p_span: SliceSpan,
    tr_p_span: SliceSpan,
    tr_ret_tid: TypeId,
    imp_meta: FnMetadata,
    tr_meta: FnMetadata,
    imp_a_raw: List[FnParamSpec],
    tr_a_raw: List[FnParamSpec],
    err_w_sym: UInt32,
    res_w_sym: UInt32,
    uself_w_sym: UInt32,
    dm: DeclMaterializer,
    mut imp_p_list: List[FnParamSpec],
    mut tr_p_list: List[FnParamSpec],
    mut imp_a_list: List[FnParamSpec],
    mut tr_a_list: List[FnParamSpec],
    mut tr_self_idx_depth: Optional[UInt16],
    mut self_depth_u16: UInt16,
    mut imp_out_ret: TypeId,
    mut tr_out_ret: TypeId,
) -> Bool:
    """Filters implicit/synthetic `.mojoc` params and `__error__`/`__result__`/`out` args,
    returning `True` iff normalized param and runtime arg arities match."""
    var tr_is_mojoc = tr_entry.source_kind != DeclOriginSource.mojo_source
    imp_p_list = _snapshot_fn_params(dm.arenas.types, imp_p_span)
    var tr_p_raw = _snapshot_fn_params(dm.arenas.types, tr_p_span)
    tr_p_list = List[FnParamSpec](capacity=len(tr_p_raw))
    var tr_has_self_in_raw = False
    for tpi in range(len(tr_p_raw)):
        if (
            tr_p_raw[tpi].name_sym == StringInterner.SYM_SELF_TYPE
            or tr_p_raw[tpi].name_sym == uself_w_sym
        ):
            tr_has_self_in_raw = True
        if tr_is_mojoc and (
            tr_p_raw[tpi].name_sym == StringInterner.SYM_SELF_TYPE
            or tr_p_raw[tpi].name_sym == uself_w_sym
            or (
                (
                    tr_p_raw[tpi].passing == PassingKind.infer_only
                    or tr_p_raw[tpi].passing == PassingKind.implicit
                )
                and tr_p_raw[tpi].name_sym == 0
            )
        ):
            continue
        tr_p_list.append(tr_p_raw[tpi])
    if tr_is_mojoc and len(tr_p_list) > len(imp_p_list):
        var tr_p_filt = List[FnParamSpec](capacity=len(tr_p_list))
        for tpi in range(len(tr_p_list)):
            var is_imp_orig_p = False
            if (
                tr_p_list[tpi].passing == PassingKind.infer_only
                or tr_p_list[tpi].passing == PassingKind.implicit
            ):
                var pt_c = pre_align_param(
                    tr_p_list[tpi].type_id, dm.arenas.types
                )
                if pt_c.is_valid() and Int(pt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .origin_type(_) = dm.arenas.types.get(pt_c).kind:
                        is_imp_orig_p = True
                    elif is_origin_struct_type(dm, pt_c):
                        is_imp_orig_p = True
            if is_imp_orig_p:
                continue
            tr_p_filt.append(tr_p_list[tpi])
        tr_p_list = tr_p_filt^

    tr_self_idx_depth = Optional[UInt16](None)
    if tr_is_mojoc:
        tr_self_idx_depth = UInt16(1) if (
            len(tr_p_raw) > 0 and not tr_has_self_in_raw
        ) else UInt16(0)
    self_depth_u16 = tr_self_idx_depth.value() if tr_self_idx_depth else (
        UInt16(1) if len(tr_p_list) > 0 else UInt16(0)
    )

    imp_out_ret = TypeId.INVALID
    tr_out_ret = TypeId.INVALID
    imp_a_list = List[FnParamSpec](capacity=len(imp_a_raw))
    for iai in range(len(imp_a_raw)):
        if imp_a_raw[iai].name_sym == err_w_sym:
            continue
        if (
            imp_a_raw[iai].name_sym == res_w_sym
            or (
                imp_a_raw[iai].convention == ArgConvention.out
                and imp_entry.name_sym != StringInterner.SYM_INIT
            )
            or (
                imp_meta.named_out_arg_idx >= 0
                and iai == Int(imp_meta.named_out_arg_idx)
                and imp_a_raw[iai].name_sym != StringInterner.SYM_SELF
            )
        ):
            if not imp_out_ret.is_valid():
                imp_out_ret = imp_a_raw[iai].type_id
            continue
        imp_a_list.append(imp_a_raw[iai])
    tr_a_list = List[FnParamSpec](capacity=len(tr_a_raw))
    for tai in range(len(tr_a_raw)):
        if tr_a_raw[tai].name_sym == err_w_sym:
            continue
        if (
            tr_a_raw[tai].name_sym == res_w_sym
            or (
                tr_a_raw[tai].convention == ArgConvention.out
                and tr_entry.name_sym != StringInterner.SYM_INIT
            )
            or (
                tr_meta.named_out_arg_idx >= 0
                and tai == Int(tr_meta.named_out_arg_idx)
                and tr_a_raw[tai].name_sym != StringInterner.SYM_SELF
            )
        ):
            if not tr_out_ret.is_valid():
                var tr_or_t = pre_align_param(
                    tr_a_raw[tai].type_id, dm.arenas.types
                )
                if (
                    tr_is_mojoc
                    and tr_or_t.is_valid()
                    and Int(tr_or_t.raw) < Int(dm.arenas.types.count())
                ):
                    if case .ref_type(tr_or_in, _, _) = dm.arenas.types.get(
                        tr_or_t
                    ).kind:
                        tr_or_t = tr_or_in
                tr_out_ret = tr_or_t
            continue
        tr_a_list.append(tr_a_raw[tai])
    if (
        tr_is_mojoc
        and len(tr_a_list) == len(imp_a_list) + 1
        and len(tr_a_list) > 0
    ):
        var last_ta_t = pre_align_param(
            tr_a_list[len(tr_a_list) - 1].type_id, dm.arenas.types
        )
        var tr_ret_c0 = pre_align_param(tr_ret_tid, dm.arenas.types)
        if last_ta_t.is_valid() and Int(last_ta_t.raw) < Int(
            dm.arenas.types.count()
        ):
            if case .ref_type(last_ta_in, _, _) = dm.arenas.types.get(
                last_ta_t
            ).kind:
                if pre_align_param(last_ta_in, dm.arenas.types) == tr_ret_c0:
                    _ = tr_a_list.pop()
    return len(imp_p_list) == len(tr_p_list) and len(imp_a_list) == len(
        tr_a_list
    )


@inline(.never)
def _check_witness_param_specs(
    imp_p_list: List[FnParamSpec],
    tr_p_list: List[FnParamSpec],
    imp_pdecls: List[DeclId],
    tr_pdecls: List[DeclId],
    self_map: Dict[DeclId, ParamExprId],
    trait_decl: DeclId,
    tr_parent_decl: DeclId,
    imp_trait_decl: DeclId,
    target_type: TypeId,
    tr_self_idx_depth: Optional[UInt16],
    mut m4: M4InferenceState,
    mut eval_ctx: EvalContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> FnWitnessMatchVerdict:
    """Checks `[...]` parameter specs and binds alpha-equivalence assumptions.
    """
    for i in range(len(imp_p_list)):
        var ip = imp_p_list[i]
        var tp = tr_p_list[i]
        if ip.passing != tp.passing and not (
            tp.passing == PassingKind.pos_only
            and ip.passing == PassingKind.pos_or_kw
        ):
            return FnWitnessMatchVerdict.mismatch_signature
        if ip.passing == PassingKind.kw_only and ip.name_sym != tp.name_sym:
            return FnWitnessMatchVerdict.mismatch_signature
        if not _conventions_compatible_for_witness(
            ip.convention, tp.convention
        ):
            return FnWitnessMatchVerdict.mismatch_mutability_or_convention
        var sub_param_t = _normalize_witness_assoc_projections_in_type(
            _subst_witness_trait_type(
                tp.type_id,
                self_map,
                trait_decl,
                tr_parent_decl,
                target_type,
                dm,
                self_index_depth=tr_self_idx_depth,
            ),
            self_map,
            dm,
        )
        var sub_imp_param_t = subst_trait_self_type(
            ip.type_id,
            imp_trait_decl,
            imp_trait_decl,
            target_type,
            dm,
        ) if imp_trait_decl.is_valid() else ip.type_id
        if not _param_types_compatible_for_witness(
            sub_imp_param_t,
            sub_param_t,
            m4,
            eval_ctx,
            dm,
            diag,
            use_site,
        ):
            return FnWitnessMatchVerdict.mismatch_signature
        if i < len(imp_pdecls) and i < len(tr_pdecls):
            var ipd = imp_pdecls[i]
            var tpd = tr_pdecls[i]
            var type_t = dm.arenas.types.type_type()
            eval_ctx.assumptions.union_eq(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(ipd, type_t)
                ),
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(tpd, type_t)
                ),
            )
            eval_ctx.assumptions.union_eq(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(ipd, type_t)
                ),
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_index_ref(0, UInt16(i), type_t)
                ),
            )
            if ip.type_id.is_valid():
                var tr_pt = (
                    sub_param_t if sub_param_t.is_valid() else ip.type_id
                )
                eval_ctx.assumptions.union_eq(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(ipd, ip.type_id)
                    ),
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(tpd, tr_pt)
                    ),
                )
                if tp.type_id.is_valid() and tp.type_id != tr_pt:
                    eval_ctx.assumptions.union_eq(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(ipd, ip.type_id)
                        ),
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(tpd, tp.type_id)
                        ),
                    )
                eval_ctx.assumptions.union_eq(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(ipd, ip.type_id)
                    ),
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_index_ref(0, UInt16(i), ip.type_id)
                    ),
                )
    return FnWitnessMatchVerdict.matched


@inline(.never)
def _check_witness_arg_specs(
    imp_a_list: List[FnParamSpec],
    tr_a_list: List[FnParamSpec],
    tr_is_mojoc: Bool,
    self_map: Dict[DeclId, ParamExprId],
    trait_decl: DeclId,
    tr_parent_decl: DeclId,
    imp_trait_decl: DeclId,
    target_type: TypeId,
    tr_self_idx_depth: Optional[UInt16],
    mut m4: M4InferenceState,
    mut eval_ctx: EvalContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> FnWitnessMatchVerdict:
    """Checks runtime argument passing, keyword names (w/ move/take synonym), conventions, and types.
    """
    for i in range(len(imp_a_list)):
        var ia = imp_a_list[i]
        var ta = tr_a_list[i]
        if ia.passing != ta.passing and not (
            (
                ta.passing == PassingKind.pos_only
                and ia.passing == PassingKind.pos_or_kw
            )
            or (
                ta.passing == PassingKind.implicit
                and ia.passing == PassingKind.pos_or_kw
                and ta.convention == ArgConvention.out
                and ia.name_sym == StringInterner.SYM_SELF
            )
        ):
            return FnWitnessMatchVerdict.mismatch_signature
        if ia.passing == PassingKind.kw_only and ia.name_sym != ta.name_sym:
            var move_take_synonym = False
            if (
                ia.convention == ArgConvention.deinit_arg
                and ta.convention == ArgConvention.deinit_arg
            ):
                var ian = dm.arenas.interner.resolve_ref(ia.name_sym)
                var tan = dm.arenas.interner.resolve_ref(ta.name_sym)
                if (ian == "move" and tan == "take") or (
                    ian == "take" and tan == "move"
                ):
                    move_take_synonym = True
            if not move_take_synonym:
                return FnWitnessMatchVerdict.mismatch_signature
        if not _conventions_compatible_for_witness(
            ia.convention, ta.convention
        ):
            return FnWitnessMatchVerdict.mismatch_mutability_or_convention
        var sub_ta = _normalize_witness_assoc_projections_in_type(
            _subst_witness_trait_type(
                ta.type_id,
                self_map,
                trait_decl,
                tr_parent_decl,
                target_type,
                dm,
                self_index_depth=tr_self_idx_depth,
            ),
            self_map,
            dm,
        )
        if (
            tr_is_mojoc
            and ta.convention != ArgConvention.ref_arg
            and sub_ta.is_valid()
            and Int(sub_ta.raw) < Int(dm.arenas.types.count())
        ):
            var sta_p = pre_align_param(sub_ta, dm.arenas.types)
            if sta_p.is_valid() and Int(sta_p.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .ref_type(sta_in, _, _) = dm.arenas.types.get(
                    sta_p
                ).kind:
                    sub_ta = sta_in
        var sub_ia = subst_trait_self_type(
            ia.type_id,
            imp_trait_decl,
            imp_trait_decl,
            target_type,
            dm,
        )
        if (
            i == 0
            and ia.name_sym == StringInterner.SYM_SELF
            and (
                ta.name_sym == StringInterner.SYM_SELF
                or (tr_is_mojoc and ta.name_sym == 0)
            )
            and target_type.is_valid()
        ):
            sub_ta = _norm_unrepaired_self_arg(
                sub_ta, target_type, allow_struct_match=False, dm=dm
            )
            sub_ia = _norm_unrepaired_self_arg(
                sub_ia, target_type, allow_struct_match=True, dm=dm
            )
        sub_ta = _resolve_closed_type_proj_for_witness(
            sub_ta, eval_ctx, dm, diag, use_site
        )
        sub_ia = _resolve_closed_type_proj_for_witness(
            sub_ia, eval_ctx, dm, diag, use_site
        )
        var ia_c = pre_align_param(sub_ia, dm.arenas.types)
        var ta_c = pre_align_param(sub_ta, dm.arenas.types)
        var is_mojoc_self_idx = False
        if (
            tr_is_mojoc
            and i == 0
            and ia_c == target_type
            and ta_c.is_valid()
            and Int(ta_c.raw) < Int(dm.arenas.types.count())
        ):
            if case .param_index_type(pi_d, pi_i) = dm.arenas.types.get(
                ta_c
            ).kind:
                if pi_i == 0 and pi_d <= 1:
                    is_mojoc_self_idx = True
        if not (
            (ia_c == target_type and _is_self_decl_type(dm, ta_c))
            or is_mojoc_self_idx
        ):
            var arg_ok = unify_types(
                m4,
                eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                sub_ia,
                sub_ta,
            )
            if not arg_ok:
                var c_ia = canonicalize_simd_type_for_unify(dm, sub_ia)
                var c_ta = canonicalize_simd_type_for_unify(dm, sub_ta)
                if c_ia != sub_ia or c_ta != sub_ta:
                    arg_ok = unify_types(
                        m4,
                        eval_ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        c_ia,
                        c_ta,
                    )
            if not arg_ok:
                return FnWitnessMatchVerdict.mismatch_signature
    return FnWitnessMatchVerdict.matched


@inline(.never)
def _check_witness_ret_err_and_where(
    imp_entry: DeclEntry,
    tr_entry: DeclEntry,
    imp_sig: DeclSignature,
    imp_ret_tid: TypeId,
    tr_ret_tid: TypeId,
    imp_out_ret: TypeId,
    tr_out_ret: TypeId,
    imp_meta: FnMetadata,
    tr_meta: FnMetadata,
    eff_imp_raising: Bool,
    eff_tr_raising: Bool,
    self_map: Dict[DeclId, ParamExprId],
    trait_decl: DeclId,
    imp_trait_decl: DeclId,
    target_type: TypeId,
    tr_self_idx_depth: Optional[UInt16],
    self_depth_u16: UInt16,
    mut m4: M4InferenceState,
    mut eval_ctx: EvalContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> FnWitnessMatchVerdict:
    """Checks return type (incl. `ref[...] T -> T` and assoc aliases), error type parity, and `where` constraints.
    """
    var eff_tr_ret_raw = tr_ret_tid
    if tr_out_ret.is_valid() and (
        not eff_tr_ret_raw.is_valid()
        or is_std_none_or_none_struct_type(dm, eff_tr_ret_raw)
    ):
        eff_tr_ret_raw = tr_out_ret
    var eff_imp_ret_raw = imp_ret_tid
    if imp_out_ret.is_valid() and (
        not eff_imp_ret_raw.is_valid()
        or is_std_none_or_none_struct_type(dm, eff_imp_ret_raw)
    ):
        eff_imp_ret_raw = imp_out_ret
    var sub_tr_ret = _resolve_closed_type_proj_for_witness(
        _normalize_witness_assoc_projections_in_type(
            _subst_witness_trait_type(
                eff_tr_ret_raw,
                self_map,
                trait_decl,
                tr_entry.parent_decl,
                target_type,
                dm,
                self_index_depth=tr_self_idx_depth,
            ),
            self_map,
            dm,
        ),
        eval_ctx,
        dm,
        diag,
        use_site,
    )
    var sub_imp_ret = _resolve_closed_type_proj_for_witness(
        _normalize_witness_assoc_projections_in_type(
            subst_trait_self_type(
                eff_imp_ret_raw,
                imp_trait_decl,
                imp_trait_decl,
                target_type,
                dm,
            ),
            self_map,
            dm,
        ),
        eval_ctx,
        dm,
        diag,
        use_site,
    )
    var ir_c = pre_align_param(sub_imp_ret, dm.arenas.types)
    var tr_c = pre_align_param(sub_tr_ret, dm.arenas.types)
    var is_init_ret_match = (
        imp_entry.name_sym == StringInterner.SYM_INIT
        and tr_entry.name_sym == StringInterner.SYM_INIT
        and is_std_none_or_none_struct_type(dm, ir_c)
        and (
            tr_c == target_type
            or _is_self_decl_type(dm, tr_c)
            or is_std_none_or_none_struct_type(dm, tr_c)
        )
    )
    if not (
        (ir_c == target_type and _is_self_decl_type(dm, tr_c))
        or is_init_ret_match
    ):
        var ret_ok = unify_types(
            m4,
            eval_ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            sub_imp_ret,
            sub_tr_ret,
        )
        if not ret_ok:
            var c_ir = canonicalize_simd_type_for_unify(dm, sub_imp_ret)
            var c_tr = canonicalize_simd_type_for_unify(dm, sub_tr_ret)
            if c_ir != sub_imp_ret or c_tr != sub_tr_ret:
                ret_ok = unify_types(
                    m4,
                    eval_ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    c_ir,
                    c_tr,
                )
        if (
            not ret_ok
            and ir_c.is_valid()
            and Int(ir_c.raw) < Int(dm.arenas.types.count())
        ):
            var tr_is_ref_w = False
            if tr_c.is_valid() and Int(tr_c.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(_, _, _) = dm.arenas.types.get(tr_c).kind:
                    tr_is_ref_w = True
            if not tr_is_ref_w:
                if case .ref_type(ir_inner, _, _) = dm.arenas.types.get(
                    ir_c
                ).kind:
                    var ir_inner_c = ir_inner
                    ret_ok = unify_types(
                        m4,
                        eval_ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        ir_inner_c,
                        sub_tr_ret,
                    )
                    ir_c = pre_align_param(ir_inner_c, dm.arenas.types)
        if not ret_ok:
            ret_ok = _match_witness_assoc_return_alias(
                ir_c,
                tr_c,
                target_type,
                self_depth_u16,
                m4,
                eval_ctx,
                dm,
                diag,
                use_site,
            )
        if not ret_ok:
            return FnWitnessMatchVerdict.mismatch_signature

    # 4. Check raising error type parity
    if eff_imp_raising and eff_tr_raising:
        if imp_meta.error_type.is_valid() and tr_meta.error_type.is_valid():
            var sub_err = _subst_witness_trait_type(
                tr_meta.error_type,
                self_map,
                trait_decl,
                tr_entry.parent_decl,
                target_type,
                dm,
                self_index_depth=tr_self_idx_depth,
            )
            if not unify_types(
                m4,
                eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                imp_meta.error_type,
                sub_err,
            ):
                return FnWitnessMatchVerdict.mismatch_signature

    # 5. Check impl `where` constraints under caller assumptions
    if not imp_sig.where_constraints.is_empty():
        var dummy_inliner = ApplyInlinerMemo()
        var c_list = List[ConstraintId]()
        for ci in range(Int(imp_sig.where_constraints.count)):
            var cid_w = dm.arenas.decls.constraints_view(
                imp_sig.where_constraints
            )[ci]
            if cid_w.is_valid() and Int(cid_w.raw) < Int(
                dm.arenas.constraints.count()
            ):
                var cnode_w = dm.arenas.constraints.get(cid_w)
                var norm_prop = resolve_mojo_source_alias_refs_in_pe(
                    dm, diag, cnode_w.proposition
                )
                if norm_prop != cnode_w.proposition:
                    cid_w = dm.arenas.constraints.intern(
                        norm_prop,
                        cnode_w.else_message_sym,
                        cnode_w.loc,
                    )
            c_list.append(cid_w)
        var spec_tok = eval_ctx.begin_speculative_diags()
        var w_out = discharge_constraint_list(
            ImmSpan(c_list),
            eval_ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            dm.arenas.conformances,
            dm.arenas.decls,
            dummy_inliner,
            dm.arenas.interner,
            diag,
            use_site,
            allow_deferral=True,
        )
        eval_ctx.discard_speculative_diags(spec_tok, diag)
        eval_ctx.end_speculative_diags(spec_tok, diag, commit=False)
        if w_out.verdict == TriBool.no:
            return FnWitnessMatchVerdict.mismatch_signature

    return FnWitnessMatchVerdict.matched


struct FnWitnessMatcher(Copyable, Deinitable):
    """Unified concrete non-generic witness matcher verifying a struct/extension/default
    method candidate against a trait method requirement (combining MOCO-4470, access-contract
    subtyping, associated-alias projection normalization, `WhereAssumptionSet`, and structural
    signature/constraint matching without generic trait-parameter double monomorphization).
    """

    def __init__(out self):
        pass

    def match_fn_witness(
        mut self,
        impl_fn_decl: DeclId,
        trait_member_decl: DeclId,
        target_type: TypeId,
        trait_ref: TraitRefId,
        mut eval_ctx: EvalContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut m4: M4InferenceState,
        use_site: FileSpan,
    ) -> Tuple[FnWitnessMatchVerdict, ParamExprId]:
        if not dm.arenas.decls.is_valid_id(
            impl_fn_decl
        ) or not dm.arenas.decls.is_valid_id(trait_member_decl):
            return (FnWitnessMatchVerdict.inconclusive, ParamExprId.INVALID)

        try:
            _ = materialize_and_finalize_decl_sig(
                dm, diag, impl_fn_decl, use_site, eval_ctx
            )
            _ = materialize_and_finalize_decl_sig(
                dm, diag, trait_member_decl, use_site, eval_ctx
            )
        except:
            return (FnWitnessMatchVerdict.inconclusive, ParamExprId.INVALID)

        var imp_entry = dm.arenas.decls.get_entry(impl_fn_decl).copy()
        var tr_entry = dm.arenas.decls.get_entry(trait_member_decl).copy()
        if imp_entry.is_erroneous or tr_entry.is_erroneous:
            return (FnWitnessMatchVerdict.inconclusive, ParamExprId.INVALID)
        if not dm.arenas.decls.has_signature(
            impl_fn_decl
        ) or not dm.arenas.decls.has_signature(trait_member_decl):
            return (FnWitnessMatchVerdict.inconclusive, ParamExprId.INVALID)

        var imp_sig = dm.arenas.decls.get_signature(impl_fn_decl).copy()
        var tr_sig = dm.arenas.decls.get_signature(trait_member_decl).copy()
        var imp_tid = pre_align_param(imp_sig.type_id, dm.arenas.types)
        var tr_tid = pre_align_param(tr_sig.type_id, dm.arenas.types)
        var imp_unp = _unpack_fn_or_generator_sig(dm.arenas.types, imp_tid)
        var tr_unp = _unpack_fn_or_generator_sig(dm.arenas.types, tr_tid)
        if not imp_unp or not tr_unp:
            return (
                FnWitnessMatchVerdict.mismatch_signature,
                ParamExprId.INVALID,
            )

        var imp_t = imp_unp.value()
        var tr_t = tr_unp.value()
        var imp_meta = _fn_metadata_or_default(dm.arenas.types, imp_t[3])
        var tr_meta = _fn_metadata_or_default(dm.arenas.types, tr_t[3])

        if imp_meta.is_static != tr_meta.is_static and not (
            tr_entry.source_kind != DeclOriginSource.mojo_source
            and imp_entry.name_sym == StringInterner.SYM_INIT
            and tr_entry.name_sym == StringInterner.SYM_INIT
        ):
            return (
                FnWitnessMatchVerdict.mismatch_staticness,
                ParamExprId.INVALID,
            )

        var imp_async = imp_meta.is_async or m4.async_side_table.is_decl_async(
            impl_fn_decl
        )
        var tr_async = tr_meta.is_async or m4.async_side_table.is_decl_async(
            trait_member_decl
        )
        if imp_async != tr_async:
            return (FnWitnessMatchVerdict.mismatch_async, ParamExprId.INVALID)

        if imp_meta.is_comptime_only != tr_meta.is_comptime_only:
            return (
                FnWitnessMatchVerdict.mismatch_signature,
                ParamExprId.INVALID,
            )

        # MOCO-4470: `raises Never` normalizes to non-raising
        var eff_imp_raising = is_effectively_raising_eval(
            imp_meta, m4, eval_ctx, dm
        )
        var eff_tr_raising = is_effectively_raising_eval(
            tr_meta, m4, eval_ctx, dm
        )
        if eff_imp_raising and not eff_tr_raising:
            return (
                FnWitnessMatchVerdict.mismatch_signature,
                ParamExprId.INVALID,
            )

        # M9 __accesses witness compatibility check (point #2)
        var imp_a_raw = _snapshot_fn_params(dm.arenas.types, imp_t[1])
        var tr_a_raw = _snapshot_fn_params(dm.arenas.types, tr_t[1])
        if not are_fn_access_contracts_compatible(
            imp_a_raw,
            imp_meta,
            tr_a_raw,
            tr_meta,
            False,
            dm.arenas.types,
            dm.arenas.origins,
        ):
            return (
                FnWitnessMatchVerdict.mismatch_signature,
                ParamExprId.INVALID,
            )

        var err_w_sym = dm.arenas.interner.intern("__error__")
        var res_w_sym = dm.arenas.interner.intern("__result__")
        var uself_w_sym = dm.arenas.interner.intern("_Self")
        var imp_p_list = List[FnParamSpec]()
        var tr_p_list = List[FnParamSpec]()
        var imp_a_list = List[FnParamSpec]()
        var tr_a_list = List[FnParamSpec]()
        var tr_self_idx_depth = Optional[UInt16](None)
        var self_depth_u16 = UInt16(0)
        var imp_out_ret = TypeId.INVALID
        var tr_out_ret = TypeId.INVALID
        if not _filter_witness_params_and_args(
            imp_entry,
            tr_entry,
            imp_t[0],
            tr_t[0],
            tr_t[2],
            imp_meta,
            tr_meta,
            imp_a_raw,
            tr_a_raw,
            err_w_sym,
            res_w_sym,
            uself_w_sym,
            dm,
            imp_p_list,
            tr_p_list,
            imp_a_list,
            tr_a_list,
            tr_self_idx_depth,
            self_depth_u16,
            imp_out_ret,
            tr_out_ret,
        ):
            return (
                FnWitnessMatchVerdict.mismatch_signature,
                ParamExprId.INVALID,
            )

        var trait_decl = (
            dm.arenas.traits.get(trait_ref).decl if trait_ref.is_valid()
            and Int(trait_ref.raw)
            < Int(dm.arenas.traits.count()) else tr_entry.parent_decl
        )
        var imp_trait_decl = (
            imp_entry.parent_decl if dm.arenas.decls.is_valid_id(
                imp_entry.parent_decl
            )
            and dm.arenas.decls.get_entry(imp_entry.parent_decl).kind
            == DeclKind.trait_decl else DeclId.INVALID
        )

        var self_map = Dict[DeclId, ParamExprId]()
        if dm.arenas.decls.is_valid_id(
            trait_decl
        ) and dm.arenas.decls.has_signature(trait_decl):
            var tr_scope = dm.arenas.decls.get_signature(
                trait_decl
            ).members_scope
            if tr_scope.is_valid():
                var self_hits = dm.arenas.scopes.lookup_local(
                    tr_scope, StringInterner.SYM_SELF_TYPE
                )
                var target_pe = dm.arenas.param_exprs.make_type(target_type)
                for si in range(len(self_hits)):
                    self_map[self_hits[si]] = target_pe
                var uself_hits = dm.arenas.scopes.lookup_local(
                    tr_scope, uself_w_sym
                )
                for si in range(len(uself_hits)):
                    self_map[uself_hits[si]] = target_pe

        var p_guard = eval_ctx.push_assumption_scope()
        _bind_trait_assoc_alias_witness_assumptions(
            dm, diag, eval_ctx, trait_decl, target_type, self_map, use_site
        )
        var imp_pv_view = dm.arenas.decls.decl_ids_view(imp_sig.param_decls)
        var imp_pdecls = List[DeclId](capacity=len(imp_pv_view))
        for i in range(len(imp_pv_view)):
            imp_pdecls.append(imp_pv_view[i])
        var tr_pv_view = dm.arenas.decls.decl_ids_view(tr_sig.param_decls)
        var tr_pdecls = List[DeclId](capacity=len(tr_pv_view))
        for i in range(len(tr_pv_view)):
            tr_pdecls.append(tr_pv_view[i])

        var v_p = _check_witness_param_specs(
            imp_p_list,
            tr_p_list,
            imp_pdecls,
            tr_pdecls,
            self_map,
            trait_decl,
            tr_entry.parent_decl,
            imp_trait_decl,
            target_type,
            tr_self_idx_depth,
            m4,
            eval_ctx,
            dm,
            diag,
            use_site,
        )
        if v_p != FnWitnessMatchVerdict.matched:
            eval_ctx.pop_assumption_scope(p_guard)
            return (v_p, ParamExprId.INVALID)

        var tr_is_mojoc = tr_entry.source_kind != DeclOriginSource.mojo_source
        var v_a = _check_witness_arg_specs(
            imp_a_list,
            tr_a_list,
            tr_is_mojoc,
            self_map,
            trait_decl,
            tr_entry.parent_decl,
            imp_trait_decl,
            target_type,
            tr_self_idx_depth,
            m4,
            eval_ctx,
            dm,
            diag,
            use_site,
        )
        if v_a != FnWitnessMatchVerdict.matched:
            eval_ctx.pop_assumption_scope(p_guard)
            return (v_a, ParamExprId.INVALID)

        var v_r = _check_witness_ret_err_and_where(
            imp_entry,
            tr_entry,
            imp_sig,
            imp_t[2],
            tr_t[2],
            imp_out_ret,
            tr_out_ret,
            imp_meta,
            tr_meta,
            eff_imp_raising,
            eff_tr_raising,
            self_map,
            trait_decl,
            imp_trait_decl,
            target_type,
            tr_self_idx_depth,
            self_depth_u16,
            m4,
            eval_ctx,
            dm,
            diag,
            use_site,
        )
        eval_ctx.pop_assumption_scope(p_guard)
        return (v_r, ParamExprId.INVALID)


def _assoc_typelist_matches_trait_wildcard(
    mut dm: DeclMaterializer,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    impl_tid: TypeId,
    tr_m_tid: TypeId,
) -> Bool:
    """Checks `TypeList[Trait=T_impl, vals]` against trait requirement
    `TypeList[Trait=T_tr, Self._ParamListType]` (or `_`): strictly verifies
    the `Trait` parameter matches while allowing the trait's associated
    element-list projection/wildcard in slot 1."""
    var ic = dm.arenas.types.resolve_canonical(impl_tid)
    var tc = dm.arenas.types.resolve_canonical(tr_m_tid)
    if (
        not ic.is_valid()
        or not tc.is_valid()
        or Int(ic.raw) >= Int(dm.arenas.types.count())
        or Int(tc.raw) >= Int(dm.arenas.types.count())
    ):
        return False
    if case .struct_type(isd_r, ipsp) = dm.arenas.types.get(ic).kind:
        var isd_v = isd_r
        var ipsp_v = ipsp
        if case .struct_type(tsd_r, tpsp) = dm.arenas.types.get(tc).kind:
            var tsd_v = tsd_r
            var tpsp_v = tpsp
            var isd = _unwrap_import_decl_safe(dm, isd_v)
            var tsd = _unwrap_import_decl_safe(dm, tsd_v)
            if isd != tsd:
                return False
            var sk = dm.arenas.std_symbols.kind_of_decl(isd)
            if (
                sk != StdSymbolKind.type_list
                and sk != StdSymbolKind.parameter_list
            ):
                return False
            var ipv = dm.arenas.types.param_slice_view(ipsp_v)
            var tpv = dm.arenas.types.param_slice_view(tpsp_v)
            if len(ipv) < 1 or len(tpv) < 2:
                return False
            var i0 = ipv[0]
            var t0 = tpv[0]
            var t1 = tpv[1]
            var t1_is_wildcard = not t1.is_valid()
            if not t1_is_wildcard and Int(t1.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(t1.raw)]:
                    case (
                        .value(.ellipsis_val())
                        | .param_decl_ref(_, _)
                        | .param_index_ref(_, _, _)
                    ):
                        t1_is_wildcard = True
                    case .value(.type_val(t1_ty)) | .value(
                        .singleton_val(t1_ty)
                    ) | .type_param(t1_ty, _):
                        var t1_tc = dm.arenas.types.resolve_canonical(t1_ty)
                        if t1_tc.is_valid() and Int(t1_tc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(t1_tc).kind:
                                case (
                                    .type_projection(_, _, _)
                                    | .param_decl_type(_)
                                    | .param_index_type(_, _)
                                ):
                                    t1_is_wildcard = True
                                case _:
                                    pass
                    case _:
                        pass
            if not t1_is_wildcard:
                return False
            if i0 == t0:
                return True
            if (
                i0.is_valid()
                and t0.is_valid()
                and Int(i0.raw) < len(dm.arenas.param_exprs.nodes)
                and Int(t0.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                var i0_ty = TypeId.INVALID
                var t0_ty = TypeId.INVALID
                match dm.arenas.param_exprs.nodes[Int(i0.raw)]:
                    case .value(.type_val(it0)) | .value(
                        .singleton_val(it0)
                    ) | .type_param(it0, _):
                        i0_ty = it0
                    case _:
                        pass
                match dm.arenas.param_exprs.nodes[Int(t0.raw)]:
                    case .value(.type_val(tt0)) | .value(
                        .singleton_val(tt0)
                    ) | .type_param(tt0, _):
                        t0_ty = tt0
                    case _:
                        pass
                if i0_ty.is_valid() and t0_ty.is_valid():
                    return unify_types(
                        m4,
                        eval_ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        i0_ty,
                        t0_ty,
                    )
    return False


@inline(.never)
def _lookup_trait_impl_alias(
    mut dm: DeclMaterializer,
    target_decl: DeclId,
    target_sig: DeclSignature,
    trait_ref: TraitRefId,
    trait_member: DeclId,
    m_entry: DeclEntry,
    m_name: String,
    ext_decl: DeclId,
) -> Tuple[DeclId, Optional[WitnessRecord], Optional[String]]:
    """Looks up an implementing associated alias on `target_decl`, `ext_decl`,
    MOCO-2068 `param_decl`, trait default, or synthesized stdlib triviality flags.
    Returns `(impl_alias, early_witness, early_err)`. If `early_witness` or
    `early_err` is set, the caller returns immediately."""
    var impl_alias = DeclId.INVALID
    if target_sig.members_scope.is_valid():
        var hits = dm.arenas.scopes.lookup_local(
            target_sig.members_scope, m_entry.name_sym
        )
        for hi in range(len(hits)):
            if dm.arenas.decls.get_entry(hits[hi]).kind == DeclKind.alias_decl:
                impl_alias = hits[hi]
                break
    if (
        not impl_alias.is_valid()
        and ext_decl.is_valid()
        and dm.arenas.decls.has_signature(ext_decl)
    ):
        var esig = dm.arenas.decls.get_signature(ext_decl).copy()
        if esig.members_scope.is_valid():
            var hits = dm.arenas.scopes.lookup_local(
                esig.members_scope, m_entry.name_sym
            )
            for hi in range(len(hits)):
                if (
                    dm.arenas.decls.get_entry(hits[hi]).kind
                    == DeclKind.alias_decl
                ):
                    impl_alias = hits[hi]
                    break
    # MOCO-2068: fallback to struct param_decl with matching name
    if not impl_alias.is_valid():
        var pdecls = dm.arenas.decls.decl_ids_view(target_sig.param_decls)
        for pi in range(len(pdecls)):
            var pd = pdecls[pi]
            if (
                dm.arenas.decls.is_valid_id(pd)
                and dm.arenas.decls.get_entry(pd).name_sym == m_entry.name_sym
            ):
                impl_alias = pd
                break
    # Defaulted associated comptime on trait
    if not impl_alias.is_valid() and _is_defaulted_associated_alias(
        dm, trait_member
    ):
        impl_alias = trait_member

    # Compiler-synthesized lifecycle comptime flags (`08` §1.1 & Mojo 1.3.0).
    # On `.mojo_source` structs/traits, honor only `__unsafe_is_trivially_*`;
    # preserve legacy `__del__is_trivial`/`__move_ctor_is_trivial`/`__copy_ctor_is_trivial`
    # fallback strictly for historical `.mojoc` artifacts.
    var is_canonical_trivial_flag = (
        m_name == "__unsafe_is_trivially_deinitable"
        or m_name == "__unsafe_is_trivially_movable"
        or m_name == "__unsafe_is_trivially_copyable"
    )
    var is_legacy_trivial_flag = (
        m_name == "__del__is_trivial"
        or m_name == "__move_ctor_is_trivial"
        or m_name == "__copy_ctor_is_trivial"
        or m_name == "is_trivially_deinitable"
        or m_name == "is_trivially_movable"
        or m_name == "is_trivially_copyable"
    )
    if not impl_alias.is_valid() and (
        is_canonical_trivial_flag or is_legacy_trivial_flag
    ):
        var tr_d_syn = _unwrap_import_decl_safe(
            dm, dm.arenas.traits.get(trait_ref).decl
        ) if (
            trait_ref.is_valid()
            and Int(trait_ref.raw) < Int(dm.arenas.traits.count())
        ) else DeclId.INVALID
        var member_owner_d = _unwrap_import_decl_safe(
            dm, m_entry.parent_decl
        ) if dm.arenas.decls.is_valid_id(
            m_entry.parent_decl
        ) else DeclId.INVALID
        var syn_owner_d = member_owner_d if dm.arenas.decls.is_valid_id(
            member_owner_d
        ) else tr_d_syn
        var allow_legacy_mojoc = is_canonical_trivial_flag or (
            dm.arenas.decls.is_valid_id(syn_owner_d)
            and dm.arenas.decls.get_entry(syn_owner_d).source_kind
            != DeclOriginSource.mojo_source
        )
        if (
            allow_legacy_mojoc
            and dm.arenas.decls.is_valid_id(syn_owner_d)
            and dm.is_std_package_decl(syn_owner_d)
        ):
            return (
                DeclId.INVALID,
                Optional[WitnessRecord](
                    WitnessRecord(
                        trait_member,
                        target_decl,
                        WitnessKind.alias_witness(
                            trait_member, ParamExprId.INVALID
                        ),
                        True,
                    )
                ),
                None,
            )

    if not impl_alias.is_valid():
        return (
            DeclId.INVALID,
            None,
            Optional[String](
                String("missing associated comptime '", m_name, "'")
            ),
        )
    if impl_alias == trait_member:
        return (
            impl_alias,
            Optional[WitnessRecord](
                WitnessRecord(
                    trait_member,
                    impl_alias,
                    WitnessKind.alias_witness(impl_alias, ParamExprId.INVALID),
                    True,
                )
            ),
            None,
        )
    return (impl_alias, None, None)


@inline(.never)
def _trait_alias_ann_is_type_bound(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    trait_member: DeclId,
) -> Bool:
    """Checks if a `.mojo_source` trait associated alias has both a type/trait
    annotation AND a default value (`comptime X: Movable & Deinitable = Never`).
    """
    if (
        dm.arenas.decls.get_entry(trait_member).source_kind
        != DeclOriginSource.mojo_source
    ):
        return False
    if case .some(tm_ref) = dm.decl_ast_ref.find(trait_member):
        if dm.files.has_file(tm_ref[0]):
            var tm_ai = dm.files.entries[Int(tm_ref[0].raw)].ast_idx
            if tm_ai != 0xFFFF_FFFF and Int(tm_ai) < len(dm.files.asts):
                if case .comptime_decl(tm_cd_i) = (
                    dm.files.asts[Int(tm_ai)].get_stmt(tm_ref[1]).kind
                ):
                    var tm_cd = dm.files.asts[Int(tm_ai)].get_comptime_decl(
                        tm_cd_i
                    )
                    if tm_cd.type_ann.is_valid() and tm_cd.init_expr.is_valid():
                        var tta_u = dm.files.asts[Int(tm_ai)].unwrap_parens(
                            tm_cd.type_ann
                        )
                        if tta_u.is_valid():
                            var tta_k = (
                                dm.files.asts[Int(tm_ai)].get_expr(tta_u).kind
                            )
                            match tta_k:
                                case .binary_op(tta_bop, _, _):
                                    if tta_bop == AstBinaryOp.bit_and:
                                        return True
                                case .decl_ref(tta_sym, _):
                                    var tta_sc = dm.arenas.decls.get_entry(
                                        trait_member
                                    ).scope
                                    var tta_hits = (
                                        dm.arenas.scopes.lookup_lexical(
                                            tta_sc, tta_sym
                                        ) if tta_sc.is_valid() else List[
                                            DeclId
                                        ]()
                                    )
                                    if len(tta_hits) == 0:
                                        tta_hits = dm.lookup_prelude_symbol(
                                            diag, tta_sym
                                        )
                                    if len(tta_hits) > 0:
                                        var tta_d = _unwrap_import_decl_safe(
                                            dm, tta_hits[0]
                                        )
                                        if (
                                            dm.arenas.decls.is_valid_id(tta_d)
                                            and dm.arenas.decls.get_entry(
                                                tta_d
                                            ).kind
                                            == DeclKind.trait_decl
                                        ):
                                            return True
                                case _:
                                    pass
    return False


@inline(.never)
def _inspect_alias_comptime_value(
    dm: DeclMaterializer,
    alias_decl: DeclId,
    mut impl_is_known_type_val: Bool,
    mut impl_is_known_non_type_val: Bool,
    mut ast_lit_kind: UInt8,
) -> Bool:
    """Classifies `alias_decl`'s materialized `comptime_value` as type vs non-type value.
    """
    if not dm.arenas.decls.has_body(alias_decl):
        return False
    if case .some(cv) = dm.arenas.decls.get_body(alias_decl).comptime_value:
        match cv:
            case .type_val(_) | .singleton_val(_):
                impl_is_known_type_val = True
                return True
            case .int_val(_, _):
                impl_is_known_non_type_val = True
                ast_lit_kind = 1
                return True
            case .float_val(_, _):
                impl_is_known_non_type_val = True
                ast_lit_kind = 2
                return True
            case .string_val(_):
                impl_is_known_non_type_val = True
                ast_lit_kind = 3
                return True
            case .bool_val(_):
                impl_is_known_non_type_val = True
                ast_lit_kind = 4
                return True
            case .dtype_val(_) | .struct_val(_, _) | .origin_val(_):
                impl_is_known_non_type_val = True
                return True
            case _:
                pass
    return False


@inline(.never)
def _check_alias_explicit_type_ann_is_trait_or_type(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cur_alias: DeclId,
    im_ai: UInt32,
    type_ann: ExprId,
) -> Bool:
    """Checks whether an explicit AST type annotation on `cur_alias` denotes a trait or type bound.
    """
    var ta_u = dm.files.asts[Int(im_ai)].unwrap_parens(type_ann)
    if not ta_u.is_valid():
        return False
    var ta_k = dm.files.asts[Int(im_ai)].get_expr(ta_u).kind
    match ta_k:
        case .binary_op(ta_bop, _, _):
            return ta_bop == AstBinaryOp.bit_and
        case .fn_type(_):
            return True
        case .magic_call(ta_mk, _):
            return ta_mk == AstMagicKind.magic_type_of
        case .decl_ref(ta_sym, _):
            var ta_sc = dm.arenas.decls.get_entry(cur_alias).scope
            var ta_hits = dm.arenas.scopes.lookup_lexical(
                ta_sc, ta_sym
            ) if ta_sc.is_valid() else List[DeclId]()
            if len(ta_hits) == 0:
                ta_hits = dm.lookup_prelude_symbol(diag, ta_sym)
            if len(ta_hits) > 0:
                var ta_d = _unwrap_import_decl_safe(dm, ta_hits[0])
                if dm.arenas.decls.is_valid_id(ta_d):
                    var ta_dk = dm.arenas.decls.get_entry(ta_d).kind
                    if ta_dk == DeclKind.trait_decl:
                        return True
                    elif (
                        ta_dk == DeclKind.alias_decl
                        and dm.arenas.decls.has_signature(ta_d)
                    ):
                        var ta_sig_t = _unwrap_meta_tid(
                            dm.arenas.types,
                            dm.arenas.decls.get_signature(ta_d).type_id,
                        )
                        if ta_sig_t.is_valid() and Int(ta_sig_t.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(ta_sig_t).kind:
                                case (
                                    .trait_type(_)
                                    | .trait_intersection(_)
                                    | .some_trait(_)
                                    | .type_type()
                                ):
                                    return True
                                case _:
                                    pass
        case _:
            pass
    return False


@inline(.never)
def _classify_alias_init_ref_or_sub(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cur_alias: DeclId,
    im_ai: UInt32,
    ie_u: ExprId,
    use_site: FileSpan,
    mut impl_is_known_type_val: Bool,
    mut impl_is_known_non_type_val: Bool,
) -> DeclId:
    """Classifies `.subscript`, `.decl_ref`, or `.attr_ref` RHS of an alias `init_expr`,
    returning the next `DeclId` to chase if it points to another alias."""
    var next_alias = DeclId.INVALID
    match dm.files.asts[Int(im_ai)].get_expr(ie_u).kind:
        case .subscript(sb_e, _):
            var sbu = dm.files.asts[Int(im_ai)].unwrap_parens(sb_e)
            if sbu.is_valid():
                var sbu_k = dm.files.asts[Int(im_ai)].get_expr(sbu).kind
                if case .decl_ref(ssym, _) = sbu_k:
                    if dm.arenas.interner.resolve_ref(ssym) == "__mlir_type":
                        impl_is_known_type_val = True
                    else:
                        var im_sc_s = dm.arenas.decls.get_entry(cur_alias).scope
                        var shits = dm.arenas.scopes.lookup_lexical(
                            im_sc_s, ssym
                        ) if im_sc_s.is_valid() else List[DeclId]()
                        if len(shits) == 0:
                            shits = dm.lookup_prelude_symbol(diag, ssym)
                        if len(shits) > 0:
                            var sd_sub = _unwrap_import_decl_safe(dm, shits[0])
                            if dm.arenas.decls.is_valid_id(sd_sub):
                                var sk_sub = dm.arenas.decls.get_entry(
                                    sd_sub
                                ).kind
                                if (
                                    sk_sub == DeclKind.struct_decl
                                    or sk_sub == DeclKind.enum_decl
                                    or sk_sub == DeclKind.union_decl
                                    or sk_sub == DeclKind.trait_decl
                                ):
                                    impl_is_known_type_val = True
                                elif sk_sub == DeclKind.alias_decl:
                                    next_alias = sd_sub
                elif case .attr_ref(sab_e, sa_sym, _) = sbu_k:
                    var sab_ec = sab_e
                    var sa_sc = sa_sym
                    var sar_res = _resolve_attr_ref_for_alias_chase(
                        dm, diag, cur_alias, im_ai, sab_ec, sa_sc, use_site
                    )
                    if sar_res[0] == 1:
                        impl_is_known_type_val = True
                    elif sar_res[0] == -1:
                        impl_is_known_non_type_val = True
                    elif sar_res[1].is_valid():
                        next_alias = sar_res[1]
        case .decl_ref(rsym, _):
            if rsym == StringInterner.SYM_SELF_TYPE:
                impl_is_known_type_val = True
            else:
                var im_sc = dm.arenas.decls.get_entry(cur_alias).scope
                if im_sc.is_valid():
                    var rhits = dm.arenas.scopes.lookup_lexical(im_sc, rsym)
                    if len(rhits) == 0:
                        rhits = dm.lookup_prelude_symbol(diag, rsym)
                    if len(rhits) > 0:
                        var rd = _unwrap_import_decl_safe(dm, rhits[0])
                        if dm.arenas.decls.is_valid_id(rd):
                            var rk = dm.arenas.decls.get_entry(rd).kind
                            if (
                                rk == DeclKind.struct_decl
                                or rk == DeclKind.enum_decl
                                or rk == DeclKind.union_decl
                                or rk == DeclKind.trait_decl
                            ):
                                impl_is_known_type_val = True
                            elif rk == DeclKind.alias_decl:
                                next_alias = rd
                            elif rk == DeclKind.param_decl:
                                var p_cls = _classify_param_decl_is_type(
                                    dm, diag, rd, use_site
                                )
                                if p_cls == 1:
                                    impl_is_known_type_val = True
                                elif p_cls == -1:
                                    impl_is_known_non_type_val = True
        case .attr_ref(ab_e, a_sym, _):
            var ab_e_c = ab_e
            var a_sym_c = a_sym
            var ab_u_m = dm.files.asts[Int(im_ai)].unwrap_parens(ab_e_c)
            var is_mlir_ty_attr = False
            if ab_u_m.is_valid():
                if case .decl_ref(amsym, _) = (
                    dm.files.asts[Int(im_ai)].get_expr(ab_u_m).kind
                ):
                    if dm.arenas.interner.resolve_ref(amsym) == "__mlir_type":
                        is_mlir_ty_attr = True
            if is_mlir_ty_attr:
                impl_is_known_type_val = True
            else:
                var ar_res = _resolve_attr_ref_for_alias_chase(
                    dm, diag, cur_alias, im_ai, ab_e_c, a_sym_c, use_site
                )
                if ar_res[0] == 1:
                    impl_is_known_type_val = True
                elif ar_res[0] == -1:
                    impl_is_known_non_type_val = True
                elif ar_res[1].is_valid():
                    next_alias = ar_res[1]
        case _:
            pass
    return next_alias


@inline(.never)
def _classify_alias_ast_init_expr(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    impl_alias: DeclId,
    cur_alias: DeclId,
    im_ai: UInt32,
    init_expr: ExprId,
    impl_type_ann_is_trait_or_type: Bool,
    use_site: FileSpan,
    mut impl_is_known_type_val: Bool,
    mut impl_is_known_non_type_val: Bool,
    mut ast_lit_kind: UInt8,
) -> DeclId:
    """Classifies the AST RHS of a `.mojo_source` associated alias."""
    var ie_u = dm.files.asts[Int(im_ai)].unwrap_parens(init_expr)
    if not ie_u.is_valid():
        return DeclId.INVALID
    match dm.files.asts[Int(im_ai)].get_expr(ie_u).kind:
        case .int_lit(_, _, _):
            ast_lit_kind = 1
            impl_is_known_non_type_val = True
        case .float_lit(_):
            ast_lit_kind = 2
            impl_is_known_non_type_val = True
        case .string_lit(_, _):
            ast_lit_kind = 3
            impl_is_known_non_type_val = True
        case .bool_lit(_):
            ast_lit_kind = 4
            impl_is_known_non_type_val = True
        case .none_lit():
            impl_is_known_non_type_val = True
        case .self_type_lit() | .fn_type(_):
            impl_is_known_type_val = True
        case .binary_op(bop_ie, _, _):
            if bop_ie == AstBinaryOp.bit_and:
                impl_is_known_type_val = True
        case .magic_call(mk_ie, _):
            if mk_ie == AstMagicKind.magic_type_of:
                impl_is_known_type_val = True
        case .call(ce_ie, _):
            var ce_u = dm.files.asts[Int(im_ai)].unwrap_parens(ce_ie)
            if ce_u.is_valid():
                if case .decl_ref(csym_ie, _) = (
                    dm.files.asts[Int(im_ai)].get_expr(ce_u).kind
                ):
                    var ie_sc = dm.arenas.decls.get_entry(impl_alias).scope
                    if is_builtin_type_of_callee(
                        dm.arenas,
                        dm.pg,
                        dm.import_resolved_target,
                        ie_sc,
                        csym_ie,
                    ):
                        impl_is_known_type_val = True
        case .if_else(t_br_ie, _, f_br_ie):
            var br_ids: List[ExprId] = [t_br_ie, f_br_ie]
            var br_has_lit = False
            var br_has_ty = False
            for bri in range(2):
                var bru = dm.files.asts[Int(im_ai)].unwrap_parens(br_ids[bri])
                if not bru.is_valid():
                    continue
                match dm.files.asts[Int(im_ai)].get_expr(bru).kind:
                    case (
                        .int_lit(_, _, _)
                        | .float_lit(_)
                        | .string_lit(_, _)
                        | .bool_lit(_)
                        | .none_lit()
                    ):
                        br_has_lit = True
                    case .self_type_lit() | .fn_type(_):
                        br_has_ty = True
                    case .subscript(_, _) | .decl_ref(_, _) | .attr_ref(
                        _, _, _
                    ):
                        if impl_type_ann_is_trait_or_type:
                            br_has_ty = True
                    case _:
                        pass
            if br_has_ty and not br_has_lit:
                impl_is_known_type_val = True
        case .unary_op(_, uop_arg):
            var uarg_u = dm.files.asts[Int(im_ai)].unwrap_parens(uop_arg)
            if uarg_u.is_valid():
                match dm.files.asts[Int(im_ai)].get_expr(uarg_u).kind:
                    case .int_lit(_, _, _):
                        ast_lit_kind = 1
                        impl_is_known_non_type_val = True
                    case .float_lit(_):
                        ast_lit_kind = 2
                        impl_is_known_non_type_val = True
                    case _:
                        pass
        case .subscript(_, _) | .decl_ref(_, _) | .attr_ref(_, _, _):
            return _classify_alias_init_ref_or_sub(
                dm,
                diag,
                cur_alias,
                im_ai,
                ie_u,
                use_site,
                impl_is_known_type_val,
                impl_is_known_non_type_val,
            )
        case _:
            pass
    return DeclId.INVALID


@inline(.never)
def _classify_impl_alias_type_vs_value(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    impl_alias: DeclId,
    impl_tid: TypeId,
    impl_unwrapped_meta_gen: Bool,
    use_site: FileSpan,
    mut impl_is_known_type_val: Bool,
    mut impl_is_concrete_non_meta_val: Bool,
    mut ast_lit_kind: UInt8,
    mut impl_c_pre: TypeId,
):
    """Inspects `impl_alias`'s `comptime_value`, AST ctor call status, and alias
    chain (up to 16 hops) to determine type-vs-value kind and literal kind."""
    impl_is_known_type_val = impl_unwrapped_meta_gen
    var impl_is_known_non_type_val = False
    var impl_has_explicit_type_ann = False
    var impl_type_ann_is_trait_or_type = False
    ast_lit_kind = UInt8(0)  # 1=int, 2=float, 3=str, 4=bool

    _ = _inspect_alias_comptime_value(
        dm,
        impl_alias,
        impl_is_known_type_val,
        impl_is_known_non_type_val,
        ast_lit_kind,
    )

    impl_c_pre = dm.arenas.types.resolve_canonical(impl_tid)
    var impl_init_is_ctor_call = False
    if (
        dm.arenas.decls.get_entry(impl_alias).source_kind
        == DeclOriginSource.mojo_source
    ):
        if case .some(ic_ref) = dm.decl_ast_ref.find(impl_alias):
            if dm.files.has_file(ic_ref[0]):
                var ic_ai = dm.files.entries[Int(ic_ref[0].raw)].ast_idx
                if ic_ai != 0xFFFF_FFFF and Int(ic_ai) < len(dm.files.asts):
                    if case .comptime_decl(ic_cd_i) = (
                        dm.files.asts[Int(ic_ai)].get_stmt(ic_ref[1]).kind
                    ):
                        var ic_cd = dm.files.asts[Int(ic_ai)].get_comptime_decl(
                            ic_cd_i
                        )
                        if ic_cd.init_expr.is_valid():
                            var ic_u = dm.files.asts[Int(ic_ai)].unwrap_parens(
                                ic_cd.init_expr
                            )
                            var ic_call_chk = ic_u
                            if ic_call_chk.is_valid():
                                if case .attr_ref(ic_ab, _, _) = (
                                    dm.files.asts[Int(ic_ai)]
                                    .get_expr(ic_call_chk)
                                    .kind
                                ):
                                    var ic_abu = dm.files.asts[
                                        Int(ic_ai)
                                    ].unwrap_parens(ic_ab)
                                    if ic_abu.is_valid():
                                        if case .call(_, _) = (
                                            dm.files.asts[Int(ic_ai)]
                                            .get_expr(ic_abu)
                                            .kind
                                        ):
                                            ic_call_chk = ic_abu
                            if ic_call_chk.is_valid():
                                if case .call(ic_ce, _) = (
                                    dm.files.asts[Int(ic_ai)]
                                    .get_expr(ic_call_chk)
                                    .kind
                                ):
                                    var ic_cu = dm.files.asts[
                                        Int(ic_ai)
                                    ].unwrap_parens(ic_ce)
                                    var is_tof_ic = False
                                    if ic_cu.is_valid():
                                        if case .decl_ref(ic_cs, _) = (
                                            dm.files.asts[Int(ic_ai)]
                                            .get_expr(ic_cu)
                                            .kind
                                        ):
                                            var ic_sc = (
                                                dm.arenas.decls.get_entry(
                                                    impl_alias
                                                ).scope
                                            )
                                            if is_builtin_type_of_callee(
                                                dm.arenas,
                                                dm.pg,
                                                dm.import_resolved_target,
                                                ic_sc,
                                                ic_cs,
                                            ):
                                                is_tof_ic = True
                                    if not is_tof_ic:
                                        impl_init_is_ctor_call = True
    if (
        not impl_init_is_ctor_call
        and impl_c_pre.is_valid()
        and Int(impl_c_pre.raw) < Int(dm.arenas.types.count())
    ):
        if case .meta_type(inner_m) = dm.arenas.types.get(impl_c_pre).kind:
            if not _is_origin_req_type_for_coverage(dm, inner_m):
                impl_is_known_type_val = True

    var alias_seen = Set[DeclId]()
    var cur_alias = impl_alias
    var alias_hops = 0
    while (
        alias_hops < 16
        and dm.arenas.decls.is_valid_id(cur_alias)
        and cur_alias not in alias_seen
        and not impl_is_known_type_val
        and not impl_is_known_non_type_val
    ):
        alias_seen.add(cur_alias)
        alias_hops += 1
        if cur_alias != impl_alias:
            if not dm.arenas.decls.has_signature(
                cur_alias
            ) and not dm.active_decls.contains(cur_alias):
                try:
                    _ = dm.resolve_decl_signature(diag, cur_alias, use_site)
                except:
                    pass
            if not dm.arenas.decls.has_body(
                cur_alias
            ) and not dm.active_decls.contains(cur_alias):
                try:
                    _ = dm.materialize_decl_body(diag, cur_alias, use_site)
                except:
                    pass
            if _inspect_alias_comptime_value(
                dm,
                cur_alias,
                impl_is_known_type_val,
                impl_is_known_non_type_val,
                ast_lit_kind,
            ):
                break
        if (
            dm.arenas.decls.get_entry(cur_alias).source_kind
            != DeclOriginSource.mojo_source
        ):
            if cur_alias != impl_alias and dm.arenas.decls.has_signature(
                cur_alias
            ):
                var r_st = dm.arenas.types.resolve_canonical(
                    dm.arenas.decls.get_signature(cur_alias).type_id
                )
                if r_st.is_valid() and Int(r_st.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(r_st).kind:
                        case .meta_type(_) | .type_type():
                            impl_is_known_type_val = True
                        case _:
                            pass
            break
        var next_alias = DeclId.INVALID
        if case .some(im_ref) = dm.decl_ast_ref.find(cur_alias):
            if dm.files.has_file(im_ref[0]):
                var im_ai = dm.files.entries[Int(im_ref[0].raw)].ast_idx
                if im_ai != 0xFFFF_FFFF and Int(im_ai) < len(dm.files.asts):
                    if case .comptime_decl(cd_i) = (
                        dm.files.asts[Int(im_ai)].get_stmt(im_ref[1]).kind
                    ):
                        var im_cd = dm.files.asts[Int(im_ai)].get_comptime_decl(
                            cd_i
                        )
                        if (
                            cur_alias == impl_alias
                            and im_cd.type_ann.is_valid()
                        ):
                            impl_has_explicit_type_ann = True
                            if _check_alias_explicit_type_ann_is_trait_or_type(
                                dm, diag, cur_alias, im_ai, im_cd.type_ann
                            ):
                                impl_type_ann_is_trait_or_type = True
                        if im_cd.init_expr.is_valid():
                            next_alias = _classify_alias_ast_init_expr(
                                dm,
                                diag,
                                impl_alias,
                                cur_alias,
                                im_ai,
                                im_cd.init_expr,
                                impl_type_ann_is_trait_or_type,
                                use_site,
                                impl_is_known_type_val,
                                impl_is_known_non_type_val,
                                ast_lit_kind,
                            )
        if not next_alias.is_valid():
            break
        cur_alias = next_alias

    impl_is_concrete_non_meta_val = impl_is_known_non_type_val
    if (
        impl_has_explicit_type_ann
        and not impl_type_ann_is_trait_or_type
        and not impl_is_concrete_non_meta_val
        and not impl_is_known_type_val
        and impl_c_pre.is_valid()
        and Int(impl_c_pre.raw) < Int(dm.arenas.types.count())
    ):
        match dm.arenas.types.get(impl_c_pre).kind:
            case (
                .struct_type(_, _)
                | .simd_type(_, _)
                | .mlir_int_type(_, _)
                | .mlir_index_type()
                | .pop_int_literal_type()
                | .pop_float_literal_type()
                | .string_type()
            ):
                impl_is_concrete_non_meta_val = True
            case _:
                pass


@inline(.never)
def _check_assoc_alias_value_compat(
    mut dm: DeclMaterializer,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    m_name: String,
    tr_m_inner: TypeId,
    tr_m_tid: TypeId,
    impl_tid: TypeId,
    impl_c_pre: TypeId,
    impl_is_known_type_val: Bool,
    ast_lit_kind: UInt8,
) -> Optional[String]:
    """Validates value-typed associated comptime compatibility (literals, TypeList wildcard, unify).
    """
    var tr_mk = dm.arenas.types.get(tr_m_inner).kind
    var tr_is_typelist_val = False
    if case .struct_type(tl_sd_r, _) = tr_mk:
        var tl_sd = _unwrap_import_decl_safe(dm, tl_sd_r)
        if dm.arenas.std_symbols.is_kind(tl_sd, StdSymbolKind.type_list):
            tr_is_typelist_val = True
    var tr_is_origin_val = _is_origin_req_type_for_coverage(dm, tr_m_inner)
    if (
        impl_is_known_type_val
        and not tr_is_typelist_val
        and not (
            tr_is_origin_val
            and _is_origin_req_type_for_coverage(dm, impl_c_pre)
        )
    ):
        return Optional[String](
            String(
                "associated comptime '",
                m_name,
                "' has incompatible type (got type instead of value)",
            )
        )
    var impl_is_untyped_or_sym = (
        tr_is_origin_val and _is_origin_req_type_for_coverage(dm, impl_c_pre)
    )
    var impl_c = impl_c_pre
    var tr_m_c = dm.arenas.types.resolve_canonical(tr_m_tid)
    var impl_lit_kind = ast_lit_kind
    if impl_c.is_valid() and Int(impl_c.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(impl_c).kind:
            case .pop_int_literal_type():
                impl_lit_kind = 1
            case .pop_float_literal_type():
                impl_lit_kind = 2
            case .string_type():
                impl_lit_kind = 3
            case .struct_type(isd_r, _):
                var isd = _unwrap_import_decl_safe(dm, isd_r)
                var ik = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    isd, dm.arenas.decls, dm.arenas.interner
                )
                if ik == StdSymbolKind.int_literal:
                    impl_lit_kind = 1
                elif ik == StdSymbolKind.float_literal:
                    impl_lit_kind = 2
                elif ik == StdSymbolKind.string_literal:
                    impl_lit_kind = 3
            case (
                .type_type()
                | .param_decl_type(_)
                | .param_index_type(_, _)
                | .type_projection(_, _, _)
                | .param_list_type(_)
                | .mlir_deferred_type(_)
                | .mlir_opaque_type(_)
                | .non_struct_type()
                | .fn_type(_, _, _, _)
                | .error_type(_)
            ):
                if impl_lit_kind == 0:
                    impl_is_untyped_or_sym = True
            case .meta_type(_) | .generator_type(_, _, _):
                if impl_lit_kind == 0 and not impl_is_known_type_val:
                    impl_is_untyped_or_sym = True
            case _:
                pass
    if not impl_is_untyped_or_sym:
        if tr_m_c.is_valid() and Int(tr_m_c.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(tr_m_c).kind:
                case (
                    .fn_type(_, _, _, _)
                    | .param_decl_type(_)
                    | .param_index_type(_, _)
                    | .type_projection(_, _, _)
                    | .mlir_deferred_type(_)
                ):
                    impl_is_untyped_or_sym = True
                case _:
                    pass
    if impl_is_untyped_or_sym:
        return None

    var assoc_ty_ok = False
    if (
        impl_lit_kind != 0
        and tr_m_c.is_valid()
        and Int(tr_m_c.raw) < Int(dm.arenas.types.count())
    ):
        var tr_sk = StdSymbolKind.none
        var tr_k_lit = dm.arenas.types.get(tr_m_c).kind
        var tr_simd_dt: Optional[UInt16] = None
        if case .struct_type(tsd_l, tr_pspan_l) = tr_k_lit:
            var tsd_u = _unwrap_import_decl_safe(dm, tsd_l)
            tr_sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                tsd_u, dm.arenas.decls, dm.arenas.interner
            )
            if StdSymbols.is_simd_or_scalar_kind(tr_sk):
                var tr_pv = dm.arenas.types.param_slice_view(tr_pspan_l)
                if len(tr_pv) >= 1:
                    tr_simd_dt = _tr_unwrap_dtype_pe(dm, tr_pv[0])
        elif case .simd_type(tr_dt_e, _) = tr_k_lit:
            tr_simd_dt = _tr_unwrap_dtype_pe(dm, tr_dt_e)
        if impl_lit_kind == 1:
            if (
                StdSymbols.is_numeric_scalar_kind(tr_sk)
                or tr_sk == StdSymbolKind.int_literal
                or tr_sk == StdSymbolKind.simd_length
            ):
                assoc_ty_ok = True
            elif StdSymbols.is_simd_or_scalar_kind(tr_sk):
                assoc_ty_ok = (tr_simd_dt.value() != 1) if tr_simd_dt else True
            elif case .mlir_index_type() = tr_k_lit:
                assoc_ty_ok = True
            elif case .mlir_int_type(bw_i, _) = tr_k_lit:
                assoc_ty_ok = bw_i != 1
            elif case .simd_type(_, _) = tr_k_lit:
                assoc_ty_ok = (tr_simd_dt.value() != 1) if tr_simd_dt else True
            elif case .pop_int_literal_type() = tr_k_lit:
                assoc_ty_ok = True
        elif impl_lit_kind == 2:
            if StdSymbols.is_any_float_kind(tr_sk):
                assoc_ty_ok = True
            elif StdSymbols.is_simd_or_scalar_kind(tr_sk):
                assoc_ty_ok = is_floating_dtype_code(
                    tr_simd_dt.value()
                ) if tr_simd_dt else True
            elif case .simd_type(_, _) = tr_k_lit:
                assoc_ty_ok = is_floating_dtype_code(
                    tr_simd_dt.value()
                ) if tr_simd_dt else True
            elif case .pop_float_literal_type() = tr_k_lit:
                assoc_ty_ok = True
        elif impl_lit_kind == 3:
            if StdSymbols.is_string_kind(tr_sk):
                assoc_ty_ok = True
            elif case .string_type() = tr_k_lit:
                assoc_ty_ok = True
        elif impl_lit_kind == 4:
            if tr_sk == StdSymbolKind.bool_type:
                assoc_ty_ok = True
            elif StdSymbols.is_simd_or_scalar_kind(tr_sk):
                if tr_simd_dt:
                    assoc_ty_ok = tr_simd_dt.value() == 1
            elif case .mlir_int_type(bw, _) = tr_k_lit:
                if bw == 1:
                    assoc_ty_ok = True
            elif case .simd_type(_, _) = tr_k_lit:
                if tr_simd_dt:
                    assoc_ty_ok = tr_simd_dt.value() == 1
    if not assoc_ty_ok and _assoc_typelist_matches_trait_wildcard(
        dm, eval_ctx, m4, impl_tid, tr_m_tid
    ):
        assoc_ty_ok = True
    if not assoc_ty_ok and not unify_types(
        m4,
        eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        impl_tid,
        tr_m_tid,
    ):
        return Optional[String](
            String("associated comptime '", m_name, "' has incompatible type")
        )
    return None


@inline(.never)
def _verify_trait_alias_member(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    target_decl: DeclId,
    target_type: TypeId,
    target_sig: DeclSignature,
    trait_ref: TraitRefId,
    trait_member: DeclId,
    m_entry: DeclEntry,
    m_name: String,
    ext_decl: DeclId,
    use_site: FileSpan,
) -> Tuple[Optional[WitnessRecord], Optional[String], Optional[DiagId]]:
    """Verifies an associated comptime (`DeclKind.alias_decl`) requirement."""
    var lk = _lookup_trait_impl_alias(
        dm,
        target_decl,
        target_sig,
        trait_ref,
        trait_member,
        m_entry,
        m_name,
        ext_decl,
    )
    if lk[1] or lk[2]:
        return (lk[1].copy(), lk[2].copy(), None)
    var impl_alias = lk[0]

    # SAVMBCTATBS: validate associated comptime bound compatibility
    if dm.arenas.decls.has_signature(trait_member):
        var tr_m_tid = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(trait_member).type_id
        )
        var tr_m_inner = _unwrap_meta_tid(dm.arenas.types, tr_m_tid)
        var tr_member_ann_is_type_bound = _trait_alias_ann_is_type_bound(
            dm, diag, trait_member
        )
        var impl_tid = TypeId.INVALID
        if dm.arenas.decls.has_signature(impl_alias):
            impl_tid = dm.arenas.types.resolve_canonical(
                dm.arenas.decls.get_signature(impl_alias).type_id
            )
        var impl_unwrapped_meta_gen = False
        if tr_m_inner.is_valid() and Int(tr_m_inner.raw) < Int(
            dm.arenas.types.count()
        ):
            if case .generator_type(_, tr_gb, _) = dm.arenas.types.get(
                tr_m_inner
            ).kind:
                tr_m_inner = _unwrap_meta_tid(dm.arenas.types, tr_gb)
                tr_m_tid = tr_m_inner
                var imp_u = _unwrap_meta_tid(dm.arenas.types, impl_tid)
                if imp_u.is_valid() and Int(imp_u.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .generator_type(_, imp_gb, _) = dm.arenas.types.get(
                        imp_u
                    ).kind:
                        var imp_gb_c = dm.arenas.types.resolve_canonical(imp_gb)
                        if imp_gb_c.is_valid() and Int(imp_gb_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(imp_gb_c).kind:
                                case (
                                    .meta_type(_)
                                    | .type_type()
                                    | .trait_type(_)
                                    | .trait_intersection(_)
                                    | .some_trait(_)
                                ):
                                    impl_unwrapped_meta_gen = True
                                case _:
                                    pass
                        impl_tid = _unwrap_meta_tid(dm.arenas.types, imp_gb)

        if tr_m_inner.is_valid() and impl_tid.is_valid():
            var tr_mk = dm.arenas.types.get(tr_m_inner).kind
            var impl_is_known_type_val = False
            var impl_is_concrete_non_meta_val = False
            var ast_lit_kind = UInt8(0)
            var impl_c_pre = TypeId.INVALID
            _classify_impl_alias_type_vs_value(
                dm,
                diag,
                impl_alias,
                impl_tid,
                impl_unwrapped_meta_gen,
                use_site,
                impl_is_known_type_val,
                impl_is_concrete_non_meta_val,
                ast_lit_kind,
                impl_c_pre,
            )

            if case .trait_type(_) = tr_mk:
                if impl_is_concrete_non_meta_val:
                    return (
                        None,
                        Optional[String](
                            String(
                                "associated comptime '",
                                m_name,
                                "' must be a type, not a value",
                            )
                        ),
                        None,
                    )
                var c_res = check_trait_conformance_sema(
                    dm,
                    diag,
                    eval_ctx,
                    _unwrap_meta_tid(dm.arenas.types, impl_tid),
                    tr_m_inner,
                    use_site,
                )
                if c_res.verdict == TriBool.no:
                    var tr_nm_s = _type_name_for_diag(
                        dm.arenas.types,
                        dm.arenas.decls,
                        dm.arenas.traits,
                        dm.arenas.interner,
                        tr_m_inner,
                    )
                    return (
                        None,
                        Optional[String](
                            String(
                                "associated comptime '",
                                m_name,
                                "' does not conform to required trait '",
                                tr_nm_s,
                                "'",
                            )
                        ),
                        None,
                    )
            elif case .trait_intersection(_) = tr_mk:
                if impl_is_concrete_non_meta_val:
                    return (
                        None,
                        Optional[String](
                            String(
                                "associated comptime '",
                                m_name,
                                "' must be a type, not a value",
                            )
                        ),
                        None,
                    )
                var c_res = check_trait_conformance_sema(
                    dm,
                    diag,
                    eval_ctx,
                    _unwrap_meta_tid(dm.arenas.types, impl_tid),
                    tr_m_inner,
                    use_site,
                )
                if c_res.verdict == TriBool.no:
                    var tr_nm_i = _type_name_for_diag(
                        dm.arenas.types,
                        dm.arenas.decls,
                        dm.arenas.traits,
                        dm.arenas.interner,
                        tr_m_inner,
                    )
                    return (
                        None,
                        Optional[String](
                            String(
                                "associated comptime '",
                                m_name,
                                "' does not conform to required traits '",
                                tr_nm_i,
                                "'",
                            )
                        ),
                        None,
                    )
            elif case .type_type() = tr_mk:
                pass
            elif tr_member_ann_is_type_bound:
                if impl_is_concrete_non_meta_val:
                    return (
                        None,
                        Optional[String](
                            String(
                                "associated comptime '",
                                m_name,
                                "' must be a type, not a value",
                            )
                        ),
                        None,
                    )
            else:
                if case .some(val_err) = _check_assoc_alias_value_compat(
                    dm,
                    eval_ctx,
                    m4,
                    m_name,
                    tr_m_inner,
                    tr_m_tid,
                    impl_tid,
                    impl_c_pre,
                    impl_is_known_type_val,
                    ast_lit_kind,
                ):
                    return (None, Optional[String](val_err), None)

    var val_pid = ParamExprId.INVALID
    if dm.arenas.decls.has_body(impl_alias):
        var abody_cv = dm.arenas.decls.get_body(impl_alias).comptime_value
        if case .some(cv) = abody_cv:
            val_pid = dm.arenas.param_exprs.intern(ParamExprNode.value(cv))
    if case .some(cov_err) = _check_strict_assoc_origin_coverage(
        dm,
        diag,
        target_decl,
        target_type,
        trait_member,
        impl_alias,
        m_name,
        use_site,
    ):
        return (None, Optional[String](cov_err), None)

    return (
        Optional[WitnessRecord](
            WitnessRecord(
                trait_member,
                impl_alias,
                WitnessKind.alias_witness(impl_alias, val_pid),
                True,
            )
        ),
        None,
        None,
    )


@inline(.never)
def _check_cand_is_unavailable_witness(
    dm: DeclMaterializer,
    cand: DeclId,
    m_name: String,
) -> Optional[String]:
    """Checks whether a matched witness candidate is annotated `@unavailable`.
    """
    if not dm.arenas.decls.is_valid_id(cand):
        return None
    if case .some(ref_u) = dm.decl_ast_ref.find(cand):
        if dm.files.has_file(ref_u[0]):
            var u_ai = dm.files.entries[Int(ref_u[0].raw)].ast_idx
            if u_ai != 0xFFFF_FFFF and Int(u_ai) < len(dm.files.asts):
                ref u_ast = dm.files.asts[Int(u_ai)]
                if case .def_decl(u_ddi) = u_ast.get_stmt(ref_u[1]).kind:
                    var u_dv = u_ast.view_expr_ids(
                        u_ast.get_def_decl(u_ddi).decorators
                    )
                    for udi in range(len(u_dv)):
                        var u_du = u_ast.unwrap_parens(u_dv[udi])
                        if not u_du.is_valid():
                            continue
                        var u_dec_sym = UInt32(0)
                        match u_ast.get_expr(u_du).kind:
                            case .decl_ref(ds, _):
                                u_dec_sym = ds
                            case .call(dc, _):
                                var dcu = u_ast.unwrap_parens(dc)
                                if dcu.is_valid():
                                    if case .decl_ref(ds2, _) = u_ast.get_expr(
                                        dcu
                                    ).kind:
                                        u_dec_sym = ds2
                            case _:
                                pass
                        if (
                            u_dec_sym != 0
                            and dm.arenas.interner.resolve_ref(u_dec_sym)
                            == "unavailable"
                        ):
                            return Optional[String](
                                String(
                                    "cannot use @unavailable method '",
                                    m_name,
                                    "' to satisfy trait requirement",
                                )
                            )
    return None


@inline(.never)
def _try_synthesized_lifecycle_init_witness(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    target_decl: DeclId,
    trait_ref: TraitRefId,
    trait_member: DeclId,
    m_name: String,
    candidates: List[DeclId],
    conformance_cond: ConstraintId,
    use_site: FileSpan,
) -> Tuple[Bool, Optional[WitnessRecord], Optional[String]]:
    """Checks if a stdlib compiler-synthesized lifecycle `__init__` can satisfy
    `trait_member` when user candidates exist but none explicitly attempts it.
    """
    if m_name != "__init__":
        return (False, None, None)
    var tr_d_pre = _unwrap_import_decl_safe(
        dm, dm.arenas.traits.get(trait_ref).decl
    ) if (
        trait_ref.is_valid()
        and Int(trait_ref.raw) < Int(dm.arenas.traits.count())
    ) else DeclId.INVALID
    var m_own_pre = _unwrap_import_decl_safe(
        dm, dm.arenas.decls.get_entry(trait_member).parent_decl
    ) if dm.arenas.decls.is_valid_id(trait_member) else DeclId.INVALID
    var syn_own_pre = m_own_pre if dm.arenas.decls.is_valid_id(
        m_own_pre
    ) else tr_d_pre
    var syn_bit_pre = dm.arenas.std_symbols.trait_bit(syn_own_pre)
    if syn_bit_pre == 0:
        return (False, None, None)

    var is_move_tr = (
        syn_bit_pre
        & (
            StdSymbols.TRAIT_BIT_MOVABLE
            | StdSymbols.TRAIT_BIT_REGISTER_PASSABLE
            | StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
        )
    ) != 0
    var is_copy_tr = (
        syn_bit_pre
        & (
            StdSymbols.TRAIT_BIT_COPYABLE
            | StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
        )
    ) != 0
    var is_default_tr = (syn_bit_pre & StdSymbols.TRAIT_BIT_DEFAULTABLE) != 0
    if not (is_move_tr or is_copy_tr or is_default_tr):
        return (False, None, None)

    var has_explicit_attempt = False
    for ci_l in range(len(candidates)):
        var lc = candidates[ci_l]
        if not dm.arenas.decls.has_signature(lc):
            continue
        var lct = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(lc).type_id
        )
        if not lct.is_valid() or Int(lct.raw) >= Int(dm.arenas.types.count()):
            continue
        var lc_a = SliceSpan.EMPTY
        match dm.arenas.types.get(lct).kind:
            case .fn_type(_, la_sp, _, _):
                lc_a = la_sp
            case .generator_type(_, lg_b, _):
                var lg_bc = dm.arenas.types.resolve_canonical(lg_b)
                if lg_bc.is_valid() and Int(lg_bc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .fn_type(_, la_sp, _, _) = dm.arenas.types.get(
                        lg_bc
                    ).kind:
                        lc_a = la_sp
            case _:
                pass
        var la_v = dm.arenas.types.fn_param_slice_view(lc_a)
        if is_default_tr:
            var n_non_self_req = 0
            for lai in range(len(la_v)):
                if lai == 0 and la_v[lai].name_sym == StringInterner.SYM_SELF:
                    continue
                if not la_v[lai].has_default:
                    n_non_self_req += 1
            if n_non_self_req == 0:
                has_explicit_attempt = True
                break
        for lai in range(len(la_v)):
            if la_v[lai].passing == PassingKind.kw_only:
                var lan = dm.arenas.interner.resolve_ref(la_v[lai].name_sym)
                if is_copy_tr and lan == "copy":
                    has_explicit_attempt = True
                    break
                if is_move_tr and (lan == "move" or lan == "take"):
                    has_explicit_attempt = True
                    break
        if has_explicit_attempt:
            break

    if has_explicit_attempt:
        return (False, None, None)

    if is_copy_tr or is_default_tr:
        var eff_copy_req: StaticString = (
            "Defaultable" if is_default_tr else "Copyable"
        )
        if not is_default_tr:
            if (
                dm.arenas.std_symbols.has_trait_bit(
                    tr_d_pre, StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
                )
                or (syn_bit_pre & StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE) != 0
            ):
                eff_copy_req = "ImplicitlyCopyable"
        if case .some(bad_cf) = check_synthesized_copy_fields_conform(
            target_decl,
            eff_copy_req,
            conformance_cond,
            dm,
            diag,
            eval_ctx,
            use_site,
        ):
            return (True, None, Optional[String](bad_cf[1]))
    return (
        True,
        Optional[WitnessRecord](
            WitnessRecord(
                trait_member,
                target_decl,
                WitnessKind.fn_witness(trait_member, ParamExprId.INVALID),
                True,
            )
        ),
        None,
    )


@inline(.never)
def _candidates_all_distinct_arity(
    dm: DeclMaterializer,
    candidates: List[DeclId],
    trait_member: DeclId,
) -> Bool:
    """Returns `True` if every user candidate has a different param/arg arity than `trait_member`.
    """
    var tm_p_cnt = UInt32(0)
    var tm_a_cnt = UInt32(0)
    var tm_tid = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(trait_member).type_id
    )
    if tm_tid.is_valid() and Int(tm_tid.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(tm_tid).kind:
            case .fn_type(tp_s, ta_s, _, _):
                tm_p_cnt = tp_s.count
                tm_a_cnt = ta_s.count
            case .generator_type(gp_s, gb_t, _):
                tm_p_cnt = gp_s.count
                var gbc = dm.arenas.types.resolve_canonical(gb_t)
                if gbc.is_valid() and Int(gbc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .fn_type(_, ta_s, _, _) = dm.arenas.types.get(
                        gbc
                    ).kind:
                        tm_a_cnt = ta_s.count
            case _:
                return False
    for ci_a in range(len(candidates)):
        var ac = candidates[ci_a]
        if not dm.arenas.decls.has_signature(ac):
            return False
        var act = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(ac).type_id
        )
        if not act.is_valid() or Int(act.raw) >= Int(dm.arenas.types.count()):
            return False
        var cp_cnt: UInt32
        var ca_cnt = UInt32(0)
        var cand_sig_ok = True
        match dm.arenas.types.get(act).kind:
            case .fn_type(cp_s, ca_s, _, _):
                cp_cnt = cp_s.count
                ca_cnt = ca_s.count
            case .generator_type(cgp_s, cgb_t, _):
                cp_cnt = cgp_s.count
                var cgbc = dm.arenas.types.resolve_canonical(cgb_t)
                if cgbc.is_valid() and Int(cgbc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .fn_type(_, ca_s, _, _) = dm.arenas.types.get(
                        cgbc
                    ).kind:
                        ca_cnt = ca_s.count
            case _:
                cp_cnt = UInt32(0)
                cand_sig_ok = False
        if not cand_sig_ok or (cp_cnt == tm_p_cnt and ca_cnt == tm_a_cnt):
            return False
    return True


@inline(.never)
def _scan_trait_ref_for_default_impls(
    tr: TraitRefId,
    trait_ref: TraitRefId,
    trait_member: DeclId,
    target_type: TypeId,
    m_name_sym: UInt32,
    use_site: FileSpan,
    mut matcher: FnWitnessMatcher,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    mut seen_default_fns: Set[DeclId],
    mut raw_defaults: List[Tuple[TraitRefId, DeclId]],
):
    """Scans a single trait ref for matching default method implementations."""
    if not tr.is_valid() or Int(tr.raw) >= Int(dm.arenas.traits.count()):
        return
    var td = _unwrap_import_decl_safe(dm, dm.arenas.traits.get(tr).decl)
    if not dm.arenas.decls.is_valid_id(td):
        return
    if not dm.arenas.decls.has_signature(td) and not dm.active_decls.contains(
        td
    ):
        try:
            _ = dm.resolve_decl_signature(diag, td, use_site)
        except:
            pass
    if not dm.arenas.decls.has_body(td) and not dm.active_decls.contains(td):
        try:
            _ = dm.materialize_decl_body(diag, td, use_site)
        except:
            pass
    if not dm.arenas.decls.has_signature(td):
        return
    var tsig = dm.arenas.decls.get_signature(td).copy()
    if not tsig.members_scope.is_valid():
        return
    var hits = dm.arenas.scopes.lookup_local(tsig.members_scope, m_name_sym)
    for hi in range(len(hits)):
        var hf = hits[hi]
        if (
            hf not in seen_default_fns
            and dm.arenas.decls.get_entry(hf).kind == DeclKind.fn_decl
            and _is_trait_method_default_impl(dm, hf)
        ):
            var def_matches_req = hf == trait_member
            if not def_matches_req:
                var dm_res = matcher.match_fn_witness(
                    hf,
                    trait_member,
                    target_type,
                    trait_ref,
                    eval_ctx,
                    dm,
                    diag,
                    m4,
                    use_site,
                )
                if dm_res[0] == FnWitnessMatchVerdict.matched:
                    def_matches_req = True
            if def_matches_req:
                seen_default_fns.add(hf)
                raw_defaults.append((tr, hf))


@inline(.never)
def _collect_trait_default_witnesses(
    mut matcher: FnWitnessMatcher,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    target_decl: DeclId,
    target_type: TypeId,
    trait_ref: TraitRefId,
    trait_member: DeclId,
    m_name_sym: UInt32,
    use_site: FileSpan,
) -> List[Tuple[TraitRefId, DeclId]]:
    """Collects non-overridden default method witnesses across `trait_ref`, its
    ancestors, and sibling conformances on `target_decl`."""
    var search_traits = List[TraitRefId]()
    search_traits.append(trait_ref)
    if trait_ref.is_valid() and Int(trait_ref.raw) < Int(
        dm.arenas.traits.count()
    ):
        var ancs = dm.arenas.traits.snapshot_canonical_ancestors(trait_ref)
        for ai in range(len(ancs)):
            if ancs[ai] not in search_traits:
                search_traits.append(ancs[ai])
        if dm.arenas.decls.is_valid_id(target_decl):
            var t_cids = dm.arenas.conformances.conformances_for_target(
                target_decl
            )
            for tci in range(len(t_cids)):
                var tcrec = dm.arenas.conformances.get(t_cids[tci]).copy()
                if tcrec.is_erroneous or tcrec.spec.is_negated:
                    continue
                var dtr = tcrec.spec.trait_ref
                if (
                    dtr.is_valid()
                    and dtr != trait_ref
                    and dtr not in search_traits
                    and Int(dtr.raw) < Int(dm.arenas.traits.count())
                ):
                    var dtr_ancs = (
                        dm.arenas.traits.snapshot_canonical_ancestors(dtr)
                    )
                    var inherits_cur = False
                    for dai in range(len(dtr_ancs)):
                        if dtr_ancs[dai] == trait_ref:
                            inherits_cur = True
                            break
                    if inherits_cur:
                        search_traits.append(dtr)

    var raw_defaults = List[Tuple[TraitRefId, DeclId]]()
    var seen_default_fns = Set[DeclId]()
    for ti in range(len(search_traits)):
        _scan_trait_ref_for_default_impls(
            search_traits[ti],
            trait_ref,
            trait_member,
            target_type,
            m_name_sym,
            use_site,
            matcher,
            dm,
            diag,
            eval_ctx,
            m4,
            seen_default_fns,
            raw_defaults,
        )

    # Unconditionally check all conformances on target_decl for sibling defaults & conflicts
    var target_confs = dm.arenas.conformances.conformances_for_target(
        target_decl
    )
    for ci in range(len(target_confs)):
        var crec = dm.arenas.conformances.get(target_confs[ci]).copy()
        if crec.is_erroneous or crec.spec.is_negated:
            continue
        var ctr = crec.spec.trait_ref
        var ctraits = List[TraitRefId]()
        ctraits.append(ctr)
        if ctr.is_valid() and Int(ctr.raw) < Int(dm.arenas.traits.count()):
            var cancs = dm.arenas.traits.snapshot_canonical_ancestors(ctr)
            for ai in range(len(cancs)):
                ctraits.append(cancs[ai])
        for cti in range(len(ctraits)):
            _scan_trait_ref_for_default_impls(
                ctraits[cti],
                trait_ref,
                trait_member,
                target_type,
                m_name_sym,
                use_site,
                matcher,
                dm,
                diag,
                eval_ctx,
                m4,
                seen_default_fns,
                raw_defaults,
            )

    # Prune ancestor defaults overridden by a more-derived trait default
    var defaults = List[Tuple[TraitRefId, DeclId]]()
    for ri in range(len(raw_defaults)):
        var cand = raw_defaults[ri]
        var t_anc = cand[0]
        var is_overridden = False
        for rj in range(len(raw_defaults)):
            if ri == rj:
                continue
            var t_der = raw_defaults[rj][0]
            if t_der == t_anc:
                continue
            if t_der.is_valid() and Int(t_der.raw) < Int(
                dm.arenas.traits.count()
            ):
                var der_ancs = dm.arenas.traits.snapshot_canonical_ancestors(
                    t_der
                )
                if t_anc in der_ancs:
                    is_overridden = True
                    break
        if not is_overridden:
            defaults.append(cand)
    return defaults^


@inline(.never)
def _emit_diamond_default_conflict(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    target_decl: DeclId,
    m_name_sym: UInt32,
    m_name: String,
    defaults: List[Tuple[TraitRefId, DeclId]],
    use_site: FileSpan,
) -> DiagId:
    """Emits (or returns cached) `diamond-default-conflict` diagnostic."""
    var dkey = (target_decl, m_name_sym)
    if case .some(prev_did) = (
        dm.arenas.conformances.diamond_conflict_diags.find(dkey)
    ):
        return prev_did
    var t1_name = _trait_name(
        dm.arenas.traits,
        dm.arenas.decls,
        dm.arenas.interner,
        defaults[0][0],
    )
    var t2_name = _trait_name(
        dm.arenas.traits,
        dm.arenas.decls,
        dm.arenas.interner,
        defaults[1][0],
    )
    var st_span = dm.arenas.decls.get_entry(target_decl).span
    var did = diag.emit(
        "diamond-default-conflict",
        st_span if st_span.file.is_valid() else use_site,
        String(
            "trait method requirement '",
            m_name,
            "' has conflicting default implementations in '",
            t1_name,
            "' and '",
            t2_name,
            "'; you must implement it manually",
        ),
    )
    var s1 = dm.arenas.decls.get_entry(defaults[0][1]).span
    var s2 = dm.arenas.decls.get_entry(defaults[1][1]).span
    diag.add_note(
        did,
        s1 if s1.file.is_valid() else use_site,
        String(
            "original default implementation from trait '", t1_name, "' here"
        ),
    )
    diag.add_note(
        did,
        s2 if s2.file.is_valid() else use_site,
        String("conflicting implementation from trait '", t2_name, "' here"),
    )
    dm.arenas.conformances.diamond_conflict_diags[dkey] = did
    return did


@inline(.never)
def _try_synthesized_missing_method_witness(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    target_decl: DeclId,
    trait_ref: TraitRefId,
    trait_member: DeclId,
    m_name: String,
    conformance_cond: ConstraintId,
    use_site: FileSpan,
) -> Tuple[Bool, Optional[WitnessRecord], Optional[String]]:
    """Checks compiler-synthesized lifecycle & enum methods (`08` §1.1 & §4.1).
    """
    var tr_d_fn = _unwrap_import_decl_safe(
        dm, dm.arenas.traits.get(trait_ref).decl
    ) if (
        trait_ref.is_valid()
        and Int(trait_ref.raw) < Int(dm.arenas.traits.count())
    ) else DeclId.INVALID
    var m_owner_d = _unwrap_import_decl_safe(
        dm, dm.arenas.decls.get_entry(trait_member).parent_decl
    ) if dm.arenas.decls.is_valid_id(trait_member) else DeclId.INVALID
    var syn_owner_d = m_owner_d if dm.arenas.decls.is_valid_id(
        m_owner_d
    ) else tr_d_fn
    var syn_bit = dm.arenas.std_symbols.trait_bit(syn_owner_d)
    if syn_bit == 0:
        return (False, None, None)

    var t_kind_syn = dm.arenas.decls.get_entry(target_decl).kind
    comptime SYN_INIT_BITS: UInt64 = (
        StdSymbols.TRAIT_BIT_MOVABLE
        | StdSymbols.TRAIT_BIT_COPYABLE
        | StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
        | StdSymbols.TRAIT_BIT_REGISTER_PASSABLE
        | StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
        | StdSymbols.TRAIT_BIT_DEFAULTABLE
    )
    var is_syn_method = (
        (
            m_name == "__deinit__"
            and (syn_bit & StdSymbols.TRAIT_BIT_DEINITABLE) != 0
        )
        or (m_name == "__init__" and (syn_bit & SYN_INIT_BITS) != 0)
        or (
            t_kind_syn == DeclKind.enum_decl
            and (
                (
                    (m_name == "__eq__" or m_name == "__ne__")
                    and (syn_bit & StdSymbols.TRAIT_BIT_EQUATABLE) != 0
                )
                or (
                    m_name == "__hash__"
                    and (syn_bit & StdSymbols.TRAIT_BIT_HASHABLE) != 0
                )
            )
        )
    )
    if not is_syn_method:
        return (False, None, None)

    if (
        m_name == "__init__"
        and (
            syn_bit
            & (
                StdSymbols.TRAIT_BIT_COPYABLE
                | StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
            )
        )
        != 0
    ):
        var eff_copy_req0: StaticString = "Copyable"
        if (
            dm.arenas.std_symbols.has_trait_bit(
                tr_d_fn, StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
            )
            or (syn_bit & StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE) != 0
        ):
            eff_copy_req0 = "ImplicitlyCopyable"
        if case .some(bad_cf0) = check_synthesized_copy_fields_conform(
            target_decl,
            eff_copy_req0,
            conformance_cond,
            dm,
            diag,
            eval_ctx,
            use_site,
        ):
            return (True, None, Optional[String](bad_cf0[1]))
    return (
        True,
        Optional[WitnessRecord](
            WitnessRecord(
                trait_member,
                target_decl,
                WitnessKind.fn_witness(trait_member, ParamExprId.INVALID),
                True,
            )
        ),
        None,
    )


@inline(.never)
def _verify_trait_fn_member(
    mut matcher: FnWitnessMatcher,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    target_decl: DeclId,
    target_type: TypeId,
    target_sig: DeclSignature,
    trait_ref: TraitRefId,
    trait_member: DeclId,
    m_entry: DeclEntry,
    m_name: String,
    ext_decl: DeclId,
    use_site: FileSpan,
    conformance_cond: ConstraintId,
) -> Tuple[Optional[WitnessRecord], Optional[String], Optional[DiagId]]:
    """Verifies a trait method (`DeclKind.fn_decl`) requirement via direct witnesses,
    default implementations (with diamond-conflict check), and synthesized lifecycle methods.
    """
    var candidates = List[DeclId]()
    if target_sig.members_scope.is_valid():
        var hits = dm.arenas.scopes.lookup_local(
            target_sig.members_scope, m_entry.name_sym
        )
        for hi in range(len(hits)):
            if dm.arenas.decls.get_entry(hits[hi]).kind == DeclKind.fn_decl:
                candidates.append(hits[hi])
    if ext_decl.is_valid() and dm.arenas.decls.has_signature(ext_decl):
        var esig = dm.arenas.decls.get_signature(ext_decl).copy()
        if esig.members_scope.is_valid():
            var hits = dm.arenas.scopes.lookup_local(
                esig.members_scope, m_entry.name_sym
            )
            for hi in range(len(hits)):
                if dm.arenas.decls.get_entry(hits[hi]).kind == DeclKind.fn_decl:
                    candidates.append(hits[hi])

    var last_verdict = FnWitnessMatchVerdict.inconclusive
    var unavailable_witness_reason: Optional[String] = None
    for ci in range(len(candidates)):
        var cand = candidates[ci]
        var mres = matcher.match_fn_witness(
            cand,
            trait_member,
            target_type,
            trait_ref,
            eval_ctx,
            dm,
            diag,
            m4,
            use_site,
        )
        if mres[0] == FnWitnessMatchVerdict.matched:
            # Mojo 1.3.0: `@deprecated` trait witnesses do NOT warn at the
            # conformance list, whereas `@unavailable` methods cannot satisfy
            # a trait requirement (`StabilityMarkers.cpp:233`, `unavailable_diags.mojo:272`).
            var cand_unavail_msg = _check_cand_is_unavailable_witness(
                dm, cand, m_name
            )
            if cand_unavail_msg:
                unavailable_witness_reason = cand_unavail_msg.copy()
                continue
            return (
                Optional[WitnessRecord](
                    WitnessRecord(
                        trait_member,
                        cand,
                        WitnessKind.fn_witness(cand, mres[1]),
                        True,
                    )
                ),
                None,
                None,
            )
        last_verdict = mres[0]

    if unavailable_witness_reason:
        return (None, unavailable_witness_reason^, None)

    var deferred_sig_mismatch: Optional[String] = None
    if len(candidates) > 0:
        var syn_init = _try_synthesized_lifecycle_init_witness(
            dm,
            diag,
            eval_ctx,
            target_decl,
            trait_ref,
            trait_member,
            m_name,
            candidates,
            conformance_cond,
            use_site,
        )
        if syn_init[0]:
            return (syn_init[1].copy(), syn_init[2].copy(), None)

        var reason = String("signature mismatch for method '", m_name, "'")
        if last_verdict == FnWitnessMatchVerdict.mismatch_staticness:
            reason = String("staticmethod mismatch for method '", m_name, "'")
        elif last_verdict == FnWitnessMatchVerdict.mismatch_async:
            reason = String("async mismatch for method '", m_name, "'")
        elif (
            last_verdict
            == FnWitnessMatchVerdict.mismatch_mutability_or_convention
        ):
            reason = String(
                "argument convention mismatch for method '", m_name, "'"
            )

        var all_distinct_arity = (
            m_name != "__init__"
            and last_verdict == FnWitnessMatchVerdict.mismatch_signature
            and dm.arenas.decls.has_signature(trait_member)
            and _candidates_all_distinct_arity(dm, candidates, trait_member)
        )
        var trait_member_has_default = _is_trait_method_default_impl(
            dm, trait_member
        )
        if not all_distinct_arity and not trait_member_has_default:
            return (None, Optional[String](reason), None)
        deferred_sig_mismatch = Optional[String](reason)

    var defaults = _collect_trait_default_witnesses(
        matcher,
        dm,
        diag,
        eval_ctx,
        m4,
        target_decl,
        target_type,
        trait_ref,
        trait_member,
        m_entry.name_sym,
        use_site,
    )
    if len(defaults) >= 2:
        var did = _emit_diamond_default_conflict(
            dm, diag, target_decl, m_entry.name_sym, m_name, defaults, use_site
        )
        return (None, None, did)
    if len(defaults) == 1:
        var def_fn = defaults[0][1]
        return (
            Optional[WitnessRecord](
                WitnessRecord(
                    trait_member,
                    def_fn,
                    WitnessKind.fn_witness(def_fn, ParamExprId.INVALID),
                    True,
                )
            ),
            None,
            None,
        )

    var syn_missing = _try_synthesized_missing_method_witness(
        dm,
        diag,
        eval_ctx,
        target_decl,
        trait_ref,
        trait_member,
        m_name,
        conformance_cond,
        use_site,
    )
    if syn_missing[0]:
        return (syn_missing[1].copy(), syn_missing[2].copy(), None)

    if deferred_sig_mismatch:
        return (None, deferred_sig_mismatch, None)
    return (
        None,
        Optional[String](String("missing required method '", m_name, "'")),
        None,
    )


def _verify_single_trait_member(
    mut matcher: FnWitnessMatcher,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    target_decl: DeclId,
    target_type: TypeId,
    trait_ref: TraitRefId,
    trait_member: DeclId,
    ext_decl: DeclId,
    use_site: FileSpan,
    conformance_cond: ConstraintId = ConstraintId.INVALID,
) -> Tuple[Optional[WitnessRecord], Optional[String], Optional[DiagId]]:
    """Verifies a single trait requirement (alias_decl w/ MOCO-2068 fallback or fn_decl w/ diamond check).
    Returns `(witness, failure_note_msg, already_emitted_diag_id)`.
    """
    if not dm.arenas.decls.is_valid_id(trait_member):
        return (None, Optional[String]("invalid trait member"), None)
    var m_entry = dm.arenas.decls.get_entry(trait_member).copy()
    var m_name = String(dm.arenas.interner.resolve_ref(m_entry.name_sym))
    if not dm.arenas.decls.has_signature(target_decl):
        return (None, Optional[String]("missing target signature"), None)
    var target_sig = dm.arenas.decls.get_signature(target_decl).copy()

    if m_entry.kind == DeclKind.alias_decl:
        return _verify_trait_alias_member(
            dm,
            diag,
            eval_ctx,
            m4,
            target_decl,
            target_type,
            target_sig,
            trait_ref,
            trait_member,
            m_entry,
            m_name,
            ext_decl,
            use_site,
        )
    if m_entry.kind == DeclKind.fn_decl:
        return _verify_trait_fn_member(
            matcher,
            dm,
            diag,
            eval_ctx,
            m4,
            target_decl,
            target_type,
            target_sig,
            trait_ref,
            trait_member,
            m_entry,
            m_name,
            ext_decl,
            use_site,
            conformance_cond,
        )
    return (None, None, None)


def resolve_conformance_member(
    mut matcher: FnWitnessMatcher,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    conformance_id: ConformanceId,
    trait_member: DeclId,
    target_type: TypeId = TypeId.INVALID,
    use_site: FileSpan = FileSpan.INVALID,
) -> Optional[WitnessRecord]:
    """Lazy CALROC witness resolution with Rule E2 single-diagnostic conformance poisoning.
    """
    if not conformance_id.is_valid() or Int(conformance_id.raw) >= Int(
        dm.arenas.conformances.count()
    ):
        return None

    var rec = dm.arenas.conformances.get(conformance_id).copy()
    if rec.is_erroneous:
        return None
    if rec.spec.is_negated:
        return None

    ref existing_w = dm.arenas.conformances.witness_pool
    if not rec.witnesses.is_empty():
        var w_end = Int(rec.witnesses.start) + Int(rec.witnesses.count)
        if w_end <= len(existing_w):
            for wi in range(Int(rec.witnesses.start), w_end):
                if (
                    existing_w[wi].trait_member == trait_member
                    and existing_w[wi].is_resolved
                ):
                    return existing_w[wi].copy()

    var trait_ref = rec.spec.trait_ref
    if not trait_ref.is_valid() or Int(trait_ref.raw) >= Int(
        dm.arenas.traits.count()
    ):
        return None
    var trait_decl = dm.arenas.traits.get(trait_ref).decl
    var target_decl = rec.target_decl
    var ext_decl = (
        rec.source_decl if rec.source_kind
        == ConformanceSourceKind.extension_decl else DeclId.INVALID
    )

    if not dm.arenas.decls.is_valid_id(
        trait_decl
    ) or not dm.arenas.decls.is_valid_id(target_decl):
        return None

    if not dm.arenas.decls.has_body(
        trait_decl
    ) and not dm.active_decls.contains(trait_decl):
        try:
            _ = dm.materialize_decl_body(diag, trait_decl, use_site)
        except:
            pass
    if not dm.arenas.decls.has_body(
        target_decl
    ) and not dm.active_decls.contains(target_decl):
        try:
            _ = dm.materialize_decl_body(diag, target_decl, use_site)
        except:
            pass
    if (
        ext_decl.is_valid()
        and not dm.arenas.decls.has_body(ext_decl)
        and not dm.active_decls.contains(ext_decl)
    ):
        try:
            _ = dm.materialize_decl_body(diag, ext_decl, use_site)
        except:
            pass

    var eff_target_type = target_type
    if not eff_target_type.is_valid() and dm.arenas.decls.has_signature(
        target_decl
    ):
        eff_target_type = _unwrap_meta_tid(
            dm.arenas.types,
            dm.arenas.decls.get_signature(target_decl).type_id,
        )

    # Install conformance's `where` condition into scoped assumptions (06 §3.2 #2)
    var scope_guard = eval_ctx.push_assumption_scope()
    if rec.spec.condition.is_valid() and dm.arenas.constraints.is_valid_id(
        rec.spec.condition
    ):
        var cond_prop = dm.arenas.constraints.get(
            rec.spec.condition
        ).proposition
        eval_ctx.assumptions.push_cond_assumptions(
            cond_prop,
            dm.arenas.param_exprs,
            dm.arenas.traits,
            False,
        )

    var res = _verify_single_trait_member(
        matcher,
        dm,
        diag,
        eval_ctx,
        m4,
        target_decl,
        eff_target_type,
        trait_ref,
        trait_member,
        ext_decl,
        use_site,
        rec.spec.condition,
    )

    if res[0]:
        eval_ctx.pop_assumption_scope(scope_guard)
        var w = res[0].value().copy()
        var wlist = List[WitnessRecord]()
        if not rec.witnesses.is_empty():
            var w_end = Int(rec.witnesses.start) + Int(rec.witnesses.count)
            if w_end <= len(dm.arenas.conformances.witness_pool):
                for wi in range(Int(rec.witnesses.start), w_end):
                    wlist.append(dm.arenas.conformances.witness_pool[wi].copy())
        wlist.append(w.copy())
        var new_span = dm.arenas.conformances.push_witnesses(ImmSpan(wlist))
        dm.arenas.conformances.records[
            Int(conformance_id.raw)
        ].witnesses = new_span
        return w^

    # Requirement failed: if diamond-default-conflict already emitted, poison conformance directly
    if case .some(already_did) = res[2]:
        eval_ctx.pop_assumption_scope(scope_guard)
        dm.arenas.conformances.mark_erroneous(conformance_id, already_did)
        dm.arenas.conformances.invalidate_cache()
        return None

    # Otherwise scan remaining trait members to emit single primary "missing-trait-requirement" + notes (Rule E2)
    var notes = List[Tuple[FileSpan, String]]()
    if res[1]:
        var mspan = dm.arenas.decls.get_entry(trait_member).span
        notes.append((mspan, res[1].value()))

    if dm.arenas.decls.has_body(trait_decl):
        var chv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(trait_decl).child_decls
        )
        var chs = List[DeclId](capacity=len(chv))
        for ci in range(len(chv)):
            chs.append(chv[ci])
        for ci in range(len(chs)):
            var cm = chs[ci]
            if cm == trait_member:
                continue
            var sub_res = _verify_single_trait_member(
                matcher,
                dm,
                diag,
                eval_ctx,
                m4,
                target_decl,
                eff_target_type,
                trait_ref,
                cm,
                ext_decl,
                use_site,
            )
            if sub_res[1]:
                var cmspan = dm.arenas.decls.get_entry(cm).span
                notes.append((cmspan, sub_res[1].value()))

    eval_ctx.pop_assumption_scope(scope_guard)

    var tname = _type_name_for_diag(
        dm.arenas.types,
        dm.arenas.decls,
        dm.arenas.traits,
        dm.arenas.interner,
        eff_target_type,
    )
    var tr_name = _trait_name(
        dm.arenas.traits, dm.arenas.decls, dm.arenas.interner, trait_ref
    )
    var src_span = dm.arenas.decls.get_entry(rec.source_decl).span
    var err_span = src_span if src_span.file.is_valid() else (
        use_site if use_site.file.is_valid() else dm.arenas.decls.get_entry(
            target_decl
        ).span
    )
    var did = diag.emit(
        "missing-trait-requirement",
        err_span,
        String(
            "'",
            tname,
            "' does not implement all requirements for '",
            tr_name,
            "'",
        ),
    )
    for ni in range(len(notes)):
        var nspan = notes[ni][0] if notes[ni][0].file.is_valid() else err_span
        diag.add_note(did, nspan, notes[ni][1])

    dm.arenas.conformances.mark_erroneous(conformance_id, did)
    dm.arenas.conformances.invalidate_cache()
    return None


def resolve_conformance_member(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    conformance_id: ConformanceId,
    trait_member: DeclId,
    target_type: TypeId = TypeId.INVALID,
    use_site: FileSpan = FileSpan.INVALID,
) -> Optional[WitnessRecord]:
    """Convenience overload constructing `FnWitnessMatcher` directly."""
    var matcher = FnWitnessMatcher()
    return resolve_conformance_member(
        matcher,
        dm,
        diag,
        eval_ctx,
        m4,
        conformance_id,
        trait_member,
        target_type,
        use_site,
    )
