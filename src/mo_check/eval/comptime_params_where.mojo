"""Phase 4 struct/fn parameter slot resolution, trait/where checking, defines & reflect."""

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
    DeclSignature,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.origins import OriginMutability
from mo_check.ir.traits_ir import ConformanceSpec
from mo_check.ir.interner import StringInterner
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ReflectOpKind,
)
from mo_check.ir.types import (
    ArgConvention,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import (
    AstUnaryOp,
    FileAstArena,
)
from .assumptions import (
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    SpecToken,
    _unwrap_builtin_dtype_scalar,
    _unwrap_builtin_int_scalar,
    eval_defined_bool,
    eval_defined_dtype,
    eval_defined_int,
    eval_defined_string,
)
from .propositions import (
    check_conformance_with_assumptions,
    discharge_constraint_list,
    eval_conformance_condition_expr,
)
from .stage1_fold import (
    IndexParameterReplacer,
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)
from .variadics import (
    _substitute_bound_type_for_reflect,
    eval_reflect_query,
)
from .comptime_core import (
    ComptimeCFContext,
    ComptimeEvalDispatch,
    _CT_LIST_BLOB_TAG,
    _eval_diag_id,
    _extract_ast_string,
    _extract_container_elem_type,
    _extract_leading_outer_struct_gen_info,
    _extract_tuple_elem_types,
    _is_floating_point_dtype,
    _param_expr_has_generic_param,
    _pvalue_has_generic_param,
    _pvalue_has_generic_param_cached,
    _pvalue_is_concrete,
    _pvalue_spec_key,
    _type_id_is_concrete,
    _type_id_is_concrete_cached,
    _unwrap_dtype_from_param_expr,
    _unwrap_import_decl,
    _unwrap_ref_and_canon,
)
from .comptime_source_alias import (
    _ct_is_never_type_sa,
    _ct_normalize_default_error_type_sa,
    _ct_specialize_gen_fn_sig_type,
    _pe_std_typelist_or_paramlist_decl_sa,
    _subst_decl_refs_in_pe_eval,
    _subst_decl_refs_in_type_eval,
    deduce_infer_only_struct_slots,
    flatten_variadic_struct_pes,
    narrow_mut_origin_pval_for_imm_param,
    normalize_mojo_source_default_string_pe_impl,
    pe_is_variadic_pack_node,
    resolve_mojo_source_alias_refs_in_pe_impl,
    resolve_mojo_source_struct_type_projection_impl,
    split_variadic_struct_pes_for_decl,
)
from .comptime_where_guard import (
    ast_where_eligible_for_comptime_fallback,
    is_std_bool_struct_type_wg,
)


@fieldwise_init
struct _ResolvedStructParams(Copyable, Movable):
    var pdecls: List[DeclId]
    var sub_vals: List[PValue]
    var slot_exprs: List[ParamExprId]
    var all_concrete: Bool
    var all_filled: Bool
    var spec_key: String


def _resolve_struct_type_params[
    H: ComptimeEvalDispatch
](
    sd: DeclId,
    st_pspan: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> _ResolvedStructParams:
    if not dm.arenas.decls.is_valid_id(sd) or not dm.arenas.decls.has_signature(
        sd
    ):
        return _ResolvedStructParams(
            List[DeclId](),
            List[PValue](),
            List[ParamExprId](),
            True,
            True,
            String(""),
        )
    var ssig = dm.arenas.decls.get_signature(sd).copy()
    var sp_view = dm.arenas.decls.decl_ids_view(ssig.param_decls)
    var struct_pdecls = List[DeclId](capacity=len(sp_view))
    for pi in range(len(sp_view)):
        struct_pdecls.append(sp_view[pi])
    var p_span = dm.arenas.decls.get_param_specs(sd)
    var p_specs_v = dm.arenas.types.fn_param_slice_view(p_span)
    var p_specs = List[FnParamSpec](capacity=len(p_specs_v))
    for pi in range(len(p_specs_v)):
        p_specs.append(p_specs_v[pi])
    var se = dm.arenas.decls.get_entry(sd).copy()
    var pv_view = dm.arenas.types.param_slice_view(st_pspan)
    var pv_s = List[ParamExprId](capacity=len(pv_view))
    for pi in range(len(pv_view)):
        pv_s.append(pv_view[pi])
    var n_sp = len(struct_pdecls)
    var n_iter = max(n_sp, len(pv_s))
    var struct_sub_vals = List[PValue](capacity=n_iter)
    var struct_all_concrete = True
    var struct_all_filled = True
    var def_fdepth = ctx.push_frame()
    var slot_exprs = List[ParamExprId](capacity=n_iter)
    for pi in range(n_iter):
        var pv_val = PValue.none_val()
        if pi < len(pv_s):
            var pev = eval_param_expr_with_inliner(
                pv_s[pi],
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
            pv_val = (
                pev.value if pev.kind
                != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                    pv_s[pi]
                )
            )
        elif pi < n_sp:
            var has_val = False
            var has_def = pi < len(p_specs) and p_specs[pi].has_default
            var is_var_p = pi < len(p_specs) and (
                p_specs[pi].passing == PassingKind.variadic_types
                or p_specs[pi].passing == PassingKind.variadic_vals
            )
            if has_def:
                if p_specs[pi].default_expr.is_valid():
                    var def_pe = normalize_mojo_source_default_string_pe_impl[
                        H
                    ](dm, diag, sd, p_specs[pi].default_expr)
                    var repl = IndexParameterReplacer.full(ImmSpan(slot_exprs))
                    def_pe = repl.replace_expr(
                        def_pe,
                        dm.arenas.param_exprs,
                        dm.arenas.types,
                        dm.arenas.origins,
                        dm.arenas.constraints,
                        diag,
                        eff_site,
                    )
                    var def_dmap = Dict[DeclId, ParamExprId]()
                    for dpi in range(min(len(struct_pdecls), len(slot_exprs))):
                        if (
                            struct_pdecls[dpi].is_valid()
                            and slot_exprs[dpi].is_valid()
                        ):
                            def_dmap[struct_pdecls[dpi]] = slot_exprs[dpi]
                    if len(def_dmap) > 0:
                        def_pe = _subst_decl_refs_in_pe_eval(
                            def_pe, def_dmap, dm
                        )
                    def_pe = resolve_mojo_source_alias_refs_in_pe_impl[H](
                        dm, diag, def_pe
                    )
                    var dr = eval_param_expr_with_inliner(
                        def_pe,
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
                    if dr.kind != EvalOutcomeKind.error_poisoned:
                        pv_val = dr.value
                    else:
                        pv_val = PValue.symbolic_param_expr(def_pe)
                    var is_sym_pv = False
                    if case .symbolic_param_expr(_) = pv_val:
                        is_sym_pv = True
                    if se.source_kind == DeclOriginSource.mojo_source and (
                        dr.kind == EvalOutcomeKind.error_poisoned
                        or (
                            is_sym_pv
                            and not _pvalue_has_generic_param(pv_val, dm)
                        )
                    ):
                        var prev_opq = cf_ctx.exec.next_opaque_fallback_id
                        if case .some(dr2) = _eval_ast_param_default_expr[H](
                            sd, pi, dm, diag, ctx, cf_ctx, eff_site
                        ):
                            if dr2.kind != EvalOutcomeKind.error_poisoned and (
                                cf_ctx.exec.next_opaque_fallback_id == prev_opq
                                or _pvalue_has_generic_param(dr2.value, dm)
                            ):
                                pv_val = dr2.value
                    has_val = True
                elif se.source_kind == DeclOriginSource.mojo_source:
                    var prev_opq = cf_ctx.exec.next_opaque_fallback_id
                    if case .some(dr) = _eval_ast_param_default_expr[H](
                        sd, pi, dm, diag, ctx, cf_ctx, eff_site
                    ):
                        if dr.kind != EvalOutcomeKind.error_poisoned and (
                            cf_ctx.exec.next_opaque_fallback_id == prev_opq
                            or _pvalue_has_generic_param(dr.value, dm)
                        ):
                            pv_val = dr.value
                            has_val = True
            elif is_var_p:
                pv_val = PValue.param_list_val(
                    dm.arenas.types.type_type(), SliceSpan.EMPTY
                )
                has_val = True
            elif (
                len(p_specs) == 0
                and se.source_kind == DeclOriginSource.mojo_source
            ):
                var prev_opq = cf_ctx.exec.next_opaque_fallback_id
                if case .some(dr) = _eval_ast_param_default_expr[H](
                    sd, pi, dm, diag, ctx, cf_ctx, eff_site
                ):
                    if dr.kind != EvalOutcomeKind.error_poisoned and (
                        cf_ctx.exec.next_opaque_fallback_id == prev_opq
                        or _pvalue_has_generic_param(dr.value, dm)
                    ):
                        pv_val = dr.value
                        has_val = True
            if not has_val:
                struct_all_concrete = False
                struct_all_filled = False
                var p_tid = dm.arenas.decls.get_signature(
                    struct_pdecls[pi]
                ).type_id if dm.arenas.decls.has_signature(
                    struct_pdecls[pi]
                ) else dm.arenas.types.type_type()
                pv_val = PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(struct_pdecls[pi], p_tid)
                    )
                )
        if case .ellipsis_val() = pv_val:
            struct_all_concrete = False
        elif not _pvalue_is_concrete(pv_val, dm):
            struct_all_concrete = False
        struct_sub_vals.append(pv_val)
        var slot_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, pv_val)
        slot_exprs.append(slot_pe)
        if pi < n_sp and struct_pdecls[pi].is_valid():
            ctx.bind_decl(struct_pdecls[pi], pv_val)
            var psym = dm.arenas.decls.get_entry(struct_pdecls[pi]).name_sym
            if psym != 0:
                ctx.bind_local(psym, pv_val)
    ctx.pop_frame(def_fdepth)
    var struct_spec_key = String("")
    if len(struct_pdecls) > 0:
        struct_spec_key = "S" + String(sd.raw) + "["
        for pi in range(len(struct_sub_vals)):
            if pi > 0:
                struct_spec_key += ","
            struct_spec_key += _pvalue_spec_key(struct_sub_vals[pi], dm)
        struct_spec_key += "]"
    return _ResolvedStructParams(
        struct_pdecls^,
        struct_sub_vals^,
        slot_exprs^,
        struct_all_concrete,
        struct_all_filled,
        struct_spec_key^,
    )


def _substitute_field_type[
    H: ComptimeEvalDispatch
](
    raw_ftid: TypeId,
    sd: DeclId,
    st_pspan: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> TypeId:
    var ftid = _unwrap_ref_and_canon(raw_ftid, dm)
    if not ftid.is_valid():
        return TypeId.INVALID
    if not dm.arenas.decls.is_valid_id(sd) or not dm.arenas.decls.has_signature(
        sd
    ):
        return ftid
    var ssig = dm.arenas.decls.get_signature(sd).copy()
    if ssig.param_decls.is_empty():
        return ftid
    var sp_res = _resolve_struct_type_params[H](
        sd, st_pspan, dm, diag, ctx, cf_ctx, eff_site
    )
    var af = ctx.push_frame()
    for pi in range(min(len(sp_res.pdecls), len(sp_res.sub_vals))):
        var pdecl = sp_res.pdecls[pi]
        if pdecl.is_valid():
            ctx.bind_decl(pdecl, sp_res.sub_vals[pi])
            var psym = dm.arenas.decls.get_entry(pdecl).name_sym
            if psym != 0:
                ctx.bind_local(psym, sp_res.sub_vals[pi])
    if len(sp_res.slot_exprs) > 0:
        var repl = IndexParameterReplacer.full(ImmSpan(sp_res.slot_exprs))
        ftid = repl.replace_type(
            ftid,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.constraints,
            diag,
            eff_site,
        )
    ftid = _substitute_bound_type_for_reflect(
        ftid,
        ctx,
        dm,
        diag,
        cf_ctx.memo.inliner,
        eff_site,
        emit_div_zero_error=False,
    )
    ctx.pop_frame(af)
    return _unwrap_ref_and_canon(ftid, dm)


def _trait_ref_matches_name(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    tref: TraitRefId,
    span: FileSpan,
    is_negated: Bool,
) -> Bool:
    if not tref.is_valid():
        return False
    var tr_d = _unwrap_import_decl(
        dm, diag, dm.arenas.traits.get(tref).decl, span
    )
    var tb = dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
        tr_d, dm.arenas.decls, dm.arenas.interner
    )
    if is_negated:
        if (
            tb
            & (
                StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
                | StdSymbols.TRAIT_BIT_COPYABLE
            )
        ) != 0:
            return True
    else:
        if (
            tb
            & (
                StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
                | StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
            )
        ) != 0:
            return True
    if not is_negated:
        var ancs = dm.arenas.traits.snapshot_canonical_ancestors(tref)
        for ai in range(len(ancs)):
            var ad = _unwrap_import_decl(
                dm, diag, dm.arenas.traits.get(ancs[ai]).decl, span
            )
            var ab = dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
                ad, dm.arenas.decls, dm.arenas.interner
            )
            if (
                ab
                & (
                    StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
                    | StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
                )
            ) != 0:
                return True
    return False


def _eval_conf_cond[
    H: ComptimeEvalDispatch
](
    cond_id: ConstraintId,
    s_decl: DeclId,
    st_pspan: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> TriBool:
    if not cond_id.is_valid():
        return TriBool.yes
    if not dm.arenas.constraints.is_valid_id(cond_id):
        return TriBool.unknown
    var cond_prop = dm.arenas.constraints.get(cond_id).proposition
    var sp_res = _resolve_struct_type_params[H](
        s_decl, st_pspan, dm, diag, ctx, cf_ctx, span
    )
    for si in range(len(sp_res.sub_vals)):
        var tv = TypeId.INVALID
        if case .type_val(t0) = sp_res.sub_vals[si]:
            tv = t0
        elif case .singleton_val(t0) = sp_res.sub_vals[si]:
            tv = t0
        if tv.is_valid():
            var ct = dm.arenas.types.resolve_canonical(tv)
            if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(sd_ref, _) = dm.arenas.types.get(ct).kind:
                    var sd = _unwrap_import_decl(dm, diag, sd_ref, span)
                    if dm.arenas.decls.is_valid_id(
                        sd
                    ) and not dm.active_decls.contains(sd):
                        if not dm.arenas.decls.has_signature(sd):
                            try:
                                _ = dm.resolve_decl_signature(diag, sd, span)
                            except err:
                                _ = err
                        if not dm.arenas.decls.has_body(sd):
                            try:
                                _ = dm.materialize_decl_body(diag, sd, span)
                            except err:
                                _ = err
                        if dm.arenas.decls.has_signature(sd):
                            var t_bfs = List[DeclId]()
                            var t_seen = Set[DeclId]()
                            var sd_confs = (
                                dm.arenas.decls.conformance_specs_view(
                                    dm.arenas.decls.get_signature(
                                        sd
                                    ).conformances
                                )
                            )
                            for ci in range(len(sd_confs)):
                                var ctr = sd_confs[ci].trait_ref
                                if ctr.is_valid() and Int(ctr.raw) < Int(
                                    dm.arenas.traits.count()
                                ):
                                    var ctd = dm.arenas.traits.get(ctr).decl
                                    if (
                                        dm.arenas.decls.is_valid_id(ctd)
                                        and ctd not in t_seen
                                    ):
                                        t_seen.add(ctd)
                                        t_bfs.append(ctd)
                            var tbi = 0
                            while tbi < len(t_bfs) and tbi < 32:
                                var cur_td = t_bfs[tbi]
                                tbi += 1
                                if not dm.arenas.decls.has_signature(
                                    cur_td
                                ) and not dm.active_decls.contains(cur_td):
                                    try:
                                        _ = dm.resolve_decl_signature(
                                            diag, cur_td, span
                                        )
                                    except err:
                                        _ = err
                                if dm.arenas.decls.has_signature(cur_td):
                                    var p_confs = (
                                        dm.arenas.decls.conformance_specs_view(
                                            dm.arenas.decls.get_signature(
                                                cur_td
                                            ).conformances
                                        )
                                    )
                                    for pci in range(len(p_confs)):
                                        var ptr = p_confs[pci].trait_ref
                                        if ptr.is_valid() and Int(
                                            ptr.raw
                                        ) < Int(dm.arenas.traits.count()):
                                            var ptd = dm.arenas.traits.get(
                                                ptr
                                            ).decl
                                            if (
                                                dm.arenas.decls.is_valid_id(ptd)
                                                and ptd not in t_seen
                                            ):
                                                t_seen.add(ptd)
                                                t_bfs.append(ptd)
    if len(sp_res.slot_exprs) > 0:
        var repl = IndexParameterReplacer.full(ImmSpan(sp_res.slot_exprs))
        cond_prop = repl.replace_expr(
            cond_prop,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.constraints,
            diag,
            span,
        )
    var af = ctx.push_frame()
    for pi in range(min(len(sp_res.pdecls), len(sp_res.sub_vals))):
        var pd = sp_res.pdecls[pi]
        if pd.is_valid():
            ctx.bind_decl(pd, sp_res.sub_vals[pi])
            var psym = dm.arenas.decls.get_entry(pd).name_sym
            if psym != 0:
                ctx.bind_local(psym, sp_res.sub_vals[pi])
    var verdict = eval_conformance_condition_expr(
        cond_prop,
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.conformances,
        dm.arenas.constraints,
        dm.arenas.decls,
        cf_ctx.memo.inliner,
        diag,
        span,
    )
    ctx.pop_frame(af)
    return verdict


def _is_implicitly_copyable_struct_impl[
    H: ComptimeEvalDispatch
](
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    tid: TypeId,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan = FileSpan.INVALID,
) -> Optional[Bool]:
    """Returns Some(False) for types known to lack ImplicitlyCopyable/TrivialRegisterPassable.
    """
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(ct).kind:
        case (
            .mlir_index_type()
            | .mlir_int_type(_, _)
            | .none_type()
            | .never_type()
            | .dtype_type()
            | .type_type()
            | .pop_int_literal_type()
            | .pop_float_literal_type()
            | .pointer_type(_, _, _)
        ):
            return True
        case .tuple_type(tspan):
            var tv = dm.arenas.types.type_slice_view(tspan)
            var ts = List[TypeId](capacity=len(tv))
            for i in range(len(tv)):
                ts.append(tv[i])
            var saw_unk = False
            for i in range(len(ts)):
                var e_ic = _is_implicitly_copyable_struct_impl[H](
                    dm, diag, ts[i], ctx, cf_ctx, span
                )
                if case .some(is_ic) = e_ic:
                    if not is_ic:
                        return False
                else:
                    saw_unk = True
            if saw_unk:
                return None
            return True
        case .struct_type(did, raw_pspan):
            var raw_did = did
            var st_pspan = raw_pspan
            var s_decl = _unwrap_import_decl(dm, diag, raw_did, span)
            if not dm.arenas.decls.is_valid_id(s_decl):
                return None
            var e = dm.arenas.decls.get_entry(s_decl).copy()
            if dm.arenas.std_symbols.is_kind(s_decl, StdSymbolKind.tuple):
                if case .some(tup_elems) = _extract_tuple_elem_types(
                    ct, dm, diag, ctx, cf_ctx, span
                ):
                    var saw_unk = False
                    for ti in range(len(tup_elems)):
                        var e_ic = _is_implicitly_copyable_struct_impl[H](
                            dm, diag, tup_elems[ti], ctx, cf_ctx, span
                        )
                        if case .some(is_ic) = e_ic:
                            if not is_ic:
                                return False
                        else:
                            saw_unk = True
                    if saw_unk:
                        return None
                    return True
            if e.source_kind != DeclOriginSource.mojo_source and (
                e.kind != DeclKind.struct_decl
                and e.kind != DeclKind.union_decl
                and e.kind != DeclKind.enum_decl
            ):
                return None
            if e.is_erroneous:
                return None
            if not dm.arenas.decls.has_signature(
                s_decl
            ) and not dm.active_decls.contains(s_decl):
                try:
                    _ = dm.resolve_decl_signature(diag, s_decl, span)
                except err:
                    _ = err
            if not dm.arenas.decls.has_body(
                s_decl
            ) and not dm.active_decls.contains(s_decl):
                try:
                    _ = dm.materialize_decl_body(diag, s_decl, span)
                except err:
                    _ = err
            if not dm.arenas.decls.has_signature(s_decl):
                return None
            var e_after = dm.arenas.decls.get_entry(s_decl).copy()
            if e_after.is_erroneous:
                return None
            var sig = dm.arenas.decls.get_signature(s_decl).copy()
            var cspecs_v = dm.arenas.decls.conformance_specs_view(
                sig.conformances
            )
            var cspecs = List[ConformanceSpec](capacity=len(cspecs_v))
            for i in range(len(cspecs_v)):
                cspecs.append(cspecs_v[i])
            var conf_ids = dm.arenas.conformances.conformances_for_target(
                s_decl
            )
            var saw_unknown_cond = False
            # 1. Check negated ImplicitlyCopyable / Copyable first
            for i in range(len(cspecs)):
                var spec = cspecs[i]
                if spec.is_negated and _trait_ref_matches_name(
                    dm, diag, spec.trait_ref, span, is_negated=True
                ):
                    var cv = _eval_conf_cond[H](
                        spec.condition,
                        s_decl,
                        st_pspan,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                    )
                    if cv == TriBool.yes:
                        return False
                    if cv == TriBool.unknown:
                        saw_unknown_cond = True
            for i in range(len(conf_ids)):
                var rec = dm.arenas.conformances.get(conf_ids[i]).copy()
                if (
                    not rec.is_erroneous
                    and rec.spec.is_negated
                    and _trait_ref_matches_name(
                        dm, diag, rec.spec.trait_ref, span, is_negated=True
                    )
                ):
                    var cv = _eval_conf_cond[H](
                        rec.spec.condition,
                        s_decl,
                        st_pspan,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                    )
                    if cv == TriBool.yes:
                        return False
                    if cv == TriBool.unknown:
                        saw_unknown_cond = True
            # 2. Check positive ImplicitlyCopyable / TrivialRegisterPassable
            for i in range(len(cspecs)):
                var spec = cspecs[i]
                if not spec.is_negated and _trait_ref_matches_name(
                    dm, diag, spec.trait_ref, span, is_negated=False
                ):
                    var cv = _eval_conf_cond[H](
                        spec.condition,
                        s_decl,
                        st_pspan,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                    )
                    if cv == TriBool.yes:
                        return True
                    if cv == TriBool.unknown:
                        saw_unknown_cond = True
            for i in range(len(conf_ids)):
                var rec = dm.arenas.conformances.get(conf_ids[i]).copy()
                if (
                    not rec.is_erroneous
                    and not rec.spec.is_negated
                    and _trait_ref_matches_name(
                        dm, diag, rec.spec.trait_ref, span, is_negated=False
                    )
                ):
                    var cv = _eval_conf_cond[H](
                        rec.spec.condition,
                        s_decl,
                        st_pspan,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                    )
                    if cv == TriBool.yes:
                        return True
                    if cv == TriBool.unknown:
                        saw_unknown_cond = True
            # 3. AST fallback when signature conformances are empty (mojo_source only)
            if (
                e_after.source_kind == DeclOriginSource.mojo_source
                and len(cspecs) == 0
                and len(conf_ids) == 0
            ):
                if case .some(sref) = dm.decl_ast_ref.get(s_decl):
                    var sfid = sref[0]
                    var ssid = sref[1]
                    var sast_idx = dm.files.entries[Int(sfid.raw)].ast_idx
                    if case .type_decl(td_idx) = (
                        dm.files.asts[Int(sast_idx)].get_stmt(ssid).kind
                    ):
                        var td = dm.files.asts[Int(sast_idx)].get_type_decl(
                            td_idx
                        )
                        var cview = dm.files.asts[
                            Int(sast_idx)
                        ].view_conformances(td.conformances)
                        var n_cview = len(cview)
                        var cand_tsyms = List[UInt32](capacity=n_cview)
                        var has_unresolved_ast_conf = False
                        for ci in range(n_cview):
                            if (
                                not cview[ci].is_negated
                                and not cview[ci].where_cond.is_valid()
                            ):
                                var te = dm.files.asts[
                                    Int(sast_idx)
                                ].unwrap_parens(cview[ci].trait_expr)
                                if te.is_valid():
                                    var tk = (
                                        dm.files.asts[Int(sast_idx)]
                                        .get_expr(te)
                                        .kind
                                    )
                                    if case .decl_ref(tsym, _) = tk:
                                        cand_tsyms.append(tsym)
                                    elif case .attr_ref(_, tsym, _) = tk:
                                        cand_tsyms.append(tsym)
                                    else:
                                        has_unresolved_ast_conf = True
                                else:
                                    has_unresolved_ast_conf = True
                            else:
                                has_unresolved_ast_conf = True
                        if n_cview > 0:
                            for ci in range(len(cand_tsyms)):
                                var tsym_v = cand_tsyms[ci]
                                var tsk = StdSymbolKind.none
                                if dm.arenas.std_symbols.mounted:
                                    var thits = dm.arenas.scopes.lookup_lexical(
                                        e_after.scope, tsym_v
                                    )
                                    if len(thits) == 0:
                                        thits = dm.lookup_prelude_symbol(
                                            diag, tsym_v
                                        )
                                    if len(thits) > 0:
                                        var thd = _unwrap_import_decl(
                                            dm, diag, thits[0], span
                                        )
                                        tsk = (
                                            dm.arenas.std_symbols.kind_of_decl(
                                                thd
                                            )
                                        )
                                else:
                                    tsk = StdSymbols.classify_sym(
                                        tsym_v, dm.arenas.interner
                                    )[0]
                                if (
                                    tsk == StdSymbolKind.implicitly_copyable
                                    or tsk
                                    == StdSymbolKind.trivial_register_passable
                                ):
                                    return True
                                has_unresolved_ast_conf = True
                            if has_unresolved_ast_conf:
                                return None
            if saw_unknown_cond:
                return None
            if e_after.kind == DeclKind.enum_decl:
                return True
            if (
                e_after.kind == DeclKind.struct_decl
                or e_after.kind == DeclKind.union_decl
            ):
                return False
            return None
        case _:
            return None


def _eval_defines_call[
    H: ComptimeEvalDispatch
](
    fn_name: String,
    sub_args: List[ExprId],
    call_args: List[ExprId],
    ast_idx: UInt32,
    file_id: FileId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[EvalResult]:
    if (
        fn_name != "is_defined"
        and fn_name != "get_defined_string"
        and fn_name != "get_defined_int"
        and fn_name != "get_defined_bool"
        and fn_name != "get_defined_dtype"
    ):
        return None
    if len(sub_args) == 0:
        return None
    var key_opt = _extract_ast_string(
        dm.files.asts[Int(ast_idx)], sub_args[0], dm.arenas.interner
    )
    if not key_opt:
        var kr = H.eval_comptime_ast_expr(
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
        if kr.kind == EvalOutcomeKind.error_poisoned:
            return kr^
        if case .string_val(ksym) = kr.value:
            key_opt = String(dm.arenas.interner.resolve_ref(ksym))
    if not key_opt:
        return EvalResult.ok(
            PValue.symbolic_param_expr(dm.arenas.param_exprs.make_bool(False))
        )
    var key = key_opt.value()
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())

    if fn_name == "is_defined":
        return EvalResult.ok(
            PValue.bool_val(cf_ctx.config.defines.is_defined(key))
        )

    if fn_name == "get_defined_string":
        var def_str: Optional[String] = None
        var has_sym_def_s = False
        var sym_def_s = PValue.none_val()
        if len(sub_args) >= 2:
            var dr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                sub_args[1],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if dr.kind == EvalOutcomeKind.error_poisoned:
                return dr^
            if case .string_val(dsym) = dr.value:
                def_str = String(dm.arenas.interner.resolve_ref(dsym))
            else:
                has_sym_def_s = True
                sym_def_s = dr.value
        if has_sym_def_s and not cf_ctx.config.defines.is_defined(key):
            return EvalResult.ok(sym_def_s)
        return eval_defined_string(
            cf_ctx.config.defines,
            key,
            def_str,
            ctx,
            diag,
            span,
            dm.arenas.interner,
        )

    if fn_name == "get_defined_int":
        var def_int: Optional[Int64] = None
        var has_sym_def_i = False
        var sym_def_i = PValue.none_val()
        if len(sub_args) >= 2:
            var dr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                sub_args[1],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if dr.kind == EvalOutcomeKind.error_poisoned:
                return dr^
            if case .int_val(dv, _) = dr.value:
                def_int = dv
            else:
                has_sym_def_i = True
                sym_def_i = dr.value
        if has_sym_def_i and not cf_ctx.config.defines.is_defined(key):
            return EvalResult.ok(sym_def_i)
        return eval_defined_int(
            cf_ctx.config.defines, key, def_int, ctx, diag, span, int_tid
        )

    if fn_name == "get_defined_bool":
        var def_bool: Optional[Bool] = None
        var has_sym_def_b = False
        var sym_def_b = PValue.none_val()
        if len(sub_args) >= 2:
            var dr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                sub_args[1],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if dr.kind == EvalOutcomeKind.error_poisoned:
                return dr^
            if case .bool_val(db) = dr.value:
                def_bool = db
            else:
                has_sym_def_b = True
                sym_def_b = dr.value
        if has_sym_def_b and not cf_ctx.config.defines.is_defined(key):
            return EvalResult.ok(sym_def_b)
        return eval_defined_bool(
            cf_ctx.config.defines, key, def_bool, ctx, diag, span
        )

    if fn_name == "get_defined_dtype":
        var def_dt: Optional[UInt16] = None
        var has_sym_def_d = False
        var sym_def_d = PValue.none_val()
        if len(sub_args) >= 2:
            var dr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                sub_args[1],
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if dr.kind == EvalOutcomeKind.error_poisoned:
                return dr^
            if case .dtype_val(dd) = dr.value:
                def_dt = dd
            else:
                has_sym_def_d = True
                sym_def_d = dr.value
        if has_sym_def_d and not cf_ctx.config.defines.is_defined(key):
            return EvalResult.ok(sym_def_d)
        return eval_defined_dtype(
            cf_ctx.config.defines, key, def_dt, ctx, diag, span
        )
    _ = call_args
    return None


def _eval_reflect_ast_call[
    H: ComptimeEvalDispatch
](
    method_name: String,
    target_ast_expr: ExprId,
    method_sub_args: List[ExprId],
    method_call_args: List[ExprId],
    ast_idx: UInt32,
    file_id: FileId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[EvalResult]:
    var t_res: Optional[TypeId] = None
    var ev_first = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        target_ast_expr,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=True,
    )
    if ev_first.kind == EvalOutcomeKind.error_poisoned:
        return ev_first^
    if case .type_val(tv) = ev_first.value:
        t_res = tv
    elif case .singleton_val(sv) = ev_first.value:
        t_res = sv
    if not t_res or not _type_id_is_concrete(t_res.value(), dm):
        var err_diag: Optional[DiagId]
        try:
            var r = dm._resolve_expr_for_cycles_and_type(
                diag, file_id, ast_idx, target_ast_expr, scope, span
            )
            if r[0] and (not t_res or _type_id_is_concrete(r[0].value(), dm)):
                t_res = r[0]
            err_diag = r[1]
        except err:
            err_diag = ctx._emit_diag(
                diag,
                "decl-materialization-error",
                span,
                String(err),
            )
        if err_diag:
            return EvalResult.failed(err_diag.value())
    if not t_res:
        return None
    var tgt_pe = dm.arenas.param_exprs.make_type(t_res.value())
    var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var str_tid = dm.arenas.types.string_type()
    var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))

    if method_name == "is_struct":
        return eval_reflect_query(
            ReflectOpKind.is_struct_type,
            tgt_pe,
            0,
            bool_tid,
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    if method_name == "base_name" or method_name == "base_type_name":
        return eval_reflect_query(
            ReflectOpKind.base_type_name,
            tgt_pe,
            0,
            str_tid,
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    if method_name == "name" or method_name == "type_name":
        return eval_reflect_query(
            ReflectOpKind.type_name,
            tgt_pe,
            0,
            str_tid,
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    if method_name == "field_count":
        var ft = eval_reflect_query(
            ReflectOpKind.struct_field_types,
            tgt_pe,
            0,
            dm.arenas.types.type_type(),
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
        if ft.kind == EvalOutcomeKind.error_poisoned:
            return ft^
        if case .param_list_val(_, elems) = ft.value:
            return EvalResult.ok(PValue.int_val(Int64(elems.count), idx_tid))
        if case .symbolic_param_expr(_) = ft.value:
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_list_size(
                            _pvalue_to_param_expr(
                                dm.arenas.param_exprs, ft.value
                            )
                        )
                    )
                )
            )
    if method_name == "field_types":
        return eval_reflect_query(
            ReflectOpKind.struct_field_types,
            tgt_pe,
            0,
            dm.arenas.types.type_type(),
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    if method_name == "field_names":
        return eval_reflect_query(
            ReflectOpKind.struct_field_names,
            tgt_pe,
            0,
            str_tid,
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    if method_name == "is_c_abi":
        return eval_reflect_query(
            ReflectOpKind.fn_is_c_abi,
            tgt_pe,
            0,
            bool_tid,
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    if method_name == "is_raising":
        return eval_reflect_query(
            ReflectOpKind.fn_is_raising,
            tgt_pe,
            0,
            bool_tid,
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    if method_name == "param_count":
        return eval_reflect_query(
            ReflectOpKind.fn_param_count,
            tgt_pe,
            0,
            idx_tid,
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    if method_name == "param_names":
        return eval_reflect_query(
            ReflectOpKind.fn_param_names,
            tgt_pe,
            0,
            str_tid,
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    if method_name == "num_annotations":
        return eval_reflect_query(
            ReflectOpKind.num_annotations,
            tgt_pe,
            0xFFFF_FFFF,
            idx_tid,
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    if method_name == "source_name":
        return eval_reflect_query(
            ReflectOpKind.source_name,
            tgt_pe,
            0,
            str_tid,
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    if method_name == "linkage_name":
        return eval_reflect_query(
            ReflectOpKind.linkage_name,
            tgt_pe,
            0,
            str_tid,
            ctx,
            dm,
            diag,
            cf_ctx.memo.inliner,
            cf_ctx.config.target,
            span,
        )
    _ = method_sub_args
    _ = method_call_args
    return None


def _coerce_comptime_decl_init_pvalue[
    H: ComptimeEvalDispatch
](
    val: PValue,
    type_ann: ExprId,
    file_id: FileId,
    ast_idx: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> PValue:
    if not type_ann.is_valid():
        return val
    var dtok = ctx.begin_speculative_diags()
    var tr = H.eval_comptime_ast_expr(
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
    ctx.discard_speculative_diags(dtok, diag)
    ctx.end_speculative_diags(dtok, diag, commit=False)
    if tr.kind == EvalOutcomeKind.error_poisoned:
        return val
    var ann_tid = TypeId.INVALID
    if case .type_val(tv) = tr.value:
        ann_tid = tv
    elif case .singleton_val(tv) = tr.value:
        ann_tid = tv
    if not ann_tid.is_valid():
        return val
    var ct = dm.arenas.types.resolve_canonical(ann_tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return val
    if case .param_list_val(_, espan) = val:
        if case .struct_type(sd_raw, _) = dm.arenas.types.get(ct).kind:
            var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
            if dm.arenas.decls.is_valid_id(sd):
                if dm.arenas.std_symbols.is_kind(sd, StdSymbolKind.list):
                    var elems = dm.arenas.param_exprs._snapshot_args(espan)
                    var items = List[PValue](capacity=len(elems))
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
                            items.append(eev.value)
                        else:
                            items.append(PValue.symbolic_param_expr(elems[ei]))
                    var elem_t = _extract_container_elem_type(
                        ct, dm, diag, ctx, cf_ctx, span
                    ).or_else(dm.arenas.types.type_type())
                    var lidx = UInt32(len(cf_ctx.exec.ct_lists))
                    cf_ctx.exec.ct_lists.append(items^)
                    cf_ctx.exec.ct_list_elem_types.append(elem_t)
                    cf_ctx.exec.ct_list_kind_names.append(
                        StdSymbols.canonical_name(StdSymbolKind.list)
                    )
                    return PValue.mem_ref_val(_CT_LIST_BLOB_TAG | lidx, ann_tid)
                return PValue.param_list_val(ann_tid, espan)
    elif case .mem_ref_val(raw_id, _) = val:
        if (raw_id & _CT_LIST_BLOB_TAG) != 0:
            if case .struct_type(sd_raw, _) = dm.arenas.types.get(ct).kind:
                var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
                var sk_m = dm.arenas.std_symbols.kind_of_decl(sd)
                var lidx_m = Int(raw_id & ~_CT_LIST_BLOB_TAG)
                if (
                    sk_m != StdSymbolKind.list
                    and sk_m != StdSymbolKind.dict
                    and sk_m != StdSymbolKind.set
                    and lidx_m >= 0
                    and lidx_m < len(cf_ctx.exec.ct_lists)
                    and len(cf_ctx.exec.ct_lists[lidx_m]) == 0
                ):
                    return PValue.struct_val(ann_tid, SliceSpan.EMPTY)
                return PValue.mem_ref_val(raw_id, ann_tid)
    elif case .none_val() = val:
        if case .struct_type(sd_raw, _) = dm.arenas.types.get(ct).kind:
            var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
            var sk_n = dm.arenas.std_symbols.kind_of_decl(sd)
            if (
                sk_n == StdSymbolKind.list
                or sk_n == StdSymbolKind.dict
                or sk_n == StdSymbolKind.set
            ):
                var lidx = UInt32(len(cf_ctx.exec.ct_lists))
                cf_ctx.exec.ct_lists.append(List[PValue]())
                cf_ctx.exec.ct_list_elem_types.append(
                    dm.arenas.types.type_type()
                )
                cf_ctx.exec.ct_list_kind_names.append(
                    StdSymbols.canonical_name(sk_n)
                )
                return PValue.mem_ref_val(_CT_LIST_BLOB_TAG | lidx, ann_tid)
            return PValue.struct_val(ann_tid, SliceSpan.EMPTY)
    return val


def _materialize_type_and_params_for_where(
    tv: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    call_site: FileSpan,
    depth: Int = 0,
) -> Optional[DiagId]:
    if depth > 4 or not tv.is_valid():
        return None
    var ct = dm.arenas.types.resolve_canonical(tv)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    if case .struct_type(sd_ref, pspan) = dm.arenas.types.get(ct).kind:
        var st_pspan = pspan
        var sd_ref_c = sd_ref
        var sd = _unwrap_import_decl(dm, diag, sd_ref_c, call_site)
        if dm.arenas.decls.is_valid_id(sd):
            if not dm.arenas.decls.has_signature(sd):
                try:
                    _ = dm.resolve_decl_signature(diag, sd, call_site)
                except err:
                    return ctx._emit_diag(
                        diag,
                        "decl-materialization-error",
                        call_site,
                        String(err),
                    )
            if not dm.arenas.decls.has_body(sd):
                try:
                    _ = dm.materialize_decl_body(diag, sd, call_site)
                except err:
                    return ctx._emit_diag(
                        diag,
                        "decl-materialization-error",
                        call_site,
                        String(err),
                    )
        var pv_view = dm.arenas.types.param_slice_view(st_pspan)
        var pv_copy = List[ParamExprId](capacity=len(pv_view))
        for pi in range(len(pv_view)):
            pv_copy.append(pv_view[pi])
        for pi in range(len(pv_copy)):
            var pe = pv_copy[pi]
            if pe.is_valid() and Int(pe.raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(pv) = dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                    if case .type_val(pt) = pv:
                        if case .some(
                            d
                        ) = _materialize_type_and_params_for_where(
                            pt, dm, diag, ctx, call_site, depth + 1
                        ):
                            return d
                    elif case .singleton_val(pt) = pv:
                        if case .some(
                            d
                        ) = _materialize_type_and_params_for_where(
                            pt, dm, diag, ctx, call_site, depth + 1
                        ):
                            return d
    elif case .tuple_type(tspan) = dm.arenas.types.get(ct).kind:
        var tv_view = dm.arenas.types.type_slice_view(tspan)
        var tv_copy = List[TypeId](capacity=len(tv_view))
        for ti in range(len(tv_view)):
            tv_copy.append(tv_view[ti])
        for ti in range(len(tv_copy)):
            if case .some(d) = _materialize_type_and_params_for_where(
                tv_copy[ti], dm, diag, ctx, call_site, depth + 1
            ):
                return d
    return None


def _discharge_fn_where_constraints_checked[
    H: ComptimeEvalDispatch
](
    fn_decl: DeclId,
    fsig: DeclSignature,
    p_span: SliceSpan,
    sub_vals: List[PValue],
    all_concrete: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_site: FileSpan,
    slot_filled: List[Bool] = List[Bool](),
    enclosing_struct_vals: List[PValue] = List[PValue](),
) -> Tuple[Optional[DiagId], Bool]:
    """Discharges function `where` constraints and returns `(err_diag, all_proved_true)`.
    """
    if fsig.where_constraints.is_empty():
        return (None, True)
    for si in range(len(sub_vals)):
        var tv = TypeId.INVALID
        if case .type_val(t0) = sub_vals[si]:
            tv = t0
        elif case .singleton_val(t0) = sub_vals[si]:
            tv = t0
        if tv.is_valid():
            if case .some(d) = _materialize_type_and_params_for_where(
                tv, dm, diag, ctx, call_site
            ):
                return (d, False)
    for si in range(len(enclosing_struct_vals)):
        var tv = TypeId.INVALID
        if case .type_val(t0) = enclosing_struct_vals[si]:
            tv = t0
        elif case .singleton_val(t0) = enclosing_struct_vals[si]:
            tv = t0
        if tv.is_valid():
            if case .some(d) = _materialize_type_and_params_for_where(
                tv, dm, diag, ctx, call_site
            ):
                return (d, False)
    var n_pdecls_w = Int(fsig.param_decls.count)
    var n_p_specs_w = Int(p_span.count)
    var slot_bindings = List[ParamExprId](capacity=n_pdecls_w)
    var eff_has_generic = False
    for pi in range(n_pdecls_w):
        var is_filled = (pi >= len(slot_filled)) or slot_filled[pi]
        var pspec_has_def = False
        var pspec_def_expr = ParamExprId.INVALID
        if pi < n_p_specs_w:
            var pspec_i = dm.arenas.types.fn_param_slice_view(p_span)[pi]
            pspec_has_def = pspec_i.has_default
            pspec_def_expr = pspec_i.default_expr
        if pi < len(sub_vals) and is_filled:
            if _pvalue_has_generic_param(sub_vals[pi], dm):
                eff_has_generic = True
            slot_bindings.append(
                _pvalue_to_param_expr(dm.arenas.param_exprs, sub_vals[pi])
            )
        elif pspec_has_def and is_filled:
            var def_pe_w = normalize_mojo_source_default_string_pe_impl[H](
                dm, diag, fn_decl, pspec_def_expr
            )
            if _param_expr_has_generic_param(def_pe_w, dm):
                eff_has_generic = True
            slot_bindings.append(def_pe_w)
        else:
            var pd_i = dm.arenas.decls.decl_ids_view(fsig.param_decls)[pi]
            var sym_pt = dm.arenas.decls.get_signature(
                pd_i
            ).type_id if dm.arenas.decls.has_signature(
                pd_i
            ) else dm.arenas.types.type_type()
            slot_bindings.append(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(pd_i, sym_pt)
                )
            )
            eff_has_generic = True

    var struct_slot_bindings = List[ParamExprId](
        capacity=len(enclosing_struct_vals)
    )
    for si in range(len(enclosing_struct_vals)):
        if _pvalue_has_generic_param(enclosing_struct_vals[si], dm):
            eff_has_generic = True
        struct_slot_bindings.append(
            _pvalue_to_param_expr(
                dm.arenas.param_exprs, enclosing_struct_vals[si]
            )
        )

    var w_view = dm.arenas.decls.constraints_view(fsig.where_constraints)
    var w_cids = List[ConstraintId](capacity=len(w_view))
    for wi in range(len(w_view)):
        w_cids.append(w_view[wi])

    var repl = IndexParameterReplacer.full(ImmSpan(slot_bindings))
    var struct_repl = IndexParameterReplacer.full(ImmSpan(struct_slot_bindings))
    var w_dmap = Dict[DeclId, ParamExprId]()
    var pdecls_post = dm.arenas.decls.decl_ids_view(fsig.param_decls)
    for dpi in range(min(len(pdecls_post), len(slot_bindings))):
        if pdecls_post[dpi].is_valid() and slot_bindings[dpi].is_valid():
            w_dmap[pdecls_post[dpi]] = slot_bindings[dpi]
    if len(struct_slot_bindings) > 0 and dm.arenas.decls.is_valid_id(fn_decl):
        var fpar = dm.arenas.decls.get_entry(fn_decl).parent_decl
        if dm.arenas.decls.is_valid_id(fpar) and dm.arenas.decls.has_signature(
            fpar
        ):
            var spv_w = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(fpar).param_decls
            )
            for spi in range(min(len(spv_w), len(struct_slot_bindings))):
                if (
                    spv_w[spi].is_valid()
                    and struct_slot_bindings[spi].is_valid()
                ):
                    w_dmap[spv_w[spi]] = struct_slot_bindings[spi]
            var self_tid_w = dm.arenas.types.intern(
                TypeKind.struct_type(
                    fpar,
                    dm.arenas.types.intern_param_slice(
                        ImmSpan(struct_slot_bindings)
                    ),
                )
            )
            var self_tpe_w = dm.arenas.param_exprs.make_type(self_tid_w)
            var ch_list_w = List[DeclId]()
            if dm.arenas.decls.has_body(fpar):
                var ch_vw = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_body(fpar).child_decls
                )
                for chi in range(len(ch_vw)):
                    ch_list_w.append(ch_vw[chi])
            else:
                var ms_w = dm.arenas.decls.get_signature(fpar).members_scope
                if ms_w.is_valid() and Int(ms_w.raw) < len(
                    dm.arenas.scopes._scopes
                ):
                    for bucket in dm.arenas.scopes._scopes[
                        Int(ms_w.raw)
                    ].bindings.values():
                        for bi in range(len(bucket)):
                            ch_list_w.append(bucket[bi])
            for chi in range(len(ch_list_w)):
                var md_w = ch_list_w[chi]
                if not dm.arenas.decls.is_valid_id(md_w) or md_w in w_dmap:
                    continue
                var me_w = dm.arenas.decls.get_entry(md_w).copy()
                if (
                    me_w.kind == DeclKind.alias_decl
                    and me_w.source_kind == DeclOriginSource.mojo_source
                    and me_w.name_sym != 0
                    and dm.arenas.decls.get_param_specs(md_w).is_empty()
                ):
                    var mtid_w = dm.arenas.decls.get_signature(
                        md_w
                    ).type_id if (
                        dm.arenas.decls.has_signature(md_w)
                        and dm.arenas.decls.get_signature(
                            md_w
                        ).type_id.is_valid()
                    ) else dm.arenas.types.type_type()
                    w_dmap[md_w] = dm.arenas.param_exprs.intern(
                        ParamExprNode.struct_extract_named(
                            self_tpe_w, me_w.name_sym, mtid_w
                        )
                    )
    var subst_cids = List[ConstraintId](capacity=len(w_cids))
    for wi in range(len(w_cids)):
        var cid = w_cids[wi]
        if dm.arenas.constraints.is_valid_id(cid):
            var cnode = dm.arenas.constraints.get(cid)
            var sp = repl.replace_expr(
                cnode.proposition,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.constraints,
                diag,
                call_site,
            ) if (
                len(slot_bindings) > 0 or len(struct_slot_bindings) > 0
            ) else cnode.proposition
            if len(struct_slot_bindings) > 0:
                sp = struct_repl.replace_expr(
                    sp,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.constraints,
                    diag,
                    call_site,
                )
            if len(w_dmap) > 0:
                sp = _subst_decl_refs_in_pe_eval(sp, w_dmap, dm)
            sp = resolve_mojo_source_alias_refs_in_pe_impl[H](dm, diag, sp)
            subst_cids.append(
                dm.arenas.constraints.intern(
                    sp, cnode.else_message_sym, cnode.loc
                )
            )

    var is_mojo_src_fn = (
        dm.arenas.decls.is_valid_id(fn_decl)
        and dm.arenas.decls.get_entry(fn_decl).source_kind
        == DeclOriginSource.mojo_source
    )
    var w_fn_tok = SpecToken(0)
    if is_mojo_src_fn:
        w_fn_tok = ctx.begin_speculative_diags()
    var out = discharge_constraint_list(
        ImmSpan(subst_cids),
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        dm.arenas.conformances,
        dm.arenas.decls,
        cf_ctx.memo.inliner,
        dm.arenas.interner,
        diag,
        call_site,
        allow_deferral=(
            eff_has_generic or cf_ctx.exec.in_uninstantiated_generic
        ),
    )
    if is_mojo_src_fn:
        if (
            diag.has_record(out.emitted_diag)
            and diag.get_record(out.emitted_diag).code == "where-inconclusive"
        ):
            var w_ast_f = ctx.push_frame()
            if len(struct_slot_bindings) > 0 and dm.arenas.decls.is_valid_id(
                fn_decl
            ):
                var fpar_a = dm.arenas.decls.get_entry(fn_decl).parent_decl
                if dm.arenas.decls.is_valid_id(fpar_a):
                    var self_st_a = dm.arenas.types.intern(
                        TypeKind.struct_type(
                            fpar_a,
                            dm.arenas.types.intern_param_slice(
                                ImmSpan(struct_slot_bindings)
                            ),
                        )
                    )
                    ctx.bind_local(
                        StringInterner.SYM_SELF_TYPE,
                        PValue.type_val(self_st_a),
                    )
            var ast_w_opt = _eval_mojo_source_decl_ast_where[H](
                fn_decl, fsig, dm, diag, ctx, cf_ctx, call_site
            )
            ctx.pop_frame(w_ast_f)
            if case .some(ast_w) = ast_w_opt:
                if ast_w == TriBool.yes:
                    ctx.discard_speculative_diags(w_fn_tok, diag)
                    ctx.end_speculative_diags(w_fn_tok, diag, commit=False)
                    out.emitted_diag = DiagId.INVALID
                    out.verdict = TriBool.yes
                elif ast_w == TriBool.no:
                    ctx.discard_speculative_diags(w_fn_tok, diag)
                    ctx.end_speculative_diags(w_fn_tok, diag, commit=False)
                    var wv_d = ctx._emit_diag(
                        diag,
                        "where-violated",
                        call_site,
                        "violated constraint(s)",
                    )
                    return (wv_d, False)
                else:
                    ctx.end_speculative_diags(w_fn_tok, diag, commit=True)
            else:
                ctx.end_speculative_diags(w_fn_tok, diag, commit=True)
        else:
            ctx.end_speculative_diags(w_fn_tok, diag, commit=True)
    if out.emitted_diag.is_valid():
        return (out.emitted_diag, False)
    var all_proved = (
        out.verdict == TriBool.yes and len(out.deferred_constraints) == 0
    )
    for sci in range(len(subst_cids)):
        var scnode = dm.arenas.constraints.get(subst_cids[sci])
        ctx.assumptions.push_cond_assumptions(
            scnode.proposition,
            dm.arenas.param_exprs,
            dm.arenas.traits,
            invert=False,
        )
    return (None, all_proved)


def _eval_mojo_source_decl_ast_where[
    H: ComptimeEvalDispatch
](
    decl_id: DeclId,
    dsig: DeclSignature,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_site: FileSpan,
) -> Optional[TriBool]:
    """Evaluates AST `where` clauses on a `mojo_source` fn or struct when
    symbolic IR constraint discharge returns `where-inconclusive`."""
    _ = call_site
    if not dm.arenas.decls.is_valid_id(decl_id):
        return None
    var ref_opt = dm.decl_ast_ref.find(decl_id)
    if not ref_opt:
        return None
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return None
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return None
    var w_conds = List[ExprId]()
    match dm.files.asts[Int(ast_idx)].get_stmt(sid).kind:
        case .def_decl(dd_i):
            var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_i)
            var wv = dm.files.asts[Int(ast_idx)].view_constraints(
                dd.sig.where_clauses
            )
            for wi in range(len(wv)):
                w_conds.append(wv[wi].condition)
        case .type_decl(td_i):
            var td = dm.files.asts[Int(ast_idx)].get_type_decl(td_i)
            var wv = dm.files.asts[Int(ast_idx)].view_constraints(
                td.where_clauses
            )
            for wi in range(len(wv)):
                w_conds.append(wv[wi].condition)
        case _:
            return None
    if len(w_conds) == 0:
        return None
    var de_sc = dm.arenas.decls.get_entry(decl_id).scope
    var w_scope = dsig.members_scope if dsig.members_scope.is_valid() else de_sc
    var all_yes = True
    for wi in range(len(w_conds)):
        if not ast_where_eligible_for_comptime_fallback(
            ast_idx, w_conds[wi], w_scope, dm, diag
        ):
            all_yes = False
            continue
        var sp_tok = ctx.begin_speculative_diags()
        var ev_w = H.eval_comptime_ast_expr(
            fid,
            ast_idx,
            w_conds[wi],
            w_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=True,
        )
        ctx.discard_speculative_diags(sp_tok, diag)
        ctx.end_speculative_diags(sp_tok, diag, commit=False)
        if ev_w.kind == EvalOutcomeKind.error_poisoned:
            all_yes = False
            continue
        var b_opt: Optional[Bool] = None
        if case .bool_val(bv) = ev_w.value:
            b_opt = bv
        elif case .struct_val(sv_tid, bfsp) = ev_w.value:
            if is_std_bool_struct_type_wg(dm, sv_tid):
                var bf = dm.arenas.param_exprs._snapshot_args(bfsp)
                if (
                    len(bf) == 1
                    and bf[0].is_valid()
                    and Int(bf[0].raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    if case .value(
                        .bool_val(bv2)
                    ) = dm.arenas.param_exprs.nodes[Int(bf[0].raw)]:
                        b_opt = bv2
        if not b_opt:
            all_yes = False
        elif not b_opt.value():
            return TriBool.no
    if all_yes:
        return TriBool.yes
    return None


def _discharge_fn_where_constraints[
    H: ComptimeEvalDispatch
](
    fn_decl: DeclId,
    fsig: DeclSignature,
    p_span: SliceSpan,
    sub_vals: List[PValue],
    all_concrete: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_site: FileSpan,
    slot_filled: List[Bool] = List[Bool](),
    enclosing_struct_vals: List[PValue] = List[PValue](),
) -> Optional[DiagId]:
    return _discharge_fn_where_constraints_checked[H](
        fn_decl,
        fsig,
        p_span,
        sub_vals,
        all_concrete,
        dm,
        diag,
        ctx,
        cf_ctx,
        call_site,
        slot_filled=slot_filled,
        enclosing_struct_vals=enclosing_struct_vals,
    )[0]


def _is_implicit_lifecycle_trait_ref(
    tr: TraitRefId, dm: DeclMaterializer
) -> Bool:
    if not tr.is_valid() or Int(tr.raw) >= Int(dm.arenas.traits.count()):
        return False
    var td = dm.arenas.traits.get(tr).decl
    var tb = dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
        td, dm.arenas.decls, dm.arenas.interner
    )
    return (
        tb & (StdSymbols.TRAIT_BIT_ANY_TYPE | StdSymbols.TRAIT_BIT_DEINITABLE)
    ) != 0


def _ct_is_fn_type(tid: TypeId, dm: DeclMaterializer) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .fn_type(_, _, _, _) = dm.arenas.types.get(tid).kind:
        return True
    return False


def _ct_pe_is_ellipsis(pe: ParamExprId, dm: DeclMaterializer) -> Bool:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        return True
    return False


def _ct_unwrap_bool_scalar(pv: PValue, dm: DeclMaterializer) -> Optional[Bool]:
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


def _ct_unwrap_origin_scalar(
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


def _ct_types_match_concrete(
    a_in: TypeId,
    b_in: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Bool:
    """Iterative O(|V|) DAG-memoized concrete structural type compatibility check.
    """
    var t_work: List[Tuple[TypeId, TypeId]] = [(a_in, b_in)]
    var pe_work = List[Tuple[ParamExprId, ParamExprId]]()
    var seen_t = Set[UInt64]()
    var seen_pe = Set[UInt64]()
    while len(t_work) > 0 or len(pe_work) > 0:
        if len(t_work) > 0:
            var pair = t_work.pop()
            var a = dm.arenas.types.resolve_canonical(pair[0])
            var b = dm.arenas.types.resolve_canonical(pair[1])
            if not a.is_valid() or not b.is_valid():
                continue
            if a == b:
                continue
            if Int(a.raw) >= Int(dm.arenas.types.count()) or Int(b.raw) >= Int(
                dm.arenas.types.count()
            ):
                continue
            var vk = (UInt64(a.raw) << 32) | UInt64(b.raw)
            if vk in seen_t:
                continue
            seen_t.add(vk)
            var ak = dm.arenas.types.get(a).kind
            var bk = dm.arenas.types.get(b).kind
            match (ak, bk):
                case (.struct_type(asd_r, apsp), .struct_type(bsd_r, bpsp)):
                    var asd = _unwrap_import_decl(
                        dm, diag, asd_r, FileSpan.INVALID
                    )
                    var bsd = _unwrap_import_decl(
                        dm, diag, bsd_r, FileSpan.INVALID
                    )
                    if asd != bsd:
                        return False
                    var av = dm.arenas.types.param_slice_view(apsp)
                    var bv = dm.arenas.types.param_slice_view(bpsp)
                    var raw_a = List[ParamExprId](capacity=len(av))
                    for k in range(len(av)):
                        raw_a.append(av[k])
                    var raw_b = List[ParamExprId](capacity=len(bv))
                    for k in range(len(bv)):
                        raw_b.append(bv[k])
                    var spl = split_variadic_struct_pes_for_decl(
                        dm,
                        asd,
                        raw_a,
                        raw_b,
                        keep_fixed_if_symbolic_tail=True,
                    )
                    if spl[0]:
                        if spl[3]:
                            return False
                        for k in range(len(spl[1])):
                            var ak_s = spl[1][k]
                            var bk_s = spl[2][k]
                            if ak_s != bk_s:
                                pe_work.append((ak_s, bk_s))
                    elif len(raw_a) == len(raw_b):
                        for k in range(len(raw_a)):
                            if raw_a[k] != raw_b[k]:
                                pe_work.append((raw_a[k], raw_b[k]))
                case (.tuple_type(atsp), .struct_type(bsd_r, bpsp)):
                    var bsd = _unwrap_import_decl(
                        dm, diag, bsd_r, FileSpan.INVALID
                    )
                    if not dm.arenas.std_symbols.is_kind(
                        bsd, StdSymbolKind.tuple
                    ):
                        return False
                    var av = dm.arenas.types.type_slice_view(atsp)
                    var bv = dm.arenas.types.param_slice_view(bpsp)
                    var raw_b = List[ParamExprId](capacity=len(bv))
                    for k in range(len(bv)):
                        raw_b.append(bv[k])
                    if (
                        len(raw_b) == 2
                        and pe_is_variadic_pack_node(dm, raw_b[0])
                        and pe_is_variadic_pack_node(dm, raw_b[1])
                    ):
                        raw_b = [raw_b[1]]
                    var fl_b = flatten_variadic_struct_pes(dm, raw_b)
                    if not fl_b[1]:
                        if len(av) != len(fl_b[0]):
                            return False
                        for k in range(len(av)):
                            pe_work.append(
                                (
                                    dm.arenas.param_exprs.make_type(av[k]),
                                    fl_b[0][k],
                                )
                            )
                case (.struct_type(asd_r, apsp), .tuple_type(btsp)):
                    var asd = _unwrap_import_decl(
                        dm, diag, asd_r, FileSpan.INVALID
                    )
                    if not dm.arenas.std_symbols.is_kind(
                        asd, StdSymbolKind.tuple
                    ):
                        return False
                    var av = dm.arenas.types.param_slice_view(apsp)
                    var raw_a = List[ParamExprId](capacity=len(av))
                    for k in range(len(av)):
                        raw_a.append(av[k])
                    if (
                        len(raw_a) == 2
                        and pe_is_variadic_pack_node(dm, raw_a[0])
                        and pe_is_variadic_pack_node(dm, raw_a[1])
                    ):
                        raw_a = [raw_a[1]]
                    var fl_a = flatten_variadic_struct_pes(dm, raw_a)
                    var bv = dm.arenas.types.type_slice_view(btsp)
                    if not fl_a[1]:
                        if len(fl_a[0]) != len(bv):
                            return False
                        for k in range(len(bv)):
                            pe_work.append(
                                (
                                    fl_a[0][k],
                                    dm.arenas.param_exprs.make_type(bv[k]),
                                )
                            )
                case (.tuple_type(atsp), .tuple_type(btsp)):
                    var av = dm.arenas.types.type_slice_view(atsp)
                    var bv = dm.arenas.types.type_slice_view(btsp)
                    if len(av) != len(bv):
                        return False
                    for k in range(len(av)):
                        t_work.append((av[k], bv[k]))
                case (.meta_type(ai), .meta_type(bi)) | (
                    .param_list_type(ai),
                    .param_list_type(bi),
                ):
                    t_work.append((ai, bi))
                case (
                    .pointer_type(ai, aa, an),
                    .pointer_type(bi, ba, bn),
                ):
                    if aa != ba or an != bn:
                        return False
                    t_work.append((ai, bi))
                case (.ref_type(ai, _, aa), .ref_type(bi, _, ba)):
                    if aa != ba:
                        return False
                    t_work.append((ai, bi))
                case (.simd_type(adt, asz), .simd_type(bdt, bsz)):
                    pe_work.append((adt, bdt))
                    pe_work.append((asz, bsz))
                case (
                    .fn_type(ap, aa, ar, am_idx),
                    .fn_type(bp, ba, br, bm_idx),
                ):
                    if ap.is_empty() and bp.is_empty():
                        if dm.arenas.types.has_fn_metadata(
                            am_idx
                        ) and dm.arenas.types.has_fn_metadata(bm_idx):
                            var am = dm.arenas.types.fn_metadata(am_idx)
                            var bm = dm.arenas.types.fn_metadata(bm_idx)
                            if (
                                am.is_thin != bm.is_thin
                                or am.is_c_abi != bm.is_c_abi
                                or am.is_async != bm.is_async
                            ):
                                return False
                            var a_r = am.is_raising and not (
                                _ct_is_never_type_sa(am.error_type, dm)
                            )
                            var b_r = bm.is_raising and not (
                                _ct_is_never_type_sa(bm.error_type, dm)
                            )
                            if a_r != b_r:
                                return False
                            if a_r and b_r:
                                var a_err = _ct_normalize_default_error_type_sa(
                                    am.error_type, dm, diag
                                )
                                var b_err = _ct_normalize_default_error_type_sa(
                                    bm.error_type, dm, diag
                                )
                                t_work.append((a_err, b_err))
                        var av = dm.arenas.types.fn_param_slice_view(aa)
                        var bv = dm.arenas.types.fn_param_slice_view(ba)
                        var a_eff = List[FnParamSpec](capacity=len(av))
                        var b_eff = List[FnParamSpec](capacity=len(bv))
                        var any_var = False
                        for fi in range(len(av)):
                            if (
                                av[fi].name_sym
                                == StringInterner.SYM_ERROR_FIELD
                                or av[fi].name_sym
                                == StringInterner.SYM_RESULT_FIELD
                            ):
                                continue
                            if (
                                av[fi].passing == PassingKind.variadic_vals
                                or av[fi].passing == PassingKind.variadic_types
                            ):
                                any_var = True
                                break
                            a_eff.append(av[fi])
                        if not any_var:
                            for fi in range(len(bv)):
                                if (
                                    bv[fi].name_sym
                                    == StringInterner.SYM_ERROR_FIELD
                                    or bv[fi].name_sym
                                    == StringInterner.SYM_RESULT_FIELD
                                ):
                                    continue
                                if (
                                    bv[fi].passing == PassingKind.variadic_vals
                                    or bv[fi].passing
                                    == PassingKind.variadic_types
                                ):
                                    any_var = True
                                    break
                                b_eff.append(bv[fi])
                        if not any_var:
                            if len(a_eff) != len(b_eff):
                                return False
                            for fi in range(len(a_eff)):
                                var a_cv = a_eff[fi].convention
                                var b_cv = b_eff[fi].convention
                                if a_cv != b_cv:
                                    return False
                                var at_i = dm.arenas.types.resolve_canonical(
                                    a_eff[fi].type_id
                                )
                                var bt_i = dm.arenas.types.resolve_canonical(
                                    b_eff[fi].type_id
                                )
                                if (
                                    a_cv != ArgConvention.ref_arg
                                    and at_i.is_valid()
                                    and Int(at_i.raw)
                                    < Int(dm.arenas.types.count())
                                ):
                                    if case .ref_type(
                                        ai_in, _, _
                                    ) = dm.arenas.types.get(at_i).kind:
                                        at_i = (
                                            dm.arenas.types.resolve_canonical(
                                                ai_in
                                            )
                                        )
                                if (
                                    b_cv != ArgConvention.ref_arg
                                    and bt_i.is_valid()
                                    and Int(bt_i.raw)
                                    < Int(dm.arenas.types.count())
                                ):
                                    if case .ref_type(
                                        bi_in, _, _
                                    ) = dm.arenas.types.get(bt_i).kind:
                                        bt_i = (
                                            dm.arenas.types.resolve_canonical(
                                                bi_in
                                            )
                                        )
                                t_work.append((at_i, bt_i))
                            t_work.append((ar, br))
                case (.none_type(), .struct_type(bsd_r, bpsp)):
                    var bsd = _unwrap_import_decl(
                        dm, diag, bsd_r, FileSpan.INVALID
                    )
                    if not (
                        bpsp.is_empty()
                        and dm.arenas.std_symbols.is_kind(
                            bsd, StdSymbolKind.none_type
                        )
                    ):
                        return False
                case (.struct_type(asd_r, apsp), .none_type()):
                    var asd = _unwrap_import_decl(
                        dm, diag, asd_r, FileSpan.INVALID
                    )
                    if not (
                        apsp.is_empty()
                        and dm.arenas.std_symbols.is_kind(
                            asd, StdSymbolKind.none_type
                        )
                    ):
                        return False
                case _:
                    return False
        else:
            var pep = pe_work.pop()
            var pa = pep[0]
            var pb = pep[1]
            for _ in range(4):
                if not pa.is_valid() or Int(pa.raw) >= len(
                    dm.arenas.param_exprs.nodes
                ):
                    break
                match dm.arenas.param_exprs.nodes[Int(pa.raw)]:
                    case .upcast(iu, _) | .downcast(iu, _) | .value(
                        .symbolic_param_expr(iu)
                    ):
                        pa = iu
                    case _:
                        break
            for _ in range(4):
                if not pb.is_valid() or Int(pb.raw) >= len(
                    dm.arenas.param_exprs.nodes
                ):
                    break
                match dm.arenas.param_exprs.nodes[Int(pb.raw)]:
                    case .upcast(iu, _) | .downcast(iu, _) | .value(
                        .symbolic_param_expr(iu)
                    ):
                        pb = iu
                    case _:
                        break
            if (
                not pa.is_valid()
                or not pb.is_valid()
                or pa == pb
                or Int(pa.raw) >= len(dm.arenas.param_exprs.nodes)
                or Int(pb.raw) >= len(dm.arenas.param_exprs.nodes)
            ):
                continue
            var pvk = (UInt64(pa.raw) << 32) | UInt64(pb.raw)
            if pvk in seen_pe:
                continue
            seen_pe.add(pvk)
            var na = dm.arenas.param_exprs.nodes[Int(pa.raw)]
            var nb = dm.arenas.param_exprs.nodes[Int(pb.raw)]
            if case .value(.ellipsis_val()) = na:
                continue
            if case .value(.ellipsis_val()) = nb:
                continue
            var at_k = TypeId.INVALID
            var bt_k = TypeId.INVALID
            match na:
                case .value(.type_val(t)) | .value(
                    .singleton_val(t)
                ) | .type_param(t, _):
                    at_k = t
                case _:
                    pass
            match nb:
                case .value(.type_val(t)) | .value(
                    .singleton_val(t)
                ) | .type_param(t, _):
                    bt_k = t
                case _:
                    pass
            if at_k.is_valid() and bt_k.is_valid():
                t_work.append((at_k, bt_k))
                continue
            if pe_is_variadic_pack_node(dm, pa) or pe_is_variadic_pack_node(
                dm, pb
            ):
                var tl_da = _pe_std_typelist_or_paramlist_decl_sa(dm, pa)
                var tl_db = _pe_std_typelist_or_paramlist_decl_sa(dm, pb)
                if tl_da.is_valid() and tl_db.is_valid() and tl_da != tl_db:
                    return False
                var fl_a = flatten_variadic_struct_pes(dm, [pa])
                var fl_b = flatten_variadic_struct_pes(dm, [pb])
                if not fl_a[1] and not fl_b[1]:
                    if len(fl_a[0]) != len(fl_b[0]):
                        return False
                    for k in range(len(fl_a[0])):
                        if fl_a[0][k] != fl_b[0][k]:
                            pe_work.append((fl_a[0][k], fl_b[0][k]))
                continue
            if case .value(va) = na:
                if case .error_pval(_) = va:
                    continue
                if case .value(vb) = nb:
                    if case .error_pval(_) = vb:
                        continue
                    if case .some(ia) = _unwrap_builtin_int_scalar(
                        va, dm.arenas.types, dm.arenas.param_exprs
                    ):
                        if case .some(ib) = _unwrap_builtin_int_scalar(
                            vb, dm.arenas.types, dm.arenas.param_exprs
                        ):
                            if ia != ib:
                                return False
                            continue
                    if case .some(da) = _unwrap_builtin_dtype_scalar(
                        va, dm.arenas.types, dm.arenas.param_exprs
                    ):
                        if case .some(db) = _unwrap_builtin_dtype_scalar(
                            vb, dm.arenas.types, dm.arenas.param_exprs
                        ):
                            if da != db:
                                return False
                            continue
                    var ba_opt = _ct_unwrap_bool_scalar(va, dm)
                    var bb_opt = _ct_unwrap_bool_scalar(vb, dm)
                    if ba_opt and bb_opt:
                        if ba_opt.value() != bb_opt.value():
                            return False
                        continue
                    var oa_opt = _ct_unwrap_origin_scalar(va, dm)
                    var ob_opt = _ct_unwrap_origin_scalar(vb, dm)
                    if oa_opt and ob_opt:
                        var oa = oa_opt.value()
                        var ob = ob_opt.value()
                        if oa != ob and (
                            dm.arenas.origins.strip_mut_cast(oa)
                            != dm.arenas.origins.strip_mut_cast(ob)
                            or dm.arenas.origins.mutability_of(oa)
                            != dm.arenas.origins.mutability_of(ob)
                        ):
                            return False
                        continue
                    match va:
                        case .int_val(ia, _):
                            if case .int_val(ib, _) = vb:
                                if ia != ib:
                                    return False
                            else:
                                return False
                        case .dtype_val(da):
                            if case .dtype_val(db) = vb:
                                if da != db:
                                    return False
                            else:
                                return False
                        case .bool_val(ba):
                            if case .bool_val(bb) = vb:
                                if ba != bb:
                                    return False
                            else:
                                return False
                        case .string_val(sa):
                            if case .string_val(sb) = vb:
                                if sa != sb:
                                    return False
                            else:
                                return False
                        case .float_val(fa, _):
                            if case .float_val(fb, _) = vb:
                                if fa != fb:
                                    return False
                            else:
                                return False
                        case .origin_val(oa):
                            if case .origin_val(ob) = vb:
                                if oa != ob and (
                                    dm.arenas.origins.strip_mut_cast(oa)
                                    != dm.arenas.origins.strip_mut_cast(ob)
                                    or dm.arenas.origins.mutability_of(oa)
                                    != dm.arenas.origins.mutability_of(ob)
                                ):
                                    return False
                            else:
                                return False
                        case .generator_val(da, psa):
                            if case .generator_val(db, psb) = vb:
                                if _unwrap_import_decl(
                                    dm, diag, da, FileSpan.INVALID
                                ) != _unwrap_import_decl(
                                    dm, diag, db, FileSpan.INVALID
                                ):
                                    return False
                                var la = dm.arenas.param_exprs._snapshot_args(
                                    psa
                                )
                                var lb = dm.arenas.param_exprs._snapshot_args(
                                    psb
                                )
                                if len(la) != len(lb):
                                    return False
                                for k in range(len(la)):
                                    pe_work.append((la[k], lb[k]))
                            else:
                                return False
                        case .param_list_val(_, spa):
                            if case .param_list_val(_, spb) = vb:
                                var la = dm.arenas.param_exprs._snapshot_args(
                                    spa
                                )
                                var lb = dm.arenas.param_exprs._snapshot_args(
                                    spb
                                )
                                if len(la) != len(lb):
                                    return False
                                for k in range(len(la)):
                                    pe_work.append((la[k], lb[k]))
                            else:
                                return False
                        case .struct_val(sta, fsa):
                            if case .struct_val(stb, fsb) = vb:
                                t_work.append((sta, stb))
                                var fas = dm.arenas.param_exprs._snapshot_args(
                                    fsa
                                )
                                var fbs = dm.arenas.param_exprs._snapshot_args(
                                    fsb
                                )
                                if len(fas) != len(fbs):
                                    return False
                                for k in range(len(fas)):
                                    pe_work.append((fas[k], fbs[k]))
                            else:
                                return False
                        case .enum_val(ea, ta, fsa):
                            if case .enum_val(eb, tb, fsb) = vb:
                                if ta != tb:
                                    return False
                                t_work.append((ea, eb))
                                var fas = dm.arenas.param_exprs._snapshot_args(
                                    fsa
                                )
                                var fbs = dm.arenas.param_exprs._snapshot_args(
                                    fsb
                                )
                                if len(fas) != len(fbs):
                                    return False
                                for k in range(len(fas)):
                                    pe_work.append((fas[k], fbs[k]))
                            else:
                                return False
                        case .simd_val(fsa, sta):
                            if case .simd_val(fsb, stb) = vb:
                                t_work.append((sta, stb))
                                var fas = dm.arenas.param_exprs._snapshot_args(
                                    fsa
                                )
                                var fbs = dm.arenas.param_exprs._snapshot_args(
                                    fsb
                                )
                                if len(fas) != len(fbs):
                                    return False
                                for k in range(len(fas)):
                                    pe_work.append((fas[k], fbs[k]))
                            else:
                                return False
                        case .origin_set_val(osa):
                            if case .origin_set_val(osb) = vb:
                                if osa != osb:
                                    return False
                            else:
                                return False
                        case .none_val():
                            if case .none_val() = vb:
                                pass
                            else:
                                return False
                        case .type_val(_) | .singleton_val(_):
                            return False
                        case _:
                            pass
                else:
                    if case .param_decl_ref(db, _) = nb:
                        var dbu = _unwrap_import_decl(
                            dm, diag, db, FileSpan.INVALID
                        )
                        if (
                            dm.arenas.decls.is_valid_id(dbu)
                            and dm.arenas.decls.get_entry(dbu).kind
                            == DeclKind.param_decl
                        ):
                            return False
                    elif case .param_op(_, _, _) = nb:
                        return False
                    elif case .param_index_ref(_, _, _) = nb:
                        return False
            else:
                match na:
                    case .param_decl_ref(da, _):
                        var dau = _unwrap_import_decl(
                            dm, diag, da, FileSpan.INVALID
                        )
                        var da_is_param = (
                            dm.arenas.decls.is_valid_id(dau)
                            and dm.arenas.decls.get_entry(dau).kind
                            == DeclKind.param_decl
                        )
                        if case .param_decl_ref(db, _) = nb:
                            var dbu = _unwrap_import_decl(
                                dm, diag, db, FileSpan.INVALID
                            )
                            if dau != dbu:
                                return False
                        elif case .value(vb) = nb:
                            if case .error_pval(_) = vb:
                                continue
                            if da_is_param:
                                return False
                        elif case .param_op(_, _, _) = nb:
                            if da_is_param:
                                return False
                        elif case .param_index_ref(_, _, _) = nb:
                            if da_is_param:
                                return False
                    case .param_index_ref(d1, i1, _):
                        if case .param_index_ref(d2, i2, _) = nb:
                            if d1 != d2 or i1 != i2:
                                return False
                        elif case .value(vb) = nb:
                            if case .error_pval(_) = vb:
                                continue
                            return False
                        elif case .param_decl_ref(db, _) = nb:
                            var dbu = _unwrap_import_decl(
                                dm, diag, db, FileSpan.INVALID
                            )
                            if (
                                dm.arenas.decls.is_valid_id(dbu)
                                and dm.arenas.decls.get_entry(dbu).kind
                                == DeclKind.param_decl
                            ):
                                return False
                        elif case .param_op(_, _, _) = nb:
                            return False
                    case .param_op(oa, aa, _):
                        if case .param_op(ob, ab, _) = nb:
                            if oa != ob or aa.count != ab.count:
                                return False
                            var la = dm.arenas.param_exprs._snapshot_args(aa)
                            var lb = dm.arenas.param_exprs._snapshot_args(ab)
                            for k in range(len(la)):
                                pe_work.append((la[k], lb[k]))
                        elif case .value(vb) = nb:
                            if case .error_pval(_) = vb:
                                continue
                            return False
                        elif case .param_decl_ref(db, _) = nb:
                            var dbu = _unwrap_import_decl(
                                dm, diag, db, FileSpan.INVALID
                            )
                            if (
                                dm.arenas.decls.is_valid_id(dbu)
                                and dm.arenas.decls.get_entry(dbu).kind
                                == DeclKind.param_decl
                            ):
                                return False
                        elif case .param_index_ref(_, _, _) = nb:
                            return False
                    case _:
                        pass
    return True


def _ct_fn_types_compatible(
    a_tid: TypeId,
    b_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Bool:
    var ac = dm.arenas.types.resolve_canonical(a_tid)
    var bc = dm.arenas.types.resolve_canonical(b_tid)
    if not ac.is_valid() or not bc.is_valid():
        return True
    if Int(ac.raw) >= Int(dm.arenas.types.count()) or Int(bc.raw) >= Int(
        dm.arenas.types.count()
    ):
        return True
    if case .generator_type(ag_ps, ag_in, _) = dm.arenas.types.get(ac).kind:
        if not ag_ps.is_empty():
            return True
        ac = dm.arenas.types.resolve_canonical(ag_in)
    if not ac.is_valid() or Int(ac.raw) >= Int(dm.arenas.types.count()):
        return True
    var a_psp: SliceSpan
    var a_asp: SliceSpan
    var a_ret: TypeId
    var a_midx: UInt32
    if case .fn_type(p1, a1, r1, m1) = dm.arenas.types.get(ac).kind:
        a_psp = p1
        a_asp = a1
        a_ret = r1
        a_midx = m1
    else:
        return True
    var b_psp: SliceSpan
    var b_asp: SliceSpan
    var b_ret: TypeId
    var b_midx: UInt32
    if case .fn_type(p2, a2, r2, m2) = dm.arenas.types.get(bc).kind:
        b_psp = p2
        b_asp = a2
        b_ret = r2
        b_midx = m2
    else:
        return True
    if not a_psp.is_empty() or not b_psp.is_empty():
        return True
    if dm.arenas.types.has_fn_metadata(
        a_midx
    ) and dm.arenas.types.has_fn_metadata(b_midx):
        var am = dm.arenas.types.fn_metadata(a_midx)
        var bm = dm.arenas.types.fn_metadata(b_midx)
        if bm.is_thin and not am.is_thin:
            return False
        if am.is_async != bm.is_async:
            return False
        var a_raises = am.is_raising and not _ct_is_never_type_sa(
            am.error_type, dm
        )
        var b_raises = bm.is_raising and not _ct_is_never_type_sa(
            bm.error_type, dm
        )
        if a_raises and not b_raises:
            return False
        if a_raises and b_raises:
            var a_err = _ct_normalize_default_error_type_sa(
                am.error_type, dm, diag
            )
            var b_err = _ct_normalize_default_error_type_sa(
                bm.error_type, dm, diag
            )
            if not _ct_types_match_concrete(a_err, b_err, dm, diag):
                return False
    var av = dm.arenas.types.fn_param_slice_view(a_asp)
    var bv = dm.arenas.types.fn_param_slice_view(b_asp)
    var a_eff = List[FnParamSpec](capacity=len(av))
    var b_eff = List[FnParamSpec](capacity=len(bv))
    var a_out_ret = TypeId.INVALID
    var b_out_ret = TypeId.INVALID
    for i in range(len(av)):
        var nm = dm.arenas.interner.resolve_ref(av[i].name_sym)
        if nm == "__error__" or nm == "__result__":
            continue
        if av[i].convention == ArgConvention.out:
            if not a_out_ret.is_valid():
                a_out_ret = av[i].type_id
            continue
        if (
            av[i].passing == PassingKind.variadic_vals
            or av[i].passing == PassingKind.variadic_types
        ):
            return True
        a_eff.append(av[i])
    for i in range(len(bv)):
        var nm = dm.arenas.interner.resolve_ref(bv[i].name_sym)
        if nm == "__error__" or nm == "__result__":
            continue
        if bv[i].convention == ArgConvention.out:
            if not b_out_ret.is_valid():
                b_out_ret = bv[i].type_id
            continue
        if (
            bv[i].passing == PassingKind.variadic_vals
            or bv[i].passing == PassingKind.variadic_types
        ):
            return True
        b_eff.append(bv[i])
    if a_out_ret.is_valid():
        var ar_chk = dm.arenas.types.resolve_canonical(a_ret)
        if not ar_chk.is_valid() or ar_chk == dm.arenas.types.none_type():
            a_ret = a_out_ret
    if b_out_ret.is_valid():
        var br_chk = dm.arenas.types.resolve_canonical(b_ret)
        if not br_chk.is_valid() or br_chk == dm.arenas.types.none_type():
            b_ret = b_out_ret
    if len(a_eff) < len(b_eff):
        return False
    if len(a_eff) > len(b_eff):
        for ei in range(len(b_eff), len(a_eff)):
            if not a_eff[ei].has_default:
                return False
    for i in range(len(b_eff)):
        var a_cv = a_eff[i].convention
        var b_cv = b_eff[i].convention
        if a_cv != b_cv:
            var cv_ok = (
                (
                    a_cv == ArgConvention.imm
                    and (
                        b_cv == ArgConvention.mut
                        or b_cv == ArgConvention.owned_var
                    )
                )
                or (
                    a_cv == ArgConvention.deinit_arg
                    and b_cv == ArgConvention.owned_var
                )
                or (
                    a_cv == ArgConvention.owned_var
                    and b_cv == ArgConvention.deinit_arg
                )
            )
            if not cv_ok:
                return False
        var at_i = dm.arenas.types.resolve_canonical(a_eff[i].type_id)
        var bt_i = dm.arenas.types.resolve_canonical(b_eff[i].type_id)
        if (
            a_cv != ArgConvention.ref_arg
            and at_i.is_valid()
            and Int(at_i.raw) < Int(dm.arenas.types.count())
        ):
            if case .ref_type(ai_in, _, _) = dm.arenas.types.get(at_i).kind:
                at_i = dm.arenas.types.resolve_canonical(ai_in)
        if (
            b_cv != ArgConvention.ref_arg
            and bt_i.is_valid()
            and Int(bt_i.raw) < Int(dm.arenas.types.count())
        ):
            if case .ref_type(bi_in, _, _) = dm.arenas.types.get(bt_i).kind:
                bt_i = dm.arenas.types.resolve_canonical(bi_in)
        if not _ct_types_match_concrete(at_i, bt_i, dm, diag):
            return False
    return _ct_types_match_concrete(a_ret, b_ret, dm, diag)


def _ct_check_fn_type_param_bound(
    target_decl: DeclId,
    s_nm: String,
    p_name_sym: UInt32,
    pi: Int,
    b_tid_in: TypeId,
    arg_pes: ImmSpan[ParamExprId, _],
    cur_pe: ParamExprId,
    skip_infer_only: Bool,
    call_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> Optional[DiagId]:
    var bc = dm.arenas.types.resolve_canonical(b_tid_in)
    if not bc.is_valid() or Int(bc.raw) >= Int(dm.arenas.types.count()):
        return None
    if case .fn_type(b_psp, _, _, _) = dm.arenas.types.get(bc).kind:
        if not b_psp.is_empty():
            return None
    else:
        return None
    if _ct_pe_is_ellipsis(cur_pe, dm):
        return None
    var sub_b = bc
    if pi > 0 and not skip_infer_only:
        var prior_pes = List[ParamExprId](capacity=len(arg_pes))
        var prior_dmap = Dict[DeclId, ParamExprId]()
        var pdecls_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(target_decl).param_decls
        )
        var any_prior = False
        for j in range(len(arg_pes)):
            if (
                j < pi
                and arg_pes[j].is_valid()
                and not _ct_pe_is_ellipsis(arg_pes[j], dm)
            ):
                prior_pes.append(arg_pes[j])
                any_prior = True
                if j < len(pdecls_v):
                    prior_dmap[pdecls_v[j]] = arg_pes[j]
            else:
                prior_pes.append(ParamExprId.INVALID)
        if any_prior:
            var repl = IndexParameterReplacer.partial(ImmSpan(prior_pes))
            sub_b = repl.replace_type(
                sub_b,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.constraints,
                diag,
                call_site,
            )
            if len(prior_dmap) > 0 and sub_b.is_valid():
                sub_b = _subst_decl_refs_in_type_eval(sub_b, prior_dmap, dm)
    if not sub_b.is_valid() or not _type_id_is_concrete_cached(
        sub_b, dm, cf_ctx
    ):
        return None
    if not cur_pe.is_valid() or Int(cur_pe.raw) >= len(
        dm.arenas.param_exprs.nodes
    ):
        return None
    var p_lbl = String(
        "'",
        s_nm,
        "' parameter '",
        dm.arenas.interner.resolve_ref(p_name_sym),
        "'",
    ) if p_name_sym != 0 else String("'", s_nm, "' function parameter")
    match dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]:
        case .value(.generator_val(gd_raw, g_psp)):
            var g_psp_c = g_psp
            var gd = _unwrap_import_decl(dm, diag, gd_raw, call_site)
            if not dm.arenas.decls.is_valid_id(gd):
                return None
            var ge = dm.arenas.decls.get_entry(gd).copy()
            if ge.kind != DeclKind.fn_decl:
                return None
            var cands: List[DeclId] = [gd]
            if ge.scope.is_valid():
                var sibs = dm.arenas.scopes.lookup_local(ge.scope, ge.name_sym)
                for si in range(len(sibs)):
                    var sd_i = _unwrap_import_decl(
                        dm, diag, sibs[si], call_site
                    )
                    if (
                        sd_i != gd
                        and dm.arenas.decls.is_valid_id(sd_i)
                        and dm.arenas.decls.get_entry(sd_i).kind
                        == DeclKind.fn_decl
                    ):
                        cands.append(sd_i)
            var g_snap = dm.arenas.param_exprs._snapshot_args(g_psp_c) if not (
                g_psp_c.is_empty()
            ) else List[ParamExprId]()
            var g_outer_off = 1 if _extract_leading_outer_struct_gen_info(
                dm, diag, gd, g_snap, call_site
            )[0] else 0
            var g_n_args = len(g_snap) - g_outer_off
            var any_checked = False
            for ci in range(len(cands)):
                var cfd = cands[ci]
                if not dm.arenas.decls.has_signature(
                    cfd
                ) and not dm.active_decls.contains(cfd):
                    try:
                        _ = dm.resolve_decl_signature(diag, cfd, call_site)
                    except:
                        pass
                if not dm.arenas.decls.has_signature(cfd):
                    return None
                var cft: TypeId
                if g_psp_c.is_empty():
                    cft = dm.arenas.decls.get_signature(cfd).type_id
                else:
                    var cfd_raw_t = dm.arenas.types.resolve_canonical(
                        dm.arenas.decls.get_signature(cfd).type_id
                    )
                    var cfd_n_params = len(
                        dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_signature(cfd).param_decls
                        )
                    )
                    if cfd_raw_t.is_valid() and Int(cfd_raw_t.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(cfd_raw_t).kind:
                            case .fn_type(fp_c, _, _, _):
                                cfd_n_params = max(
                                    cfd_n_params, Int(fp_c.count)
                                )
                            case .generator_type(gp_c, _, _):
                                cfd_n_params = max(
                                    cfd_n_params, Int(gp_c.count)
                                )
                            case _:
                                pass
                    if g_n_args > cfd_n_params:
                        any_checked = True
                        continue
                    cft = _ct_specialize_gen_fn_sig_type(
                        cfd, g_psp_c, dm, diag, call_site
                    )
                    if not cft.is_valid():
                        return None
                if not _type_id_is_concrete_cached(cft, dm, cf_ctx):
                    return None
                any_checked = True
                if _ct_fn_types_compatible(cft, sub_b, dm, diag):
                    return None
            if any_checked:
                return ctx._emit_diag(
                    diag,
                    "type-mismatch",
                    call_site,
                    String(p_lbl, " function signature mismatch"),
                )
        case .value(.type_val(tv_fn)) | .type_param(tv_fn, _):
            var tvc_fn = dm.arenas.types.resolve_canonical(tv_fn)
            if tvc_fn.is_valid() and Int(tvc_fn.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(tvc_fn).kind:
                    case .fn_type(_, _, _, _) | .generator_type(_, _, _):
                        if _type_id_is_concrete_cached(
                            tvc_fn, dm, cf_ctx
                        ) and not _ct_fn_types_compatible(
                            tvc_fn, sub_b, dm, diag
                        ):
                            return ctx._emit_diag(
                                diag,
                                "type-mismatch",
                                call_site,
                                String(p_lbl, " function signature mismatch"),
                            )
                        return None
                    case _:
                        pass
            return ctx._emit_diag(
                diag,
                "type-mismatch",
                call_site,
                String(p_lbl, " expects a function value"),
            )
        case (
            .value(.int_val(_, _))
            | .value(.float_val(_, _))
            | .value(.string_val(_))
            | .value(.bool_val(_))
            | .value(.dtype_val(_))
        ):
            return ctx._emit_diag(
                diag,
                "type-mismatch",
                call_site,
                String(p_lbl, " expects a function value"),
            )
        case _:
            pass
    return None


def _ct_is_exempt_val_param_type(
    tid: TypeId, mut dm: DeclMaterializer, mut diag: DiagnosticEngine
) -> Bool:
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return True
    match dm.arenas.types.get(ct).kind:
        case .struct_type(sd_raw, _):
            var sd = _unwrap_import_decl(dm, diag, sd_raw, FileSpan.INVALID)
            if not dm.arenas.decls.is_valid_id(sd):
                return True
            var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            return (
                sk == StdSymbolKind.origin
                or sk == StdSymbolKind.imm_origin
                or sk == StdSymbolKind.mut_origin
                or sk == StdSymbolKind.any_origin
                or sk == StdSymbolKind.type_list
                or sk == StdSymbolKind.parameter_list
                or sk == StdSymbolKind.variadic_list
                or sk == StdSymbolKind.variadic_pack
            )
        case .mlir_index_type() | .mlir_int_type(_, _) | .string_type():
            return False
        case _:
            return True


def _ct_builtin_val_kind_of_type(
    tid: TypeId, mut dm: DeclMaterializer, mut diag: DiagnosticEngine
) -> UInt8:
    """Returns 1=int, 2=float, 3=string, 4=bool, 5=dtype, 0=other/unknown."""
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return 0
    match dm.arenas.types.get(ct).kind:
        case .mlir_index_type() | .pop_int_literal_type():
            return 1
        case .mlir_int_type(w, _):
            return 4 if w == 1 else 1
        case .pop_float_literal_type():
            return 2
        case .string_type():
            return 3
        case .simd_type(dt_e, _):
            if case .some(dt) = _unwrap_dtype_from_param_expr(dt_e, dm):
                if _is_floating_point_dtype(dt) or dt == 13:
                    return 2
                if dt == 1:
                    return 4
                return 1
            return 0
        case .struct_type(sd_raw, pspan):
            var pspan_c = pspan
            var sd = _unwrap_import_decl(dm, diag, sd_raw, FileSpan.INVALID)
            var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            if sk == StdSymbolKind.simd or sk == StdSymbolKind.scalar:
                var pv = dm.arenas.types.param_slice_view(pspan_c)
                if len(pv) >= 1:
                    if case .some(dt) = _unwrap_dtype_from_param_expr(
                        pv[0], dm
                    ):
                        if _is_floating_point_dtype(dt) or dt == 13:
                            return 2
                        if dt == 1:
                            return 4
                        return 1
                return 0
            if (
                StdSymbols.is_int_scalar_kind(sk)
                or sk == StdSymbolKind.int_literal
                or sk == StdSymbolKind.simd_length
            ):
                return 1
            if (
                StdSymbols.is_float_scalar_kind(sk)
                or sk == StdSymbolKind.float_literal
            ):
                return 2
            if (
                sk == StdSymbolKind.static_string
                or sk == StdSymbolKind.string
                or sk == StdSymbolKind.string_literal
                or sk == StdSymbolKind.string_span
            ):
                return 3
            if sk == StdSymbolKind.bool_type:
                return 4
            if sk == StdSymbolKind.dtype:
                return 5
            return 0
        case _:
            return 0


def _ct_is_fn_builtin_lifecycle_trait(
    tr: TraitRefId, dm: DeclMaterializer
) -> Bool:
    if not tr.is_valid() or Int(tr.raw) >= Int(dm.arenas.traits.count()):
        return True
    if dm.arenas.traits.get(tr).is_closure_trait:
        return True
    var td = dm.arenas.traits.get(tr).decl
    if not dm.arenas.decls.is_valid_id(td):
        return True
    var tb = dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
        td, dm.arenas.decls, dm.arenas.interner
    )
    return (
        tb
        & (
            StdSymbols.TRAIT_BIT_ANY_TYPE
            | StdSymbols.TRAIT_BIT_MOVABLE
            | StdSymbols.TRAIT_BIT_COPYABLE
            | StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
            | StdSymbols.TRAIT_BIT_DEINITABLE
            | StdSymbols.TRAIT_BIT_REGISTER_PASSABLE
            | StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
        )
    ) != 0


def _check_decl_param_bounds_and_types_ct(
    sd_raw: DeclId,
    arg_pes: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_site: FileSpan,
) -> Optional[DiagId]:
    """Enforces parameter trait bounds, type-vs-value kind matching, and concrete
    value parameter types for both generic structs and generic `comptime` aliases.
    """
    var sd = _unwrap_import_decl(dm, diag, sd_raw, call_site)
    if not dm.arenas.decls.is_valid_id(sd) or dm.active_decls.contains(sd):
        return None
    if not dm.arenas.decls.has_signature(sd):
        try:
            _ = dm.resolve_decl_signature(diag, sd, call_site)
        except:
            pass
    if not dm.arenas.decls.has_signature(sd):
        return None
    var se = dm.arenas.decls.get_entry(sd).copy()
    if se.is_erroneous or (
        se.kind != DeclKind.struct_decl
        and se.kind != DeclKind.enum_decl
        and se.kind != DeclKind.union_decl
        and se.kind != DeclKind.alias_decl
    ):
        return None
    if len(arg_pes) == 0:
        return None
    var p_span = dm.arenas.decls.get_param_specs(sd)
    if p_span.is_empty():
        var st_sig_t = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(sd).type_id
        )
        if st_sig_t.is_valid() and Int(st_sig_t.raw) < Int(
            dm.arenas.types.count()
        ):
            match dm.arenas.types.get(st_sig_t).kind:
                case .type_signature(ps):
                    p_span = ps
                case .generator_type(ps, _, _):
                    p_span = ps
                case _:
                    pass
    if p_span.is_empty():
        return None
    var ps_view = dm.arenas.types.fn_param_slice_view(p_span)
    var n_infer_only = 0
    for i in range(len(ps_view)):
        if ps_view[i].passing == PassingKind.infer_only:
            n_infer_only += 1
    var skip_infer_only = False
    if n_infer_only > 0 and len(arg_pes) <= len(ps_view) - n_infer_only:
        # Only skip leading `infer_only` params (e.g. `Pointer[mut: Bool, //, T, O]`)
        # when `arg_pes` genuinely omitted them (not when `mut=True` IS present at
        # index 0 while a trailing defaulted param like `address_space` was omitted!).
        var first_arg_is_non_type_val = False
        if len(arg_pes) > 0:
            var pe0 = arg_pes[0]
            for _ in range(4):
                if not pe0.is_valid() or Int(pe0.raw) >= len(
                    dm.arenas.param_exprs.nodes
                ):
                    break
                match dm.arenas.param_exprs.nodes[Int(pe0.raw)]:
                    case .upcast(iu0, _) | .downcast(iu0, _) | .value(
                        .symbolic_param_expr(iu0)
                    ):
                        pe0 = iu0
                    case _:
                        break
            if pe0.is_valid() and Int(pe0.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(pe0.raw)]:
                    case (
                        .value(.bool_val(_))
                        | .value(.int_val(_, _))
                        | .value(.float_val(_, _))
                        | .value(.string_val(_))
                        | .value(.dtype_val(_))
                        | .value(.struct_val(_, _))
                        | .value(.origin_val(_))
                    ):
                        first_arg_is_non_type_val = True
                    case _:
                        pass
        var ps0 = ps_view[0]
        var first_spec_is_infer_val = (
            ps0.passing == PassingKind.infer_only
            and not _ct_is_exempt_val_param_type(ps0.type_id, dm, diag)
        )
        if first_spec_is_infer_val and not first_arg_is_non_type_val:
            skip_infer_only = True
    var ps_view2 = dm.arenas.types.fn_param_slice_view(p_span)
    var p_specs = List[FnParamSpec](capacity=len(ps_view2))
    for i in range(len(ps_view2)):
        if skip_infer_only and ps_view2[i].passing == PassingKind.infer_only:
            continue
        p_specs.append(ps_view2[i])
    var n_chk = min(len(p_specs), len(arg_pes))
    var s_nm = String(dm.arenas.interner.resolve_ref(se.name_sym))
    for pi in range(n_chk):
        if (
            p_specs[pi].passing == PassingKind.variadic_types
            or p_specs[pi].passing == PassingKind.variadic_vals
        ):
            continue
        var b_tid = dm.arenas.types.resolve_canonical(p_specs[pi].type_id)
        if not b_tid.is_valid() or Int(b_tid.raw) >= Int(
            dm.arenas.types.count()
        ):
            continue
        var b_was_meta = False
        for _ in range(8):
            if not b_tid.is_valid() or Int(b_tid.raw) >= Int(
                dm.arenas.types.count()
            ):
                break
            match dm.arenas.types.get(b_tid).kind:
                case .meta_type(inner_b):
                    b_tid = dm.arenas.types.resolve_canonical(inner_b)
                    b_was_meta = True
                case .type_projection(proj_bt, proj_md, proj_pe):
                    if (
                        not dm.arenas.decls.is_valid_id(proj_md)
                        and proj_pe.is_valid()
                    ):
                        var pbc = dm.arenas.types.resolve_canonical(proj_bt)
                        var is_tt = not pbc.is_valid()
                        if pbc.is_valid() and Int(pbc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .type_type() = dm.arenas.types.get(
                                pbc
                            ).kind:
                                is_tt = True
                        if is_tt and Int(proj_pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            var unwrapped_tp = TypeId.INVALID
                            match dm.arenas.param_exprs.nodes[Int(proj_pe.raw)]:
                                case .type_param(itv, _):
                                    unwrapped_tp = itv
                                case .value(.type_val(itv)) | .value(
                                    .singleton_val(itv)
                                ):
                                    unwrapped_tp = itv
                                case _:
                                    pass
                            if unwrapped_tp.is_valid():
                                var next_b = dm.arenas.types.resolve_canonical(
                                    unwrapped_tp
                                )
                                if next_b != b_tid:
                                    b_tid = next_b
                                    b_was_meta = True
                                    continue
                    break
                case _:
                    break
        if not b_tid.is_valid() or Int(b_tid.raw) >= Int(
            dm.arenas.types.count()
        ):
            continue
        var req_trefs = List[TraitRefId]()
        var is_trait_param = False
        match dm.arenas.types.get(b_tid).kind:
            case .trait_type(tr):
                is_trait_param = True
                if not _is_implicit_lifecycle_trait_ref(tr, dm):
                    req_trefs.append(tr)
            case .trait_intersection(tspan):
                is_trait_param = True
                var tv = dm.arenas.types.trait_ref_slice_view(tspan)
                for ti in range(len(tv)):
                    if not _is_implicit_lifecycle_trait_ref(tv[ti], dm):
                        req_trefs.append(tv[ti])
            case .some_trait(st_in):
                is_trait_param = True
                var st_c = dm.arenas.types.resolve_canonical(st_in)
                if st_c.is_valid() and Int(st_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .trait_type(tr) = dm.arenas.types.get(st_c).kind:
                        if not _is_implicit_lifecycle_trait_ref(tr, dm):
                            req_trefs.append(tr)
            case _:
                pass

        var pe = arg_pes[pi]
        if not pe.is_valid():
            continue
        var cur_pe = pe
        for _ in range(4):
            if not cur_pe.is_valid() or Int(cur_pe.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                break
            match dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]:
                case .upcast(iu, _) | .downcast(iu, _):
                    cur_pe = iu
                case .value(.symbolic_param_expr(iu)):
                    cur_pe = iu
                case _:
                    break

        if is_trait_param:
            var arg_tid = TypeId.INVALID
            var is_non_type_val = False
            if cur_pe.is_valid() and Int(cur_pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]:
                    case .value(.type_val(tv)) | .value(.singleton_val(tv)):
                        arg_tid = tv
                    case .type_param(tv, _):
                        arg_tid = tv
                    case .value(.int_val(_, _)) | .value(
                        .float_val(_, _)
                    ) | .value(.bool_val(_)) | .value(.string_val(_)) | .value(
                        .dtype_val(_)
                    ) | .value(
                        .struct_val(_, _)
                    ):
                        is_non_type_val = True
                    case _:
                        pass
            if is_non_type_val:
                var did_kv = ctx._emit_diag(
                    diag,
                    "invalid-param-args",
                    call_site,
                    String(
                        "'",
                        s_nm,
                        "' type parameter expects a type, not a value",
                    ),
                )
                return did_kv
            if not arg_tid.is_valid() or len(req_trefs) == 0:
                continue
            var ac = dm.arenas.types.resolve_canonical(arg_tid)
            if (
                not ac.is_valid()
                or Int(ac.raw) >= Int(dm.arenas.types.count())
                or dm.arenas.types.is_error_type(ac)
            ):
                continue
            if case .fn_type(_, _, _, _) = dm.arenas.types.get(ac).kind:
                for ri in range(len(req_trefs)):
                    var tr = req_trefs[ri]
                    if not _ct_is_fn_builtin_lifecycle_trait(tr, dm):
                        var t_nm = String("<trait>")
                        if tr.is_valid() and Int(tr.raw) < Int(
                            dm.arenas.traits.count()
                        ):
                            var td = dm.arenas.traits.get(tr).decl
                            if dm.arenas.decls.is_valid_id(td):
                                t_nm = String(
                                    dm.arenas.interner.resolve_ref(
                                        dm.arenas.decls.get_entry(td).name_sym
                                    )
                                )
                        var did_fn = ctx._emit_diag(
                            diag,
                            "trait-not-implemented",
                            call_site,
                            String(
                                "'",
                                s_nm,
                                (
                                    "' parameter function type does not conform"
                                    " to trait '"
                                ),
                                t_nm,
                                "'",
                            ),
                        )
                        return did_fn
                continue
            if case .struct_type(a_sd_raw, _) = dm.arenas.types.get(ac).kind:
                var a_sd = _unwrap_import_decl(dm, diag, a_sd_raw, call_site)
                if not dm.arenas.decls.is_valid_id(a_sd):
                    continue
                if not dm.arenas.decls.has_signature(
                    a_sd
                ) and not dm.active_decls.contains(a_sd):
                    try:
                        _ = dm.resolve_decl_signature(diag, a_sd, call_site)
                    except:
                        pass
                if not dm.arenas.decls.has_signature(a_sd):
                    continue
                if dm.arenas.decls.get_entry(a_sd).is_erroneous:
                    continue
                if not _type_id_is_concrete_cached(ac, dm, cf_ctx):
                    continue
                for ri in range(len(req_trefs)):
                    var tr = req_trefs[ri]
                    if tr.is_valid() and Int(tr.raw) < Int(
                        dm.arenas.traits.count()
                    ):
                        var tr_d = dm.arenas.traits.get(tr).decl
                        if dm.arenas.decls.is_valid_id(
                            tr_d
                        ) and not dm.arenas.decls.has_signature(tr_d):
                            try:
                                _ = dm.resolve_decl_signature(
                                    diag, tr_d, call_site
                                )
                            except:
                                pass
                    var v = check_conformance_with_assumptions(
                        ac,
                        tr,
                        ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.conformances,
                        dm.arenas.constraints,
                        dm.arenas.decls,
                        cf_ctx.memo.inliner,
                        diag,
                        call_site,
                    )
                    if v == TriBool.no:
                        if (
                            dm.arenas.decls.get_entry(a_sd).source_kind
                            == DeclOriginSource.mojoc_bytecode
                            and tr.is_valid()
                            and Int(tr.raw) < Int(dm.arenas.traits.count())
                        ):
                            var tr_d_chk = dm.arenas.traits.get(tr).decl
                            if (
                                dm.arenas.decls.is_valid_id(tr_d_chk)
                                and dm.arenas.decls.get_entry(
                                    tr_d_chk
                                ).source_kind
                                != DeclOriginSource.mojo_source
                            ):
                                continue
                        var a_nm = String(
                            dm.arenas.interner.resolve_ref(
                                dm.arenas.decls.get_entry(a_sd).name_sym
                            )
                        )
                        var t_nm = String("<trait>")
                        if tr.is_valid() and Int(tr.raw) < Int(
                            dm.arenas.traits.count()
                        ):
                            var td = dm.arenas.traits.get(tr).decl
                            if dm.arenas.decls.is_valid_id(td):
                                t_nm = String(
                                    dm.arenas.interner.resolve_ref(
                                        dm.arenas.decls.get_entry(td).name_sym
                                    )
                                )
                        var did = ctx._emit_diag(
                            diag,
                            "trait-not-implemented",
                            call_site,
                            String(
                                "'",
                                s_nm,
                                "' parameter type '",
                                a_nm,
                                "' does not conform to trait '",
                                t_nm,
                                "'",
                            ),
                        )
                        return did
        elif _ct_origin_type_requires_mut(b_tid, dm, diag):
            if _ct_pe_is_imm_origin(cur_pe, dm, diag, call_site):
                var did_om = ctx._emit_diag(
                    diag,
                    "type-mismatch",
                    call_site,
                    (
                        "cannot pass 'ImmOrigin' value to parameter expecting"
                        " 'MutOrigin'"
                    ),
                )
                return did_om
        elif not b_was_meta and _ct_is_fn_type(b_tid, dm):
            if case .some(did_fn_ct) = _ct_check_fn_type_param_bound(
                sd,
                s_nm,
                p_specs[pi].name_sym,
                pi,
                b_tid,
                ImmSpan(arg_pes),
                cur_pe,
                skip_infer_only,
                call_site,
                dm,
                diag,
                ctx,
                cf_ctx,
            ):
                return did_fn_ct
        elif (
            not b_was_meta
            and not _ct_is_exempt_val_param_type(b_tid, dm, diag)
            and _type_id_is_concrete_cached(b_tid, dm, cf_ctx)
        ):
            if cur_pe.is_valid() and Int(cur_pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var arg_is_type = False
                var arg_val_kind = UInt8(0)
                match dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]:
                    case .value(.type_val(tv)) | .value(.singleton_val(tv)):
                        var tvc = dm.arenas.types.resolve_canonical(tv)
                        if (
                            tvc.is_valid()
                            and not dm.arenas.types.is_error_type(tvc)
                            and _type_id_is_concrete_cached(tvc, dm, cf_ctx)
                        ):
                            match dm.arenas.types.get(tvc).kind:
                                case .struct_type(_, _) | .fn_type(_, _, _, _):
                                    arg_is_type = True
                                case _:
                                    pass
                    case .type_param(tv, _):
                        var tvc = dm.arenas.types.resolve_canonical(tv)
                        if (
                            tvc.is_valid()
                            and not dm.arenas.types.is_error_type(tvc)
                            and _type_id_is_concrete_cached(tvc, dm, cf_ctx)
                        ):
                            match dm.arenas.types.get(tvc).kind:
                                case .struct_type(_, _) | .fn_type(_, _, _, _):
                                    arg_is_type = True
                                case _:
                                    pass
                    case .value(.int_val(_, _)):
                        arg_val_kind = 1
                    case .value(.float_val(_, _)):
                        arg_val_kind = 2
                    case .value(.string_val(_)):
                        arg_val_kind = 3
                    case .value(.bool_val(_)):
                        arg_val_kind = 4
                    case .value(.dtype_val(_)):
                        arg_val_kind = 5
                    case .value(.struct_val(sv_tid, _)):
                        arg_val_kind = _ct_builtin_val_kind_of_type(
                            sv_tid, dm, diag
                        )
                    case .apply(_, _, r_tid):
                        arg_val_kind = _ct_builtin_val_kind_of_type(
                            r_tid, dm, diag
                        )
                    case _:
                        if case .some(
                            rt_i
                        ) = cf_ctx.exec.runtime_expr_types.find(cur_pe):
                            if rt_i[1].is_valid():
                                arg_val_kind = _ct_builtin_val_kind_of_type(
                                    rt_i[1], dm, diag
                                )
                if arg_is_type:
                    var did_tv = ctx._emit_diag(
                        diag,
                        "invalid-param-args",
                        call_site,
                        String(
                            "'",
                            s_nm,
                            "' value parameter expects a value, not a type",
                        ),
                    )
                    return did_tv
                if arg_val_kind != 0:
                    var b_val_kind = _ct_builtin_val_kind_of_type(
                        b_tid, dm, diag
                    )
                    if b_val_kind != 0 and b_val_kind != arg_val_kind:
                        if not (arg_val_kind == 1 and b_val_kind == 2):
                            var did_vt = ctx._emit_diag(
                                diag,
                                "invalid-param-args",
                                call_site,
                                String(
                                    "'",
                                    s_nm,
                                    "' parameter value has incompatible type",
                                ),
                            )
                            return did_vt
    return None


def _ct_origin_type_mutability(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_site: FileSpan,
) -> Optional[Bool]:
    var c = dm.arenas.types.resolve_canonical(tid)
    for _ in range(8):
        if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
            return None
        match dm.arenas.types.get(c).kind:
            case .generator_type(_, body_t, _):
                c = dm.arenas.types.resolve_canonical(body_t)
            case .meta_type(m_in):
                c = dm.arenas.types.resolve_canonical(m_in)
            case .ref_type(r_in, _, _):
                c = dm.arenas.types.resolve_canonical(r_in)
            case .type_projection(_, proj_md, proj_pe):
                if (
                    not dm.arenas.decls.is_valid_id(proj_md)
                    and proj_pe.is_valid()
                    and Int(proj_pe.raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    var u_tp = TypeId.INVALID
                    match dm.arenas.param_exprs.nodes[Int(proj_pe.raw)]:
                        case .type_param(itv, _):
                            u_tp = itv
                        case .value(.type_val(itv)) | .value(
                            .singleton_val(itv)
                        ):
                            u_tp = itv
                        case _:
                            pass
                    if u_tp.is_valid():
                        var next_c = dm.arenas.types.resolve_canonical(u_tp)
                        if next_c != c:
                            c = next_c
                            continue
                break
            case _:
                break
    if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(c).kind:
        case .origin_type(m):
            if m == OriginMutability.mut():
                return True
            if m == OriginMutability.imm():
                return False
        case .struct_type(sd_raw, pspan):
            var pspan_c = pspan
            var sd = _unwrap_import_decl(dm, diag, sd_raw, call_site)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if sk == StdSymbolKind.mut_origin:
                return True
            if sk == StdSymbolKind.imm_origin:
                return False
            if sk == StdSymbolKind.origin or sk == StdSymbolKind.origin_set:
                var pv = dm.arenas.types.param_slice_view(pspan_c)
                for k in range(len(pv)):
                    var p = pv[k]
                    if p.is_valid() and Int(p.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(p.raw)]:
                            case .value(.bool_val(bv)):
                                return bv
                            case .value(.struct_val(sv_tid, bfspan)):
                                if is_std_bool_struct_type_wg(dm, sv_tid):
                                    var bflds = (
                                        dm.arenas.param_exprs._snapshot_args(
                                            bfspan
                                        )
                                    )
                                    if (
                                        len(bflds) == 1
                                        and bflds[0].is_valid()
                                        and Int(bflds[0].raw)
                                        < len(dm.arenas.param_exprs.nodes)
                                    ):
                                        if case .value(
                                            .bool_val(bv2)
                                        ) = dm.arenas.param_exprs.nodes[
                                            Int(bflds[0].raw)
                                        ]:
                                            return bv2
                            case .value(.origin_val(oid)):
                                if oid.is_valid() and Int(oid.raw) < Int(
                                    dm.arenas.origins.count()
                                ):
                                    var om = dm.arenas.origins.mutability_of(
                                        oid
                                    )
                                    if om == OriginMutability.mut():
                                        return True
                                    if om == OriginMutability.imm():
                                        return False
                            case _:
                                pass
        case _:
            pass
    return None


def _ct_origin_type_requires_mut(
    tid: TypeId, mut dm: DeclMaterializer, mut diag: DiagnosticEngine
) -> Bool:
    if case .some(b) = _ct_origin_type_mutability(
        tid, dm, diag, FileSpan.INVALID
    ):
        return b
    return False


def _ct_pe_is_imm_origin(
    pe: ParamExprId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_site: FileSpan,
) -> Bool:
    var cur = pe
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return False
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(inner, _) | .downcast(inner, _):
                cur = inner
            case .value(.symbolic_param_expr(inner)):
                cur = inner
            case _:
                break
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.origin_val(oid)):
            if oid.is_valid() and Int(oid.raw) < Int(dm.arenas.origins.count()):
                return (
                    dm.arenas.origins.mutability_of(oid)
                    == OriginMutability.imm()
                )
        case .value(.struct_val(st_tid, fspan)):
            var fspan_c = fspan
            if case .some(b) = _ct_origin_type_mutability(
                st_tid, dm, diag, call_site
            ):
                return not b
            var flds = dm.arenas.param_exprs._snapshot_args(fspan_c)
            for fi in range(len(flds)):
                if _ct_pe_is_imm_origin(flds[fi], dm, diag, call_site):
                    return True
        case .value(.type_val(tv)) | .value(.singleton_val(tv)) | .type_param(
            tv, _
        ):
            if case .some(b) = _ct_origin_type_mutability(
                tv, dm, diag, call_site
            ):
                return not b
        case .apply(_, _, r_tid):
            if case .some(b) = _ct_origin_type_mutability(
                r_tid, dm, diag, call_site
            ):
                return not b
        case .param_decl_ref(d_raw, ptid):
            var d_raw_c = d_raw
            if case .some(b) = _ct_origin_type_mutability(
                ptid, dm, diag, call_site
            ):
                return not b
            var d = _unwrap_import_decl(dm, diag, d_raw_c, call_site)
            if dm.arenas.decls.is_valid_id(d) and dm.arenas.decls.has_signature(
                d
            ):
                if case .some(b2) = _ct_origin_type_mutability(
                    dm.arenas.decls.get_signature(d).type_id,
                    dm,
                    diag,
                    call_site,
                ):
                    return not b2
        case .param_index_ref(_, _, ptid):
            if case .some(b) = _ct_origin_type_mutability(
                ptid, dm, diag, call_site
            ):
                return not b
        case _:
            pass
    return False


def _check_struct_param_trait_bounds_ct(
    sd_raw: DeclId,
    st_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_site: FileSpan,
) -> Optional[DiagId]:
    """Verifies concrete struct type parameter trait bounds (`struct Box[T: MyTrait]`,
    `comptime Bad = Box[Plain]`) with `O(N)` DAG memoization."""
    var c_tid = dm.arenas.types.resolve_canonical(st_tid)
    if not c_tid.is_valid() or Int(c_tid.raw) >= Int(dm.arenas.types.count()):
        return None
    if c_tid in cf_ctx.memo.struct_hole_slots:
        return None
    if (
        not ctx.assumptions.has_assumptions()
        and len(ctx.active_spec_stack) == 0
        and c_tid in cf_ctx.memo.checked_struct_bounds
    ):
        return None
    var st_pspan = SliceSpan.EMPTY
    if case .struct_type(_, pspan) = dm.arenas.types.get(c_tid).kind:
        st_pspan = pspan
    if st_pspan.is_empty():
        return None
    var pv_view = dm.arenas.types.param_slice_view(st_pspan)
    var st_pes = List[ParamExprId](capacity=len(pv_view))
    for i in range(len(pv_view)):
        st_pes.append(pv_view[i])
    var err = _check_decl_param_bounds_and_types_ct(
        sd_raw, st_pes, dm, diag, ctx, cf_ctx, call_site
    )
    if err:
        return err
    if (
        not ctx.assumptions.has_assumptions()
        and len(ctx.active_spec_stack) == 0
        and _type_id_is_concrete_cached(c_tid, dm, cf_ctx)
    ):
        cf_ctx.memo.checked_struct_bounds.add(c_tid)
    return None


def _discharge_struct_where_constraints[
    H: ComptimeEvalDispatch
](
    sd_raw: DeclId,
    st_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_site: FileSpan,
) -> Optional[DiagId]:
    var sd = _unwrap_import_decl(dm, diag, sd_raw, call_site)
    if not dm.arenas.decls.is_valid_id(sd):
        return None
    if not dm.arenas.decls.has_signature(sd) and not dm.active_decls.contains(
        sd
    ):
        try:
            _ = dm.resolve_decl_signature(diag, sd, call_site)
        except:
            pass
    if not dm.arenas.decls.has_signature(sd):
        return None
    var se = dm.arenas.decls.get_entry(sd).copy()
    if se.is_erroneous or (
        se.kind != DeclKind.struct_decl
        and se.kind != DeclKind.enum_decl
        and se.kind != DeclKind.union_decl
    ):
        return None
    if dm.active_decls.contains(sd):
        return None
    var ssig = dm.arenas.decls.get_signature(sd).copy()
    var c_tid = dm.arenas.types.resolve_canonical(st_tid)
    if not c_tid.is_valid() or Int(c_tid.raw) >= Int(dm.arenas.types.count()):
        return None
    if c_tid in cf_ctx.memo.struct_hole_slots:
        return None
    var st_pspan = SliceSpan.EMPTY
    if case .struct_type(_, pspan) = dm.arenas.types.get(c_tid).kind:
        st_pspan = pspan
    var pv_len = len(dm.arenas.types.param_slice_view(st_pspan))
    if ssig.where_constraints.is_empty():
        var has_omitted_default = False
        var p_span0 = dm.arenas.decls.get_param_specs(sd)
        var p_specs0 = dm.arenas.types.fn_param_slice_view(p_span0)
        var n_sp0 = len(p_specs0)
        var pi0 = pv_len
        while pi0 < n_sp0:
            if p_specs0[pi0].has_default:
                has_omitted_default = True
                break
            pi0 += 1
        if not has_omitted_default:
            return None
        var has_assump_def = ctx.assumptions.has_assumptions()
        if (
            not has_assump_def
            and len(ctx.active_spec_stack) == 0
            and c_tid in cf_ctx.memo.checked_concrete_struct_types
        ):
            return None
        var rp_def = _resolve_struct_type_params[H](
            sd, st_pspan, dm, diag, ctx, cf_ctx, call_site
        )
        if (
            rp_def.all_concrete
            and rp_def.all_filled
            and not has_assump_def
            and len(ctx.active_spec_stack) == 0
        ):
            cf_ctx.memo.checked_concrete_struct_types.add(c_tid)
        var visited_def = Set[TypeId]()
        visited_def.add(c_tid)
        var si_def = pv_len
        while si_def < len(rp_def.sub_vals):
            var tv_def = TypeId.INVALID
            if case .type_val(t0) = rp_def.sub_vals[si_def]:
                tv_def = t0
            elif case .singleton_val(t0) = rp_def.sub_vals[si_def]:
                tv_def = t0
            if tv_def.is_valid():
                if case .some(d) = _check_type_struct_where_recursive[H](
                    tv_def, dm, diag, ctx, cf_ctx, call_site, visited_def
                ):
                    return d
            si_def += 1
        return None
    var has_assump = ctx.assumptions.has_assumptions()
    if (
        not has_assump
        and len(ctx.active_spec_stack) == 0
        and c_tid in cf_ctx.memo.checked_concrete_struct_types
    ):
        return None

    var rp = _resolve_struct_type_params[H](
        sd, st_pspan, dm, diag, ctx, cf_ctx, call_site
    )
    if (
        rp.all_concrete
        and rp.all_filled
        and not has_assump
        and len(ctx.active_spec_stack) == 0
    ):
        cf_ctx.memo.checked_concrete_struct_types.add(c_tid)

    var visited_omitted = Set[TypeId]()
    visited_omitted.add(c_tid)
    for si in range(len(rp.sub_vals)):
        var tv = TypeId.INVALID
        if case .type_val(t0) = rp.sub_vals[si]:
            tv = t0
        elif case .singleton_val(t0) = rp.sub_vals[si]:
            tv = t0
        if tv.is_valid():
            if case .some(d) = _materialize_type_and_params_for_where(
                tv, dm, diag, ctx, call_site
            ):
                return d
            if si >= pv_len:
                if case .some(d) = _check_type_struct_where_recursive[H](
                    tv, dm, diag, ctx, cf_ctx, call_site, visited_omitted
                ):
                    return d

    var eff_has_generic = (not rp.all_concrete) or (not rp.all_filled)
    var where_sub_vals = rp.sub_vals.copy()
    for pi in range(min(len(rp.pdecls), len(where_sub_vals))):
        if case .param_list_val(pl_et_w, pl_sp_w) = where_sub_vals[pi]:
            var pl_els_w = dm.arenas.param_exprs._snapshot_args(pl_sp_w)
            var pl_mod_w = False
            var pl_new_w = List[ParamExprId](capacity=len(pl_els_w))
            for ei_w in range(len(pl_els_w)):
                var el_orig = pl_els_w[ei_w]
                var el_u = el_orig
                for _ in range(4):
                    if not el_u.is_valid() or Int(el_u.raw) >= len(
                        dm.arenas.param_exprs.nodes
                    ):
                        break
                    if case .value(.symbolic_param_expr(se_w)) = (
                        dm.arenas.param_exprs.nodes[Int(el_u.raw)]
                    ):
                        el_u = se_w
                        continue
                    break
                var el_is_var_pack = False
                if el_u.is_valid() and Int(el_u.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    var el_node = dm.arenas.param_exprs.nodes[Int(el_u.raw)]
                    match el_node:
                        case .unpacked(_):
                            eff_has_generic = True
                        case .param_decl_ref(pd_w, pt_w):
                            var pd_wv = pd_w
                            var pt_wv = pt_w
                            var pd_wu = _unwrap_import_decl(
                                dm, diag, pd_wv, call_site
                            )
                            if pd_wu in dm.variadic_param_decls:
                                el_is_var_pack = True
                            elif pt_wv.is_valid() and Int(pt_wv.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                var pt_wc = dm.arenas.types.resolve_canonical(
                                    pt_wv
                                )
                                if pt_wc.is_valid() and Int(pt_wc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .param_list_type(_) = (
                                        dm.arenas.types.get(pt_wc).kind
                                    ):
                                        el_is_var_pack = True
                        case .param_index_ref(_, idx_w, pt_w):
                            var idx_wv = idx_w
                            var pt_wv = pt_w
                            if Int(idx_wv) < len(rp.pdecls):
                                var idx_pd_w = _unwrap_import_decl(
                                    dm, diag, rp.pdecls[Int(idx_wv)], call_site
                                )
                                if idx_pd_w in dm.variadic_param_decls:
                                    el_is_var_pack = True
                            if (
                                not el_is_var_pack
                                and pt_wv.is_valid()
                                and Int(pt_wv.raw)
                                < Int(dm.arenas.types.count())
                            ):
                                var pt_wc = dm.arenas.types.resolve_canonical(
                                    pt_wv
                                )
                                if pt_wc.is_valid() and Int(pt_wc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .param_list_type(_) = (
                                        dm.arenas.types.get(pt_wc).kind
                                    ):
                                        el_is_var_pack = True
                        case .value(.type_val(tv_w)):
                            var tv_wc = dm.arenas.types.resolve_canonical(tv_w)
                            if tv_wc.is_valid() and Int(tv_wc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                var tv_wk = dm.arenas.types.get(tv_wc).kind
                                match tv_wk:
                                    case .param_decl_type(pdt_w):
                                        var pdt_wu = _unwrap_import_decl(
                                            dm, diag, pdt_w, call_site
                                        )
                                        if pdt_wu in dm.variadic_param_decls:
                                            el_is_var_pack = True
                                    case .param_index_type(_, idx_tw):
                                        if Int(idx_tw) < len(rp.pdecls):
                                            var idx_tpd = _unwrap_import_decl(
                                                dm,
                                                diag,
                                                rp.pdecls[Int(idx_tw)],
                                                call_site,
                                            )
                                            if (
                                                idx_tpd
                                                in dm.variadic_param_decls
                                            ):
                                                el_is_var_pack = True
                                    case _:
                                        pass
                        case .struct_extract_named(_, msym_w, _):
                            var msym_wv = msym_w
                            for vpi_w in range(len(rp.pdecls)):
                                var vpd_w = _unwrap_import_decl(
                                    dm, diag, rp.pdecls[vpi_w], call_site
                                )
                                if (
                                    vpd_w in dm.variadic_param_decls
                                    and dm.arenas.decls.is_valid_id(vpd_w)
                                    and dm.arenas.decls.get_entry(
                                        vpd_w
                                    ).name_sym
                                    == msym_wv
                                ):
                                    el_is_var_pack = True
                                    break
                        case _:
                            pass
                if el_is_var_pack:
                    pl_new_w.append(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.unpacked(el_u)
                        )
                    )
                    pl_mod_w = True
                    eff_has_generic = True
                else:
                    pl_new_w.append(el_orig)
            if pl_mod_w:
                where_sub_vals[pi] = PValue.param_list_val(
                    pl_et_w,
                    dm.arenas.param_exprs.push_args(ImmSpan(pl_new_w)),
                )
    var slot_bindings = List[ParamExprId](capacity=len(rp.pdecls))
    for pi in range(len(rp.pdecls)):
        if pi < len(where_sub_vals):
            if _pvalue_has_generic_param_cached(where_sub_vals[pi], dm, cf_ctx):
                eff_has_generic = True
            slot_bindings.append(
                _pvalue_to_param_expr(dm.arenas.param_exprs, where_sub_vals[pi])
            )
        else:
            var sym_pt = dm.arenas.decls.get_signature(
                rp.pdecls[pi]
            ).type_id if dm.arenas.decls.has_signature(
                rp.pdecls[pi]
            ) else dm.arenas.types.type_type()
            slot_bindings.append(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(rp.pdecls[pi], sym_pt)
                )
            )
            eff_has_generic = True

    var w_view = dm.arenas.decls.constraints_view(ssig.where_constraints)
    var w_cids = List[ConstraintId](capacity=len(w_view))
    for wi in range(len(w_view)):
        w_cids.append(w_view[wi])

    var repl = IndexParameterReplacer.full(ImmSpan(slot_bindings))
    var sw_dmap = Dict[DeclId, ParamExprId]()
    for dpi in range(min(len(rp.pdecls), len(slot_bindings))):
        if rp.pdecls[dpi].is_valid() and slot_bindings[dpi].is_valid():
            sw_dmap[rp.pdecls[dpi]] = slot_bindings[dpi]
    var subst_cids = List[ConstraintId](capacity=len(w_cids))
    for wi in range(len(w_cids)):
        var cid = w_cids[wi]
        if dm.arenas.constraints.is_valid_id(cid):
            var cnode = dm.arenas.constraints.get(cid)
            var sp = (
                repl.replace_expr(
                    cnode.proposition,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.constraints,
                    diag,
                    call_site,
                ) if len(slot_bindings)
                > 0 else cnode.proposition
            )
            if len(sw_dmap) > 0:
                sp = _subst_decl_refs_in_pe_eval(sp, sw_dmap, dm)
            sp = resolve_mojo_source_alias_refs_in_pe_impl[H](dm, diag, sp)
            subst_cids.append(
                dm.arenas.constraints.intern(
                    sp, cnode.else_message_sym, cnode.loc
                )
            )

    var wguard = ctx.push_assumption_scope()
    var wfdepth = ctx.push_frame()
    for pi in range(len(rp.pdecls)):
        if pi < len(where_sub_vals):
            var is_self_ref_pl = False
            if case .param_list_val(_, bsp_w) = where_sub_vals[pi]:
                var bels_w = dm.arenas.param_exprs._snapshot_args(bsp_w)
                for bei_w in range(len(bels_w)):
                    var bel_w = bels_w[bei_w]
                    for _ in range(4):
                        if not bel_w.is_valid() or Int(bel_w.raw) >= len(
                            dm.arenas.param_exprs.nodes
                        ):
                            break
                        if case .value(.symbolic_param_expr(bse_w)) = (
                            dm.arenas.param_exprs.nodes[Int(bel_w.raw)]
                        ):
                            bel_w = bse_w
                            continue
                        if case .unpacked(bunp_w) = dm.arenas.param_exprs.nodes[
                            Int(bel_w.raw)
                        ]:
                            bel_w = bunp_w
                            continue
                        break
                    if bel_w.is_valid() and Int(bel_w.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(bel_w.raw)]:
                            case .param_decl_ref(bpd_w, _):
                                if bpd_w == rp.pdecls[pi]:
                                    is_self_ref_pl = True
                                    break
                            case .param_index_ref(_, bix_w, _):
                                if Int(bix_w) == pi:
                                    is_self_ref_pl = True
                                    break
                            case _:
                                pass
            if not is_self_ref_pl:
                ctx.bind_decl(rp.pdecls[pi], where_sub_vals[pi])
                var psym = dm.arenas.decls.get_entry(rp.pdecls[pi]).name_sym
                if psym != 0:
                    ctx.bind_local(psym, where_sub_vals[pi])

    var eff_allow_deferral = (
        eff_has_generic or cf_ctx.exec.in_uninstantiated_generic or has_assump
    )
    var is_mojo_src = se.source_kind == DeclOriginSource.mojo_source
    var w_tok = ctx.begin_speculative_diags()
    var out = discharge_constraint_list(
        ImmSpan(subst_cids),
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        dm.arenas.conformances,
        dm.arenas.decls,
        cf_ctx.memo.inliner,
        dm.arenas.interner,
        diag,
        call_site,
        allow_deferral=eff_allow_deferral,
    )
    if not is_mojo_src:
        var wv_err = ctx.end_speculative_diags_commit_matching(
            w_tok, diag, "where-violated"
        )
        ctx.pop_frame(wfdepth)
        ctx.pop_assumption_scope(wguard)
        return wv_err
    if (
        diag.has_record(out.emitted_diag)
        and diag.get_record(out.emitted_diag).code == "where-inconclusive"
    ):
        var self_st_w = dm.arenas.types.intern(
            TypeKind.struct_type(
                sd,
                dm.arenas.types.intern_param_slice(ImmSpan(slot_bindings)),
            )
        )
        ctx.bind_local(StringInterner.SYM_SELF_TYPE, PValue.type_val(self_st_w))
        if case .some(ast_sw) = _eval_mojo_source_decl_ast_where[H](
            sd, ssig, dm, diag, ctx, cf_ctx, call_site
        ):
            if ast_sw == TriBool.yes:
                ctx.discard_speculative_diags(w_tok, diag)
                ctx.end_speculative_diags(w_tok, diag, commit=False)
                ctx.pop_frame(wfdepth)
                ctx.pop_assumption_scope(wguard)
                return None
            if ast_sw == TriBool.no:
                ctx.discard_speculative_diags(w_tok, diag)
                ctx.end_speculative_diags(w_tok, diag, commit=False)
                var wv_sd = ctx._emit_diag(
                    diag,
                    "where-violated",
                    call_site,
                    "violated constraint(s)",
                )
                ctx.pop_frame(wfdepth)
                ctx.pop_assumption_scope(wguard)
                return wv_sd
    ctx.end_speculative_diags(w_tok, diag, commit=True)
    ctx.pop_frame(wfdepth)
    ctx.pop_assumption_scope(wguard)
    if out.emitted_diag.is_valid():
        return out.emitted_diag
    return None


def _check_type_struct_where_recursive[
    H: ComptimeEvalDispatch
](
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_site: FileSpan,
    mut visited: Set[TypeId],
) -> Optional[DiagId]:
    if not tid.is_valid():
        return None
    var work: List[Tuple[TypeId, Bool]] = [(tid, False)]
    while len(work) > 0:
        var item = work.pop()
        var cur_t = item[0]
        var post = item[1]
        if not cur_t.is_valid():
            continue
        var ct = dm.arenas.types.resolve_canonical(cur_t)
        if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
            continue
        if not post:
            if ct in visited:
                continue
            visited.add(ct)
            match dm.arenas.types.get(ct).kind:
                case .struct_type(_, pspan):
                    work.append((ct, True))
                    var pv = dm.arenas.types.param_slice_view(pspan)
                    var pi = len(pv) - 1
                    while pi >= 0:
                        var pe = pv[pi]
                        if pe.is_valid() and Int(pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(pv_node) = (
                                dm.arenas.param_exprs.nodes[Int(pe.raw)]
                            ):
                                var sub_tid = TypeId.INVALID
                                if case .type_val(t0) = pv_node:
                                    sub_tid = t0
                                elif case .singleton_val(t0) = pv_node:
                                    sub_tid = t0
                                if sub_tid.is_valid():
                                    work.append((sub_tid, False))
                        pi -= 1
                case .tuple_type(tspan):
                    var tv = dm.arenas.types.type_slice_view(tspan)
                    var ti = len(tv) - 1
                    while ti >= 0:
                        work.append((tv[ti], False))
                        ti -= 1
                case (
                    .meta_type(inner)
                    | .some_trait(inner)
                    | .pointer_type(inner, _, _)
                    | .ref_type(inner, _, _)
                    | .param_list_type(inner)
                    | .pop_array_type(_, inner)
                ):
                    work.append((inner, False))
                case .fn_type(pspan, aspan, ret_tid, _):
                    var ret_v = ret_tid
                    var aspan_v = aspan
                    work.append((ret_v, False))
                    var av = dm.arenas.types.fn_param_slice_view(aspan_v)
                    var ai = len(av) - 1
                    while ai >= 0:
                        work.append((av[ai].type_id, False))
                        ai -= 1
                    var pv = dm.arenas.types.fn_param_slice_view(pspan)
                    var pi = len(pv) - 1
                    while pi >= 0:
                        work.append((pv[pi].type_id, False))
                        pi -= 1
                case _:
                    pass
        else:
            if case .struct_type(sd, _) = dm.arenas.types.get(ct).kind:
                var sd_v = sd
                if case .some(d) = _discharge_struct_where_constraints[H](
                    sd_v, ct, dm, diag, ctx, cf_ctx, call_site
                ):
                    return d
    return None


def _check_type_ann_struct_where[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    type_expr: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_site: FileSpan,
) -> Optional[DiagId]:
    if not type_expr.is_valid():
        return None
    var tok = ctx.begin_speculative_diags()
    var tr = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        type_expr,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=False,
        is_unevaluated=True,
    )
    var wv = ctx.end_speculative_diags_commit_matching(
        tok, diag, "where-violated"
    )
    if wv:
        return wv
    if tr.kind != EvalOutcomeKind.error_poisoned:
        var tid = TypeId.INVALID
        if case .type_val(t0) = tr.value:
            tid = t0
        elif case .singleton_val(t0) = tr.value:
            tid = t0
        if tid.is_valid():
            var visited = Set[TypeId]()
            return _check_type_struct_where_recursive[H](
                tid, dm, diag, ctx, cf_ctx, call_site, visited
            )
    return None


@fieldwise_init
struct _ResolvedParamSlots(Copyable, Movable):
    var sub_vals: List[PValue]
    var all_concrete: Bool
    var all_slots_filled: Bool
    var slot_filled: List[Bool]
    var slot_arg_idx: List[Int]
    var extra_vals: List[PValue]
    var spec_key: String
    var err_diag: Optional[DiagId]


def _is_pop_float_literal_type(tid: TypeId, type_arena: TypeArena) -> Bool:
    if not tid.is_valid():
        return False
    var ct = type_arena.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(type_arena.count()):
        return False
    if case .pop_float_literal_type() = type_arena.get(ct).kind:
        return True
    return False


def _is_std_origin_type(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    var cur_tid = tid
    var steps = 0
    while steps < 8 and cur_tid.is_valid():
        var ct = dm.arenas.types.resolve_canonical(cur_tid)
        if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
            return False
        match dm.arenas.types.get(ct).kind:
            case .meta_type(inner):
                cur_tid = inner
                steps += 1
            case .generator_type(_, body, _):
                cur_tid = body
                steps += 1
            case .origin_type(_):
                return True
            case .struct_type(sd_raw, _):
                var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
                var sk = dm.arenas.std_symbols.kind_of_decl(sd)
                return (
                    StdSymbols.is_origin_kind(sk)
                    and sk != StdSymbolKind.origin_set
                )
            case _:
                return False
    return False


def _collect_referenced_param_slots(
    start_tid: TypeId,
    pdecls: List[DeclId],
    dm: DeclMaterializer,
    mut inferable: List[Bool],
    deducible_only: Bool = True,
    start_eid: ParamExprId = ParamExprId.INVALID,
):
    if (not start_tid.is_valid() and not start_eid.is_valid()) or len(
        pdecls
    ) == 0:
        return
    var decl_to_idx = Dict[DeclId, Int]()
    for pi in range(len(pdecls)):
        decl_to_idx[pdecls[pi]] = pi
    var stack = List[Tuple[UInt8, UInt16, UInt32]]()
    var seen_t = Set[Tuple[UInt16, TypeId]]()
    var seen_e = Set[Tuple[UInt16, ParamExprId]]()
    var seen_o = Set[Tuple[UInt16, OriginId]]()
    if start_tid.is_valid():
        stack.append((UInt8(0), UInt16(0), start_tid.raw))
    if start_eid.is_valid():
        stack.append((UInt8(1), UInt16(0), start_eid.raw))

    while len(stack) > 0:
        var item = stack.pop()
        var kind = item[0]
        var cur_depth = item[1]
        var raw = item[2]
        if kind == 0:
            var tid = TypeId(raw)
            if not tid.is_valid() or Int(tid.raw) >= Int(
                dm.arenas.types.count()
            ):
                continue
            var tkey = (cur_depth, tid)
            if tkey in seen_t:
                continue
            seen_t.add(tkey)
            var ctid = dm.arenas.types.resolve_canonical(tid)
            if ctid != tid and ctid.is_valid():
                stack.append((UInt8(0), cur_depth, ctid.raw))
                continue
            match dm.arenas.types.get(ctid).kind:
                case .param_decl_type(d):
                    if case .some(pi) = decl_to_idx.find(d):
                        inferable[pi] = True
                case .param_index_type(depth, idx):
                    if depth == cur_depth and Int(idx) < len(inferable):
                        inferable[Int(idx)] = True
                case .struct_type(_, pspan) | .fn_literal(_, pspan):
                    var pview = dm.arenas.types.param_slice_view(pspan)
                    for i in range(len(pview)):
                        stack.append((UInt8(1), cur_depth, pview[i].raw))
                case .tuple_type(tspan):
                    var tview = dm.arenas.types.type_slice_view(tspan)
                    for i in range(len(tview)):
                        stack.append((UInt8(0), cur_depth, tview[i].raw))
                case .some_trait(inner) | .meta_type(inner) | .param_list_type(
                    inner
                ) | .pointer_type(inner, _, _):
                    stack.append((UInt8(0), cur_depth, inner.raw))
                case .ref_type(inner, oid, _):
                    stack.append((UInt8(0), cur_depth, inner.raw))
                    stack.append((UInt8(2), cur_depth, oid.raw))
                case .ref_pack(eid, oid, _):
                    stack.append((UInt8(1), cur_depth, eid.raw))
                    stack.append((UInt8(2), cur_depth, oid.raw))
                case .type_projection(base, _, idx_e):
                    if not deducible_only:
                        stack.append((UInt8(0), cur_depth, base.raw))
                        stack.append((UInt8(1), cur_depth, idx_e.raw))
                case .fn_type(pspan, aspan, ret_tid, meta_idx):
                    var next_depth = cur_depth + UInt16(1)
                    stack.append((UInt8(0), next_depth, ret_tid.raw))
                    var err_tid = dm.arenas.types.fn_metadata(
                        meta_idx
                    ).error_type
                    if err_tid.is_valid():
                        stack.append((UInt8(0), next_depth, err_tid.raw))
                    if not deducible_only:
                        var pv = dm.arenas.types.fn_param_slice_view(pspan)
                        for i in range(len(pv)):
                            stack.append(
                                (UInt8(0), next_depth, pv[i].type_id.raw)
                            )
                            if pv[i].default_expr.is_valid():
                                stack.append(
                                    (
                                        UInt8(1),
                                        next_depth,
                                        pv[i].default_expr.raw,
                                    )
                                )
                    var av = dm.arenas.types.fn_param_slice_view(aspan)
                    for i in range(len(av)):
                        stack.append((UInt8(0), next_depth, av[i].type_id.raw))
                        if not deducible_only and av[i].default_expr.is_valid():
                            stack.append(
                                (UInt8(1), next_depth, av[i].default_expr.raw)
                            )
                case .generator_type(pspan, body_tid, _):
                    var next_depth = cur_depth + (
                        UInt16(1) if not pspan.is_empty() else UInt16(0)
                    )
                    stack.append((UInt8(0), next_depth, body_tid.raw))
                    if not deducible_only:
                        var pv = dm.arenas.types.fn_param_slice_view(pspan)
                        for i in range(len(pv)):
                            stack.append(
                                (UInt8(0), next_depth, pv[i].type_id.raw)
                            )
                case .simd_type(dt_e, sz_e):
                    stack.append((UInt8(1), cur_depth, dt_e.raw))
                    stack.append((UInt8(1), cur_depth, sz_e.raw))
                case .variant_type(e) | .untagged_union_type(
                    e
                ) | .pop_union_type(e):
                    stack.append((UInt8(1), cur_depth, e.raw))
                case .pop_array_type(sz_e, elt_tid):
                    stack.append((UInt8(1), cur_depth, sz_e.raw))
                    stack.append((UInt8(0), cur_depth, elt_tid.raw))
                case .kgen_struct_type(e0, e1, e2, _):
                    if not deducible_only:
                        stack.append((UInt8(1), cur_depth, e0.raw))
                        stack.append((UInt8(1), cur_depth, e1.raw))
                        stack.append((UInt8(1), cur_depth, e2.raw))
                case .origin_type(om):
                    if case .parametric(pe) = om:
                        stack.append((UInt8(1), cur_depth, pe.raw))
                case _:
                    pass
        elif kind == 1:
            var eid = ParamExprId(raw)
            if not eid.is_valid() or Int(eid.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            var ekey = (cur_depth, eid)
            if ekey in seen_e:
                continue
            seen_e.add(ekey)
            match dm.arenas.param_exprs.nodes[Int(eid.raw)]:
                case .param_decl_ref(d, _):
                    if case .some(pi) = decl_to_idx.find(d):
                        inferable[pi] = True
                case .param_index_ref(depth, idx, _):
                    if depth == cur_depth and Int(idx) < len(inferable):
                        inferable[Int(idx)] = True
                case .value(pv):
                    match pv:
                        case .type_val(it) | .singleton_val(it):
                            stack.append((UInt8(0), cur_depth, it.raw))
                        case .origin_val(io):
                            stack.append((UInt8(2), cur_depth, io.raw))
                        case .symbolic_param_expr(se):
                            stack.append((UInt8(1), cur_depth, se.raw))
                        case .struct_val(st, fspan) | .enum_val(st, _, fspan):
                            stack.append((UInt8(0), cur_depth, st.raw))
                            var fv = dm.arenas.param_exprs.args_view(fspan)
                            for i in range(len(fv)):
                                stack.append((UInt8(1), cur_depth, fv[i].raw))
                        case .param_list_val(lt, espan) | .simd_val(espan, lt):
                            stack.append((UInt8(0), cur_depth, lt.raw))
                            var ev = dm.arenas.param_exprs.args_view(espan)
                            for i in range(len(ev)):
                                stack.append((UInt8(1), cur_depth, ev[i].raw))
                        case _:
                            pass
                case .quote_node(inner) | .origin_set_union(inner) | .unpacked(
                    inner
                ):
                    stack.append((UInt8(1), cur_depth, inner.raw))
                case .param_list_size(inner):
                    if not deducible_only:
                        stack.append((UInt8(1), cur_depth, inner.raw))
                case .param_op(_, args_span, res_tid) | .param_list_concat(
                    args_span, res_tid
                ):
                    if not deducible_only:
                        stack.append((UInt8(0), cur_depth, res_tid.raw))
                        var av = dm.arenas.param_exprs.args_view(args_span)
                        for i in range(len(av)):
                            stack.append((UInt8(1), cur_depth, av[i].raw))
                case .param_identical(args_span):
                    if not deducible_only:
                        var av = dm.arenas.param_exprs.args_view(args_span)
                        for i in range(len(av)):
                            stack.append((UInt8(1), cur_depth, av[i].raw))
                case .apply(fn_e, args_span, res_tid):
                    if not deducible_only:
                        stack.append((UInt8(1), cur_depth, fn_e.raw))
                        stack.append((UInt8(0), cur_depth, res_tid.raw))
                        var av = dm.arenas.param_exprs.args_view(args_span)
                        for i in range(len(av)):
                            stack.append((UInt8(1), cur_depth, av[i].raw))
                case .struct_extract(base, _, res_tid) | .struct_extract_named(
                    base, _, res_tid
                ):
                    if not deducible_only:
                        stack.append((UInt8(1), cur_depth, base.raw))
                        stack.append((UInt8(0), cur_depth, res_tid.raw))
                case .param_list_get(a, b, res_tid) | .param_list_tabulate(
                    a, b, res_tid
                ):
                    if not deducible_only:
                        stack.append((UInt8(1), cur_depth, a.raw))
                        stack.append((UInt8(1), cur_depth, b.raw))
                        stack.append((UInt8(0), cur_depth, res_tid.raw))
                case .param_list_reduce(a, b, c, res_tid):
                    if not deducible_only:
                        stack.append((UInt8(1), cur_depth, a.raw))
                        stack.append((UInt8(1), cur_depth, b.raw))
                        stack.append((UInt8(1), cur_depth, c.raw))
                        stack.append((UInt8(0), cur_depth, res_tid.raw))
                case .type_conforms_to_trait(tgt, _) | .upcast(
                    tgt, _
                ) | .downcast(tgt, _) | .is_refined_type(tgt, _):
                    if not deducible_only:
                        stack.append((UInt8(1), cur_depth, tgt.raw))
                case .type_param(t0, t1):
                    stack.append((UInt8(0), cur_depth, t0.raw))
                    stack.append((UInt8(0), cur_depth, t1.raw))
                case .origin_eq(o0, o1):
                    if not deducible_only:
                        stack.append((UInt8(2), cur_depth, o0.raw))
                        stack.append((UInt8(2), cur_depth, o1.raw))
                case .get_witness(base, _, _, res_tid):
                    if not deducible_only:
                        stack.append((UInt8(1), cur_depth, base.raw))
                        stack.append((UInt8(0), cur_depth, res_tid.raw))
                case .reflect_query(_, tgt, _, aux_e, res_tid):
                    if not deducible_only:
                        stack.append((UInt8(1), cur_depth, tgt.raw))
                        if aux_e.is_valid():
                            stack.append((UInt8(1), cur_depth, aux_e.raw))
                        stack.append((UInt8(0), cur_depth, res_tid.raw))
                case .bind_params(base, s0, s1):
                    if not deducible_only:
                        stack.append((UInt8(1), cur_depth, base.raw))
                        var v0 = dm.arenas.param_exprs.args_view(s0)
                        for i in range(len(v0)):
                            stack.append((UInt8(1), cur_depth, v0[i].raw))
                        var v1 = dm.arenas.param_exprs.args_view(s1)
                        for i in range(len(v1)):
                            stack.append((UInt8(1), cur_depth, v1[i].raw))
        else:
            var oid = OriginId(raw)
            if not oid.is_valid() or Int(oid.raw) >= Int(
                dm.arenas.origins.count()
            ):
                continue
            var okey = (cur_depth, oid)
            if okey in seen_o:
                continue
            seen_o.add(okey)
            if case .parametric(pe) = dm.arenas.origins.mutability_of(oid):
                stack.append((UInt8(1), cur_depth, pe.raw))
            match dm.arenas.origins.get(oid):
                case .param_decl_ref(d, _):
                    if case .some(pi) = decl_to_idx.find(d):
                        inferable[pi] = True
                case .param_index_ref(depth, idx, _):
                    if depth == cur_depth and Int(idx) < len(inferable):
                        inferable[Int(idx)] = True
                case .origin_mut_cast(_, inner) | .origin_subtree(
                    inner, _
                ) | .origin_field(inner, _, _, _) | .interior_origin(
                    inner, _, _
                ):
                    stack.append((UInt8(2), cur_depth, inner.raw))
                case .origin_element(inner, idx_pe, _):
                    stack.append((UInt8(2), cur_depth, inner.raw))
                    if idx_pe.is_valid():
                        stack.append((UInt8(1), cur_depth, idx_pe.raw))
                case .witness_origin(bt, _, _, _):
                    if bt.is_valid():
                        stack.append((UInt8(0), cur_depth, bt.raw))
                case .origin_union(span, _):
                    var uv = span.view(
                        ImmSpan(dm.arenas.origins._union_id_pool)
                    )
                    for i in range(len(uv)):
                        stack.append((UInt8(2), cur_depth, uv[i].raw))
                case _:
                    pass


def _collect_ast_expr_referenced_param_slots(
    ast: FileAstArena,
    root_expr: ExprId,
    pdecls: List[DeclId],
    dm: DeclMaterializer,
    mut referenced: List[Bool],
    deducible_only: Bool = False,
):
    if not root_expr.is_valid() or len(pdecls) == 0:
        return
    var sym_to_idx = Dict[UInt32, Int]()
    for pi in range(len(pdecls)):
        var sym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
        if sym != 0:
            sym_to_idx[sym] = pi
    var stack = List[ExprId]()
    stack.append(root_expr)
    var steps = 0
    while len(stack) > 0 and steps < 512:
        steps += 1
        var e = stack.pop()
        if not e.is_valid():
            continue
        match ast.get_expr(e).kind:
            case .decl_ref(sym, _):
                if case .some(pi) = sym_to_idx.find(sym):
                    referenced[pi] = True
            case .paren(inner):
                stack.append(inner)
            case .unary_op(uop, inner):
                if not deducible_only or uop == AstUnaryOp.unpack_star:
                    stack.append(inner)
            case .binary_op(_, lhs, rhs):
                if not deducible_only:
                    stack.append(lhs)
                    stack.append(rhs)
            case .if_else(c, t, f):
                if not deducible_only:
                    stack.append(c)
                    stack.append(t)
                    stack.append(f)
            case .attr_ref(base, _, _):
                if not deducible_only:
                    stack.append(base)
            case .subscript(base, args_span):
                stack.append(base)
                var av = ast.view_call_args(args_span)
                for i in range(len(av)):
                    stack.append(av[i].value)
            case .call(base, args_span):
                if not deducible_only:
                    stack.append(base)
                    var av = ast.view_call_args(args_span)
                    for i in range(len(av)):
                        stack.append(av[i].value)
            case .tuple_lit(espan):
                var ev = ast.view_expr_ids(espan)
                for i in range(len(ev)):
                    stack.append(ev[i])
            case .list_lit(espan) | .chained_cmp(espan, _):
                if not deducible_only:
                    var ev = ast.view_expr_ids(espan)
                    for i in range(len(ev)):
                        stack.append(ev[i])
            case .dict_lit(dspan) | .set_init_lit(dspan):
                if not deducible_only:
                    var dv = ast.view_dict_entries(dspan)
                    for i in range(len(dv)):
                        stack.append(dv[i].key)
                        stack.append(dv[i].value)
            case .magic_call(_, args_span):
                if not deducible_only:
                    var av = ast.view_call_args(args_span)
                    for i in range(len(av)):
                        stack.append(av[i].value)
            case _:
                pass


def _eval_ast_param_default_expr[
    H: ComptimeEvalDispatch
](
    target_decl: DeclId,
    pi: Int,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_span: FileSpan,
    param_type_id: TypeId = TypeId.INVALID,
) -> Optional[EvalResult]:
    if not dm.arenas.decls.is_valid_id(target_decl):
        return None
    var fe = dm.arenas.decls.get_entry(target_decl).copy()
    if fe.source_kind != DeclOriginSource.mojo_source:
        return None
    var ref_opt = dm.decl_ast_ref.get(target_decl)
    if not ref_opt:
        return None
    var ri = ref_opt.value()
    var fid = ri[0]
    var sid = ri[1]
    if not dm.files.has_file(fid):
        return None
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    var sk = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
    var def_expr = ExprId.INVALID
    if case .def_decl(dd_idx) = sk:
        var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
        var pv = dm.files.asts[Int(ast_idx)].view_params(dd.sig.params)
        if pi >= 0 and pi < len(pv) and pv[pi].default_expr.is_valid():
            def_expr = pv[pi].default_expr
    elif case .type_decl(td_idx) = sk:
        var td = dm.files.asts[Int(ast_idx)].get_type_decl(td_idx)
        var pv = dm.files.asts[Int(ast_idx)].view_params(td.params)
        if pi >= 0 and pi < len(pv) and pv[pi].default_expr.is_valid():
            def_expr = pv[pi].default_expr
    elif case .comptime_decl(cd_idx) = sk:
        var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
        var pv = dm.files.asts[Int(ast_idx)].view_params(cd.params)
        if pi >= 0 and pi < len(pv) and pv[pi].default_expr.is_valid():
            def_expr = pv[pi].default_expr
    if not def_expr.is_valid():
        return None
    var def_u = dm.files.asts[Int(ast_idx)].unwrap_parens(def_expr)
    if def_u.is_valid() and param_type_id.is_valid():
        if case .inferred_attr_ref(msym_d, _) = (
            dm.files.asts[Int(ast_idx)].get_expr(def_u).kind
        ):
            var msym_dv = msym_d
            var pt_c = dm.arenas.types.resolve_canonical(param_type_id)
            if pt_c.is_valid() and Int(pt_c.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(psd_r, _) = dm.arenas.types.get(pt_c).kind:
                    var psd_rv = psd_r
                    var psd = _unwrap_import_decl(dm, diag, psd_rv, call_span)
                    if dm.arenas.decls.is_valid_id(psd):
                        if not dm.arenas.decls.has_signature(
                            psd
                        ) and not dm.active_decls.contains(psd):
                            try:
                                _ = dm.resolve_decl_signature(
                                    diag, psd, call_span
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
                                        dm, diag, mhits[0], call_span
                                    )
                                    if dm.arenas.decls.is_valid_id(md_d):
                                        var mk_d = dm.arenas.decls.get_entry(
                                            md_d
                                        ).kind
                                        if mk_d == DeclKind.alias_decl:
                                            return H.eval_alias_decl_value(
                                                md_d,
                                                dm,
                                                diag,
                                                ctx,
                                                cf_ctx,
                                                call_span,
                                                bind_result=True,
                                            )
                                        elif mk_d == DeclKind.enum_case_decl:
                                            return EvalResult.ok(
                                                PValue.enum_val(
                                                    pt_c, 0, SliceSpan.EMPTY
                                                )
                                            )
    var def_scope = fe.scope
    if dm.arenas.decls.has_signature(target_decl):
        var ms = dm.arenas.decls.get_signature(target_decl).members_scope
        if ms.is_valid():
            def_scope = ms
    var sv_hdr_def = dm.active_struct_header_decl
    if (
        fe.kind == DeclKind.struct_decl
        or fe.kind == DeclKind.enum_decl
        or fe.kind == DeclKind.union_decl
    ):
        dm.active_struct_header_decl = target_decl
    var res = H.eval_comptime_ast_expr(
        fid,
        ast_idx,
        def_expr,
        def_scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=True,
    )
    dm.active_struct_header_decl = sv_hdr_def
    _ = call_span
    return Optional(res^)


def _resolve_param_slots_core[
    H: ComptimeEvalDispatch
](
    target_decl: DeclId,
    pdecls: List[DeclId],
    p_specs: List[FnParamSpec],
    explicit_args: List[Tuple[UInt32, PValue]],
    allow_infer_from_call: Bool,
    enforce_pos_arity: Bool,
    enforce_kw_names: Bool,
    is_struct_sub: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_span: FileSpan,
    inferable_slots: List[Bool] = List[Bool](),
    defer_trailing_defaults: Bool = False,
    deduce_infer_only: Bool = False,
) -> _ResolvedParamSlots:
    var n_params = len(pdecls)
    var sub_vals = List[PValue](capacity=n_params)
    var slot_filled = List[Bool](capacity=n_params)
    var slot_arg_idx = List[Int](capacity=n_params)
    for _ in range(n_params):
        sub_vals.append(PValue.none_val())
        slot_filled.append(False)
        slot_arg_idx.append(-1)
    var all_concrete = True
    var extra_vals = List[PValue]()

    # Step 1: Separate positional operands and keyword operands; reject duplicate keywords and positional/... after ...
    var pos_vals = List[Tuple[Int, PValue]]()
    var kw_list = List[Tuple[UInt32, PValue, Int]]()
    var kw_map = Dict[UInt32, Tuple[PValue, Int]]()
    var seen_ellipsis = False
    for ei in range(len(explicit_args)):
        var kw = explicit_args[ei][0]
        var pv = explicit_args[ei][1]
        if kw == 0:
            if seen_ellipsis:
                var did = ctx._emit_diag(
                    diag,
                    "param-pos-after-ellipsis",
                    call_span,
                    "parameter after '...' must be passed by keyword",
                )
                return _ResolvedParamSlots(
                    sub_vals^,
                    False,
                    False,
                    slot_filled^,
                    slot_arg_idx^,
                    extra_vals^,
                    String(""),
                    did,
                )
            if case .ellipsis_val() = pv:
                seen_ellipsis = True
            else:
                pos_vals.append((ei, pv))
        else:
            if kw in kw_map:
                var kw_name = String(dm.arenas.interner.resolve_ref(kw))
                var did = ctx._emit_diag(
                    diag,
                    "duplicate-keyword-param",
                    call_span,
                    "keyword parameter '" + kw_name + "' was already specified",
                )
                return _ResolvedParamSlots(
                    sub_vals^,
                    False,
                    False,
                    slot_filled^,
                    slot_arg_idx^,
                    extra_vals^,
                    String(""),
                    did,
                )
            kw_map[kw] = (pv, ei)
            kw_list.append((kw, pv, ei))

    # Step 2: Assign operands to parameter slots following Mojo CallOperands::assignToPogs
    var pos_cursor = 0
    var kw_consumed = Set[UInt32]()
    for pi in range(n_params):
        var p_pk = (
            p_specs[pi].passing if pi < len(p_specs) else PassingKind.pos_or_kw
        )
        if p_pk == PassingKind.implicit:
            continue
        var is_var_p = (
            p_pk == PassingKind.variadic_types
            or p_pk == PassingKind.variadic_vals
        )
        if (
            not is_var_p
            and (p_pk == PassingKind.pos_only or p_pk == PassingKind.pos_or_kw)
            and pi > 0
            and pi < len(p_specs)
            and p_specs[pi - 1].passing == PassingKind.infer_only
            and p_specs[pi - 1].name_sym != 0
            and p_specs[pi].name_sym != 0
        ):
            var prev_nm_v = dm.arenas.interner.resolve_ref(
                p_specs[pi - 1].name_sym
            )
            var cur_nm_v = dm.arenas.interner.resolve_ref(p_specs[pi].name_sym)
            if String(cur_nm_v, ".values") in prev_nm_v:
                is_var_p = True
        if is_var_p:
            if pos_cursor < len(pos_vals):
                var first_ei = pos_vals[pos_cursor][0]
                var var_pes = List[ParamExprId]()
                while pos_cursor < len(pos_vals):
                    var vp_v = pos_vals[pos_cursor][1]
                    if not is_struct_sub and not _pvalue_is_concrete(vp_v, dm):
                        all_concrete = False
                    if case .param_list_val(_, vp_sp) = vp_v:
                        var vp_els = dm.arenas.param_exprs._snapshot_args(vp_sp)
                        for vpi2 in range(len(vp_els)):
                            var_pes.append(vp_els[vpi2])
                        extra_vals.append(vp_v)
                        pos_cursor += 1
                        continue
                    if case .symbolic_param_expr(vp_spe) = vp_v:
                        if vp_spe.is_valid() and Int(vp_spe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            var vp_is_pack = False
                            match dm.arenas.param_exprs.nodes[Int(vp_spe.raw)]:
                                case .unpacked(_):
                                    var_pes.append(vp_spe)
                                    vp_is_pack = True
                                case .param_decl_ref(vp_pd, vp_pt):
                                    var vp_is_pl_t = (
                                        vp_pd in dm.variadic_param_decls
                                    )
                                    if not vp_is_pl_t:
                                        var vp_ptc = (
                                            dm.arenas.types.resolve_canonical(
                                                vp_pt
                                            )
                                        )
                                        if vp_ptc.is_valid() and Int(
                                            vp_ptc.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .param_list_type(_) = (
                                                dm.arenas.types.get(vp_ptc).kind
                                            ):
                                                vp_is_pl_t = True
                                    if vp_is_pl_t:
                                        var_pes.append(
                                            dm.arenas.param_exprs.intern(
                                                ParamExprNode.unpacked(vp_spe)
                                            )
                                        )
                                        vp_is_pack = True
                                case .param_index_ref(_, _, vp_pt):
                                    var vp_ptc = (
                                        dm.arenas.types.resolve_canonical(vp_pt)
                                    )
                                    if vp_ptc.is_valid() and Int(
                                        vp_ptc.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .param_list_type(_) = (
                                            dm.arenas.types.get(vp_ptc).kind
                                        ):
                                            var_pes.append(
                                                dm.arenas.param_exprs.intern(
                                                    ParamExprNode.unpacked(
                                                        vp_spe
                                                    )
                                                )
                                            )
                                            vp_is_pack = True
                                case _:
                                    pass
                            if vp_is_pack:
                                extra_vals.append(vp_v)
                                pos_cursor += 1
                                continue
                    var tl_sv_tid = TypeId.INVALID
                    match vp_v:
                        case .struct_val(t_tl, _) | .type_val(
                            t_tl
                        ) | .singleton_val(t_tl):
                            tl_sv_tid = t_tl
                        case _:
                            pass
                    if tl_sv_tid.is_valid():
                        var tlc = dm.arenas.types.resolve_canonical(tl_sv_tid)
                        if tlc.is_valid() and Int(tlc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(tl_sd_r, tl_psp) = (
                                dm.arenas.types.get(tlc).kind
                            ):
                                var tl_sd_rv = tl_sd_r
                                var tl_psp_v = tl_psp
                                var tl_sd = _unwrap_import_decl(
                                    dm, diag, tl_sd_rv, call_span
                                )
                                var tl_sk = dm.arenas.std_symbols.kind_of_decl(
                                    tl_sd
                                )
                                var is_tl_or_pl = (
                                    tl_sk == StdSymbolKind.type_list
                                    or tl_sk == StdSymbolKind.parameter_list
                                )
                                if is_tl_or_pl:
                                    var tl_pv = (
                                        dm.arenas.types.param_slice_view(
                                            tl_psp_v
                                        )
                                    )
                                    var tl_vpe = tl_pv[1] if len(
                                        tl_pv
                                    ) >= 2 else (
                                        tl_pv[0] if len(tl_pv)
                                        == 1 else ParamExprId.INVALID
                                    )
                                    if tl_vpe.is_valid() and Int(
                                        tl_vpe.raw
                                    ) < len(dm.arenas.param_exprs.nodes):
                                        if case .value(
                                            .param_list_val(_, tl_sp2)
                                        ) = dm.arenas.param_exprs.nodes[
                                            Int(tl_vpe.raw)
                                        ]:
                                            var tl_els2 = dm.arenas.param_exprs._snapshot_args(
                                                tl_sp2
                                            )
                                            for vpi3 in range(len(tl_els2)):
                                                var_pes.append(tl_els2[vpi3])
                                            extra_vals.append(vp_v)
                                            pos_cursor += 1
                                            continue
                                        if case .unpacked(_) = (
                                            dm.arenas.param_exprs.nodes[
                                                Int(tl_vpe.raw)
                                            ]
                                        ):
                                            var_pes.append(tl_vpe)
                                        else:
                                            var_pes.append(
                                                dm.arenas.param_exprs.intern(
                                                    ParamExprNode.unpacked(
                                                        tl_vpe
                                                    )
                                                )
                                            )
                                        extra_vals.append(vp_v)
                                        pos_cursor += 1
                                        continue
                    var_pes.append(
                        _pvalue_to_param_expr(dm.arenas.param_exprs, vp_v)
                    )
                    extra_vals.append(vp_v)
                    pos_cursor += 1
                slot_filled[pi] = True
                slot_arg_idx[pi] = first_ei
                sub_vals[pi] = PValue.param_list_val(
                    dm.arenas.types.type_type(),
                    dm.arenas.param_exprs.push_args(ImmSpan(var_pes)),
                )
        elif pos_cursor < len(pos_vals) and (
            p_pk == PassingKind.pos_only or p_pk == PassingKind.pos_or_kw
        ):
            var arg_ei = pos_vals[pos_cursor][0]
            var pv = pos_vals[pos_cursor][1]
            pos_cursor += 1
            slot_filled[pi] = True
            slot_arg_idx[pi] = arg_ei
            sub_vals[pi] = pv
            if not is_struct_sub and not _pvalue_is_concrete(pv, dm):
                all_concrete = False
        elif p_pk != PassingKind.pos_only:
            var decl_sym = (
                dm.arenas.decls.get_entry(pdecls[pi])
                .name_sym if pdecls[pi]
                .is_valid() else UInt32(0)
            )
            var spec_sym = p_specs[pi].name_sym if pi < len(
                p_specs
            ) else UInt32(0)
            var matched_kw = UInt32(0)
            if decl_sym != 0 and decl_sym in kw_map:
                matched_kw = decl_sym
            elif spec_sym != 0 and spec_sym in kw_map:
                matched_kw = spec_sym
            if matched_kw != 0:
                if case .some(kw_entry) = kw_map.find(matched_kw):
                    var kw_pv = kw_entry[0]
                    var kw_ei = kw_entry[1]
                    slot_filled[pi] = True
                    slot_arg_idx[pi] = kw_ei
                    sub_vals[pi] = kw_pv
                    kw_consumed.add(matched_kw)
                    if not is_struct_sub and not _pvalue_is_concrete(kw_pv, dm):
                        all_concrete = False

    # Step 3: Check leftover positional and keyword operands
    while pos_cursor < len(pos_vals):
        if enforce_pos_arity:
            var did = ctx._emit_diag(
                diag,
                "invalid-param-args",
                call_span,
                "too many positional parameter arguments",
            )
            return _ResolvedParamSlots(
                sub_vals^,
                False,
                False,
                slot_filled^,
                slot_arg_idx^,
                extra_vals^,
                String(""),
                did,
            )
        var epv = pos_vals[pos_cursor][1]
        extra_vals.append(epv)
        if not is_struct_sub and not _pvalue_is_concrete(epv, dm):
            all_concrete = False
        pos_cursor += 1

    for ki in range(len(kw_list)):
        var kw = kw_list[ki][0]
        if kw in kw_consumed:
            continue
        var dup_slot = False
        for pi in range(n_params):
            var p_pk = (
                p_specs[pi].passing if pi
                < len(p_specs) else PassingKind.pos_or_kw
            )
            if p_pk == PassingKind.pos_only or p_pk == PassingKind.implicit:
                continue
            var decl_sym = (
                dm.arenas.decls.get_entry(pdecls[pi])
                .name_sym if pdecls[pi]
                .is_valid() else UInt32(0)
            )
            var spec_sym = p_specs[pi].name_sym if pi < len(
                p_specs
            ) else UInt32(0)
            if (decl_sym == kw or spec_sym == kw) and slot_filled[pi]:
                dup_slot = True
                break
        if dup_slot:
            var kw_name = String(dm.arenas.interner.resolve_ref(kw))
            var did = ctx._emit_diag(
                diag,
                "duplicate-keyword-param",
                call_span,
                "keyword parameter '" + kw_name + "' was already specified",
            )
            return _ResolvedParamSlots(
                sub_vals^,
                False,
                False,
                slot_filled^,
                slot_arg_idx^,
                extra_vals^,
                String(""),
                did,
            )
        if enforce_kw_names:
            var kw_name = String(dm.arenas.interner.resolve_ref(kw))
            var did = ctx._emit_diag(
                diag,
                "unexpected-keyword-param",
                call_span,
                "unexpected keyword parameter '" + kw_name + "'",
            )
            return _ResolvedParamSlots(
                sub_vals^,
                False,
                False,
                slot_filled^,
                slot_arg_idx^,
                extra_vals^,
                String(""),
                did,
            )
        all_concrete = False

    for pi_o in range(min(n_params, len(sub_vals))):
        if pi_o >= len(slot_filled) or not slot_filled[pi_o]:
            continue
        sub_vals[pi_o] = narrow_mut_origin_pval_for_imm_param(
            sub_vals[pi_o], p_specs[pi_o].type_id, dm
        )

    if deduce_infer_only and n_params > 0:
        if case .some(ded_err) = deduce_infer_only_struct_slots(
            pdecls, p_specs, slot_filled, sub_vals, dm, diag, call_span
        ):
            var did_ded = ctx._emit_diag(
                diag, "type-mismatch", call_span, ded_err
            )
            return _ResolvedParamSlots(
                sub_vals^,
                False,
                False,
                slot_filled^,
                slot_arg_idx^,
                extra_vals^,
                String(""),
                did_ded,
            )

    # Step 4: Fill defaults & validate missing required parameters
    if n_params > 0:
        var def_fdepth = ctx.push_frame()
        var slot_exprs = List[ParamExprId](capacity=n_params)
        for pi in range(n_params):
            if slot_filled[pi]:
                if pdecls[pi].is_valid():
                    ctx.bind_decl(pdecls[pi], sub_vals[pi])
                    var psym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
                    if psym != 0:
                        ctx.bind_local(psym, sub_vals[pi])
                elif pi < len(p_specs) and p_specs[pi].name_sym != 0:
                    ctx.bind_local(p_specs[pi].name_sym, sub_vals[pi])
                slot_exprs.append(
                    _pvalue_to_param_expr(dm.arenas.param_exprs, sub_vals[pi])
                )
            else:
                slot_exprs.append(ParamExprId.INVALID)

        for pi in range(n_params):
            if slot_filled[pi]:
                continue
            var p_pk = (
                p_specs[pi].passing if pi
                < len(p_specs) else PassingKind.pos_or_kw
            )
            var is_var_p = (
                p_pk == PassingKind.variadic_types
                or p_pk == PassingKind.variadic_vals
            )
            if (
                pi < len(p_specs)
                and p_specs[pi].has_default
                and not (is_struct_sub and defer_trailing_defaults)
            ):
                if p_specs[pi].default_expr.is_valid():
                    var def_pe = normalize_mojo_source_default_string_pe_impl[
                        H
                    ](dm, diag, target_decl, p_specs[pi].default_expr)
                    var repl = IndexParameterReplacer.full(ImmSpan(slot_exprs))
                    def_pe = repl.replace_expr(
                        def_pe,
                        dm.arenas.param_exprs,
                        dm.arenas.types,
                        dm.arenas.origins,
                        dm.arenas.constraints,
                        diag,
                        call_span,
                    )
                    var def_dmap = Dict[DeclId, ParamExprId]()
                    for dpi in range(min(len(pdecls), len(slot_exprs))):
                        if (
                            pdecls[dpi].is_valid()
                            and slot_exprs[dpi].is_valid()
                        ):
                            def_dmap[pdecls[dpi]] = slot_exprs[dpi]
                    if len(def_dmap) > 0:
                        def_pe = _subst_decl_refs_in_pe_eval(
                            def_pe, def_dmap, dm
                        )
                    def_pe = resolve_mojo_source_alias_refs_in_pe_impl[H](
                        dm, diag, def_pe
                    )
                    var dr = eval_param_expr_with_inliner(
                        def_pe,
                        ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        cf_ctx.memo.inliner,
                        diag,
                        call_span,
                        emit_div_zero_error=True,
                    )
                    if (
                        dm.arenas.decls.is_valid_id(target_decl)
                        and dm.arenas.decls.get_entry(target_decl).source_kind
                        == DeclOriginSource.mojo_source
                        and dr.kind != EvalOutcomeKind.error_poisoned
                    ):
                        var is_sym_def = False
                        if case .symbolic_param_expr(spe_def) = dr.value:
                            if spe_def.is_valid() and Int(spe_def.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(spe_def.raw)
                                ]:
                                    case .param_index_ref(
                                        _, _, _
                                    ) | .struct_extract_named(_, _, _):
                                        is_sym_def = True
                                    case _:
                                        pass
                        if is_sym_def:
                            var prev_opq_d = cf_ctx.exec.next_opaque_fallback_id
                            if case .some(dr2) = _eval_ast_param_default_expr[
                                H
                            ](
                                target_decl,
                                pi,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                call_span,
                                param_type_id=p_specs[pi].type_id,
                            ):
                                if (
                                    dr2.kind != EvalOutcomeKind.error_poisoned
                                    and (
                                        cf_ctx.exec.next_opaque_fallback_id
                                        == prev_opq_d
                                        or _pvalue_has_generic_param(
                                            dr2.value, dm
                                        )
                                    )
                                ):
                                    dr = dr2.copy()
                    if dr.kind == EvalOutcomeKind.error_poisoned:
                        ctx.pop_frame(def_fdepth)
                        return _ResolvedParamSlots(
                            sub_vals^,
                            False,
                            False,
                            slot_filled^,
                            slot_arg_idx^,
                            extra_vals^,
                            String(""),
                            _eval_diag_id(dr),
                        )
                    if not is_struct_sub and not _pvalue_is_concrete(
                        dr.value, dm
                    ):
                        all_concrete = False
                    sub_vals[pi] = dr.value
                    slot_filled[pi] = True
                    slot_exprs[pi] = _pvalue_to_param_expr(
                        dm.arenas.param_exprs, dr.value
                    )
                    if pdecls[pi].is_valid():
                        ctx.bind_decl(pdecls[pi], dr.value)
                        var psym = dm.arenas.decls.get_entry(
                            pdecls[pi]
                        ).name_sym
                        if psym != 0:
                            ctx.bind_local(psym, dr.value)
                    elif pi < len(p_specs) and p_specs[pi].name_sym != 0:
                        ctx.bind_local(p_specs[pi].name_sym, dr.value)
                else:
                    var prev_opq = cf_ctx.exec.next_opaque_fallback_id
                    if case .some(dr) = _eval_ast_param_default_expr[H](
                        target_decl,
                        pi,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        call_span,
                        param_type_id=p_specs[pi].type_id,
                    ):
                        if dr.kind == EvalOutcomeKind.error_poisoned:
                            ctx.pop_frame(def_fdepth)
                            return _ResolvedParamSlots(
                                sub_vals^,
                                False,
                                False,
                                slot_filled^,
                                slot_arg_idx^,
                                extra_vals^,
                                String(""),
                                _eval_diag_id(dr),
                            )
                        if (
                            cf_ctx.exec.next_opaque_fallback_id == prev_opq
                            or _pvalue_has_generic_param(dr.value, dm)
                        ):
                            if not is_struct_sub and not _pvalue_is_concrete(
                                dr.value, dm
                            ):
                                all_concrete = False
                            sub_vals[pi] = dr.value
                            slot_filled[pi] = True
                            slot_exprs[pi] = _pvalue_to_param_expr(
                                dm.arenas.param_exprs, dr.value
                            )
                            if pdecls[pi].is_valid():
                                ctx.bind_decl(pdecls[pi], dr.value)
                                var psym = dm.arenas.decls.get_entry(
                                    pdecls[pi]
                                ).name_sym
                                if psym != 0:
                                    ctx.bind_local(psym, dr.value)
                            elif (
                                pi < len(p_specs) and p_specs[pi].name_sym != 0
                            ):
                                ctx.bind_local(p_specs[pi].name_sym, dr.value)
                        else:
                            all_concrete = False
                    else:
                        all_concrete = False
            elif (
                is_var_p
                and not (is_struct_sub and defer_trailing_defaults)
                and not (pi < len(inferable_slots) and inferable_slots[pi])
            ):
                sub_vals[pi] = PValue.param_list_val(
                    dm.arenas.types.type_type(), SliceSpan.EMPTY
                )
                slot_filled[pi] = True
                slot_exprs[pi] = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, sub_vals[pi]
                )
                if pdecls[pi].is_valid():
                    ctx.bind_decl(pdecls[pi], sub_vals[pi])
                    var psym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
                    if psym != 0:
                        ctx.bind_local(psym, sub_vals[pi])
                elif pi < len(p_specs) and p_specs[pi].name_sym != 0:
                    ctx.bind_local(p_specs[pi].name_sym, sub_vals[pi])
            else:
                var slot_inferable = (
                    inferable_slots[pi] if pi
                    < len(inferable_slots) else allow_infer_from_call
                )
                if (
                    not slot_inferable
                    and enforce_pos_arity
                    and p_pk != PassingKind.implicit
                    and (not is_struct_sub or p_pk != PassingKind.infer_only)
                ):
                    ctx.pop_frame(def_fdepth)
                    var psym = (
                        dm.arenas.decls.get_entry(pdecls[pi])
                        .name_sym if pdecls[pi]
                        .is_valid() else (
                            p_specs[pi].name_sym if pi
                            < len(p_specs) else UInt32(0)
                        )
                    )
                    var pname = String(dm.arenas.interner.resolve_ref(psym))
                    var did = ctx._emit_diag(
                        diag,
                        "missing-required-param",
                        call_span,
                        "missing required parameter '" + pname + "'",
                    )
                    return _ResolvedParamSlots(
                        sub_vals^,
                        False,
                        False,
                        slot_filled^,
                        slot_arg_idx^,
                        extra_vals^,
                        String(""),
                        did,
                    )
                all_concrete = False
        ctx.pop_frame(def_fdepth)

    if deduce_infer_only and n_params > 0:
        if case .some(ded_err2) = deduce_infer_only_struct_slots(
            pdecls, p_specs, slot_filled, sub_vals, dm, diag, call_span
        ):
            var did_ded2 = ctx._emit_diag(
                diag, "type-mismatch", call_span, ded_err2
            )
            return _ResolvedParamSlots(
                sub_vals^,
                False,
                False,
                slot_filled^,
                slot_arg_idx^,
                extra_vals^,
                String(""),
                did_ded2,
            )

    var all_slots_filled = True
    for pi in range(n_params):
        if not slot_filled[pi]:
            all_slots_filled = False
            break

    var spec_key = String("")
    if not is_struct_sub:
        spec_key = String(target_decl.raw) + "["
        for pi in range(n_params):
            if pi > 0:
                spec_key += ","
            spec_key += _pvalue_spec_key(sub_vals[pi], dm)
        for xi in range(len(extra_vals)):
            if n_params > 0 or xi > 0:
                spec_key += ","
            spec_key += _pvalue_spec_key(extra_vals[xi], dm)
        spec_key += "]"
    return _ResolvedParamSlots(
        sub_vals^,
        all_concrete,
        all_slots_filled,
        slot_filled^,
        slot_arg_idx^,
        extra_vals^,
        spec_key^,
        None,
    )


def _resolve_fn_param_slots[
    H: ComptimeEvalDispatch
](
    fd: DeclId,
    fsig: DeclSignature,
    p_span: SliceSpan,
    explicit_args: List[Tuple[UInt32, PValue]],
    call_arg_count: Int,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_span: FileSpan,
    call_arg_kws: List[UInt32] = List[UInt32](),
    receiver_is_instance: Bool = False,
) -> _ResolvedParamSlots:
    var fe = dm.arenas.decls.get_entry(fd).copy()
    var is_source_fn = (
        fe.kind == DeclKind.fn_decl
        and fe.source_kind == DeclOriginSource.mojo_source
    )
    var pdecls_view = dm.arenas.decls.decl_ids_view(fsig.param_decls)
    var pdecls = List[DeclId](capacity=len(pdecls_view))
    for pi in range(len(pdecls_view)):
        pdecls.append(pdecls_view[pi])
    var p_specs_view = dm.arenas.types.fn_param_slice_view(p_span)
    var p_specs = List[FnParamSpec](capacity=len(p_specs_view))
    for pi in range(len(p_specs_view)):
        p_specs.append(p_specs_view[pi])
    var a_span = SliceSpan.EMPTY
    var is_static_fn = False
    var f_tid = dm.arenas.types.resolve_canonical(fsig.type_id)
    for _ in range(4):
        if not f_tid.is_valid() or Int(f_tid.raw) >= Int(
            dm.arenas.types.count()
        ):
            break
        if case .fn_type(_, aspan, _, midx) = dm.arenas.types.get(f_tid).kind:
            a_span = aspan
            is_static_fn = dm.arenas.types.fn_metadata(midx).is_static
            break
        if case .generator_type(_, body_tid, _) = dm.arenas.types.get(
            f_tid
        ).kind:
            f_tid = dm.arenas.types.resolve_canonical(body_tid)
            continue
        break
    var add_self_arg = receiver_is_instance and not is_static_fn
    var inferable_slots = List[Bool]()
    var allow_infer_from_call = False
    if len(pdecls) > 0:
        inferable_slots = List[Bool](capacity=len(pdecls))
        for pi_inf in range(len(pdecls)):
            var is_inf_only = (
                pi_inf < len(p_specs)
                and p_specs[pi_inf].passing == PassingKind.infer_only
                and (call_arg_count > 0 or add_self_arg)
            )
            inferable_slots.append(is_inf_only)
        var pos_call_count = 1 if add_self_arg else 0
        var kw_call_syms = Set[UInt32]()
        if len(call_arg_kws) == 0:
            pos_call_count += call_arg_count
        else:
            for ci in range(len(call_arg_kws)):
                if call_arg_kws[ci] == 0:
                    pos_call_count += 1
                else:
                    kw_call_syms.add(call_arg_kws[ci])
        var ast_param_type_exprs = List[ExprId]()
        var ast_arg_type_exprs = List[ExprId]()
        var ast_arg_ref_origin_exprs = List[ExprId]()
        var ast_def_arg_exprs = List[ExprId]()
        var fn_ast_idx: UInt32 = 0
        var has_fn_ast = False
        if is_source_fn:
            if case .some(fref) = dm.decl_ast_ref.get(fd):
                var ffid = fref[0]
                var fsid = fref[1]
                if dm.files.has_file(ffid):
                    fn_ast_idx = dm.files.entries[Int(ffid.raw)].ast_idx
                    if case .def_decl(dd_idx) = (
                        dm.files.asts[Int(fn_ast_idx)].get_stmt(fsid).kind
                    ):
                        var dd = dm.files.asts[Int(fn_ast_idx)].get_def_decl(
                            dd_idx
                        )
                        var ast_params = dm.files.asts[
                            Int(fn_ast_idx)
                        ].view_params(dd.sig.params)
                        for api in range(len(ast_params)):
                            ast_param_type_exprs.append(
                                ast_params[api].type_expr
                            )
                        var ast_args = dm.files.asts[
                            Int(fn_ast_idx)
                        ].view_params(dd.sig.args)
                        for aai in range(len(ast_args)):
                            ast_arg_type_exprs.append(ast_args[aai].type_expr)
                            ast_arg_ref_origin_exprs.append(
                                ast_args[aai].ref_origin_expr
                            )
                            ast_def_arg_exprs.append(ast_args[aai].default_expr)
                        has_fn_ast = True
        var pos_cursor = 0
        for ai in range(Int(a_span.count)):
            var a_spec_i = dm.arenas.types.fn_param_slice_view(a_span)[ai]
            if a_spec_i.convention == ArgConvention.out:
                continue
            var apk = a_spec_i.passing
            var is_passed = False
            if (
                apk == PassingKind.variadic_types
                or apk == PassingKind.variadic_vals
            ):
                if pos_cursor < pos_call_count:
                    is_passed = True
                    pos_cursor = pos_call_count
            elif apk == PassingKind.pos_only or apk == PassingKind.pos_or_kw:
                if pos_cursor < pos_call_count:
                    is_passed = True
                    pos_cursor += 1
                elif (
                    apk != PassingKind.pos_only
                    and a_spec_i.name_sym != 0
                    and a_spec_i.name_sym in kw_call_syms
                ):
                    is_passed = True
            else:
                if a_spec_i.name_sym != 0 and a_spec_i.name_sym in kw_call_syms:
                    is_passed = True
            var arg_tid = a_spec_i.type_id
            var arg_tid_unresolved = (
                not arg_tid.is_valid() or arg_tid == dm.arenas.types.type_type()
            )
            if not arg_tid_unresolved:
                var c_atid = dm.arenas.types.resolve_canonical(arg_tid)
                if c_atid.is_valid() and Int(c_atid.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(_, ap_span) = dm.arenas.types.get(
                        c_atid
                    ).kind:
                        if ap_span.is_empty():
                            arg_tid_unresolved = True
            if is_passed:
                var eff_arg_tid = (
                    resolve_mojo_source_struct_type_projection_impl[H](
                        arg_tid, dm, diag
                    )
                )
                _collect_referenced_param_slots(
                    eff_arg_tid,
                    pdecls,
                    dm,
                    inferable_slots,
                    deducible_only=True,
                )
                if (
                    has_fn_ast
                    and ai < len(ast_arg_ref_origin_exprs)
                    and ast_arg_ref_origin_exprs[ai].is_valid()
                ):
                    _collect_ast_expr_referenced_param_slots(
                        dm.files.asts[Int(fn_ast_idx)],
                        ast_arg_ref_origin_exprs[ai],
                        pdecls,
                        dm,
                        inferable_slots,
                        deducible_only=True,
                    )
                if (
                    arg_tid_unresolved
                    and has_fn_ast
                    and ai < len(ast_arg_type_exprs)
                ):
                    var ast_te = ast_arg_type_exprs[ai]
                    if ast_te.is_valid():
                        _collect_ast_expr_referenced_param_slots(
                            dm.files.asts[Int(fn_ast_idx)],
                            ast_te,
                            pdecls,
                            dm,
                            inferable_slots,
                            deducible_only=True,
                        )
            elif a_spec_i.has_default:
                var def_slots = List[Bool](capacity=len(pdecls))
                var self_ref_slots = List[Bool](capacity=len(pdecls))
                for _ in range(len(pdecls)):
                    def_slots.append(False)
                    self_ref_slots.append(False)
                var eff_def_arg_tid = (
                    resolve_mojo_source_struct_type_projection_impl[H](
                        arg_tid, dm, diag
                    )
                )
                _collect_referenced_param_slots(
                    eff_def_arg_tid,
                    pdecls,
                    dm,
                    def_slots,
                    deducible_only=True,
                )
                if (
                    has_fn_ast
                    and ai < len(ast_arg_ref_origin_exprs)
                    and ast_arg_ref_origin_exprs[ai].is_valid()
                ):
                    _collect_ast_expr_referenced_param_slots(
                        dm.files.asts[Int(fn_ast_idx)],
                        ast_arg_ref_origin_exprs[ai],
                        pdecls,
                        dm,
                        inferable_slots,
                        deducible_only=True,
                    )
                if (
                    arg_tid_unresolved
                    and has_fn_ast
                    and ai < len(ast_arg_type_exprs)
                ):
                    var ast_te = ast_arg_type_exprs[ai]
                    if ast_te.is_valid():
                        _collect_ast_expr_referenced_param_slots(
                            dm.files.asts[Int(fn_ast_idx)],
                            ast_te,
                            pdecls,
                            dm,
                            def_slots,
                            deducible_only=True,
                        )
                if a_spec_i.default_expr.is_valid():
                    _collect_referenced_param_slots(
                        TypeId.INVALID,
                        pdecls,
                        dm,
                        self_ref_slots,
                        deducible_only=False,
                        start_eid=a_spec_i.default_expr,
                    )
                if has_fn_ast and ai < len(ast_def_arg_exprs):
                    var ast_def_e = ast_def_arg_exprs[ai]
                    if ast_def_e.is_valid():
                        _collect_ast_expr_referenced_param_slots(
                            dm.files.asts[Int(fn_ast_idx)],
                            ast_def_e,
                            pdecls,
                            dm,
                            self_ref_slots,
                        )
                for pi in range(len(pdecls)):
                    if def_slots[pi] and not self_ref_slots[pi]:
                        inferable_slots[pi] = True
        var pos_p_count = 0
        var kw_p_syms = Set[UInt32]()
        var seen_p_ell = False
        for ei in range(len(explicit_args)):
            var ekw = explicit_args[ei][0]
            if ekw == 0:
                if case .ellipsis_val() = explicit_args[ei][1]:
                    seen_p_ell = True
                elif not seen_p_ell:
                    pos_p_count += 1
            else:
                kw_p_syms.add(ekw)
        var p_passed = List[Bool](capacity=len(p_specs))
        for _ in range(len(p_specs)):
            p_passed.append(False)
        var pos_p_cursor = 0
        for pi in range(len(p_specs)):
            var ppk = p_specs[pi].passing
            if ppk == PassingKind.implicit or ppk == PassingKind.infer_only:
                continue
            if (
                ppk == PassingKind.variadic_types
                or ppk == PassingKind.variadic_vals
            ):
                if pos_p_cursor < pos_p_count:
                    p_passed[pi] = True
                    pos_p_cursor = pos_p_count
            elif ppk == PassingKind.pos_only or ppk == PassingKind.pos_or_kw:
                if pos_p_cursor < pos_p_count:
                    p_passed[pi] = True
                    pos_p_cursor += 1
                elif ppk != PassingKind.pos_only:
                    var dsym = dm.arenas.decls.get_entry(
                        pdecls[pi]
                    ).name_sym if (
                        pi < len(pdecls) and pdecls[pi].is_valid()
                    ) else UInt32(
                        0
                    )
                    if (dsym != 0 and dsym in kw_p_syms) or (
                        p_specs[pi].name_sym != 0
                        and p_specs[pi].name_sym in kw_p_syms
                    ):
                        p_passed[pi] = True
            else:
                var dsym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym if (
                    pi < len(pdecls) and pdecls[pi].is_valid()
                ) else UInt32(0)
                if (dsym != 0 and dsym in kw_p_syms) or (
                    p_specs[pi].name_sym != 0
                    and p_specs[pi].name_sym in kw_p_syms
                ):
                    p_passed[pi] = True
        var pj = len(p_specs) - 1
        while pj >= 0:
            var pj_avail = (
                p_passed[pj]
                or p_specs[pj].has_default
                or (pj < len(inferable_slots) and inferable_slots[pj])
            )
            if pj_avail:
                var ptid = p_specs[pj].type_id
                var ptid_unres = (
                    not ptid.is_valid() or ptid == dm.arenas.types.type_type()
                )
                if not ptid_unres:
                    var c_ptid = dm.arenas.types.resolve_canonical(ptid)
                    if c_ptid.is_valid() and Int(c_ptid.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(_, pp_span) = (
                            dm.arenas.types.get(c_ptid).kind
                        ):
                            if pp_span.is_empty():
                                ptid_unres = True
                _collect_referenced_param_slots(
                    ptid, pdecls, dm, inferable_slots, deducible_only=True
                )
                if ptid_unres and has_fn_ast and pj < len(ast_param_type_exprs):
                    var ast_pte = ast_param_type_exprs[pj]
                    if ast_pte.is_valid():
                        _collect_ast_expr_referenced_param_slots(
                            dm.files.asts[Int(fn_ast_idx)],
                            ast_pte,
                            pdecls,
                            dm,
                            inferable_slots,
                            deducible_only=True,
                        )
            pj -= 1
    return _resolve_param_slots_core[H](
        fd,
        pdecls,
        p_specs,
        explicit_args,
        allow_infer_from_call=allow_infer_from_call,
        enforce_pos_arity=is_source_fn,
        enforce_kw_names=(fe.kind == DeclKind.fn_decl),
        is_struct_sub=False,
        dm=dm,
        diag=diag,
        ctx=ctx,
        cf_ctx=cf_ctx,
        call_span=call_span,
        inferable_slots=inferable_slots,
    )
