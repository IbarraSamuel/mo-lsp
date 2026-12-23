"""Phase 4 TypeList/ParameterList comptime combinator evaluation and conformance oracle."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from std.memory import (
    Pointer,
    bitcast,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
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
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.traits_ir import (
    ConformanceCacheKey,
    ConformanceSourceKind,
)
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
    TypeArena,
    TypeKind,
)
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
    _is_concrete_type_id_for_eq,
    prove_bool_expr,
)
from .propositions import check_conformance_with_assumptions
from .stage1_fold import (
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
    unify_types,
)
from .variadics import (
    VariadicElemInfo,
    VariadicElementConformanceOracle,
    classify_variadic_param,
    eval_param_list_all_conforms_to,
    eval_param_list_concat,
    eval_param_list_empty_of,
    eval_param_list_get,
    eval_param_list_map,
    eval_param_list_map_to_type,
    eval_param_list_map_to_values,
    eval_param_list_of,
    eval_param_list_reduce,
    eval_param_list_reverse,
    eval_param_list_size,
    eval_param_list_splat,
    eval_param_list_tabulate,
    validate_variadic_of_elements,
)
from .comptime_core import (
    ComptimeCFContext,
    ComptimeEvalDispatch,
    _eval_diag_id,
    _type_id_is_concrete,
    _type_id_is_concrete_cached,
    _unwrap_import_decl,
)
from .comptime_params_where import (
    _ct_builtin_val_kind_of_type,
    _ct_is_fn_builtin_lifecycle_trait,
)
from .comptime_type_resolve import _unwrap_std_float_literal_pvalue


def _pvalues_equal_for_comptime(
    a: PValue,
    b: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> Optional[Bool]:
    if depth > 8:
        return None
    var has_struct = False
    if case .struct_val(_, _) = a:
        has_struct = True
    elif case .struct_val(_, _) = b:
        has_struct = True
    if not has_struct:
        return None

    var fa_opt: Optional[UInt64] = None
    var fb_opt: Optional[UInt64] = None
    if case .float_val(fb, _) = a:
        fa_opt = fb
    elif case .some(fl_a) = _unwrap_std_float_literal_pvalue(
        a, dm, diag, ctx, cf_ctx, span
    ):
        fa_opt = fl_a[0]
    if case .float_val(fb, _) = b:
        fb_opt = fb
    elif case .some(fl_b) = _unwrap_std_float_literal_pvalue(
        b, dm, diag, ctx, cf_ctx, span
    ):
        fb_opt = fl_b[0]
    if fa_opt and fb_opt:
        return bitcast[.float64](fa_opt.value()) == bitcast[.float64](
            fb_opt.value()
        )

    if case .dtype_val(da) = a:
        if case .struct_val(_, fb_span) = b:
            if fb_span.count == 1:
                var fbs = dm.arenas.param_exprs._snapshot_args(fb_span)
                if len(fbs) == 1:
                    var fb_ev = eval_param_expr_with_inliner(
                        fbs[0],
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
                    if case .dtype_val(db) = fb_ev.value:
                        return da == db
        return None
    if case .dtype_val(db) = b:
        if case .struct_val(_, fa_span) = a:
            if fa_span.count == 1:
                var fas = dm.arenas.param_exprs._snapshot_args(fa_span)
                if len(fas) == 1:
                    var fa_ev = eval_param_expr_with_inliner(
                        fas[0],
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
                    if case .dtype_val(da) = fa_ev.value:
                        return da == db
        return None

    if case .struct_val(ta, fa_span) = a:
        if case .struct_val(tb, fb_span) = b:
            if not _type_id_is_concrete(ta, dm) or not _type_id_is_concrete(
                tb, dm
            ):
                return None
            var memo = Dict[UInt64, Bool]()
            if not unify_types(
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                ta,
                tb,
                memo,
            ):
                return False
            if fa_span.count != fb_span.count:
                return False
            var fas = dm.arenas.param_exprs._snapshot_args(fa_span)
            var fbs = dm.arenas.param_exprs._snapshot_args(fb_span)
            for fi in range(len(fas)):
                var ea = eval_param_expr_with_inliner(
                    fas[fi],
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
                if ea.kind == EvalOutcomeKind.error_poisoned:
                    return None
                var eb = eval_param_expr_with_inliner(
                    fbs[fi],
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
                if eb.kind == EvalOutcomeKind.error_poisoned:
                    return None
                var f_eq: Optional[Bool] = None
                if case .dtype_val(da) = ea.value:
                    if case .dtype_val(db) = eb.value:
                        f_eq = da == db
                elif case .int_val(ia, _) = ea.value:
                    if case .int_val(ib, _) = eb.value:
                        f_eq = ia == ib
                elif case .bool_val(ba) = ea.value:
                    if case .bool_val(bb) = eb.value:
                        f_eq = ba == bb
                elif case .string_val(sa) = ea.value:
                    if case .string_val(sb) = eb.value:
                        f_eq = sa == sb
                elif case .float_val(fa_b, _) = ea.value:
                    if case .float_val(fb_b, _) = eb.value:
                        f_eq = bitcast[.float64](fa_b) == bitcast[.float64](
                            fb_b
                        )
                elif case .type_val(ta_i) = ea.value:
                    if case .type_val(tb_i) = eb.value:
                        if _type_id_is_concrete(
                            ta_i, dm
                        ) and _type_id_is_concrete(tb_i, dm):
                            var fm = Dict[UInt64, Bool]()
                            f_eq = unify_types(
                                ctx,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                ta_i,
                                tb_i,
                                fm,
                            )
                else:
                    f_eq = _pvalues_equal_for_comptime(
                        ea.value,
                        eb.value,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    )
                if not f_eq:
                    return None
                if not f_eq.value():
                    return False
            return True
    return None


def _is_typelist_or_paramlist_struct(
    decl_id: DeclId, dm: DeclMaterializer
) -> Optional[Bool]:
    """Returns Some(True) for std TypeList, Some(False) for std ParameterList, None otherwise.
    """
    var sd = decl_id
    var steps = 0
    while (
        steps < 8
        and dm.arenas.decls.is_valid_id(sd)
        and dm.arenas.decls.get_entry(sd).kind == DeclKind.import_decl
    ):
        if case .some(nxt) = dm.import_resolved_target.find(sd):
            sd = nxt
            steps += 1
        else:
            break
    var sk = dm.arenas.std_symbols.kind_of_decl(sd)
    if sk == StdSymbolKind.type_list:
        return True
    if sk == StdSymbolKind.parameter_list:
        return False
    return None


def _unwrap_param_list_pvalue(
    pv: PValue, dm: DeclMaterializer, cf_ctx: ComptimeCFContext
) -> Optional[Tuple[PValue, Bool]]:
    """Unwraps param_list_val, symbolic param list, variadic pack, or TypeList/ParameterList
    type_val/struct_val to `(underlying_list_pv, is_type_list)`.
    """
    if case .param_list_val(etid, _) = pv:
        var is_tl = (
            classify_variadic_param(etid, dm.arenas.types)
            == PassingKind.variadic_types
        )
        return (pv, is_tl)
    if case .symbolic_param_expr(spe) = pv:
        if spe.is_valid() and Int(spe.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                case .value(inner_pv):
                    return _unwrap_param_list_pvalue(inner_pv, dm, cf_ctx)
                case (
                    .param_list_concat(_, ptid)
                    | .param_list_tabulate(_, _, ptid)
                    | .param_list_get(_, _, ptid)
                    | .param_list_reduce(_, _, _, ptid)
                ):
                    var eff_elem_tid = ptid
                    if ptid.is_valid() and Int(ptid.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        var cpt = dm.arenas.types.resolve_canonical(ptid)
                        if case .param_list_type(inner_t) = dm.arenas.types.get(
                            cpt
                        ).kind:
                            eff_elem_tid = inner_t
                    var is_tl = (
                        classify_variadic_param(eff_elem_tid, dm.arenas.types)
                        == PassingKind.variadic_types
                    )
                    return (pv, is_tl)
                case .param_decl_ref(pd, ptid):
                    var is_v = pd in dm.variadic_param_decls
                    if not is_v and dm.arenas.decls.is_valid_id(pd):
                        var psym = dm.arenas.decls.get_entry(pd).name_sym
                        if psym in cf_ctx.exec.variadic_pack_syms:
                            is_v = True
                    if is_v:
                        var eff_elem_tid = ptid
                        if ptid.is_valid() and Int(ptid.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            var cpt = dm.arenas.types.resolve_canonical(ptid)
                            if case .param_list_type(inner_t) = (
                                dm.arenas.types.get(cpt).kind
                            ):
                                eff_elem_tid = inner_t
                        var is_tl = (
                            classify_variadic_param(
                                eff_elem_tid, dm.arenas.types
                            )
                            == PassingKind.variadic_types
                        )
                        return (pv, is_tl)
                case _:
                    pass
    var tid_opt: Optional[TypeId] = None
    var fspan_opt: Optional[SliceSpan] = None
    if case .type_val(tid) = pv:
        tid_opt = tid
    elif case .singleton_val(tid) = pv:
        tid_opt = tid
    elif case .struct_val(tid, fspan) = pv:
        tid_opt = tid
        fspan_opt = fspan
    if tid_opt:
        var ct = dm.arenas.types.resolve_canonical(tid_opt.value())
        if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(sd_raw, pspan) = dm.arenas.types.get(ct).kind:
                if case .some(is_tl) = _is_typelist_or_paramlist_struct(
                    sd_raw, dm
                ):
                    var val_pe = ParamExprId.INVALID
                    var pview = dm.arenas.types.param_slice_view(pspan)
                    if len(pview) >= 2:
                        val_pe = pview[1]
                    elif len(pview) == 1:
                        val_pe = pview[0]
                    elif fspan_opt and fspan_opt.value().count >= 1:
                        var fv = dm.arenas.param_exprs.args_view(
                            fspan_opt.value()
                        )
                        if len(fv) >= 1:
                            val_pe = fv[0]
                    if val_pe.is_valid() and Int(val_pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(vpv) = dm.arenas.param_exprs.nodes[
                            Int(val_pe.raw)
                        ]:
                            return (vpv, is_tl)
                        return (PValue.symbolic_param_expr(val_pe), is_tl)
    return None


def _unwrap_param_list_instance_for_subscript(
    pv: PValue, dm: DeclMaterializer, cf_ctx: ComptimeCFContext
) -> Optional[Tuple[PValue, Bool]]:
    """Unwraps ONLY instance/pack parameter lists for bare `[idx]` subscripting.
    Rejects `.type_val(struct_type(TypeList|ParameterList, ...))` so `TypeList.tabulate[...][0]`
    without `()` properly triggers 'type has no free parameters'.
    """
    if case .type_val(tid) = pv:
        var ct = dm.arenas.types.resolve_canonical(tid)
        if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(sd_raw, _) = dm.arenas.types.get(ct).kind:
                if Bool(_is_typelist_or_paramlist_struct(sd_raw, dm)):
                    return None
    return _unwrap_param_list_pvalue(pv, dm, cf_ctx)


def _extract_param_list_elem_tid_from_base(
    base_pv: PValue, list_pv: PValue, is_tl: Bool, mut dm: DeclMaterializer
) -> TypeId:
    var tid_opt: Optional[TypeId] = None
    if case .type_val(t) = base_pv:
        tid_opt = t
    elif case .singleton_val(t) = base_pv:
        tid_opt = t
    elif case .struct_val(t, _) = base_pv:
        tid_opt = t
    if tid_opt:
        var ct = dm.arenas.types.resolve_canonical(tid_opt.value())
        if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(_, pspan) = dm.arenas.types.get(ct).kind:
                var pview = dm.arenas.types.param_slice_view(pspan)
                if len(pview) >= 2:
                    var p0 = pview[0]
                    if p0.is_valid() and Int(p0.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(pv0) = dm.arenas.param_exprs.nodes[
                            Int(p0.raw)
                        ]:
                            if case .type_val(et0) = pv0:
                                return et0
                            if case .singleton_val(et0) = pv0:
                                return et0
    if case .param_list_val(etid, _) = list_pv:
        if etid.is_valid():
            return etid
    if is_tl:
        return dm.arenas.types.type_type()
    return dm.arenas.types.intern(TypeKind.mlir_index_type())


def _lookup_param_list_struct_decl(
    is_type_list: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    scope: ScopeId,
    eff_site: FileSpan,
) -> Optional[DeclId]:
    var tname = "TypeList" if is_type_list else "ParameterList"
    var sym = dm.arenas.interner.intern(tname)
    var scopes_to_try = List[ScopeId]()
    if scope.is_valid():
        scopes_to_try.append(scope)
    if dm.pg.top_level_scope.is_valid() and dm.pg.top_level_scope != scope:
        scopes_to_try.append(dm.pg.top_level_scope)
    for si in range(len(scopes_to_try)):
        try:
            var hits = dm.lookup_in_scope_with_wildcards(
                diag, scopes_to_try[si], sym, eff_site
            )
            for hi in range(len(hits)):
                var cand = _unwrap_import_decl(dm, diag, hits[hi], eff_site)
                if (
                    dm.arenas.decls.is_valid_id(cand)
                    and dm.arenas.decls.get_entry(cand).kind
                    == DeclKind.struct_decl
                    and dm.is_std_package_decl(cand)
                ):
                    return cand
        except:
            pass
    var prelude_hits = dm.lookup_prelude_symbol(diag, sym)
    for hi in range(len(prelude_hits)):
        var cand = _unwrap_import_decl(dm, diag, prelude_hits[hi], eff_site)
        if (
            dm.arenas.decls.is_valid_id(cand)
            and dm.arenas.decls.get_entry(cand).kind == DeclKind.struct_decl
            and dm.is_std_package_decl(cand)
        ):
            return cand
    return None


def _wrap_param_list_as_type_val(
    res: EvalResult,
    is_type_list: Bool,
    elem_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    scope: ScopeId,
    eff_site: FileSpan,
) -> EvalResult:
    if res.kind == EvalOutcomeKind.error_poisoned:
        return res.copy()
    if case .type_val(_) = res.value:
        return res.copy()
    if case .struct_val(_, _) = res.value:
        return res.copy()
    if case .error_pval(_) = res.value:
        return res.copy()
    if case .some(tl_decl) = _lookup_param_list_struct_decl(
        is_type_list, dm, diag, scope, eff_site
    ):
        var eff_elem = elem_tid
        if not eff_elem.is_valid():
            eff_elem = dm.arenas.types.type_type() if is_type_list else dm.arenas.types.intern(
                TypeKind.mlir_index_type()
            )
        var params = List[ParamExprId](capacity=2)
        params.append(dm.arenas.param_exprs.make_type(eff_elem))
        params.append(_pvalue_to_param_expr(dm.arenas.param_exprs, res.value))
        var struct_tid = dm.arenas.types.intern(
            TypeKind.struct_type(
                tl_decl, dm.arenas.types.intern_param_slice(ImmSpan(params))
            )
        )
        return EvalResult.ok(PValue.type_val(struct_tid))
    return res.copy()


def _instantiate_if_param_list_type_val(
    res: EvalResult, dm: DeclMaterializer
) -> EvalResult:
    if res.kind == EvalOutcomeKind.error_poisoned:
        return res.copy()
    if case .type_val(bt) = res.value:
        var cbt = dm.arenas.types.resolve_canonical(bt)
        if cbt.is_valid() and Int(cbt.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(sd_raw, _) = dm.arenas.types.get(cbt).kind:
                if Bool(_is_typelist_or_paramlist_struct(sd_raw, dm)):
                    return EvalResult.ok(
                        PValue.struct_val(cbt, SliceSpan.EMPTY)
                    )
    return res.copy()


def _is_symbolic_param_list_pvalue(
    pv: PValue, dm: DeclMaterializer, cf_ctx: ComptimeCFContext
) -> Bool:
    return Bool(_unwrap_param_list_pvalue(pv, dm, cf_ctx))


@always_inline
def _is_param_list_static_op_name(op: String) -> Bool:
    return (
        op == "of"
        or op == "Of"
        or op == "empty_of"
        or op == "EmptyOf"
        or op == "tabulate"
        or op == "Tabulate"
        or op == "splat"
        or op == "Splat"
        or op == "concat"
        or op == "Concat"
        or op == "_concat"
        or op == "_Concat"
    )


@always_inline
def _is_param_list_member_op_name(op: String) -> Bool:
    return (
        op == "all_conforms_to"
        or op == "contains"
        or op == "reverse"
        or op == "Reverse"
        or op == "slice"
        or StdSymbols.classify_name(op)[0] == StdSymbolKind.slice
        or op == "map"
        or op == "Map"
        or op == "map_to_values"
        or op == "MapToValues"
        or op == "map_to_type"
        or op == "MapToType"
        or op == "filter_idx"
        or op == "FilterIdx"
        or op == "reduce"
        or op == "Reduce"
        or op == "reduce_idx"
        or op == "ReduceIdx"
        or op == "any"
        or op == "all"
        or op == "get"
        or op == "__getitem_param__"
        or op == "__getitem__"
        or op == "size"
        or op == "length"
    )


def _extract_alias_mapper_decl(
    mapper_pv: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    eff_site: FileSpan,
) -> Tuple[DeclId, SliceSpan]:
    var gd_raw = DeclId.INVALID
    var bspan = SliceSpan.EMPTY
    if case .generator_val(gd, bs) = mapper_pv:
        gd_raw = gd
        bspan = bs
    elif case .symbolic_param_expr(spe) = mapper_pv:
        if spe.is_valid() and Int(spe.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                case .param_decl_ref(gd, _):
                    gd_raw = gd
                case .value(inner_pv):
                    if case .generator_val(gd, bs) = inner_pv:
                        gd_raw = gd
                        bspan = bs
                case _:
                    pass
    if not gd_raw.is_valid():
        return (DeclId.INVALID, SliceSpan.EMPTY)
    var gd = _unwrap_import_decl(dm, diag, gd_raw, eff_site)
    return (gd, bspan)


def _is_mojo_source_alias_mapper(
    mapper_pv: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    eff_site: FileSpan,
) -> Optional[Tuple[DeclId, SliceSpan]]:
    """Returns `(alias_decl, bound_span)` if mapper_pv refers to a `.mojo_source` generic alias_decl.
    """
    var info = _extract_alias_mapper_decl(mapper_pv, dm, diag, eff_site)
    var gd = info[0]
    if not dm.arenas.decls.is_valid_id(gd):
        return None
    var ge = dm.arenas.decls.get_entry(gd).copy()
    if (
        ge.kind == DeclKind.alias_decl
        and ge.source_kind == DeclOriginSource.mojo_source
        and gd in dm.decl_ast_ref
    ):
        return info
    return None


def _is_any_alias_mapper(
    mapper_pv: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    eff_site: FileSpan,
) -> Bool:
    var info = _extract_alias_mapper_decl(mapper_pv, dm, diag, eff_site)
    var gd = info[0]
    if not dm.arenas.decls.is_valid_id(gd):
        return False
    return dm.arenas.decls.get_entry(gd).kind == DeclKind.alias_decl


def _ensure_mojoc_mapper_materialized(
    mapper_pv: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> Optional[DiagId]:
    var info = _extract_alias_mapper_decl(mapper_pv, dm, diag, eff_site)
    var gd = info[0]
    if not dm.arenas.decls.is_valid_id(gd):
        return None
    var ge = dm.arenas.decls.get_entry(gd).copy()
    if ge.is_erroneous:
        return ge.primary_diag
    if not dm.arenas.decls.has_signature(gd) and not dm.active_decls.contains(
        gd
    ):
        try:
            _ = dm.resolve_decl_signature(diag, gd, eff_site)
        except err:
            return ctx._emit_diag(
                diag,
                "decl-materialization-error",
                eff_site,
                String(err),
            )
    if not dm.arenas.decls.has_body(gd) and not dm.active_decls.contains(gd):
        try:
            _ = dm.materialize_decl_body(diag, gd, eff_site)
        except err:
            return ctx._emit_diag(
                diag,
                "decl-materialization-error",
                eff_site,
                String(err),
            )
    ge = dm.arenas.decls.get_entry(gd).copy()
    if ge.is_erroneous:
        return ge.primary_diag
    if (
        gd not in cf_ctx.memo.inliner.body_templates
        and dm.arenas.decls.has_body(gd)
    ):
        if case .some(cv) = dm.arenas.decls.get_body(gd).comptime_value:
            cf_ctx.memo.inliner.body_templates[gd] = _pvalue_to_param_expr(
                dm.arenas.param_exprs, cv
            )
    return None


def _eval_combinator_mapper_ast[
    H: ComptimeEvalDispatch
](
    gd: DeclId,
    bound_span: SliceSpan,
    call_arg_vals: List[PValue],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> EvalResult:
    """Evaluates a `.mojo_source` generic `alias_decl` (including partial `_`/`...` generators)
    against combinator arguments via AST evaluation in a fresh frame.
    """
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
        return EvalResult.failed(did)

    var ge = dm.arenas.decls.get_entry(gd).copy()
    if ge.is_erroneous:
        return EvalResult.failed(ge.primary_diag)
    if not dm.arenas.decls.has_signature(gd):
        return EvalResult.ok(PValue.none_val())
    var g_ref = dm.decl_ast_ref.get(gd)
    if not g_ref:
        return EvalResult.ok(PValue.none_val())
    var gr = g_ref.value()
    var g_ast = dm.files.entries[Int(gr[0].raw)].ast_idx
    var gcd_init = ExprId.INVALID
    var gskind = dm.files.asts[Int(g_ast)].get_stmt(gr[1]).kind
    if case .comptime_decl(gcd_idx) = gskind:
        gcd_init = (
            dm.files.asts[Int(g_ast)].get_comptime_decl(gcd_idx).init_expr
        )
    if not gcd_init.is_valid():
        return EvalResult.ok(PValue.none_val())

    var gsig = dm.arenas.decls.get_signature(gd).copy()
    var pdecls = dm.arenas.decls.decl_ids_view(gsig.param_decls)
    var pdecl_list = List[DeclId](capacity=len(pdecls))
    for i in range(len(pdecls)):
        pdecl_list.append(pdecls[i])

    var gp_specs_list = List[FnParamSpec]()
    var gct0 = dm.arenas.types.resolve_canonical(gsig.type_id)
    if gct0.is_valid() and Int(gct0.raw) < Int(dm.arenas.types.count()):
        if case .generator_type(gp_span, _, _) = dm.arenas.types.get(gct0).kind:
            var gp_view = dm.arenas.types.fn_param_slice_view(gp_span)
            for gi in range(len(gp_view)):
                gp_specs_list.append(gp_view[gi])

    # Merge bound_span (with ellipsis_val() holes) and call_arg_vals, skipping // infer_only slots
    var merged_bindings = List[Tuple[Bool, PValue]]()
    if not bound_span.is_empty():
        var bargs = dm.arenas.param_exprs._snapshot_args(bound_span)
        var cidx = 0
        for bi in range(len(bargs)):
            var bpe = bargs[bi]
            var is_hole = not bpe.is_valid()
            var bval = PValue.symbolic_param_expr(bpe)
            if bpe.is_valid() and Int(bpe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(pv) = dm.arenas.param_exprs.nodes[Int(bpe.raw)]:
                    if case .ellipsis_val() = pv:
                        is_hole = True
                    else:
                        bval = pv
            var is_infer_only = (
                bi < len(gp_specs_list)
                and gp_specs_list[bi].passing == PassingKind.infer_only
            )
            if is_hole:
                if is_infer_only:
                    merged_bindings.append((False, PValue.none_val()))
                elif cidx < len(call_arg_vals):
                    merged_bindings.append((True, call_arg_vals[cidx]))
                    cidx += 1
                else:
                    merged_bindings.append((False, PValue.none_val()))
            else:
                merged_bindings.append((True, bval))
        while cidx < len(call_arg_vals):
            merged_bindings.append((True, call_arg_vals[cidx]))
            cidx += 1
    else:
        var cidx = 0
        for pi in range(len(pdecl_list)):
            var is_infer_only = (
                pi < len(gp_specs_list)
                and gp_specs_list[pi].passing == PassingKind.infer_only
            )
            if is_infer_only:
                merged_bindings.append((False, PValue.none_val()))
            elif cidx < len(call_arg_vals):
                merged_bindings.append((True, call_arg_vals[cidx]))
                cidx += 1
            else:
                merged_bindings.append((False, PValue.none_val()))

    var gf = ctx.push_frame()
    var nb = min(len(pdecl_list), len(merged_bindings))
    for pi in range(nb):
        if merged_bindings[pi][0]:
            ctx.bind_decl(pdecl_list[pi], merged_bindings[pi][1])
            var psym = dm.arenas.decls.get_entry(pdecl_list[pi]).name_sym
            if psym != 0:
                ctx.bind_local(psym, merged_bindings[pi][1])
    var res = H.eval_comptime_ast_expr(
        gr[0],
        g_ast,
        gcd_init,
        ge.scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=True,
    )
    ctx.pop_frame(gf)
    return res^


def _eval_combinator_mapper_unified[
    H: ComptimeEvalDispatch
](
    mapper_pv: PValue,
    mapper_eid: ParamExprId,
    call_arg_vals: List[PValue],
    result_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> EvalResult:
    if case .some(info) = _is_mojo_source_alias_mapper(
        mapper_pv, dm, diag, eff_site
    ):
        return _eval_combinator_mapper_ast[H](
            info[0],
            info[1],
            call_arg_vals,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
        )
    if case .some(merr) = _ensure_mojoc_mapper_materialized(
        mapper_pv, dm, diag, ctx, cf_ctx, eff_site
    ):
        return EvalResult.failed(merr)
    var gd_info = _extract_alias_mapper_decl(mapper_pv, dm, diag, eff_site)
    var gd = gd_info[0]
    var bound_span = gd_info[1]
    var call_pes = List[ParamExprId](capacity=len(call_arg_vals))
    for i in range(len(call_arg_vals)):
        call_pes.append(
            _pvalue_to_param_expr(dm.arenas.param_exprs, call_arg_vals[i])
        )
    if dm.arenas.decls.is_valid_id(gd):
        var gp_specs_list = List[FnParamSpec]()
        if dm.arenas.decls.has_signature(gd):
            var gsig = dm.arenas.decls.get_signature(gd).copy()
            var gct0 = dm.arenas.types.resolve_canonical(gsig.type_id)
            if gct0.is_valid() and Int(gct0.raw) < Int(dm.arenas.types.count()):
                if case .generator_type(gp_span, _, _) = dm.arenas.types.get(
                    gct0
                ).kind:
                    var gp_view = dm.arenas.types.fn_param_slice_view(gp_span)
                    for gi in range(len(gp_view)):
                        gp_specs_list.append(gp_view[gi])
        var full_args = List[ParamExprId]()
        if not bound_span.is_empty():
            var bargs = dm.arenas.param_exprs._snapshot_args(bound_span)
            var cidx = 0
            for bi in range(len(bargs)):
                var bpe = bargs[bi]
                var is_hole = not bpe.is_valid()
                if (
                    not is_hole
                    and bpe.is_valid()
                    and Int(bpe.raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    if case .value(pv) = dm.arenas.param_exprs.nodes[
                        Int(bpe.raw)
                    ]:
                        if case .ellipsis_val() = pv:
                            is_hole = True
                var is_infer_only = (
                    bi < len(gp_specs_list)
                    and gp_specs_list[bi].passing == PassingKind.infer_only
                )
                if is_hole:
                    if is_infer_only:
                        full_args.append(ParamExprId.INVALID)
                    elif cidx < len(call_pes):
                        full_args.append(call_pes[cidx])
                        cidx += 1
                    else:
                        full_args.append(bpe)
                else:
                    full_args.append(bpe)
            while cidx < len(call_pes):
                full_args.append(call_pes[cidx])
                cidx += 1
        else:
            for ci in range(len(call_pes)):
                full_args.append(call_pes[ci])
        return cf_ctx.memo.inliner.inline_apply(
            gd,
            ImmSpan(full_args),
            ctx,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.traits,
            diag,
            eff_site,
            emit_div_zero_error=True,
        )
    var app = dm.arenas.param_exprs.intern(
        ParamExprNode.apply(
            mapper_eid,
            dm.arenas.param_exprs.push_args(ImmSpan(call_pes)),
            result_tid,
        )
    )
    return eval_param_expr_with_inliner(
        app,
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        cf_ctx.memo.inliner,
        diag,
        eff_site,
        emit_div_zero_error=True,
    )


def _materialize_conformance_targets(
    trait_tid: TypeId,
    list_pv: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    eff_site: FileSpan,
):
    var ct = dm.arenas.types.resolve_canonical(trait_tid)
    if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
        var tk = dm.arenas.types.get(ct).kind
        if case .trait_type(tref) = tk:
            if tref.is_valid() and Int(tref.raw) < len(dm.arenas.traits._nodes):
                var td = _unwrap_import_decl(
                    dm, diag, dm.arenas.traits.get(tref).decl, eff_site
                )
                if dm.arenas.decls.is_valid_id(td):
                    try:
                        _ = dm.resolve_decl_signature(diag, td, eff_site)
                        _ = dm.materialize_decl_body(diag, td, eff_site)
                    except:
                        pass
        elif case .trait_intersection(tspan) = tk:
            var tv = dm.arenas.types.trait_ref_slice_view(tspan)
            var tlist = List[TraitRefId](capacity=len(tv))
            for i in range(len(tv)):
                tlist.append(tv[i])
            for i in range(len(tlist)):
                if tlist[i].is_valid() and Int(tlist[i].raw) < len(
                    dm.arenas.traits._nodes
                ):
                    var td = _unwrap_import_decl(
                        dm,
                        diag,
                        dm.arenas.traits.get(tlist[i]).decl,
                        eff_site,
                    )
                    if dm.arenas.decls.is_valid_id(td):
                        try:
                            _ = dm.resolve_decl_signature(diag, td, eff_site)
                            _ = dm.materialize_decl_body(diag, td, eff_site)
                        except:
                            pass
    if case .param_list_val(_, espan) = list_pv:
        var elems = dm.arenas.param_exprs._snapshot_args(espan)
        for ei in range(len(elems)):
            var ep = elems[ei]
            if ep.is_valid() and Int(ep.raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(epv) = dm.arenas.param_exprs.nodes[Int(ep.raw)]:
                    var et_opt: Optional[TypeId] = None
                    if case .type_val(et) = epv:
                        et_opt = et
                    elif case .singleton_val(et) = epv:
                        et_opt = et
                    if et_opt:
                        var cet = dm.arenas.types.resolve_canonical(
                            et_opt.value()
                        )
                        if cet.is_valid() and Int(cet.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(
                                sd_raw, _
                            ) = dm.arenas.types.get(cet).kind:
                                var sd = _unwrap_import_decl(
                                    dm, diag, sd_raw, eff_site
                                )
                                if dm.arenas.decls.is_valid_id(sd):
                                    try:
                                        _ = dm.resolve_decl_signature(
                                            diag, sd, eff_site
                                        )
                                        _ = dm.materialize_decl_body(
                                            diag, sd, eff_site
                                        )
                                    except:
                                        pass


def _extract_type_from_pvalue(pv: PValue) -> Optional[TypeId]:
    if case .type_val(tv) = pv:
        return tv
    if case .singleton_val(tv) = pv:
        return tv
    return None


def _extract_type_or_param_decl_type(
    pv: PValue,
    mut type_arena: TypeArena,
    expr_store: ParamExprStore,
) -> Optional[TypeId]:
    if case .type_val(tv) = pv:
        return tv
    if case .singleton_val(tv) = pv:
        return tv
    if case .symbolic_param_expr(spe) = pv:
        if spe.is_valid() and Int(spe.raw) < len(expr_store.nodes):
            match expr_store.nodes[Int(spe.raw)]:
                case .param_decl_ref(d, _):
                    return type_arena.intern(TypeKind.param_decl_type(d))
                case .param_index_ref(d, i, _):
                    return type_arena.intern(TypeKind.param_index_type(d, i))
                case _:
                    pass
    return None


def _expand_to_param_list_segments_in_cf(
    item_eid: ParamExprId,
    mut out_elems: List[ParamExprId],
    mut residual: List[ParamExprId],
    mut all_concrete: Bool,
    elem_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
    depth: Int = 0,
) -> Optional[DiagId]:
    if depth > 8 or not item_eid.is_valid():
        all_concrete = False
        residual.append(item_eid)
        return None
    var is_unpacked = False
    var target_eid = item_eid
    if Int(item_eid.raw) < len(dm.arenas.param_exprs.nodes):
        if case .unpacked(inner) = dm.arenas.param_exprs.nodes[
            Int(item_eid.raw)
        ]:
            is_unpacked = True
            target_eid = inner
    var er = eval_param_expr_with_inliner(
        target_eid,
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        cf_ctx.memo.inliner,
        diag,
        eff_site,
        emit_div_zero_error=True,
    )
    if er.kind == EvalOutcomeKind.error_poisoned:
        return _eval_diag_id(er)
    var unw = _unwrap_param_list_pvalue(er.value, dm, cf_ctx)
    if unw:
        var u_pv = unw.value()[0]
        if case .param_list_val(_, espan) = u_pv:
            var elems = dm.arenas.param_exprs._snapshot_args(espan)
            if is_unpacked:
                for j in range(len(elems)):
                    var sub_r = eval_param_expr_with_inliner(
                        elems[j],
                        ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        cf_ctx.memo.inliner,
                        diag,
                        eff_site,
                        emit_div_zero_error=True,
                    )
                    if sub_r.kind == EvalOutcomeKind.error_poisoned:
                        return _eval_diag_id(sub_r)
                    var sub_unw = _unwrap_param_list_pvalue(
                        sub_r.value, dm, cf_ctx
                    )
                    if sub_unw:
                        if case .param_list_val(_, sub_span) = sub_unw.value()[
                            0
                        ]:
                            var se = dm.arenas.param_exprs._snapshot_args(
                                sub_span
                            )
                            for k in range(len(se)):
                                out_elems.append(se[k])
                            continue
                    all_concrete = False
                    if len(out_elems) > 0:
                        residual.append(
                            _pvalue_to_param_expr(
                                dm.arenas.param_exprs,
                                PValue.param_list_val(
                                    elem_tid,
                                    dm.arenas.param_exprs.push_args(
                                        ImmSpan(out_elems)
                                    ),
                                ),
                            )
                        )
                        out_elems.clear()
                    residual.append(
                        _pvalue_to_param_expr(
                            dm.arenas.param_exprs, sub_r.value
                        )
                    )
                return None
            for j in range(len(elems)):
                out_elems.append(elems[j])
            return None
    if case .type_val(ttid) = er.value:
        var ct = dm.arenas.types.resolve_canonical(ttid)
        if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
            if case .tuple_type(tspan) = dm.arenas.types.get(ct).kind:
                var tv = dm.arenas.types.type_slice_view(tspan)
                for j in range(len(tv)):
                    out_elems.append(dm.arenas.param_exprs.make_type(tv[j]))
                return None
    all_concrete = False
    if len(out_elems) > 0:
        residual.append(
            _pvalue_to_param_expr(
                dm.arenas.param_exprs,
                PValue.param_list_val(
                    elem_tid,
                    dm.arenas.param_exprs.push_args(ImmSpan(out_elems)),
                ),
            )
        )
        out_elems.clear()
    var res_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, er.value)
    if is_unpacked:
        res_pe = dm.arenas.param_exprs.intern(ParamExprNode.unpacked(res_pe))
    residual.append(res_pe)
    return None


def _eval_param_list_concat_in_cf(
    lists: List[ParamExprId],
    elem_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> EvalResult:
    var out_elems = List[ParamExprId]()
    var residual = List[ParamExprId]()
    var all_concrete = True
    for i in range(len(lists)):
        if case .some(err_d) = _expand_to_param_list_segments_in_cf(
            lists[i],
            out_elems,
            residual,
            all_concrete,
            elem_tid,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
        ):
            return EvalResult.failed(err_d)
    if all_concrete:
        return EvalResult.ok(
            PValue.param_list_val(
                elem_tid, dm.arenas.param_exprs.push_args(ImmSpan(out_elems))
            )
        )
    if len(out_elems) > 0:
        residual.append(
            _pvalue_to_param_expr(
                dm.arenas.param_exprs,
                PValue.param_list_val(
                    elem_tid,
                    dm.arenas.param_exprs.push_args(ImmSpan(out_elems)),
                ),
            )
        )
    if len(residual) == 1:
        var r0 = residual[0]
        var r0_is_unpacked = False
        if r0.is_valid() and Int(r0.raw) < len(dm.arenas.param_exprs.nodes):
            if case .unpacked(_) = dm.arenas.param_exprs.nodes[Int(r0.raw)]:
                r0_is_unpacked = True
        if not r0_is_unpacked:
            return EvalResult.ok(PValue.symbolic_param_expr(r0))
    var list_tid = dm.arenas.types.intern(TypeKind.param_list_type(elem_tid))
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            dm.arenas.param_exprs.intern(
                ParamExprNode.param_list_concat(
                    dm.arenas.param_exprs.push_args(ImmSpan(residual)), list_tid
                )
            )
        )
    )


def _eval_param_list_of_in_cf(
    elem_tid: TypeId,
    items: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> EvalResult:
    var has_unpacked = False
    for i in range(len(items)):
        if items[i].is_valid() and Int(items[i].raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .unpacked(_) = dm.arenas.param_exprs.nodes[
                Int(items[i].raw)
            ]:
                has_unpacked = True
                break
    if not has_unpacked:
        return eval_param_list_of(
            elem_tid,
            ImmSpan(items),
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            cf_ctx.memo.inliner,
            diag,
            eff_site,
        )
    var c_elem = dm.arenas.types.resolve_canonical(elem_tid)
    var concrete_run = List[ParamExprId]()
    var segments = List[ParamExprId]()
    var has_symbolic_unpacked = False
    for i in range(len(items)):
        if items[i].is_valid() and Int(items[i].raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .unpacked(inner) = dm.arenas.param_exprs.nodes[
                Int(items[i].raw)
            ]:
                var ir = eval_param_expr_with_inliner(
                    inner,
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    cf_ctx.memo.inliner,
                    diag,
                    eff_site,
                    emit_div_zero_error=True,
                )
                if ir.kind == EvalOutcomeKind.error_poisoned:
                    return ir^
                var unw = _unwrap_param_list_pvalue(ir.value, dm, cf_ctx)
                if unw:
                    if case .param_list_val(_, espan) = unw.value()[0]:
                        var sn = dm.arenas.param_exprs._snapshot_args(espan)
                        for j in range(len(sn)):
                            concrete_run.append(sn[j])
                        continue
                has_symbolic_unpacked = True
                if len(concrete_run) > 0:
                    segments.append(
                        _pvalue_to_param_expr(
                            dm.arenas.param_exprs,
                            PValue.param_list_val(
                                c_elem,
                                dm.arenas.param_exprs.push_args(
                                    ImmSpan(concrete_run)
                                ),
                            ),
                        )
                    )
                    concrete_run.clear()
                segments.append(
                    _pvalue_to_param_expr(dm.arenas.param_exprs, ir.value)
                )
                continue
        var er = eval_param_expr_with_inliner(
            items[i],
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            cf_ctx.memo.inliner,
            diag,
            eff_site,
            emit_div_zero_error=True,
        )
        if er.kind == EvalOutcomeKind.error_poisoned:
            return er^
        concrete_run.append(
            _pvalue_to_param_expr(dm.arenas.param_exprs, er.value)
        )
    if has_symbolic_unpacked:
        if len(concrete_run) > 0:
            segments.append(
                _pvalue_to_param_expr(
                    dm.arenas.param_exprs,
                    PValue.param_list_val(
                        c_elem,
                        dm.arenas.param_exprs.push_args(ImmSpan(concrete_run)),
                    ),
                )
            )
        if len(segments) == 1:
            return EvalResult.ok(PValue.symbolic_param_expr(segments[0]))
        return eval_param_list_concat(
            ImmSpan(segments),
            c_elem,
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            cf_ctx.memo.inliner,
            diag,
            eff_site,
        )
    return EvalResult.ok(
        PValue.param_list_val(
            c_elem, dm.arenas.param_exprs.push_args(ImmSpan(concrete_run))
        )
    )


def _lookup_std_struct_type_for_cf(
    tname: String,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    scope: ScopeId,
    eff_site: FileSpan,
) -> Optional[TypeId]:
    var sym = dm.arenas.interner.intern(tname)
    var scopes_to_try = List[ScopeId]()
    if scope.is_valid():
        scopes_to_try.append(scope)
    if dm.pg.top_level_scope.is_valid() and dm.pg.top_level_scope != scope:
        scopes_to_try.append(dm.pg.top_level_scope)
    for si in range(len(scopes_to_try)):
        try:
            var hits = dm.lookup_in_scope_with_wildcards(
                diag, scopes_to_try[si], sym, eff_site
            )
            for hi in range(len(hits)):
                var cand = _unwrap_import_decl(dm, diag, hits[hi], eff_site)
                if (
                    dm.arenas.decls.is_valid_id(cand)
                    and dm.arenas.decls.get_entry(cand).kind
                    == DeclKind.struct_decl
                    and dm.is_std_package_decl(cand)
                ):
                    return dm.arenas.types.intern(
                        TypeKind.struct_type(cand, SliceSpan.EMPTY)
                    )
        except:
            pass
    var phits = dm.lookup_prelude_symbol(diag, sym)
    for pi in range(len(phits)):
        var cand = _unwrap_import_decl(dm, diag, phits[pi], eff_site)
        if (
            dm.arenas.decls.is_valid_id(cand)
            and dm.arenas.decls.get_entry(cand).kind == DeclKind.struct_decl
            and dm.is_std_package_decl(cand)
        ):
            return dm.arenas.types.intern(
                TypeKind.struct_type(cand, SliceSpan.EMPTY)
            )
    return None


def _collect_req_trait_refs_for_cf(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut out_trefs: List[TraitRefId],
    eff_site: FileSpan,
    depth: Int = 0,
):
    """Expands a trait bound type (`Copyable`, `Copyable & Movable`,
    `Some[Writable]`, or trait alias `KeyElement`) into canonical `TraitRefId`s.
    """
    if depth > 8 or not tid.is_valid():
        return
    var tc = dm.arenas.types.resolve_canonical(tid)
    for _ in range(4):
        if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
            return
        if case .meta_type(mi) = dm.arenas.types.get(tc).kind:
            tc = dm.arenas.types.resolve_canonical(mi)
        else:
            break
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return
    match dm.arenas.types.get(tc).kind:
        case .trait_type(tr_raw):
            var tr_c = tr_raw
            if tr_c.is_valid() and Int(tr_c.raw) < Int(
                dm.arenas.traits.count()
            ):
                var orig_td = dm.arenas.traits.get(tr_c).decl
                var tr_d = _unwrap_import_decl(dm, diag, orig_td, eff_site)
                if dm.arenas.decls.is_valid_id(tr_d):
                    var te = dm.arenas.decls.get_entry(tr_d).copy()
                    if te.kind == DeclKind.alias_decl and not te.is_erroneous:
                        if not dm.arenas.decls.has_body(
                            tr_d
                        ) and not dm.active_decls.contains(tr_d):
                            try:
                                _ = dm.materialize_decl_body(
                                    diag, tr_d, eff_site
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_body(tr_d):
                            if case .some(cv_tr) = dm.arenas.decls.get_body(
                                tr_d
                            ).comptime_value:
                                match cv_tr:
                                    case .type_val(tv_tr) | .singleton_val(
                                        tv_tr
                                    ):
                                        if tv_tr.is_valid() and tv_tr != tc:
                                            _collect_req_trait_refs_for_cf(
                                                tv_tr,
                                                dm,
                                                diag,
                                                out_trefs,
                                                eff_site,
                                                depth + 1,
                                            )
                                            return
                                    case _:
                                        pass
                    if (
                        tr_d != orig_td
                        and dm.arenas.traits.get(tr_c).params.is_empty()
                    ):
                        tr_c = dm.arenas.traits.intern_simple(tr_d)
            out_trefs.append(tr_c)
        case .trait_intersection(tsp):
            var tv = dm.arenas.types.trait_ref_slice_view(tsp)
            var tlist = List[TraitRefId](capacity=len(tv))
            for i in range(len(tv)):
                tlist.append(tv[i])
            for i in range(len(tlist)):
                var m_tid = dm.arenas.types.intern(
                    TypeKind.trait_type(tlist[i])
                )
                _collect_req_trait_refs_for_cf(
                    m_tid, dm, diag, out_trefs, eff_site, depth + 1
                )
        case .some_trait(st_in):
            _collect_req_trait_refs_for_cf(
                st_in, dm, diag, out_trefs, eff_site, depth + 1
            )
        case _:
            pass


def _materialize_conformance_closure_for_cf(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    root_tid: TypeId,
    root_sd: DeclId,
    req_trefs: List[TraitRefId],
    eff_site: FileSpan,
):
    """Lazily materializes signatures for `root_sd`, nested concrete struct
    parameter arguments (e.g. `Int` inside `List[Int]`), and the full parent
    trait inheritance closure so `check_conformance_with_assumptions` sees exact
    `.mojoc`/`.mojo` conformances."""
    var struct_q = List[DeclId]()
    var struct_seen = Set[DeclId]()
    var type_q: List[Tuple[TypeId, Int]] = [(root_tid, 0)]
    var type_seen = Set[TypeId]()
    if dm.arenas.decls.is_valid_id(root_sd):
        struct_q.append(root_sd)
        struct_seen.add(root_sd)
    var tqi = 0
    while tqi < len(type_q) and tqi < 32:
        var cur_t = dm.arenas.types.resolve_canonical(type_q[tqi][0])
        var cur_d = type_q[tqi][1]
        tqi += 1
        if (
            not cur_t.is_valid()
            or Int(cur_t.raw) >= Int(dm.arenas.types.count())
            or cur_t in type_seen
        ):
            continue
        type_seen.add(cur_t)
        if case .struct_type(sd_r, psp_r) = dm.arenas.types.get(cur_t).kind:
            var sd_rc = sd_r
            var psp_rc = psp_r
            var sd_u = _unwrap_import_decl(dm, diag, sd_rc, eff_site)
            if dm.arenas.decls.is_valid_id(sd_u) and sd_u not in struct_seen:
                struct_seen.add(sd_u)
                struct_q.append(sd_u)
            if cur_d < 4 and not psp_rc.is_empty():
                var pv = dm.arenas.types.param_slice_view(psp_rc)
                var pe_snap = List[ParamExprId](capacity=len(pv))
                for pi in range(len(pv)):
                    pe_snap.append(pv[pi])
                for pi in range(len(pe_snap)):
                    var ppe = pe_snap[pi]
                    if ppe.is_valid() and Int(ppe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(ppe.raw)]:
                            case .value(.type_val(it)) | .value(
                                .singleton_val(it)
                            ) | .type_param(it, _):
                                if it.is_valid():
                                    type_q.append((it, cur_d + 1))
                            case _:
                                pass
    var trait_q = List[DeclId]()
    var trait_seen = Set[DeclId]()
    for ri in range(len(req_trefs)):
        var tr = req_trefs[ri]
        if tr.is_valid() and Int(tr.raw) < Int(dm.arenas.traits.count()):
            var td = _unwrap_import_decl(
                dm, diag, dm.arenas.traits.get(tr).decl, eff_site
            )
            if dm.arenas.decls.is_valid_id(td) and td not in trait_seen:
                trait_seen.add(td)
                trait_q.append(td)
    for si in range(len(struct_q)):
        var sd = struct_q[si]
        if not dm.arenas.decls.has_signature(
            sd
        ) and not dm.active_decls.contains(sd):
            try:
                _ = dm.resolve_decl_signature(diag, sd, eff_site)
            except:
                pass
        if dm.arenas.decls.has_signature(sd):
            var cs_v = dm.arenas.decls.conformance_specs_view(
                dm.arenas.decls.get_signature(sd).conformances
            )
            var cs_trs = List[TraitRefId](capacity=len(cs_v))
            for ci in range(len(cs_v)):
                cs_trs.append(cs_v[ci].trait_ref)
            for ci in range(len(cs_trs)):
                var ctr = cs_trs[ci]
                if ctr.is_valid() and Int(ctr.raw) < Int(
                    dm.arenas.traits.count()
                ):
                    var ctd = _unwrap_import_decl(
                        dm, diag, dm.arenas.traits.get(ctr).decl, eff_site
                    )
                    if (
                        dm.arenas.decls.is_valid_id(ctd)
                        and ctd not in trait_seen
                    ):
                        trait_seen.add(ctd)
                        trait_q.append(ctd)
        var cids = dm.arenas.conformances.conformances_for_target(sd)
        for ci in range(len(cids)):
            var ctr = dm.arenas.conformances.get(cids[ci]).spec.trait_ref
            if ctr.is_valid() and Int(ctr.raw) < Int(dm.arenas.traits.count()):
                var ctd = _unwrap_import_decl(
                    dm, diag, dm.arenas.traits.get(ctr).decl, eff_site
                )
                if dm.arenas.decls.is_valid_id(ctd) and ctd not in trait_seen:
                    trait_seen.add(ctd)
                    trait_q.append(ctd)
    var bqi = 0
    while bqi < len(trait_q) and bqi < 128:
        var td = trait_q[bqi]
        bqi += 1
        if not dm.arenas.decls.has_signature(
            td
        ) and not dm.active_decls.contains(td):
            try:
                _ = dm.resolve_decl_signature(diag, td, eff_site)
            except:
                pass
        if dm.arenas.decls.has_signature(td):
            var p_v = dm.arenas.decls.conformance_specs_view(
                dm.arenas.decls.get_signature(td).conformances
            )
            var p_trs = List[TraitRefId](capacity=len(p_v))
            for pi in range(len(p_v)):
                if not p_v[pi].is_negated:
                    p_trs.append(p_v[pi].trait_ref)
            for pi in range(len(p_trs)):
                var ptr = p_trs[pi]
                if ptr.is_valid() and Int(ptr.raw) < Int(
                    dm.arenas.traits.count()
                ):
                    var ptd = _unwrap_import_decl(
                        dm, diag, dm.arenas.traits.get(ptr).decl, eff_site
                    )
                    if (
                        dm.arenas.decls.is_valid_id(ptd)
                        and ptd not in trait_seen
                    ):
                        trait_seen.add(ptd)
                        trait_q.append(ptd)


def _ct_trait_decl_implies_target(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    start_td: DeclId,
    target_td: DeclId,
    eff_site: FileSpan,
) -> Bool:
    if not dm.arenas.decls.is_valid_id(
        start_td
    ) or not dm.arenas.decls.is_valid_id(target_td):
        return False
    var bfs = List[DeclId]()
    var seen = Set[DeclId]()
    var s_u = _unwrap_import_decl(dm, diag, start_td, eff_site)
    var t_u = _unwrap_import_decl(dm, diag, target_td, eff_site)
    bfs.append(s_u)
    seen.add(s_u)
    var bi = 0
    while bi < len(bfs) and bi < 64:
        var cur = bfs[bi]
        bi += 1
        if cur == t_u:
            return True
        if not dm.arenas.decls.has_signature(
            cur
        ) and not dm.active_decls.contains(cur):
            try:
                _ = dm.resolve_decl_signature(diag, cur, eff_site)
            except:
                pass
        if dm.arenas.decls.has_signature(cur):
            var p_v = dm.arenas.decls.conformance_specs_view(
                dm.arenas.decls.get_signature(cur).conformances
            )
            var p_trs = List[TraitRefId](capacity=len(p_v))
            for pi in range(len(p_v)):
                if not p_v[pi].is_negated:
                    p_trs.append(p_v[pi].trait_ref)
            for pi in range(len(p_trs)):
                var ptr = p_trs[pi]
                if ptr.is_valid() and Int(ptr.raw) < Int(
                    dm.arenas.traits.count()
                ):
                    var ptd = _unwrap_import_decl(
                        dm, diag, dm.arenas.traits.get(ptr).decl, eff_site
                    )
                    if dm.arenas.decls.is_valid_id(ptd) and ptd not in seen:
                        seen.add(ptd)
                        bfs.append(ptd)
    return False


def _ct_struct_has_injected_or_extension_conformance(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    a_sd: DeclId,
    tr: TraitRefId,
    eff_site: FileSpan,
) -> Bool:
    if not dm.arenas.decls.is_valid_id(a_sd) or not tr.is_valid():
        return False
    if Int(tr.raw) >= Int(dm.arenas.traits.count()):
        return False
    var tr_d = _unwrap_import_decl(
        dm, diag, dm.arenas.traits.get(tr).decl, eff_site
    )
    if not dm.arenas.decls.is_valid_id(tr_d):
        return False
    var tr_bit = dm.arenas.std_symbols.trait_bit(tr_d)
    if tr_bit != 0:
        if (tr_bit & StdSymbols.TRAIT_BIT_ANY_TYPE) != 0:
            return True
        if (tr_bit & StdSymbols.TRAIT_BIT_DEINITABLE) != 0:
            var has_neg_deinit = False
            if dm.arenas.decls.has_signature(a_sd):
                var cs_span = dm.arenas.decls.get_signature(a_sd).conformances
                for ci in range(Int(cs_span.count)):
                    var cs_item = dm.arenas.decls.conformance_specs_view(
                        cs_span
                    )[ci]
                    if cs_item.is_negated and cs_item.trait_ref.is_valid():
                        if Int(cs_item.trait_ref.raw) < Int(
                            dm.arenas.traits.count()
                        ):
                            var ntd = _unwrap_import_decl(
                                dm,
                                diag,
                                dm.arenas.traits.get(cs_item.trait_ref).decl,
                                eff_site,
                            )
                            if ntd == tr_d:
                                has_neg_deinit = True
                                break
            if not has_neg_deinit:
                var cids = dm.arenas.conformances.conformances_for_target(a_sd)
                for ci in range(len(cids)):
                    var rec = dm.arenas.conformances.get(cids[ci]).copy()
                    if (
                        not rec.is_erroneous
                        and rec.spec.is_negated
                        and rec.spec.trait_ref.is_valid()
                        and Int(rec.spec.trait_ref.raw)
                        < Int(dm.arenas.traits.count())
                    ):
                        var ntd = _unwrap_import_decl(
                            dm,
                            diag,
                            dm.arenas.traits.get(rec.spec.trait_ref).decl,
                            eff_site,
                        )
                        if ntd == tr_d:
                            has_neg_deinit = True
                            break
            if not has_neg_deinit:
                return True
    # Also check positive unconditional conformances with unwrapped import decls
    # and same-module `.mojoc` / `.mojo` extensions not yet registered by Phase 3.
    var a_ent = dm.arenas.decls.get_entry(a_sd).copy()
    var ext_cands = List[DeclId]()
    if a_ent.owner_module.is_valid():
        if case .some(slst) = dm.source_extension_table.find(
            (a_ent.owner_module, a_ent.name_sym)
        ):
            for i in range(len(slst)):
                ext_cands.append(slst[i])
        var pdecls = List[DeclId]()
        if a_ent.parent_decl.is_valid():
            pdecls.append(a_ent.parent_decl)
        if dm.pg.has_module(a_ent.owner_module):
            var h = dm.pg.get_handle(a_ent.owner_module)
            if h.root_decl.is_valid():
                pdecls.append(h.root_decl)
            if case .some(id0) = dm.pg.init_decl_of_package.find(
                a_ent.owner_module
            ):
                if id0.is_valid():
                    pdecls.append(id0)
        for pi in range(len(pdecls)):
            if case .some(mlst) = dm.mojoc.extension_table.find(
                (pdecls[pi], a_ent.name_sym)
            ):
                for i in range(len(mlst)):
                    ext_cands.append(mlst[i])
    for ei in range(len(ext_cands)):
        var ed = ext_cands[ei]
        if not dm.arenas.decls.is_valid_id(ed):
            continue
        if dm.arenas.decls.get_entry(ed).is_erroneous:
            continue
        if not dm.arenas.decls.has_signature(
            ed
        ) and not dm.active_decls.contains(ed):
            try:
                _ = dm.resolve_decl_signature(diag, ed, eff_site)
            except:
                pass
        if not dm.arenas.decls.has_signature(ed):
            continue
        var ecs_v = dm.arenas.decls.conformance_specs_view(
            dm.arenas.decls.get_signature(ed).conformances
        )
        var e_trs = List[TraitRefId]()
        for ci in range(len(ecs_v)):
            if not ecs_v[ci].is_negated and not ecs_v[ci].condition.is_valid():
                e_trs.append(ecs_v[ci].trait_ref)
        for ci in range(len(e_trs)):
            var etr = e_trs[ci]
            if etr.is_valid() and Int(etr.raw) < Int(dm.arenas.traits.count()):
                var etd = dm.arenas.traits.get(etr).decl
                if _ct_trait_decl_implies_target(dm, diag, etd, tr_d, eff_site):
                    return True
    return False


struct _EvalVariadicConformanceOracle[
    ctx_o: MutOrigin,
    cf_o: MutOrigin,
](VariadicElementConformanceOracle):
    var ctx: Pointer[EvalContext, Self.ctx_o]
    var cf_ctx: Pointer[ComptimeCFContext, Self.cf_o]
    var req_trefs: List[TraitRefId]
    var req_trefs_init: Bool

    def __init__(
        out self,
        ctx: Pointer[EvalContext, Self.ctx_o],
        cf_ctx: Pointer[ComptimeCFContext, Self.cf_o],
    ) __accesses(none Self.ctx_o, none Self.cf_o):
        self.ctx = ctx
        self.cf_ctx = cf_ctx
        self.req_trefs = List[TraitRefId]()
        self.req_trefs_init = False

    def check_type_elem_conforms(
        mut self,
        ac_canon: TypeId,
        a_sd: DeclId,
        bound_tid: TypeId,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        span: FileSpan,
    ) -> Tuple[Bool, String]:
        if not self.req_trefs_init:
            _collect_req_trait_refs_for_cf(
                bound_tid, dm, diag, self.req_trefs, span, 0
            )
            self.req_trefs_init = True
        if len(self.req_trefs) == 0:
            return (True, String(""))
        if case .fn_type(_, _, _, _) = dm.arenas.types.get(ac_canon).kind:
            for ri in range(len(self.req_trefs)):
                var tr = self.req_trefs[ri]
                if not _ct_is_fn_builtin_lifecycle_trait(tr, dm):
                    return (
                        False,
                        String(
                            "TypeList element function type does not conform to"
                            " trait bound"
                        ),
                    )
            return (True, String(""))
        if not dm.arenas.decls.is_valid_id(a_sd):
            return (True, String(""))
        _materialize_conformance_closure_for_cf(
            dm, diag, ac_canon, a_sd, self.req_trefs, span
        )
        if not dm.arenas.decls.has_signature(a_sd):
            return (True, String(""))
        if dm.arenas.decls.get_entry(a_sd).is_erroneous:
            return (True, String(""))
        if not _type_id_is_concrete_cached(ac_canon, dm, self.cf_ctx[]):
            return (True, String(""))
        var has_inj_marker = False
        var existing_cids = dm.arenas.conformances.conformances_for_target(a_sd)
        for eci in range(len(existing_cids)):
            if (
                dm.arenas.conformances.get(existing_cids[eci]).source_kind
                == ConformanceSourceKind.compiler_injected
            ):
                has_inj_marker = True
                break
        for ri in range(len(self.req_trefs)):
            var tr = self.req_trefs[ri]
            if _ct_struct_has_injected_or_extension_conformance(
                dm, diag, a_sd, tr, span
            ):
                continue
            var v = check_conformance_with_assumptions(
                ac_canon,
                tr,
                self.ctx[],
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.conformances,
                dm.arenas.constraints,
                dm.arenas.decls,
                self.cf_ctx[].memo.inliner,
                diag,
                span,
            )
            if v == TriBool.no and not has_inj_marker:
                _ = dm.arenas.conformances.cache.pop(
                    ConformanceCacheKey(a_sd, tr, ac_canon),
                    TriBool.unknown,
                )
            if v == TriBool.no:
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
                return (
                    False,
                    String(
                        "'TypeList' parameter type '",
                        a_nm,
                        "' does not conform to trait '",
                        t_nm,
                        "'",
                    ),
                )
        return (True, String(""))

    def check_value_elem_compatible(
        mut self,
        elem: VariadicElemInfo,
        exp_val_tid: TypeId,
        has_explicit_bound: Bool,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        span: FileSpan,
    ) -> Tuple[Bool, String]:
        var ipe = elem.raw_pe
        if not ipe.is_valid() or Int(ipe.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return (True, String(""))
        var exp_vk = _ct_builtin_val_kind_of_type(
            exp_val_tid, dm, diag
        ) if exp_val_tid.is_valid() else UInt8(0)
        var exp_sd = DeclId.INVALID
        if exp_val_tid.is_valid():
            var elem_c = dm.arenas.types.resolve_canonical(exp_val_tid)
            if elem_c.is_valid() and Int(elem_c.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(esd_r, _) = dm.arenas.types.get(
                    elem_c
                ).kind:
                    exp_sd = _unwrap_import_decl(dm, diag, esd_r, span)
        var ivk = UInt8(0)
        var item_sd = DeclId.INVALID
        match dm.arenas.param_exprs.nodes[Int(ipe.raw)]:
            case .value(.int_val(_, _)):
                ivk = 1
            case .value(.float_val(_, _)):
                ivk = 2
            case .value(.string_val(_)):
                ivk = 3
            case .value(.bool_val(_)):
                ivk = 4
            case .value(.dtype_val(_)):
                ivk = 5
            case .value(.struct_val(sv_t, _)):
                var sv_tc = sv_t
                ivk = _ct_builtin_val_kind_of_type(sv_tc, dm, diag)
                var svc = dm.arenas.types.resolve_canonical(sv_tc)
                if svc.is_valid() and Int(svc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(isd_r, _) = dm.arenas.types.get(
                        svc
                    ).kind:
                        item_sd = _unwrap_import_decl(dm, diag, isd_r, span)
            case _:
                pass
        if exp_vk != 0 and ivk != 0 and exp_vk != ivk:
            if not (has_explicit_bound and ivk == 1 and exp_vk == 2):
                return (False, String("ParameterList element type mismatch"))
        elif (
            exp_vk == 0
            and ivk == 0
            and dm.arenas.decls.is_valid_id(exp_sd)
            and dm.arenas.decls.is_valid_id(item_sd)
            and exp_sd != item_sd
        ):
            return (False, String("ParameterList element type mismatch"))
        return (True, String(""))


def _eval_param_list_static_op[
    H: ComptimeEvalDispatch
](
    type_name: String,
    op_name: String,
    sub_span: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> EvalResult:
    var is_tl = (
        StdSymbols.classify_name(type_name)[0] == StdSymbolKind.type_list
    )
    var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var elem_tid = dm.arenas.types.type_type() if is_tl else idx_tid
    var has_explicit_elem_tid = False
    var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_span)
    var s_items = List[AstCallArg](capacity=len(sview))
    for i in range(len(sview)):
        s_items.append(sview[i])

    if (
        op_name == "tabulate"
        or op_name == "Tabulate"
        or op_name == "splat"
        or op_name == "Splat"
    ):
        var pos_vals = List[PValue]()
        var count_pv: Optional[PValue] = None
        var second_pv: Optional[PValue] = None
        for i in range(len(s_items)):
            var arg = s_items[i]
            var er = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                arg.value,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if er.kind == EvalOutcomeKind.error_poisoned:
                return er^
            if arg.keyword_sym != 0:
                var kw_name = String(
                    dm.arenas.interner.resolve_ref(arg.keyword_sym)
                )
                if (is_tl and kw_name == "Trait") or (
                    not is_tl and (kw_name == "type" or kw_name == "T")
                ):
                    if case .some(tv) = _extract_type_from_pvalue(er.value):
                        elem_tid = tv
                elif kw_name == "count":
                    count_pv = er.value
                elif (
                    kw_name == "Mapper"
                    or kw_name == "value"
                    or kw_name == "type"
                    or (is_tl and kw_name == "T")
                ):
                    second_pv = er.value
            else:
                pos_vals.append(er.value)
        if not count_pv and len(pos_vals) >= 1:
            count_pv = pos_vals[0]
        if not second_pv and len(pos_vals) >= 2:
            second_pv = pos_vals[1]
        if not count_pv or not second_pv:
            var did = ctx._emit_diag(
                diag,
                "invalid-param-args",
                eff_site,
                String(
                    type_name,
                    ".",
                    op_name,
                    " requires count and element/mapper arguments",
                ),
            )
            return EvalResult.failed(did)
        if case .some(merr) = _ensure_mojoc_mapper_materialized(
            second_pv.value(), dm, diag, ctx, cf_ctx, eff_site
        ):
            return EvalResult.failed(merr)
        var cnt_eid = _pvalue_to_param_expr(
            dm.arenas.param_exprs, count_pv.value()
        )
        var sec_eid = _pvalue_to_param_expr(
            dm.arenas.param_exprs, second_pv.value()
        )
        if op_name == "splat" or op_name == "Splat":
            return _wrap_param_list_as_type_val(
                eval_param_list_splat(
                    cnt_eid,
                    sec_eid,
                    elem_tid,
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    cf_ctx.memo.inliner,
                    diag,
                    eff_site,
                ),
                is_tl,
                elem_tid,
                dm,
                diag,
                scope,
                eff_site,
            )
        if case .int_val(cnt_v, _) = count_pv.value():
            if (
                cnt_v > 0
                and UInt64(cnt_v) < ctx.budget.max_loop_iters
                and _is_any_alias_mapper(second_pv.value(), dm, diag, eff_site)
            ):
                var out_pes = List[ParamExprId](capacity=Int(cnt_v))
                for i in range(Int(cnt_v)):
                    if not ctx.budget.consume_step():
                        if ctx.budget.was_cancelled:
                            return EvalResult.failed(DiagId.INVALID)
                        var did = ctx._emit_diag(
                            diag,
                            "comptime-step-limit",
                            eff_site,
                            "tabulate exceeded comptime step limit",
                        )
                        return EvalResult.failed(did)
                    var cargs: List[PValue] = [
                        PValue.int_val(Int64(i), idx_tid)
                    ]
                    var mr = _eval_combinator_mapper_unified[H](
                        second_pv.value(),
                        sec_eid,
                        cargs,
                        elem_tid,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_site,
                    )
                    if mr.kind == EvalOutcomeKind.error_poisoned:
                        return mr^
                    out_pes.append(
                        _pvalue_to_param_expr(dm.arenas.param_exprs, mr.value)
                    )
                return _wrap_param_list_as_type_val(
                    EvalResult.ok(
                        PValue.param_list_val(
                            elem_tid,
                            dm.arenas.param_exprs.push_args(ImmSpan(out_pes)),
                        )
                    ),
                    is_tl,
                    elem_tid,
                    dm,
                    diag,
                    scope,
                    eff_site,
                )
        return _wrap_param_list_as_type_val(
            eval_param_list_tabulate(
                cnt_eid,
                sec_eid,
                elem_tid,
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cf_ctx.memo.inliner,
                diag,
                eff_site,
            ),
            is_tl,
            elem_tid,
            dm,
            diag,
            scope,
            eff_site,
        )

    if (
        op_name == "concat"
        or op_name == "Concat"
        or op_name == "_concat"
        or op_name == "_Concat"
    ):
        var list_eids = List[ParamExprId]()
        for i in range(len(s_items)):
            var arg = s_items[i]
            if arg.keyword_sym != 0:
                var kw_name = String(
                    dm.arenas.interner.resolve_ref(arg.keyword_sym)
                )
                if (is_tl and kw_name == "Trait") or (
                    not is_tl and (kw_name == "type" or kw_name == "T")
                ):
                    var tr = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        arg.value,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime=True,
                    )
                    if tr.kind == EvalOutcomeKind.error_poisoned:
                        return tr^
                    if case .some(tv) = _extract_type_from_pvalue(tr.value):
                        elem_tid = tv
                    continue
            var is_star = arg.unpack_style == AstArgUnpackStyle.star
            var inner_expr = arg.value
            var au = dm.files.asts[Int(ast_idx)].unwrap_parens(arg.value)
            if au.is_valid():
                var ak = dm.files.asts[Int(ast_idx)].get_expr(au).kind
                if case .unary_op(uop, uinner) = ak:
                    if uop == AstUnaryOp.unpack_star:
                        is_star = True
                        inner_expr = uinner
            var ar = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                inner_expr,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if ar.kind == EvalOutcomeKind.error_poisoned:
                return ar^
            var list_val = ar.value
            if case .some(unw) = _unwrap_param_list_pvalue(
                ar.value, dm, cf_ctx
            ):
                list_val = unw[0]
            if is_star:
                if case .param_list_val(_, espan) = list_val:
                    var sn = dm.arenas.param_exprs._snapshot_args(espan)
                    for si in range(len(sn)):
                        var item_pe = sn[si]
                        if item_pe.is_valid() and Int(item_pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(ipv) = dm.arenas.param_exprs.nodes[
                                Int(item_pe.raw)
                            ]:
                                if case .some(sub_unw) = (
                                    _unwrap_param_list_pvalue(ipv, dm, cf_ctx)
                                ):
                                    item_pe = _pvalue_to_param_expr(
                                        dm.arenas.param_exprs, sub_unw[0]
                                    )
                        list_eids.append(item_pe)
                    continue
                var sym_pe = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, list_val
                )
                list_eids.append(
                    dm.arenas.param_exprs.intern(ParamExprNode.unpacked(sym_pe))
                )
                continue
            list_eids.append(
                _pvalue_to_param_expr(dm.arenas.param_exprs, list_val)
            )
        var cres = _eval_param_list_concat_in_cf(
            list_eids, elem_tid, dm, diag, ctx, cf_ctx, eff_site
        )
        if is_tl:
            return _wrap_param_list_as_type_val(
                cres, True, elem_tid, dm, diag, scope, eff_site
            )
        return cres^

    var items = List[ParamExprId]()
    for i in range(len(s_items)):
        var arg = s_items[i]
        if arg.keyword_sym != 0:
            var kw_name = String(
                dm.arenas.interner.resolve_ref(arg.keyword_sym)
            )
            if (is_tl and kw_name == "Trait") or (
                not is_tl and (kw_name == "type" or kw_name == "T")
            ):
                var tr = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    arg.value,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=True,
                )
                if tr.kind == EvalOutcomeKind.error_poisoned:
                    return tr^
                if case .some(tv) = _extract_type_from_pvalue(tr.value):
                    elem_tid = tv
                    has_explicit_elem_tid = True
            continue
        if op_name == "empty_of" or op_name == "EmptyOf":
            var tr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                arg.value,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if tr.kind == EvalOutcomeKind.error_poisoned:
                return tr^
            if case .some(tv) = _extract_type_from_pvalue(tr.value):
                elem_tid = tv
            continue
        var is_star = arg.unpack_style == AstArgUnpackStyle.star
        var inner_expr = arg.value
        var au = dm.files.asts[Int(ast_idx)].unwrap_parens(arg.value)
        if au.is_valid():
            var ak = dm.files.asts[Int(ast_idx)].get_expr(au).kind
            if case .unary_op(uop, uinner) = ak:
                if uop == AstUnaryOp.unpack_star:
                    is_star = True
                    inner_expr = uinner
        if is_star:
            var sr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                inner_expr,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if sr.kind == EvalOutcomeKind.error_poisoned:
                return sr^
            var s_val = sr.value
            if case .some(unw) = _unwrap_param_list_pvalue(
                sr.value, dm, cf_ctx
            ):
                s_val = unw[0]
            if case .param_list_val(_, espan) = s_val:
                var sn = dm.arenas.param_exprs._snapshot_args(espan)
                for si in range(len(sn)):
                    items.append(sn[si])
            else:
                var pe = _pvalue_to_param_expr(dm.arenas.param_exprs, s_val)
                items.append(
                    dm.arenas.param_exprs.intern(ParamExprNode.unpacked(pe))
                )
        else:
            var er = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                arg.value,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=True,
            )
            if er.kind == EvalOutcomeKind.error_poisoned:
                return er^
            items.append(_pvalue_to_param_expr(dm.arenas.param_exprs, er.value))
    if op_name == "empty_of" or op_name == "EmptyOf":
        return _wrap_param_list_as_type_val(
            eval_param_list_empty_of(elem_tid, dm.arenas.param_exprs),
            is_tl,
            elem_tid,
            dm,
            diag,
            scope,
            eff_site,
        )
    if not is_tl and not has_explicit_elem_tid and len(items) > 0:
        for ii in range(len(items)):
            var ipe = items[ii]
            if ipe.is_valid() and Int(ipe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(ipv) = dm.arenas.param_exprs.nodes[Int(ipe.raw)]:
                    match ipv:
                        case .int_val(_, _):
                            elem_tid = idx_tid
                            break
                        case .string_val(_):
                            if case .some(st) = _lookup_std_struct_type_for_cf(
                                "String", dm, diag, scope, eff_site
                            ):
                                elem_tid = st
                            else:
                                elem_tid = dm.arenas.types.string_type()
                            break
                        case .bool_val(_):
                            if case .some(bt) = _lookup_std_struct_type_for_cf(
                                "Bool", dm, diag, scope, eff_site
                            ):
                                elem_tid = bt
                            else:
                                elem_tid = dm.arenas.types.intern(
                                    TypeKind.mlir_int_type(1, False)
                                )
                            break
                        case .float_val(_, _):
                            elem_tid = dm.arenas.types.intern(
                                TypeKind.pop_float_literal_type()
                            )
                            break
                        case .dtype_val(_):
                            elem_tid = dm.arenas.types.dtype_type()
                            break
                        case .struct_val(sv_tid, _):
                            if sv_tid.is_valid():
                                elem_tid = sv_tid
                                break
                        case _:
                            pass
    var var_infos = List[VariadicElemInfo](capacity=len(items))
    for ii in range(len(items)):
        var ipe = items[ii]
        var is_ty_el = False
        var is_non_ty = False
        var el_tid = TypeId.INVALID
        if ipe.is_valid() and Int(ipe.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(ipe.raw)]:
                case .value(.type_val(tv)) | .value(
                    .singleton_val(tv)
                ) | .type_param(tv, _):
                    is_ty_el = True
                    el_tid = tv
                case .value(.int_val(_, _)) | .value(.float_val(_, _)) | .value(
                    .string_val(_)
                ) | .value(.bool_val(_)) | .value(.dtype_val(_)) | .value(
                    .struct_val(_, _)
                ) | .value(
                    .simd_val(_, _)
                ) | .value(
                    .origin_val(_)
                ) | .value(
                    .none_val()
                ):
                    is_non_ty = True
                case .param_decl_ref(_, ptid) | .param_index_ref(_, _, ptid):
                    if ptid.is_valid() and Int(ptid.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        var ptc = dm.arenas.types.resolve_canonical(ptid)
                        if ptc.is_valid() and Int(ptc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(ptc).kind:
                                case (
                                    .mlir_index_type()
                                    | .mlir_int_type(_, _)
                                    | .pop_int_literal_type()
                                    | .pop_float_literal_type()
                                    | .dtype_type()
                                    | .string_type()
                                    | .struct_type(_, _)
                                ):
                                    is_non_ty = True
                                case _:
                                    pass
                case _:
                    pass
        var_infos.append(VariadicElemInfo(is_ty_el, is_non_ty, el_tid, ipe, ii))
    var val_oracle = _EvalVariadicConformanceOracle(
        Pointer(to=ctx), Pointer(to=cf_ctx)
    )
    var val_chk = validate_variadic_of_elements(
        is_tl,
        not is_tl,
        has_explicit_elem_tid,
        elem_tid,
        var_infos,
        val_oracle,
        dm,
        diag,
        eff_site,
    )
    if not val_chk[0]:
        var did_vl = ctx._emit_diag(diag, val_chk[1], eff_site, val_chk[2])
        return EvalResult.failed(did_vl)
    return _wrap_param_list_as_type_val(
        _eval_param_list_of_in_cf(
            elem_tid, items, dm, diag, ctx, cf_ctx, eff_site
        ),
        is_tl,
        elem_tid,
        dm,
        diag,
        scope,
        eff_site,
    )


def _snapshot_concrete_list_pvalues(
    list_pv: PValue, dm: DeclMaterializer
) -> Optional[Tuple[TypeId, List[PValue]]]:
    if case .param_list_val(etid, espan) = list_pv:
        var pes = dm.arenas.param_exprs._snapshot_args(espan)
        var pvs = List[PValue](capacity=len(pes))
        for i in range(len(pes)):
            var pe = pes[i]
            if pe.is_valid() and Int(pe.raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(pv) = dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                    pvs.append(pv)
                    continue
            pvs.append(PValue.symbolic_param_expr(pe))
        return (etid, pvs^)
    return None


def _eval_param_list_contains_in_cf(
    src_eid: ParamExprId,
    list_pv_in: PValue,
    needle_eid: ParamExprId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> EvalResult:
    var nr = eval_param_expr_with_inliner(
        needle_eid,
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        cf_ctx.memo.inliner,
        diag,
        eff_site,
        emit_div_zero_error=True,
    )
    if nr.kind == EvalOutcomeKind.error_poisoned:
        return nr^
    var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var n_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, nr.value)
    var conc = _snapshot_concrete_list_pvalues(list_pv_in, dm)
    if not conc:
        return EvalResult.ok(
            PValue.symbolic_param_expr(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_list_reduce(
                        dm.arenas.param_exprs.make_bool(False),
                        src_eid,
                        n_pe,
                        bool_tid,
                    )
                )
            )
        )
    var elems = conc.value()[1].copy()
    var unknown_pes = List[ParamExprId]()
    for i in range(len(elems)):
        var e_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, elems[i])
        var er = eval_param_expr_with_inliner(
            e_pe,
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            cf_ctx.memo.inliner,
            diag,
            eff_site,
            emit_div_zero_error=True,
        )
        if er.kind == EvalOutcomeKind.error_poisoned:
            return er^
        var nt_opt = _extract_type_or_param_decl_type(
            nr.value, dm.arenas.types, dm.arenas.param_exprs
        )
        var et_opt = _extract_type_or_param_decl_type(
            er.value, dm.arenas.types, dm.arenas.param_exprs
        )
        if nt_opt and et_opt:
            var nt = nt_opt.value()
            var et = et_opt.value()
            var memo = Dict[UInt64, Bool]()
            if unify_types(
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                nt,
                et,
                memo,
            ):
                return EvalResult.ok(PValue.bool_val(True))
            if _is_concrete_type_id_for_eq(
                nt, dm.arenas.types, dm.arenas.param_exprs, dm.arenas.origins
            ) and _is_concrete_type_id_for_eq(
                et, dm.arenas.types, dm.arenas.param_exprs, dm.arenas.origins
            ):
                continue
        var ev_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, er.value)
        if ev_pe == n_pe or ctx.assumptions.are_identical_under_assumptions(
            ev_pe, n_pe
        ):
            return EvalResult.ok(PValue.bool_val(True))
        var eq_args: List[ParamExprId] = [ev_pe, n_pe]
        var eq_pe = dm.arenas.param_exprs.fold_param_op(
            ParamOpCode.eq,
            dm.arenas.param_exprs.push_args(ImmSpan(eq_args)),
            bool_tid,
        )
        var v = prove_bool_expr(
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            PValue.symbolic_param_expr(eq_pe),
        )
        if v == TriBool.yes:
            return EvalResult.ok(PValue.bool_val(True))
        if v == TriBool.unknown:
            unknown_pes.append(eq_pe)
    if len(unknown_pes) > 0:
        var acc = unknown_pes[0]
        for ui in range(1, len(unknown_pes)):
            var or_args: List[ParamExprId] = [acc, unknown_pes[ui]]
            acc = dm.arenas.param_exprs.fold_param_op(
                ParamOpCode.logical_or,
                dm.arenas.param_exprs.push_args(ImmSpan(or_args)),
                bool_tid,
            )
        return EvalResult.ok(PValue.symbolic_param_expr(acc))
    return EvalResult.ok(PValue.bool_val(False))


def _eval_param_list_slice_in_cf(
    src_eid: ParamExprId,
    list_pv_in: PValue,
    default_elem_tid: TypeId,
    start_eid: ParamExprId,
    end_eid: ParamExprId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> EvalResult:
    var sr = eval_param_expr_with_inliner(
        start_eid,
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        cf_ctx.memo.inliner,
        diag,
        eff_site,
        emit_div_zero_error=True,
    )
    if sr.kind == EvalOutcomeKind.error_poisoned:
        return sr^
    var er = eval_param_expr_with_inliner(
        end_eid,
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        cf_ctx.memo.inliner,
        diag,
        eff_site,
        emit_div_zero_error=True,
    )
    if er.kind == EvalOutcomeKind.error_poisoned:
        return er^
    var conc_espan: Optional[SliceSpan] = None
    var elem_tid = default_elem_tid
    if case .param_list_val(etid, espan) = list_pv_in:
        if etid.is_valid():
            elem_tid = etid
        conc_espan = espan
    if conc_espan:
        if case .int_val(s_v, _) = sr.value:
            if case .int_val(e_v, _) = er.value:
                var elems = dm.arenas.param_exprs._snapshot_args(
                    conc_espan.value()
                )
                var n = Int64(len(elems))
                if s_v < 0 or e_v < 0 or s_v > n or e_v > n:
                    var did = ctx._emit_diag(
                        diag,
                        "param-list-oob",
                        eff_site,
                        "parameter list slice ["
                        + String(s_v)
                        + ":"
                        + String(e_v)
                        + "] out of bounds for length "
                        + String(n),
                    )
                    return EvalResult.failed(did)
                var out = List[ParamExprId]()
                if s_v <= e_v:
                    for i in range(Int(s_v), Int(e_v)):
                        out.append(elems[i])
                return EvalResult.ok(
                    PValue.param_list_val(
                        elem_tid, dm.arenas.param_exprs.push_args(ImmSpan(out))
                    )
                )
    var s_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, sr.value)
    var e_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, er.value)
    if s_pe == e_pe or ctx.assumptions.are_identical_under_assumptions(
        s_pe, e_pe
    ):
        return EvalResult.ok(PValue.param_list_val(elem_tid, SliceSpan.EMPTY))
    if case .int_val(s_v, _) = sr.value:
        if s_v == 0:
            if e_pe.is_valid() and Int(e_pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .param_list_size(sz_src) = dm.arenas.param_exprs.nodes[
                    Int(e_pe.raw)
                ]:
                    if sz_src == src_eid:
                        return EvalResult.ok(list_pv_in)
            if conc_espan:
                if case .int_val(e_v, _) = er.value:
                    if e_v == Int64(conc_espan.value().count):
                        return EvalResult.ok(list_pv_in)
    var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var list_tid = dm.arenas.types.intern(TypeKind.param_list_type(elem_tid))
    var empty_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.param_list_val(elem_tid, SliceSpan.EMPTY))
    )
    var diff_args: List[ParamExprId] = [e_pe, s_pe]
    var diff_pe = dm.arenas.param_exprs.fold_param_op(
        ParamOpCode.sub,
        dm.arenas.param_exprs.push_args(ImmSpan(diff_args)),
        idx_tid,
    )
    var max_args: List[ParamExprId] = [
        diff_pe,
        dm.arenas.param_exprs.make_int(0, idx_tid),
    ]
    var bounds_pe = dm.arenas.param_exprs.fold_param_op(
        ParamOpCode.max,
        dm.arenas.param_exprs.push_args(ImmSpan(max_args)),
        idx_tid,
    )
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            dm.arenas.param_exprs.intern(
                ParamExprNode.param_list_reduce(
                    empty_pe, src_eid, bounds_pe, list_tid
                )
            )
        )
    )


def _eval_param_list_member_op[
    H: ComptimeEvalDispatch
](
    list_pv_in: PValue,
    is_type_list: Bool,
    op_name: String,
    sub_span: SliceSpan,
    call_args: List[ExprId],
    file_id: FileId,
    ast_idx: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> EvalResult:
    """Dispatches all TypeList / ParameterList member combinators cleanly."""
    var src_eid = _pvalue_to_param_expr(dm.arenas.param_exprs, list_pv_in)
    var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var default_elem_tid = (
        dm.arenas.types.type_type() if is_type_list else idx_tid
    )
    if case .param_list_val(etid, _) = list_pv_in:
        if etid.is_valid():
            default_elem_tid = etid

    if op_name == "reverse" or op_name == "Reverse":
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
            is_type_list,
            default_elem_tid,
            dm,
            diag,
            scope,
            eff_site,
        )

    if op_name == "size" or op_name == "length":
        return eval_param_list_size(
            src_eid,
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            cf_ctx.memo.inliner,
            diag,
            eff_site,
        )

    var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_span)
    var s_items = List[AstCallArg](capacity=len(sview))
    for i in range(len(sview)):
        s_items.append(sview[i])

    # Evaluate subscript args (if any) and call args (for get(idx) / __getitem__(idx))
    var sub_evals = List[Tuple[UInt32, PValue]]()
    for i in range(len(s_items)):
        var er = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            s_items[i].value,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=True,
        )
        if er.kind == EvalOutcomeKind.error_poisoned:
            return er^
        sub_evals.append((s_items[i].keyword_sym, er.value))

    var call_evals = List[PValue]()
    for i in range(len(call_args)):
        var cr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            call_args[i],
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=True,
        )
        if cr.kind == EvalOutcomeKind.error_poisoned:
            return cr^
        call_evals.append(cr.value)

    if (
        op_name == "get"
        or op_name == "__getitem_param__"
        or op_name == "__getitem__"
    ):
        var idx_pv: Optional[PValue] = None
        for i in range(len(sub_evals)):
            if sub_evals[i][0] != 0:
                var kwn = String(
                    dm.arenas.interner.resolve_ref(sub_evals[i][0])
                )
                if kwn == "idx" or kwn == "index":
                    idx_pv = sub_evals[i][1]
                    break
        if not idx_pv and len(sub_evals) >= 1:
            idx_pv = sub_evals[len(sub_evals) - 1][1]
        if not idx_pv and len(call_evals) >= 1:
            idx_pv = call_evals[0]
        if not idx_pv:
            var did = ctx._emit_diag(
                diag,
                "invalid-param-args",
                eff_site,
                String(op_name, " requires an index argument"),
            )
            return EvalResult.failed(did)
        var idx_eid = _pvalue_to_param_expr(
            dm.arenas.param_exprs, idx_pv.value()
        )
        return eval_param_list_get(
            src_eid,
            idx_eid,
            default_elem_tid,
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            cf_ctx.memo.inliner,
            diag,
            eff_site,
        )

    if op_name == "all_conforms_to":
        var tr_pv: Optional[PValue] = None
        if len(sub_evals) >= 1:
            tr_pv = sub_evals[0][1]
        if tr_pv:
            if case .some(ttid) = _extract_type_from_pvalue(tr_pv.value()):
                _materialize_conformance_targets(
                    ttid, list_pv_in, dm, diag, eff_site
                )
                return eval_param_list_all_conforms_to(
                    src_eid,
                    ttid,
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
                    eff_site,
                )
        var did = ctx._emit_diag(
            diag,
            "invalid-param-args",
            eff_site,
            "all_conforms_to requires a trait type argument",
        )
        return EvalResult.failed(did)

    if op_name == "contains":
        if len(sub_evals) < 1:
            var did = ctx._emit_diag(
                diag,
                "invalid-param-args",
                eff_site,
                "contains requires a value/type argument",
            )
            return EvalResult.failed(did)
        var needle_eid = _pvalue_to_param_expr(
            dm.arenas.param_exprs, sub_evals[0][1]
        )
        return _eval_param_list_contains_in_cf(
            src_eid, list_pv_in, needle_eid, dm, diag, ctx, cf_ctx, eff_site
        )

    if (
        op_name == "slice"
        or StdSymbols.classify_name(op_name)[0] == StdSymbolKind.slice
    ):
        var start_pv: Optional[PValue] = None
        var end_pv: Optional[PValue] = None
        var pos_slice = List[PValue]()
        for i in range(len(sub_evals)):
            if sub_evals[i][0] != 0:
                var kwn = String(
                    dm.arenas.interner.resolve_ref(sub_evals[i][0])
                )
                if kwn == "start":
                    start_pv = sub_evals[i][1]
                elif kwn == "end":
                    end_pv = sub_evals[i][1]
            else:
                pos_slice.append(sub_evals[i][1])
        if not start_pv and len(pos_slice) >= 1:
            start_pv = pos_slice[0]
        if not end_pv and len(pos_slice) >= 2:
            end_pv = pos_slice[1]
        var start_eid = _pvalue_to_param_expr(
            dm.arenas.param_exprs, start_pv.value()
        ) if start_pv else dm.arenas.param_exprs.make_int(0, idx_tid)
        var end_eid: ParamExprId
        if end_pv:
            end_eid = _pvalue_to_param_expr(
                dm.arenas.param_exprs, end_pv.value()
            )
        else:
            var sz_r = eval_param_list_size(
                src_eid,
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cf_ctx.memo.inliner,
                diag,
                eff_site,
            )
            if sz_r.kind == EvalOutcomeKind.error_poisoned:
                return sz_r^
            end_eid = _pvalue_to_param_expr(dm.arenas.param_exprs, sz_r.value)
        return _wrap_param_list_as_type_val(
            _eval_param_list_slice_in_cf(
                src_eid,
                list_pv_in,
                default_elem_tid,
                start_eid,
                end_eid,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            ),
            is_type_list,
            default_elem_tid,
            dm,
            diag,
            scope,
            eff_site,
        )

    if (
        op_name == "map"
        or op_name == "Map"
        or op_name == "map_to_values"
        or op_name == "MapToValues"
        or op_name == "map_to_type"
        or op_name == "MapToType"
    ):
        var is_map_to_vals = (
            op_name == "map_to_values" or op_name == "MapToValues"
        )
        var is_map_to_type = op_name == "map_to_type" or op_name == "MapToType"
        var res_is_tl = is_map_to_type or (
            is_tl_compat(is_type_list) and not is_map_to_vals
        )
        var target_elem_tid = (
            dm.arenas.types.type_type() if not is_map_to_vals else idx_tid
        )
        var mapper_pv: Optional[PValue] = None
        var pos_map = List[PValue]()
        for i in range(len(sub_evals)):
            if sub_evals[i][0] != 0:
                var kwn = String(
                    dm.arenas.interner.resolve_ref(sub_evals[i][0])
                )
                if kwn == "ToTrait" or kwn == "Trait" or kwn == "ValueType":
                    if case .some(tv) = _extract_type_from_pvalue(
                        sub_evals[i][1]
                    ):
                        target_elem_tid = tv
                elif kwn == "Mapper":
                    mapper_pv = sub_evals[i][1]
            else:
                pos_map.append(sub_evals[i][1])
        if not mapper_pv:
            if len(pos_map) == 1:
                mapper_pv = pos_map[0]
            elif len(pos_map) >= 2:
                if case .some(tv) = _extract_type_from_pvalue(pos_map[0]):
                    target_elem_tid = tv
                mapper_pv = pos_map[1]
        if not mapper_pv:
            var did = ctx._emit_diag(
                diag,
                "invalid-param-args",
                eff_site,
                String(op_name, " requires a Mapper argument"),
            )
            return EvalResult.failed(did)
        if case .some(merr) = _ensure_mojoc_mapper_materialized(
            mapper_pv.value(), dm, diag, ctx, cf_ctx, eff_site
        ):
            return EvalResult.failed(merr)
        var mapper_eid = _pvalue_to_param_expr(
            dm.arenas.param_exprs, mapper_pv.value()
        )
        var conc = _snapshot_concrete_list_pvalues(list_pv_in, dm)
        if conc and _is_any_alias_mapper(mapper_pv.value(), dm, diag, eff_site):
            var pvs = conc.value()[1].copy()
            var out_pes = List[ParamExprId](capacity=len(pvs))
            for i in range(len(pvs)):
                if not ctx.budget.consume_step():
                    if ctx.budget.was_cancelled:
                        return EvalResult.failed(DiagId.INVALID)
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-step-limit",
                        eff_site,
                        "parameter list map exceeded comptime step limit",
                    )
                    return EvalResult.failed(did)
                var cargs: List[PValue] = [pvs[i]]
                var mr = _eval_combinator_mapper_unified[H](
                    mapper_pv.value(),
                    mapper_eid,
                    cargs,
                    target_elem_tid,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                )
                if mr.kind == EvalOutcomeKind.error_poisoned:
                    return mr^
                out_pes.append(
                    _pvalue_to_param_expr(dm.arenas.param_exprs, mr.value)
                )
            return _wrap_param_list_as_type_val(
                EvalResult.ok(
                    PValue.param_list_val(
                        target_elem_tid,
                        dm.arenas.param_exprs.push_args(ImmSpan(out_pes)),
                    )
                ),
                res_is_tl,
                target_elem_tid,
                dm,
                diag,
                scope,
                eff_site,
            )
        if is_map_to_vals:
            return _wrap_param_list_as_type_val(
                eval_param_list_map_to_values(
                    src_eid,
                    mapper_eid,
                    target_elem_tid,
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    cf_ctx.memo.inliner,
                    diag,
                    eff_site,
                ),
                res_is_tl,
                target_elem_tid,
                dm,
                diag,
                scope,
                eff_site,
            )
        if is_map_to_type:
            return _wrap_param_list_as_type_val(
                eval_param_list_map_to_type(
                    src_eid,
                    mapper_eid,
                    target_elem_tid,
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    cf_ctx.memo.inliner,
                    diag,
                    eff_site,
                ),
                res_is_tl,
                target_elem_tid,
                dm,
                diag,
                scope,
                eff_site,
            )
        return _wrap_param_list_as_type_val(
            eval_param_list_map(
                src_eid,
                mapper_eid,
                target_elem_tid,
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cf_ctx.memo.inliner,
                diag,
                eff_site,
            ),
            res_is_tl,
            target_elem_tid,
            dm,
            diag,
            scope,
            eff_site,
        )

    if op_name == "filter_idx" or op_name == "FilterIdx":
        var pred_pv: Optional[PValue] = None
        for i in range(len(sub_evals)):
            if sub_evals[i][0] != 0:
                var kwn = String(
                    dm.arenas.interner.resolve_ref(sub_evals[i][0])
                )
                if kwn == "Predicate" or kwn == "predicate":
                    pred_pv = sub_evals[i][1]
                    break
        if not pred_pv and len(sub_evals) >= 1:
            pred_pv = sub_evals[0][1]
        if not pred_pv:
            var did = ctx._emit_diag(
                diag,
                "invalid-param-args",
                eff_site,
                "filter_idx requires a Predicate argument",
            )
            return EvalResult.failed(did)
        if case .some(merr) = _ensure_mojoc_mapper_materialized(
            pred_pv.value(), dm, diag, ctx, cf_ctx, eff_site
        ):
            return EvalResult.failed(merr)
        var pred_eid = _pvalue_to_param_expr(
            dm.arenas.param_exprs, pred_pv.value()
        )
        var conc = _snapshot_concrete_list_pvalues(list_pv_in, dm)
        if not conc:
            var list_tid = dm.arenas.types.intern(
                TypeKind.param_list_type(default_elem_tid)
            )
            var empty_pe = dm.arenas.param_exprs.intern(
                ParamExprNode.value(
                    PValue.param_list_val(default_elem_tid, SliceSpan.EMPTY)
                )
            )
            return _wrap_param_list_as_type_val(
                EvalResult.ok(
                    PValue.symbolic_param_expr(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_list_reduce(
                                empty_pe, src_eid, pred_eid, list_tid
                            )
                        )
                    )
                ),
                is_type_list,
                default_elem_tid,
                dm,
                diag,
                scope,
                eff_site,
            )
        var elem_tid = conc.value()[0] if conc.value()[
            0
        ].is_valid() else default_elem_tid
        var pvs = conc.value()[1].copy()
        var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
        var list_tid = dm.arenas.types.intern(
            TypeKind.param_list_type(elem_tid)
        )
        var empty_list_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(elem_tid, SliceSpan.EMPTY)
            )
        )
        var kept_run = List[ParamExprId]()
        var segments = List[ParamExprId]()
        var saw_unknown = False
        for i in range(len(pvs)):
            if not ctx.budget.consume_step():
                if ctx.budget.was_cancelled:
                    return EvalResult.failed(DiagId.INVALID)
                var did = ctx._emit_diag(
                    diag,
                    "comptime-step-limit",
                    eff_site,
                    "parameter list filter_idx exceeded comptime step limit",
                )
                return EvalResult.failed(did)
            var pargs: List[PValue] = [
                pvs[i],
                PValue.int_val(Int64(i), idx_tid),
            ]
            var pr = _eval_combinator_mapper_unified[H](
                pred_pv.value(),
                pred_eid,
                pargs,
                bool_tid,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            )
            if pr.kind == EvalOutcomeKind.error_poisoned:
                return pr^
            var elem_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, pvs[i])
            var pv = prove_bool_expr(
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                pr.value,
            )
            if pv == TriBool.yes:
                kept_run.append(elem_pe)
            elif pv == TriBool.unknown:
                saw_unknown = True
                if len(kept_run) > 0:
                    segments.append(
                        _pvalue_to_param_expr(
                            dm.arenas.param_exprs,
                            PValue.param_list_val(
                                elem_tid,
                                dm.arenas.param_exprs.push_args(
                                    ImmSpan(kept_run)
                                ),
                            ),
                        )
                    )
                    kept_run.clear()
                var one_args: List[ParamExprId] = [elem_pe]
                var one_list_pe = _pvalue_to_param_expr(
                    dm.arenas.param_exprs,
                    PValue.param_list_val(
                        elem_tid,
                        dm.arenas.param_exprs.push_args(ImmSpan(one_args)),
                    ),
                )
                var cond_pe = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, pr.value
                )
                var sel_args: List[ParamExprId] = [
                    cond_pe,
                    one_list_pe,
                    empty_list_pe,
                ]
                segments.append(
                    dm.arenas.param_exprs.fold_param_op(
                        ParamOpCode.select,
                        dm.arenas.param_exprs.push_args(ImmSpan(sel_args)),
                        list_tid,
                    )
                )
        if not saw_unknown:
            return _wrap_param_list_as_type_val(
                EvalResult.ok(
                    PValue.param_list_val(
                        elem_tid,
                        dm.arenas.param_exprs.push_args(ImmSpan(kept_run)),
                    )
                ),
                is_type_list,
                elem_tid,
                dm,
                diag,
                scope,
                eff_site,
            )
        if len(kept_run) > 0:
            segments.append(
                _pvalue_to_param_expr(
                    dm.arenas.param_exprs,
                    PValue.param_list_val(
                        elem_tid,
                        dm.arenas.param_exprs.push_args(ImmSpan(kept_run)),
                    ),
                )
            )
        if len(segments) == 1:
            return _wrap_param_list_as_type_val(
                EvalResult.ok(PValue.symbolic_param_expr(segments[0])),
                is_type_list,
                elem_tid,
                dm,
                diag,
                scope,
                eff_site,
            )
        return _wrap_param_list_as_type_val(
            EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_list_concat(
                            dm.arenas.param_exprs.push_args(ImmSpan(segments)),
                            list_tid,
                        )
                    )
                )
            ),
            is_type_list,
            elem_tid,
            dm,
            diag,
            scope,
            eff_site,
        )

    if (
        op_name == "reduce"
        or op_name == "Reduce"
        or op_name == "reduce_idx"
        or op_name == "ReduceIdx"
    ):
        var include_idx = op_name == "reduce_idx" or op_name == "ReduceIdx"
        var res_tid = dm.arenas.types.type_type()
        var init_pv: Optional[PValue] = None
        var reducer_pv: Optional[PValue] = None
        var pos_red = List[PValue]()
        for i in range(len(sub_evals)):
            if sub_evals[i][0] != 0:
                var kwn = String(
                    dm.arenas.interner.resolve_ref(sub_evals[i][0])
                )
                if kwn == "FromAndTo":
                    if case .some(tv) = _extract_type_from_pvalue(
                        sub_evals[i][1]
                    ):
                        res_tid = tv
                elif kwn == "BaseVal":
                    init_pv = sub_evals[i][1]
                elif kwn == "Reducer":
                    reducer_pv = sub_evals[i][1]
            else:
                pos_red.append(sub_evals[i][1])
        if not init_pv and len(pos_red) >= 1:
            init_pv = pos_red[0]
        if not reducer_pv and len(pos_red) >= 2:
            reducer_pv = pos_red[1]
        if not init_pv or not reducer_pv:
            var did = ctx._emit_diag(
                diag,
                "invalid-param-args",
                eff_site,
                String(op_name, " requires BaseVal and Reducer arguments"),
            )
            return EvalResult.failed(did)
        if case .some(merr) = _ensure_mojoc_mapper_materialized(
            reducer_pv.value(), dm, diag, ctx, cf_ctx, eff_site
        ):
            return EvalResult.failed(merr)
        var init_eid = _pvalue_to_param_expr(
            dm.arenas.param_exprs, init_pv.value()
        )
        var red_eid = _pvalue_to_param_expr(
            dm.arenas.param_exprs, reducer_pv.value()
        )
        var conc = _snapshot_concrete_list_pvalues(list_pv_in, dm)
        if conc and _is_any_alias_mapper(
            reducer_pv.value(), dm, diag, eff_site
        ):
            var pvs = conc.value()[1].copy()
            var acc_val = init_pv.value()
            for i in range(len(pvs)):
                if not ctx.budget.consume_step():
                    if ctx.budget.was_cancelled:
                        return EvalResult.failed(DiagId.INVALID)
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-step-limit",
                        eff_site,
                        "parameter list reduce exceeded comptime step limit",
                    )
                    return EvalResult.failed(did)
                var rargs = List[PValue]()
                rargs.append(acc_val)
                rargs.append(pvs[i])
                if include_idx:
                    rargs.append(PValue.int_val(Int64(i), idx_tid))
                var rr = _eval_combinator_mapper_unified[H](
                    reducer_pv.value(),
                    red_eid,
                    rargs,
                    res_tid,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                )
                if rr.kind == EvalOutcomeKind.error_poisoned:
                    return rr^
                acc_val = rr.value
            return EvalResult.ok(acc_val)
        return eval_param_list_reduce(
            init_eid,
            src_eid,
            red_eid,
            res_tid,
            include_idx,
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            cf_ctx.memo.inliner,
            diag,
            eff_site,
        )

    if op_name == "any" or op_name == "all":
        var pred_pv: Optional[PValue] = None
        for i in range(len(sub_evals)):
            if sub_evals[i][0] != 0:
                var kwn = String(
                    dm.arenas.interner.resolve_ref(sub_evals[i][0])
                )
                if kwn == "predicate" or kwn == "Predicate":
                    pred_pv = sub_evals[i][1]
                    break
        if not pred_pv and len(sub_evals) >= 1:
            pred_pv = sub_evals[0][1]
        if not pred_pv:
            var did = ctx._emit_diag(
                diag,
                "invalid-param-args",
                eff_site,
                String(op_name, " requires a predicate argument"),
            )
            return EvalResult.failed(did)
        if case .some(merr) = _ensure_mojoc_mapper_materialized(
            pred_pv.value(), dm, diag, ctx, cf_ctx, eff_site
        ):
            return EvalResult.failed(merr)
        var pred_eid = _pvalue_to_param_expr(
            dm.arenas.param_exprs, pred_pv.value()
        )
        var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
        var is_any = op_name == "any"
        var conc = _snapshot_concrete_list_pvalues(list_pv_in, dm)
        if not conc:
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_list_reduce(
                            dm.arenas.param_exprs.make_bool(not is_any),
                            src_eid,
                            pred_eid,
                            bool_tid,
                        )
                    )
                )
            )
        var pvs = conc.value()[1].copy()
        var unknown_pes = List[ParamExprId]()
        for i in range(len(pvs)):
            var pargs: List[PValue] = [pvs[i]]
            var pr = _eval_combinator_mapper_unified[H](
                pred_pv.value(),
                pred_eid,
                pargs,
                bool_tid,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            )
            if pr.kind == EvalOutcomeKind.error_poisoned:
                return pr^
            var bv = prove_bool_expr(
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                pr.value,
            )
            if is_any and bv == TriBool.yes:
                return EvalResult.ok(PValue.bool_val(True))
            if not is_any and bv == TriBool.no:
                return EvalResult.ok(PValue.bool_val(False))
            if bv == TriBool.unknown:
                unknown_pes.append(
                    _pvalue_to_param_expr(dm.arenas.param_exprs, pr.value)
                )
        if len(unknown_pes) > 0:
            var acc_pe = unknown_pes[0]
            var fold_op = (
                ParamOpCode.logical_or if is_any else ParamOpCode.logical_and
            )
            for ui in range(1, len(unknown_pes)):
                var fargs: List[ParamExprId] = [acc_pe, unknown_pes[ui]]
                acc_pe = dm.arenas.param_exprs.fold_param_op(
                    fold_op,
                    dm.arenas.param_exprs.push_args(ImmSpan(fargs)),
                    bool_tid,
                )
            return EvalResult.ok(PValue.symbolic_param_expr(acc_pe))
        return EvalResult.ok(PValue.bool_val(not is_any))

    return EvalResult.ok(PValue.symbolic_param_expr(src_eid))


@always_inline
def is_tl_compat(is_type_list: Bool) -> Bool:
    return is_type_list
