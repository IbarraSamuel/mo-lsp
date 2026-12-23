"""Phase 4 comptime AST leaf expression evaluator (literals, decl_ref, ops, subscript)."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
)
from std.collections.string import atof
from std.hash import hash
from std.memory import bitcast
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import (
    DeclKind,
    DeclSignature,
    DeclOriginSource,
)
from mo_check.ir.ids import (
    DeclId,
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
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import (
    CANONICAL_NAN_BITS,
    PValue,
    ParamExprNode,
    ParamOpCode,
    _checked_add,
    _checked_floordiv,
    _checked_mod,
    _checked_mul,
    _checked_neg,
    _checked_sub,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import (
    DynamicMlirArgInfo,
    FnParamSpec,
    PassingKind,
    TypeKind,
    is_valid_mlir_type_head,
    resolve_mlir_primitive_type,
    validate_dynamic_mlir_type_fragments,
)
from mo_check.ir.transform import extract_origin_from_param_expr_with_types
from mo_check.loader.bridge_origins import (
    _extract_mlir_origin_attr,
    _origin_mut_opt,
    extract_origin_from_pvalue,
    intern_origin_union_poc,
)
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import (
    AstArgUnpackStyle,
    AstBinaryOp,
    AstCallArg,
    AstDictEntry,
    AstMagicKind,
    AstUnaryOp,
)
from .assumptions import (
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    prove_bool_expr,
)
from .propositions import fold_proposition
from .stage1_fold import (
    IndexParameterReplacer,
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
    unify_types,
)
from .variadics import eval_param_list_get
from .comptime_core import (
    ComptimeCFContext,
    ComptimeEvalDispatch,
    _ActiveAliasInstKey,
    _AliasInstEntry,
    _CT_LIST_BLOB_TAG,
    _eval_comptime_bit_and_traits,
    _extract_ast_string,
    _extract_container_elem_type,
    _extract_leading_outer_struct_gen_info,
    _extract_tuple_elem_types,
    _infer_pvalue_type_id,
    _is_scalar_float_type,
    _is_scalar_int_or_bool_type,
    _lookup_std_decl_by_name,
    _record_opaque_rt_expr,
    _strip_quotes,
    _type_id_is_concrete,
    _unwrap_import_decl,
    _unwrap_ref_and_canon,
    is_unsigned_int_tid_ct,
)
from .comptime_params_where import (
    _check_decl_param_bounds_and_types_ct,
    _check_struct_param_trait_bounds_ct,
    _coerce_comptime_decl_init_pvalue,
    _discharge_struct_where_constraints,
    _is_pop_float_literal_type,
    _is_std_origin_type,
    _resolve_param_slots_core,
    _resolve_struct_type_params,
)
from .comptime_type_resolve import (
    _lookup_lexical_cf,
    _lookup_with_wildcards_cf,
    _materialize_literal_type_for_container,
    _resolve_type_of_expr,
    _unwrap_std_float_literal_pvalue,
)
from .comptime_param_lists import (
    _eval_param_list_member_op,
    _eval_param_list_static_op,
    _is_param_list_member_op_name,
    _is_param_list_static_op_name,
    _is_symbolic_param_list_pvalue,
    _is_typelist_or_paramlist_struct,
    _pvalues_equal_for_comptime,
    _unwrap_param_list_instance_for_subscript,
    _unwrap_param_list_pvalue,
)
from .comptime_mat_scan import _scan_comptime_cond_for_runtime_value
from .comptime_ast_leaf_calls import (
    _eval_comptime_ast_expr_fallback,
    _eval_comptime_leaf_attr_ref,
    _eval_comptime_leaf_call,
    _hash_alias_cycle_key,
    _pvalues_list_eq,
    _remove_active_alias_inst_key,
)


def _eval_fn_decl_subscript_gen[
    H: ComptimeEvalDispatch
](
    gd: DeclId,
    prior_bound_span: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    sub_s: SliceSpan,
    scope: ScopeId,
    eff_site: FileSpan,
    is_unevaluated: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> EvalResult:
    """Evaluates explicit parameter binding on a function value (`gen_fn[T]`)
    into `PValue.generator_val(gd, bound_args_in_param_exprs)`."""
    if not dm.arenas.decls.has_signature(gd) and not dm.active_decls.contains(
        gd
    ):
        try:
            _ = dm.resolve_decl_signature(diag, gd, eff_site)
        except:
            pass
    var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s)
    var g_items = List[ExprId](capacity=len(sview))
    var g_kws = List[UInt32](capacity=len(sview))
    var g_is_hole = List[Bool](capacity=len(sview))
    var any_kw = False
    for si in range(len(sview)):
        g_items.append(sview[si].value)
        g_kws.append(sview[si].keyword_sym)
        if sview[si].keyword_sym != 0:
            any_kw = True
        var gu = dm.files.asts[Int(ast_idx)].unwrap_parens(sview[si].value)
        var is_h = False
        if gu.is_valid():
            var gk = dm.files.asts[Int(ast_idx)].get_expr(gu).kind
            if case .ellipsis_lit() = gk:
                is_h = True
            elif case .discard_lit() = gk:
                is_h = True
            elif case .decl_ref(gsym, _) = gk:
                if gsym == StringInterner.SYM_WILDCARD:
                    is_h = True
        g_is_hole.append(is_h)
    var ellipsis_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.ellipsis_val())
    )
    var raw_pes = List[ParamExprId](capacity=len(g_items))
    for si in range(len(g_items)):
        if g_is_hole[si]:
            raw_pes.append(ellipsis_pe)
            continue
        var sr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            g_items[si],
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=True,
            is_unevaluated=is_unevaluated,
        )
        if sr.kind == EvalOutcomeKind.error_poisoned:
            return sr^
        raw_pes.append(_pvalue_to_param_expr(dm.arenas.param_exprs, sr.value))
    var ordered_pes = raw_pes.copy()
    if any_kw and dm.arenas.decls.has_signature(gd):
        var g_sig = dm.arenas.decls.get_signature(gd).copy()
        var pds_v = dm.arenas.decls.decl_ids_view(g_sig.param_decls)
        var f_psp_specs = List[FnParamSpec]()
        var g_sc = dm.arenas.types.resolve_canonical(g_sig.type_id)
        if g_sc.is_valid() and Int(g_sc.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(g_sc).kind:
                case .generator_type(gp_sp, _, _):
                    var fpv = dm.arenas.types.fn_param_slice_view(gp_sp)
                    for fi in range(len(fpv)):
                        f_psp_specs.append(fpv[fi])
                case .fn_type(f_psp, _, _, _):
                    var fpv = dm.arenas.types.fn_param_slice_view(f_psp)
                    for fi in range(len(fpv)):
                        f_psp_specs.append(fpv[fi])
                case _:
                    pass
        var n_ord = max(max(len(pds_v), len(f_psp_specs)), len(raw_pes))
        ordered_pes = List[ParamExprId](capacity=n_ord)
        var is_provided = List[Bool](capacity=n_ord)
        for _ in range(n_ord):
            ordered_pes.append(ellipsis_pe)
            is_provided.append(False)
        var pos_i = 0
        for si in range(len(raw_pes)):
            if g_kws[si] == 0:
                if pos_i < len(ordered_pes):
                    ordered_pes[pos_i] = raw_pes[si]
                    is_provided[pos_i] = True
                pos_i += 1
            else:
                for pi in range(len(pds_v)):
                    if (
                        dm.arenas.decls.is_valid_id(pds_v[pi])
                        and dm.arenas.decls.get_entry(pds_v[pi]).name_sym
                        == g_kws[si]
                    ):
                        ordered_pes[pi] = raw_pes[si]
                        is_provided[pi] = True
                        break
        # Fill implicitly keyword-skipped slots with their default_expr
        # (preserving explicit user `_`/`...` holes where `is_provided[pi] == True`).
        for pi in range(n_ord):
            if (
                not is_provided[pi]
                and pi < len(f_psp_specs)
                and f_psp_specs[pi].has_default
                and f_psp_specs[pi].default_expr.is_valid()
                and f_psp_specs[pi].default_expr != ellipsis_pe
            ):
                ordered_pes[pi] = f_psp_specs[pi].default_expr
    var final_pes = ordered_pes.copy()
    if not prior_bound_span.is_empty():
        var prior = dm.arenas.param_exprs._snapshot_args(prior_bound_span)
        var merged = List[ParamExprId](capacity=len(prior) + len(ordered_pes))
        var oi = 0
        for pi in range(len(prior)):
            var is_p_hole = False
            if prior[pi].is_valid() and Int(prior[pi].raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                    Int(prior[pi].raw)
                ]:
                    is_p_hole = True
            if is_p_hole and oi < len(ordered_pes):
                merged.append(ordered_pes[oi])
                oi += 1
            else:
                merged.append(prior[pi])
        while oi < len(ordered_pes):
            merged.append(ordered_pes[oi])
            oi += 1
        final_pes = merged^
    var bound_sp = dm.arenas.param_exprs.push_args(ImmSpan(final_pes))
    return EvalResult.ok(PValue.generator_val(gd, bound_sp))


def _eval_dynamic_mlir_origin_attr[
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
    is_unevaluated: Bool,
) -> Optional[OriginId]:
    """Evaluates `__mlir_attr[`#lit.any.origin : !lit.origin<`, +mut._mlir_value, `>`]`
    (and `origin.union<>` / `static.origin` / `comptime.origin`) with dynamic
    `mut: Bool` evaluated in `ctx` (B20.5 `MutAnyOrigin` / `MutUntrackedOrigin`).
    """
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not u.is_valid():
        return None
    var uk = dm.files.asts[Int(ast_idx)].get_expr(u).kind
    if case .subscript(base_e, args_sp) = uk:
        var args_sp_v = args_sp
        var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
        if not bu.is_valid():
            return None
        var buk = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
        if case .decl_ref(bsym, _) = buk:
            if dm.arenas.interner.resolve_ref(bsym) != "__mlir_attr":
                return None
            var av = dm.files.asts[Int(ast_idx)].view_call_args(args_sp_v)
            var a_vals = List[ExprId](capacity=len(av))
            for i in range(len(av)):
                a_vals.append(av[i].value)
            var head_txt = String("")
            var dyn_exprs = List[ExprId]()
            for i in range(len(a_vals)):
                var au = dm.files.asts[Int(ast_idx)].unwrap_parens(a_vals[i])
                if not au.is_valid():
                    continue
                match dm.files.asts[Int(ast_idx)].get_expr(au).kind:
                    case .string_lit(sp, _):
                        var sv = dm.files.asts[Int(ast_idx)].view_syms(sp)
                        for si in range(len(sv)):
                            head_txt += String(
                                dm.arenas.interner.resolve_ref(sv[si])
                            )
                    case .decl_ref(ms_d, is_esc_d):
                        if is_esc_d:
                            head_txt += String(
                                dm.arenas.interner.resolve_ref(ms_d)
                            )
                        else:
                            dyn_exprs.append(au)
                    case _:
                        dyn_exprs.append(au)
            if "#lit.origin.element<" in head_txt and len(dyn_exprs) >= 2:
                var base_r = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    dyn_exprs[0],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=is_unevaluated,
                )
                if base_r.kind == EvalOutcomeKind.error_poisoned:
                    return None
                var base_oid_opt = extract_origin_from_pvalue(
                    dm.arenas,
                    dm.pg,
                    dm.import_resolved_target,
                    base_r.value,
                )
                if not base_oid_opt:
                    return None
                var base_oid = base_oid_opt.value()
                var idx_e = dyn_exprs[1]
                var idx_k = dm.files.asts[Int(ast_idx)].get_expr(idx_e).kind
                if case .call(ic_callee, _) = idx_k:
                    var ic_u = dm.files.asts[Int(ast_idx)].unwrap_parens(
                        ic_callee
                    )
                    if ic_u.is_valid():
                        var ic_k = (
                            dm.files.asts[Int(ast_idx)].get_expr(ic_u).kind
                        )
                        if case .attr_ref(ic_recv, ic_msym, _) = ic_k:
                            if (
                                dm.arenas.interner.resolve_ref(ic_msym)
                                == "__mlir_index__"
                            ):
                                idx_e = dm.files.asts[
                                    Int(ast_idx)
                                ].unwrap_parens(ic_recv)
                var idx_r = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    idx_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=is_unevaluated,
                )
                if idx_r.kind == EvalOutcomeKind.error_poisoned:
                    return None
                var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
                var idx_pe: ParamExprId
                if case .int_val(iv_e, _) = idx_r.value:
                    idx_pe = dm.arenas.param_exprs.make_int(iv_e, idx_tid)
                elif case .struct_val(_, fsp_e) = idx_r.value:
                    var flds_e = dm.arenas.param_exprs._snapshot_args(fsp_e)
                    var extracted_iv = Optional[Int64](None)
                    if (
                        len(flds_e) == 1
                        and flds_e[0].is_valid()
                        and Int(flds_e[0].raw)
                        < len(dm.arenas.param_exprs.nodes)
                    ):
                        if case .value(.int_val(iv_f, _)) = (
                            dm.arenas.param_exprs.nodes[Int(flds_e[0].raw)]
                        ):
                            extracted_iv = iv_f
                    if extracted_iv:
                        idx_pe = dm.arenas.param_exprs.make_int(
                            extracted_iv.value(), idx_tid
                        )
                    else:
                        idx_pe = _pvalue_to_param_expr(
                            dm.arenas.param_exprs, idx_r.value
                        )
                else:
                    idx_pe = _pvalue_to_param_expr(
                        dm.arenas.param_exprs, idx_r.value
                    )
                if dm.arenas.origins._origin_is_subtree_for_field(base_oid):
                    return base_oid
                try:
                    return dm.arenas.origins.intern_element(base_oid, idx_pe)
                except:
                    return base_oid
            if len(dyn_exprs) == 0:
                return None
            var dyn_expr = dyn_exprs[0]
            var kind_tag = 0
            if "#lit.any.origin" in head_txt:
                kind_tag = 1
            elif "#lit.origin.union<>" in head_txt:
                kind_tag = 2
            elif "#lit.static.origin" in head_txt:
                kind_tag = 3
            elif "#lit.comptime.origin" in head_txt:
                kind_tag = 4
            if kind_tag == 0:
                return None
            var mut_e = dyn_expr
            var muk = dm.files.asts[Int(ast_idx)].get_expr(mut_e).kind
            if case .unary_op(uop, inner_e) = muk:
                if uop == AstUnaryOp.pos:
                    mut_e = dm.files.asts[Int(ast_idx)].unwrap_parens(inner_e)
            if mut_e.is_valid():
                var muk2 = dm.files.asts[Int(ast_idx)].get_expr(mut_e).kind
                if case .attr_ref(ab, amsym, _) = muk2:
                    if dm.arenas.interner.resolve_ref(amsym) == "_mlir_value":
                        mut_e = dm.files.asts[Int(ast_idx)].unwrap_parens(ab)
            if not mut_e.is_valid():
                return None
            var mr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                mut_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=is_unevaluated,
            )
            if mr.kind == EvalOutcomeKind.error_poisoned:
                return None
            var om: OriginMutability
            match mr.value:
                case .bool_val(b):
                    om = OriginMutability.mut() if b else OriginMutability.imm()
                case .int_val(iv, _):
                    om = (
                        OriginMutability.mut() if iv
                        != 0 else OriginMutability.imm()
                    )
                case _:
                    var mpe = _pvalue_to_param_expr(
                        dm.arenas.param_exprs, mr.value
                    )
                    om = OriginMutability.parametric(mpe)
            if kind_tag == 1:
                return dm.arenas.origins.intern_any_origin(om)
            if kind_tag == 2:
                return dm.arenas.origins.intern_untracked_origin(om)
            if kind_tag == 3:
                return dm.arenas.origins.imm_static_origin() if om == OriginMutability.imm() else dm.arenas.origins.intern_static_origin(
                    om
                )
            return dm.arenas.origins.intern_comptime_origin(om)
    return None


@inline(.never)
def _eval_leaf_scalar_and_seq_lit[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    match node.kind:
        case .int_lit(val, _, _):
            return EvalResult.ok(PValue.int_val(Int64(val), int_tid))

        case .float_lit(fsym):
            var fstr = String(dm.arenas.interner.resolve_ref(fsym)).replace(
                "_", ""
            )
            try:
                var fv = atof(fstr)
                var ftid = dm.arenas.types.intern(
                    TypeKind.pop_float_literal_type()
                )
                dm.arenas.param_exprs.mark_float_literal_type(ftid)
                return EvalResult.ok(
                    PValue.float_val(bitcast[.uint64](Float64(fv)), ftid)
                )
            except err:
                var did = ctx._emit_diag(
                    diag,
                    "invalid-float-literal",
                    eff_site,
                    String(err),
                )
                return EvalResult.failed(did)

        case .bool_lit(b):
            return EvalResult.ok(PValue.bool_val(b))

        case .none_lit():
            return EvalResult.ok(PValue.none_val())

        case .ellipsis_lit():
            return EvalResult.ok(PValue.ellipsis_val())

        case .self_type_lit():
            if (
                cf_ctx.exec.self_override_type.is_valid()
                and scope == cf_ctx.exec.self_override_match_scope
            ):
                return EvalResult.ok(
                    PValue.type_val(cf_ctx.exec.self_override_type)
                )
            if case .some(self_lv) = ctx.lookup_local(
                StringInterner.SYM_SELF_TYPE
            ):
                return EvalResult.ok(self_lv)
            var shits = dm.arenas.scopes.lookup_lexical(
                scope, StringInterner.SYM_SELF_TYPE
            )
            if len(shits) > 0:
                var sd = _unwrap_import_decl(dm, diag, shits[0], eff_site)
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
                if dm.arenas.decls.has_signature(sd):
                    var ssig = dm.arenas.decls.get_signature(sd).copy()
                    if ssig.type_id.is_valid():
                        return EvalResult.ok(
                            PValue.type_val(
                                dm._unwrap_meta_type_id(ssig.type_id)
                            )
                        )

        case .string_lit(sspan, _):
            var syms = dm.files.asts[Int(ast_idx)].view_syms(sspan)
            var joined = String("")
            for i in range(len(syms)):
                joined += _strip_quotes(
                    String(dm.arenas.interner.resolve_ref(syms[i]))
                )
            return EvalResult.ok(
                PValue.string_val(dm.arenas.interner.intern(joined))
            )

        case .tuple_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var exprs = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                exprs.append(ev[i])
            var elems = List[ParamExprId](capacity=len(exprs))
            var elem_tids = List[TypeId](capacity=len(exprs))
            for i in range(len(exprs)):
                var er = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    exprs[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                )
                if er.kind == EvalOutcomeKind.error_poisoned:
                    return er^
                elems.append(
                    _pvalue_to_param_expr(dm.arenas.param_exprs, er.value)
                )
                elem_tids.append(_infer_pvalue_type_id(er.value, dm, cf_ctx))
            var tup_tid = dm.arenas.types.intern(
                TypeKind.tuple_type(
                    dm.arenas.types.intern_type_slice(ImmSpan(elem_tids))
                )
            )
            return EvalResult.ok(
                PValue.param_list_val(
                    tup_tid,
                    dm.arenas.param_exprs.push_args(ImmSpan(elems)),
                )
            )

        case .list_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var exprs = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                exprs.append(ev[i])
            var elems = List[ParamExprId](capacity=len(exprs))
            var elem_tids = List[TypeId](capacity=len(exprs))
            for i in range(len(exprs)):
                var er = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    exprs[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                )
                if er.kind == EvalOutcomeKind.error_poisoned:
                    return er^
                elems.append(
                    _pvalue_to_param_expr(dm.arenas.param_exprs, er.value)
                )
                elem_tids.append(_infer_pvalue_type_id(er.value, dm, cf_ctx))
            var elem0_tid = (
                elem_tids[0] if len(elem_tids)
                > 0 else dm.arenas.types.type_type()
            )
            var sz_pe = dm.arenas.param_exprs.make_int(
                Int64(len(elems)), int_tid
            )
            var arr_tid: TypeId
            if case .some(arr_decl) = _lookup_std_decl_by_name(
                "Array", scope, dm, diag, eff_site
            ):
                var elem0_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.type_val(elem0_tid))
                )
                var arr_args: List[ParamExprId] = [elem0_pe, sz_pe]
                arr_tid = dm.arenas.types.intern(
                    TypeKind.struct_type(
                        arr_decl,
                        dm.arenas.types.intern_param_slice(ImmSpan(arr_args)),
                    )
                )
            else:
                arr_tid = dm.arenas.types.intern(
                    TypeKind.pop_array_type(sz_pe, elem0_tid)
                )
            return EvalResult.ok(
                PValue.param_list_val(
                    arr_tid,
                    dm.arenas.param_exprs.push_args(ImmSpan(elems)),
                )
            )

        case _:
            pass
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_dict_set_comp[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    match node.kind:
        case .dict_lit(dspan):
            var dv = dm.files.asts[Int(ast_idx)].view_dict_entries(dspan)
            var entries = List[AstDictEntry](capacity=len(dv))
            for i in range(len(dv)):
                entries.append(dv[i])
            var items = List[PValue](capacity=len(entries))
            var key0_tid = TypeId.INVALID
            var val0_tid = TypeId.INVALID
            for i in range(len(entries)):
                var k_pv = PValue.none_val()
                if entries[i].key.is_valid():
                    var kr = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        entries[i].key,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime,
                        is_unevaluated,
                    )
                    if kr.kind == EvalOutcomeKind.error_poisoned:
                        return kr^
                    k_pv = kr.value
                var vr = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    entries[i].value,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                )
                if vr.kind == EvalOutcomeKind.error_poisoned:
                    return vr^
                if not entries[i].is_unpack and not key0_tid.is_valid():
                    key0_tid = _materialize_literal_type_for_container[H](
                        k_pv, scope, dm, diag, ctx, cf_ctx, eff_site
                    )
                    val0_tid = _materialize_literal_type_for_container[H](
                        vr.value, scope, dm, diag, ctx, cf_ctx, eff_site
                    )
                items.append(k_pv if entries[i].key.is_valid() else vr.value)
            var dict_tid = dm.arenas.types.type_type()
            if case .some(dict_decl) = _lookup_std_decl_by_name(
                "Dict", scope, dm, diag, eff_site
            ):
                if not dm.arenas.decls.has_signature(dict_decl):
                    try:
                        _ = dm.resolve_decl_signature(diag, dict_decl, eff_site)
                    except:
                        pass
                var partial_pes = List[ParamExprId](capacity=2)
                if (
                    key0_tid.is_valid()
                    and key0_tid != dm.arenas.types.type_type()
                    and val0_tid.is_valid()
                    and val0_tid != dm.arenas.types.type_type()
                ):
                    partial_pes.append(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.type_val(key0_tid))
                        )
                    )
                    partial_pes.append(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.type_val(val0_tid))
                        )
                    )
                var partial_span = (
                    dm.arenas.types.intern_param_slice(
                        ImmSpan(partial_pes)
                    ) if len(partial_pes)
                    == 2 else SliceSpan.EMPTY
                )
                var sp_res = _resolve_struct_type_params[H](
                    dict_decl, partial_span, dm, diag, ctx, cf_ctx, eff_site
                )
                if len(sp_res.slot_exprs) > 0:
                    dict_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(
                            dict_decl,
                            dm.arenas.types.intern_param_slice(
                                ImmSpan(sp_res.slot_exprs)
                            ),
                        )
                    )
                elif len(partial_pes) == 2:
                    dict_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(dict_decl, partial_span)
                    )
                else:
                    dict_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(dict_decl, SliceSpan.EMPTY)
                    )
            var lidx = UInt32(len(cf_ctx.exec.ct_lists))
            cf_ctx.exec.ct_lists.append(items^)
            cf_ctx.exec.ct_list_elem_types.append(
                val0_tid if val0_tid.is_valid() else dm.arenas.types.type_type()
            )
            cf_ctx.exec.ct_list_kind_names.append(String("Dict"))
            return EvalResult.ok(
                PValue.mem_ref_val(_CT_LIST_BLOB_TAG | lidx, dict_tid)
            )

        case .set_init_lit(dspan):
            var dv = dm.files.asts[Int(ast_idx)].view_dict_entries(dspan)
            var entries = List[AstDictEntry](capacity=len(dv))
            for i in range(len(dv)):
                entries.append(dv[i])
            var has_kw_field = False
            var items = List[PValue](capacity=len(entries))
            var elem0_tid = TypeId.INVALID
            for i in range(len(entries)):
                if entries[i].is_kw_field:
                    has_kw_field = True
                elif entries[i].key.is_valid():
                    var kr = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        entries[i].key,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime,
                        is_unevaluated,
                    )
                    if kr.kind == EvalOutcomeKind.error_poisoned:
                        return kr^
                var vr = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    entries[i].value,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                )
                if vr.kind == EvalOutcomeKind.error_poisoned:
                    return vr^
                if not elem0_tid.is_valid():
                    elem0_tid = _materialize_literal_type_for_container[H](
                        vr.value, scope, dm, diag, ctx, cf_ctx, eff_site
                    )
                items.append(vr.value)
            if len(entries) == 0 or has_kw_field:
                return EvalResult.ok(PValue.none_val())
            var set_tid = dm.arenas.types.type_type()
            if case .some(set_decl) = _lookup_std_decl_by_name(
                "Set", scope, dm, diag, eff_site
            ):
                if not dm.arenas.decls.has_signature(set_decl):
                    try:
                        _ = dm.resolve_decl_signature(diag, set_decl, eff_site)
                    except:
                        pass
                var partial_pes = List[ParamExprId](capacity=1)
                if (
                    elem0_tid.is_valid()
                    and elem0_tid != dm.arenas.types.type_type()
                ):
                    partial_pes.append(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.type_val(elem0_tid))
                        )
                    )
                var partial_span = (
                    dm.arenas.types.intern_param_slice(
                        ImmSpan(partial_pes)
                    ) if len(partial_pes)
                    == 1 else SliceSpan.EMPTY
                )
                var sp_res = _resolve_struct_type_params[H](
                    set_decl, partial_span, dm, diag, ctx, cf_ctx, eff_site
                )
                if len(sp_res.slot_exprs) > 0:
                    set_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(
                            set_decl,
                            dm.arenas.types.intern_param_slice(
                                ImmSpan(sp_res.slot_exprs)
                            ),
                        )
                    )
                elif len(partial_pes) == 1:
                    set_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(set_decl, partial_span)
                    )
                else:
                    set_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(set_decl, SliceSpan.EMPTY)
                    )
            var lidx = UInt32(len(cf_ctx.exec.ct_lists))
            cf_ctx.exec.ct_lists.append(items^)
            cf_ctx.exec.ct_list_elem_types.append(
                elem0_tid if elem0_tid.is_valid() else dm.arenas.types.type_type()
            )
            cf_ctx.exec.ct_list_kind_names.append(String("Set"))
            return EvalResult.ok(
                PValue.mem_ref_val(_CT_LIST_BLOB_TAG | lidx, set_tid)
            )

        case .list_comp(_, _) | .set_comp(_, _) | .dict_comp(_, _, _):
            if require_comptime and not is_unevaluated:
                var did = ctx._emit_diag(
                    diag,
                    "non-comptime-value-in-comptime",
                    eff_site,
                    "comprehension must execute in runtime contexts",
                )
                return EvalResult.failed(did)
            return EvalResult.ok(
                _record_opaque_rt_expr(dm, cf_ctx, False, TypeId.INVALID)
            )

        case _:
            pass
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_decl_ref[
    H: ComptimeEvalDispatch
](
    sym: UInt32,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var sym_id: UInt32 = sym
    if (
        sym_id == StringInterner.SYM_SELF_TYPE
        and cf_ctx.exec.self_override_type.is_valid()
        and scope == cf_ctx.exec.self_override_match_scope
    ):
        return EvalResult.ok(PValue.type_val(cf_ctx.exec.self_override_type))
    if len(cf_ctx.recursion.active_ct_decls) > 0:
        var act_hits = _lookup_lexical_cf(dm, cf_ctx, scope, sym_id)
        for ahi in range(len(act_hits)):
            var act_d = _unwrap_import_decl(dm, diag, act_hits[ahi], eff_site)
            if act_d in cf_ctx.recursion.active_ct_decls:
                var vname = String(dm.arenas.interner.resolve_ref(sym_id))
                var did = ctx._emit_diag(
                    diag,
                    "recursive-decl-cycle",
                    eff_site,
                    "attempt to resolve a recursive reference to declaration '"
                    + vname
                    + "'",
                )
                return EvalResult.failed(did)
    if case .some(lv) = ctx.lookup_local(sym):
        return EvalResult.ok(lv)
    if (
        sym_id in cf_ctx.exec.runtime_arg_syms
        and sym_id not in cf_ctx.exec.variadic_pack_syms
    ):
        if require_comptime and not is_unevaluated:
            var vname = String(dm.arenas.interner.resolve_ref(sym_id))
            var did = ctx._emit_diag(
                diag,
                "non-comptime-value-in-comptime",
                eff_site,
                "non-comptime value '"
                + vname
                + "' cannot be used in comptime expression",
            )
            return EvalResult.failed(did)
        var rt_tid = cf_ctx.exec.runtime_arg_types.find(sym_id).or_else(
            TypeId.INVALID
        )
        return EvalResult.ok(_record_opaque_rt_expr(dm, cf_ctx, True, rt_tid))
    if (
        require_comptime
        and not is_unevaluated
        and sym_id in cf_ctx.exec.runtime_arg_syms
    ):
        var vname = String(dm.arenas.interner.resolve_ref(sym_id))
        var did = ctx._emit_diag(
            diag,
            "non-comptime-value-in-comptime",
            eff_site,
            "non-comptime value '"
            + vname
            + "' cannot be used in comptime expression",
        )
        return EvalResult.failed(did)
    var hits: List[DeclId]
    try:
        hits = _lookup_with_wildcards_cf(
            dm, diag, cf_ctx, scope, sym_id, eff_site
        )
    except err:
        var did = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            eff_site,
            String(err),
        )
        return EvalResult.failed(did)
    if len(hits) == 0:
        hits = dm.lookup_prelude_symbol(diag, sym_id)
    if len(hits) > 0:
        var d = _unwrap_import_decl(dm, diag, hits[0], eff_site)
        var e = dm.arenas.decls.get_entry(d).copy()
        if e.is_erroneous:
            return EvalResult.failed(e.primary_diag)
        if case .some(dv) = ctx.lookup_decl(d):
            return EvalResult.ok(dv)
        if e.kind == DeclKind.alias_decl:
            return H.eval_alias_decl_value(d, dm, diag, ctx, cf_ctx, eff_site)
        if e.kind == DeclKind.param_decl:
            var ptid = dm.arenas.decls.get_signature(
                d
            ).type_id if dm.arenas.decls.has_signature(
                d
            ) else dm.arenas.types.type_type()
            if _is_scalar_float_type(ptid, dm, diag, eff_site):
                dm.arenas.param_exprs.mark_may_be_float_type(ptid)
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(d, ptid)
                    )
                )
            )
        if e.kind == DeclKind.var_decl:
            if require_comptime and not is_unevaluated:
                var vname = String(dm.arenas.interner.resolve_ref(sym))
                var did = ctx._emit_diag(
                    diag,
                    "non-comptime-value-in-comptime",
                    eff_site,
                    "non-comptime value '"
                    + vname
                    + "' cannot be used in comptime expression",
                )
                return EvalResult.failed(did)
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(
                            d, dm.arenas.types.type_type()
                        )
                    )
                )
            )
        if (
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
                return EvalResult.failed(did)
            var mtid = dm.arenas.decls.get_signature(
                d
            ).type_id if dm.arenas.decls.has_signature(
                d
            ) else dm.arenas.types.type_type()
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(d, mtid)
                    )
                )
            )
        if (
            e.kind == DeclKind.struct_decl
            or e.kind == DeclKind.enum_decl
            or e.kind == DeclKind.union_decl
            or e.kind == DeclKind.trait_decl
        ):
            try:
                var tr = dm._resolve_expr_for_cycles_and_type(
                    diag, file_id, ast_idx, cur, scope, eff_site
                )
                if tr[1]:
                    return EvalResult.failed(tr[1].value())
                if tr[0]:
                    return EvalResult.ok(PValue.type_val(tr[0].value()))
            except err:
                var did = ctx._emit_diag(
                    diag,
                    "decl-materialization-error",
                    eff_site,
                    String(err),
                )
                return EvalResult.failed(did)
        if e.kind == DeclKind.fn_decl:
            return EvalResult.ok(PValue.generator_val(d, SliceSpan.EMPTY))
    elif (
        (not require_comptime or is_unevaluated)
        and sym_id in cf_ctx.exec.runtime_arg_syms
        and sym_id not in cf_ctx.exec.variadic_pack_syms
    ):
        var rt_tid = cf_ctx.exec.runtime_arg_types.find(sym_id).or_else(
            TypeId.INVALID
        )
        return EvalResult.ok(_record_opaque_rt_expr(dm, cf_ctx, True, rt_tid))

    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_unary_op[
    H: ComptimeEvalDispatch
](
    uop: AstUnaryOp,
    inner: ExprId,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    if uop == AstUnaryOp.comptime_expr:
        if cf_ctx.exec.in_comptime_expr:
            var did = ctx._emit_diag(
                diag,
                "comptime-nested-comptime",
                eff_site,
                (
                    "'comptime(...)' cannot be used inside an"
                    " already-comptime expression"
                ),
            )
            return EvalResult.failed(did)
        cf_ctx.exec.in_comptime_expr = True
        var ir = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            inner,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=True,
            is_unevaluated=False,
        )
        cf_ctx.exec.in_comptime_expr = False
        return ir^
    var ir = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        inner,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
    )
    if ir.kind == EvalOutcomeKind.error_poisoned:
        return ir^
    if uop == AstUnaryOp.neg:
        if case .int_val(iv, it) = ir.value:
            if case .some(nv) = _checked_neg(iv):
                return EvalResult.ok(PValue.int_val(nv, it))
        elif case .float_val(fbits, ftid) = ir.value:
            var fv = -bitcast[.float64](fbits)
            return EvalResult.ok(PValue.float_val(bitcast[.uint64](fv), ftid))
        elif case .some(fl_u) = _unwrap_std_float_literal_pvalue(
            ir.value, dm, diag, ctx, cf_ctx, eff_site
        ):
            var fv = -bitcast[.float64](fl_u[0])
            return EvalResult.ok(
                PValue.float_val(bitcast[.uint64](fv), fl_u[1])
            )
    elif uop == AstUnaryOp.pos or uop == AstUnaryOp.transfer_caret:
        return ir^
    elif uop == AstUnaryOp.bool_not:
        var bv = prove_bool_expr(
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            ir.value,
        )
        if bv == TriBool.yes:
            return EvalResult.ok(PValue.bool_val(False))
        if bv == TriBool.no:
            return EvalResult.ok(PValue.bool_val(True))
        var ipe = _pvalue_to_param_expr(dm.arenas.param_exprs, ir.value)
        var args: List[ParamExprId] = [ipe]
        var np = dm.arenas.param_exprs.fold_param_op(
            ParamOpCode.logical_not,
            dm.arenas.param_exprs.push_args(ImmSpan(args)),
            dm.arenas.types.intern(TypeKind.mlir_int_type(1, False)),
        )
        return EvalResult.ok(PValue.symbolic_param_expr(np))
    elif uop == AstUnaryOp.invert:
        if case .int_val(iv, it) = ir.value:
            return EvalResult.ok(PValue.int_val(iv ^ Int64(-1), it))
        elif case .bool_val(bv_inv) = ir.value:
            return EvalResult.ok(PValue.bool_val(not bv_inv))
        var ipe = _pvalue_to_param_expr(dm.arenas.param_exprs, ir.value)
        var int_tid_inv = dm.arenas.types.intern(TypeKind.mlir_index_type())
        var neg_one = dm.arenas.param_exprs.make_int(-1, int_tid_inv)
        var xargs: List[ParamExprId] = [ipe, neg_one]
        var np = dm.arenas.param_exprs.fold_param_op(
            ParamOpCode.bit_xor,
            dm.arenas.param_exprs.push_args(ImmSpan(xargs)),
            int_tid_inv,
        )
        if case .value(pv_inv) = dm.arenas.param_exprs.nodes[Int(np.raw)]:
            return EvalResult.ok(pv_inv)
        return EvalResult.ok(PValue.symbolic_param_expr(np))
    elif uop == AstUnaryOp.unpack_star:
        if case .some(pl_unw) = _unwrap_param_list_pvalue(ir.value, dm, cf_ctx):
            if case .param_list_val(_, _) = pl_unw[0]:
                return EvalResult.ok(pl_unw[0])
        var ipe_u = _pvalue_to_param_expr(dm.arenas.param_exprs, ir.value)
        return EvalResult.ok(
            PValue.symbolic_param_expr(
                dm.arenas.param_exprs.intern(ParamExprNode.unpacked(ipe_u))
            )
        )

    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_binop_assign_and_bool[
    H: ComptimeEvalDispatch
](
    bop: AstBinaryOp,
    lhs: ExprId,
    rhs: ExprId,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    if bop == AstBinaryOp.assign:
        var rr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            rhs,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
        if rr.kind == EvalOutcomeKind.error_poisoned:
            return rr^
        var lu = dm.files.asts[Int(ast_idx)].unwrap_parens(lhs)
        if lu.is_valid():
            if case .decl_ref(lsym, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(lu).kind
            ):
                ctx.update_local(lsym, rr.value)
        return rr^
    if (
        bop == AstBinaryOp.aug_add
        or bop == AstBinaryOp.aug_sub
        or bop == AstBinaryOp.aug_mul
        or bop == AstBinaryOp.aug_floor_div
        or bop == AstBinaryOp.aug_mod
    ):
        var lr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            lhs,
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
        var rr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            rhs,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
        if rr.kind == EvalOutcomeKind.error_poisoned:
            return rr^
        var new_val = rr.value
        if case .int_val(la, ltid) = lr.value:
            if case .int_val(rb, _) = rr.value:
                if bop == AstBinaryOp.aug_add:
                    if case .some(v) = _checked_add(la, rb):
                        new_val = PValue.int_val(v, ltid)
                elif bop == AstBinaryOp.aug_sub:
                    if case .some(v) = _checked_sub(la, rb):
                        new_val = PValue.int_val(v, ltid)
                elif bop == AstBinaryOp.aug_mul:
                    if case .some(v) = _checked_mul(la, rb):
                        new_val = PValue.int_val(v, ltid)
                elif bop == AstBinaryOp.aug_floor_div:
                    if case .some(v) = _checked_floordiv(la, rb):
                        new_val = PValue.int_val(v, ltid)
                elif bop == AstBinaryOp.aug_mod:
                    if case .some(v) = _checked_mod(la, rb):
                        new_val = PValue.int_val(v, ltid)
        var lu = dm.files.asts[Int(ast_idx)].unwrap_parens(lhs)
        if lu.is_valid():
            if case .decl_ref(lsym, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(lu).kind
            ):
                ctx.update_local(lsym, new_val)
        return EvalResult.ok(new_val)
    if bop == AstBinaryOp.bool_and or bop == AstBinaryOp.bool_or:
        var is_and = bop == AstBinaryOp.bool_and
        var lr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            lhs,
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
        var lv = prove_bool_expr(
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            lr.value,
        )
        if is_and and lv == TriBool.no:
            if require_comptime and not is_unevaluated:
                var rchk = _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    rhs,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                )
                if rchk:
                    return EvalResult.failed(rchk.value())
            return EvalResult.ok(PValue.bool_val(False))
        if (not is_and) and lv == TriBool.yes:
            if require_comptime and not is_unevaluated:
                var rchk = _scan_comptime_cond_for_runtime_value[H](
                    file_id,
                    ast_idx,
                    rhs,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                )
                if rchk:
                    return EvalResult.failed(rchk.value())
            return EvalResult.ok(PValue.bool_val(True))
        if (is_and and lv == TriBool.yes) or (
            (not is_and) and lv == TriBool.no
        ):
            return H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                rhs,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime,
                is_unevaluated,
            )
        var lhs_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, lr.value)
        var scope_guard = ctx.push_assumption_scope()
        ctx.assumptions.push_cond_assumptions(
            lhs_pe,
            dm.arenas.param_exprs,
            dm.arenas.traits,
            invert=(not is_and),
        )
        var rr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            rhs,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
        ctx.pop_assumption_scope(scope_guard)
        if rr.kind == EvalOutcomeKind.error_poisoned:
            return rr^
        var rhs_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, rr.value)
        var op_args: List[ParamExprId] = [lhs_pe, rhs_pe]
        var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
        var res_pe = dm.arenas.param_exprs.fold_param_op(
            ParamOpCode.logical_and if is_and else ParamOpCode.logical_or,
            dm.arenas.param_exprs.push_args(ImmSpan(op_args)),
            bool_tid,
        )
        return EvalResult.ok(PValue.symbolic_param_expr(res_pe))
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_binop_eval_and_special[
    H: ComptimeEvalDispatch
](
    bop: AstBinaryOp,
    lhs: ExprId,
    rhs: ExprId,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut lr_val: PValue,
    mut rr_val: PValue,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var lr = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        lhs,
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
    var rr_opt: Optional[EvalResult] = None
    if (
        (bop == AstBinaryOp.cmp_eq or bop == AstBinaryOp.cmp_ne)
        and rhs.is_valid()
        and Int(ast_idx) < len(dm.files.asts)
    ):
        var ru_lf = dm.files.asts[Int(ast_idx)].unwrap_parens(rhs)
        if ru_lf.is_valid():
            if case .inferred_attr_ref(msym_lf, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(ru_lf).kind
            ):
                var msym_lfv: UInt32 = msym_lf
                var lhs_lf_tid = TypeId.INVALID
                match lr.value:
                    case .struct_val(sv_t, _) | .enum_val(sv_t, _, _):
                        lhs_lf_tid = sv_t
                    case .symbolic_param_expr(spe_lf):
                        if spe_lf.is_valid() and Int(spe_lf.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(spe_lf.raw)]:
                                case .param_decl_ref(lpd_lf, lpt_lf):
                                    lhs_lf_tid = lpt_lf
                                    if (
                                        not lhs_lf_tid.is_valid()
                                        and dm.arenas.decls.is_valid_id(lpd_lf)
                                        and dm.arenas.decls.has_signature(
                                            lpd_lf
                                        )
                                    ):
                                        lhs_lf_tid = (
                                            dm.arenas.decls.get_signature(
                                                lpd_lf
                                            ).type_id
                                        )
                                case .param_index_ref(
                                    _, _, lpt_lf
                                ) | .struct_extract_named(_, _, lpt_lf):
                                    lhs_lf_tid = lpt_lf
                                case _:
                                    pass
                    case _:
                        pass
                if lhs_lf_tid.is_valid():
                    var ltc_lf = dm.arenas.types.resolve_canonical(lhs_lf_tid)
                    if ltc_lf.is_valid() and Int(ltc_lf.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(lsd_r, _) = (
                            dm.arenas.types.get(ltc_lf).kind
                        ):
                            var lsd_lf = _unwrap_import_decl(
                                dm, diag, lsd_r, eff_site
                            )
                            if dm.arenas.decls.is_valid_id(lsd_lf):
                                if not dm.arenas.decls.has_signature(
                                    lsd_lf
                                ) and not dm.active_decls.contains(lsd_lf):
                                    try:
                                        _ = dm.resolve_decl_signature(
                                            diag, lsd_lf, eff_site
                                        )
                                    except:
                                        pass
                                if dm.arenas.decls.has_signature(lsd_lf):
                                    var lmsc_lf = dm.arenas.decls.get_signature(
                                        lsd_lf
                                    ).members_scope
                                    if lmsc_lf.is_valid():
                                        var lhits_lf = (
                                            dm.arenas.scopes.lookup_local(
                                                lmsc_lf, msym_lfv
                                            )
                                        )
                                        if len(lhits_lf) > 0:
                                            var lmd_lf = _unwrap_import_decl(
                                                dm,
                                                diag,
                                                lhits_lf[0],
                                                eff_site,
                                            )
                                            if dm.arenas.decls.is_valid_id(
                                                lmd_lf
                                            ):
                                                var lmk_lf = (
                                                    dm.arenas.decls.get_entry(
                                                        lmd_lf
                                                    ).kind
                                                )
                                                if (
                                                    lmk_lf
                                                    == DeclKind.alias_decl
                                                ):
                                                    rr_opt = (
                                                        H.eval_alias_decl_value(
                                                            lmd_lf,
                                                            dm,
                                                            diag,
                                                            ctx,
                                                            cf_ctx,
                                                            eff_site,
                                                            bind_result=True,
                                                        )
                                                    )
                                                elif (
                                                    lmk_lf
                                                    == DeclKind.enum_case_decl
                                                ):
                                                    rr_opt = EvalResult.ok(
                                                        PValue.enum_val(
                                                            ltc_lf,
                                                            0,
                                                            SliceSpan.EMPTY,
                                                        )
                                                    )
    var rr = rr_opt.value().copy() if rr_opt else H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        rhs,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
    )
    if rr.kind == EvalOutcomeKind.error_poisoned:
        return rr^

    if bop == AstBinaryOp.bit_and:
        if case .some(amp_res) = _eval_comptime_bit_and_traits(
            lr.value, rr.value, dm, diag, ctx, cf_ctx, eff_site
        ):
            return amp_res.copy()

    if case .string_val(sa) = lr.value:
        if case .string_val(sb) = rr.value:
            if bop == AstBinaryOp.cmp_eq:
                return EvalResult.ok(PValue.bool_val(sa == sb))
            if bop == AstBinaryOp.cmp_ne:
                return EvalResult.ok(PValue.bool_val(sa != sb))
    if case .bool_val(ba) = lr.value:
        if case .bool_val(bb) = rr.value:
            if bop == AstBinaryOp.cmp_eq:
                return EvalResult.ok(PValue.bool_val(ba == bb))
            if bop == AstBinaryOp.cmp_ne:
                return EvalResult.ok(PValue.bool_val(ba != bb))
    if case .dtype_val(da) = lr.value:
        if case .dtype_val(db) = rr.value:
            if bop == AstBinaryOp.cmp_eq:
                return EvalResult.ok(PValue.bool_val(da == db))
            if bop == AstBinaryOp.cmp_ne:
                return EvalResult.ok(PValue.bool_val(da != db))
    if bop == AstBinaryOp.cmp_eq or bop == AstBinaryOp.cmp_ne:
        if case .some(eq_b) = _pvalues_equal_for_comptime(
            lr.value, rr.value, dm, diag, ctx, cf_ctx, eff_site
        ):
            return EvalResult.ok(
                PValue.bool_val(eq_b if bop == AstBinaryOp.cmp_eq else not eq_b)
            )
        var ta_opt: Optional[TypeId] = None
        var tb_opt: Optional[TypeId] = None
        if case .type_val(ta) = lr.value:
            ta_opt = ta
        elif case .singleton_val(ta) = lr.value:
            ta_opt = ta
        if case .type_val(tb) = rr.value:
            tb_opt = tb
        elif case .singleton_val(tb) = rr.value:
            tb_opt = tb
        if ta_opt and tb_opt:
            var ta = ta_opt.value()
            var tb = tb_opt.value()
            if _type_id_is_concrete(ta, dm) and _type_id_is_concrete(tb, dm):
                var memo = Dict[UInt64, Bool]()
                var teq = unify_types(
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    ta,
                    tb,
                    memo,
                )
                return EvalResult.ok(
                    PValue.bool_val(
                        teq if bop == AstBinaryOp.cmp_eq else not teq
                    )
                )
    lr_val = lr.value
    rr_val = rr.value
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_binop_num(
    bop: AstBinaryOp,
    lr_val: PValue,
    rr_val: PValue,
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
    var l_flt: Optional[Tuple[UInt64, TypeId]] = None
    var r_flt: Optional[Tuple[UInt64, TypeId]] = None
    var l_is_std_fl = False
    var r_is_std_fl = False
    if case .float_val(fa_bits, ftid) = lr_val:
        l_flt = (fa_bits, ftid)
    elif case .some(fl_a) = _unwrap_std_float_literal_pvalue(
        lr_val, dm, diag, ctx, cf_ctx, eff_site
    ):
        l_flt = fl_a
        l_is_std_fl = True
    if case .float_val(fb_bits, rtid) = rr_val:
        r_flt = (fb_bits, rtid)
    elif case .some(fl_b) = _unwrap_std_float_literal_pvalue(
        rr_val, dm, diag, ctx, cf_ctx, eff_site
    ):
        r_flt = fl_b
        r_is_std_fl = True
    if l_flt and r_flt:
        var fa_bits = l_flt.value()[0]
        var ftid = l_flt.value()[1]
        var fb_bits = r_flt.value()[0]
        var fa = bitcast[.float64](fa_bits)
        var fb = bitcast[.float64](fb_bits)
        var is_fl_lit = (
            l_is_std_fl
            or r_is_std_fl
            or _is_pop_float_literal_type(ftid, dm.arenas.types)
        )
        if bop == AstBinaryOp.cmp_eq:
            return EvalResult.ok(PValue.bool_val(fa == fb))
        elif bop == AstBinaryOp.cmp_ne:
            return EvalResult.ok(PValue.bool_val(fa != fb))
        elif bop == AstBinaryOp.cmp_lt:
            return EvalResult.ok(PValue.bool_val(fa < fb))
        elif bop == AstBinaryOp.cmp_le:
            return EvalResult.ok(PValue.bool_val(fa <= fb))
        elif bop == AstBinaryOp.cmp_gt:
            return EvalResult.ok(PValue.bool_val(fa > fb))
        elif bop == AstBinaryOp.cmp_ge:
            return EvalResult.ok(PValue.bool_val(fa >= fb))
        elif bop == AstBinaryOp.add:
            return EvalResult.ok(
                PValue.float_val(bitcast[.uint64](fa + fb), ftid)
            )
        elif bop == AstBinaryOp.sub:
            return EvalResult.ok(
                PValue.float_val(bitcast[.uint64](fa - fb), ftid)
            )
        elif bop == AstBinaryOp.mul:
            return EvalResult.ok(
                PValue.float_val(bitcast[.uint64](fa * fb), ftid)
            )
        elif bop == AstBinaryOp.true_div:
            if fb == 0.0 and is_fl_lit:
                return EvalResult.ok(PValue.float_val(CANONICAL_NAN_BITS, ftid))
            return EvalResult.ok(
                PValue.float_val(bitcast[.uint64](fa / fb), ftid)
            )
        elif bop == AstBinaryOp.floor_div:
            if fb == 0.0 and is_fl_lit:
                return EvalResult.ok(PValue.float_val(CANONICAL_NAN_BITS, ftid))
            return EvalResult.ok(
                PValue.float_val(bitcast[.uint64](fa // fb), ftid)
            )
        elif bop == AstBinaryOp.mod:
            if fb == 0.0 and is_fl_lit:
                return EvalResult.ok(PValue.float_val(CANONICAL_NAN_BITS, ftid))
            return EvalResult.ok(
                PValue.float_val(bitcast[.uint64](fa % fb), ftid)
            )
    if case .int_val(la, ltid) = lr_val:
        if case .int_val(rb, rtid_i) = rr_val:
            var is_u_cmp = is_unsigned_int_tid_ct(
                dm, ltid
            ) or is_unsigned_int_tid_ct(dm, rtid_i)
            if bop == AstBinaryOp.add:
                if case .some(s) = _checked_add(la, rb):
                    return EvalResult.ok(PValue.int_val(s, ltid))
            elif bop == AstBinaryOp.sub:
                if case .some(d) = _checked_sub(la, rb):
                    return EvalResult.ok(PValue.int_val(d, ltid))
            elif bop == AstBinaryOp.mul:
                if case .some(p) = _checked_mul(la, rb):
                    return EvalResult.ok(PValue.int_val(p, ltid))
            elif bop == AstBinaryOp.floor_div:
                if rb == 0 and require_comptime:
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-div-by-zero",
                        eff_site,
                        "division by zero in comptime expression",
                    )
                    return EvalResult.failed(did)
                if case .some(q) = _checked_floordiv(la, rb):
                    return EvalResult.ok(PValue.int_val(q, ltid))
            elif bop == AstBinaryOp.mod:
                if rb == 0 and require_comptime:
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-div-by-zero",
                        eff_site,
                        "modulo by zero in comptime expression",
                    )
                    return EvalResult.failed(did)
                if case .some(r) = _checked_mod(la, rb):
                    return EvalResult.ok(PValue.int_val(r, ltid))
            elif bop == AstBinaryOp.cmp_eq:
                return EvalResult.ok(PValue.bool_val(la == rb))
            elif bop == AstBinaryOp.cmp_ne:
                return EvalResult.ok(PValue.bool_val(la != rb))
            elif bop == AstBinaryOp.cmp_lt:
                return EvalResult.ok(
                    PValue.bool_val(
                        (UInt64(la) < UInt64(rb)) if is_u_cmp else (la < rb)
                    )
                )
            elif bop == AstBinaryOp.cmp_le:
                return EvalResult.ok(
                    PValue.bool_val(
                        (UInt64(la) <= UInt64(rb)) if is_u_cmp else (la <= rb)
                    )
                )
            elif bop == AstBinaryOp.cmp_gt:
                return EvalResult.ok(
                    PValue.bool_val(
                        (UInt64(la) > UInt64(rb)) if is_u_cmp else (la > rb)
                    )
                )
            elif bop == AstBinaryOp.cmp_ge:
                return EvalResult.ok(
                    PValue.bool_val(
                        (UInt64(la) >= UInt64(rb)) if is_u_cmp else (la >= rb)
                    )
                )

    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_binop_str_and_fold(
    bop: AstBinaryOp,
    lr_val: PValue,
    rr_val: PValue,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if case .string_val(lsym_s) = lr_val:
        if case .string_val(rsym_s) = rr_val:
            var ls_s = String(dm.arenas.interner.resolve_ref(lsym_s))
            var rs_s = String(dm.arenas.interner.resolve_ref(rsym_s))
            if bop == AstBinaryOp.add:
                return EvalResult.ok(
                    PValue.string_val(dm.arenas.interner.intern(ls_s + rs_s))
                )
            elif bop == AstBinaryOp.cmp_eq:
                return EvalResult.ok(PValue.bool_val(ls_s == rs_s))
            elif bop == AstBinaryOp.cmp_ne:
                return EvalResult.ok(PValue.bool_val(ls_s != rs_s))
            elif bop == AstBinaryOp.cmp_lt:
                return EvalResult.ok(PValue.bool_val(ls_s < rs_s))
            elif bop == AstBinaryOp.cmp_le:
                return EvalResult.ok(PValue.bool_val(ls_s <= rs_s))
            elif bop == AstBinaryOp.cmp_gt:
                return EvalResult.ok(PValue.bool_val(ls_s > rs_s))
            elif bop == AstBinaryOp.cmp_ge:
                return EvalResult.ok(PValue.bool_val(ls_s >= rs_s))

    var lpe = _pvalue_to_param_expr(dm.arenas.param_exprs, lr_val)
    var rpe = _pvalue_to_param_expr(dm.arenas.param_exprs, rr_val)
    var poc: Optional[ParamOpCode] = None
    var rtid = int_tid
    if case .float_val(_, lft) = lr_val:
        if lft.is_valid() and not dm.arenas.types.is_error_type(lft):
            rtid = lft
    elif case .struct_val(lst, _) = lr_val:
        if lst.is_valid() and not dm.arenas.types.is_error_type(lst):
            rtid = lst
    elif case .float_val(_, rft) = rr_val:
        if rft.is_valid() and not dm.arenas.types.is_error_type(rft):
            rtid = rft
    elif case .struct_val(rst, _) = rr_val:
        if rst.is_valid() and not dm.arenas.types.is_error_type(rst):
            rtid = rst
    var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
    match bop:
        case .add:
            poc = ParamOpCode.add
        case .sub:
            poc = ParamOpCode.sub
        case .mul:
            poc = ParamOpCode.mul
        case .floor_div:
            poc = ParamOpCode.floordiv
        case .mod:
            poc = ParamOpCode.mod
        case .true_div:
            poc = ParamOpCode.div
        case .cmp_eq:
            poc = ParamOpCode.eq
            rtid = bool_tid
        case .cmp_ne:
            poc = ParamOpCode.ne
            rtid = bool_tid
        case .cmp_lt:
            poc = ParamOpCode.lt
            rtid = bool_tid
        case .cmp_le:
            poc = ParamOpCode.le
            rtid = bool_tid
        case .cmp_gt:
            poc = ParamOpCode.gt
            rtid = bool_tid
        case .cmp_ge:
            poc = ParamOpCode.ge
            rtid = bool_tid
        case _:
            pass
    if poc:
        var op_args: List[ParamExprId] = [lpe, rpe]
        var folded = dm.arenas.param_exprs.fold_param_op(
            poc.value(),
            dm.arenas.param_exprs.push_args(ImmSpan(op_args)),
            rtid,
        )
        return eval_param_expr_with_inliner(
            folded,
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

    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_binary_op[
    H: ComptimeEvalDispatch
](
    bop: AstBinaryOp,
    lhs: ExprId,
    rhs: ExprId,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var h1 = False
    var r1 = _eval_leaf_binop_assign_and_bool[H](
        bop,
        lhs,
        rhs,
        file_id,
        ast_idx,
        expr_id,
        cur,
        scope,
        eff_site,
        int_tid,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        h1,
    )
    if h1:
        handled = True
        return r1^
    var lr_val = PValue.none_val()
    var rr_val = PValue.none_val()
    var h2 = False
    var r2 = _eval_leaf_binop_eval_and_special[H](
        bop,
        lhs,
        rhs,
        file_id,
        ast_idx,
        expr_id,
        cur,
        scope,
        eff_site,
        int_tid,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        lr_val,
        rr_val,
        h2,
    )
    if h2:
        handled = True
        return r2^
    var h3 = False
    var r3 = _eval_leaf_binop_num(
        bop,
        lr_val,
        rr_val,
        eff_site,
        int_tid,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        h3,
    )
    if h3:
        handled = True
        return r3^
    return _eval_leaf_binop_str_and_fold(
        bop,
        lr_val,
        rr_val,
        eff_site,
        int_tid,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        handled,
    )


@inline(.never)
def _eval_leaf_if_else[
    H: ComptimeEvalDispatch
](
    then_e: ExprId,
    cond_e: ExprId,
    else_e: ExprId,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var cr = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        cond_e,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
    )
    if cr.kind == EvalOutcomeKind.error_poisoned:
        return cr^
    var cv = prove_bool_expr(
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        cr.value,
    )
    if cv == TriBool.yes:
        var tr_yes = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            then_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
        if tr_yes.kind == EvalOutcomeKind.error_poisoned:
            return tr_yes^
        if require_comptime and not is_unevaluated:
            var ed = _scan_comptime_cond_for_runtime_value[H](
                file_id,
                ast_idx,
                else_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            )
            if ed:
                return EvalResult.failed(ed.value())
        return tr_yes^
    if cv == TriBool.no:
        var er_no = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            else_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
        )
        if er_no.kind == EvalOutcomeKind.error_poisoned:
            return er_no^
        if require_comptime and not is_unevaluated:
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
            )
            if td:
                return EvalResult.failed(td.value())
        return er_no^
    if require_comptime and not is_unevaluated:
        var td_u = _scan_comptime_cond_for_runtime_value[H](
            file_id,
            ast_idx,
            then_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
        )
        if td_u:
            return EvalResult.failed(td_u.value())
        var ed_u = _scan_comptime_cond_for_runtime_value[H](
            file_id,
            ast_idx,
            else_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
        )
        if ed_u:
            return EvalResult.failed(ed_u.value())
    var cond_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, cr.value)
    var tok_t = ctx.begin_speculative_diags()
    var g1 = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(
        cond_pe, dm.arenas.param_exprs, dm.arenas.traits, invert=False
    )
    var tr = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        then_e,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=False,
        is_unevaluated=is_unevaluated,
    )
    ctx.pop_assumption_scope(g1)
    ctx.end_speculative_diags(tok_t, diag, commit=False)
    var tok_e = ctx.begin_speculative_diags()
    var g2 = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(
        cond_pe, dm.arenas.param_exprs, dm.arenas.traits, invert=True
    )
    var er = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        else_e,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=False,
        is_unevaluated=is_unevaluated,
    )
    ctx.pop_assumption_scope(g2)
    ctx.end_speculative_diags(tok_e, diag, commit=False)
    var sel_args: List[ParamExprId] = [
        cond_pe,
        _pvalue_to_param_expr(dm.arenas.param_exprs, tr.value),
        _pvalue_to_param_expr(dm.arenas.param_exprs, er.value),
    ]
    var sel_tid_l = dm.arenas.types.type_type()
    match tr.value:
        case (
            .int_val(_, bt)
            | .float_val(_, bt)
            | .struct_val(bt, _)
            | .mem_ref_val(_, bt)
            | .param_list_val(bt, _)
            | .simd_val(_, bt)
        ):
            if bt.is_valid() and bt != dm.arenas.types.type_type():
                sel_tid_l = bt
        case .bool_val(_):
            sel_tid_l = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
        case .dtype_val(_):
            sel_tid_l = dm.arenas.types.intern(TypeKind.dtype_type())
        case .symbolic_param_expr(bse):
            if bse.is_valid() and Int(bse.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(bse.raw)]:
                    case (
                        .param_op(_, _, bt2)
                        | .param_decl_ref(_, bt2)
                        | .param_index_ref(_, _, bt2)
                        | .apply(_, _, bt2)
                        | .struct_extract(_, _, bt2)
                        | .struct_extract_named(_, _, bt2)
                    ):
                        if (
                            bt2.is_valid()
                            and bt2 != dm.arenas.types.type_type()
                        ):
                            sel_tid_l = bt2
                    case _:
                        pass
        case _:
            pass
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            dm.arenas.param_exprs.fold_param_op(
                ParamOpCode.select,
                dm.arenas.param_exprs.push_args(ImmSpan(sel_args)),
                sel_tid_l,
            )
        )
    )


@inline(.never)
def _eval_leaf_magic_origin_of_rt_deref(
    ast_idx: UInt32,
    arg_expr: ExprId,
    mut dm: DeclMaterializer,
    cf_ctx: ComptimeCFContext,
    mut oid: OriginId,
):
    if len(cf_ctx.exec.runtime_arg_types) > 0:
        var cur_e = arg_expr
        var f_syms = List[UInt32]()
        var deref_sym = UInt32(0)
        var walk_ok = True
        var walk_hops = 0
        while walk_ok and walk_hops < 16 and cur_e.is_valid():
            walk_hops += 1
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(cur_e)
            if not cu.is_valid():
                break
            var ck = dm.files.asts[Int(ast_idx)].get_expr(cu).kind
            if case .attr_ref(ab, ams, _) = ck:
                f_syms.append(ams)
                cur_e = ab
            elif case .subscript(sb, sargs) = ck:
                var sav = dm.files.asts[Int(ast_idx)].view_call_args(sargs)
                if len(sav) == 0:
                    var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sb)
                    if sbu.is_valid():
                        if case .decl_ref(psym, _) = (
                            dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
                        ):
                            deref_sym = psym
                walk_ok = False
            else:
                walk_ok = False
        if deref_sym != 0:
            if case .some(rt_tid) = cf_ctx.exec.runtime_arg_types.find(
                deref_sym
            ):
                var rtc = dm.arenas.types.resolve_canonical(rt_tid)
                if rtc.is_valid() and Int(rtc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(_, psp_r) = dm.arenas.types.get(
                        rtc
                    ).kind:
                        var pv_r = dm.arenas.types.param_slice_view(psp_r)
                        var sk_od = DeclId.INVALID
                        var sk_om = OriginMutability.imm()
                        var pointee_t = TypeId.INVALID
                        for pi_r in range(len(pv_r)):
                            var pe_r = pv_r[pi_r]
                            if not pe_r.is_valid() or Int(pe_r.raw) >= len(
                                dm.arenas.param_exprs.nodes
                            ):
                                continue
                            var pn_r = dm.arenas.param_exprs.nodes[
                                Int(pe_r.raw)
                            ]
                            if not pointee_t.is_valid():
                                if case .value(.type_val(pt_r)) = pn_r:
                                    pointee_t = pt_r
                                elif case .type_param(pt_r, _) = pn_r:
                                    pointee_t = pt_r
                            if not sk_od.is_valid():
                                if case .param_decl_ref(od_r, ot_r) = pn_r:
                                    if (
                                        dm.arenas.decls.is_valid_id(od_r)
                                        and dm.arenas.interner.resolve_ref(
                                            dm.arenas.decls.get_entry(
                                                od_r
                                            ).name_sym
                                        )
                                        == "_wild_origin"
                                    ):
                                        var otc_r = dm.arenas.types.resolve_canonical(
                                            ot_r
                                        ) if ot_r.is_valid() else TypeId.INVALID
                                        if (
                                            not otc_r.is_valid()
                                            and dm.arenas.decls.has_signature(
                                                od_r
                                            )
                                        ):
                                            otc_r = dm.arenas.types.resolve_canonical(
                                                dm.arenas.decls.get_signature(
                                                    od_r
                                                ).type_id
                                            )
                                        if otc_r.is_valid() and Int(
                                            otc_r.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .origin_type(
                                                om_r
                                            ) = dm.arenas.types.get(otc_r).kind:
                                                sk_od = od_r
                                                sk_om = om_r
                                            elif case .some(
                                                om_r2
                                            ) = _origin_mut_opt(
                                                dm.arenas,
                                                dm.pg,
                                                dm.import_resolved_target,
                                                otc_r,
                                            ):
                                                sk_od = od_r
                                                sk_om = om_r2
                        if sk_od.is_valid():
                            var sk_o = dm.arenas.origins.intern_param_decl_ref(
                                sk_od, sk_om
                            )
                            var cur_ft = pointee_t
                            var fi_r = len(f_syms) - 1
                            while fi_r >= 0:
                                var fsym_r = f_syms[fi_r]
                                var fdecl_r = DeclId.INVALID
                                var next_ft = TypeId.INVALID
                                if cur_ft.is_valid():
                                    var cfc = dm.arenas.types.resolve_canonical(
                                        cur_ft
                                    )
                                    if cfc.is_valid() and Int(cfc.raw) < Int(
                                        dm.arenas.types.count()
                                    ):
                                        if case .struct_type(
                                            fsd_r, _
                                        ) = dm.arenas.types.get(cfc).kind:
                                            var fsd_u = fsd_r
                                            var fhops = 0
                                            while (
                                                fhops < 8
                                                and dm.arenas.decls.is_valid_id(
                                                    fsd_u
                                                )
                                                and dm.arenas.decls.get_entry(
                                                    fsd_u
                                                ).kind
                                                == DeclKind.import_decl
                                            ):
                                                fhops += 1
                                                if case .some(
                                                    nfd
                                                ) = dm.import_resolved_target.get(
                                                    fsd_u
                                                ):
                                                    fsd_u = nfd
                                                else:
                                                    break
                                            if dm.arenas.decls.is_valid_id(
                                                fsd_u
                                            ) and dm.arenas.decls.has_signature(
                                                fsd_u
                                            ):
                                                var fms_r = dm.arenas.decls.get_signature(
                                                    fsd_u
                                                ).members_scope
                                                if fms_r.is_valid():
                                                    var fhits_r = dm.arenas.scopes.lookup_local(
                                                        fms_r,
                                                        fsym_r,
                                                    )
                                                    for fhi in range(
                                                        len(fhits_r)
                                                    ):
                                                        var fhd = fhits_r[fhi]
                                                        if (
                                                            dm.arenas.decls.is_valid_id(
                                                                fhd
                                                            )
                                                            and dm.arenas.decls.get_entry(
                                                                fhd
                                                            ).kind
                                                            == DeclKind.field_decl
                                                        ):
                                                            fdecl_r = fhd
                                                            if dm.arenas.decls.has_signature(
                                                                fhd
                                                            ):
                                                                next_ft = dm.arenas.decls.get_signature(
                                                                    fhd
                                                                ).type_id
                                                            break
                                try:
                                    sk_o = dm.arenas.origins.intern_field(
                                        sk_o, fsym_r, fdecl_r
                                    )
                                except:
                                    pass
                                cur_ft = next_ft
                                fi_r -= 1
                            oid = sk_o


@inline(.never)
def _eval_leaf_magic_call[
    H: ComptimeEvalDispatch
](
    mk: AstMagicKind,
    args_span: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
    var cargs = List[ExprId](capacity=len(aview))
    for i in range(len(aview)):
        cargs.append(aview[i].value)
    if mk == AstMagicKind.get_current_function_name:
        var fn_sym = dm.arenas.interner.intern("")
        var cur_sc_fn = scope
        for _ in range(32):
            if not cur_sc_fn.is_valid() or Int(cur_sc_fn.raw) >= Int(
                dm.arenas.scopes.count()
            ):
                break
            var owner_fn = dm.arenas.scopes.owner_decl_of(cur_sc_fn)
            if (
                dm.arenas.decls.is_valid_id(owner_fn)
                and dm.arenas.decls.get_entry(owner_fn).kind == DeclKind.fn_decl
            ):
                fn_sym = dm.arenas.decls.get_entry(owner_fn).name_sym
                break
            cur_sc_fn = dm.arenas.scopes.parent_of(cur_sc_fn)
        return EvalResult.ok(PValue.string_val(fn_sym))
    if mk == AstMagicKind.magic_type_of and len(cargs) >= 1:
        # Unevaluated context: type_of(rt) is valid without requiring comptime operand
        var tgt = cargs[0]
        if case .some(rtid) = _resolve_type_of_expr[H](
            file_id,
            ast_idx,
            tgt,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
        ):
            return EvalResult.ok(PValue.type_val(rtid))
        try:
            var tres = dm._resolve_expr_for_cycles_and_type(
                diag, file_id, ast_idx, tgt, scope, eff_site
            )
            if tres[1]:
                return EvalResult.failed(tres[1].value())
            if tres[0]:
                return EvalResult.ok(PValue.type_val(tres[0].value()))
        except err:
            var did = ctx._emit_diag(
                diag,
                "decl-materialization-error",
                eff_site,
                String(err),
            )
            return EvalResult.failed(did)
        return EvalResult.ok(PValue.type_val(dm.arenas.types.type_type()))
    if mk == AstMagicKind.magic_origin_of:
        if len(cargs) == 0:
            return EvalResult.ok(
                PValue.origin_val(
                    dm.arenas.origins.intern_untracked_origin(
                        OriginMutability.imm()
                    )
                )
            )
        var oids = List[OriginId](capacity=len(cargs))
        for ai in range(len(cargs)):
            var oid = dm._lower_ast_to_origin_id(
                diag, file_id, ast_idx, cargs[ai], scope, eff_site
            )
            if oid.is_valid() and Int(oid.raw) < Int(dm.arenas.origins.count()):
                if case .param_decl_ref(pd, _) = dm.arenas.origins.get(oid):
                    if case .some(.origin_val(b_oid)) = ctx.lookup_decl(pd):
                        if b_oid.is_valid():
                            oid = b_oid
            _eval_leaf_magic_origin_of_rt_deref(
                ast_idx, cargs[ai], dm, cf_ctx, oid
            )
            oids.append(oid)
        var res_oid = oids[0] if len(oids) == 1 else intern_origin_union_poc(
            dm.arenas.origins,
            dm.arenas.param_exprs,
            dm.arenas.types,
            oids,
        )
        return EvalResult.ok(PValue.origin_val(res_oid))
    if mk == AstMagicKind.magic_conforms_to and len(cargs) >= 2:
        var t_res = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            cargs[0],
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        if t_res.kind == EvalOutcomeKind.error_poisoned:
            return t_res^
        var tr_res = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            cargs[1],
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        if tr_res.kind == EvalOutcomeKind.error_poisoned:
            return tr_res^
        var tr_tid = TypeId.INVALID
        if case .type_val(tv_tr) = tr_res.value:
            tr_tid = tv_tr
        elif case .singleton_val(tv_tr) = tr_res.value:
            tr_tid = tv_tr
        var req_trs = List[TraitRefId]()
        if tr_tid.is_valid() and Int(tr_tid.raw) < Int(dm.arenas.types.count()):
            var tc = dm.arenas.types.resolve_canonical(tr_tid)
            var hops_tr = 0
            while (
                hops_tr < 4
                and tc.is_valid()
                and Int(tc.raw) < Int(dm.arenas.types.count())
            ):
                hops_tr += 1
                var tk = dm.arenas.types.get(tc).kind
                if case .meta_type(mi) = tk:
                    tc = dm.arenas.types.resolve_canonical(mi)
                elif case .some_trait(si) = tk:
                    tc = dm.arenas.types.resolve_canonical(si)
                elif case .generator_type(_, gb, _) = tk:
                    tc = dm.arenas.types.resolve_canonical(gb)
                else:
                    break
            if tc.is_valid() and Int(tc.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(tc).kind:
                    case .trait_type(tr0):
                        req_trs.append(tr0)
                    case .trait_intersection(trsp):
                        var trv = dm.arenas.types.trait_ref_slice_view(trsp)
                        for ti in range(len(trv)):
                            req_trs.append(trv[ti])
                    case _:
                        pass
        if len(req_trs) > 0:
            var target_pe = _pvalue_to_param_expr(
                dm.arenas.param_exprs, t_res.value
            )
            var acc_tb = TriBool.yes
            var last_prop = ParamExprId.INVALID
            var target_is_abstract = True
            var tgt_tid_cf = TypeId.INVALID
            if case .type_val(tv_t) = t_res.value:
                tgt_tid_cf = tv_t
            elif case .singleton_val(tv_t) = t_res.value:
                tgt_tid_cf = tv_t
            if tgt_tid_cf.is_valid() and Int(tgt_tid_cf.raw) < Int(
                dm.arenas.types.count()
            ):
                var tct_cf = dm.arenas.types.resolve_canonical(tgt_tid_cf)
                if tct_cf.is_valid() and Int(tct_cf.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(tct_cf).kind:
                        case (
                            .struct_type(_, _)
                            | .simd_type(_, _)
                            | .mlir_int_type(_, _)
                            | .mlir_index_type()
                            | .dtype_type()
                            | .string_type()
                            | .pop_int_literal_type()
                            | .pop_float_literal_type()
                            | .tuple_type(_)
                            | .fn_type(_, _, _, _)
                        ):
                            target_is_abstract = False
                        case _:
                            pass
            for ti in range(len(req_trs)):
                var prop = dm.arenas.param_exprs.intern(
                    ParamExprNode.type_conforms_to_trait(target_pe, req_trs[ti])
                )
                last_prop = prop
                var fp = fold_proposition(
                    prop,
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
                acc_tb = acc_tb.logical_and(fp[0])
                if acc_tb == TriBool.no:
                    if not target_is_abstract:
                        return EvalResult.ok(PValue.bool_val(False))
                    break
            if acc_tb == TriBool.yes:
                return EvalResult.ok(PValue.bool_val(True))
            if last_prop.is_valid():
                return EvalResult.ok(PValue.symbolic_param_expr(last_prop))

    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_sub_mlir_dyn_arg_match[
    H: ComptimeEvalDispatch
](
    arg_expr: ExprId,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
    scope: ScopeId,
    eff_site: FileSpan,
    int_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
    is_unevaluated: Bool,
    mut res_t: Optional[TypeId],
    mut is_non_t: Bool,
    mut iv_opt: Optional[Int64],
    mut is_dt: Bool,
    mut is_orig: Bool,
    mut is_plist: Bool,
    mut is_sym_unr: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var mar = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        arg_expr,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=True,
        is_unevaluated=is_unevaluated,
    )
    if mar.kind == EvalOutcomeKind.error_poisoned:
        return mar^
    match mar.value:
        case .type_val(tv) | .singleton_val(tv):
            res_t = tv
        case .int_val(iv, itid):
            iv_opt = iv
            res_t = itid
            var ict = dm.arenas.types.resolve_canonical(itid)
            if ict.is_valid() and Int(ict.raw) < Int(dm.arenas.types.count()):
                if case .dtype_type() = (dm.arenas.types.get(ict).kind):
                    is_dt = True
            is_non_t = True
        case .dtype_val(_):
            is_dt = True
            is_non_t = True
        case .origin_val(_):
            is_orig = True
            is_non_t = True
        case .struct_val(sv_tid, _):
            res_t = sv_tid
            is_non_t = True
            if _is_std_origin_type(sv_tid, dm, diag, eff_site):
                is_orig = True
        case .param_list_val(_, _):
            is_plist = True
            is_non_t = True
        case .symbolic_param_expr(se):
            if se.is_valid() and Int(se.raw) < len(dm.arenas.param_exprs.nodes):
                var se_tid = TypeId.INVALID
                var se_ty_val = TypeId.INVALID
                match (dm.arenas.param_exprs.nodes[Int(se.raw)]):
                    case .param_decl_ref(pd_s, pt):
                        se_tid = pt
                        se_ty_val = dm.arenas.types.intern(
                            TypeKind.param_decl_type(pd_s)
                        )
                    case .param_index_ref(d_s, i_s, pt):
                        se_tid = pt
                        se_ty_val = dm.arenas.types.intern(
                            TypeKind.param_index_type(d_s, i_s)
                        )
                    case .type_param(tv_s, _):
                        res_t = tv_s
                    case (
                        .param_list_get(_, _, _)
                        | .get_witness(_, _, _, _)
                        | .apply(_, _, _)
                        | .struct_extract_named(_, _, _)
                    ):
                        res_t = dm.arenas.types.intern(
                            TypeKind.type_projection(
                                dm.arenas.types.type_type(),
                                DeclId.INVALID,
                                se,
                            )
                        )
                    case _:
                        pass
                if se_tid.is_valid():
                    var sct = dm.arenas.types.resolve_canonical(se_tid)
                    if sct.is_valid() and Int(sct.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        var sk = dm.arenas.types.get(sct).kind
                        var is_ty_param = False
                        match sk:
                            case (
                                .type_type()
                                | .meta_type(_)
                                | .trait_type(_)
                                | .trait_intersection(_)
                                | .param_decl_type(_)
                                | .param_index_type(_, _)
                            ):
                                is_ty_param = True
                            case _:
                                pass
                        if is_ty_param:
                            if se_ty_val.is_valid():
                                res_t = se_ty_val
                        else:
                            if _is_std_origin_type(
                                sct,
                                dm,
                                diag,
                                eff_site,
                            ):
                                is_orig = True
                                is_non_t = True
                                res_t = sct
                            elif case .dtype_type() = (sk):
                                is_dt = True
                                is_non_t = True
                            else:
                                is_non_t = True
                                if _is_scalar_int_or_bool_type(
                                    sct,
                                    dm,
                                    diag,
                                    eff_site,
                                ):
                                    res_t = dm.arenas.types.intern(
                                        TypeKind.mlir_index_type()
                                    )
                                else:
                                    res_t = sct
        case .ellipsis_val():
            pass
        case _:
            is_non_t = True
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_sub_mlir_dyn_arg_plist[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    arg_expr: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut dargs: List[DynamicMlirArgInfo],
    mut label: String,
    mut res_t: Optional[TypeId],
    mut is_non_t: Bool,
    mut iv_opt: Optional[Int64],
    mut is_dt: Bool,
    mut is_orig: Bool,
    mut is_plist: Bool,
):
    if not is_plist and arg_expr.is_valid():
        var ma_u = dm.files.asts[Int(ast_idx)].unwrap_parens(arg_expr)
        var ma_chk = ma_u
        if ma_u.is_valid():
            var ma_k = dm.files.asts[Int(ast_idx)].get_expr(ma_u).kind
            if case .magic_call(ma_mk, ma_ca) = ma_k:
                if ma_mk == AstMagicKind.magic_type_of:
                    var ma_av = dm.files.asts[Int(ast_idx)].view_call_args(
                        ma_ca
                    )
                    if len(ma_av) == 1:
                        ma_chk = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            ma_av[0].value
                        )
            elif case .call(ma_cal, ma_ca2) = ma_k:
                var ma_cu = dm.files.asts[Int(ast_idx)].unwrap_parens(ma_cal)
                if ma_cu.is_valid():
                    if case .decl_ref(ma_csym, _) = (
                        dm.files.asts[Int(ast_idx)].get_expr(ma_cu).kind
                    ):
                        var ma_csym_c: UInt32 = ma_csym
                        if is_builtin_type_of_callee(
                            dm.arenas,
                            dm.pg,
                            dm.import_resolved_target,
                            scope,
                            ma_csym_c,
                        ):
                            var ma_av2 = dm.files.asts[
                                Int(ast_idx)
                            ].view_call_args(ma_ca2)
                            if len(ma_av2) == 1:
                                ma_chk = dm.files.asts[
                                    Int(ast_idx)
                                ].unwrap_parens(ma_av2[0].value)
        if ma_chk.is_valid():
            if case .attr_ref(ma_ab, ma_am, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(ma_chk).kind
            ):
                var ma_ab_c = ma_ab
                var ma_am_c: UInt32 = ma_am
                if dm.arenas.interner.resolve_ref(ma_am_c) == "values":
                    var ab_tok = ctx.begin_speculative_diags()
                    var ab_ev = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        ma_ab_c,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime=False,
                        is_unevaluated=True,
                    )
                    ctx.discard_speculative_diags(ab_tok, diag)
                    ctx.end_speculative_diags(
                        ab_tok,
                        diag,
                        commit=False,
                    )
                    if ab_ev.kind != EvalOutcomeKind.error_poisoned:
                        if case .struct_val(ab_svt, _) = ab_ev.value:
                            var ab_svc = dm.arenas.types.resolve_canonical(
                                ab_svt
                            )
                            if ab_svc.is_valid() and Int(ab_svc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(
                                    ab_sd, _
                                ) = dm.arenas.types.get(ab_svc).kind:
                                    if _is_typelist_or_paramlist_struct(
                                        ab_sd,
                                        dm,
                                    ).__bool__():
                                        is_plist = True
    if not is_plist and res_t:
        var rct_pl = dm.arenas.types.resolve_canonical(res_t.value())
        if rct_pl.is_valid() and Int(rct_pl.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(rct_pl).kind:
                case .param_list_type(_):
                    is_plist = True
                case .mlir_opaque_type(osym_pl):
                    if dm.arenas.interner.resolve_ref(osym_pl).startswith(
                        "!kgen.param_list<"
                    ):
                        is_plist = True
                case _:
                    pass
    dargs.append(
        DynamicMlirArgInfo(
            False,
            String(""),
            res_t,
            is_non_t,
            iv_opt,
            is_dt,
            is_orig,
            is_plist,
        )
    )
    label += "<expr>"


@inline(.never)
def _eval_leaf_sub_mlir_finalize(
    label: String,
    dargs: List[DynamicMlirArgInfo],
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
) -> EvalResult:
    if case .some(v_err) = (
        validate_dynamic_mlir_type_fragments(
            dargs, dm.arenas.types, dm.arenas.interner
        )
    ):
        var did = ctx._emit_diag(
            diag,
            "invalid-mlir-type",
            eff_site,
            v_err,
        )
        return EvalResult.failed(did)
    if (
        len(dargs) >= 3
        and dargs[0].is_static
        and dargs[0].static_frag == "!kgen.pointer<"
        and dargs[len(dargs) - 1].is_static
        and dargs[len(dargs) - 1].static_frag == ">"
        and not dargs[1].is_static
        and dargs[1].resolved_type.__bool__()
    ):
        var addr_sp: UInt32 = 0
        if len(dargs) >= 5 and dargs[3].int_val:
            addr_sp = UInt32(dargs[3].int_val.value())
        return EvalResult.ok(
            PValue.type_val(
                dm.arenas.types.intern(
                    TypeKind.pointer_type(
                        dargs[1].resolved_type.value(),
                        addr_sp,
                        False,
                    )
                )
            )
        )
    if (
        len(dargs) >= 5
        and dargs[0].is_static
        and dargs[0].static_frag == "!lit.ref<"
        and dargs[len(dargs) - 1].is_static
        and dargs[len(dargs) - 1].static_frag == ">"
        and not dargs[1].is_static
        and dargs[1].resolved_type.__bool__()
    ):
        var ref_addr: UInt32 = 0
        if len(dargs) >= 7 and dargs[5].int_val:
            ref_addr = UInt32(dargs[5].int_val.value())
        return EvalResult.ok(
            PValue.type_val(
                dm.arenas.types.intern(
                    TypeKind.ref_type(
                        dargs[1].resolved_type.value(),
                        dm.arenas.origins.intern_untracked_origin(
                            OriginMutability.parametric(ParamExprId.INVALID)
                        ),
                        ref_addr,
                    )
                )
            )
        )
    if (
        len(dargs) >= 3
        and dargs[0].is_static
        and dargs[0].static_frag.startswith("!pop.array<")
        and dargs[len(dargs) - 1].is_static
        and dargs[len(dargs) - 1].static_frag == ">"
    ):
        var arr_elem_t = TypeId.INVALID
        var arr_sz_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.value(PValue.ellipsis_val())
        )
        if (
            len(dargs) >= 5
            and not dargs[3].is_static
            and dargs[3].resolved_type.__bool__()
        ):
            arr_elem_t = dargs[3].resolved_type.value()
            if dargs[1].int_val:
                arr_sz_pe = dm.arenas.param_exprs.make_int(
                    dargs[1].int_val.value(),
                    dm.arenas.types.intern(TypeKind.mlir_index_type()),
                )
        elif (
            len(dargs) == 3
            and not dargs[1].is_static
            and dargs[1].resolved_type.__bool__()
            and "," in dargs[0].static_frag
        ):
            arr_elem_t = dargs[1].resolved_type.value()
            var fb = dargs[0].static_frag.as_bytes()
            var num_v: Int64 = 0
            var saw_d = False
            var ok_d = True
            for fi_b in range(11, len(fb)):
                var ch_b = fb[fi_b]
                if ch_b == UInt8(ord(",")):
                    break
                if ch_b >= UInt8(ord("0")) and ch_b <= UInt8(ord("9")):
                    num_v = num_v * 10 + Int64(ch_b - UInt8(ord("0")))
                    saw_d = True
                elif ch_b != UInt8(ord(" ")):
                    ok_d = False
                    break
            if saw_d and ok_d:
                arr_sz_pe = dm.arenas.param_exprs.make_int(
                    num_v,
                    dm.arenas.types.intern(TypeKind.mlir_index_type()),
                )
        if arr_elem_t.is_valid():
            return EvalResult.ok(
                PValue.type_val(
                    dm.arenas.types.intern(
                        TypeKind.pop_array_type(arr_sz_pe, arr_elem_t)
                    )
                )
            )
    return EvalResult.ok(
        PValue.type_val(
            dm.arenas.types.intern(
                TypeKind.mlir_opaque_type(dm.arenas.interner.intern(label))
            )
        )
    )


@inline(.never)
def _eval_leaf_sub_mlir_type[
    H: ComptimeEvalDispatch
](
    sub_s: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    if len(ctx.active_spec_stack) == 0:
        cf_ctx.memo.checked_mlir_exprs.add(
            (UInt64(file_id.raw) << 32) | UInt64(expr_id.raw)
        )
    var mview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s)
    var mn = len(mview)
    if mn == 0:
        var did = ctx._emit_diag(
            diag,
            "invalid-mlir-type",
            eff_site,
            "mlir magic expanded to an empty string",
        )
        return EvalResult.failed(did)
    var m_args = List[ExprId](capacity=mn)
    for mi in range(mn):
        m_args.append(mview[mi].value)
    var m_frags = List[Optional[String]](capacity=mn)
    var all_static = True
    for mi in range(mn):
        var mu = dm.files.asts[Int(ast_idx)].unwrap_parens(m_args[mi])
        var frag: Optional[String] = None
        if mu.is_valid():
            var mk = dm.files.asts[Int(ast_idx)].get_expr(mu).kind
            if case .decl_ref(msym_id, is_esc) = mk:
                if is_esc:
                    frag = String(dm.arenas.interner.resolve_ref(msym_id))
            elif case .string_lit(_, _) = mk:
                frag = _extract_ast_string(
                    dm.files.asts[Int(ast_idx)],
                    mu,
                    dm.arenas.interner,
                )
        if not frag:
            all_static = False
        m_frags.append(frag^)
    if all_static:
        var full_str = String("")
        for mi in range(mn):
            full_str += m_frags[mi].value()
        if case .some(mtid) = resolve_mlir_primitive_type(
            full_str, dm.arenas.types, dm.arenas.interner
        ):
            return EvalResult.ok(PValue.type_val(mtid))
        var did = ctx._emit_diag(
            diag,
            "invalid-mlir-type",
            eff_site,
            "invalid MLIR type: " + full_str,
        )
        return EvalResult.failed(did)
    if m_frags[0]:
        var head = m_frags[0].value()
        if not is_valid_mlir_type_head(head):
            var did = ctx._emit_diag(
                diag,
                "invalid-mlir-type",
                eff_site,
                "invalid MLIR type: " + head,
            )
            return EvalResult.failed(did)
        var dargs = List[DynamicMlirArgInfo](capacity=mn)
        var label = String("")
        for mi in range(mn):
            if m_frags[mi]:
                label += m_frags[mi].value()
                dargs.append(
                    DynamicMlirArgInfo(
                        True,
                        m_frags[mi].value(),
                        None,
                        False,
                        None,
                        False,
                        False,
                        False,
                    )
                )
            else:
                var res_t: Optional[TypeId] = None
                var is_non_t = False
                var iv_opt: Optional[Int64] = None
                var is_dt = False
                var is_orig = False
                var is_plist = False
                var is_sym_unr = False
                var mh = False
                var mr = _eval_leaf_sub_mlir_dyn_arg_match[H](
                    m_args[mi],
                    file_id,
                    ast_idx,
                    expr_id,
                    cur,
                    scope,
                    eff_site,
                    int_tid,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                    res_t,
                    is_non_t,
                    iv_opt,
                    is_dt,
                    is_orig,
                    is_plist,
                    is_sym_unr,
                    mh,
                )
                if mh:
                    return mr^
                _eval_leaf_sub_mlir_dyn_arg_plist[H](
                    file_id,
                    ast_idx,
                    m_args[mi],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    dargs,
                    label,
                    res_t,
                    is_non_t,
                    iv_opt,
                    is_dt,
                    is_orig,
                    is_plist,
                )
        return _eval_leaf_sub_mlir_finalize(
            label, dargs, eff_site, dm, diag, ctx
        )
    if mn == 1:
        var mar = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            m_args[0],
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=True,
            is_unevaluated=is_unevaluated,
        )
        if mar.kind == EvalOutcomeKind.error_poisoned:
            return mar^
        if case .type_val(mtid) = mar.value:
            return EvalResult.ok(PValue.type_val(mtid))
        if case .singleton_val(mtid) = mar.value:
            return EvalResult.ok(PValue.type_val(mtid))
    var did = ctx._emit_diag(
        diag,
        "invalid-mlir-type",
        eff_site,
        "invalid MLIR type subscript expression",
    )
    return EvalResult.failed(did)


@inline(.never)
def _eval_leaf_sub_pre_and_base[
    H: ComptimeEvalDispatch
](
    sub_b: ExprId,
    sub_s: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var sbu0 = dm.files.asts[Int(ast_idx)].unwrap_parens(sub_b)
    if sbu0.is_valid():
        var sbu0_kind = dm.files.asts[Int(ast_idx)].get_expr(sbu0).kind
        if case .decl_ref(bsym, _) = sbu0_kind:
            if dm.arenas.interner.resolve_ref(bsym) == "__mlir_type":
                var mh = False
                var mr = _eval_leaf_sub_mlir_type[H](
                    sub_s,
                    file_id,
                    ast_idx,
                    expr_id,
                    cur,
                    scope,
                    eff_site,
                    int_tid,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                    mh,
                )
                if mh:
                    return mr^
        elif case .attr_ref(pl_base, pl_msym, _) = sbu0_kind:
            var pl_op = String(dm.arenas.interner.resolve_ref(pl_msym))
            if _is_param_list_static_op_name(pl_op):
                var pl_bu = dm.files.asts[Int(ast_idx)].unwrap_parens(pl_base)
                if pl_bu.is_valid():
                    var pl_bkind = (
                        dm.files.asts[Int(ast_idx)].get_expr(pl_bu).kind
                    )
                    if case .decl_ref(pl_tsym, _) = pl_bkind:
                        var pl_tk = StdSymbols.classify_sym(
                            pl_tsym, dm.arenas.interner
                        )[0]
                        if (
                            pl_tk == StdSymbolKind.type_list
                            or pl_tk == StdSymbolKind.parameter_list
                        ):
                            var pl_tname = String(
                                dm.arenas.interner.resolve_ref(pl_tsym)
                            )
                            return _eval_param_list_static_op[H](
                                pl_tname,
                                pl_op,
                                sub_s,
                                file_id,
                                ast_idx,
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                eff_site,
                            )
            if _is_param_list_member_op_name(pl_op):
                var pl_rec = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    pl_base,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=is_unevaluated,
                )
                if pl_rec.kind != EvalOutcomeKind.error_poisoned:
                    if case .some(pl_unw) = _unwrap_param_list_pvalue(
                        pl_rec.value, dm, cf_ctx
                    ):
                        return _eval_param_list_member_op[H](
                            pl_unw[0],
                            pl_unw[1],
                            pl_op,
                            sub_s,
                            List[ExprId](),
                            file_id,
                            ast_idx,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                        )
    var br = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        sub_b,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
    )
    if br.kind == EvalOutcomeKind.error_poisoned:
        return br^
    handled = False
    return br^


@inline(.never)
def _eval_leaf_sub_plist_sym_pack(
    idx_v: Int64,
    elems: List[ParamExprId],
    pl_tid: TypeId,
    pl_unw: Tuple[PValue, Bool],
    has_sym_pack_l: Bool,
    single_pack_l: ParamExprId,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool,
) -> EvalResult:
    if has_sym_pack_l:
        var idx_pe_l = dm.arenas.param_exprs.make_int(
            idx_v,
            dm.arenas.types.intern(TypeKind.mlir_index_type()),
        )
        var base_pk_l = single_pack_l if single_pack_l.is_valid() else _pvalue_to_param_expr(
            dm.arenas.param_exprs, pl_unw[0]
        )
        var elem_rt_l = pl_tid
        if (
            (
                not elem_rt_l.is_valid()
                or elem_rt_l == dm.arenas.types.type_type()
            )
            and base_pk_l.is_valid()
            and Int(base_pk_l.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            if case .param_decl_ref(bpd_l, bpt_l) = (
                dm.arenas.param_exprs.nodes[Int(base_pk_l.raw)]
            ):
                var bpt_lc = dm.arenas.types.resolve_canonical(
                    bpt_l
                ) if bpt_l.is_valid() else TypeId.INVALID
                if (
                    (
                        not bpt_lc.is_valid()
                        or bpt_lc == dm.arenas.types.type_type()
                    )
                    and dm.arenas.decls.is_valid_id(bpd_l)
                    and dm.arenas.decls.has_signature(bpd_l)
                ):
                    bpt_lc = dm.arenas.types.resolve_canonical(
                        dm.arenas.decls.get_signature(bpd_l).type_id
                    )
                if bpt_lc.is_valid() and Int(bpt_lc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .param_list_type(el_lt) = (
                        dm.arenas.types.get(bpt_lc).kind
                    ):
                        elem_rt_l = el_lt
                    elif bpt_lc != dm.arenas.types.type_type():
                        elem_rt_l = bpt_lc
        return EvalResult.ok(
            PValue.symbolic_param_expr(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_list_get(base_pk_l, idx_pe_l, elem_rt_l)
                )
            )
        )
    if idx_v < 0 or idx_v >= Int64(len(elems)):
        var did = ctx._emit_diag(
            diag,
            "param-list-oob",
            eff_site,
            "parameter list index "
            + String(idx_v)
            + " out of bounds for length "
            + String(len(elems)),
        )
        return EvalResult.failed(did)
    return eval_param_expr_with_inliner(
        elems[Int(idx_v)],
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


@inline(.never)
def _eval_leaf_sub_mem_and_plist[
    H: ComptimeEvalDispatch
](
    sub_s: SliceSpan,
    br_val: PValue,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    if case .mem_ref_val(raw_id, _) = br_val:
        if (raw_id & _CT_LIST_BLOB_TAG) != 0:
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s)
            if len(sview) >= 1:
                var iv_e = sview[0].value
                var ir = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    iv_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime,
                    is_unevaluated,
                )
                if ir.kind == EvalOutcomeKind.error_poisoned:
                    return ir^
                var lidx = Int(raw_id & UInt32(0x3FFF_FFFF))
                if case .int_val(idx_v, _) = ir.value:
                    if lidx < len(cf_ctx.exec.ct_lists):
                        var ii = Int(idx_v)
                        if ii < 0:
                            ii += len(cf_ctx.exec.ct_lists[lidx])
                        if ii >= 0 and ii < len(cf_ctx.exec.ct_lists[lidx]):
                            return EvalResult.ok(cf_ctx.exec.ct_lists[lidx][ii])
                if (
                    is_unevaluated
                    and not require_comptime
                    and lidx < len(cf_ctx.exec.ct_list_elem_types)
                    and cf_ctx.exec.ct_list_elem_types[lidx].is_valid()
                ):
                    return EvalResult.ok(
                        _record_opaque_rt_expr(
                            dm,
                            cf_ctx,
                            True,
                            cf_ctx.exec.ct_list_elem_types[lidx],
                        )
                    )
    elif case .some(pl_unw) = (
        _unwrap_param_list_instance_for_subscript(br_val, dm, cf_ctx)
    ):
        var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s)
        if len(sview) >= 1:
            var iv_e = sview[0].value
            var ir = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                iv_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime,
                is_unevaluated,
            )
            if ir.kind == EvalOutcomeKind.error_poisoned:
                return ir^
            if case .symbolic_param_expr(sym_list_eid) = pl_unw[0]:
                var elem_tid = dm.arenas.types.type_type() if pl_unw[
                    1
                ] else int_tid
                return eval_param_list_get(
                    sym_list_eid,
                    _pvalue_to_param_expr(dm.arenas.param_exprs, ir.value),
                    elem_tid,
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    cf_ctx.memo.inliner,
                    diag,
                    eff_site,
                )
            if case .param_list_val(pl_tid, espan) = pl_unw[0]:
                if case .int_val(idx_v, _) = ir.value:
                    var elems = dm.arenas.param_exprs._snapshot_args(espan)
                    var has_sym_pack_l = False
                    var single_pack_l = ParamExprId.INVALID
                    var check_lim_l = Int(idx_v) + 1 if (
                        idx_v >= 0 and Int(idx_v) + 1 < len(elems)
                    ) else len(elems)
                    for eli in range(check_lim_l):
                        var ep_l = elems[eli]
                        if ep_l.is_valid() and Int(ep_l.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            var is_pk_l = False
                            var unw_pk_l = ep_l
                            match dm.arenas.param_exprs.nodes[Int(ep_l.raw)]:
                                case .unpacked(u_in_l):
                                    is_pk_l = True
                                    unw_pk_l = u_in_l
                                case .param_decl_ref(pd_l, pt_l):
                                    var pt_lc = (
                                        dm.arenas.types.resolve_canonical(
                                            pt_l
                                        ) if pt_l.is_valid() else TypeId.INVALID
                                    )
                                    if (
                                        (
                                            not pt_lc.is_valid()
                                            or pt_lc
                                            == dm.arenas.types.type_type()
                                        )
                                        and dm.arenas.decls.is_valid_id(pd_l)
                                        and dm.arenas.decls.has_signature(pd_l)
                                    ):
                                        pt_lc = (
                                            dm.arenas.types.resolve_canonical(
                                                dm.arenas.decls.get_signature(
                                                    pd_l
                                                ).type_id
                                            )
                                        )
                                    if pt_lc.is_valid() and Int(
                                        pt_lc.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .param_list_type(_) = (
                                            dm.arenas.types.get(pt_lc).kind
                                        ):
                                            is_pk_l = True
                                    if (
                                        not is_pk_l
                                        and dm.arenas.decls.is_valid_id(pd_l)
                                    ):
                                        var pd_lu = _unwrap_import_decl(
                                            dm, diag, pd_l, eff_site
                                        )
                                        if pd_lu in dm.variadic_param_decls:
                                            is_pk_l = True
                                        elif dm.arenas.decls.is_valid_id(pd_lu):
                                            var l_par = _unwrap_import_decl(
                                                dm,
                                                diag,
                                                dm.arenas.decls.get_entry(
                                                    pd_lu
                                                ).parent_decl,
                                                eff_site,
                                            )
                                            if dm.arenas.decls.is_valid_id(
                                                l_par
                                            ) and dm.arenas.decls.has_signature(
                                                l_par
                                            ):
                                                var lp_pds = dm.arenas.decls.decl_ids_view(
                                                    dm.arenas.decls.get_signature(
                                                        l_par
                                                    ).param_decls
                                                )
                                                var lp_sp = dm.arenas.decls.get_param_specs(
                                                    l_par
                                                )
                                                if not lp_sp.is_empty():
                                                    var lp_sv = dm.arenas.types.fn_param_slice_view(
                                                        lp_sp
                                                    )
                                                    for lpi in range(
                                                        min(
                                                            len(lp_pds),
                                                            len(lp_sv),
                                                        )
                                                    ):
                                                        if lp_pds[lpi] == pd_lu:
                                                            var lpk = lp_sv[
                                                                lpi
                                                            ].passing
                                                            if (
                                                                lpk
                                                                == PassingKind.variadic_types
                                                                or lpk
                                                                == PassingKind.variadic_vals
                                                            ):
                                                                is_pk_l = True
                                                            break
                                case .param_index_ref(_, _, pt_l):
                                    var pt_lc2 = (
                                        dm.arenas.types.resolve_canonical(
                                            pt_l
                                        ) if pt_l.is_valid() else TypeId.INVALID
                                    )
                                    if pt_lc2.is_valid() and Int(
                                        pt_lc2.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .param_list_type(_) = (
                                            dm.arenas.types.get(pt_lc2).kind
                                        ):
                                            is_pk_l = True
                                case _:
                                    pass
                            if is_pk_l:
                                has_sym_pack_l = True
                                if len(elems) == 1:
                                    single_pack_l = unw_pk_l
                                break
                    return _eval_leaf_sub_plist_sym_pack(
                        idx_v,
                        elems,
                        pl_tid,
                        pl_unw,
                        has_sym_pack_l,
                        single_pack_l,
                        eff_site,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime,
                    )
                elif (
                    is_unevaluated
                    and not require_comptime
                    and pl_tid.is_valid()
                ):
                    var cpl = dm.arenas.types.resolve_canonical(pl_tid)
                    if cpl.is_valid() and Int(cpl.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .tuple_type(_) = dm.arenas.types.get(cpl).kind:
                            return EvalResult.ok(
                                _record_opaque_rt_expr(
                                    dm,
                                    cf_ctx,
                                    True,
                                    TypeId.INVALID,
                                    is_confirmed_rt=True,
                                )
                            )
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_sub_type_val_bind_params[
    H: ComptimeEvalDispatch
](
    sd: DeclId,
    ct: TypeId,
    staged_pspan: SliceSpan,
    has_staged_holes: Bool,
    pdecls: List[DeclId],
    s_kw_vals: List[Tuple[UInt32, PValue]],
    mut s_pes: List[ParamExprId],
    s_is_hole: List[Bool],
    has_ellipsis_or_star: Bool,
    has_ellipsis: Bool,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut new_holes: List[Int],
    mut handled: Bool,
) -> EvalResult:
    handled = True
    var np = len(pdecls)
    var p_span = dm.arenas.decls.get_param_specs(sd)
    var p_specs_v = dm.arenas.types.fn_param_slice_view(p_span)
    var p_specs = List[FnParamSpec](capacity=len(p_specs_v))
    for pi in range(len(p_specs_v)):
        p_specs.append(p_specs_v[pi])
    var se = dm.arenas.decls.get_entry(sd).copy()
    var enforce_arity = (se.source_kind == DeclOriginSource.mojo_source) or (
        len(p_specs) == np
    )
    if has_staged_holes:
        var old_holes = List[Int]()
        if case .some(oh) = cf_ctx.memo.struct_hole_slots.find(ct):
            old_holes = oh.copy()
        var old_pv = dm.arenas.types.param_slice_view(staged_pspan)
        var merged_pes = List[ParamExprId](capacity=max(len(old_pv), np))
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
            allow_infer_from_call=has_ellipsis_or_star,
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
                hi < len(slot_res.slot_filled) and not slot_res.slot_filled[hi]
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
                    dm.arenas.param_exprs,
                    slot_res.sub_vals[hi],
                )
        s_pes = merged_pes^
    else:
        var slot_res = _resolve_param_slots_core[H](
            sd,
            pdecls,
            p_specs,
            s_kw_vals,
            allow_infer_from_call=has_ellipsis_or_star,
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
                pi < len(slot_res.slot_filled) and not slot_res.slot_filled[pi]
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
                if sai2 >= 0 and sai2 < len(s_is_hole) and s_is_hole[sai2]:
                    pi_is_hole = True
            if (
                not pi_is_hole
                and pi < len(slot_res.slot_filled)
                and slot_res.slot_filled[pi]
            ):
                ordered.append(
                    _pvalue_to_param_expr(
                        dm.arenas.param_exprs,
                        slot_res.sub_vals[pi],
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
                        dm.arenas.param_exprs,
                        slot_res.extra_vals[xi],
                    )
                )
        s_pes = ordered^
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_sub_type_val[
    H: ComptimeEvalDispatch
](
    bt: TypeId,
    sub_s: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var ct = dm.arenas.types.resolve_canonical(bt)
    if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
        var ctkind = dm.arenas.types.get(ct).kind
        if case .struct_type(sd_raw, old_pspan) = ctkind:
            var has_staged_holes = (not old_pspan.is_empty()) and (
                ct in cf_ctx.memo.struct_hole_slots
            )
            if old_pspan.is_empty() or has_staged_holes:
                var sd = _unwrap_import_decl(dm, diag, sd_raw, eff_site)
                var staged_pspan = old_pspan
                var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s)
                var s_items = List[AstCallArg](capacity=len(sview))
                for si in range(len(sview)):
                    s_items.append(sview[si])
                var has_ellipsis_or_star = False
                var has_ellipsis = False
                var s_is_hole = List[Bool](capacity=len(s_items))
                var s_is_ellipsis = List[Bool](capacity=len(s_items))
                for si in range(len(s_items)):
                    var item_hole = False
                    var item_ell = False
                    if s_items[si].unpack_style == AstArgUnpackStyle.star:
                        has_ellipsis_or_star = True
                    var su = dm.files.asts[Int(ast_idx)].unwrap_parens(
                        s_items[si].value
                    )
                    if su.is_valid():
                        var sk = dm.files.asts[Int(ast_idx)].get_expr(su).kind
                        if case .ellipsis_lit() = sk:
                            has_ellipsis_or_star = True
                            has_ellipsis = True
                            item_hole = True
                            item_ell = True
                        elif case .discard_lit() = sk:
                            item_hole = True
                        elif case .decl_ref(wsym, _) = sk:
                            if wsym == StringInterner.SYM_WILDCARD:
                                item_hole = True
                        elif case .unary_op(uop, _) = sk:
                            if uop == AstUnaryOp.unpack_star:
                                has_ellipsis_or_star = True
                    s_is_hole.append(item_hole)
                    s_is_ellipsis.append(item_ell)
                var s_pes = List[ParamExprId](capacity=len(s_items))
                var s_kw_vals = List[Tuple[UInt32, PValue]](
                    capacity=len(s_items)
                )
                for si in range(len(s_items)):
                    var sr = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        s_items[si].value,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime=True,
                        is_unevaluated=is_unevaluated,
                    )
                    if sr.kind == EvalOutcomeKind.error_poisoned:
                        return sr^
                    var eff_sr_val = sr.value
                    if s_items[si].unpack_style == AstArgUnpackStyle.star:
                        if case .some(pl_unw) = (
                            _unwrap_param_list_pvalue(sr.value, dm, cf_ctx)
                        ):
                            if case .param_list_val(_, _) = pl_unw[0]:
                                eff_sr_val = pl_unw[0]
                    s_kw_vals.append((s_items[si].keyword_sym, eff_sr_val))
                    s_pes.append(
                        _pvalue_to_param_expr(dm.arenas.param_exprs, eff_sr_val)
                    )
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
                if dm.arenas.decls.is_valid_id(
                    sd
                ) and dm.arenas.decls.has_signature(sd):
                    var ssig = dm.arenas.decls.get_signature(sd).copy()
                    var pdecls_v = dm.arenas.decls.decl_ids_view(
                        ssig.param_decls
                    )
                    var pdecls = List[DeclId](capacity=len(pdecls_v))
                    for pi in range(len(pdecls_v)):
                        pdecls.append(pdecls_v[pi])
                    var np = len(pdecls)
                    if np > 0:
                        var bp_h = False
                        var bp_r = _eval_leaf_sub_type_val_bind_params[H](
                            sd,
                            ct,
                            staged_pspan,
                            has_staged_holes,
                            pdecls,
                            s_kw_vals,
                            s_pes,
                            s_is_hole,
                            has_ellipsis_or_star,
                            has_ellipsis,
                            eff_site,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            new_holes,
                            bp_h,
                        )
                        if bp_h:
                            return bp_r^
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
                            var gi_sym = dm.arenas.interner.intern(
                                "__getitem_param__"
                            )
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
                                    "type has no free parameters;"
                                    " remove extra parameter"
                                    " binding"
                                ),
                            )
                            return EvalResult.failed(did)
                var nps = dm.arenas.types.intern_param_slice(ImmSpan(s_pes))
                var res_tid = dm.arenas.types.intern(
                    TypeKind.struct_type(sd, nps)
                )
                if len(new_holes) > 0:
                    cf_ctx.memo.struct_hole_slots[res_tid] = new_holes^
                else:
                    if case .some(werr) = (
                        _discharge_struct_where_constraints[H](
                            sd,
                            res_tid,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                        )
                    ):
                        return EvalResult.failed(werr)
                    if case .some(berr) = (
                        _check_struct_param_trait_bounds_ct(
                            sd,
                            res_tid,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                        )
                    ):
                        return EvalResult.failed(berr)
                return EvalResult.ok(PValue.type_val(res_tid))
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
                return EvalResult.failed(did)
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_sub_gen_mojo_cache_and_outer[
    H: ComptimeEvalDispatch
](
    gd: DeclId,
    bound_outer_ct: TypeId,
    g_vals: List[PValue],
    eff_site: FileSpan,
    is_unevaluated: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut env_sig: UInt64,
    mut ak_h: UInt64,
    mut cyc_h: UInt64,
    mut diag_rec_before: Int,
    mut gf: Int,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    env_sig = ctx.current_env_sig()
    ak_h = 14695981039346656037
    ak_h = (ak_h ^ UInt64(gd.raw)) * 1099511628211
    ak_h = (ak_h ^ (UInt64(1) if is_unevaluated else UInt64(0))) * 1099511628211
    ak_h = (ak_h ^ env_sig) * 1099511628211
    ak_h = (ak_h ^ UInt64(bound_outer_ct.raw)) * 1099511628211
    ak_h = (ak_h ^ UInt64(len(g_vals))) * 1099511628211
    for ai in range(len(g_vals)):
        ak_h = (ak_h ^ UInt64(hash(g_vals[ai]))) * 1099511628211
    if not bound_outer_ct.is_valid():
        if case .some(bucket) = (cf_ctx.memo.alias_inst_memo.find(ak_h)):
            for bi in range(len(bucket)):
                ref ent = bucket[bi]
                if (
                    ent.gd == gd
                    and ent.is_uneval == is_unevaluated
                    and ent.env_sig == env_sig
                    and len(ent.args) == len(g_vals)
                ):
                    var args_eq = True
                    for ai in range(len(g_vals)):
                        if ent.args[ai] != g_vals[ai]:
                            args_eq = False
                            break
                    if args_eq:
                        return EvalResult(
                            ent.outcome_kind,
                            ent.val,
                        )
    var cyc_outer_l = UInt64(
        bound_outer_ct.raw
    ) if bound_outer_ct.is_valid() else UInt64(0)
    cyc_h = _hash_alias_cycle_key(gd, cyc_outer_l, g_vals)
    if case .some(cbucket) = (
        cf_ctx.recursion.active_alias_inst_keys.find(cyc_h)
    ):
        for ci in range(len(cbucket)):
            if (
                cbucket[ci].gd == gd
                and cbucket[ci].env_sig == cyc_outer_l
                and _pvalues_list_eq(
                    cbucket[ci].args,
                    g_vals,
                )
            ):
                var did = ctx._emit_diag(
                    diag,
                    "recursive-decl-cycle",
                    eff_site,
                    "cyclic comptime alias instantiation",
                )
                return EvalResult.failed(did)
    if len(ctx.frames) >= 256:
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
            return EvalResult.ok(PValue.symbolic_param_expr(depth_pid))
        var did = ctx._emit_diag(
            diag,
            "comptime-recursion-limit",
            eff_site,
            "comptime alias instantiation exceeded recursion limit",
        )
        return EvalResult.failed(did)
    diag_rec_before = len(diag.records)
    gf = ctx.push_frame()
    if bound_outer_ct.is_valid():
        var self_sym_g = dm.arenas.interner.intern("Self")
        ctx.bind_local(
            self_sym_g,
            PValue.type_val(bound_outer_ct),
        )
        if case .struct_type(osd_b_raw, o_pspan) = dm.arenas.types.get(
            bound_outer_ct
        ).kind:
            var o_pspan_c = o_pspan
            var osd_b = _unwrap_import_decl(
                dm,
                diag,
                osd_b_raw,
                eff_site,
            )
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
                var onb = min(
                    len(opd_list),
                    len(opv_list),
                )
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
                    ctx.bind_decl(
                        opd_list[opi],
                        obval,
                    )
                    var opsym = dm.arenas.decls.get_entry(
                        opd_list[opi]
                    ).name_sym
                    if opsym != 0:
                        ctx.bind_local(opsym, obval)
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_sub_gen_mojo_slots_eval[
    H: ComptimeEvalDispatch
](
    gd: DeclId,
    ge_scope: ScopeId,
    gsig: DeclSignature,
    pdecls: List[DeclId],
    g_vals: List[PValue],
    g_kw_vals: List[Tuple[UInt32, PValue]],
    has_g_ellipsis: Bool,
    bound_outer_ct: TypeId,
    g_file_id: FileId,
    g_ast: UInt32,
    gcd_init_expr: ExprId,
    env_sig: UInt64,
    ak_h: UInt64,
    cyc_h: UInt64,
    diag_rec_before: Int,
    gf: Int,
    eff_site: FileSpan,
    is_unevaluated: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> EvalResult:
    var handled_ms_slots = False
    var alias_chk_pes = List[ParamExprId]()
    var ms_gct0 = dm.arenas.types.resolve_canonical(gsig.type_id)
    if ms_gct0.is_valid() and Int(ms_gct0.raw) < Int(dm.arenas.types.count()):
        if case .generator_type(ms_gp_span, _, _) = dm.arenas.types.get(
            ms_gct0
        ).kind:
            var ms_gp_specs = dm.arenas.types.fn_param_slice_view(ms_gp_span)
            var n_ms_gp = len(ms_gp_specs)
            if n_ms_gp > 0:
                handled_ms_slots = True
                var ms_eff_pds = List[DeclId](capacity=n_ms_gp)
                var ms_gp_list = List[FnParamSpec](capacity=n_ms_gp)
                for mgi in range(n_ms_gp):
                    ms_eff_pds.append(
                        pdecls[mgi] if mgi < len(pdecls) else DeclId.INVALID
                    )
                    ms_gp_list.append(ms_gp_specs[mgi])
                var ms_slot_res = _resolve_param_slots_core[H](
                    gd,
                    ms_eff_pds,
                    ms_gp_list,
                    g_kw_vals,
                    allow_infer_from_call=has_g_ellipsis,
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
                if ms_slot_res.err_diag:
                    ctx.pop_frame(gf)
                    return EvalResult.failed(ms_slot_res.err_diag.value())
                for mgi in range(n_ms_gp):
                    if (
                        mgi < len(ms_slot_res.slot_filled)
                        and ms_slot_res.slot_filled[mgi]
                    ):
                        var bval_m = ms_slot_res.sub_vals[mgi]
                        alias_chk_pes.append(
                            _pvalue_to_param_expr(
                                dm.arenas.param_exprs,
                                bval_m,
                            )
                        )
                        if ms_eff_pds[mgi].is_valid():
                            ctx.bind_decl(
                                ms_eff_pds[mgi],
                                bval_m,
                            )
                            var psym_m = dm.arenas.decls.get_entry(
                                ms_eff_pds[mgi]
                            ).name_sym
                            if psym_m != 0:
                                ctx.bind_local(
                                    psym_m,
                                    bval_m,
                                )
                    else:
                        alias_chk_pes.append(ParamExprId.INVALID)
    if not handled_ms_slots:
        for pi in range(len(g_vals)):
            alias_chk_pes.append(
                _pvalue_to_param_expr(
                    dm.arenas.param_exprs,
                    g_vals[pi],
                )
            )
    if case .some(a_berr) = (
        _check_decl_param_bounds_and_types_ct(
            gd,
            alias_chk_pes,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
        )
    ):
        ctx.pop_frame(gf)
        return EvalResult.failed(a_berr)
    if not handled_ms_slots:
        var nb = min(len(pdecls), len(g_vals))
        for pi in range(nb):
            ctx.bind_decl(pdecls[pi], g_vals[pi])
            var psym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
            if psym != 0:
                ctx.bind_local(psym, g_vals[pi])
    var cyc_outer_s = UInt64(
        bound_outer_ct.raw
    ) if bound_outer_ct.is_valid() else UInt64(0)
    ref c_bucket = cf_ctx.recursion.active_alias_inst_keys.setdefault(
        cyc_h,
        List[_ActiveAliasInstKey](),
    )
    c_bucket.append(_ActiveAliasInstKey(gd, cyc_outer_s, g_vals.copy()))
    var ev_a = H.eval_comptime_ast_expr(
        g_file_id,
        g_ast,
        gcd_init_expr,
        ge_scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=True,
        is_unevaluated=is_unevaluated,
    )
    if ev_a.kind != EvalOutcomeKind.error_poisoned:
        if case .some(g_ref) = dm.decl_ast_ref.get(gd):
            var g_sid = g_ref[1]
            if case .comptime_decl(gcd_idx) = (
                dm.files.asts[Int(g_ast)].get_stmt(g_sid).kind
            ):
                var gcd = dm.files.asts[Int(g_ast)].get_comptime_decl(gcd_idx)
                if gcd.name_sym != 0 and gcd.type_ann.is_valid():
                    ev_a = EvalResult.ok(
                        _coerce_comptime_decl_init_pvalue[H](
                            ev_a.value,
                            gcd.type_ann,
                            g_file_id,
                            g_ast,
                            ge_scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                        )
                    )
    _remove_active_alias_inst_key(
        cf_ctx,
        cyc_h,
        gd,
        cyc_outer_s,
        g_vals,
    )
    ctx.pop_frame(gf)
    if (
        not bound_outer_ct.is_valid()
        and ev_a.kind != EvalOutcomeKind.error_poisoned
        and len(diag.records) == diag_rec_before
        and len(ctx.active_spec_stack) == 0
        and gd not in cf_ctx.recursion.active_ct_decls
    ):
        ref m_bucket = cf_ctx.memo.alias_inst_memo.setdefault(
            ak_h,
            List[_AliasInstEntry](),
        )
        m_bucket.append(
            _AliasInstEntry(
                gd,
                is_unevaluated,
                cf_ctx.exec.in_uninstantiated_generic,
                env_sig,
                g_vals.copy(),
                ev_a.kind,
                ev_a.value,
            )
        )
    return ev_a^


@inline(.never)
def _eval_leaf_sub_gen_mojoc[
    H: ComptimeEvalDispatch
](
    gd: DeclId,
    gsig: DeclSignature,
    pdecls: List[DeclId],
    g_pes: List[ParamExprId],
    g_kw_vals: List[Tuple[UInt32, PValue]],
    g_is_hole: List[Bool],
    has_g_ellipsis: Bool,
    eff_site: FileSpan,
    require_comptime: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut handled: Bool,
) -> EvalResult:
    handled = True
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
                    return EvalResult.failed(slot_res.err_diag.value())
                partial_binds = List[ParamExprId](capacity=n_gp)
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
                    else:
                        has_hole_slot = True
                        partial_binds.append(ParamExprId.INVALID)
                if slot_res.all_slots_filled and not has_hole_slot:
                    is_partial = False
                    eff_pes = partial_binds.copy()
                else:
                    is_partial = True
    var mojoc_chk_pes = partial_binds.copy() if (
        is_partial and len(partial_binds) > 0
    ) else eff_pes.copy()
    if len(mojoc_chk_pes) > 0:
        if case .some(ma_berr) = (
            _check_decl_param_bounds_and_types_ct(
                gd,
                mojoc_chk_pes,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
            )
        ):
            return EvalResult.failed(ma_berr)
    if dm.arenas.decls.has_body(gd):
        if case .some(cv) = (dm.arenas.decls.get_body(gd).comptime_value):
            var cv_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, cv)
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
                dm.arenas.constraints,
                diag,
                eff_site,
            )
            return eval_param_expr_with_inliner(
                sub_pe,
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
    if gsig.type_id.is_valid():
        var gct = dm.arenas.types.resolve_canonical(gsig.type_id)
        if gct.is_valid() and Int(gct.raw) < Int(dm.arenas.types.count()):
            if case .meta_type(inner_t) = (dm.arenas.types.get(gct).kind):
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
                    dm.arenas.constraints,
                    diag,
                    eff_site,
                )
                return EvalResult.ok(PValue.type_val(sub_t))
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_sub_gen_val[
    H: ComptimeEvalDispatch
](
    gd_raw: DeclId,
    g_bound: SliceSpan,
    sub_s: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var gd = _unwrap_import_decl(dm, diag, gd_raw, eff_site)
    if dm.arenas.decls.is_valid_id(gd):
        var ge = dm.arenas.decls.get_entry(gd).copy()
        var bound_outer_ct = TypeId.INVALID
        if not g_bound.is_empty():
            var gb_args = dm.arenas.param_exprs._snapshot_args(g_bound)
            if len(gb_args) == 1:
                var o_info = _extract_leading_outer_struct_gen_info(
                    dm, diag, gd, gb_args, eff_site
                )
                if o_info[0]:
                    bound_outer_ct = dm.arenas.types.intern(
                        TypeKind.struct_type(o_info[1], o_info[2])
                    )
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
                return EvalResult.failed(did)
            var ge_chk = dm.arenas.decls.get_entry(gd).copy()
            if ge_chk.is_erroneous:
                return EvalResult.failed(ge_chk.primary_diag)
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_s)
            var g_items = List[ExprId](capacity=len(sview))
            var g_kws = List[UInt32](capacity=len(sview))
            var g_is_hole = List[Bool](capacity=len(sview))
            var has_g_ellipsis = False
            for si in range(len(sview)):
                g_items.append(sview[si].value)
                g_kws.append(sview[si].keyword_sym)
                var gu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                    sview[si].value
                )
                var is_h = False
                if gu.is_valid():
                    var gk = dm.files.asts[Int(ast_idx)].get_expr(gu).kind
                    if case .ellipsis_lit() = gk:
                        is_h = True
                        has_g_ellipsis = True
                    elif case .discard_lit() = gk:
                        is_h = True
                    elif case .decl_ref(gsym, _) = gk:
                        if gsym == StringInterner.SYM_WILDCARD:
                            is_h = True
                g_is_hole.append(is_h)
            var g_vals = List[PValue](capacity=len(g_items))
            var g_pes = List[ParamExprId](capacity=len(g_items))
            var g_kw_vals = List[Tuple[UInt32, PValue]](capacity=len(g_items))
            for si in range(len(g_items)):
                var sr = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    g_items[si],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=True,
                    is_unevaluated=is_unevaluated,
                )
                if sr.kind == EvalOutcomeKind.error_poisoned:
                    return sr^
                g_vals.append(sr.value)
                g_kw_vals.append((g_kws[si], sr.value))
                g_pes.append(
                    _pvalue_to_param_expr(dm.arenas.param_exprs, sr.value)
                )
            if dm.arenas.decls.has_signature(gd):
                var gsig = dm.arenas.decls.get_signature(gd).copy()
                var pv_d = dm.arenas.decls.decl_ids_view(gsig.param_decls)
                var pdecls = List[DeclId](capacity=len(pv_d))
                for pi in range(len(pv_d)):
                    pdecls.append(pv_d[pi])
                var g_ok = dm.arenas.std_symbols.kind_of_decl(gd)
                if (
                    g_ok == StdSymbolKind.any_origin
                    or g_ok == StdSymbolKind.untracked_origin
                ):
                    var om_g = OriginMutability.imm()
                    if len(g_vals) > 0:
                        var mv_l = g_vals[0]
                        if case .symbolic_param_expr(mspe_l) = mv_l:
                            if mspe_l.is_valid() and Int(mspe_l.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .value(mv_lin) = (
                                    dm.arenas.param_exprs.nodes[Int(mspe_l.raw)]
                                ):
                                    mv_l = mv_lin
                        match mv_l:
                            case .bool_val(gb):
                                om_g = (
                                    OriginMutability.mut() if gb else OriginMutability.imm()
                                )
                            case .int_val(giv, _):
                                om_g = (
                                    OriginMutability.mut() if giv
                                    != 0 else OriginMutability.imm()
                                )
                            case _:
                                om_g = OriginMutability.parametric(
                                    _pvalue_to_param_expr(
                                        dm.arenas.param_exprs,
                                        mv_l,
                                    )
                                )
                    var oid_g = dm.arenas.origins.intern_untracked_origin(
                        om_g
                    ) if (
                        g_ok == StdSymbolKind.untracked_origin
                    ) else dm.arenas.origins.intern_any_origin(
                        om_g
                    )
                    return EvalResult.ok(PValue.origin_val(oid_g))
                if ge.source_kind == DeclOriginSource.mojo_source:
                    var g_ref = dm.decl_ast_ref.get(gd)
                    if g_ref:
                        var gr = g_ref.value()
                        var g_ast = dm.files.entries[Int(gr[0].raw)].ast_idx
                        if case .comptime_decl(gcd_idx) = (
                            dm.files.asts[Int(g_ast)].get_stmt(gr[1]).kind
                        ):
                            var gcd = dm.files.asts[
                                Int(g_ast)
                            ].get_comptime_decl(gcd_idx)
                            if gcd.init_expr.is_valid():
                                var env_sig = UInt64(0)
                                var ak_h = UInt64(0)
                                var cyc_h = UInt64(0)
                                var diag_rec_before = 0
                                var gf = 0
                                var ch = False
                                var cr = (
                                    _eval_leaf_sub_gen_mojo_cache_and_outer[H](
                                        gd,
                                        bound_outer_ct,
                                        g_vals,
                                        eff_site,
                                        is_unevaluated,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                        env_sig,
                                        ak_h,
                                        cyc_h,
                                        diag_rec_before,
                                        gf,
                                        ch,
                                    )
                                )
                                if ch:
                                    return cr^
                                return _eval_leaf_sub_gen_mojo_slots_eval[H](
                                    gd,
                                    ge.scope,
                                    gsig,
                                    pdecls,
                                    g_vals,
                                    g_kw_vals,
                                    has_g_ellipsis,
                                    bound_outer_ct,
                                    gr[0],
                                    g_ast,
                                    gcd.init_expr,
                                    env_sig,
                                    ak_h,
                                    cyc_h,
                                    diag_rec_before,
                                    gf,
                                    eff_site,
                                    is_unevaluated,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                )
                else:
                    var mh = False
                    var mr = _eval_leaf_sub_gen_mojoc[H](
                        gd,
                        gsig,
                        pdecls,
                        g_pes,
                        g_kw_vals,
                        g_is_hole,
                        has_g_ellipsis,
                        eff_site,
                        require_comptime,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        mh,
                    )
                    if mh:
                        return mr^
        elif ge.kind == DeclKind.fn_decl:
            return _eval_fn_decl_subscript_gen[H](
                gd,
                g_bound,
                file_id,
                ast_idx,
                sub_s,
                scope,
                eff_site,
                is_unevaluated,
                dm,
                diag,
                ctx,
                cf_ctx,
            )
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_sub_rt_fallback[
    H: ComptimeEvalDispatch
](
    sub_b: ExprId,
    sub_s: SliceSpan,
    br_val: PValue,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
                                dm.arenas.decls.get_signature(md_b).type_id,
                                dm,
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
                    if case .some(tup_elems) = (
                        _extract_tuple_elem_types(
                            base_tid, dm, diag, ctx, cf_ctx, eff_site
                        )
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
                    elif case .some(ct_elem) = (
                        _extract_container_elem_type(
                            base_tid, dm, diag, ctx, cf_ctx, eff_site
                        )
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
                        Int64(cf_ctx.exec.next_opaque_fallback_id),
                        opaque_tid,
                    )
                )
            )
            return EvalResult.ok(PValue.symbolic_param_expr(opq_pid))

    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_subscript[
    H: ComptimeEvalDispatch
](
    sub_b: ExprId,
    sub_s: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var h1 = False
    var br = _eval_leaf_sub_pre_and_base[H](
        sub_b,
        sub_s,
        file_id,
        ast_idx,
        expr_id,
        cur,
        scope,
        eff_site,
        int_tid,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime,
        is_unevaluated,
        h1,
    )
    if h1:
        handled = True
        return br^
    var h2 = False
    var r2 = _eval_leaf_sub_mem_and_plist[H](
        sub_s,
        br.value,
        file_id,
        ast_idx,
        expr_id,
        cur,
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
        handled = True
        return r2^
    if case .type_val(bt) = br.value:
        var h3 = False
        var r3 = _eval_leaf_sub_type_val[H](
            bt,
            sub_s,
            file_id,
            ast_idx,
            expr_id,
            cur,
            scope,
            eff_site,
            int_tid,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
            h3,
        )
        if h3:
            handled = True
            return r3^
    elif case .generator_val(gd_raw, g_bound) = br.value:
        var h4 = False
        var r4 = _eval_leaf_sub_gen_val[H](
            gd_raw,
            g_bound,
            sub_s,
            file_id,
            ast_idx,
            expr_id,
            cur,
            scope,
            eff_site,
            int_tid,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime,
            is_unevaluated,
            h4,
        )
        if h4:
            handled = True
            return r4^
    return _eval_leaf_sub_rt_fallback[H](
        sub_b,
        sub_s,
        br.value,
        file_id,
        ast_idx,
        expr_id,
        cur,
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


@inline(.never)
def _eval_leaf_call_origin_decl[
    H: ComptimeEvalDispatch
](
    csym_orig: UInt32,
    args_span: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var csym_ov = csym_orig
    var cn_ok = StdSymbols.classify_sym(csym_ov, dm.arenas.interner)[0]
    if cn_ok == StdSymbolKind.imm_origin or cn_ok == StdSymbolKind.mut_origin:
        var av_ov = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
        if len(av_ov) == 1 and av_ov[0].value.is_valid():
            var arg0_orig_e = av_ov[0].value
            var is_std_ocast = True
            var ohits: List[DeclId]
            try:
                ohits = dm.lookup_in_scope_with_wildcards(
                    diag, scope, csym_ov, eff_site
                )
            except:
                ohits = dm.arenas.scopes.lookup_lexical(scope, csym_ov)
            if len(ohits) == 0:
                ohits = dm.lookup_prelude_symbol(diag, csym_ov)
            if len(ohits) > 0:
                var ohd = _unwrap_import_decl(dm, diag, ohits[0], eff_site)
                is_std_ocast = dm.is_std_package_decl(ohd)
            if is_std_ocast:
                var arg0_er = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    arg0_orig_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=is_unevaluated,
                )
                if (
                    arg0_er.kind == EvalOutcomeKind.folded
                    or arg0_er.kind == EvalOutcomeKind.symbolic
                ):
                    var arg_oid_opt = extract_origin_from_pvalue(
                        dm.arenas,
                        dm.pg,
                        dm.import_resolved_target,
                        arg0_er.value,
                    )
                    if not arg_oid_opt:
                        if case .symbolic_param_expr(a0_spe) = arg0_er.value:
                            var a0_om = OriginMutability.parametric(
                                ParamExprId.INVALID
                            )
                            if a0_spe.is_valid() and Int(a0_spe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                var a0_pt = TypeId.INVALID
                                match dm.arenas.param_exprs.nodes[
                                    Int(a0_spe.raw)
                                ]:
                                    case .param_decl_ref(
                                        _, pt_o
                                    ) | .param_index_ref(_, _, pt_o):
                                        a0_pt = pt_o
                                    case _:
                                        pass
                                if a0_pt.is_valid():
                                    if case .some(dom) = (
                                        _origin_mut_opt(
                                            dm.arenas,
                                            dm.pg,
                                            dm.import_resolved_target,
                                            a0_pt,
                                        )
                                    ):
                                        a0_om = dom
                            arg_oid_opt = (
                                extract_origin_from_param_expr_with_types(
                                    a0_spe,
                                    dm.arenas.param_exprs,
                                    dm.arenas.types,
                                    dm.arenas.origins,
                                    a0_om,
                                )
                            )
                    if case .some(arg_oid) = arg_oid_opt:
                        var tgt_om = (
                            OriginMutability.mut() if cn_ok
                            == StdSymbolKind.mut_origin else OriginMutability.imm()
                        )
                        var cast_oid = dm.arenas.origins.intern_mut_cast(
                            arg_oid, tgt_om
                        )
                        return EvalResult.ok(PValue.origin_val(cast_oid))
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_call_origin_sub_attr[
    H: ComptimeEvalDispatch
](
    orig_base_e: ExprId,
    orig_msym: UInt32,
    sargs_v: SliceSpan,
    args_span: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    if (
        orig_msym == StringInterner.SYM_UNSAFE_MUT_CAST
        and len(dm.files.asts[Int(ast_idx)].view_call_args(args_span)) == 0
    ):
        var mc_sargs_v = dm.files.asts[Int(ast_idx)].view_call_args(sargs_v)
        if len(mc_sargs_v) == 1 and mc_sargs_v[0].value.is_valid():
            var mc_mut_e = mc_sargs_v[0].value
            var ob_er = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                orig_base_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=is_unevaluated,
            )
            if (
                ob_er.kind == EvalOutcomeKind.folded
                or ob_er.kind == EvalOutcomeKind.symbolic
            ):
                var ob_oid_opt = extract_origin_from_pvalue(
                    dm.arenas,
                    dm.pg,
                    dm.import_resolved_target,
                    ob_er.value,
                )
                if not ob_oid_opt:
                    if case .symbolic_param_expr(ob_spe) = ob_er.value:
                        var ob_om = OriginMutability.parametric(
                            ParamExprId.INVALID
                        )
                        if ob_spe.is_valid() and Int(ob_spe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            var ob_pt = TypeId.INVALID
                            match dm.arenas.param_exprs.nodes[Int(ob_spe.raw)]:
                                case .param_decl_ref(
                                    _, pt_o2
                                ) | .param_index_ref(_, _, pt_o2):
                                    ob_pt = pt_o2
                                case _:
                                    pass
                            if ob_pt.is_valid():
                                if case .some(dom2) = (
                                    _origin_mut_opt(
                                        dm.arenas,
                                        dm.pg,
                                        dm.import_resolved_target,
                                        ob_pt,
                                    )
                                ):
                                    ob_om = dom2
                        ob_oid_opt = extract_origin_from_param_expr_with_types(
                            ob_spe,
                            dm.arenas.param_exprs,
                            dm.arenas.types,
                            dm.arenas.origins,
                            ob_om,
                        )
                if case .some(ob_oid) = ob_oid_opt:
                    var dm_er = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        mc_mut_e,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime=True,
                        is_unevaluated=is_unevaluated,
                    )
                    if dm_er.kind != EvalOutcomeKind.error_poisoned:
                        var mc_om: OriginMutability
                        var dm_v = dm_er.value
                        if case .symbolic_param_expr(dm_spe) = dm_v:
                            if dm_spe.is_valid() and Int(dm_spe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .value(
                                    dm_vin
                                ) = dm.arenas.param_exprs.nodes[
                                    Int(dm_spe.raw)
                                ]:
                                    dm_v = dm_vin
                        match dm_v:
                            case .bool_val(mb):
                                mc_om = (
                                    OriginMutability.mut() if mb else OriginMutability.imm()
                                )
                            case .int_val(mi, _):
                                mc_om = (
                                    OriginMutability.mut() if mi
                                    != 0 else OriginMutability.imm()
                                )
                            case _:
                                mc_om = OriginMutability.parametric(
                                    _pvalue_to_param_expr(
                                        dm.arenas.param_exprs,
                                        dm_v,
                                    )
                                )
                        var mc_oid = dm.arenas.origins.intern_mut_cast(
                            ob_oid, mc_om
                        )
                        return EvalResult.ok(PValue.origin_val(mc_oid))
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_call_origin_sub_decl[
    H: ComptimeEvalDispatch
](
    sbsym_ml: UInt32,
    sargs_v: SliceSpan,
    args_span: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var sbsym_v = sbsym_ml
    if (
        StdSymbols.classify_sym(sbsym_v, dm.arenas.interner)[0]
        == StdSymbolKind.origin
    ):
        var is_std_orig_ml = True
        var hits_ml: List[DeclId]
        try:
            hits_ml = dm.lookup_in_scope_with_wildcards(
                diag, scope, sbsym_v, eff_site
            )
        except:
            hits_ml = dm.arenas.scopes.lookup_lexical(scope, sbsym_v)
        if len(hits_ml) == 0:
            hits_ml = dm.lookup_prelude_symbol(diag, sbsym_v)
        if len(hits_ml) > 0:
            var hd_ml = _unwrap_import_decl(dm, diag, hits_ml[0], eff_site)
            is_std_orig_ml = dm.arenas.std_symbols.is_kind(
                hd_ml, StdSymbolKind.origin
            )
        if is_std_orig_ml:
            var sav_ml_v = dm.files.asts[Int(ast_idx)].view_call_args(sargs_v)
            var sav_ml = List[AstCallArg](capacity=len(sav_ml_v))
            for si_c in range(len(sav_ml_v)):
                sav_ml.append(sav_ml_v[si_c])
            for si_ml in range(len(sav_ml)):
                var kw_ml = sav_ml[si_ml].keyword_sym
                if kw_ml == StringInterner.SYM_MLIR_ORIGIN:
                    if case .some(mo_ml) = _extract_mlir_origin_attr(
                        dm.arenas,
                        dm.files,
                        Int(ast_idx),
                        sav_ml[si_ml].value,
                    ):
                        return EvalResult.ok(PValue.origin_val(mo_ml))
                    if case .some(dmo_ml) = _eval_dynamic_mlir_origin_attr[H](
                        file_id,
                        ast_idx,
                        sav_ml[si_ml].value,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        is_unevaluated,
                    ):
                        return EvalResult.ok(PValue.origin_val(dmo_ml))
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_call[
    H: ComptimeEvalDispatch
](
    callee: ExprId,
    args_span: SliceSpan,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var cu_ml = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
    if cu_ml.is_valid():
        var cu_k = dm.files.asts[Int(ast_idx)].get_expr(cu_ml).kind
        if case .decl_ref(csym_orig, _) = cu_k:
            var h1 = False
            var r1 = _eval_leaf_call_origin_decl[H](
                csym_orig,
                args_span,
                file_id,
                ast_idx,
                expr_id,
                cur,
                scope,
                eff_site,
                int_tid,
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
        if case .subscript(sb_ml, sargs_ml) = cu_k:
            var sbu_ml = dm.files.asts[Int(ast_idx)].unwrap_parens(sb_ml)
            if sbu_ml.is_valid():
                var sbu_k = dm.files.asts[Int(ast_idx)].get_expr(sbu_ml).kind
                if case .attr_ref(orig_base_e, orig_msym, _) = sbu_k:
                    var h2 = False
                    var r2 = _eval_leaf_call_origin_sub_attr[H](
                        orig_base_e,
                        orig_msym,
                        sargs_ml,
                        args_span,
                        file_id,
                        ast_idx,
                        expr_id,
                        cur,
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
                if case .decl_ref(sbsym_ml, _) = sbu_k:
                    var h3 = False
                    var r3 = _eval_leaf_call_origin_sub_decl[H](
                        sbsym_ml,
                        sargs_ml,
                        args_span,
                        file_id,
                        ast_idx,
                        expr_id,
                        cur,
                        scope,
                        eff_site,
                        int_tid,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime,
                        is_unevaluated,
                        h3,
                    )
                    if h3:
                        return r3^
    return _eval_comptime_leaf_call[H](
        file_id,
        ast_idx,
        expr_id,
        cur,
        callee,
        args_span,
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


@inline(.never)
def _eval_leaf_expr_primary[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    match node.kind:
        case .dict_lit(_) | .set_init_lit(_) | .list_comp(_, _) | .set_comp(
            _, _
        ) | .dict_comp(_, _, _):
            return _eval_leaf_dict_set_comp[H](
                file_id,
                ast_idx,
                expr_id,
                cur,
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
        case .decl_ref(sym, _):
            return _eval_leaf_decl_ref[H](
                sym,
                file_id,
                ast_idx,
                expr_id,
                cur,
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
            return _eval_leaf_scalar_and_seq_lit[H](
                file_id,
                ast_idx,
                expr_id,
                cur,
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


@inline(.never)
def _eval_leaf_expr_ops[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    match node.kind:
        case .unary_op(uop, inner):
            return _eval_leaf_unary_op[H](
                uop,
                inner,
                file_id,
                ast_idx,
                expr_id,
                cur,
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
        case .binary_op(bop, lhs, rhs):
            return _eval_leaf_binary_op[H](
                bop,
                lhs,
                rhs,
                file_id,
                ast_idx,
                expr_id,
                cur,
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
        case .if_else(then_e, cond_e, else_e):
            return _eval_leaf_if_else[H](
                then_e,
                cond_e,
                else_e,
                file_id,
                ast_idx,
                expr_id,
                cur,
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
        case .magic_call(mk, args_span):
            return _eval_leaf_magic_call[H](
                mk,
                args_span,
                file_id,
                ast_idx,
                expr_id,
                cur,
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


@inline(.never)
def _eval_leaf_expr_access_or_call[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    match node.kind:
        case .subscript(sub_b, sub_s):
            return _eval_leaf_subscript[H](
                sub_b,
                sub_s,
                file_id,
                ast_idx,
                expr_id,
                cur,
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
        case .attr_ref(base_e, msym, _):
            handled = True
            return _eval_comptime_leaf_attr_ref[H](
                file_id,
                ast_idx,
                expr_id,
                cur,
                base_e,
                msym,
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
        case .call(callee, args_span):
            handled = True
            return _eval_leaf_call[H](
                callee,
                args_span,
                file_id,
                ast_idx,
                expr_id,
                cur,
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
        case _:
            handled = False
            return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_leaf_expr_compound[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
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
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    match node.kind:
        case .subscript(_, _) | .attr_ref(_, _, _) | .call(_, _):
            return _eval_leaf_expr_access_or_call[H](
                file_id,
                ast_idx,
                expr_id,
                cur,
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
            return _eval_leaf_expr_ops[H](
                file_id,
                ast_idx,
                expr_id,
                cur,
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


def _eval_comptime_ast_expr_leaf[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    cur: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool = False,
    is_unevaluated: Bool = False,
) -> EvalResult:
    """Evaluates single-step / leaf AST expressions (and calls/comprehensions) at compile time.
    """
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    var eff_site = node.span
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())

    var handled = False
    var res: EvalResult
    match node.kind:
        case .unary_op(_, _) | .binary_op(_, _, _) | .if_else(
            _, _, _
        ) | .magic_call(_, _) | .subscript(_, _) | .attr_ref(_, _, _) | .call(
            _, _
        ):
            res = _eval_leaf_expr_compound[H](
                file_id,
                ast_idx,
                expr_id,
                cur,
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
            res = _eval_leaf_expr_primary[H](
                file_id,
                ast_idx,
                expr_id,
                cur,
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
