"""Phase 4 AST expression type resolution, attr callee resolution, runtime-var predicates."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import (
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    ScopeKind,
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
    StmtId,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import PValue
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import (
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import (
    AstMagicKind,
    AstUnaryOp,
    FileAstArena,
)
from .assumptions import (
    EvalContext,
    EvalOutcomeKind,
)
from .stage1_fold import (
    IndexParameterReplacer,
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)
from .comptime_core import (
    ComptimeCFContext,
    ComptimeEvalDispatch,
    _eval_diag_id,
    _infer_pvalue_type_id,
    _is_assign_or_aug_op,
    _lookup_std_decl_by_name,
    _pvalue_spec_key,
    _unwrap_import_decl,
    _unwrap_ref_and_canon,
    lookup_module_member_in_comptime,
)
from .comptime_params_where import (
    _discharge_fn_where_constraints,
    _discharge_fn_where_constraints_checked,
    _resolve_fn_param_slots,
    _resolve_struct_type_params,
    _substitute_field_type,
)


def _resolve_std_decl_type_id[
    H: ComptimeEvalDispatch
](
    name: String,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[TypeId]:
    if case .some(d) = _lookup_std_decl_by_name(name, scope, dm, diag, span):
        var e = dm.arenas.decls.get_entry(d).copy()
        if e.kind == DeclKind.alias_decl:
            var ar = H.eval_alias_decl_value(d, dm, diag, ctx, cf_ctx, span)
            if ar.kind != EvalOutcomeKind.error_poisoned:
                if case .type_val(tv) = ar.value:
                    return tv
                if case .singleton_val(tv) = ar.value:
                    return tv
        elif (
            e.kind == DeclKind.struct_decl
            or e.kind == DeclKind.enum_decl
            or e.kind == DeclKind.union_decl
        ):
            return dm.arenas.types.intern(
                TypeKind.struct_type(d, SliceSpan.EMPTY)
            )
    return None


def _materialize_literal_type_for_container[
    H: ComptimeEvalDispatch
](
    pv: PValue,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> TypeId:
    match pv:
        case .int_val(_, t):
            var ct = dm.arenas.types.resolve_canonical(t)
            if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(ct).kind:
                    case .mlir_index_type() | .pop_int_literal_type():
                        if case .some(itid) = _resolve_std_decl_type_id[H](
                            "Int", scope, dm, diag, ctx, cf_ctx, span
                        ):
                            return itid
                    case _:
                        return t
            return t
        case .float_val(_, t):
            var ct = dm.arenas.types.resolve_canonical(t)
            if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
                if case .pop_float_literal_type() = dm.arenas.types.get(
                    ct
                ).kind:
                    if case .some(ftid) = _resolve_std_decl_type_id[H](
                        "Float64", scope, dm, diag, ctx, cf_ctx, span
                    ):
                        return ftid
            return t
        case .bool_val(_):
            if case .some(btid) = _resolve_std_decl_type_id[H](
                "Bool", scope, dm, diag, ctx, cf_ctx, span
            ):
                return btid
        case .string_val(_):
            if case .some(stid) = _resolve_std_decl_type_id[H](
                "String", scope, dm, diag, ctx, cf_ctx, span
            ):
                return stid
        case _:
            pass
    return _infer_pvalue_type_id(pv, dm, cf_ctx)


def _is_active_decl_in_cf(
    d: DeclId,
    scope_kind: ScopeKind,
    dm: DeclMaterializer,
    cf_ctx: ComptimeCFContext,
) -> Bool:
    if scope_kind != ScopeKind.fn_scope and scope_kind != ScopeKind.block_scope:
        return True
    if not dm.arenas.decls.is_valid_id(d):
        return True
    var e = dm.arenas.decls.get_entry(d).copy()
    if e.kind == DeclKind.var_decl:
        if d in cf_ctx.exec.encountered_var_decls:
            return True
        if e.name_sym in cf_ctx.exec.runtime_arg_syms:
            return True
        return False
    if e.kind == DeclKind.alias_decl:
        return (
            d in cf_ctx.exec.encountered_alias_decls
            or d in cf_ctx.recursion.active_ct_decls
        )
    return True


def _lookup_lexical_cf(
    dm: DeclMaterializer,
    cf_ctx: ComptimeCFContext,
    scope: ScopeId,
    name_sym: UInt32,
) -> List[DeclId]:
    var cur = scope
    var steps = 0
    var max_steps = Int(dm.arenas.scopes.count()) + 1
    var has_excl = dm.arenas.scopes.has_excluded_ancestor_decls()
    var skip_decls = Set[DeclId]()
    var deferred_type_aliases = List[DeclId]()
    while cur.is_valid() and steps < max_steps:
        if has_excl:
            dm.arenas.scopes.collect_excluded_decls(cur, skip_decls)
        var hits = dm.arenas.scopes.lookup_local(cur, name_sym)
        var is_type_sc = dm.arenas.scopes.is_nominal_type_scope(cur)
        if len(hits) > 0:
            var sk = dm.arenas.scopes.kind_of(cur)
            var filtered = List[DeclId]()
            for i in range(len(hits)):
                var h = hits[i]
                if has_excl and h in skip_decls:
                    continue
                if not _is_active_decl_in_cf(h, sk, dm, cf_ctx):
                    continue
                if is_type_sc and dm.arenas.decls.is_valid_id(h):
                    var hk = dm.arenas.decls.get_entry(h).kind
                    if (
                        hk == DeclKind.fn_decl
                        or hk == DeclKind.field_decl
                        or hk == DeclKind.enum_case_decl
                    ):
                        continue
                    if hk == DeclKind.alias_decl:
                        if (
                            h not in cf_ctx.recursion.active_ct_decls
                            and not dm.active_decls.contains(h)
                        ):
                            if len(deferred_type_aliases) == 0:
                                deferred_type_aliases.append(h)
                        continue
                filtered.append(h)
            if len(filtered) > 0:
                return filtered^
        cur = dm.arenas.scopes.parent_of(cur)
        steps += 1
    if len(deferred_type_aliases) > 0:
        if dm._prelude_scope.is_valid():
            var prelude_hits = dm.arenas.scopes.lookup_local(
                dm._prelude_scope, name_sym
            )
            if len(prelude_hits) > 0:
                return prelude_hits^
        return deferred_type_aliases^
    return List[DeclId]()


def _lookup_with_wildcards_cf(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cf_ctx: ComptimeCFContext,
    scope: ScopeId,
    name_sym: UInt32,
    use_site: FileSpan = FileSpan.INVALID,
) raises -> List[DeclId]:
    var cur = scope
    var steps = 0
    var max_steps = Int(dm.arenas.scopes.count()) + 1
    var has_excl = dm.arenas.scopes.has_excluded_ancestor_decls()
    var skip_decls = Set[DeclId]()
    var deferred_type_aliases = List[DeclId]()
    while cur.is_valid() and steps < max_steps:
        if has_excl:
            dm.arenas.scopes.collect_excluded_decls(cur, skip_decls)
        dm._expand_scope_wildcards(diag, cur, use_site)
        var hits = dm.arenas.scopes.lookup_local(cur, name_sym)
        var is_type_sc = dm.arenas.scopes.is_nominal_type_scope(cur)
        if len(hits) > 0:
            var sk = dm.arenas.scopes.kind_of(cur)
            var filtered = List[DeclId]()
            for i in range(len(hits)):
                var h = hits[i]
                if has_excl and h in skip_decls:
                    continue
                if not _is_active_decl_in_cf(h, sk, dm, cf_ctx):
                    continue
                if is_type_sc and dm.arenas.decls.is_valid_id(h):
                    var hk = dm.arenas.decls.get_entry(h).kind
                    if (
                        hk == DeclKind.fn_decl
                        or hk == DeclKind.field_decl
                        or hk == DeclKind.enum_case_decl
                    ):
                        continue
                    if hk == DeclKind.alias_decl:
                        if (
                            h not in cf_ctx.recursion.active_ct_decls
                            and not dm.active_decls.contains(h)
                        ):
                            if len(deferred_type_aliases) == 0:
                                deferred_type_aliases.append(h)
                        continue
                filtered.append(h)
            if len(filtered) > 0:
                return filtered^
        cur = dm.arenas.scopes.parent_of(cur)
        steps += 1
    if len(deferred_type_aliases) > 0:
        var prelude_hits = dm.lookup_prelude_symbol(diag, name_sym)
        if len(prelude_hits) > 0:
            return prelude_hits^
        return deferred_type_aliases^
    return List[DeclId]()


def _mark_stmt_var_decls_encountered(
    dm: DeclMaterializer,
    mut cf_ctx: ComptimeCFContext,
    scope: ScopeId,
    syms: List[UInt32],
    file_id: FileId,
    stmt_id: StmtId,
):
    if not scope.is_valid():
        return
    for i in range(len(syms)):
        var sym = syms[i]
        if sym == 0 or sym == StringInterner.SYM_WILDCARD:
            continue
        var lhits = dm.arenas.scopes.lookup_local(scope, sym)
        for hi in range(len(lhits)):
            var ld = lhits[hi]
            if (
                dm.arenas.decls.is_valid_id(ld)
                and dm.arenas.decls.get_entry(ld).kind == DeclKind.var_decl
            ):
                if case .some(aref) = dm.decl_ast_ref.find(ld):
                    if aref[0] == file_id and aref[1] == stmt_id:
                        cf_ctx.exec.encountered_var_decls.add(ld)


def _mark_stmt_alias_decls_encountered(
    dm: DeclMaterializer,
    mut cf_ctx: ComptimeCFContext,
    scope: ScopeId,
    syms: List[UInt32],
    file_id: FileId,
    stmt_id: StmtId,
):
    if not scope.is_valid():
        return
    for i in range(len(syms)):
        var sym = syms[i]
        if sym == 0 or sym == StringInterner.SYM_WILDCARD:
            continue
        var lhits = dm.arenas.scopes.lookup_local(scope, sym)
        for hi in range(len(lhits)):
            var ld = lhits[hi]
            if (
                dm.arenas.decls.is_valid_id(ld)
                and dm.arenas.decls.get_entry(ld).kind == DeclKind.alias_decl
            ):
                if case .some(aref) = dm.decl_ast_ref.find(ld):
                    if aref[0] == file_id and aref[1] == stmt_id:
                        cf_ctx.exec.encountered_alias_decls.add(ld)


def _extract_raw_fn_ret_type(
    cand_fd: DeclId,
    fn_sub_vals: List[PValue],
    struct_sub_vals: List[PValue],
    struct_all_concrete: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    eff_site: FileSpan,
) -> TypeId:
    var fd = _unwrap_import_decl(dm, diag, cand_fd, eff_site)
    if (
        not dm.arenas.decls.is_valid_id(fd)
        or dm.arenas.decls.get_entry(fd).kind != DeclKind.fn_decl
    ):
        return TypeId.INVALID
    if not dm.arenas.decls.has_signature(fd):
        try:
            _ = dm.resolve_decl_signature(diag, fd, eff_site)
        except:
            return TypeId.INVALID
    if not dm.arenas.decls.has_signature(fd):
        return TypeId.INVALID
    var ftid = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(fd).type_id
    )
    if not ftid.is_valid() or Int(ftid.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    var ret_tid = TypeId.INVALID
    if case .fn_type(_, _, rtid, _) = dm.arenas.types.get(ftid).kind:
        ret_tid = rtid
    elif case .generator_type(_, btid, _) = dm.arenas.types.get(ftid).kind:
        var bct = dm.arenas.types.resolve_canonical(btid)
        if bct.is_valid() and Int(bct.raw) < Int(dm.arenas.types.count()):
            if case .fn_type(_, _, rtid, _) = dm.arenas.types.get(bct).kind:
                ret_tid = rtid
    if not ret_tid.is_valid():
        return TypeId.INVALID
    if (
        ret_tid == dm.arenas.types.none_type()
        and fd not in dm.finalized_sig_decls
        and dm.arenas.decls.get_entry(fd).source_kind
        == DeclOriginSource.mojo_source
    ):
        if case .some(fd_aref) = dm.decl_ast_ref.find(fd):
            if dm.files.has_file(fd_aref[0]):
                var fd_ai = dm.files.entries[Int(fd_aref[0].raw)].ast_idx
                if fd_ai != 0xFFFF_FFFF and Int(fd_ai) < len(dm.files.asts):
                    if case .def_decl(fd_ddi) = (
                        dm.files.asts[Int(fd_ai)].get_stmt(fd_aref[1]).kind
                    ):
                        var fd_rt_e = (
                            dm.files.asts[Int(fd_ai)]
                            .get_def_decl(fd_ddi)
                            .sig.return_type
                        )
                        if fd_rt_e.is_valid():
                            var fd_rt_u = dm.files.asts[
                                Int(fd_ai)
                            ].unwrap_parens(fd_rt_e)
                            var is_none_rt = False
                            if fd_rt_u.is_valid():
                                match (
                                    dm.files.asts[Int(fd_ai)]
                                    .get_expr(fd_rt_u)
                                    .kind
                                ):
                                    case .none_lit():
                                        is_none_rt = True
                                    case .decl_ref(nsym_r, _):
                                        if (
                                            dm.arenas.interner.resolve_ref(
                                                nsym_r
                                            )
                                            == "None"
                                        ):
                                            is_none_rt = True
                                    case _:
                                        pass
                            if not is_none_rt:
                                return TypeId.INVALID
    if len(fn_sub_vals) > 0:
        var fn_slot_exprs = List[ParamExprId](capacity=len(fn_sub_vals))
        for fi in range(len(fn_sub_vals)):
            fn_slot_exprs.append(
                _pvalue_to_param_expr(dm.arenas.param_exprs, fn_sub_vals[fi])
            )
        var fn_repl = IndexParameterReplacer.full(ImmSpan(fn_slot_exprs))
        ret_tid = fn_repl.replace_type(
            ret_tid,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.constraints,
            diag,
            eff_site,
        )
    if struct_all_concrete and len(struct_sub_vals) > 0:
        var struct_slot_exprs = List[ParamExprId](capacity=len(struct_sub_vals))
        for si in range(len(struct_sub_vals)):
            struct_slot_exprs.append(
                _pvalue_to_param_expr(
                    dm.arenas.param_exprs, struct_sub_vals[si]
                )
            )
        var st_repl = IndexParameterReplacer.full(ImmSpan(struct_slot_exprs))
        ret_tid = st_repl.replace_type(
            ret_tid,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.constraints,
            diag,
            eff_site,
        )
    return dm.arenas.types.resolve_canonical(ret_tid)


def _extract_fn_ret_type_for_type_of(
    cand_fd: DeclId,
    fn_sub_vals: List[PValue],
    struct_sub_vals: List[PValue],
    struct_all_concrete: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    eff_site: FileSpan,
) -> TypeId:
    var ret_tid = _extract_raw_fn_ret_type(
        cand_fd,
        fn_sub_vals,
        struct_sub_vals,
        struct_all_concrete,
        dm,
        diag,
        ctx,
        eff_site,
    )
    if not ret_tid.is_valid():
        return TypeId.INVALID
    return _unwrap_ref_and_canon(ret_tid, dm)


def _resolve_type_of_expr[
    H: ComptimeEvalDispatch
](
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
    var saved_steps_t = ctx.budget.steps_used
    var dtok = ctx.begin_speculative_diags()
    var res = _resolve_type_of_expr_impl[H](
        file_id, ast_idx, tgt, scope, dm, diag, ctx, cf_ctx, eff_site
    )
    ctx.discard_speculative_diags(dtok, diag)
    ctx.end_speculative_diags(dtok, diag, commit=False)
    ctx.budget.steps_used = saved_steps_t
    return res


def _type_contains_uninst_fn_param_index(
    tid: TypeId, dm: DeclMaterializer
) -> Bool:
    """Returns True if `tid` contains any uninstantiated `param_index_type` or
    `param_index_ref` (which occurs when `_extract_fn_ret_type_for_type_of`
    evaluates a generic return type without concrete fn parameter bindings)."""
    if not tid.is_valid():
        return False
    var t_stack: List[TypeId] = [tid]
    var p_stack = List[ParamExprId]()
    var seen_t = Set[TypeId]()
    var seen_p = Set[ParamExprId]()
    var steps = 0
    while (len(t_stack) > 0 or len(p_stack) > 0) and steps < 128:
        steps += 1
        if len(t_stack) > 0:
            var cur = dm.arenas.types.resolve_canonical(t_stack.pop())
            if (
                not cur.is_valid()
                or Int(cur.raw) >= Int(dm.arenas.types.count())
                or cur in seen_t
            ):
                continue
            seen_t.add(cur)
            match dm.arenas.types.get(cur).kind:
                case .param_index_type(_, _):
                    return True
                case .struct_type(_, pspan) | .fn_literal(_, pspan):
                    var pv = dm.arenas.types.param_slice_view(pspan)
                    for i in range(len(pv)):
                        p_stack.append(pv[i])
                case .ref_type(in_t, _, _) | .pointer_type(
                    in_t, _, _
                ) | .meta_type(in_t) | .param_list_type(in_t) | .some_trait(
                    in_t
                ):
                    t_stack.append(in_t)
                case .simd_type(dt_e, sz_e):
                    p_stack.append(dt_e)
                    p_stack.append(sz_e)
                case .pop_array_type(sz_e, elt_t):
                    p_stack.append(sz_e)
                    t_stack.append(elt_t)
                case .tuple_type(tspan):
                    var tv = dm.arenas.types.type_slice_view(tspan)
                    for i in range(len(tv)):
                        t_stack.append(tv[i])
                case .type_projection(b_t, _, idx_e):
                    if b_t.is_valid():
                        t_stack.append(b_t)
                    if idx_e.is_valid():
                        p_stack.append(idx_e)
                case _:
                    pass
        else:
            var pe = p_stack.pop()
            if (
                not pe.is_valid()
                or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
                or pe in seen_p
            ):
                continue
            seen_p.add(pe)
            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                case .param_index_ref(_, _, _):
                    return True
                case .value(.type_val(it)) | .value(
                    .singleton_val(it)
                ) | .type_param(it, _):
                    t_stack.append(it)
                case .value(.symbolic_param_expr(se)) | .upcast(
                    se, _
                ) | .downcast(se, _) | .unpacked(se) | .quote_node(se):
                    p_stack.append(se)
                case .param_list_get(a, b, _):
                    p_stack.append(a)
                    p_stack.append(b)
                case .param_op(_, aspan, _):
                    var av = dm.arenas.param_exprs.args_view(aspan)
                    for i in range(len(av)):
                        p_stack.append(av[i])
                case _:
                    pass
    return False


def _resolve_type_of_expr_impl[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    tgt: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
    depth: Int = 0,
) -> Optional[TypeId]:
    if depth > 16:
        return None
    var tcur = dm.files.asts[Int(ast_idx)].unwrap_parens(tgt)
    if not tcur.is_valid():
        return None
    var tkind = dm.files.asts[Int(ast_idx)].get_expr(tcur).kind
    if case .decl_ref(sym, _) = tkind:
        var sym_u: UInt32 = sym
        if case .some(lv) = ctx.lookup_local(sym_u):
            var ltid = _infer_pvalue_type_id(lv, dm, cf_ctx)
            if ltid.is_valid() and ltid != dm.arenas.types.type_type():
                return _unwrap_ref_and_canon(ltid, dm)
        if (
            sym_u in cf_ctx.exec.runtime_arg_syms
            and sym_u not in cf_ctx.exec.variadic_pack_syms
        ):
            if case .some(rt_tid) = cf_ctx.exec.runtime_arg_types.find(sym_u):
                return _unwrap_ref_and_canon(rt_tid, dm)
        var hits: List[DeclId]
        try:
            hits = _lookup_with_wildcards_cf(
                dm, diag, cf_ctx, scope, sym_u, eff_site
            )
        except:
            hits = List[DeclId]()
        if len(hits) > 0:
            var d = _unwrap_import_decl(dm, diag, hits[0], eff_site)
            if dm.arenas.decls.is_valid_id(d):
                if dm.arenas.decls.get_entry(d).kind == DeclKind.alias_decl:
                    var ar = H.eval_alias_decl_value(
                        d, dm, diag, ctx, cf_ctx, eff_site
                    )
                    if ar.kind != EvalOutcomeKind.error_poisoned:
                        var atid = _infer_pvalue_type_id(ar.value, dm, cf_ctx)
                        if (
                            atid.is_valid()
                            and atid != dm.arenas.types.type_type()
                        ):
                            return _unwrap_ref_and_canon(atid, dm)
                if not dm.arenas.decls.has_signature(d):
                    try:
                        _ = dm.resolve_decl_signature(diag, d, eff_site)
                    except:
                        pass
                if dm.arenas.decls.has_signature(d):
                    var dt = dm.arenas.decls.get_signature(d).type_id
                    if dt.is_valid():
                        return _unwrap_ref_and_canon(dt, dm)
    elif case .call(callee, args_span) = tkind:
        var cview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
        var n_cargs = len(cview)
        var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
        if cu.is_valid():
            var ckind = dm.files.asts[Int(ast_idx)].get_expr(cu).kind
            if case .attr_ref(rec_e, msym, _) = ckind:
                var resolved = _resolve_attr_callee[H](
                    file_id,
                    ast_idx,
                    rec_e,
                    msym,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    eff_site,
                )
                if resolved.matched and not resolved.err_diag:
                    var cand_opt = _select_fn_candidate(
                        resolved.fn_hits,
                        0,
                        List[UInt32](),
                        n_cargs,
                        dm,
                        diag,
                        eff_site,
                        receiver_is_instance=resolved.receiver_is_instance,
                    )
                    if case .some(cand_fd) = cand_opt:
                        var rt = _extract_fn_ret_type_for_type_of(
                            cand_fd,
                            List[PValue](),
                            resolved.struct_sub_vals,
                            resolved.struct_all_concrete,
                            dm,
                            diag,
                            ctx,
                            eff_site,
                        )
                        if rt.is_valid():
                            return rt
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
                if cr.kind != EvalOutcomeKind.error_poisoned:
                    var tv_opt: Optional[TypeId] = None
                    if case .type_val(tv) = cr.value:
                        tv_opt = tv
                    elif case .singleton_val(tv) = cr.value:
                        tv_opt = tv
                    if tv_opt:
                        var ctv = _unwrap_ref_and_canon(tv_opt.value(), dm)
                        if ctv.is_valid() and Int(ctv.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(bsd_raw, bpspan) = (
                                dm.arenas.types.get(ctv).kind
                            ):
                                if bpspan.is_empty():
                                    var bsd = _unwrap_import_decl(
                                        dm, diag, bsd_raw, eff_site
                                    )
                                    if dm.arenas.decls.is_valid_id(bsd):
                                        if not dm.arenas.decls.has_signature(
                                            bsd
                                        ):
                                            try:
                                                _ = dm.resolve_decl_signature(
                                                    diag, bsd, eff_site
                                                )
                                            except:
                                                pass
                                        if dm.arenas.decls.has_signature(bsd):
                                            var np = len(
                                                dm.arenas.decls.decl_ids_view(
                                                    dm.arenas.decls.get_signature(
                                                        bsd
                                                    ).param_decls
                                                )
                                            )
                                            if np > 0:
                                                var sp_res = (
                                                    _resolve_struct_type_params[
                                                        H
                                                    ](
                                                        bsd,
                                                        SliceSpan.EMPTY,
                                                        dm,
                                                        diag,
                                                        ctx,
                                                        cf_ctx,
                                                        eff_site,
                                                    )
                                                )
                                                if (
                                                    sp_res.all_filled
                                                    and len(sp_res.slot_exprs)
                                                    > 0
                                                ):
                                                    return dm.arenas.types.intern(
                                                        TypeKind.struct_type(
                                                            bsd,
                                                            dm.arenas.types.intern_param_slice(
                                                                ImmSpan(
                                                                    sp_res.slot_exprs
                                                                )
                                                            ),
                                                        )
                                                    )
                            return ctv
            elif case .subscript(sub_base, sub_span) = ckind:
                var sview = dm.files.asts[Int(ast_idx)].view_call_args(sub_span)
                var sub_arg_exprs = List[ExprId](capacity=len(sview))
                var sub_kws = List[UInt32](capacity=len(sview))
                for si in range(len(sview)):
                    sub_arg_exprs.append(sview[si].value)
                    sub_kws.append(sview[si].keyword_sym)
                var sub_vals = List[PValue](capacity=len(sub_arg_exprs))
                for si in range(len(sub_arg_exprs)):
                    var sr = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        sub_arg_exprs[si],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime=False,
                        is_unevaluated=True,
                    )
                    sub_vals.append(sr.value)
                var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sub_base)
                if sbu.is_valid():
                    var sb_kind = dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
                    if case .attr_ref(rec_e, msym, _) = sb_kind:
                        var resolved = _resolve_attr_callee[H](
                            file_id,
                            ast_idx,
                            rec_e,
                            msym,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                        )
                        if resolved.matched and not resolved.err_diag:
                            var sub_kw_vals = List[Tuple[UInt32, PValue]](
                                capacity=len(sub_vals)
                            )
                            for svi in range(len(sub_vals)):
                                var kw_s = sub_kws[svi] if svi < len(
                                    sub_kws
                                ) else UInt32(0)
                                sub_kw_vals.append((kw_s, sub_vals[svi]))
                            var cand_list = _select_fn_candidates(
                                resolved.fn_hits,
                                len(sub_arg_exprs),
                                sub_kws,
                                n_cargs,
                                dm,
                                diag,
                                eff_site,
                                receiver_is_instance=resolved.receiver_is_instance,
                            )
                            var cand_opt = _disambiguate_comptime_fn_candidates[
                                H
                            ](
                                cand_list,
                                sub_kw_vals,
                                n_cargs,
                                List[UInt32](),
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                eff_site,
                                receiver_is_instance=resolved.receiver_is_instance,
                                enclosing_struct_decls=resolved.struct_pdecls,
                                enclosing_struct_vals=resolved.struct_sub_vals,
                                enclosing_struct_concrete=resolved.struct_all_concrete,
                            )[
                                0
                            ]
                            if case .some(cand_fd) = cand_opt:
                                var rt = _extract_fn_ret_type_for_type_of(
                                    cand_fd,
                                    sub_vals,
                                    resolved.struct_sub_vals,
                                    resolved.struct_all_concrete,
                                    dm,
                                    diag,
                                    ctx,
                                    eff_site,
                                )
                                if rt.is_valid():
                                    return rt
                    elif case .decl_ref(fsym, _) = sb_kind:
                        var fhits: List[DeclId]
                        try:
                            fhits = _lookup_with_wildcards_cf(
                                dm, diag, cf_ctx, scope, fsym, eff_site
                            )
                        except:
                            fhits = List[DeclId]()
                        var fn_cands = List[DeclId]()
                        for hi in range(len(fhits)):
                            var hd = _unwrap_import_decl(
                                dm, diag, fhits[hi], eff_site
                            )
                            if dm.arenas.decls.is_valid_id(hd):
                                var hk = dm.arenas.decls.get_entry(hd).kind
                                if (
                                    hk == DeclKind.struct_decl
                                    or hk == DeclKind.enum_decl
                                    or hk == DeclKind.union_decl
                                ):
                                    var cr = H.eval_comptime_ast_expr(
                                        file_id,
                                        ast_idx,
                                        callee,
                                        scope,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                        require_comptime=False,
                                        is_unevaluated=True,
                                    )
                                    if (
                                        cr.kind
                                        != EvalOutcomeKind.error_poisoned
                                    ):
                                        if case .type_val(tv) = cr.value:
                                            return _unwrap_ref_and_canon(tv, dm)
                                        elif case .singleton_val(sv) = cr.value:
                                            return _unwrap_ref_and_canon(sv, dm)
                                elif hk == DeclKind.fn_decl:
                                    fn_cands.append(fhits[hi])
                        var sub_kw_vals2 = List[Tuple[UInt32, PValue]](
                            capacity=len(sub_vals)
                        )
                        for svi in range(len(sub_vals)):
                            var kw_s = sub_kws[svi] if svi < len(
                                sub_kws
                            ) else UInt32(0)
                            sub_kw_vals2.append((kw_s, sub_vals[svi]))
                        var cand_list2 = _select_fn_candidates(
                            fn_cands,
                            len(sub_arg_exprs),
                            sub_kws,
                            n_cargs,
                            dm,
                            diag,
                            eff_site,
                            receiver_is_instance=False,
                        )
                        var cand_opt = _disambiguate_comptime_fn_candidates[H](
                            cand_list2,
                            sub_kw_vals2,
                            n_cargs,
                            List[UInt32](),
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            eff_site,
                            receiver_is_instance=False,
                        )[0]
                        if case .some(cand_fd) = cand_opt:
                            var rt = _extract_fn_ret_type_for_type_of(
                                cand_fd,
                                sub_vals,
                                List[PValue](),
                                True,
                                dm,
                                diag,
                                ctx,
                                eff_site,
                            )
                            if rt.is_valid():
                                return rt
            elif case .decl_ref(fsym, _) = ckind:
                var fhits: List[DeclId]
                try:
                    fhits = _lookup_with_wildcards_cf(
                        dm, diag, cf_ctx, scope, fsym, eff_site
                    )
                except:
                    fhits = List[DeclId]()
                var fn_cands = List[DeclId]()
                for hi in range(len(fhits)):
                    var hd = _unwrap_import_decl(dm, diag, fhits[hi], eff_site)
                    if dm.arenas.decls.is_valid_id(hd):
                        var hk = dm.arenas.decls.get_entry(hd).kind
                        if (
                            hk == DeclKind.struct_decl
                            or hk == DeclKind.enum_decl
                            or hk == DeclKind.union_decl
                        ):
                            if not dm.arenas.decls.has_signature(hd):
                                try:
                                    _ = dm.resolve_decl_signature(
                                        diag, hd, eff_site
                                    )
                                except:
                                    pass
                            if dm.arenas.decls.has_signature(hd):
                                var np = len(
                                    dm.arenas.decls.decl_ids_view(
                                        dm.arenas.decls.get_signature(
                                            hd
                                        ).param_decls
                                    )
                                )
                                if np > 0:
                                    var sp_res = _resolve_struct_type_params[H](
                                        hd,
                                        SliceSpan.EMPTY,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                        eff_site,
                                    )
                                    if (
                                        sp_res.all_filled
                                        and len(sp_res.slot_exprs) > 0
                                    ):
                                        return dm.arenas.types.intern(
                                            TypeKind.struct_type(
                                                hd,
                                                dm.arenas.types.intern_param_slice(
                                                    ImmSpan(sp_res.slot_exprs)
                                                ),
                                            )
                                        )
                            return dm.arenas.types.intern(
                                TypeKind.struct_type(hd, SliceSpan.EMPTY)
                            )
                        elif hk == DeclKind.alias_decl:
                            var ar = H.eval_alias_decl_value(
                                hd, dm, diag, ctx, cf_ctx, eff_site
                            )
                            if ar.kind != EvalOutcomeKind.error_poisoned:
                                var tv_opt: Optional[TypeId] = None
                                if case .type_val(tv) = ar.value:
                                    tv_opt = tv
                                elif case .singleton_val(tv) = ar.value:
                                    tv_opt = tv
                                if tv_opt:
                                    var ctv = _unwrap_ref_and_canon(
                                        tv_opt.value(), dm
                                    )
                                    if ctv.is_valid() and Int(ctv.raw) < Int(
                                        dm.arenas.types.count()
                                    ):
                                        if case .struct_type(
                                            bsd_raw, bpspan
                                        ) = dm.arenas.types.get(ctv).kind:
                                            if bpspan.is_empty():
                                                var bsd = _unwrap_import_decl(
                                                    dm, diag, bsd_raw, eff_site
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    bsd
                                                ) and dm.arenas.decls.has_signature(
                                                    bsd
                                                ):
                                                    var np = len(
                                                        dm.arenas.decls.decl_ids_view(
                                                            dm.arenas.decls.get_signature(
                                                                bsd
                                                            ).param_decls
                                                        )
                                                    )
                                                    if np > 0:
                                                        var sp_res = _resolve_struct_type_params[
                                                            H
                                                        ](
                                                            bsd,
                                                            SliceSpan.EMPTY,
                                                            dm,
                                                            diag,
                                                            ctx,
                                                            cf_ctx,
                                                            eff_site,
                                                        )
                                                        if (
                                                            sp_res.all_filled
                                                            and len(
                                                                sp_res.slot_exprs
                                                            )
                                                            > 0
                                                        ):
                                                            return dm.arenas.types.intern(
                                                                TypeKind.struct_type(
                                                                    bsd,
                                                                    dm.arenas.types.intern_param_slice(
                                                                        ImmSpan(
                                                                            sp_res.slot_exprs
                                                                        )
                                                                    ),
                                                                )
                                                            )
                                    return ctv
                        elif hk == DeclKind.fn_decl:
                            fn_cands.append(hd)
                var cand_opt = _select_fn_candidate(
                    fn_cands,
                    0,
                    List[UInt32](),
                    n_cargs,
                    dm,
                    diag,
                    eff_site,
                    receiver_is_instance=False,
                )
                if case .some(cand_fd) = cand_opt:
                    var rt = _extract_fn_ret_type_for_type_of(
                        cand_fd,
                        List[PValue](),
                        List[PValue](),
                        True,
                        dm,
                        diag,
                        ctx,
                        eff_site,
                    )
                    if rt.is_valid():
                        return rt
    elif case .attr_ref(_, _, _) = tkind:
        if case .some(mtid) = _resolve_expr_type_for_mat[H](
            file_id,
            ast_idx,
            tcur,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
            depth + 1,
            allow_type_expr=False,
        ):
            return mtid
        var ar = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            tcur,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        if ar.kind != EvalOutcomeKind.error_poisoned:
            var atid = _infer_pvalue_type_id(ar.value, dm, cf_ctx)
            if atid.is_valid() and atid != dm.arenas.types.type_type():
                return _unwrap_ref_and_canon(atid, dm)
    elif case .if_else(then_e, _, else_e) = tkind:
        if case .some(tt) = _resolve_type_of_expr_impl[H](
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
        ):
            return tt
        return _resolve_type_of_expr_impl[H](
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
    elif case .dict_lit(_) | .set_init_lit(_) | .list_lit(_) = tkind:
        var lr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            tcur,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        if lr.kind != EvalOutcomeKind.error_poisoned:
            var ltid = _infer_pvalue_type_id(lr.value, dm, cf_ctx)
            if ltid.is_valid() and ltid != dm.arenas.types.type_type():
                return _unwrap_ref_and_canon(ltid, dm)
    elif case .subscript(sub_b, sub_args_sp) = tkind:
        var sub_av = dm.files.asts[Int(ast_idx)].view_call_args(sub_args_sp)
        var n_sub_a = len(sub_av)
        var sub_arg0_is_slice = False
        if n_sub_a == 1 and sub_av[0].value.is_valid():
            var sa0_u = dm.files.asts[Int(ast_idx)].unwrap_parens(
                sub_av[0].value
            )
            if sa0_u.is_valid():
                if case .slice_lit(_, _, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(sa0_u).kind
                ):
                    sub_arg0_is_slice = True
        var gi_sym = dm.arenas.interner.intern("__getitem__")
        var gi_res = _resolve_attr_callee[H](
            file_id,
            ast_idx,
            sub_b,
            gi_sym,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
            depth + 1,
        )
        if (
            gi_res.matched
            and not gi_res.err_diag
            and gi_res.receiver_is_instance
        ):
            var gi_hits = gi_res.fn_hits.copy()
            if n_sub_a == 1 and len(gi_hits) > 1:
                var filtered_gi = List[DeclId]()
                for ghi in range(len(gi_hits)):
                    var gfd = _unwrap_import_decl(
                        dm, diag, gi_hits[ghi], eff_site
                    )
                    var takes_slice = False
                    if dm.arenas.decls.is_valid_id(gfd):
                        if not dm.arenas.decls.has_signature(gfd):
                            try:
                                _ = dm.resolve_decl_signature(
                                    diag, gfd, eff_site
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_signature(gfd):
                            var gft = dm.arenas.types.resolve_canonical(
                                dm.arenas.decls.get_signature(gfd).type_id
                            )
                            if gft.is_valid() and Int(gft.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .generator_type(_, gbt, _) = (
                                    dm.arenas.types.get(gft).kind
                                ):
                                    gft = dm.arenas.types.resolve_canonical(gbt)
                            if gft.is_valid() and Int(gft.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .fn_type(_, gaspan, _, _) = (
                                    dm.arenas.types.get(gft).kind
                                ):
                                    var gas = (
                                        dm.arenas.types.fn_param_slice_view(
                                            gaspan
                                        )
                                    )
                                    if len(gas) >= 2:
                                        var ga1 = _unwrap_ref_and_canon(
                                            gas[1].type_id, dm
                                        )
                                        if ga1.is_valid() and Int(
                                            ga1.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .struct_type(gsd_r, _) = (
                                                dm.arenas.types.get(ga1).kind
                                            ):
                                                var gsd_u = _unwrap_import_decl(
                                                    dm, diag, gsd_r, eff_site
                                                )
                                                if dm.arenas.std_symbols.is_kind(
                                                    gsd_u, StdSymbolKind.slice
                                                ):
                                                    takes_slice = True
                    if takes_slice == sub_arg0_is_slice:
                        filtered_gi.append(gi_hits[ghi])
                if len(filtered_gi) > 0:
                    gi_hits = filtered_gi^
            var gi_cand = _select_fn_candidate(
                gi_hits,
                0,
                List[UInt32](),
                n_sub_a,
                dm,
                diag,
                eff_site,
                receiver_is_instance=True,
            )
            if case .some(gi_fd) = gi_cand:
                var gi_rt = _extract_fn_ret_type_for_type_of(
                    gi_fd,
                    List[PValue](),
                    gi_res.struct_sub_vals,
                    gi_res.struct_all_concrete,
                    dm,
                    diag,
                    ctx,
                    eff_site,
                )
                if (
                    gi_rt.is_valid()
                    and not _type_contains_uninst_fn_param_index(gi_rt, dm)
                ):
                    return _unwrap_ref_and_canon(gi_rt, dm)
    return None


def _should_scan_static_receiver[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    rec_e: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> Bool:
    var rec_u = dm.files.asts[Int(ast_idx)].unwrap_parens(rec_e)
    if not rec_u.is_valid():
        return False
    match dm.files.asts[Int(ast_idx)].get_expr(rec_u).kind:
        case .decl_ref(_, _) | .self_type_lit():
            return False
        case _:
            pass
    if _is_comptime_value_expr[H](
        file_id,
        ast_idx,
        rec_e,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        dm.files.asts[Int(ast_idx)].get_expr(rec_u).span,
    ):
        return False
    return True


def _is_runtime_var_expr[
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
    span: FileSpan = FileSpan.INVALID,
    depth: Int = 0,
) -> Tuple[Bool, String]:
    if depth > 24:
        return (False, String(""))
    var cur = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not cur.is_valid():
        return (False, String(""))
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    match node.kind:
        case .decl_ref(sym, _):
            if ctx.lookup_local(sym):
                return (False, String(""))
            var sym_id_rt: UInt32 = sym
            if sym_id_rt in cf_ctx.exec.runtime_arg_syms:
                return (
                    True,
                    String(dm.arenas.interner.resolve_ref(sym_id_rt)),
                )
            var hits = _lookup_lexical_cf(dm, cf_ctx, scope, sym)
            if len(hits) > 0:
                var d = hits[0]
                if ctx.lookup_decl(d):
                    return (False, String(""))
                var e = dm.arenas.decls.get_entry(d).copy()
                if e.kind == DeclKind.var_decl:
                    return (True, String(dm.arenas.interner.resolve_ref(sym)))
        case .unary_op(uop, inner):
            if uop != AstUnaryOp.comptime_expr:
                return _is_runtime_var_expr[H](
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
            var l = _is_runtime_var_expr[H](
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
            )
            if l[0]:
                return l^
            return _is_runtime_var_expr[H](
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
        case .attr_ref(base_e, _, _):
            var base_c = base_e
            var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_c)
            if bu.is_valid():
                var bk = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
                if case .self_type_lit() = bk:
                    return (False, String(""))
                if case .decl_ref(bsym, _) = bk:
                    if bsym == StringInterner.SYM_SELF_TYPE:
                        return (False, String(""))
            if file_id.is_valid() and _is_comptime_alias_attr_or_sub[H](
                file_id,
                ast_idx,
                cur,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                node.span if node.span.file.is_valid() else span,
                allow_struct_param=True,
            ):
                return (False, String(""))
            return _is_runtime_var_expr[H](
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
            )
        case .subscript(sub_b, sub_s):
            var sub_b_c = sub_b
            var sub_s_c = sub_s
            var eff_sp = node.span if node.span.file.is_valid() else span
            var is_psub = file_id.is_valid() and _is_param_subscript_base[H](
                file_id, ast_idx, sub_b_c, scope, dm, diag, ctx, cf_ctx, eff_sp
            )
            if not is_psub:
                var br = _is_runtime_var_expr[H](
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
                )
                if br[0]:
                    return br^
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
                var ar = _is_runtime_var_expr[H](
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
                if ar[0]:
                    return ar^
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
                        return (False, String(""))
                    if csym == StringInterner.SYM_LEN_LOWER and len(alist) == 1:
                        var au0 = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            alist[0]
                        )
                        if au0.is_valid():
                            if case .decl_ref(asym0, _) = (
                                dm.files.asts[Int(ast_idx)].get_expr(au0).kind
                            ):
                                if (
                                    UInt32(asym0)
                                    in cf_ctx.exec.variadic_pack_syms
                                ):
                                    return (False, String(""))
                elif case .attr_ref(ab_len, am_len, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                ):
                    if (
                        len(alist) == 0
                        and dm.arenas.interner.resolve_ref(am_len) == "__len__"
                    ):
                        var abu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            ab_len
                        )
                        if abu.is_valid():
                            if case .decl_ref(asym_l, _) = (
                                dm.files.asts[Int(ast_idx)].get_expr(abu).kind
                            ):
                                if (
                                    UInt32(asym_l)
                                    in cf_ctx.exec.variadic_pack_syms
                                ):
                                    return (False, String(""))
                var cr = _is_runtime_var_expr[H](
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
                if cr[0]:
                    return cr^
            for i in range(len(alist)):
                var ar = _is_runtime_var_expr[H](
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
                if ar[0]:
                    return ar^
        case .magic_call(mk, args_span):
            if (
                mk == AstMagicKind.magic_type_of
                or mk == AstMagicKind.magic_origin_of
            ):
                return (False, String(""))
            var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
            var alist = List[ExprId](capacity=len(aview))
            for i in range(len(aview)):
                alist.append(aview[i].value)
            for i in range(len(alist)):
                var ar = _is_runtime_var_expr[H](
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
                if ar[0]:
                    return ar^
        case .tuple_lit(espan) | .list_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var elems = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                elems.append(ev[i])
            for i in range(len(elems)):
                var er = _is_runtime_var_expr[H](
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
                )
                if er[0]:
                    return er^
        case .if_else(then_e, cond_e, else_e):
            var then_c = then_e
            var cond_c = cond_e
            var else_c = else_e
            var c_r = _is_runtime_var_expr[H](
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
            )
            if c_r[0]:
                return c_r^
            var t_r = _is_runtime_var_expr[H](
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
            )
            if t_r[0]:
                return t_r^
            return _is_runtime_var_expr[H](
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
            pass
    return (False, String(""))


def _unwrap_std_float_literal_pvalue(
    pv: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[Tuple[UInt64, TypeId]]:
    if case .struct_val(sv_tid, fspan) = pv:
        var ct = dm.arenas.types.resolve_canonical(sv_tid)
        if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(sd_raw, pspan) = dm.arenas.types.get(ct).kind:
                var st_sd_raw = sd_raw
                var st_pspan = pspan
                var sd = _unwrap_import_decl(dm, diag, st_sd_raw, span)
                if dm.arenas.std_symbols.is_kind(
                    sd, StdSymbolKind.float_literal
                ):
                    var pview = dm.arenas.types.param_slice_view(st_pspan)
                    if len(pview) == 1:
                        var pe = eval_param_expr_with_inliner(
                            pview[0],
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
                        if pe.kind != EvalOutcomeKind.error_poisoned:
                            if case .float_val(bits, ftid) = pe.value:
                                return (bits, ftid)
                    if fspan.count == 1:
                        var fargs = dm.arenas.param_exprs._snapshot_args(fspan)
                        if len(fargs) == 1:
                            var fe = eval_param_expr_with_inliner(
                                fargs[0],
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
                            if fe.kind != EvalOutcomeKind.error_poisoned:
                                if case .float_val(bits, ftid) = fe.value:
                                    return (bits, ftid)
    return None


def _expand_comptime_fn_overload_hits(
    fhits: List[DeclId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> List[DeclId]:
    """Unwraps `import_decl` chains and expands sibling `fn_decl` overloads in
    the defining scope and re-exported module (`sema/infer_core._collect_fn_overload_siblings`).
    """
    var out = List[DeclId](capacity=len(fhits))
    var seen = Set[DeclId]()
    for hi in range(len(fhits)):
        var raw_fd = fhits[hi]
        var fd = _unwrap_import_decl(dm, diag, raw_fd, call_span)
        if not dm.arenas.decls.is_valid_id(fd):
            continue
        var fe = dm.arenas.decls.get_entry(fd).copy()
        if fe.kind != DeclKind.fn_decl:
            continue
        if fd not in seen:
            seen.add(fd)
            out.append(fd)
        if fe.scope.is_valid() and fe.name_sym != 0:
            var sibs = dm.arenas.scopes.lookup_local(fe.scope, fe.name_sym)
            for si in range(len(sibs)):
                var sd = _unwrap_import_decl(dm, diag, sibs[si], call_span)
                if dm.arenas.decls.is_valid_id(sd) and sd not in seen:
                    if dm.arenas.decls.get_entry(sd).kind == DeclKind.fn_decl:
                        seen.add(sd)
                        out.append(sd)
        if dm.arenas.decls.is_valid_id(raw_fd):
            var re = dm.arenas.decls.get_entry(raw_fd).copy()
            if re.kind == DeclKind.import_decl and fe.name_sym != 0:
                if case .some(tmod) = dm.import_resolved_module.get(raw_fd):
                    if dm.pg.has_module(tmod):
                        var tscope = dm.pg.get_handle(tmod).init_scope
                        if tscope.is_valid():
                            var msibs = dm.arenas.scopes.lookup_local(
                                tscope, fe.name_sym
                            )
                            for msi in range(len(msibs)):
                                var msd = _unwrap_import_decl(
                                    dm, diag, msibs[msi], call_span
                                )
                                if (
                                    dm.arenas.decls.is_valid_id(msd)
                                    and msd not in seen
                                ):
                                    if (
                                        dm.arenas.decls.get_entry(msd).kind
                                        == DeclKind.fn_decl
                                    ):
                                        seen.add(msd)
                                        out.append(msd)
    return out^


def _select_fn_candidates(
    fhits: List[DeclId],
    sarg_count: Int,
    sarg_keywords: List[UInt32],
    call_arg_count: Int,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    receiver_is_instance: Bool = False,
) -> List[DeclId]:
    if len(fhits) == 0:
        return List[DeclId]()
    var expanded = _expand_comptime_fn_overload_hits(fhits, dm, diag, call_span)
    if len(expanded) == 0:
        return List[DeclId]()
    if len(expanded) == 1:
        var out1 = List[DeclId](capacity=1)
        out1.append(expanded[0])
        return out1^
    var non_generic_matches = List[DeclId]()
    var generic_matches = List[DeclId]()
    for hi in range(len(expanded)):
        var fd = expanded[hi]
        var fe = dm.arenas.decls.get_entry(fd).copy()
        if fe.kind != DeclKind.fn_decl:
            continue
        if not dm.arenas.decls.has_signature(fd):
            try:
                _ = dm.resolve_decl_signature(diag, fd, call_span)
            except err:
                _ = diag.emit(
                    "decl-materialization-error", call_span, String(err)
                )
                continue
        if not dm.arenas.decls.has_signature(fd):
            continue
        var fsig = dm.arenas.decls.get_signature(fd).copy()
        var p_span = SliceSpan.EMPTY
        var a_span = SliceSpan.EMPTY
        var is_static_fn = False
        var f_tid = dm.arenas.types.resolve_canonical(fsig.type_id)
        if f_tid.is_valid() and Int(f_tid.raw) < Int(dm.arenas.types.count()):
            if case .fn_type(ps, aspan, _, midx) = dm.arenas.types.get(
                f_tid
            ).kind:
                p_span = ps
                a_span = aspan
                is_static_fn = dm.arenas.types.fn_metadata(midx).is_static
            elif case .generator_type(ps, body_tid, _) = dm.arenas.types.get(
                f_tid
            ).kind:
                p_span = ps
                var bt = dm.arenas.types.resolve_canonical(body_tid)
                if bt.is_valid() and Int(bt.raw) < Int(dm.arenas.types.count()):
                    if case .fn_type(_, aspan, _, midx) = dm.arenas.types.get(
                        bt
                    ).kind:
                        a_span = aspan
                        is_static_fn = dm.arenas.types.fn_metadata(
                            midx
                        ).is_static
        var p_specs = dm.arenas.types.fn_param_slice_view(p_span)
        var pdecls = dm.arenas.decls.decl_ids_view(fsig.param_decls)
        var is_generic = (len(pdecls) > 0) or (len(p_specs) > 0)
        if sarg_count > 0 and not is_generic:
            continue
        var has_pvar = False
        for pi in range(len(p_specs)):
            if (
                p_specs[pi].passing == PassingKind.variadic_types
                or p_specs[pi].passing == PassingKind.variadic_vals
            ):
                has_pvar = True
                break
        if sarg_count > 0 and not has_pvar and sarg_count > len(p_specs):
            continue
        var kw_ok = True
        for ki in range(len(sarg_keywords)):
            var kw = sarg_keywords[ki]
            if kw == 0:
                continue
            var found_kw = False
            for pi in range(len(pdecls)):
                var pk = (
                    p_specs[pi].passing if pi
                    < len(p_specs) else PassingKind.pos_or_kw
                )
                if pk == PassingKind.pos_only or pk == PassingKind.implicit:
                    continue
                if dm.arenas.decls.get_entry(pdecls[pi]).name_sym == kw:
                    found_kw = True
                    break
            if not found_kw:
                for pi in range(len(p_specs)):
                    if (
                        p_specs[pi].passing == PassingKind.pos_only
                        or p_specs[pi].passing == PassingKind.implicit
                    ):
                        continue
                    if p_specs[pi].name_sym == kw:
                        found_kw = True
                        break
            if not found_kw:
                kw_ok = False
                break
        if not kw_ok:
            continue
        var a_specs = dm.arenas.types.fn_param_slice_view(a_span)
        var min_args = 0
        var has_avar = False
        for ai in range(len(a_specs)):
            var pk = a_specs[ai].passing
            if (
                pk == PassingKind.variadic_types
                or pk == PassingKind.variadic_vals
            ):
                has_avar = True
            elif not a_specs[ai].has_default:
                min_args += 1
        var eff_call_arg_count = call_arg_count + (
            1 if (receiver_is_instance and not is_static_fn) else 0
        )
        if eff_call_arg_count >= min_args and (
            has_avar or eff_call_arg_count <= len(a_specs)
        ):
            if is_generic:
                generic_matches.append(fd)
            else:
                non_generic_matches.append(fd)
    if sarg_count == 0 and len(non_generic_matches) > 0:
        return non_generic_matches^
    return generic_matches^


def _select_fn_candidate(
    fhits: List[DeclId],
    sarg_count: Int,
    sarg_keywords: List[UInt32],
    call_arg_count: Int,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
    receiver_is_instance: Bool = False,
) -> Optional[DeclId]:
    var cands = _select_fn_candidates(
        fhits,
        sarg_count,
        sarg_keywords,
        call_arg_count,
        dm,
        diag,
        call_span,
        receiver_is_instance=receiver_is_instance,
    )
    if len(cands) == 1:
        return cands[0]
    if sarg_count == 0 and len(cands) > 1:
        var fd0 = cands[0]
        if dm.arenas.decls.is_valid_id(fd0) and dm.arenas.decls.has_signature(
            fd0
        ):
            var fsig0 = dm.arenas.decls.get_signature(fd0).copy()
            var pdecls0 = dm.arenas.decls.decl_ids_view(fsig0.param_decls)
            if len(pdecls0) == 0:
                return fd0
    return None


def _subst_fn_param_type_from_sub_vals(
    tid: TypeId,
    fd: DeclId,
    sub_vals: List[Tuple[UInt32, PValue]],
    dm: DeclMaterializer,
) -> TypeId:
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return ct
    var pdecls = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(fd).param_decls
    )
    var p_idx = -1
    var p_sym = UInt32(0)
    match dm.arenas.types.get(ct).kind:
        case .param_decl_type(pd):
            for i in range(len(pdecls)):
                if pdecls[i] == pd:
                    p_idx = i
                    p_sym = dm.arenas.decls.get_entry(pd).name_sym
                    break
        case .param_index_type(dep, idx):
            if dep == 0 and Int(idx) < len(pdecls):
                p_idx = Int(idx)
                p_sym = dm.arenas.decls.get_entry(pdecls[p_idx]).name_sym
        case _:
            return ct
    if p_idx < 0:
        return ct
    # Match by keyword first, then by positional index among non-kw sub_vals.
    if p_sym != 0:
        for si in range(len(sub_vals)):
            if sub_vals[si][0] == p_sym:
                if case .type_val(tv) = sub_vals[si][1]:
                    return dm.arenas.types.resolve_canonical(tv)
                elif case .singleton_val(tv) = sub_vals[si][1]:
                    return dm.arenas.types.resolve_canonical(tv)
    var pos_i = 0
    for si in range(len(sub_vals)):
        if sub_vals[si][0] == 0:
            if pos_i == p_idx:
                if case .type_val(tv) = sub_vals[si][1]:
                    return dm.arenas.types.resolve_canonical(tv)
                elif case .singleton_val(tv) = sub_vals[si][1]:
                    return dm.arenas.types.resolve_canonical(tv)
            pos_i += 1
    return ct


def _raw_rt_param_is_generic_tr(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """Returns True when an unsubstituted runtime parameter type is a bare type
    parameter (`param_decl_type` / `param_index_type`), peeling `ref_type`."""
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .ref_type(inn, _, _) = dm.arenas.types.get(ct).kind:
        ct = dm.arenas.types.resolve_canonical(inn)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .param_decl_type(_) | .param_index_type(_, _):
            return True
        case _:
            return False


def _fn_is_strictly_more_specific_ct(
    fd_more: DeclId,
    fd_less: DeclId,
    sub_vals: List[Tuple[UInt32, PValue]],
    dm: DeclMaterializer,
) -> Bool:
    """Returns True when `fd_more` and `fd_less` instantiate to identical
    runtime parameter types under `sub_vals`, AND `fd_more` is strictly more
    specific (concrete runtime param beats bare generic `T`; `R1-GAP-2`)."""
    if not _fn_runtime_arg_types_eq(fd_more, fd_less, sub_vals, dm):
        return False
    var as_m = SliceSpan.EMPTY
    var as_l = SliceSpan.EMPTY
    var ft_m = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(fd_more).type_id
    )
    if ft_m.is_valid() and Int(ft_m.raw) < Int(dm.arenas.types.count()):
        if case .fn_type(_, m_sp, _, _) = dm.arenas.types.get(ft_m).kind:
            as_m = m_sp
        elif case .generator_type(_, bt_m, _) = dm.arenas.types.get(ft_m).kind:
            var btc_m = dm.arenas.types.resolve_canonical(bt_m)
            if btc_m.is_valid() and Int(btc_m.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .fn_type(_, m_sp, _, _) = dm.arenas.types.get(
                    btc_m
                ).kind:
                    as_m = m_sp
    var ft_l = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(fd_less).type_id
    )
    if ft_l.is_valid() and Int(ft_l.raw) < Int(dm.arenas.types.count()):
        if case .fn_type(_, l_sp, _, _) = dm.arenas.types.get(ft_l).kind:
            as_l = l_sp
        elif case .generator_type(_, bt_l, _) = dm.arenas.types.get(ft_l).kind:
            var btc_l = dm.arenas.types.resolve_canonical(bt_l)
            if btc_l.is_valid() and Int(btc_l.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .fn_type(_, l_sp, _, _) = dm.arenas.types.get(
                    btc_l
                ).kind:
                    as_l = l_sp
    var av_m = dm.arenas.types.fn_param_slice_view(as_m)
    var av_l = dm.arenas.types.fn_param_slice_view(as_l)
    if len(av_m) != len(av_l) or len(av_m) == 0:
        return False
    var strictly_better = False
    for i in range(len(av_m)):
        var m_gen = _raw_rt_param_is_generic_tr(av_m[i].type_id, dm)
        var l_gen = _raw_rt_param_is_generic_tr(av_l[i].type_id, dm)
        if m_gen and not l_gen:
            return False
        if not m_gen and l_gen:
            strictly_better = True
    return strictly_better


def _fn_runtime_arg_types_eq(
    fd_a: DeclId,
    fd_b: DeclId,
    sub_vals: List[Tuple[UInt32, PValue]],
    dm: DeclMaterializer,
) -> Bool:
    """Returns True when two `fn_decl`s have identical canonical runtime
    argument type lists after substituting call-site comptime `sub_vals`."""
    if not dm.arenas.decls.has_signature(
        fd_a
    ) or not dm.arenas.decls.has_signature(fd_b):
        return False
    var as_a = SliceSpan.EMPTY
    var as_b = SliceSpan.EMPTY
    var ft_a = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(fd_a).type_id
    )
    if ft_a.is_valid() and Int(ft_a.raw) < Int(dm.arenas.types.count()):
        if case .fn_type(_, a_sp, _, _) = dm.arenas.types.get(ft_a).kind:
            as_a = a_sp
        elif case .generator_type(_, bt_a, _) = dm.arenas.types.get(ft_a).kind:
            var btc_a = dm.arenas.types.resolve_canonical(bt_a)
            if btc_a.is_valid() and Int(btc_a.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .fn_type(_, a_sp, _, _) = dm.arenas.types.get(
                    btc_a
                ).kind:
                    as_a = a_sp
    var ft_b = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(fd_b).type_id
    )
    if ft_b.is_valid() and Int(ft_b.raw) < Int(dm.arenas.types.count()):
        if case .fn_type(_, b_sp, _, _) = dm.arenas.types.get(ft_b).kind:
            as_b = b_sp
        elif case .generator_type(_, bt_b, _) = dm.arenas.types.get(ft_b).kind:
            var btc_b = dm.arenas.types.resolve_canonical(bt_b)
            if btc_b.is_valid() and Int(btc_b.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .fn_type(_, b_sp, _, _) = dm.arenas.types.get(
                    btc_b
                ).kind:
                    as_b = b_sp
    var av_a = dm.arenas.types.fn_param_slice_view(as_a)
    var av_b = dm.arenas.types.fn_param_slice_view(as_b)
    if len(av_a) != len(av_b):
        return False
    for i in range(len(av_a)):
        var ta = _subst_fn_param_type_from_sub_vals(
            av_a[i].type_id, fd_a, sub_vals, dm
        )
        var tb = _subst_fn_param_type_from_sub_vals(
            av_b[i].type_id, fd_b, sub_vals, dm
        )
        if ta != tb:
            return False
    return True


def _disambiguate_comptime_fn_candidates[
    H: ComptimeEvalDispatch
](
    cands: List[DeclId],
    sub_vals: List[Tuple[UInt32, PValue]],
    call_arg_count: Int,
    call_arg_kws: List[UInt32],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_span: FileSpan,
    receiver_is_instance: Bool = False,
    enclosing_struct_decls: List[DeclId] = List[DeclId](),
    enclosing_struct_vals: List[PValue] = List[PValue](),
    enclosing_struct_concrete: Bool = True,
    fallback_first_on_all_fail: Bool = False,
    emit_ambiguous: Bool = False,
) -> Tuple[Optional[DeclId], Optional[DiagId]]:
    """Speculatively evaluates parameter binding and `where` constraints across
    equal-arity generic overload candidates to select a unique viable overload.
    Returns `(selected_decl, ambiguous_diag)`."""
    if len(cands) == 0:
        return (None, None)
    if len(cands) == 1:
        return (cands[0], None)
    var viable = List[DeclId]()
    var proved_viable = List[DeclId]()
    var seen_viable = Set[DeclId]()
    var all_viable_concrete = True
    for ci in range(len(cands)):
        var fd = _unwrap_import_decl(dm, diag, cands[ci], call_span)
        if not dm.arenas.decls.is_valid_id(fd) or fd in seen_viable:
            continue
        if not dm.arenas.decls.has_signature(fd):
            try:
                _ = dm.resolve_decl_signature(diag, fd, call_span)
            except:
                continue
        if not dm.arenas.decls.has_signature(fd):
            continue
        var fe = dm.arenas.decls.get_entry(fd).copy()
        if fe.is_erroneous or fe.kind != DeclKind.fn_decl:
            continue
        var fsig = dm.arenas.decls.get_signature(fd).copy()
        var p_span = SliceSpan.EMPTY
        var ft = dm.arenas.types.resolve_canonical(fsig.type_id)
        if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
            if case .fn_type(ps, _, _, _) = dm.arenas.types.get(ft).kind:
                p_span = ps
            elif case .generator_type(ps, _, _) = dm.arenas.types.get(ft).kind:
                p_span = ps
        var tok = ctx.begin_speculative_diags()
        var slot_res = _resolve_fn_param_slots[H](
            fd,
            fsig,
            p_span,
            sub_vals,
            call_arg_count,
            dm,
            diag,
            ctx,
            cf_ctx,
            call_span,
            call_arg_kws=call_arg_kws,
            receiver_is_instance=receiver_is_instance,
        )
        var cand_ok = not Bool(slot_res.err_diag)
        if cand_ok and not p_span.is_empty():
            var psp_chk = dm.arenas.types.fn_param_slice_view(p_span)
            var n_chk = min(len(psp_chk), len(slot_res.sub_vals))
            var pi_c_idx = 0
            while pi_c_idx < n_chk:
                var pi_c = pi_c_idx
                pi_c_idx += 1
                if (
                    pi_c < len(slot_res.slot_filled)
                    and not slot_res.slot_filled[pi_c]
                ):
                    continue
                var pt_c = dm.arenas.types.resolve_canonical(
                    psp_chk[pi_c].type_id
                )
                if not pt_c.is_valid() or Int(pt_c.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                var param_wants_type = False
                var param_wants_val = False
                var param_is_tuple = False
                var param_is_scalar = False
                match dm.arenas.types.get(pt_c).kind:
                    case (
                        .type_type()
                        | .trait_type(_)
                        | .trait_intersection(_)
                        | .some_trait(_)
                        | .meta_type(_)
                    ):
                        param_wants_type = True
                    case .tuple_type(_):
                        param_wants_val = True
                        param_is_tuple = True
                    case .struct_type(pt_sd_r, _):
                        param_wants_val = True
                        var pt_sd = pt_sd_r
                        if (
                            dm.arenas.decls.is_valid_id(pt_sd)
                            and dm.arenas.decls.get_entry(pt_sd).kind
                            == DeclKind.import_decl
                        ):
                            if case .some(pt_tgt) = (
                                dm.import_resolved_target.get(pt_sd)
                            ):
                                pt_sd = pt_tgt
                        if dm.arenas.std_symbols.is_kind(
                            pt_sd, StdSymbolKind.tuple
                        ):
                            param_is_tuple = True
                        elif (
                            dm.arenas.std_symbols.is_kind(
                                pt_sd, StdSymbolKind.int_type
                            )
                            or dm.arenas.std_symbols.is_kind(
                                pt_sd, StdSymbolKind.bool_type
                            )
                            or dm.arenas.std_symbols.is_kind(
                                pt_sd, StdSymbolKind.dtype
                            )
                            or dm.arenas.std_symbols.is_kind(
                                pt_sd, StdSymbolKind.string
                            )
                            or dm.arenas.std_symbols.is_kind(
                                pt_sd, StdSymbolKind.simd
                            )
                        ):
                            param_is_scalar = True
                    case (
                        .simd_type(_, _)
                        | .mlir_int_type(_, _)
                        | .mlir_index_type()
                        | .dtype_type()
                        | .string_type()
                        | .pop_int_literal_type()
                    ):
                        param_wants_val = True
                        param_is_scalar = True
                    case _:
                        pass
                if not param_wants_type and not param_wants_val:
                    continue
                var pv_c = slot_res.sub_vals[pi_c]
                var val_is_type = False
                var val_is_non_type = False
                var val_is_tuple = False
                var val_is_scalar = False
                match pv_c:
                    case .type_val(_) | .singleton_val(_):
                        val_is_type = True
                    case (
                        .int_val(_, _)
                        | .bigint_val(_, _, _)
                        | .float_val(_, _)
                        | .bool_val(_)
                        | .dtype_val(_)
                        | .string_val(_)
                        | .simd_val(_, _)
                    ):
                        val_is_non_type = True
                        val_is_scalar = True
                    case .struct_val(sv_tid, _):
                        val_is_non_type = True
                        var sv_c = dm.arenas.types.resolve_canonical(sv_tid)
                        if sv_c.is_valid() and Int(sv_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .tuple_type(_) = dm.arenas.types.get(
                                sv_c
                            ).kind:
                                val_is_tuple = True
                            elif case .dtype_type() = dm.arenas.types.get(
                                sv_c
                            ).kind:
                                val_is_scalar = True
                            elif case .struct_type(
                                sv_sd_r, _
                            ) = dm.arenas.types.get(sv_c).kind:
                                var sv_sd = sv_sd_r
                                if (
                                    dm.arenas.decls.is_valid_id(sv_sd)
                                    and dm.arenas.decls.get_entry(sv_sd).kind
                                    == DeclKind.import_decl
                                ):
                                    if case .some(sv_tgt) = (
                                        dm.import_resolved_target.get(sv_sd)
                                    ):
                                        sv_sd = sv_tgt
                                if dm.arenas.std_symbols.is_kind(
                                    sv_sd, StdSymbolKind.tuple
                                ):
                                    val_is_tuple = True
                                elif (
                                    dm.arenas.std_symbols.is_kind(
                                        sv_sd, StdSymbolKind.int_type
                                    )
                                    or dm.arenas.std_symbols.is_kind(
                                        sv_sd, StdSymbolKind.bool_type
                                    )
                                    or dm.arenas.std_symbols.is_kind(
                                        sv_sd, StdSymbolKind.dtype
                                    )
                                    or dm.arenas.std_symbols.is_kind(
                                        sv_sd, StdSymbolKind.string
                                    )
                                    or dm.arenas.std_symbols.is_kind(
                                        sv_sd, StdSymbolKind.simd
                                    )
                                ):
                                    val_is_scalar = True
                    case .param_list_val(_, _):
                        val_is_non_type = True
                        val_is_tuple = True
                    case .enum_val(_, _, _) | .origin_val(_):
                        val_is_non_type = True
                    case .symbolic_param_expr(spe_c):
                        var cur_spe_c = spe_c
                        var spe_hops_c = 0
                        while (
                            spe_hops_c < 4
                            and cur_spe_c.is_valid()
                            and Int(cur_spe_c.raw)
                            < len(dm.arenas.param_exprs.nodes)
                        ):
                            spe_hops_c += 1
                            var sn_c = dm.arenas.param_exprs.nodes[
                                Int(cur_spe_c.raw)
                            ]
                            if case .upcast(in_s, _) = sn_c:
                                if in_s == cur_spe_c:
                                    break
                                cur_spe_c = in_s
                            elif case .downcast(in_s, _) = sn_c:
                                if in_s == cur_spe_c:
                                    break
                                cur_spe_c = in_s
                            elif case .value(.symbolic_param_expr(in_s)) = sn_c:
                                if in_s == cur_spe_c:
                                    break
                                cur_spe_c = in_s
                            else:
                                break
                        if cur_spe_c.is_valid() and Int(cur_spe_c.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            var pdt_cc = TypeId.INVALID
                            match dm.arenas.param_exprs.nodes[
                                Int(cur_spe_c.raw)
                            ]:
                                case .param_decl_ref(pdr_d_c, pdr_t_c):
                                    pdt_cc = dm.arenas.types.resolve_canonical(
                                        pdr_t_c
                                    )
                                    if (
                                        (
                                            not pdt_cc.is_valid()
                                            or pdt_cc
                                            == dm.arenas.types.type_type()
                                        )
                                        and dm.arenas.decls.is_valid_id(pdr_d_c)
                                        and dm.arenas.decls.has_signature(
                                            pdr_d_c
                                        )
                                    ):
                                        pdt_cc = (
                                            dm.arenas.types.resolve_canonical(
                                                dm.arenas.decls.get_signature(
                                                    pdr_d_c
                                                ).type_id
                                            )
                                        )
                                case (
                                    .param_index_ref(_, _, pdr_t_c)
                                    | .struct_extract_named(_, _, pdr_t_c)
                                    | .struct_extract(_, _, pdr_t_c)
                                    | .param_op(_, _, pdr_t_c)
                                    | .apply(_, _, pdr_t_c)
                                ):
                                    pdt_cc = dm.arenas.types.resolve_canonical(
                                        pdr_t_c
                                    )
                                case .type_param(_, _) | .value(.type_val(_)):
                                    val_is_type = True
                                case _:
                                    pass
                            if (
                                not val_is_type
                                and pdt_cc.is_valid()
                                and Int(pdt_cc.raw)
                                < Int(dm.arenas.types.count())
                            ):
                                match dm.arenas.types.get(pdt_cc).kind:
                                    case (
                                        .type_type()
                                        | .trait_type(_)
                                        | .trait_intersection(_)
                                        | .some_trait(_)
                                        | .meta_type(_)
                                    ):
                                        val_is_type = True
                                    case .tuple_type(_):
                                        val_is_non_type = True
                                        val_is_tuple = True
                                    case .struct_type(pdt_sd, _):
                                        val_is_non_type = True
                                        if dm.arenas.std_symbols.is_kind(
                                            pdt_sd, StdSymbolKind.tuple
                                        ):
                                            val_is_tuple = True
                                        elif (
                                            dm.arenas.std_symbols.is_kind(
                                                pdt_sd, StdSymbolKind.int_type
                                            )
                                            or dm.arenas.std_symbols.is_kind(
                                                pdt_sd, StdSymbolKind.bool_type
                                            )
                                            or dm.arenas.std_symbols.is_kind(
                                                pdt_sd, StdSymbolKind.dtype
                                            )
                                            or dm.arenas.std_symbols.is_kind(
                                                pdt_sd, StdSymbolKind.string
                                            )
                                            or dm.arenas.std_symbols.is_kind(
                                                pdt_sd, StdSymbolKind.simd
                                            )
                                        ):
                                            val_is_scalar = True
                                    case (
                                        .simd_type(_, _)
                                        | .mlir_int_type(_, _)
                                        | .mlir_index_type()
                                        | .dtype_type()
                                        | .string_type()
                                    ):
                                        val_is_non_type = True
                                        val_is_scalar = True
                                    case _:
                                        pass
                    case _:
                        pass
                if (
                    (param_wants_type and val_is_non_type)
                    or (param_wants_val and val_is_type)
                    or (param_is_tuple and val_is_scalar)
                    or (param_is_scalar and val_is_tuple)
                ):
                    cand_ok = False
                    break
        var cand_where_proved = True
        if cand_ok and not fsig.where_constraints.is_empty():
            var wguard = ctx.push_assumption_scope()
            var struct_fdepth = ctx.push_frame()
            for si in range(
                min(len(enclosing_struct_decls), len(enclosing_struct_vals))
            ):
                var sd_p = enclosing_struct_decls[si]
                if sd_p.is_valid():
                    ctx.bind_decl(sd_p, enclosing_struct_vals[si])
                    var sp_sym = dm.arenas.decls.get_entry(sd_p).name_sym
                    if sp_sym != 0:
                        ctx.bind_local(sp_sym, enclosing_struct_vals[si])
            var wfdepth = ctx.push_frame()
            var pdecls = dm.arenas.decls.decl_ids_view(fsig.param_decls)
            for pi in range(len(pdecls)):
                if pi < len(slot_res.sub_vals) and (
                    pi >= len(slot_res.slot_filled) or slot_res.slot_filled[pi]
                ):
                    ctx.bind_decl(pdecls[pi], slot_res.sub_vals[pi])
                    var p_sym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
                    if p_sym != 0:
                        ctx.bind_local(p_sym, slot_res.sub_vals[pi])
            var wres = _discharge_fn_where_constraints_checked[H](
                fd,
                fsig,
                p_span,
                slot_res.sub_vals,
                slot_res.all_concrete and enclosing_struct_concrete,
                dm,
                diag,
                ctx,
                cf_ctx,
                call_span,
                slot_res.slot_filled,
                enclosing_struct_vals=enclosing_struct_vals,
            )
            if wres[0]:
                cand_ok = False
                cand_where_proved = False
            else:
                cand_where_proved = wres[1]
            # If Phase 2 replaced a complex AST `where` clause (e.g. `mode != Mode.Eager`)
            # with a placeholder `make_bool(True)`, evaluate the real AST condition here
            # with all parameter slots bound in `ctx`.
            if cand_ok and fe.source_kind == DeclOriginSource.mojo_source:
                var wc_view = dm.arenas.decls.constraints_view(
                    fsig.where_constraints
                )
                var has_placeholder_true = False
                for wci in range(len(wc_view)):
                    var wcid = wc_view[wci]
                    if dm.arenas.constraints.is_valid_id(wcid):
                        var wprop = dm.arenas.constraints.get(wcid).proposition
                        if case .some(wb) = dm.arenas.param_exprs._as_bool_val(
                            wprop
                        ):
                            if wb:
                                has_placeholder_true = True
                                break
                if has_placeholder_true:
                    if case .some(f_aref) = dm.decl_ast_ref.find(fd):
                        var f_fid = f_aref[0]
                        var f_sid = f_aref[1]
                        if dm.files.has_file(f_fid):
                            var f_ast_idx = dm.files.entries[
                                Int(f_fid.raw)
                            ].ast_idx
                            if f_ast_idx != 0xFFFF_FFFF and Int(
                                f_ast_idx
                            ) < len(dm.files.asts):
                                if case .def_decl(fd_idx) = (
                                    dm.files.asts[Int(f_ast_idx)]
                                    .get_stmt(f_sid)
                                    .kind
                                ):
                                    var dd_w = dm.files.asts[
                                        Int(f_ast_idx)
                                    ].get_def_decl(fd_idx)
                                    var ac_v = dm.files.asts[
                                        Int(f_ast_idx)
                                    ].view_constraints(dd_w.sig.where_clauses)
                                    var ac_conds = List[ExprId](
                                        capacity=len(ac_v)
                                    )
                                    for aci in range(len(ac_v)):
                                        ac_conds.append(ac_v[aci].condition)
                                    var w_scope = (
                                        fsig.members_scope if fsig.members_scope.is_valid() else fe.scope
                                    )
                                    for aci in range(len(ac_conds)):
                                        var cond_u = dm.files.asts[
                                            Int(f_ast_idx)
                                        ].unwrap_parens(ac_conds[aci])
                                        if not cond_u.is_valid():
                                            continue
                                        if case .bool_lit(bl_v) = (
                                            dm.files.asts[Int(f_ast_idx)]
                                            .get_expr(cond_u)
                                            .kind
                                        ):
                                            if bl_v:
                                                continue
                                        var ev_w = H.eval_comptime_ast_expr(
                                            f_fid,
                                            f_ast_idx,
                                            cond_u,
                                            w_scope,
                                            dm,
                                            diag,
                                            ctx,
                                            cf_ctx,
                                            require_comptime=True,
                                        )
                                        if (
                                            ev_w.kind
                                            != EvalOutcomeKind.error_poisoned
                                        ):
                                            var ev_b_opt = Optional[Bool](None)
                                            if case .bool_val(bv_w) = (
                                                ev_w.value
                                            ):
                                                ev_b_opt = bv_w
                                            elif case .struct_val(
                                                _, bfsp_w
                                            ) = ev_w.value:
                                                var bf_w = dm.arenas.param_exprs._snapshot_args(
                                                    bfsp_w
                                                )
                                                if (
                                                    len(bf_w) == 1
                                                    and bf_w[0].is_valid()
                                                    and Int(bf_w[0].raw)
                                                    < len(
                                                        dm.arenas.param_exprs.nodes
                                                    )
                                                ):
                                                    if case .value(
                                                        .bool_val(bv_w2)
                                                    ) = dm.arenas.param_exprs.nodes[
                                                        Int(bf_w[0].raw)
                                                    ]:
                                                        ev_b_opt = bv_w2
                                            if case .some(ev_b) = ev_b_opt:
                                                if not ev_b:
                                                    cand_ok = False
                                                    cand_where_proved = False
                                                    break
                                            else:
                                                cand_where_proved = False
                                        else:
                                            cand_where_proved = False
            ctx.pop_frame(wfdepth)
            ctx.pop_frame(struct_fdepth)
            ctx.pop_assumption_scope(wguard)
        ctx.discard_speculative_diags(tok, diag)
        ctx.end_speculative_diags(tok, diag, commit=False)
        if cand_ok:
            seen_viable.add(fd)
            viable.append(fd)
            if cand_where_proved:
                proved_viable.append(fd)
            if not (slot_res.all_concrete and enclosing_struct_concrete):
                all_viable_concrete = False
    if len(viable) == 1:
        return (viable[0], None)
    # R1-GAP-2: Concrete runtime parameter specialization strictly beats generic
    # `T` (e.g. `pick[N, T](x: Int)` beats `pick[N, T](x: T)` on `pick[5, Int](10)`).
    if len(proved_viable) > 1 and all_viable_concrete and call_arg_count > 0:
        var spec_winner = DeclId.INVALID
        var spec_winner_count = 0
        for wi in range(len(proved_viable)):
            var beats_all = True
            for wj in range(len(proved_viable)):
                if wi == wj:
                    continue
                if not _fn_is_strictly_more_specific_ct(
                    proved_viable[wi], proved_viable[wj], sub_vals, dm
                ):
                    beats_all = False
                    break
            if beats_all:
                spec_winner = proved_viable[wi]
                spec_winner_count += 1
        if spec_winner_count == 1 and spec_winner.is_valid():
            return (spec_winner, None)
    if len(proved_viable) > 1 and emit_ambiguous and all_viable_concrete:
        var is_truly_ambig = call_arg_count == 0
        if not is_truly_ambig:
            for vi in range(len(proved_viable)):
                for vj in range(vi + 1, len(proved_viable)):
                    if (
                        _fn_runtime_arg_types_eq(
                            proved_viable[vi], proved_viable[vj], sub_vals, dm
                        )
                        and not _fn_is_strictly_more_specific_ct(
                            proved_viable[vi], proved_viable[vj], sub_vals, dm
                        )
                        and not _fn_is_strictly_more_specific_ct(
                            proved_viable[vj], proved_viable[vi], sub_vals, dm
                        )
                    ):
                        is_truly_ambig = True
                        break
                if is_truly_ambig:
                    break
        if is_truly_ambig:
            var fn_nm = String(
                dm.arenas.interner.resolve_ref(
                    dm.arenas.decls.get_entry(proved_viable[0]).name_sym
                )
            )
            var amb_did = ctx._emit_diag(
                diag,
                "ambiguous-overload",
                call_span,
                String("ambiguous call to '", fn_nm, "'"),
            )
            return (None, amb_did)
    if len(viable) == 0 and fallback_first_on_all_fail:
        return (cands[0], None)
    return (None, None)


def _enclosing_spec_key(
    fd: DeclId, ctx: EvalContext, dm: DeclMaterializer
) -> String:
    if len(ctx.frames) <= 1 or not dm.arenas.decls.is_valid_id(fd):
        return String("")
    # Only bindings declared inside a lexical ancestor of `fd` (an enclosing
    # function or enclosing generic container) can be captured by `fd`.
    # Including unrelated dynamic callers' parameter bindings defeats
    # `checked_fn_specs` memoization across generic call graphs.
    var ancestors = Set[UInt32]()
    var cur = dm.arenas.decls.get_entry(fd).parent_decl
    var steps = 0
    while cur.is_valid() and dm.arenas.decls.is_valid_id(cur) and steps < 32:
        var ce = dm.arenas.decls.get_entry(cur).copy()
        if (
            ce.kind == DeclKind.file_module_decl
            or ce.kind == DeclKind.module_decl
            or ce.kind == DeclKind.package_decl
        ):
            break
        ancestors.add(cur.raw)
        cur = ce.parent_decl
        steps += 1
    if len(ancestors) == 0:
        return String("")
    var merged = Dict[UInt32, PValue]()
    for fi in range(1, len(ctx.frames)):
        for entry in ctx.frames[fi].decl_slots.items():
            var dk = entry.key
            if not dm.arenas.decls.is_valid_id(dk):
                continue
            var dp = dm.arenas.decls.get_entry(dk).parent_decl
            if dp.is_valid() and dp.raw in ancestors:
                merged[dk.raw] = entry.value
    if len(merged) == 0:
        return String("")
    var keys = List[UInt32](capacity=len(merged))
    for k in merged.keys():
        keys.append(k)
    for i in range(1, len(keys)):
        var key = keys[i]
        var j = i
        while j > 0 and keys[j - 1] > key:
            keys[j] = keys[j - 1]
            j -= 1
        keys[j] = key
    var out = String("|env=[")
    for i in range(len(keys)):
        if i > 0:
            out += ","
        var k = keys[i]
        if case .some(mv) = merged.find(k):
            out += String(k) + "=" + _pvalue_spec_key(mv, dm)
    return out + "]"


def _effective_fn_arg_type(
    arg_spec: FnParamSpec,
    fn_entry: DeclEntry,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    enclosing_struct_vals: List[PValue],
) -> TypeId:
    var is_ref = False
    var ref_oid = OriginId.INVALID
    var ref_mut: UInt32 = 0
    var base_tid = arg_spec.type_id
    if base_tid.is_valid():
        var bt = dm.arenas.types.resolve_canonical(base_tid)
        if bt.is_valid() and Int(bt.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(inner_t, oid, rmut) = dm.arenas.types.get(
                bt
            ).kind:
                is_ref = True
                ref_oid = oid
                ref_mut = rmut
                base_tid = inner_t
    if (
        base_tid == dm.arenas.types.type_type()
        and arg_spec.name_sym != 0
        and dm.arenas.interner.resolve_ref(arg_spec.name_sym) == "self"
        and dm.arenas.decls.is_valid_id(fn_entry.parent_decl)
    ):
        var p_decl = _unwrap_import_decl(
            dm, diag, fn_entry.parent_decl, fn_entry.span
        )
        if dm.arenas.decls.is_valid_id(p_decl):
            var pe_kind = dm.arenas.decls.get_entry(p_decl).kind
            if (
                pe_kind == DeclKind.struct_decl
                or pe_kind == DeclKind.enum_decl
                or pe_kind == DeclKind.union_decl
            ):
                var st_tid = TypeId.INVALID
                if len(enclosing_struct_vals) > 0:
                    var sp_pes = List[ParamExprId](
                        capacity=len(enclosing_struct_vals)
                    )
                    for si in range(len(enclosing_struct_vals)):
                        sp_pes.append(
                            _pvalue_to_param_expr(
                                dm.arenas.param_exprs, enclosing_struct_vals[si]
                            )
                        )
                    var pspan = dm.arenas.types.intern_param_slice(
                        ImmSpan(sp_pes)
                    )
                    st_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(p_decl, pspan)
                    )
                elif dm.arenas.decls.has_signature(p_decl):
                    var psig = dm.arenas.decls.get_signature(p_decl).copy()
                    if psig.type_id.is_valid():
                        st_tid = dm._unwrap_meta_type_id(psig.type_id)
                if (
                    not st_tid.is_valid()
                    or st_tid == dm.arenas.types.type_type()
                ):
                    st_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(p_decl, SliceSpan.EMPTY)
                    )
                if is_ref:
                    return dm.arenas.types.intern(
                        TypeKind.ref_type(st_tid, ref_oid, ref_mut)
                    )
                return st_tid
    return arg_spec.type_id


@fieldwise_init
struct _ResolvedAttrCallee(Copyable, Movable):
    var matched: Bool
    var fn_hits: List[DeclId]
    var struct_pdecls: List[DeclId]
    var struct_sub_vals: List[PValue]
    var struct_all_concrete: Bool
    var struct_spec_key: String
    var receiver_is_instance: Bool
    var err_diag: Optional[DiagId]

    @staticmethod
    def unmatched() -> Self:
        return Self(
            False,
            List[DeclId](),
            List[DeclId](),
            List[PValue](),
            True,
            String(""),
            False,
            None,
        )


def _resolve_attr_callee[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    rec_e: ExprId,
    msym: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
    depth: Int = 0,
) -> _ResolvedAttrCallee:
    if depth > 32:
        return _ResolvedAttrCallee.unmatched()
    var rec_u = dm.files.asts[Int(ast_idx)].unwrap_parens(rec_e)
    if not rec_u.is_valid():
        return _ResolvedAttrCallee.unmatched()
    var rec_kind = dm.files.asts[Int(ast_idx)].get_expr(rec_u).kind
    var bt_opt: Optional[TypeId] = None
    var mod_decl_opt: Optional[DeclId] = None
    var receiver_is_instance = False

    if case .decl_ref(rsym, _) = rec_kind:
        var rsym_u: UInt32 = rsym
        var rk_std = StdSymbols.classify_sym(rsym_u, dm.arenas.interner)[0]
        if (
            rk_std == StdSymbolKind.type_list
            or rk_std == StdSymbolKind.parameter_list
            or rk_std == StdSymbolKind.compilation_target
        ):
            return _ResolvedAttrCallee.unmatched()
        if not ctx.lookup_local(rsym_u):
            if case .some(rt_tid) = cf_ctx.exec.runtime_arg_types.find(rsym_u):
                var rct = dm.arenas.types.resolve_canonical(rt_tid)
                if rct.is_valid() and Int(rct.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(inner_rt, _, _) = (
                        dm.arenas.types.get(rct).kind
                    ):
                        rct = dm.arenas.types.resolve_canonical(inner_rt)
                if (
                    rsym_u == StringInterner.SYM_SELF
                    and rct == dm.arenas.types.type_type()
                ):
                    var shits = dm.arenas.scopes.lookup_lexical(
                        scope, StringInterner.SYM_SELF_TYPE
                    )
                    if len(shits) > 0:
                        var sd_self = _unwrap_import_decl(
                            dm, diag, shits[0], eff_site
                        )
                        if dm.arenas.decls.is_valid_id(sd_self):
                            if not dm.arenas.decls.has_signature(sd_self):
                                try:
                                    _ = dm.resolve_decl_signature(
                                        diag, sd_self, eff_site
                                    )
                                except:
                                    pass
                            if dm.arenas.decls.has_signature(sd_self):
                                var stid = dm._unwrap_meta_type_id(
                                    dm.arenas.decls.get_signature(
                                        sd_self
                                    ).type_id
                                )
                                if stid.is_valid():
                                    rct = dm.arenas.types.resolve_canonical(
                                        stid
                                    )
                bt_opt = rct
                receiver_is_instance = True
            elif rsym_u in cf_ctx.exec.runtime_arg_syms:
                var rhits = _lookup_lexical_cf(dm, cf_ctx, scope, rsym_u)
                if len(rhits) > 0 and dm.arenas.decls.has_signature(rhits[0]):
                    var rsig_tid = dm.arenas.decls.get_signature(
                        rhits[0]
                    ).type_id
                    if rsig_tid.is_valid():
                        var rct = dm.arenas.types.resolve_canonical(rsig_tid)
                        if rct.is_valid() and Int(rct.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(_, _) = dm.arenas.types.get(
                                rct
                            ).kind:
                                bt_opt = rct
                                receiver_is_instance = True
                if not bt_opt:
                    return _ResolvedAttrCallee.unmatched()
            else:
                var rhits_v = _lookup_lexical_cf(dm, cf_ctx, scope, rsym_u)
                if len(rhits_v) > 0:
                    var rvd = _unwrap_import_decl(
                        dm, diag, rhits_v[0], eff_site
                    )
                    if dm.arenas.decls.is_valid_id(rvd):
                        var rvk = dm.arenas.decls.get_entry(rvd).kind
                        if rvk == DeclKind.var_decl:
                            receiver_is_instance = True
                            if dm.arenas.decls.has_signature(rvd):
                                var rvt = dm.arenas.decls.get_signature(
                                    rvd
                                ).type_id
                                var rvct = _unwrap_ref_and_canon(rvt, dm)
                                if rvct.is_valid() and Int(rvct.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .struct_type(_, _) = (
                                        dm.arenas.types.get(rvct).kind
                                    ):
                                        bt_opt = rvct
                        elif (
                            rvk == DeclKind.param_decl
                            and dm.arenas.decls.has_signature(rvd)
                        ):
                            var rpt = dm.arenas.decls.get_signature(rvd).type_id
                            var rpct = _unwrap_ref_and_canon(rpt, dm)
                            if rpct.is_valid() and Int(rpct.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(rp_sd_r, _) = (
                                    dm.arenas.types.get(rpct).kind
                                ):
                                    var rp_sd_u = _unwrap_import_decl(
                                        dm, diag, rp_sd_r, eff_site
                                    )
                                    var rp_is_vl = (
                                        dm.arenas.std_symbols.is_kind(
                                            rp_sd_u, StdSymbolKind.type_list
                                        )
                                        or dm.arenas.std_symbols.is_kind(
                                            rp_sd_u,
                                            StdSymbolKind.parameter_list,
                                        )
                                        or (
                                            dm.arenas.decls.is_valid_id(rp_sd_u)
                                            and StdSymbols.is_variadic_list_kind(
                                                StdSymbols.classify_sym(
                                                    dm.arenas.decls.get_entry(
                                                        rp_sd_u
                                                    ).name_sym,
                                                    dm.arenas.interner,
                                                )[0]
                                            )
                                        )
                                    )
                                    if not rp_is_vl:
                                        receiver_is_instance = True
                                        bt_opt = rpct
        else:
            if (
                rsym_u in cf_ctx.exec.runtime_arg_syms
                or rsym_u in cf_ctx.exec.runtime_arg_types
            ):
                receiver_is_instance = True
            var rhits_l = _lookup_lexical_cf(dm, cf_ctx, scope, rsym_u)
            if len(rhits_l) > 0:
                var rld = _unwrap_import_decl(dm, diag, rhits_l[0], eff_site)
                if dm.arenas.decls.is_valid_id(rld):
                    var rlk = dm.arenas.decls.get_entry(rld).kind
                    if rlk == DeclKind.var_decl:
                        receiver_is_instance = True
                    elif (
                        rlk == DeclKind.param_decl
                        and dm.arenas.decls.has_signature(rld)
                    ):
                        var rlt = dm.arenas.decls.get_signature(rld).type_id
                        var rlct = _unwrap_ref_and_canon(rlt, dm)
                        if rlct.is_valid() and Int(rlct.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(rl_sd_r, _) = (
                                dm.arenas.types.get(rlct).kind
                            ):
                                var rl_sd_u = _unwrap_import_decl(
                                    dm, diag, rl_sd_r, eff_site
                                )
                                var rl_is_vl = (
                                    dm.arenas.std_symbols.is_kind(
                                        rl_sd_u, StdSymbolKind.type_list
                                    )
                                    or dm.arenas.std_symbols.is_kind(
                                        rl_sd_u, StdSymbolKind.parameter_list
                                    )
                                    or (
                                        dm.arenas.decls.is_valid_id(rl_sd_u)
                                        and StdSymbols.is_variadic_list_kind(
                                            StdSymbols.classify_sym(
                                                dm.arenas.decls.get_entry(
                                                    rl_sd_u
                                                ).name_sym,
                                                dm.arenas.interner,
                                            )[0]
                                        )
                                    )
                                )
                                if not rl_is_vl:
                                    receiver_is_instance = True
                                    bt_opt = rlct
    elif case .subscript(rsbase, _) = rec_kind:
        var rsbu = dm.files.asts[Int(ast_idx)].unwrap_parens(rsbase)
        if rsbu.is_valid():
            if case .decl_ref(rsym, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(rsbu).kind
            ):
                if (
                    rsym == StringInterner.SYM_REFLECT
                    or StdSymbols.classify_sym(rsym, dm.arenas.interner)[0]
                    == StdSymbolKind.reflected
                ):
                    return _ResolvedAttrCallee.unmatched()
        if case .some(sub_tid) = _resolve_type_of_expr_impl[H](
            file_id,
            ast_idx,
            rec_u,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            eff_site,
            depth + 1,
        ):
            var c_sub_t = dm.arenas.types.resolve_canonical(sub_tid)
            if c_sub_t.is_valid() and Int(c_sub_t.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .meta_type(sub_in_t) = dm.arenas.types.get(
                    c_sub_t
                ).kind:
                    bt_opt = sub_in_t
                    receiver_is_instance = False
                else:
                    bt_opt = _unwrap_ref_and_canon(c_sub_t, dm)
                    receiver_is_instance = True
    elif case .if_else(_, _, _) = rec_kind:
        var br_if = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            rec_u,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        if br_if.kind != EvalOutcomeKind.error_poisoned:
            if case .type_val(bt) = br_if.value:
                bt_opt = bt
            elif case .singleton_val(bt) = br_if.value:
                bt_opt = bt
            elif case .struct_val(sv_tid, _) = br_if.value:
                bt_opt = sv_tid
                receiver_is_instance = True
        if not bt_opt:
            if case .some(itid) = _resolve_type_of_expr[H](
                file_id, ast_idx, rec_u, scope, dm, diag, ctx, cf_ctx, eff_site
            ):
                var c_itid = dm.arenas.types.resolve_canonical(itid)
                if c_itid.is_valid() and Int(c_itid.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(inner_t) = (
                        dm.arenas.types.get(c_itid).kind
                    ):
                        bt_opt = inner_t
                        receiver_is_instance = False
                    else:
                        bt_opt = _unwrap_ref_and_canon(c_itid, dm)
                        receiver_is_instance = True

    if not bt_opt:
        if case .call(ctor_callee, ctor_args_span) = rec_kind:
            var ccu = dm.files.asts[Int(ast_idx)].unwrap_parens(ctor_callee)
            var fn_target = ccu
            var c_sub_span = SliceSpan.EMPTY
            var c_has_sub = False
            if ccu.is_valid():
                if case .subscript(csb, cs_span) = (
                    dm.files.asts[Int(ast_idx)].get_expr(ccu).kind
                ):
                    fn_target = dm.files.asts[Int(ast_idx)].unwrap_parens(csb)
                    c_sub_span = cs_span
                    c_has_sub = True
            var skip_ctor_eval = False
            if fn_target.is_valid():
                var ft_kind = (
                    dm.files.asts[Int(ast_idx)].get_expr(fn_target).kind
                )
                if case .decl_ref(fsym, _) = ft_kind:
                    var fhits = _lookup_lexical_cf(dm, cf_ctx, scope, fsym)
                    for fhi in range(len(fhits)):
                        var fd = _unwrap_import_decl(
                            dm, diag, fhits[fhi], eff_site
                        )
                        if (
                            dm.arenas.decls.is_valid_id(fd)
                            and dm.arenas.decls.get_entry(fd).kind
                            == DeclKind.fn_decl
                        ):
                            if not dm.arenas.decls.has_signature(fd):
                                try:
                                    _ = dm.resolve_decl_signature(
                                        diag, fd, eff_site
                                    )
                                except:
                                    pass
                            if dm.arenas.decls.has_signature(fd):
                                var ftid = dm.arenas.types.resolve_canonical(
                                    dm.arenas.decls.get_signature(fd).type_id
                                )
                                if ftid.is_valid() and Int(ftid.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    var ret_tid = TypeId.INVALID
                                    if case .fn_type(_, _, rtid, _) = (
                                        dm.arenas.types.get(ftid).kind
                                    ):
                                        ret_tid = rtid
                                    elif case .generator_type(_, btid, _) = (
                                        dm.arenas.types.get(ftid).kind
                                    ):
                                        var bct = (
                                            dm.arenas.types.resolve_canonical(
                                                btid
                                            )
                                        )
                                        if bct.is_valid() and Int(
                                            bct.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .fn_type(_, _, rtid, _) = (
                                                dm.arenas.types.get(bct).kind
                                            ):
                                                ret_tid = rtid
                                    if ret_tid.is_valid():
                                        bt_opt = ret_tid
                                        receiver_is_instance = True
                                        break
                elif case .attr_ref(c_rec, c_msym, _) = ft_kind:
                    var c_rec_u = dm.files.asts[Int(ast_idx)].unwrap_parens(
                        c_rec
                    )
                    if c_rec_u.is_valid():
                        var c_rec_k = (
                            dm.files.asts[Int(ast_idx)].get_expr(c_rec_u).kind
                        )
                        if case .call(_, _) | .if_else(_, _, _) = c_rec_k:
                            skip_ctor_eval = True
                    var c_res = _resolve_attr_callee[H](
                        file_id,
                        ast_idx,
                        c_rec,
                        c_msym,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        eff_site,
                        depth + 1,
                    )
                    if c_res.matched and not c_res.err_diag:
                        var c_sub_vals = List[PValue]()
                        var c_sub_kws = List[UInt32]()
                        if c_has_sub:
                            var cs_view = dm.files.asts[
                                Int(ast_idx)
                            ].view_call_args(c_sub_span)
                            var c_sub_exprs = List[ExprId](
                                capacity=len(cs_view)
                            )
                            for csi in range(len(cs_view)):
                                c_sub_kws.append(cs_view[csi].keyword_sym)
                                c_sub_exprs.append(cs_view[csi].value)
                            for csi in range(len(c_sub_exprs)):
                                var csr = H.eval_comptime_ast_expr(
                                    file_id,
                                    ast_idx,
                                    c_sub_exprs[csi],
                                    scope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    require_comptime=False,
                                    is_unevaluated=True,
                                )
                                c_sub_vals.append(csr.value)
                        var n_c_args = len(
                            dm.files.asts[Int(ast_idx)].view_call_args(
                                ctor_args_span
                            )
                        )
                        if case .some(cand_fd) = _select_fn_candidate(
                            c_res.fn_hits,
                            len(c_sub_vals),
                            c_sub_kws,
                            n_c_args,
                            dm,
                            diag,
                            eff_site,
                            receiver_is_instance=c_res.receiver_is_instance,
                        ):
                            var ret_tid = _extract_fn_ret_type_for_type_of(
                                cand_fd,
                                c_sub_vals,
                                c_res.struct_sub_vals,
                                c_res.struct_all_concrete,
                                dm,
                                diag,
                                ctx,
                                eff_site,
                            )
                            if ret_tid.is_valid():
                                bt_opt = ret_tid
                                receiver_is_instance = True
            if not bt_opt and not skip_ctor_eval:
                var ctor_sp_tok = ctx.begin_speculative_diags()
                var cr = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    ctor_callee,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=True,
                )
                ctx.discard_speculative_diags(ctor_sp_tok, diag)
                ctx.end_speculative_diags(ctor_sp_tok, diag, commit=False)
                if cr.kind != EvalOutcomeKind.error_poisoned:
                    var ct_opt: Optional[TypeId] = None
                    if case .type_val(ct) = cr.value:
                        ct_opt = ct
                    elif case .singleton_val(ct) = cr.value:
                        ct_opt = ct
                    if ct_opt:
                        var ctid = dm.arenas.types.resolve_canonical(
                            ct_opt.value()
                        )
                        if ctid.is_valid() and Int(ctid.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(_, _) = dm.arenas.types.get(
                                ctid
                            ).kind:
                                bt_opt = ctid
                                receiver_is_instance = True
            if not bt_opt:
                return _ResolvedAttrCallee.unmatched()

    if not bt_opt:
        var br = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            rec_e,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        if br.kind == EvalOutcomeKind.error_poisoned:
            return _ResolvedAttrCallee(
                False,
                List[DeclId](),
                List[DeclId](),
                List[PValue](),
                True,
                String(""),
                False,
                _eval_diag_id(br),
            )
        if case .type_val(bt) = br.value:
            bt_opt = bt
        elif case .singleton_val(bt) = br.value:
            bt_opt = bt
        elif case .struct_val(sv_tid, _) = br.value:
            bt_opt = sv_tid
            receiver_is_instance = True
        elif case .mem_ref_val(_, mr_tid) = br.value:
            if mr_tid.is_valid():
                bt_opt = _unwrap_ref_and_canon(mr_tid, dm)
                receiver_is_instance = True
        elif case .symbolic_param_expr(spe) = br.value:
            if case .some(rt_info) = cf_ctx.exec.runtime_expr_types.find(spe):
                if rt_info[1].is_valid():
                    bt_opt = _unwrap_ref_and_canon(rt_info[1], dm)
                    receiver_is_instance = True
            elif spe.is_valid() and Int(spe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .param_decl_ref(md_raw, _) = (
                    dm.arenas.param_exprs.nodes[Int(spe.raw)]
                ):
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

    if not bt_opt and not mod_decl_opt:
        if case .attr_ref(_, _, _) = rec_kind:
            if case .some(attr_tid) = _resolve_type_of_expr_impl[H](
                file_id,
                ast_idx,
                rec_u,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                depth + 1,
            ):
                var c_at = dm.arenas.types.resolve_canonical(attr_tid)
                if c_at.is_valid() and Int(c_at.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(at_in) = dm.arenas.types.get(c_at).kind:
                        bt_opt = at_in
                        receiver_is_instance = False
                    else:
                        bt_opt = _unwrap_ref_and_canon(c_at, dm)
                        receiver_is_instance = True

    if mod_decl_opt:
        var mod_d = mod_decl_opt.value()
        try:
            _ = dm.resolve_decl_signature(diag, mod_d, eff_site)
        except err:
            return _ResolvedAttrCallee(
                False,
                List[DeclId](),
                List[DeclId](),
                List[PValue](),
                True,
                String(""),
                False,
                ctx._emit_diag(
                    diag,
                    "decl-materialization-error",
                    eff_site,
                    String(err),
                ),
            )
        var mhits: List[DeclId]
        try:
            mhits = lookup_module_member_in_comptime(
                dm, diag, scope, mod_d, msym, eff_site
            )
        except err:
            return _ResolvedAttrCallee(
                False,
                List[DeclId](),
                List[DeclId](),
                List[PValue](),
                True,
                String(""),
                False,
                ctx._emit_diag(
                    diag,
                    "decl-materialization-error",
                    eff_site,
                    String(err),
                ),
            )
        var fn_hits = List[DeclId]()
        for mi in range(len(mhits)):
            var md = _unwrap_import_decl(dm, diag, mhits[mi], eff_site)
            if dm.arenas.decls.is_valid_id(md):
                if dm.arenas.decls.get_entry(md).kind == DeclKind.fn_decl:
                    fn_hits.append(md)
        if len(fn_hits) > 0:
            return _ResolvedAttrCallee(
                True,
                fn_hits^,
                List[DeclId](),
                List[PValue](),
                True,
                String(""),
                False,
                None,
            )
        return _ResolvedAttrCallee.unmatched()

    if not bt_opt:
        return _ResolvedAttrCallee.unmatched()
    var ct = dm.arenas.types.resolve_canonical(bt_opt.value())
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return _ResolvedAttrCallee.unmatched()
    if case .struct_type(sd_raw, pspan) = dm.arenas.types.get(ct).kind:
        var st_sd = sd_raw
        var st_pspan = pspan
        var sd = _unwrap_import_decl(dm, diag, st_sd, eff_site)
        if not dm.arenas.decls.is_valid_id(sd):
            return _ResolvedAttrCallee.unmatched()
        try:
            _ = dm.resolve_decl_signature(diag, sd, eff_site)
            _ = dm.materialize_decl_body(diag, sd, eff_site)
        except err:
            return _ResolvedAttrCallee(
                False,
                List[DeclId](),
                List[DeclId](),
                List[PValue](),
                True,
                String(""),
                False,
                ctx._emit_diag(
                    diag,
                    "decl-materialization-error",
                    eff_site,
                    String(err),
                ),
            )
        if not dm.arenas.decls.has_signature(sd):
            return _ResolvedAttrCallee.unmatched()
        var ssig = dm.arenas.decls.get_signature(sd).copy()
        var mscope = ssig.members_scope
        if not mscope.is_valid():
            return _ResolvedAttrCallee.unmatched()
        var mhits = dm.arenas.scopes.lookup_local(mscope, msym)
        if len(mhits) == 0:
            try:
                mhits = dm.lookup_in_scope_with_wildcards(
                    diag, mscope, msym, eff_site
                )
            except err:
                return _ResolvedAttrCallee(
                    False,
                    List[DeclId](),
                    List[DeclId](),
                    List[PValue](),
                    True,
                    String(""),
                    False,
                    ctx._emit_diag(
                        diag,
                        "decl-materialization-error",
                        eff_site,
                        String(err),
                    ),
                )
        var fn_hits = List[DeclId]()
        var seen_fns = Set[DeclId]()
        for mi in range(len(mhits)):
            var md = _unwrap_import_decl(dm, diag, mhits[mi], eff_site)
            if dm.arenas.decls.is_valid_id(md):
                if dm.arenas.decls.get_entry(md).kind == DeclKind.fn_decl:
                    if md not in seen_fns:
                        seen_fns.add(md)
                        fn_hits.append(md)
        var had_direct_fns = len(fn_hits) > 0
        if (
            not had_direct_fns or msym != StringInterner.SYM_INIT
        ) and not ssig.conformances.is_empty():
            var direct_param_counts = Set[Int]()
            if had_direct_fns:
                for fi in range(len(fn_hits)):
                    var dfd = fn_hits[fi]
                    if not dm.arenas.decls.has_signature(dfd):
                        try:
                            _ = dm.resolve_decl_signature(diag, dfd, eff_site)
                        except:
                            pass
                    if dm.arenas.decls.has_signature(dfd):
                        var dps = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_signature(dfd).param_decls
                        )
                        direct_param_counts.add(len(dps))
            var c_specs = dm.arenas.decls.conformance_specs_view(
                ssig.conformances
            )
            var all_ctrefs = List[TraitRefId]()
            var seen_ctrefs = Set[TraitRefId]()
            for ci in range(len(c_specs)):
                if c_specs[ci].is_negated:
                    continue
                var tr = c_specs[ci].trait_ref
                if tr.is_valid() and Int(tr.raw) < Int(
                    dm.arenas.traits.count()
                ):
                    if tr not in seen_ctrefs:
                        seen_ctrefs.add(tr)
                        all_ctrefs.append(tr)
                    var ancs = dm.arenas.traits.snapshot_canonical_ancestors(tr)
                    for ai in range(len(ancs)):
                        if ancs[ai] not in seen_ctrefs:
                            seen_ctrefs.add(ancs[ai])
                            all_ctrefs.append(ancs[ai])
            for ci in range(len(all_ctrefs)):
                var tr = all_ctrefs[ci]
                if not tr.is_valid() or Int(tr.raw) >= Int(
                    dm.arenas.traits.count()
                ):
                    continue
                var td = _unwrap_import_decl(
                    dm, diag, dm.arenas.traits.get(tr).decl, eff_site
                )
                if not dm.arenas.decls.is_valid_id(td):
                    continue
                try:
                    _ = dm.resolve_decl_signature(diag, td, eff_site)
                    _ = dm.materialize_decl_body(diag, td, eff_site)
                except:
                    continue
                if not dm.arenas.decls.has_signature(td):
                    continue
                var tmscope = dm.arenas.decls.get_signature(td).members_scope
                if not tmscope.is_valid():
                    continue
                var tmhits = dm.arenas.scopes.lookup_local(tmscope, msym)
                for mi in range(len(tmhits)):
                    var md = _unwrap_import_decl(dm, diag, tmhits[mi], eff_site)
                    if dm.arenas.decls.is_valid_id(md):
                        if (
                            dm.arenas.decls.get_entry(md).kind
                            == DeclKind.fn_decl
                            and md not in seen_fns
                        ):
                            if had_direct_fns:
                                if not dm.arenas.decls.has_signature(md):
                                    try:
                                        _ = dm.resolve_decl_signature(
                                            diag, md, eff_site
                                        )
                                    except:
                                        pass
                                if dm.arenas.decls.has_signature(md):
                                    var md_pc = len(
                                        dm.arenas.decls.decl_ids_view(
                                            dm.arenas.decls.get_signature(
                                                md
                                            ).param_decls
                                        )
                                    )
                                    if md_pc in direct_param_counts:
                                        continue
                                    direct_param_counts.add(md_pc)
                            seen_fns.add(md)
                            fn_hits.append(md)
        if len(fn_hits) == 0:
            return _ResolvedAttrCallee.unmatched()
        var sp_res = _resolve_struct_type_params[H](
            sd, st_pspan, dm, diag, ctx, cf_ctx, eff_site
        )
        return _ResolvedAttrCallee(
            True,
            fn_hits^,
            sp_res.pdecls.copy(),
            sp_res.sub_vals.copy(),
            sp_res.all_concrete,
            sp_res.spec_key.copy(),
            receiver_is_instance,
            None,
        )

    # Support trait-constrained parameter or trait receivers (`def f[U: T](u: U): u.ok()`)
    var trait_bound_tid = ct
    if case .param_decl_type(pd_raw) = dm.arenas.types.get(ct).kind:
        var pd = pd_raw
        if dm.arenas.decls.is_valid_id(pd):
            if not dm.arenas.decls.has_signature(pd):
                try:
                    _ = dm.resolve_decl_signature(diag, pd, eff_site)
                except:
                    pass
            if dm.arenas.decls.has_signature(pd):
                trait_bound_tid = dm.arenas.types.resolve_canonical(
                    dm.arenas.decls.get_signature(pd).type_id
                )
    if trait_bound_tid.is_valid() and Int(trait_bound_tid.raw) < Int(
        dm.arenas.types.count()
    ):
        if case .meta_type(inner_tb) = dm.arenas.types.get(
            trait_bound_tid
        ).kind:
            trait_bound_tid = dm.arenas.types.resolve_canonical(inner_tb)
    var trait_refs = List[TraitRefId]()
    if trait_bound_tid.is_valid() and Int(trait_bound_tid.raw) < Int(
        dm.arenas.types.count()
    ):
        match dm.arenas.types.get(trait_bound_tid).kind:
            case .trait_type(tref):
                trait_refs.append(tref)
            case .trait_intersection(tspan):
                var tv = dm.arenas.types.trait_ref_slice_view(tspan)
                for ti in range(len(tv)):
                    trait_refs.append(tv[ti])
            case _:
                pass
    if len(trait_refs) > 0:
        var all_trefs = List[TraitRefId]()
        var seen_trefs = Set[TraitRefId]()
        for ti in range(len(trait_refs)):
            var tr = trait_refs[ti]
            if tr.is_valid() and Int(tr.raw) < Int(dm.arenas.traits.count()):
                if tr not in seen_trefs:
                    seen_trefs.add(tr)
                    all_trefs.append(tr)
                var ancs = dm.arenas.traits.snapshot_canonical_ancestors(tr)
                for ai in range(len(ancs)):
                    if ancs[ai] not in seen_trefs:
                        seen_trefs.add(ancs[ai])
                        all_trefs.append(ancs[ai])
        var fn_hits = List[DeclId]()
        for ti in range(len(all_trefs)):
            var tr = all_trefs[ti]
            if not tr.is_valid() or Int(tr.raw) >= Int(
                dm.arenas.traits.count()
            ):
                continue
            var td = _unwrap_import_decl(
                dm, diag, dm.arenas.traits.get(tr).decl, eff_site
            )
            if not dm.arenas.decls.is_valid_id(td):
                continue
            try:
                _ = dm.resolve_decl_signature(diag, td, eff_site)
                _ = dm.materialize_decl_body(diag, td, eff_site)
            except:
                continue
            if not dm.arenas.decls.has_signature(td):
                continue
            var mscope = dm.arenas.decls.get_signature(td).members_scope
            if not mscope.is_valid():
                continue
            var mhits = dm.arenas.scopes.lookup_local(mscope, msym)
            for mi in range(len(mhits)):
                var md = _unwrap_import_decl(dm, diag, mhits[mi], eff_site)
                if dm.arenas.decls.is_valid_id(md):
                    if dm.arenas.decls.get_entry(md).kind == DeclKind.fn_decl:
                        fn_hits.append(md)
        if len(fn_hits) > 0:
            return _ResolvedAttrCallee(
                True,
                fn_hits^,
                List[DeclId](),
                List[PValue](),
                True,
                String(""),
                receiver_is_instance,
                None,
            )
    return _ResolvedAttrCallee.unmatched()


def _should_check_stmt_or_discard_mat(
    ast: FileAstArena, expr_id: ExprId
) -> Bool:
    var eu = ast.unwrap_parens(expr_id)
    if not eu.is_valid():
        return False
    match ast.get_expr(eu).kind:
        case .decl_ref(_, _) | .attr_ref(_, _, _) | .discard_lit():
            return False
        case .unary_op(uop, _):
            if uop == AstUnaryOp.comptime_expr:
                return False
            return True
        case .binary_op(bop, _, _):
            if _is_assign_or_aug_op(bop):
                return False
            return True
        case _:
            return True


def _decl_is_alias_cf(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cf_ctx: ComptimeCFContext,
    scope: ScopeId,
    sym: UInt32,
    span: FileSpan,
) -> Bool:
    var hits = _lookup_lexical_cf(dm, cf_ctx, scope, sym)
    if len(hits) == 0:
        return False
    var d = _unwrap_import_decl(dm, diag, hits[0], span)
    if dm.arenas.decls.is_valid_id(d):
        var dk = dm.arenas.decls.get_entry(d).kind
        return dk == DeclKind.alias_decl or dk == DeclKind.param_decl
    return False


def _resolve_expr_type_for_mat[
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
    allow_type_expr: Bool = False,
) -> Optional[TypeId]:
    if depth > 16 or not expr_id.is_valid():
        return None
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return None
    var ekind = dm.files.asts[Int(ast_idx)].get_expr(eu).kind
    match ekind:
        case .unary_op(uop, inner):
            if (
                uop == AstUnaryOp.comptime_expr
                or uop == AstUnaryOp.transfer_caret
            ):
                return _resolve_expr_type_for_mat[H](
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
                    allow_type_expr=allow_type_expr,
                )
        case .decl_ref(sym, _):
            var sym_u: UInt32 = sym
            if case .some(lv) = ctx.lookup_local(sym_u):
                match lv:
                    case .struct_val(sv_t, _) | .enum_val(sv_t, _, _):
                        return sv_t
                    case .type_val(tv) | .singleton_val(tv):
                        if allow_type_expr:
                            return tv
                    case .symbolic_param_expr(spe):
                        if case .some(rt_info) = (
                            cf_ctx.exec.runtime_expr_types.find(spe)
                        ):
                            if rt_info[1].is_valid():
                                return _unwrap_ref_and_canon(rt_info[1], dm)
                        if spe.is_valid() and Int(spe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                                case .param_decl_ref(pd_m, pt):
                                    if (
                                        pt.is_valid()
                                        and pt != dm.arenas.types.type_type()
                                    ):
                                        var ptc_m = _unwrap_ref_and_canon(
                                            pt, dm
                                        )
                                        if pd_m in dm.variadic_param_decls:
                                            var already_pl = False
                                            if ptc_m.is_valid() and Int(
                                                ptc_m.raw
                                            ) < Int(dm.arenas.types.count()):
                                                if case .param_list_type(
                                                    _
                                                ) = dm.arenas.types.get(
                                                    ptc_m
                                                ).kind:
                                                    already_pl = True
                                            if not already_pl:
                                                return dm.arenas.types.intern(
                                                    TypeKind.param_list_type(
                                                        ptc_m
                                                    )
                                                )
                                        return ptc_m
                                case .apply(_, _, rtid):
                                    if (
                                        rtid.is_valid()
                                        and rtid != dm.arenas.types.type_type()
                                    ):
                                        return _unwrap_ref_and_canon(rtid, dm)
                                case _:
                                    pass
                    case _:
                        pass
            if case .some(rt_tid) = cf_ctx.exec.runtime_arg_types.find(sym_u):
                return _unwrap_ref_and_canon(rt_tid, dm)
            var hits = _lookup_lexical_cf(dm, cf_ctx, scope, sym_u)
            if len(hits) == 0:
                try:
                    hits = _lookup_with_wildcards_cf(
                        dm, diag, cf_ctx, scope, sym_u, span
                    )
                except:
                    hits = List[DeclId]()
            if len(hits) == 0:
                hits = dm.lookup_prelude_symbol(diag, sym_u)
            if len(hits) > 0:
                var d = _unwrap_import_decl(dm, diag, hits[0], span)
                if dm.arenas.decls.is_valid_id(d):
                    var de = dm.arenas.decls.get_entry(d).copy()
                    if de.kind == DeclKind.alias_decl:
                        var ar = H.eval_alias_decl_value(
                            d, dm, diag, ctx, cf_ctx, span
                        )
                        if ar.kind != EvalOutcomeKind.error_poisoned:
                            match ar.value:
                                case .struct_val(sv_t, _) | .enum_val(
                                    sv_t, _, _
                                ):
                                    return sv_t
                                case .type_val(tv) | .singleton_val(tv):
                                    if allow_type_expr:
                                        return tv
                                case _:
                                    pass
                        if case .some(aref) = dm.decl_ast_ref.get(d):
                            var afid = aref[0]
                            var asid = aref[1]
                            if dm.files.has_file(afid):
                                var aidx = dm.files.entries[
                                    Int(afid.raw)
                                ].ast_idx
                                if case .comptime_decl(cd_idx) = (
                                    dm.files.asts[Int(aidx)].get_stmt(asid).kind
                                ):
                                    var cd = dm.files.asts[
                                        Int(aidx)
                                    ].get_comptime_decl(cd_idx)
                                    if cd.type_ann.is_valid():
                                        var tr = H.eval_comptime_ast_expr(
                                            afid,
                                            aidx,
                                            cd.type_ann,
                                            de.scope,
                                            dm,
                                            diag,
                                            ctx,
                                            cf_ctx,
                                            require_comptime=False,
                                            is_unevaluated=True,
                                        )
                                        if (
                                            tr.kind
                                            != EvalOutcomeKind.error_poisoned
                                        ):
                                            if case .type_val(tv) = tr.value:
                                                return _unwrap_ref_and_canon(
                                                    tv, dm
                                                )
                                            elif case .singleton_val(tv) = (
                                                tr.value
                                            ):
                                                return _unwrap_ref_and_canon(
                                                    tv, dm
                                                )
                                    if cd.init_expr.is_valid():
                                        if case .some(it) = (
                                            _resolve_expr_type_for_mat[H](
                                                afid,
                                                aidx,
                                                cd.init_expr,
                                                de.scope,
                                                dm,
                                                diag,
                                                ctx,
                                                cf_ctx,
                                                span,
                                                depth + 1,
                                                allow_type_expr=allow_type_expr,
                                            )
                                        ):
                                            return it
                    elif de.kind == DeclKind.var_decl:
                        if not dm.arenas.decls.has_signature(
                            d
                        ) and not dm.active_decls.contains(d):
                            try:
                                _ = dm.resolve_decl_signature(diag, d, span)
                            except:
                                pass
                        if dm.arenas.decls.has_signature(d):
                            var vtid = dm.arenas.decls.get_signature(d).type_id
                            if (
                                vtid.is_valid()
                                and vtid != dm.arenas.types.type_type()
                            ):
                                return _unwrap_ref_and_canon(vtid, dm)
                        if case .some(vref) = dm.decl_ast_ref.get(d):
                            var vfid = vref[0]
                            var vsid = vref[1]
                            if dm.files.has_file(vfid):
                                var vidx = dm.files.entries[
                                    Int(vfid.raw)
                                ].ast_idx
                                if case .var_decl(_, _, type_ann, init_e, _) = (
                                    dm.files.asts[Int(vidx)].get_stmt(vsid).kind
                                ):
                                    var type_ann_c = type_ann
                                    var init_e_c = init_e
                                    if type_ann_c.is_valid():
                                        var tr = H.eval_comptime_ast_expr(
                                            vfid,
                                            vidx,
                                            type_ann_c,
                                            de.scope,
                                            dm,
                                            diag,
                                            ctx,
                                            cf_ctx,
                                            require_comptime=False,
                                            is_unevaluated=True,
                                        )
                                        if (
                                            tr.kind
                                            != EvalOutcomeKind.error_poisoned
                                        ):
                                            if case .type_val(tv) = tr.value:
                                                return _unwrap_ref_and_canon(
                                                    tv, dm
                                                )
                                            elif case .singleton_val(tv) = (
                                                tr.value
                                            ):
                                                return _unwrap_ref_and_canon(
                                                    tv, dm
                                                )
                                    if init_e_c.is_valid():
                                        if case .some(it) = (
                                            _resolve_expr_type_for_mat[H](
                                                vfid,
                                                vidx,
                                                init_e_c,
                                                de.scope,
                                                dm,
                                                diag,
                                                ctx,
                                                cf_ctx,
                                                span,
                                                depth + 1,
                                                allow_type_expr=False,
                                            )
                                        ):
                                            return it
                    elif de.kind == DeclKind.param_decl:
                        if not dm.arenas.decls.has_signature(
                            d
                        ) and not dm.active_decls.contains(d):
                            try:
                                _ = dm.resolve_decl_signature(diag, d, span)
                            except:
                                pass
                        if dm.arenas.decls.has_signature(d):
                            var ptid = dm.arenas.decls.get_signature(d).type_id
                            if (
                                ptid.is_valid()
                                and ptid != dm.arenas.types.type_type()
                            ):
                                return _unwrap_ref_and_canon(ptid, dm)
                    elif allow_type_expr and (
                        de.kind == DeclKind.struct_decl
                        or de.kind == DeclKind.enum_decl
                        or de.kind == DeclKind.union_decl
                    ):
                        return dm.arenas.types.intern(
                            TypeKind.struct_type(d, SliceSpan.EMPTY)
                        )
        case .attr_ref(inner_base, inner_msym, _):
            if case .some(btid) = _resolve_expr_type_for_mat[H](
                file_id,
                ast_idx,
                inner_base,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
                allow_type_expr=True,
            ):
                var ct = dm.arenas.types.resolve_canonical(btid)
                if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
                    if case .struct_type(sd_raw, pspan) = (
                        dm.arenas.types.get(ct).kind
                    ):
                        var st_pspan = pspan
                        var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
                        if dm.arenas.decls.is_valid_id(sd):
                            if not dm.arenas.decls.has_signature(
                                sd
                            ) and not dm.active_decls.contains(sd):
                                try:
                                    _ = dm.resolve_decl_signature(
                                        diag, sd, span
                                    )
                                except:
                                    pass
                            if not dm.arenas.decls.has_body(
                                sd
                            ) and not dm.active_decls.contains(sd):
                                try:
                                    _ = dm.materialize_decl_body(diag, sd, span)
                                except:
                                    pass
                            if dm.arenas.decls.has_signature(sd):
                                var mscope = dm.arenas.decls.get_signature(
                                    sd
                                ).members_scope
                                if mscope.is_valid():
                                    var mhits = dm.arenas.scopes.lookup_local(
                                        mscope, inner_msym
                                    )
                                    if len(mhits) == 0:
                                        try:
                                            mhits = dm.lookup_in_scope_with_wildcards(
                                                diag, mscope, inner_msym, span
                                            )
                                        except:
                                            mhits = List[DeclId]()
                                    if len(mhits) > 0:
                                        var md = _unwrap_import_decl(
                                            dm, diag, mhits[0], span
                                        )
                                        if dm.arenas.decls.is_valid_id(md):
                                            var mk = dm.arenas.decls.get_entry(
                                                md
                                            ).kind
                                            if mk == DeclKind.field_decl:
                                                if not dm.arenas.decls.has_signature(
                                                    md
                                                ):
                                                    try:
                                                        _ = dm.resolve_decl_signature(
                                                            diag, md, span
                                                        )
                                                    except:
                                                        pass
                                                if dm.arenas.decls.has_signature(
                                                    md
                                                ):
                                                    var raw_ft = dm.arenas.decls.get_signature(
                                                        md
                                                    ).type_id
                                                    return (
                                                        _substitute_field_type[
                                                            H
                                                        ](
                                                            raw_ft,
                                                            sd,
                                                            st_pspan,
                                                            dm,
                                                            diag,
                                                            ctx,
                                                            cf_ctx,
                                                            span,
                                                        )
                                                    )
        case .call(_, _) | .if_else(_, _, _):
            if case .some(ctid) = _resolve_type_of_expr[H](
                file_id, ast_idx, eu, scope, dm, diag, ctx, cf_ctx, span
            ):
                return _unwrap_ref_and_canon(ctid, dm)
        case _:
            pass

    var saved_steps_r = ctx.budget.steps_used
    var dtok = ctx.begin_speculative_diags()
    var br = H.eval_comptime_ast_expr(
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
    ctx.discard_speculative_diags(dtok, diag)
    ctx.end_speculative_diags(dtok, diag, commit=False)
    ctx.budget.steps_used = saved_steps_r
    if br.kind != EvalOutcomeKind.error_poisoned:
        match br.value:
            case .struct_val(sv_t, _) | .enum_val(sv_t, _, _):
                return sv_t
            case .type_val(tv) | .singleton_val(tv):
                if allow_type_expr:
                    return tv
            case .symbolic_param_expr(spe):
                if case .some(rt_info) = cf_ctx.exec.runtime_expr_types.find(
                    spe
                ):
                    if rt_info[1].is_valid():
                        return _unwrap_ref_and_canon(rt_info[1], dm)
                if spe.is_valid() and Int(spe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                        case .param_decl_ref(pd_m, pt):
                            if (
                                pt.is_valid()
                                and pt != dm.arenas.types.type_type()
                            ):
                                var ptc_m = _unwrap_ref_and_canon(pt, dm)
                                if pd_m in dm.variadic_param_decls:
                                    var already_pl = False
                                    if ptc_m.is_valid() and Int(
                                        ptc_m.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .param_list_type(_) = (
                                            dm.arenas.types.get(ptc_m).kind
                                        ):
                                            already_pl = True
                                    if not already_pl:
                                        return dm.arenas.types.intern(
                                            TypeKind.param_list_type(ptc_m)
                                        )
                                return ptc_m
                        case .apply(_, _, rtid):
                            if (
                                rtid.is_valid()
                                and rtid != dm.arenas.types.type_type()
                            ):
                                return _unwrap_ref_and_canon(rtid, dm)
                        case _:
                            pass
            case _:
                pass
    return None


def _origin_mutability_to_tribool(
    m: OriginMutability,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> TriBool:
    if depth > 8:
        return TriBool.unknown
    match m:
        case .mut():
            return TriBool.yes
        case .imm():
            return TriBool.no
        case .parametric(pid):
            if pid.is_valid():
                var ev = eval_param_expr_with_inliner(
                    pid,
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
                if ev.kind != EvalOutcomeKind.error_poisoned:
                    if case .bool_val(b) = ev.value:
                        return TriBool.yes if b else TriBool.no
                    elif case .int_val(iv, itid) = ev.value:
                        if itid.is_valid() and Int(itid.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .mlir_int_type(bw, _) = (
                                dm.arenas.types.get(itid).kind
                            ):
                                if bw == 1:
                                    return (
                                        TriBool.yes if iv != 0 else TriBool.no
                                    )
            return TriBool.unknown


def _is_call_resolved_to_staticmethod[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    callee_u: ExprId,
    call_arg_count: Int,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Bool:
    if not callee_u.is_valid():
        return False
    var ckind = dm.files.asts[Int(ast_idx)].get_expr(callee_u).kind
    var rec_e: ExprId
    var msym: UInt32
    var sarg_count = 0
    var sarg_kws = List[UInt32]()
    if case .attr_ref(re, ms, _) = ckind:
        rec_e = re
        msym = ms
    elif case .subscript(sb, sargs_span) = ckind:
        var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sb)
        if not sbu.is_valid():
            return False
        if case .attr_ref(re, ms, _) = (
            dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
        ):
            rec_e = re
            msym = ms
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sargs_span)
            sarg_count = len(sview)
            sarg_kws = List[UInt32](capacity=sarg_count)
            for si in range(sarg_count):
                sarg_kws.append(sview[si].keyword_sym)
        else:
            return False
    else:
        return False
    var sm_sp_tok = ctx.begin_speculative_diags()
    var resolved = _resolve_attr_callee[H](
        file_id, ast_idx, rec_e, msym, scope, dm, diag, ctx, cf_ctx, span
    )
    ctx.discard_speculative_diags(sm_sp_tok, diag)
    ctx.end_speculative_diags(sm_sp_tok, diag, commit=False)
    if not resolved.matched or resolved.err_diag:
        return False
    if case .some(cand_fd) = _select_fn_candidate(
        resolved.fn_hits,
        sarg_count,
        sarg_kws,
        call_arg_count,
        dm,
        diag,
        span,
        receiver_is_instance=resolved.receiver_is_instance,
    ):
        return _is_staticmethod_fn_decl(cand_fd, dm, diag, span)
    if len(resolved.fn_hits) > 0:
        for fhi in range(len(resolved.fn_hits)):
            if not _is_staticmethod_fn_decl(
                resolved.fn_hits[fhi], dm, diag, span
            ):
                return False
        return True
    return False


def _is_comptime_value_expr[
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
) -> Bool:
    if depth > 12 or not expr_id.is_valid():
        return False
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return False
    match dm.files.asts[Int(ast_idx)].get_expr(eu).kind:
        case .tuple_lit(_) | .list_lit(_):
            return True
        case .decl_ref(sym, _):
            var sym_id: UInt32 = sym
            if ctx.lookup_local(sym_id):
                return True
            if sym_id in cf_ctx.exec.runtime_arg_syms:
                return False
            var hits = _lookup_lexical_cf(dm, cf_ctx, scope, sym_id)
            if len(hits) == 0:
                try:
                    hits = _lookup_with_wildcards_cf(
                        dm, diag, cf_ctx, scope, sym_id, span
                    )
                except:
                    hits = List[DeclId]()
            if len(hits) > 0:
                var d = _unwrap_import_decl(dm, diag, hits[0], span)
                if (
                    dm.arenas.decls.is_valid_id(d)
                    and dm.arenas.decls.get_entry(d).kind == DeclKind.alias_decl
                ):
                    return True
            return False
        case .attr_ref(_, _, _) | .subscript(_, _):
            return _is_comptime_alias_attr_or_sub[H](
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
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.comptime_expr:
                return True
            if uop == AstUnaryOp.transfer_caret:
                return _is_comptime_value_expr[H](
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
            return False
        case _:
            return False


def _is_comptime_alias_attr_or_sub[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    cur: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
    allow_struct_param: Bool = False,
) -> Bool:
    if depth > 12 or not cur.is_valid():
        return False
    var ekind = dm.files.asts[Int(ast_idx)].get_expr(cur).kind
    if case .attr_ref(base_e, msym, _) = ekind:
        var bu0 = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
        if not bu0.is_valid():
            return False
        var bk0 = dm.files.asts[Int(ast_idx)].get_expr(bu0).kind
        var is_self0 = False
        if case .decl_ref(bsym0, _) = bk0:
            if bsym0 == StringInterner.SYM_SELF_TYPE:
                is_self0 = True
        elif case .self_type_lit() = bk0:
            is_self0 = True
        if is_self0:
            var mhits0 = dm.arenas.scopes.lookup_lexical(scope, msym)
            if len(mhits0) == 0:
                try:
                    mhits0 = dm.lookup_in_scope_with_wildcards(
                        diag, scope, msym, span
                    )
                except:
                    mhits0 = List[DeclId]()
            if len(mhits0) > 0:
                var md0 = _unwrap_import_decl(dm, diag, mhits0[0], span)
                if (
                    dm.arenas.decls.is_valid_id(md0)
                    and dm.arenas.decls.get_entry(md0).kind
                    == DeclKind.alias_decl
                ):
                    return True
            return False
        var bt_opt: Optional[TypeId] = None
        var mod_decl_opt: Optional[DeclId] = None
        var is_call_base = False
        if case .call(_, _) = bk0:
            is_call_base = True
        if case .attr_ref(_, _, _) | .call(_, _) | .if_else(_, _, _) = bk0:
            bt_opt = _resolve_expr_type_for_mat[H](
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
                allow_type_expr=True,
            )
        if not bt_opt and not is_call_base:
            var saved_steps_b = ctx.budget.steps_used
            var dtok_b = ctx.begin_speculative_diags()
            var br = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                base_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=True,
            )
            ctx.discard_speculative_diags(dtok_b, diag)
            ctx.end_speculative_diags(dtok_b, diag, commit=False)
            ctx.budget.steps_used = saved_steps_b
            if br.kind == EvalOutcomeKind.error_poisoned:
                return False
            if case .type_val(bt) = br.value:
                bt_opt = bt
            elif case .singleton_val(bt) = br.value:
                bt_opt = bt
            elif case .struct_val(bt, _) = br.value:
                bt_opt = bt
            elif case .symbolic_param_expr(spe) = br.value:
                if case .some(rt_info) = cf_ctx.exec.runtime_expr_types.find(
                    spe
                ):
                    if rt_info[1].is_valid():
                        bt_opt = _unwrap_ref_and_canon(rt_info[1], dm)
                elif spe.is_valid() and Int(spe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .param_decl_ref(md_raw, _) = (
                        dm.arenas.param_exprs.nodes[Int(spe.raw)]
                    ):
                        var md_b = _unwrap_import_decl(dm, diag, md_raw, span)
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
                            elif (
                                mk == DeclKind.var_decl
                                and dm.arenas.decls.has_signature(md_b)
                            ):
                                bt_opt = _unwrap_ref_and_canon(
                                    dm.arenas.decls.get_signature(md_b).type_id,
                                    dm,
                                )
        if not bt_opt and not mod_decl_opt:
            bt_opt = _resolve_expr_type_for_mat[H](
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
                allow_type_expr=False,
            )
        if not bt_opt and not mod_decl_opt:
            if case .decl_ref(bsym_rt, _) = bk0:
                var bsym_u: UInt32 = bsym_rt
                if not ctx.lookup_local(bsym_u):
                    if case .some(rt_tid) = cf_ctx.exec.runtime_arg_types.find(
                        bsym_u
                    ):
                        bt_opt = _unwrap_ref_and_canon(rt_tid, dm)
        if mod_decl_opt:
            var mod_d = mod_decl_opt.value()
            if not dm.arenas.decls.has_signature(mod_d):
                try:
                    _ = dm.resolve_decl_signature(diag, mod_d, span)
                except:
                    pass
            var mhits: List[DeclId]
            try:
                mhits = lookup_module_member_in_comptime(
                    dm, diag, scope, mod_d, msym, span
                )
            except:
                mhits = List[DeclId]()
            if len(mhits) > 0:
                var md = _unwrap_import_decl(dm, diag, mhits[0], span)
                if (
                    dm.arenas.decls.is_valid_id(md)
                    and dm.arenas.decls.get_entry(md).kind
                    == DeclKind.alias_decl
                ):
                    return True
            return False
        if bt_opt:
            var ct = dm.arenas.types.resolve_canonical(bt_opt.value())
            if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(sd_raw, _) = dm.arenas.types.get(ct).kind:
                    var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
                    if dm.arenas.decls.is_valid_id(sd):
                        if not dm.arenas.decls.has_signature(sd):
                            try:
                                _ = dm.resolve_decl_signature(diag, sd, span)
                            except:
                                pass
                        if not dm.arenas.decls.has_body(sd):
                            try:
                                _ = dm.materialize_decl_body(diag, sd, span)
                            except:
                                pass
                        if dm.arenas.decls.has_signature(sd):
                            var mscope = dm.arenas.decls.get_signature(
                                sd
                            ).members_scope
                            if mscope.is_valid():
                                var mhits = dm.arenas.scopes.lookup_local(
                                    mscope, msym
                                )
                                if len(mhits) == 0:
                                    try:
                                        mhits = (
                                            dm.lookup_in_scope_with_wildcards(
                                                diag, mscope, msym, span
                                            )
                                        )
                                    except:
                                        mhits = List[DeclId]()
                                if len(mhits) > 0:
                                    var md = _unwrap_import_decl(
                                        dm, diag, mhits[0], span
                                    )
                                    if dm.arenas.decls.is_valid_id(md):
                                        var mk = dm.arenas.decls.get_entry(
                                            md
                                        ).kind
                                        if mk == DeclKind.alias_decl or (
                                            allow_struct_param
                                            and mk == DeclKind.param_decl
                                        ):
                                            return True
                                        if (
                                            mk == DeclKind.field_decl
                                            and _is_comptime_value_expr[H](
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
                                        ):
                                            return True
                                    return False
        if (
            allow_struct_param
            and dm.arenas.interner.resolve_ref(msym) == "origin"
        ):
            return True
        return False
    if case .subscript(sub_b, _) = ekind:
        var sbu0 = dm.files.asts[Int(ast_idx)].unwrap_parens(sub_b)
        if sbu0.is_valid():
            var sbk0 = dm.files.asts[Int(ast_idx)].get_expr(sbu0).kind
            if case .call(_, _) = sbk0:
                return False
        var saved_steps_sub = ctx.budget.steps_used
        var dtok_sub = ctx.begin_speculative_diags()
        var br = H.eval_comptime_ast_expr(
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
        ctx.discard_speculative_diags(dtok_sub, diag)
        ctx.end_speculative_diags(dtok_sub, diag, commit=False)
        ctx.budget.steps_used = saved_steps_sub
        if br.kind != EvalOutcomeKind.error_poisoned:
            if case .generator_val(gd_raw, _) = br.value:
                var gd = _unwrap_import_decl(dm, diag, gd_raw, span)
                if (
                    dm.arenas.decls.is_valid_id(gd)
                    and dm.arenas.decls.get_entry(gd).kind
                    == DeclKind.alias_decl
                ):
                    return True
            elif _is_comptime_value_expr[H](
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
            ):
                if case .type_val(_) = br.value:
                    return False
                if case .singleton_val(_) = br.value:
                    return False
                return True
    return False


def _is_staticmethod_fn_decl(
    fd: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    if not dm.arenas.decls.is_valid_id(fd):
        return False
    if not dm.arenas.decls.has_signature(fd):
        try:
            _ = dm.resolve_decl_signature(diag, fd, span)
        except:
            return False
    if not dm.arenas.decls.has_signature(fd):
        return False
    var ft = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(fd).type_id
    )
    if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
        if case .fn_type(_, _, _, midx) = dm.arenas.types.get(ft).kind:
            return dm.arenas.types.fn_metadata(midx).is_static
        if case .generator_type(_, bt_id, _) = dm.arenas.types.get(ft).kind:
            var bt = dm.arenas.types.resolve_canonical(bt_id)
            if bt.is_valid() and Int(bt.raw) < Int(dm.arenas.types.count()):
                if case .fn_type(_, _, _, midx) = dm.arenas.types.get(bt).kind:
                    return dm.arenas.types.fn_metadata(midx).is_static
    return False


def _resolve_comptime_field_type_for_mat[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    base_e: ExprId,
    msym: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[TypeId]:
    var btid_opt = _resolve_expr_type_for_mat[H](
        file_id,
        ast_idx,
        base_e,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        span,
        allow_type_expr=False,
    )
    if not btid_opt:
        return None
    var ct = dm.arenas.types.resolve_canonical(btid_opt.value())
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    if case .struct_type(sd_raw, pspan) = dm.arenas.types.get(ct).kind:
        var st_pspan = pspan
        var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
        if dm.arenas.decls.is_valid_id(sd):
            if not dm.arenas.decls.has_signature(
                sd
            ) and not dm.active_decls.contains(sd):
                try:
                    _ = dm.resolve_decl_signature(diag, sd, span)
                except:
                    pass
            if not dm.arenas.decls.has_body(
                sd
            ) and not dm.active_decls.contains(sd):
                try:
                    _ = dm.materialize_decl_body(diag, sd, span)
                except:
                    pass
        if dm.arenas.decls.is_valid_id(sd) and dm.arenas.decls.has_signature(
            sd
        ):
            var mscope = dm.arenas.decls.get_signature(sd).members_scope
            if mscope.is_valid():
                var mhits = dm.arenas.scopes.lookup_local(mscope, msym)
                if len(mhits) > 0:
                    var md = _unwrap_import_decl(dm, diag, mhits[0], span)
                    if (
                        dm.arenas.decls.is_valid_id(md)
                        and dm.arenas.decls.get_entry(md).kind
                        == DeclKind.field_decl
                    ):
                        if not dm.arenas.decls.has_signature(md):
                            try:
                                _ = dm.resolve_decl_signature(diag, md, span)
                            except:
                                pass
                        if dm.arenas.decls.has_signature(md):
                            var raw_ft = dm.arenas.decls.get_signature(
                                md
                            ).type_id
                            return _substitute_field_type[H](
                                raw_ft,
                                sd,
                                st_pspan,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                span,
                            )
    return None


def _is_param_subscript_base[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    sub_b: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Bool:
    """Returns True if `sub_b` in `sub_b[...]` denotes a parameterizable decl/type/generator rather than a runtime container.
    """
    var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sub_b)
    if not sbu.is_valid():
        return False
    var sk = dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
    if case .decl_ref(sym, _) = sk:
        var sym_id: UInt32 = sym
        if case .some(lv) = ctx.lookup_local(sym_id):
            match lv:
                case .type_val(_) | .singleton_val(_) | .generator_val(_, _):
                    return True
                case _:
                    return False
        if sym_id in cf_ctx.exec.runtime_arg_syms:
            return False
        var hits = _lookup_lexical_cf(dm, cf_ctx, scope, sym_id)
        if len(hits) == 0:
            try:
                hits = dm.lookup_in_scope_with_wildcards(
                    diag, scope, sym_id, span
                )
            except:
                hits = List[DeclId]()
        if len(hits) == 0:
            hits = dm.lookup_prelude_symbol(diag, sym_id)
        if len(hits) > 0:
            var d = _unwrap_import_decl(dm, diag, hits[0], span)
            if dm.arenas.decls.is_valid_id(d):
                var dk = dm.arenas.decls.get_entry(d).kind
                if (
                    dk == DeclKind.fn_decl
                    or dk == DeclKind.struct_decl
                    or dk == DeclKind.enum_decl
                    or dk == DeclKind.union_decl
                    or dk == DeclKind.trait_decl
                ):
                    return True
                if dk == DeclKind.var_decl:
                    return False
                if dk == DeclKind.alias_decl:
                    var ar = H.eval_alias_decl_value(
                        d, dm, diag, ctx, cf_ctx, span
                    )
                    if ar.kind != EvalOutcomeKind.error_poisoned:
                        match ar.value:
                            case .type_val(_) | .singleton_val(
                                _
                            ) | .generator_val(_, _):
                                return True
                            case _:
                                return False
        return False
    if case .attr_ref(rec_e, msym, _) = sk:
        var resolved = _resolve_attr_callee[H](
            file_id, ast_idx, rec_e, msym, scope, dm, diag, ctx, cf_ctx, span
        )
        if resolved.matched and len(resolved.fn_hits) > 0:
            return True
    var sbr_tok = ctx.begin_speculative_diags()
    var sbr = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        sbu,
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
        match sbr.value:
            case .type_val(_) | .singleton_val(_) | .generator_val(_, _):
                return True
            case _:
                pass
    return False
