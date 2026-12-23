"""Phase 3 Inference type-expression evaluation, builtin downcast evaluation, and read-only field bound validation."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import (
    DiagnosticEngine,
    DiagnosticSeverity,
)
from mo_check.eval.assumptions import EvalOutcomeKind
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    _unwrap_import_decl,
    eval_comptime_ast_expr,
    strip_string_lit_quotes,
)
from mo_check.eval.stage1_fold import (
    M3FnParamSpec,
    ParamPassingMode,
)
from mo_check.ir.decls import (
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
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.transform import (
    IndexToDeclHook,
    run_ir_transform_type,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.loader.bridge_ast_helpers import make_some_trait_type
from mo_check.loader.bridge_origins import extract_origin_from_pvalue
from mo_check.loader.bridge_types import (
    _map_ast_arg_convention,
    _map_ast_passing_kind,
    _normalize_never_error_type_fn,
    is_builtin_type_of_callee,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.loader.param_scoping_checks import (
    check_bare_generic_struct_concrete,
    emit_unqualified_struct_param_diag,
    find_bare_decl_refs_in_expr,
    find_concrete_type_arg_refs_in_type_expr,
    is_unqualified_enclosing_struct_param,
)
from mo_check.sema.overload import (
    OverloadImplicitConvertHook,
    _extract_struct_type_and_params,
)
from mo_check.sema.param_helpers import subst_trait_self_type
from mo_check.sema.overload_helpers import (
    _init_param_slots_from_assign,
    infer_struct_leading_origin_mut_after_alias,
)
from mo_check.sema.param_inf import (
    ParamInfSlot,
    ParamMatcher,
    ParamMatcherEnv,
    ParamSlotState,
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    align_struct_param_slots_env,
    assign_operands_to_pogs,
    pre_align_param,
    resolve_type_projection_sema,
    subst_mojoc_base_type_params,
    unwrap_import_decl_fast,
    unwrap_upcast_downcast_pe,
)
from mo_check.sema.solver_ctx import (
    CValue,
    CallOperand,
    SolverContext,
    ValueCategory,
)
from mo_check.sema.traits import disambiguate_amp_expr
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstMagicKind,
    AstParamSpec,
    AstPassingKind,
    AstUnaryOp,
    FileAstArena,
)
from .infer_common_type import (
    _is_generator_type,
    _pvalue_type_id,
    _validate_ref_origin_expr,
)
from .infer_core import (
    InferCursor,
    InferHooks,
    _contains_inferred_attr_ref,
    _expr_is_none_lit,
    _find_existing_failed_alias_diag,
    _has_ast,
    _is_concrete_comptime_value_type,
    _is_meta_type_val,
    _is_nonfatal_ct_eval_fallback_code,
    _is_untracked_origin_sema,
    _record_failed_alias_chain,
    _type_contains_error,
    _type_contains_error_cached,
    _type_contains_quote_or_non_struct,
    _type_contains_quote_or_non_struct_cached,
    _type_is_non_trait_amp_operand,
    _update_decl_resolved_type,
)


def _synthesize_ref_origin_expr(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    orig_e: ExprId,
) -> OriginId:
    """Speculatively synthesizes a shorthand runtime origin expression inside
    `ref[...]` / `origin_of(...)` (e.g. `-> ref[self.data[0]] String`) and extracts
    the resulting place/ref `OriginId` without mutating typed_info or diagnostics.
    """
    if not orig_e.is_valid() or not _has_ast(cursor, dm):
        return OriginId.INVALID
    var ast_i = Int(cursor.ast_idx)
    var u = dm.files.asts[ast_i].unwrap_parens(orig_e)
    if not u.is_valid():
        return OriginId.INVALID

    # Iteratively unwrap multi-expr comma shorthand tuples (`ref[e1, e2, ...]`)
    # and `origin_of(a0, a1, ...)` calls into their leaf place/origin expressions.
    var exprs = List[ExprId]()
    var work: List[ExprId] = [u]
    var steps = 0
    while len(work) > 0 and steps < 64:
        steps += 1
        var cur = dm.files.asts[ast_i].unwrap_parens(work.pop())
        if not cur.is_valid():
            continue
        match dm.files.asts[ast_i].get_expr(cur).kind:
            case .tuple_lit(tup_sp):
                var tv = dm.files.asts[ast_i].view_expr_ids(tup_sp)
                for i in range(len(tv) - 1, -1, -1):
                    if tv[i].is_valid():
                        work.append(tv[i])
            case .magic_call(mk, args_sp):
                if mk == AstMagicKind.magic_origin_of:
                    var av = dm.files.asts[ast_i].view_call_args(args_sp)
                    for i in range(len(av) - 1, -1, -1):
                        if av[i].value.is_valid():
                            work.append(av[i].value)
                else:
                    exprs.append(cur)
            case .call(ce, args_sp):
                var cu = dm.files.asts[ast_i].unwrap_parens(ce)
                var is_oof = False
                if cu.is_valid():
                    if case .decl_ref(csym, _) = (
                        dm.files.asts[ast_i].get_expr(cu).kind
                    ):
                        var cnm = dm.arenas.interner.resolve_ref(csym)
                        if cnm == "origin_of" or cnm == "__origin_of":
                            is_oof = True
                if is_oof:
                    var av = dm.files.asts[ast_i].view_call_args(args_sp)
                    for i in range(len(av) - 1, -1, -1):
                        if av[i].value.is_valid():
                            work.append(av[i].value)
                else:
                    exprs.append(cur)
            case _:
                exprs.append(cur)

    if len(exprs) == 0:
        return OriginId.INVALID

    var prev_probe = cursor.in_uvalue_probe
    cursor.in_uvalue_probe = True
    var _sp_syn_diag = diag.begin_spec_scope()
    var syn_tok = solver.begin_trial(diag)
    var collected = List[OriginId]()
    for ei in range(len(exprs)):
        var av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, exprs[ei])
        if case .cvalue_idx(cvi) = av:
            if Int(cvi) < len(solver.m4.cvalues):
                var cv = solver.m4.cvalues[Int(cvi)].copy()
                if cv.origin.is_valid() and not _is_untracked_origin_sema(
                    dm.arenas.origins, cv.origin
                ):
                    collected.append(cv.origin)
                elif case .some(pv) = cv.pval:
                    if case .some(ov) = extract_origin_from_pvalue(
                        dm.arenas, dm.pg, dm.import_resolved_target, pv
                    ):
                        if ov.is_valid():
                            collected.append(ov)
    solver.rollback_trial(syn_tok, diag)
    diag.end_spec_scope_rollback(_sp_syn_diag)
    cursor.in_uvalue_probe = prev_probe

    if len(collected) == 0:
        return OriginId.INVALID
    if len(collected) == 1:
        return collected[0]
    var union_o = collected[0]
    for ci in range(1, len(collected)):
        var cur_m = dm.arenas.origins.mutability_of(union_o)
        var next_m = dm.arenas.origins.mutability_of(collected[ci])
        var merged_m: OriginMutability
        if cur_m == OriginMutability.imm() or next_m == OriginMutability.imm():
            merged_m = OriginMutability.imm()
        elif cur_m == next_m:
            merged_m = cur_m
        else:
            merged_m = OriginMutability.parametric(ParamExprId.INVALID)
        var pair_o: List[OriginId] = [union_o, collected[ci]]
        union_o = dm.arenas.origins.intern_union_typed(pair_o, merged_m)
    return union_o


def _eval_type_sym_in_scope(
    sym: UInt32,
    scope: ScopeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[TypeId]:
    if sym == 0:
        return None
    var hits = List[DeclId]()
    try:
        hits = dm.lookup_in_scope_with_wildcards(diag, scope, sym, span)
    except:
        pass
    if len(hits) == 0:
        hits = dm.lookup_prelude_symbol(diag, sym)
    if len(hits) == 0:
        return None
    var td = _unwrap_import_decl_for_param_inf(dm, diag, solver, hits[0], span)
    if not dm.arenas.decls.is_valid_id(td):
        return None
    if not dm.arenas.decls.has_signature(td):
        try:
            _ = solver.materialize_decl_sig(dm, diag, td, span)
        except:
            pass
    var te = dm.arenas.decls.get_entry(td).copy()
    if te.kind == DeclKind.param_decl:
        return dm.arenas.types.intern(TypeKind.param_decl_type(td))
    if (
        te.kind == DeclKind.struct_decl
        or te.kind == DeclKind.enum_decl
        or te.kind == DeclKind.union_decl
    ):
        return dm.arenas.types.intern(TypeKind.struct_type(td, SliceSpan.EMPTY))
    if dm.arenas.decls.has_signature(td):
        var stid = dm.arenas.decls.get_signature(td).type_id
        if stid.is_valid():
            if case .some(mi) = _is_meta_type_val(dm, stid):
                return mi
            return stid
    return None


def _ast_expr_contains_downcast(
    ast: FileAstArena, dm: DeclMaterializer, expr: ExprId, depth: Int = 0
) -> Bool:
    """Returns True when `expr` contains a `downcast[...]` subscript (whose
    `__mlir_attr[#kgen.downcast<...>]` body must be lowered to its first type arg).
    """
    if not expr.is_valid() or depth > 8:
        return False
    var u = ast.unwrap_parens(expr)
    if not u.is_valid():
        return False
    match ast.get_expr(u).kind:
        case .subscript(base_e, args_sp):
            var bu = ast.unwrap_parens(base_e)
            if bu.is_valid():
                if case .decl_ref(bsym, _) = ast.get_expr(bu).kind:
                    if dm.arenas.interner.resolve_ref(bsym) == "downcast":
                        return True
            if _ast_expr_contains_downcast(ast, dm, base_e, depth + 1):
                return True
            var av = ast.view_call_args(args_sp)
            for i in range(len(av)):
                if _ast_expr_contains_downcast(ast, dm, av[i].value, depth + 1):
                    return True
        case .attr_ref(base_e, _, _):
            return _ast_expr_contains_downcast(ast, dm, base_e, depth + 1)
        case _:
            pass
    return False


def _try_eval_builtin_downcast_type_expr(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    base_e: ExprId,
    args_span: SliceSpan,
    scope: ScopeId,
) -> TypeId:
    """Evaluates stdlib `downcast[T, Trait]` (`comptime downcast[...] = __mlir_attr[#kgen.downcast<...>]`)
    to its underlying type argument `T`, preserving `T` instead of collapsing to `AnyType`.
    """
    if not _has_ast(cursor, dm) or not base_e.is_valid():
        return TypeId.INVALID
    var bu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(base_e)
    if not bu.is_valid():
        return TypeId.INVALID
    var bsym: UInt32
    var b_is_esc: Bool
    var bk = dm.files.asts[Int(cursor.ast_idx)].get_expr(bu).kind
    if case .decl_ref(s, is_esc) = bk:
        bsym = s
        b_is_esc = is_esc
    else:
        return TypeId.INVALID
    if (
        b_is_esc
        or bsym == 0
        or dm.arenas.interner.resolve_ref(bsym) != "downcast"
    ):
        return TypeId.INVALID
    var span = dm.files.asts[Int(cursor.ast_idx)].get_expr(base_e).span
    var hits = dm.arenas.scopes.lookup_lexical(scope, bsym)
    if len(hits) == 0:
        hits = dm.lookup_prelude_symbol(diag, bsym)
    var is_builtin_downcast = False
    for hi in range(len(hits)):
        var d = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, hits[hi], span
        )
        if not dm.arenas.decls.is_valid_id(d):
            continue
        var ent = dm.arenas.decls.get_entry(d).copy()
        if ent.kind != DeclKind.alias_decl:
            continue
        if (
            ent.source_kind == DeclOriginSource.mojoc_bytecode
            and dm.is_std_package_decl(d)
        ):
            is_builtin_downcast = True
            break
        if case .some(aref) = dm.decl_ast_ref.find(d):
            var afid = aref[0]
            var asid = aref[1]
            if dm.files.has_file(afid):
                var aai = dm.files.entries[Int(afid.raw)].ast_idx
                if aai != 0xFFFF_FFFF and Int(aai) < len(dm.files.asts):
                    var a_sk = dm.files.asts[Int(aai)].get_stmt(asid).kind
                    if case .comptime_decl(cd_i) = a_sk:
                        var ie = (
                            dm.files.asts[Int(aai)]
                            .get_comptime_decl(cd_i)
                            .init_expr
                        )
                        var ieu = dm.files.asts[Int(aai)].unwrap_parens(ie)
                        if ieu.is_valid():
                            var a_iek = (
                                dm.files.asts[Int(aai)].get_expr(ieu).kind
                            )
                            if case .subscript(ib, _) = a_iek:
                                var ibu = dm.files.asts[Int(aai)].unwrap_parens(
                                    ib
                                )
                                if ibu.is_valid():
                                    var a_ibk = (
                                        dm.files.asts[Int(aai)]
                                        .get_expr(ibu)
                                        .kind
                                    )
                                    if case .decl_ref(isym, _) = a_ibk:
                                        if (
                                            dm.arenas.interner.resolve_ref(isym)
                                            == "__mlir_attr"
                                        ):
                                            is_builtin_downcast = True
                                            break
    if not is_builtin_downcast:
        return TypeId.INVALID
    var av = dm.files.asts[Int(cursor.ast_idx)].view_call_args(args_span)
    if len(av) < 1 or not av[0].value.is_valid():
        return TypeId.INVALID
    var arg0_e = av[0].value
    var dc_arg1_e = av[1].value if len(av) >= 2 else ExprId.INVALID
    var dc_res = _eval_type_expr(
        hooks, cursor, cf_ctx, solver, dm, diag, arg0_e, scope
    )
    if (
        dc_res.is_valid()
        and not dm.arenas.types.is_error_type(dc_res)
        and cf_ctx.exec.self_override_type.is_valid()
        and scope == cf_ctx.exec.self_override_match_scope
    ):
        dc_res = resolve_type_projection_sema(
            subst_mojoc_base_type_params(
                dc_res, cf_ctx.exec.self_override_type, dm
            ),
            solver,
            dm,
            diag,
            span,
        )
    if (
        dc_res.is_valid()
        and not dm.arenas.types.is_error_type(dc_res)
        and (
            dc_res == dm.arenas.types.type_type()
            or dc_res == dm.arenas.types.non_struct_type()
        )
        and dc_arg1_e.is_valid()
    ):
        var _sp_dc_tr_diag = diag.begin_spec_scope()
        var dc_tr_tok = solver.begin_trial(diag)
        var dc_tr_t = _eval_type_expr(
            hooks, cursor, cf_ctx, solver, dm, diag, dc_arg1_e, scope
        )
        solver.rollback_trial(dc_tr_tok, diag)
        diag.end_spec_scope_rollback(_sp_dc_tr_diag)
        var dc_tr_c = pre_align_param(dc_tr_t, dm.arenas.types)
        if dc_tr_c.is_valid() and Int(dc_tr_c.raw) < Int(
            dm.arenas.types.count()
        ):
            match dm.arenas.types.get(dc_tr_c).kind:
                case .trait_type(_) | .trait_intersection(_):
                    return dc_tr_c
                case _:
                    pass
    return dc_res


def _find_rt_local_decl_ref_param_arg(
    cursor: InferCursor,
    solver: SolverContext,
    dm: DeclMaterializer,
    arg_expr: ExprId,
    cvi: UInt32,
) -> Optional[UInt32]:
    """Returns the symbol id if `arg_expr` is a bare reference to a confirmed
    runtime local variable / argument (`is_comptime == False`, `pval == None`,
    non-meta-type) passed directly as a comptime parameter argument."""
    if not _has_ast(cursor, dm) or not arg_expr.is_valid():
        return None
    if Int(cvi) >= len(solver.m4.cvalues):
        return None
    ref cv = solver.m4.cvalues[Int(cvi)]
    if cv.is_comptime or _is_meta_type_val(dm, cv.type_id).__bool__():
        return None
    var au = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(arg_expr)
    if not au.is_valid():
        return None
    if case .decl_ref(sym, _) = (
        dm.files.asts[Int(cursor.ast_idx)].get_expr(au).kind
    ):
        var su: UInt32 = sym
        if (
            su != 0
            and su != StringInterner.SYM_WILDCARD
            and (su in cursor.local_sym_cvalues or su in cursor.local_sym_decls)
        ):
            return su
    return None


def _find_runtime_var_param_in_type(
    dm: DeclMaterializer,
    cursor: InferCursor,
    tid: TypeId,
) -> Optional[DeclId]:
    """Detects a direct runtime `var_decl` reference (`ParamExprNode.param_decl_ref`)
    used as a comptime parameter inside a type expression (e.g. `Inner[i]`)."""
    if not tid.is_valid():
        return None
    var t_work = List[TypeId]()
    var pe_work = List[ParamExprId]()
    var seen_t = Set[UInt32]()
    var seen_pe = Set[UInt32]()
    t_work.append(tid)
    var steps = 0
    while (len(t_work) > 0 or len(pe_work) > 0) and steps < 512:
        steps += 1
        if len(t_work) > 0:
            var cur_t = pre_align_param(t_work.pop(), dm.arenas.types)
            if (
                not cur_t.is_valid()
                or Int(cur_t.raw) >= Int(dm.arenas.types.count())
                or cur_t.raw in seen_t
            ):
                continue
            seen_t.add(cur_t.raw)
            match dm.arenas.types.get(cur_t).kind:
                case .struct_type(_, psp):
                    var pv = dm.arenas.types.param_slice_view(psp)
                    for i in range(len(pv)):
                        pe_work.append(pv[i])
                case .pointer_type(inner, _, _) | .ref_type(
                    inner, _, _
                ) | .meta_type(inner):
                    t_work.append(inner)
                case .pop_array_type(sz, inner):
                    pe_work.append(sz)
                    t_work.append(inner)
                case .simd_type(dt, sz):
                    pe_work.append(dt)
                    pe_work.append(sz)
                case .fn_type(pspan, aspan, rtid, _):
                    t_work.append(rtid)
                    var pv = dm.arenas.types.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        t_work.append(pv[i].type_id)
                    var av = dm.arenas.types.fn_param_slice_view(aspan)
                    for i in range(len(av)):
                        t_work.append(av[i].type_id)
                case .type_projection(bt, _, arg_pe):
                    t_work.append(bt)
                    if arg_pe.is_valid():
                        pe_work.append(arg_pe)
                case _:
                    pass
        else:
            var pe = pe_work.pop()
            if (
                not pe.is_valid()
                or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
                or pe.raw in seen_pe
            ):
                continue
            seen_pe.add(pe.raw)
            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                case .param_decl_ref(d_raw, _):
                    var d = unwrap_import_decl_fast(dm, d_raw)
                    if (
                        dm.arenas.decls.is_valid_id(d)
                        and dm.arenas.decls.get_entry(d).kind
                        == DeclKind.var_decl
                    ):
                        var is_ct_loc = False
                        var loc_tid_chk = TypeId.INVALID
                        if case .some(lcv) = cursor.local_cvalues.find(d):
                            is_ct_loc = lcv.is_comptime
                            loc_tid_chk = lcv.type_id
                        elif dm.arenas.decls.has_signature(d):
                            loc_tid_chk = dm.arenas.decls.get_signature(
                                d
                            ).type_id
                        if not is_ct_loc and loc_tid_chk.is_valid():
                            var lct = pre_align_param(
                                loc_tid_chk, dm.arenas.types
                            )
                            if lct.is_valid() and Int(lct.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(lct).kind:
                                    case .ref_pack(_, _, _):
                                        is_ct_loc = True
                                    case .param_decl_type(vp_pd):
                                        if vp_pd in dm.variadic_param_decls:
                                            is_ct_loc = True
                                    case .struct_type(vsd_r, _):
                                        var vsd = unwrap_import_decl_fast(
                                            dm, vsd_r
                                        )
                                        if dm.arenas.std_symbols.is_kind(
                                            vsd, StdSymbolKind.variadic_pack
                                        ):
                                            is_ct_loc = True
                                    case _:
                                        pass
                        if not is_ct_loc:
                            return d
                case .param_op(_, args_sp, _):
                    var av = dm.arenas.param_exprs.args_view(args_sp)
                    for i in range(len(av)):
                        pe_work.append(av[i])
                case .value(.type_val(t_in)) | .value(
                    .singleton_val(t_in)
                ) | .type_param(t_in, _):
                    t_work.append(t_in)
                case .value(.param_list_val(_, sp)) | .value(
                    .struct_val(_, sp)
                ) | .value(.generator_val(_, sp)):
                    var av = dm.arenas.param_exprs.args_view(sp)
                    for i in range(len(av)):
                        pe_work.append(av[i])
                case .value(.enum_val(et, _, sp)):
                    t_work.append(et)
                    var av = dm.arenas.param_exprs.args_view(sp)
                    for i in range(len(av)):
                        pe_work.append(av[i])
                case .upcast(inner, _) | .downcast(inner, _):
                    pe_work.append(inner)
                case _:
                    pass
    return None


def _type_contains_opaque_fallback(
    root_tid: TypeId, dm: DeclMaterializer, cf_ctx: ComptimeCFContext
) -> Bool:
    """Bounded BFS returning True iff `root_tid` contains an opaque comptime
    fallback placeholder (`quote_node` recorded in `runtime_expr_types` or
    wrapping `non_struct_type`, or `TypeKind.non_struct_type`)."""
    if not root_tid.is_valid():
        return False
    var seen_t = Set[UInt32]()
    var seen_p = Set[UInt32]()
    var tq = List[TypeId]()
    var pq = List[ParamExprId]()
    tq.append(root_tid)
    var th = 0
    var ph = 0
    while (th < len(tq) or ph < len(pq)) and (len(seen_t) + len(seen_p)) < 256:
        if th < len(tq):
            var tc = dm.arenas.types.resolve_canonical(tq[th])
            th += 1
            if (
                not tc.is_valid()
                or Int(tc.raw) >= Int(dm.arenas.types.count())
                or tc.raw in seen_t
            ):
                continue
            seen_t.add(tc.raw)
            match dm.arenas.types.get(tc).kind:
                case .non_struct_type():
                    return True
                case .struct_type(_, psp) | .fn_literal(_, psp):
                    var pv = dm.arenas.types.param_slice_view(psp)
                    for i in range(len(pv)):
                        pq.append(pv[i])
                case .simd_type(e0, e1):
                    pq.append(e0)
                    pq.append(e1)
                case .tuple_type(tsp):
                    var tv = dm.arenas.types.type_slice_view(tsp)
                    for i in range(len(tv)):
                        tq.append(tv[i])
                case .variant_type(pu_pe) | .pop_union_type(
                    pu_pe
                ) | .untagged_union_type(pu_pe):
                    pq.append(pu_pe)
                case .meta_type(it) | .param_list_type(it) | .some_trait(
                    it
                ) | .ref_type(it, _, _) | .pointer_type(it, _, _):
                    tq.append(it)
                case .pop_array_type(sz, it):
                    pq.append(sz)
                    tq.append(it)
                case .type_projection(bt, _, ape):
                    if bt.is_valid():
                        tq.append(bt)
                    if ape.is_valid():
                        pq.append(ape)
                case .generator_type(_, bt, _):
                    if bt.is_valid():
                        tq.append(bt)
                case .fn_type(_, asp, rtid, _):
                    if rtid.is_valid():
                        tq.append(rtid)
                    var av = dm.arenas.types.fn_param_slice_view(asp)
                    for i in range(len(av)):
                        tq.append(av[i].type_id)
                case _:
                    pass
        else:
            var pc = pq[ph]
            ph += 1
            if (
                not pc.is_valid()
                or Int(pc.raw) >= len(dm.arenas.param_exprs.nodes)
                or pc.raw in seen_p
            ):
                continue
            seen_p.add(pc.raw)
            if pc in cf_ctx.exec.runtime_expr_types:
                return True
            match dm.arenas.param_exprs.nodes[Int(pc.raw)]:
                case .quote_node(q_in):
                    if q_in.is_valid() and Int(q_in.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.int_val(_, qt)) = (
                            dm.arenas.param_exprs.nodes[Int(q_in.raw)]
                        ):
                            var qtc = dm.arenas.types.resolve_canonical(qt)
                            if qtc.is_valid() and Int(qtc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .non_struct_type() = (
                                    dm.arenas.types.get(qtc).kind
                                ):
                                    return True
                    pq.append(q_in)
                case .value(pv):
                    match pv:
                        case .type_val(tv) | .singleton_val(tv):
                            tq.append(tv)
                        case .symbolic_param_expr(se):
                            pq.append(se)
                        case .struct_val(sv_t, fsp) | .enum_val(sv_t, _, fsp):
                            tq.append(sv_t)
                            var fa = dm.arenas.param_exprs._snapshot_args(fsp)
                            for i in range(len(fa)):
                                pq.append(fa[i])
                        case .param_list_val(et, fsp):
                            tq.append(et)
                            var fa = dm.arenas.param_exprs._snapshot_args(fsp)
                            for i in range(len(fa)):
                                pq.append(fa[i])
                        case _:
                            pass
                case .type_param(t0, t1):
                    tq.append(t0)
                    tq.append(t1)
                case .param_op(_, asp, rtid) | .param_list_concat(asp, rtid):
                    tq.append(rtid)
                    var oa = dm.arenas.param_exprs._snapshot_args(asp)
                    for i in range(len(oa)):
                        pq.append(oa[i])
                case .apply(fe, asp, rtid):
                    pq.append(fe)
                    tq.append(rtid)
                    var oa = dm.arenas.param_exprs._snapshot_args(asp)
                    for i in range(len(oa)):
                        pq.append(oa[i])
                case .struct_extract(b, _, rtid) | .struct_extract_named(
                    b, _, rtid
                ):
                    pq.append(b)
                    tq.append(rtid)
                case .param_list_size(b) | .upcast(b, _) | .downcast(
                    b, _
                ) | .unpacked(b):
                    pq.append(b)
                case .param_list_get(b, idx_e, rtid):
                    pq.append(b)
                    pq.append(idx_e)
                    tq.append(rtid)
                case _:
                    pass
    return False


def _extract_decl_from_type_id_for_lsp(
    dm: DeclMaterializer, tid: TypeId, depth: Int = 0
) -> DeclId:
    """Extracts the primary nominal/trait/param `DeclId` from a resolved `TypeId`.
    """
    if depth > 8 or not tid.is_valid():
        return DeclId.INVALID
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return DeclId.INVALID
    match dm.arenas.types.get(ct).kind:
        case .struct_type(d, _):
            return unwrap_import_decl_fast(dm, d)
        case .trait_type(tr):
            if dm.arenas.traits.is_valid_id(tr):
                return unwrap_import_decl_fast(
                    dm, dm.arenas.traits.get(tr).decl
                )
            return DeclId.INVALID
        case .some_trait(inner) | .meta_type(inner) | .ref_type(inner, _, _):
            return _extract_decl_from_type_id_for_lsp(dm, inner, depth + 1)
        case .param_decl_type(pd):
            return pd
        case .type_projection(_, md, _):
            return unwrap_import_decl_fast(dm, md)
        case _:
            return DeclId.INVALID


def _eval_type_expr(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    type_expr: ExprId,
    scope: ScopeId,
    require_concrete: Bool = False,
    allow_unqualified_struct_param: Bool = False,
) -> TypeId:
    """Evaluates a type annotation expression with zero `Unknown` and `.member` type rejection.
    """
    var res = _eval_type_expr_impl(
        hooks,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        type_expr,
        scope,
        require_concrete=require_concrete,
        allow_unqualified_struct_param=allow_unqualified_struct_param,
    )
    if (
        not cursor.in_uvalue_probe
        and type_expr.is_valid()
        and res.is_valid()
        and not dm.arenas.types.is_error_type(res)
        and _has_ast(cursor, dm)
    ):
        var td = _extract_decl_from_type_id_for_lsp(dm, res)
        if td.is_valid():
            cursor.record_type_expr_decl(type_expr, td)
            var te_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                type_expr
            )
            if te_u.is_valid() and te_u != type_expr:
                cursor.record_type_expr_decl(te_u, td)
            if te_u.is_valid():
                if case .subscript(sb, _) = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(te_u).kind
                ):
                    if sb.is_valid():
                        cursor.record_type_expr_decl(sb, td)
    return res


def _eval_type_expr_impl(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    type_expr: ExprId,
    scope: ScopeId,
    require_concrete: Bool = False,
    allow_unqualified_struct_param: Bool = False,
) -> TypeId:
    if not type_expr.is_valid() or not _has_ast(cursor, dm):
        return TypeId.INVALID
    var te_u_pre = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(type_expr)
    if te_u_pre.is_valid():
        var te_k_pre = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(te_u_pre).kind
        )
        if case .subscript(dc_base, dc_args) = te_k_pre:
            var dc_t = _try_eval_builtin_downcast_type_expr(
                hooks, cursor, cf_ctx, solver, dm, diag, dc_base, dc_args, scope
            )
            if dc_t.is_valid():
                return dc_t
            var some_bu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(
                dc_base
            )
            if some_bu.is_valid():
                if case .decl_ref(some_sym, _) = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(some_bu).kind
                ):
                    if (
                        StdSymbols.classify_sym(some_sym, dm.arenas.interner)[0]
                        == StdSymbolKind.some
                    ):
                        var some_sym_c = some_sym
                        var some_hits = List[DeclId]()
                        try:
                            some_hits = dm.lookup_in_scope_with_wildcards(
                                diag, scope, some_sym_c, FileSpan.INVALID
                            )
                        except:
                            pass
                        if len(some_hits) == 0:
                            some_hits = dm.lookup_prelude_symbol(
                                diag, some_sym_c
                            )
                        if len(some_hits) > 0:
                            var some_d = _unwrap_import_decl_for_param_inf(
                                dm, diag, solver, some_hits[0], FileSpan.INVALID
                            )
                            if (
                                dm.arenas.decls.is_valid_id(some_d)
                                and dm.arenas.decls.get_entry(some_d).kind
                                == DeclKind.alias_decl
                                and dm.arenas.std_symbols.is_kind(
                                    some_d, StdSymbolKind.some
                                )
                            ):
                                var some_av = dm.files.asts[
                                    Int(cursor.ast_idx)
                                ].view_call_args(dc_args)
                                if len(some_av) == 1:
                                    var s_arg_e = some_av[0].value
                                    var s_inner = _eval_type_expr(
                                        hooks,
                                        cursor,
                                        cf_ctx,
                                        solver,
                                        dm,
                                        diag,
                                        s_arg_e,
                                        scope,
                                        require_concrete=False,
                                        allow_unqualified_struct_param=allow_unqualified_struct_param,
                                    )
                                    if dm.arenas.types.is_error_type(s_inner):
                                        return s_inner
                                    if s_inner.is_valid():
                                        var s_inc = pre_align_param(
                                            s_inner, dm.arenas.types
                                        )
                                        if case .some(mi) = _is_meta_type_val(
                                            dm, s_inc
                                        ):
                                            s_inc = mi
                                        return make_some_trait_type(
                                            dm.arenas, s_inc
                                        )
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var span = ast.get_expr(type_expr).span
    var te_u = ast.unwrap_parens(type_expr)
    if te_u.is_valid():
        var te_k = ast.get_expr(te_u).kind
        if case .fn_type(fs_idx) = te_k:
            var fsig = ast.get_fn_sig(fs_idx)
            var pv_ast = ast.view_params(fsig.params)
            var param_specs_ast = List[AstParamSpec](capacity=len(pv_ast))
            for pi in range(len(pv_ast)):
                param_specs_ast.append(pv_ast[pi])
            var av_ast = ast.view_params(fsig.args)
            var arg_specs_ast = List[AstParamSpec](capacity=len(av_ast))
            for ai in range(len(av_ast)):
                arg_specs_ast.append(av_ast[ai])
            var ret_e = fsig.return_type
            var err_e = fsig.error_type
            var fs_is_async = fsig.is_async
            var fs_is_thin = fsig.is_thin
            var fs_is_raising = fsig.is_raising
            var fs_nested_access = fsig.nested_origin_access
            var fs_access_specs_ast = fsig.access_specs
            var fs_is_c_abi = (
                fsig.abi_sym != 0
                and dm.arenas.interner.resolve_ref(fsig.abi_sym) == "C"
            )
            var fn_allowed_syms = Set[UInt32]()
            for pi in range(len(param_specs_ast)):
                if param_specs_ast[pi].name_sym != 0:
                    fn_allowed_syms.add(param_specs_ast[pi].name_sym)
            for ai in range(len(arg_specs_ast)):
                if arg_specs_ast[ai].name_sym != 0:
                    fn_allowed_syms.add(arg_specs_ast[ai].name_sym)
            var fn_param_specs = List[FnParamSpec](
                capacity=len(param_specs_ast)
            )
            var saved_fn_p = List[Tuple[UInt32, Bool, CValue]]()
            var saved_fn_p_decls = List[Tuple[UInt32, Bool, DeclId]]()
            for pi in range(len(param_specs_ast)):
                var pt_id = dm.arenas.types.type_type()
                if param_specs_ast[pi].ref_origin_expr.is_valid():
                    if case .some(po_err) = _validate_ref_origin_expr(
                        cursor,
                        dm,
                        diag,
                        param_specs_ast[pi].ref_origin_expr,
                        scope,
                        fn_allowed_syms,
                    ):
                        pt_id = dm.arenas.types.make_error_type(po_err)
                if (
                    not dm.arenas.types.is_error_type(pt_id)
                    and param_specs_ast[pi].type_expr.is_valid()
                ):
                    var ev_pt = _eval_type_expr(
                        hooks,
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        param_specs_ast[pi].type_expr,
                        scope,
                        allow_unqualified_struct_param=allow_unqualified_struct_param,
                    )
                    if ev_pt.is_valid():
                        pt_id = ev_pt
                fn_param_specs.append(
                    FnParamSpec(
                        param_specs_ast[pi].name_sym,
                        pt_id,
                        ArgConvention.comptime_param,
                        PassingKind.pos_or_kw,
                        param_specs_ast[pi].default_expr.is_valid(),
                        ParamExprId.INVALID,
                    )
                )
                var psym_f = param_specs_ast[pi].name_sym
                if psym_f != 0 and psym_f != StringInterner.SYM_WILDCARD:
                    if case .some(prev_cv) = cursor.local_sym_cvalues.find(
                        psym_f
                    ):
                        saved_fn_p.append((psym_f, True, prev_cv.copy()))
                    else:
                        saved_fn_p.append(
                            (
                                psym_f,
                                False,
                                CValue(
                                    dm.arenas.types.none_type(),
                                    OriginId.INVALID,
                                    ValueCategory.pvalue,
                                    True,
                                    None,
                                ),
                            )
                        )
                    if case .some(prev_ld) = cursor.local_sym_decls.find(
                        psym_f
                    ):
                        saved_fn_p_decls.append((psym_f, True, prev_ld))
                        try:
                            _ = cursor.local_sym_decls.pop(psym_f)
                        except:
                            pass
                    else:
                        saved_fn_p_decls.append((psym_f, False, DeclId.INVALID))
                    cursor.local_sym_cvalues[psym_f] = CValue(
                        pt_id,
                        OriginId.INVALID,
                        ValueCategory.pvalue,
                        True,
                        None,
                    )
            var fn_arg_specs = List[FnParamSpec](capacity=len(arg_specs_ast))
            for ai in range(len(arg_specs_ast)):
                var at_id = dm.arenas.types.type_type()
                if arg_specs_ast[ai].ref_origin_expr.is_valid():
                    if case .some(ao_err) = _validate_ref_origin_expr(
                        cursor,
                        dm,
                        diag,
                        arg_specs_ast[ai].ref_origin_expr,
                        scope,
                        fn_allowed_syms,
                    ):
                        at_id = dm.arenas.types.make_error_type(ao_err)
                var a_name_sym = arg_specs_ast[ai].name_sym
                if not dm.arenas.types.is_error_type(at_id):
                    if arg_specs_ast[ai].type_expr.is_valid():
                        var ev_at = _eval_type_expr(
                            hooks,
                            cursor,
                            cf_ctx,
                            solver,
                            dm,
                            diag,
                            arg_specs_ast[ai].type_expr,
                            scope,
                            allow_unqualified_struct_param=allow_unqualified_struct_param,
                        )
                        if ev_at.is_valid():
                            at_id = ev_at
                    elif a_name_sym != 0 and (
                        arg_specs_ast[ai].passing == AstPassingKind.variadic_pos
                        or arg_specs_ast[ai].passing
                        == AstPassingKind.variadic_pack
                    ):
                        if case .some(v_at) = _eval_type_sym_in_scope(
                            a_name_sym, scope, solver, dm, diag, span
                        ):
                            at_id = v_at
                            a_name_sym = 0
                        elif case .some(v_cv) = cursor.local_sym_cvalues.find(
                            a_name_sym
                        ):
                            at_id = v_cv.type_id
                            a_name_sym = 0
                fn_arg_specs.append(
                    FnParamSpec(
                        a_name_sym,
                        at_id,
                        _map_ast_arg_convention(arg_specs_ast[ai].convention),
                        _map_ast_passing_kind(arg_specs_ast[ai].passing),
                        False,
                        ParamExprId.INVALID,
                    )
                )
            var fn_ret_t = dm.arenas.types.none_type()
            if ret_e.is_valid() and not _expr_is_none_lit(
                dm, cursor.ast_idx, ret_e
            ):
                var ev_rt = _eval_type_expr(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    ret_e,
                    scope,
                    allow_unqualified_struct_param=allow_unqualified_struct_param,
                )
                if ev_rt.is_valid():
                    fn_ret_t = ev_rt
            var fn_err_t = TypeId.INVALID
            if err_e.is_valid():
                var ev_err_t = _eval_type_expr(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    err_e,
                    scope,
                    allow_unqualified_struct_param=allow_unqualified_struct_param,
                )
                fn_err_t = _normalize_never_error_type_fn(
                    dm.arenas,
                    dm.files,
                    dm.import_resolved_target,
                    ev_err_t,
                    err_e,
                    cursor.ast_idx,
                )
            elif fs_is_raising:
                fn_err_t = dm.arenas.types.intern(
                    TypeKind.mlir_deferred_type(
                        dm.arenas.interner.intern(
                            StdSymbols.canonical_name(StdSymbolKind.error)
                        )
                    )
                )
            for si in range(len(saved_fn_p) - 1, -1, -1):
                if saved_fn_p[si][1]:
                    cursor.local_sym_cvalues[saved_fn_p[si][0]] = saved_fn_p[
                        si
                    ][2].copy()
                else:
                    try:
                        _ = cursor.local_sym_cvalues.pop(saved_fn_p[si][0])
                    except:
                        pass
                if saved_fn_p_decls[si][1]:
                    cursor.local_sym_decls[
                        saved_fn_p_decls[si][0]
                    ] = saved_fn_p_decls[si][2]
            var ft_arg_decls = List[DeclId]()
            var fn_acc_res = dm.lower_and_validate_access_sets(
                diag,
                cursor.file_id,
                Int(cursor.ast_idx),
                scope,
                DeclId.INVALID,
                DeclId.INVALID,
                fn_param_specs,
                fn_arg_specs,
                ft_arg_decls,
                fs_access_specs_ast,
                emit_diags=True,
            )
            var fn_meta = FnMetadata(
                fs_is_raising,
                fn_err_t,
                False,
                False,
                False,
                fs_is_c_abi,
                fs_is_thin,
                fs_is_async,
                0,
                SliceSpan.EMPTY,
                False,
                -1,
                False,
                SliceSpan.EMPTY,
                fs_nested_access,
                fn_acc_res[0],
            )
            var fn_midx = dm.arenas.types.intern_fn_metadata(fn_meta)
            var fn_pspan = dm.arenas.types.intern_fn_param_slice(
                ImmSpan(fn_param_specs)
            )
            var fn_aspan = dm.arenas.types.intern_fn_param_slice(
                ImmSpan(fn_arg_specs)
            )
            return dm.arenas.types.intern(
                TypeKind.fn_type(fn_pspan, fn_aspan, fn_ret_t, fn_midx)
            )
    if case .binary_op(bop, ref_orig_e, inner_ty_e) = ast.get_expr(
        type_expr
    ).kind:
        if bop == AstBinaryOp.bit_and:
            var l_e_c = ref_orig_e
            var r_e_c = inner_ty_e
            var l_te = _eval_type_expr(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                l_e_c,
                scope,
                require_concrete=require_concrete,
                allow_unqualified_struct_param=allow_unqualified_struct_param,
            )
            if dm.arenas.types.is_error_type(l_te):
                return l_te
            var r_te = _eval_type_expr(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                r_e_c,
                scope,
                require_concrete=require_concrete,
                allow_unqualified_struct_param=allow_unqualified_struct_param,
            )
            if dm.arenas.types.is_error_type(r_te):
                return r_te
            if case .some(amp_res) = disambiguate_amp_expr(
                l_te,
                r_te,
                dm.arenas.traits,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.decls,
                dm.arenas.interner,
                diag,
                span,
            ):
                return amp_res[0]
            if _type_is_non_trait_amp_operand(
                dm, l_te
            ) or _type_is_non_trait_amp_operand(dm, r_te):
                var did_amp = diag.emit(
                    "invalid-trait-composition",
                    span,
                    "cannot compose non-trait type with '&'",
                )
                return dm.arenas.types.make_error_type(did_amp)
        elif bop == AstBinaryOp.type_pat:
            var orig_e_c = ref_orig_e
            var inner_e_c = inner_ty_e
            var inner_t = _eval_type_expr(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                inner_e_c,
                scope,
                require_concrete=require_concrete,
                allow_unqualified_struct_param=allow_unqualified_struct_param,
            )
            var oid = dm.arenas.origins.intern_untracked_origin(
                OriginMutability.imm()
            )
            if orig_e_c.is_valid():
                var empty_allowed = Set[UInt32]()
                if case .some(orig_err) = _validate_ref_origin_expr(
                    cursor, dm, diag, orig_e_c, scope, empty_allowed
                ):
                    return dm.arenas.types.make_error_type(orig_err)
                var got_concrete_oid = False
                var o_ct_tok = solver.eval_ctx.begin_speculative_diags()
                var o_er = eval_comptime_ast_expr(
                    cursor.file_id,
                    cursor.ast_idx,
                    orig_e_c,
                    scope,
                    dm,
                    diag,
                    solver.eval_ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=True,
                )
                solver.eval_ctx.discard_speculative_diags(o_ct_tok, diag)
                solver.eval_ctx.end_speculative_diags(
                    o_ct_tok, diag, commit=False
                )
                if o_er.kind != EvalOutcomeKind.error_poisoned:
                    if case .origin_val(ov) = o_er.value:
                        if ov.is_valid():
                            oid = ov
                            got_concrete_oid = True
                if not got_concrete_oid:
                    var syn_oid = _synthesize_ref_origin_expr(
                        hooks, cursor, cf_ctx, solver, dm, diag, orig_e_c
                    )
                    if syn_oid.is_valid():
                        oid = syn_oid
                        got_concrete_oid = True
                if (
                    not got_concrete_oid
                    and o_er.kind == EvalOutcomeKind.error_poisoned
                ):
                    if case .some(scv) = cursor.local_sym_cvalues.find(
                        StringInterner.SYM_SELF
                    ):
                        if scv.origin.is_valid():
                            oid = scv.origin
            return dm.arenas.types.intern(TypeKind.ref_type(inner_t, oid, 0))
    if _contains_inferred_attr_ref(
        dm.files.asts[Int(cursor.ast_idx)], type_expr
    ):
        var did = diag.emit(
            "inferred-member-in-type-annotation",
            span,
            "cannot resolve inferred member in type annotation",
        )
        return dm.arenas.types.make_error_type(did)

    if not allow_unqualified_struct_param:
        var bare_refs_te = find_bare_decl_refs_in_expr(
            dm.files.asts[Int(cursor.ast_idx)], type_expr
        )
        for bri in range(len(bare_refs_te)):
            var bsym_te = bare_refs_te[bri][0]
            var bspan_te = bare_refs_te[bri][1]
            if (
                bsym_te in cursor.local_sym_cvalues
                or bsym_te in cursor.local_sym_decls
            ):
                continue
            var bhits_te = dm.arenas.scopes.lookup_lexical(scope, bsym_te)
            if len(bhits_te) > 0:
                var btd_te = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, bhits_te[0], bspan_te
                )
                var unq_hdr_te = (
                    cursor.enclosing_type_decl if dm.arenas.decls.is_valid_id(
                        cursor.enclosing_type_decl
                    )
                    and dm.arenas.decls.get_entry(
                        cursor.enclosing_type_decl
                    ).kind
                    == DeclKind.extension_decl else cursor.enclosing_decl
                )
                if dm.arenas.decls.is_valid_id(
                    btd_te
                ) and is_unqualified_enclosing_struct_param(
                    dm.arenas, btd_te, unq_hdr_te
                ):
                    var udid_te = emit_unqualified_struct_param_diag(
                        dm.arenas, diag, btd_te, bspan_te
                    )
                    return dm.arenas.types.make_error_type(udid_te)

    var conc_refs_te = find_concrete_type_arg_refs_in_type_expr(
        dm.files.asts[Int(cursor.ast_idx)], type_expr, require_concrete
    )
    for cri in range(len(conc_refs_te)):
        var csym_nc = conc_refs_te[cri][0]
        var cspan_nc = conc_refs_te[cri][1]
        if (
            csym_nc in cursor.local_sym_cvalues
            or csym_nc in cursor.local_sym_decls
        ):
            continue
        var chits_nc = List[DeclId]()
        try:
            chits_nc = dm.lookup_in_scope_with_wildcards(
                diag, scope, csym_nc, cspan_nc
            )
        except:
            pass
        if len(chits_nc) == 0:
            chits_nc = dm.lookup_prelude_symbol(diag, csym_nc)
        if len(chits_nc) > 0:
            var ctd_nc = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, chits_nc[0], cspan_nc
            )
            if dm.arenas.decls.is_valid_id(ctd_nc):
                if not dm.arenas.decls.has_signature(ctd_nc):
                    try:
                        _ = solver.materialize_decl_sig(
                            dm, diag, ctd_nc, cspan_nc
                        )
                    except:
                        pass
                if case .some(nc_did_te) = check_bare_generic_struct_concrete(
                    dm.arenas, diag, ctd_nc, csym_nc, cspan_nc
                ):
                    return dm.arenas.types.make_error_type(nc_did_te)

    var is_type_of_te = False
    if te_u.is_valid():
        var te_uk = dm.files.asts[Int(cursor.ast_idx)].get_expr(te_u).kind
        if case .magic_call(mk_te, _) = te_uk:
            if mk_te == AstMagicKind.magic_type_of:
                is_type_of_te = True
        elif case .call(ce_te, _) = te_uk:
            var ce_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(ce_te)
            if ce_u.is_valid():
                var ce_k = (
                    dm.files.asts[Int(cursor.ast_idx)].get_expr(ce_u).kind
                )
                if case .decl_ref(csym_te, _) = ce_k:
                    if is_builtin_type_of_callee(
                        dm.arenas,
                        dm.pg,
                        dm.import_resolved_target,
                        scope,
                        csym_te,
                    ):
                        is_type_of_te = True

    # Check if the annotation uses `Some[Trait]` in a non-allowed position (`check_existential_usage`)
    var prev_opq_te = cf_ctx.exec.next_opaque_fallback_id
    var ct_diag_before = len(diag.records)
    var ct_spec_before = len(diag.spec_records)
    var was_spec_te = len(solver.eval_ctx.active_spec_stack) > 0
    var ct_tok = solver.eval_ctx.begin_speculative_diags()
    var ct_eval_expr = type_expr
    var is_unpack_star_te = False
    var te_unp_u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(type_expr)
    if te_unp_u.is_valid():
        if case .unary_op(uop_te, inner_unp_te) = (
            dm.files.asts[Int(cursor.ast_idx)].get_expr(te_unp_u).kind
        ):
            if uop_te == AstUnaryOp.unpack_star:
                is_unpack_star_te = True
                ct_eval_expr = inner_unp_te
    var saved_rt_syms_te = cf_ctx.exec.runtime_arg_syms.copy()
    var saved_rt_types_te = cf_ctx.exec.runtime_arg_types.copy()
    var did_pop_rt_te = False
    if len(cursor.local_sym_cvalues) > 0:
        for kv_te in cursor.local_sym_cvalues.items():
            var lsym_te = kv_te.key
            ref lcv_te = kv_te.value
            if (
                not lcv_te.is_comptime
                and lcv_te.type_id.is_valid()
                and not dm.arenas.types.is_error_type(lcv_te.type_id)
                and pre_align_param(lcv_te.type_id, dm.arenas.types)
                != dm.arenas.types.type_type()
            ):
                cf_ctx.exec.runtime_arg_syms.add(lsym_te)
                cf_ctx.exec.runtime_arg_types[lsym_te] = lcv_te.type_id
                did_pop_rt_te = True
    var er = eval_comptime_ast_expr(
        cursor.file_id,
        cursor.ast_idx,
        ct_eval_expr,
        scope,
        dm,
        diag,
        solver.eval_ctx,
        cf_ctx,
        require_comptime=False,
        is_unevaluated=True,
    )
    if did_pop_rt_te:
        cf_ctx.exec.runtime_arg_syms = saved_rt_syms_te^
        cf_ctx.exec.runtime_arg_types = saved_rt_types_te^
    var te_failed_chain = cf_ctx.recursion.last_failed_alias_chain.copy()
    var ct_bound_err: Optional[Tuple[String, FileSpan, String]] = None
    if not ct_bound_err and diag.is_in_spec_scope():
        for si in range(ct_spec_before, len(diag.spec_records)):
            if (
                not diag._spec_discarded[si]
                and diag.spec_records[si].severity == DiagnosticSeverity.error
                and diag.spec_records[si].code == "recursive-decl-cycle"
            ):
                ct_bound_err = (
                    diag.spec_records[si].code,
                    diag.spec_records[si].span,
                    diag.spec_records[si].message,
                )
                break
    if not ct_bound_err:
        for ri in range(ct_diag_before, len(diag.records)):
            if (
                not diag.is_discarded[ri]
                and diag.records[ri].severity == DiagnosticSeverity.error
                and diag.records[ri].code == "recursive-decl-cycle"
            ):
                ct_bound_err = (
                    diag.records[ri].code,
                    diag.records[ri].span,
                    diag.records[ri].message,
                )
                break
    if er.kind == EvalOutcomeKind.error_poisoned:
        var er_did = DiagId.INVALID
        if case .error_pval(ed_te) = er.value:
            er_did = ed_te
        if (
            not ct_bound_err
            and len(te_failed_chain) > 0
            and diag.has_record(er_did)
        ):
            var rec_te = diag.get_record(er_did).copy()
            if (
                rec_te.severity == DiagnosticSeverity.error
                and not _is_nonfatal_ct_eval_fallback_code(rec_te.code)
            ):
                ct_bound_err = (rec_te.code, rec_te.span, rec_te.message)
        if not ct_bound_err and diag.is_in_spec_scope():
            for si in range(ct_spec_before, len(diag.spec_records)):
                if (
                    not diag._spec_discarded[si]
                    and diag.spec_records[si].severity
                    == DiagnosticSeverity.error
                    and (
                        diag.spec_records[si].code == "trait-not-implemented"
                        or diag.spec_records[si].code == "invalid-param-value"
                        or diag.spec_records[si].code == "unsatisfied-where"
                        or diag.spec_records[si].code == "where-violated"
                        or diag.spec_records[si].code
                        == "param-unbound-member-alias"
                        or diag.spec_records[si].code
                        == "param-pos-after-ellipsis"
                        or (
                            diag.spec_records[si].code == "type-mismatch"
                            and "MutOrigin" in diag.spec_records[si].message
                        )
                        or (
                            len(te_failed_chain) > 0
                            and not _is_nonfatal_ct_eval_fallback_code(
                                diag.spec_records[si].code
                            )
                        )
                    )
                ):
                    ct_bound_err = (
                        diag.spec_records[si].code,
                        diag.spec_records[si].span,
                        diag.spec_records[si].message,
                    )
                    break
        if not ct_bound_err:
            for ri in range(ct_diag_before, len(diag.records)):
                if (
                    not diag.is_discarded[ri]
                    and diag.records[ri].severity == DiagnosticSeverity.error
                    and (
                        diag.records[ri].code == "trait-not-implemented"
                        or diag.records[ri].code == "invalid-param-value"
                        or diag.records[ri].code == "unsatisfied-where"
                        or diag.records[ri].code == "where-violated"
                        or diag.records[ri].code == "param-unbound-member-alias"
                        or diag.records[ri].code == "param-pos-after-ellipsis"
                        or (
                            diag.records[ri].code == "type-mismatch"
                            and "MutOrigin" in diag.records[ri].message
                        )
                        or (
                            len(te_failed_chain) > 0
                            and not _is_nonfatal_ct_eval_fallback_code(
                                diag.records[ri].code
                            )
                        )
                    )
                ):
                    ct_bound_err = (
                        diag.records[ri].code,
                        diag.records[ri].span,
                        diag.records[ri].message,
                    )
                    break
    solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
    solver.eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
    if case .some(cbe) = ct_bound_err:
        var prev_te_did = _find_existing_failed_alias_diag(
            cursor, DeclId.INVALID, te_failed_chain
        )
        if prev_te_did.is_valid():
            if not was_spec_te:
                _record_failed_alias_chain(
                    cursor, DeclId.INVALID, te_failed_chain, prev_te_did
                )
            return dm.arenas.types.make_error_type(prev_te_did)
        var did_cbe = solver.eval_ctx._emit_diag(
            diag, cbe[0], cbe[1], cbe[2]
        ) if was_spec_te else diag.emit(cbe[0], cbe[1], cbe[2])
        if did_cbe.is_valid() and not was_spec_te:
            _record_failed_alias_chain(
                cursor, DeclId.INVALID, te_failed_chain, did_cbe
            )
        return dm.arenas.types.make_error_type(did_cbe)
    var fallback_ct_ntv = TypeId.INVALID
    if er.kind != EvalOutcomeKind.error_poisoned:
        var ev_tv = TypeId.INVALID
        match er.value:
            case .type_val(tv) | .singleton_val(tv):
                ev_tv = tv
            case .param_list_val(_, _):
                if is_unpack_star_te:
                    var pl_pe = dm.arenas.param_exprs.intern(
                        ParamExprNode.value(er.value)
                    )
                    return dm.arenas.types.intern(
                        TypeKind.type_projection(
                            TypeId.INVALID, DeclId.INVALID, pl_pe
                        )
                    )
            case .symbolic_param_expr(spe_pack):
                if is_unpack_star_te and spe_pack.is_valid():
                    return dm.arenas.types.intern(
                        TypeKind.type_projection(
                            TypeId.INVALID, DeclId.INVALID, spe_pack
                        )
                    )
                if spe_pack.is_valid() and Int(spe_pack.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .downcast(dc_in_te, _) = (
                        dm.arenas.param_exprs.nodes[Int(spe_pack.raw)]
                    ):
                        var dc_in_u = unwrap_upcast_downcast_pe(dm, dc_in_te)
                        var is_concrete_dc = False
                        var concrete_dc_tv = TypeId.INVALID
                        if dc_in_u.is_valid() and Int(dc_in_u.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(dc_in_u.raw)]:
                                case .value(.type_val(tv_dc)) | .value(
                                    .singleton_val(tv_dc)
                                ) | .type_param(tv_dc, _):
                                    var tvc_dc = pre_align_param(
                                        tv_dc, dm.arenas.types
                                    )
                                    if tvc_dc.is_valid() and Int(
                                        tvc_dc.raw
                                    ) < Int(dm.arenas.types.count()):
                                        match dm.arenas.types.get(tvc_dc).kind:
                                            case (
                                                .type_type()
                                                | .type_projection(_, _, _)
                                                | .trait_type(_)
                                                | .trait_intersection(_)
                                            ):
                                                pass
                                            case _:
                                                is_concrete_dc = True
                                                concrete_dc_tv = tv_dc
                                case _:
                                    pass
                        if is_concrete_dc:
                            ev_tv = concrete_dc_tv
                        else:
                            ev_tv = dm.arenas.types.intern(
                                TypeKind.type_projection(
                                    TypeId.INVALID, DeclId.INVALID, spe_pack
                                )
                            )
                    else:
                        var spe_unw = unwrap_upcast_downcast_pe(dm, spe_pack)
                        if (
                            spe_unw != spe_pack
                            and spe_unw.is_valid()
                            and Int(spe_unw.raw)
                            < len(dm.arenas.param_exprs.nodes)
                        ):
                            match dm.arenas.param_exprs.nodes[Int(spe_unw.raw)]:
                                case .value(.type_val(tv_dc)) | .value(
                                    .singleton_val(tv_dc)
                                ):
                                    ev_tv = tv_dc
                                case .type_param(tv_dc2, _):
                                    ev_tv = tv_dc2
                                case _:
                                    pass
            case _:
                pass
        if ev_tv.is_valid():
            var ntv = _normalize_enclosing_param_index_to_decl(
                ev_tv, cursor.enclosing_type_decl, dm
            )
            var is_ph_idx = False
            if (
                is_type_of_te
                and ntv.is_valid()
                and Int(ntv.raw) < Int(dm.arenas.types.count())
            ):
                var ntv_c = pre_align_param(ntv, dm.arenas.types)
                if case .mlir_index_type() = dm.arenas.types.get(ntv_c).kind:
                    is_ph_idx = True
            var has_downcast_te = _ast_expr_contains_downcast(
                dm.files.asts[Int(cursor.ast_idx)], dm, type_expr
            ) or (
                cf_ctx.exec.self_override_type.is_valid()
                and scope == cf_ctx.exec.self_override_match_scope
            )
            if (
                ntv.is_valid()
                and not is_ph_idx
                and not has_downcast_te
                and not _type_contains_error(ntv, dm)
                and ntv != dm.arenas.types.none_type()
            ):
                var is_attr_te_fast = False
                if te_unp_u.is_valid():
                    if case .attr_ref(_, _, _) = (
                        dm.files.asts[Int(cursor.ast_idx)]
                        .get_expr(te_unp_u)
                        .kind
                    ):
                        is_attr_te_fast = True
                if (
                    cf_ctx.exec.next_opaque_fallback_id == prev_opq_te
                    or (
                        is_attr_te_fast
                        and not is_type_of_te
                        and not _type_contains_opaque_fallback(ntv, dm, cf_ctx)
                    )
                ) and not _needs_ast_param_type_re_eval(ntv, dm):
                    if not is_type_of_te:
                        if case .some(rt_vd) = _find_runtime_var_param_in_type(
                            dm, cursor, ntv
                        ):
                            var vname_rt = String(
                                dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(rt_vd).name_sym
                                )
                            )
                            var msg_rt = (
                                "cannot use a dynamic value '"
                                + vname_rt
                                + "' in parameter list"
                            )
                            var did_rt = solver.eval_ctx._emit_diag(
                                diag,
                                "non-comptime-value-in-comptime",
                                span,
                                msg_rt,
                            ) if was_spec_te else diag.emit(
                                "non-comptime-value-in-comptime",
                                span,
                                msg_rt,
                            )
                            if did_rt.is_valid():
                                return dm.arenas.types.make_error_type(did_rt)
                    return infer_struct_leading_origin_mut_after_alias(
                        ntv, dm, diag, span
                    )
                var ntv_fc = pre_align_param(ntv, dm.arenas.types)
                if ntv_fc.is_valid() and Int(ntv_fc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(_, _) = dm.arenas.types.get(
                        ntv_fc
                    ).kind:
                        fallback_ct_ntv = (
                            infer_struct_leading_origin_mut_after_alias(
                                ntv, dm, diag, span
                            )
                        )

    # Fall back to bidirectional synthesis in comptime mode (handles `Outer2[Int].M` / `Trait & Trait`)
    var prev_scope = cursor.scope
    var prev_ct = cursor.in_comptime_context
    var prev_rt = cursor.has_runtime_builder
    var is_attr_te = False
    var teu_at = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(type_expr)
    if teu_at.is_valid():
        var te_ak = dm.files.asts[Int(cursor.ast_idx)].get_expr(teu_at).kind
        if case .attr_ref(_, _, _) = te_ak:
            is_attr_te = True
    cursor.scope = scope
    cursor.in_comptime_context = not is_attr_te
    cursor.has_runtime_builder = False
    var av = hooks.synthesize(cursor, cf_ctx, solver, dm, diag, type_expr)
    cursor.scope = prev_scope
    cursor.in_comptime_context = prev_ct
    cursor.has_runtime_builder = prev_rt

    if case .error_val(d) = av:
        var ed = d if d.is_valid() else diag.emit(
            "invalid-type-expr", span, "invalid type expression"
        )
        return dm.arenas.types.make_error_type(ed)
    if case .cvalue_idx(cvi) = av:
        if Int(cvi) < len(solver.m4.cvalues):
            var cv = solver.m4.cvalues[Int(cvi)].copy()
            if dm.arenas.types.is_error_type(cv.type_id):
                return cv.type_id
            var res_eval_t = TypeId.INVALID
            if case .some(pv) = cv.pval:
                if case .type_val(tv) = pv:
                    var rtv = resolve_type_projection_sema(
                        tv, solver, dm, diag, span
                    )
                    if rtv.is_valid() and rtv != dm.arenas.types.type_type():
                        res_eval_t = _normalize_enclosing_param_index_to_decl(
                            rtv, cursor.enclosing_type_decl, dm
                        )
                elif case .singleton_val(tv) = pv:
                    var rtv = resolve_type_projection_sema(
                        tv, solver, dm, diag, span
                    )
                    if rtv.is_valid() and rtv != dm.arenas.types.type_type():
                        res_eval_t = _normalize_enclosing_param_index_to_decl(
                            rtv, cursor.enclosing_type_decl, dm
                        )
            if not res_eval_t.is_valid():
                if case .some(inner) = _is_meta_type_val(dm, cv.type_id):
                    var r_in = resolve_type_projection_sema(
                        inner, solver, dm, diag, span
                    )
                    res_eval_t = _normalize_enclosing_param_index_to_decl(
                        r_in, cursor.enclosing_type_decl, dm
                    )
                elif (
                    pre_align_param(cv.type_id, dm.arenas.types)
                    == dm.arenas.types.non_struct_type()
                ):
                    res_eval_t = dm.arenas.types.type_type()
                else:
                    # Advisory A3: reject non-type value-returning calls in type position
                    # (e.g. `def __type_of(x: Int) -> Int:` used in `var a: __type_of(1) = 2`).
                    var is_non_type_call_te = False
                    if not is_type_of_te and te_u.is_valid():
                        var te_ek_c = (
                            dm.files.asts[Int(cursor.ast_idx)]
                            .get_expr(te_u)
                            .kind
                        )
                        if case .call(_, _) = te_ek_c:
                            var cv_tc = pre_align_param(
                                cv.type_id, dm.arenas.types
                            )
                            if cv_tc.is_valid() and Int(cv_tc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(cv_tc).kind:
                                    case (
                                        .struct_type(_, _)
                                        | .mlir_int_type(_, _)
                                        | .mlir_index_type()
                                        | .pop_int_literal_type()
                                        | .pop_float_literal_type()
                                        | .simd_type(_, _)
                                        | .string_type()
                                        | .dtype_type()
                                        | .fn_type(_, _, _, _)
                                    ):
                                        is_non_type_call_te = True
                                    case _:
                                        pass
                    if is_non_type_call_te:
                        var did_et = solver.eval_ctx._emit_diag(
                            diag,
                            "expected-type",
                            span,
                            "expected a type, not a value",
                        ) if was_spec_te else diag.emit(
                            "expected-type",
                            span,
                            "expected a type, not a value",
                        )
                        return dm.arenas.types.make_error_type(did_et)
                    var r_ct = resolve_type_projection_sema(
                        cv.type_id, solver, dm, diag, span
                    )
                    res_eval_t = _normalize_enclosing_param_index_to_decl(
                        r_ct, cursor.enclosing_type_decl, dm
                    )
            if res_eval_t.is_valid():
                res_eval_t = infer_struct_leading_origin_mut_after_alias(
                    res_eval_t, dm, diag, span
                )
            # `TypeList[...][idx]` in type position is a symbolic element type, never `TypeList`
            var res_c_tl = pre_align_param(res_eval_t, dm.arenas.types)
            if res_c_tl.is_valid() and Int(res_c_tl.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(tl_sd_r, _) = dm.arenas.types.get(
                    res_c_tl
                ).kind:
                    var tl_sd = unwrap_import_decl_fast(dm, tl_sd_r)
                    if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                        tl_sd,
                        dm.arenas.decls,
                        dm.arenas.interner,
                        StdSymbolKind.type_list,
                    ):
                        var teu_tl = dm.files.asts[
                            Int(cursor.ast_idx)
                        ].unwrap_parens(type_expr)
                        if teu_tl.is_valid():
                            var te_tlk = (
                                dm.files.asts[Int(cursor.ast_idx)]
                                .get_expr(teu_tl)
                                .kind
                            )
                            if case .subscript(tl_sb, _) = te_tlk:
                                var tl_sbu = dm.files.asts[
                                    Int(cursor.ast_idx)
                                ].unwrap_parens(tl_sb)
                                if tl_sbu.is_valid():
                                    var tl_sbk = (
                                        dm.files.asts[Int(cursor.ast_idx)]
                                        .get_expr(tl_sbu)
                                        .kind
                                    )
                                    if case .call(_, _) = tl_sbk:
                                        return dm.arenas.types.type_type()
            if fallback_ct_ntv.is_valid():
                var use_fb_ct = False
                var r_fc = pre_align_param(res_eval_t, dm.arenas.types)
                if not r_fc.is_valid() or Int(r_fc.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    use_fb_ct = True
                else:
                    match dm.arenas.types.get(r_fc).kind:
                        case (
                            .type_type()
                            | .non_struct_type()
                            | .generator_type(_, _, _)
                            | .mlir_deferred_type(_)
                            | .none_type()
                        ):
                            use_fb_ct = True
                        case _:
                            pass
                if use_fb_ct:
                    return fallback_ct_ntv
            return res_eval_t
    if fallback_ct_ntv.is_valid():
        return fallback_ct_ntv
    return dm.arenas.types.type_type()


def _specialize_mojo_source_anytype_return(
    hooks: InferHooks,
    fd_raw: DeclId,
    explicit_param_ops: List[CallOperand],
    self_tid: TypeId,
    cur_ret: TypeId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    """Specializes a `mojo_source` function's `AnyType` return annotation (e.g. `KindPayload[id, ...]`)
    using bound call-site explicit/inferred comptime parameters.
    """
    var ret_c = pre_align_param(cur_ret, dm.arenas.types)
    if (
        (
            ret_c != dm.arenas.types.type_type()
            and ret_c != dm.arenas.types.none_type()
        )
        or len(explicit_param_ops) == 0
        or not dm.arenas.decls.is_valid_id(fd_raw)
    ):
        return cur_ret
    var fd = _unwrap_import_decl_for_param_inf(dm, diag, solver, fd_raw, span)
    if not dm.arenas.decls.is_valid_id(fd):
        return cur_ret
    var ent = dm.arenas.decls.get_entry(fd).copy()
    if (
        ent.source_kind != DeclOriginSource.mojo_source
        or ent.kind != DeclKind.fn_decl
        or not dm.arenas.decls.has_signature(fd)
    ):
        return cur_ret
    var ref_opt = dm.decl_ast_ref.find(fd)
    if not ref_opt:
        return cur_ret
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return cur_ret
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return cur_ret
    var ret_expr = ExprId.INVALID
    var sk = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
    if case .def_decl(dd_idx) = sk:
        ret_expr = (
            dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx).sig.return_type
        )
    if not ret_expr.is_valid() or (
        ret_c == dm.arenas.types.none_type()
        and _expr_is_none_lit(dm, ast_idx, ret_expr)
    ):
        return cur_ret
    var fsig = dm.arenas.decls.get_signature(fd).copy()
    var f_unp = _unpack_fn_or_generator_sig(
        dm.arenas.types, pre_align_param(fsig.type_id, dm.arenas.types)
    )
    if not f_unp:
        return cur_ret
    var pspan = dm.arenas.decls.get_param_specs(fd)
    if pspan.is_empty():
        pspan = f_unp.value()[0]
    var pview = dm.arenas.types.fn_param_slice_view(pspan)
    var pspecs = List[M3FnParamSpec](capacity=len(pview))
    for i in range(len(pview)):
        pspecs.append(
            M3FnParamSpec(
                pview[i], ParamPassingMode.from_passing_kind(pview[i].passing)
            )
        )
    if len(pspecs) == 0:
        return cur_ret
    var _sp_p1 = diag.begin_spec_scope()
    var p_assign = assign_operands_to_pogs(
        ImmSpan(pspecs),
        ImmSpan(explicit_param_ops),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        span,
        is_param_list=True,
        is_speculative=True,
    )
    diag.end_spec_scope_rollback(_sp_p1)
    if not p_assign.success:
        return cur_ret
    var n_slots = len(pspecs)
    var slots = List[ParamInfSlot](capacity=n_slots)
    var env = ParamMatcherEnv()
    var fpdecls_v = dm.arenas.decls.decl_ids_view(fsig.param_decls)
    var fpdecls = List[DeclId](capacity=len(fpdecls_v))
    for i in range(len(fpdecls_v)):
        fpdecls.append(fpdecls_v[i])
    var _sp_p2 = diag.begin_spec_scope()
    _init_param_slots_from_assign(
        fd,
        pspecs,
        p_assign.explicit_vals,
        p_assign.explicit_exprs,
        p_assign.explicit_types,
        p_assign.explicitly_unbound,
        p_assign.slot_operand_indices,
        ImmSpan(explicit_param_ops),
        True,
        True,
        False,
        False,
        DeclId.INVALID,
        TypeId.INVALID,
        SliceSpan.EMPTY,
        slots,
        env,
        solver,
        dm,
        diag,
        span,
    )
    diag.end_spec_scope_rollback(_sp_p2)
    var matcher = ParamMatcher()
    var hook = OverloadImplicitConvertHook(allow_chaining=False)
    for si in range(n_slots):
        if (
            slots[si].state == ParamSlotState.deferred_explicit
            and slots[si].deferred_type.is_valid()
        ):
            var d_act = resolve_type_projection_sema(
                slots[si].deferred_type, solver, dm, diag, span
            )
            var d_exp = resolve_type_projection_sema(
                slots[si].spec.base.type_id, solver, dm, diag, span
            )
            var _sp_p3 = diag.begin_spec_scope()
            var m = matcher.match_types_with_slots(
                d_act,
                d_exp,
                slots,
                env,
                hook,
                solver,
                dm,
                diag,
                span,
                allow_implicit=False,
                is_speculative=True,
            )
            var mok = True
            match m.outcome:
                case .failed() | .poisoned(_):
                    mok = False
                case _:
                    pass
            if not mok:
                _ = align_struct_param_slots_env(
                    d_act,
                    d_exp,
                    slots,
                    env,
                    matcher,
                    hook,
                    solver,
                    dm,
                    diag,
                    span,
                )
            diag.end_spec_scope_rollback(_sp_p3)
            if (
                si < len(p_assign.explicit_vals)
                and p_assign.explicit_vals[si].__bool__()
            ):
                slots[si].value = p_assign.explicit_vals[si]
                slots[si].state = ParamSlotState.bound_explicit
    var saved_fid = cursor.file_id
    var saved_ast = cursor.ast_idx
    var saved_scope = cursor.scope
    var saved_enc = cursor.enclosing_decl
    var saved_enc_t = cursor.enclosing_type_decl
    var saved_sym_cvals = cursor.local_sym_cvalues.copy()
    var saved_sym_decls = cursor.local_sym_decls.copy()
    var eval_frame_mark = solver.eval_ctx.push_frame()
    cursor.file_id = fid
    cursor.ast_idx = ast_idx
    cursor.scope = (
        fsig.members_scope if fsig.members_scope.is_valid() else ent.scope
    )
    cursor.enclosing_decl = fd
    var enc_td = DeclId.INVALID
    if dm.arenas.decls.is_valid_id(ent.parent_decl):
        var up = _unwrap_import_decl(dm, diag, ent.parent_decl, span)
        if dm.arenas.decls.is_valid_id(up):
            var uk = dm.arenas.decls.get_entry(up).kind
            if (
                uk == DeclKind.struct_decl
                or uk == DeclKind.enum_decl
                or uk == DeclKind.union_decl
            ):
                enc_td = up
    cursor.enclosing_type_decl = enc_td
    cursor.local_sym_decls = Dict[UInt32, DeclId]()
    if self_tid.is_valid():
        var self_o = dm.arenas.origins.intern_untracked_origin(
            OriginMutability.imm()
        )
        cursor.local_sym_cvalues[StringInterner.SYM_SELF] = CValue(
            self_tid, self_o, ValueCategory.lvalue, False, None
        )
        if case .some(st_t) = _extract_struct_type_and_params(
            dm.arenas.types, self_tid
        ):
            if dm.arenas.decls.is_valid_id(
                st_t[0]
            ) and dm.arenas.decls.has_signature(st_t[0]):
                var spds = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(st_t[0]).param_decls
                )
                var spvs = dm.arenas.types.param_slice_view(st_t[1])
                var ns_b = len(spds) if len(spds) < len(spvs) else len(spvs)
                for si in range(ns_b):
                    var snm_s = dm.arenas.decls.get_entry(spds[si]).name_sym
                    if spvs[si].is_valid() and Int(spvs[si].raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(spv_v) = dm.arenas.param_exprs.nodes[
                            Int(spvs[si].raw)
                        ]:
                            solver.eval_ctx.bind_local(snm_s, spv_v)
    for si in range(n_slots):
        if case .some(pv) = slots[si].value:
            if si < len(fpdecls):
                solver.eval_ctx.bind_decl(fpdecls[si], pv)
            var psym = slots[si].spec.base.name_sym
            if psym != 0:
                solver.eval_ctx.bind_local(psym, pv)
                var _sp_p4 = diag.begin_spec_scope()
                var pt_b = _pvalue_type_id(pv, solver, dm, diag, span)
                diag.end_spec_scope_rollback(_sp_p4)
                cursor.local_sym_cvalues[psym] = CValue(
                    pt_b,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](pv),
                )
    var _sp_p5 = diag.begin_spec_scope()
    var r_tok = solver.begin_trial(diag)
    var spec_rt = _eval_type_expr(
        hooks, cursor, cf_ctx, solver, dm, diag, ret_expr, cursor.scope
    )
    solver.rollback_trial(r_tok, diag)
    diag.end_spec_scope_rollback(_sp_p5)
    cursor.file_id = saved_fid
    cursor.ast_idx = saved_ast
    cursor.scope = saved_scope
    cursor.enclosing_decl = saved_enc
    cursor.enclosing_type_decl = saved_enc_t
    cursor.local_sym_cvalues = saved_sym_cvals^
    cursor.local_sym_decls = saved_sym_decls^
    solver.eval_ctx.pop_frame(eval_frame_mark)
    if spec_rt.is_valid() and not dm.arenas.types.is_error_type(spec_rt):
        var sr_res = resolve_type_projection_sema(
            spec_rt, solver, dm, diag, span
        )
        var sr_c = pre_align_param(sr_res, dm.arenas.types)
        if sr_c.is_valid() and Int(sr_c.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(sr_c).kind:
                case (
                    .struct_type(_, _)
                    | .tuple_type(_)
                    | .simd_type(_, _)
                    | .pointer_type(_, _, _)
                    | .ref_type(_, _, _)
                    | .fn_type(_, _, _, _)
                    | .variant_type(_)
                    | .untagged_union_type(_)
                    | .dtype_type()
                    | .string_type()
                    | .mlir_int_type(_, _)
                    | .mlir_index_type()
                    | .pop_int_literal_type()
                    | .pop_float_literal_type()
                    | .pop_array_type(_, _)
                    | .pop_union_type(_)
                ):
                    return sr_res
                case _:
                    pass
    return cur_ret


def _is_parametric_alias_decl_expr(
    cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> Bool:
    if not _has_ast(cursor, dm) or not expr.is_valid():
        return False
    var u = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(expr)
    if not u.is_valid():
        return False
    var ukind = dm.files.asts[Int(cursor.ast_idx)].get_expr(u).kind
    if case .decl_ref(sym, _) = ukind:
        var sym_u: UInt32 = sym
        var hits: List[DeclId]
        try:
            hits = dm.lookup_in_scope_with_wildcards(
                diag, cursor.scope, sym_u, span
            )
        except:
            hits = List[DeclId]()
        if len(hits) == 0:
            hits = dm.lookup_prelude_symbol(diag, sym_u)
        for hi in range(len(hits)):
            var d = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, hits[hi], span
            )
            if (
                dm.arenas.decls.is_valid_id(d)
                and dm.arenas.decls.get_entry(d).kind == DeclKind.alias_decl
            ):
                if not dm.arenas.decls.has_signature(d):
                    try:
                        _ = solver.materialize_decl_sig(dm, diag, d, span)
                    except:
                        pass
                if dm.arenas.decls.has_signature(d):
                    var sig = dm.arenas.decls.get_signature(d).copy()
                    var psp = dm.arenas.decls.get_param_specs(d)
                    if (
                        not sig.param_decls.is_empty()
                        or not psp.is_empty()
                        or _is_generator_type(dm.arenas.types, sig.type_id)
                    ):
                        return True
    return False


def _eval_fn_type_ast(
    hooks: InferHooks,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    sig_idx: UInt32,
    scope: ScopeId,
) -> TypeId:
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var sig = ast.get_fn_sig(sig_idx)
    var pv = ast.view_params(sig.params)
    var tparams_copy = List[AstParamSpec](capacity=len(pv))
    for i in range(len(pv)):
        tparams_copy.append(pv[i])
    var av = ast.view_params(sig.args)
    var params_copy = List[AstParamSpec](capacity=len(av))
    for i in range(len(av)):
        params_copy.append(av[i])
    var fn_allowed_syms = Set[UInt32]()
    for i in range(len(tparams_copy)):
        if tparams_copy[i].name_sym != 0:
            fn_allowed_syms.add(tparams_copy[i].name_sym)
    for i in range(len(params_copy)):
        if params_copy[i].name_sym != 0:
            fn_allowed_syms.add(params_copy[i].name_sym)
    var a_specs = List[FnParamSpec](capacity=len(params_copy))
    for i in range(len(params_copy)):
        var at = dm.arenas.types.type_type()
        if params_copy[i].ref_origin_expr.is_valid():
            if case .some(ao_err) = _validate_ref_origin_expr(
                cursor,
                dm,
                diag,
                params_copy[i].ref_origin_expr,
                scope,
                fn_allowed_syms,
            ):
                at = dm.arenas.types.make_error_type(ao_err)
        var a_name_sym = params_copy[i].name_sym
        if not dm.arenas.types.is_error_type(at):
            if params_copy[i].type_expr.is_valid():
                at = _eval_type_expr(
                    hooks,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    params_copy[i].type_expr,
                    scope,
                )
            elif a_name_sym != 0 and (
                params_copy[i].passing == AstPassingKind.variadic_pos
                or params_copy[i].passing == AstPassingKind.variadic_pack
            ):
                if case .some(v_at2) = _eval_type_sym_in_scope(
                    a_name_sym, scope, solver, dm, diag, sig.span
                ):
                    at = v_at2
                    a_name_sym = 0
        a_specs.append(
            FnParamSpec(
                a_name_sym,
                at,
                _map_ast_arg_convention(params_copy[i].convention),
                _map_ast_passing_kind(params_copy[i].passing),
                params_copy[i].default_expr.is_valid(),
                ParamExprId.INVALID,
            )
        )
    var rt = _eval_type_expr(
        hooks, cursor, cf_ctx, solver, dm, diag, sig.return_type, scope
    ) if (
        sig.return_type.is_valid()
        and not _expr_is_none_lit(dm, cursor.ast_idx, sig.return_type)
    ) else dm.arenas.types.none_type()
    var raw_err_t = _eval_type_expr(
        hooks, cursor, cf_ctx, solver, dm, diag, sig.error_type, scope
    ) if sig.error_type.is_valid() else TypeId.INVALID
    var err_t = _normalize_never_error_type_fn(
        dm.arenas,
        dm.files,
        dm.import_resolved_target,
        raw_err_t,
        sig.error_type,
        cursor.ast_idx,
    )
    var sig_is_c_abi = (
        sig.abi_sym != 0 and dm.arenas.interner.resolve_ref(sig.abi_sym) == "C"
    )
    var empty_tp = List[FnParamSpec]()
    var empty_ad = List[DeclId]()
    var sig_acc_res = dm.lower_and_validate_access_sets(
        diag,
        cursor.file_id,
        Int(cursor.ast_idx),
        scope,
        DeclId.INVALID,
        DeclId.INVALID,
        empty_tp,
        a_specs,
        empty_ad,
        sig.access_specs,
        emit_diags=True,
    )
    var meta = FnMetadata(
        sig.is_raising,
        err_t,
        False,
        False,
        False,
        sig_is_c_abi,
        sig.is_thin,
        sig.is_async,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
        sig.nested_origin_access,
        sig_acc_res[0],
    )
    var midx = dm.arenas.types.intern_fn_metadata(meta)
    return dm.arenas.types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            dm.arenas.types.intern_fn_param_slice(ImmSpan(a_specs)),
            rt,
            midx,
        )
    )


def _normalize_decl_param_index_to_decl(
    tid: TypeId,
    owner_decl: DeclId,
    mut dm: DeclMaterializer,
    target_depth: UInt16 = 0,
) -> TypeId:
    """DAG-memoized normalization of `param_index_type(target_depth + d, k)` /
    `param_index_ref(target_depth + d, k, m)` (tracking binder depth inside
    `fn_type`/`generator_type`) to `owner_decl`'s `param_decl_type(pd)` /
    `param_decl_ref`, via `ir/transform.mojo`.
    """
    if (
        not tid.is_valid()
        or not dm.arenas.decls.is_valid_id(owner_decl)
        or not dm.arenas.decls.has_signature(owner_decl)
    ):
        return tid
    var pdecl_v = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(owner_decl).param_decls
    )
    if len(pdecl_v) == 0:
        return tid
    var enc_pds = List[DeclId](capacity=len(pdecl_v))
    for i in range(len(pdecl_v)):
        enc_pds.append(pdecl_v[i])
    var hook = IndexToDeclHook(
        ImmSpan(enc_pds),
        target_depth=target_depth,
        track_depth=True,
        unwrap_upcast_downcast=False,
    )
    return run_ir_transform_type(
        tid,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        hook,
    )


def _normalize_enclosing_param_index_to_decl(
    tid: TypeId,
    enc_type: DeclId,
    mut dm: DeclMaterializer,
    depth: Int = 0,
) -> TypeId:
    """DAG-memoized normalization of depth-1 `param_index_type(1, k)` /
    `param_index_ref(1, k, m)` inside a method body/signature to the enclosing
    type's `param_decl_type(pd)` / `param_decl_ref`, via `ir/transform.mojo`.
    """
    _ = depth
    return _normalize_decl_param_index_to_decl(
        tid, enc_type, dm, target_depth=1
    )


def _type_has_unresolved_placeholder(
    tid: TypeId, dm: DeclMaterializer, depth: Int = 0
) -> Bool:
    """Iterative BFS O(|V|) DAG-memoized check for unresolved placeholders
    (`type_type`/`non_struct_type`/`error_type`/`mlir_deferred_type`/
    `generator_type`) across `struct_type`, `fn_type`, `tuple_type`,
    `pointer_type`, `ref_type`, and `meta_type`, WITHOUT falsely flagging
    concrete unparameterized structs like `Origin` inside `Span[Byte, _]`
    or `std.TypeList`'s meta-kind slot."""
    _ = depth
    if not tid.is_valid():
        return False
    var queue = List[TypeId]()
    queue.append(tid)
    var q_head = 0
    var seen = Set[UInt32]()
    while q_head < len(queue):
        var cur_tid = queue[q_head]
        q_head += 1
        if not cur_tid.is_valid():
            continue
        var ct = pre_align_param(cur_tid, dm.arenas.types)
        if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
            continue
        if ct.raw in seen:
            continue
        seen.add(ct.raw)
        match dm.arenas.types.get(ct).kind:
            case (
                .type_type()
                | .non_struct_type()
                | .error_type(_)
                | .mlir_deferred_type(_)
                | .generator_type(_, _, _)
            ):
                return True
            case .tuple_type(tspan):
                var tv = dm.arenas.types.type_slice_view(tspan)
                for i in range(len(tv)):
                    if tv[i].is_valid():
                        queue.append(tv[i])
            case .pointer_type(inner, _, _) | .ref_type(
                inner, _, _
            ) | .meta_type(inner):
                if inner.is_valid():
                    queue.append(inner)
            case .fn_type(_, aspan, ret_t, meta_idx):
                if ret_t.is_valid():
                    queue.append(ret_t)
                var apv = dm.arenas.types.fn_param_slice_view(aspan)
                for i in range(len(apv)):
                    if apv[i].type_id.is_valid():
                        queue.append(apv[i].type_id)
                if dm.arenas.types.has_fn_metadata(meta_idx):
                    var err_t = dm.arenas.types.fn_metadata(meta_idx).error_type
                    if err_t.is_valid():
                        var err_c = pre_align_param(err_t, dm.arenas.types)
                        var is_default_err = False
                        if err_c.is_valid() and Int(err_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .mlir_deferred_type(esym) = (
                                dm.arenas.types.get(err_c).kind
                            ):
                                if (
                                    StdSymbols.classify_sym(
                                        esym, dm.arenas.interner
                                    )[0]
                                    == StdSymbolKind.error
                                ):
                                    is_default_err = True
                        if not is_default_err:
                            queue.append(err_t)
            case .struct_type(sd_raw, pspan):
                var sd_u = unwrap_import_decl_fast(dm, sd_raw)
                if pspan.is_empty():
                    if dm.arenas.decls.is_valid_id(sd_u):
                        var gp_span = dm.arenas.decls.get_param_specs(sd_u)
                        if gp_span.is_empty() and dm.arenas.decls.has_signature(
                            sd_u
                        ):
                            var st_u = pre_align_param(
                                dm.arenas.decls.get_signature(sd_u).type_id,
                                dm.arenas.types,
                            )
                            if st_u.is_valid() and Int(st_u.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .type_signature(ps_u) = (
                                    dm.arenas.types.get(st_u).kind
                                ):
                                    gp_span = ps_u
                        if not gp_span.is_empty():
                            var gp_v = dm.arenas.types.fn_param_slice_view(
                                gp_span
                            )
                            for gi in range(len(gp_v)):
                                if (
                                    not gp_v[gi].has_default
                                    and gp_v[gi].passing
                                    != PassingKind.infer_only
                                    and gp_v[gi].passing != PassingKind.implicit
                                    and gp_v[gi].passing
                                    != PassingKind.variadic_types
                                    and gp_v[gi].passing
                                    != PassingKind.variadic_vals
                                ):
                                    return True
                    continue
                var is_std_tl = dm.arenas.std_symbols.is_kind(
                    sd_u, StdSymbolKind.type_list
                )
                var pv = dm.arenas.types.param_slice_view(pspan)
                var start_i = 1 if (is_std_tl and len(pv) >= 2) else 0
                for i in range(start_i, len(pv)):
                    var ppe = unwrap_upcast_downcast_pe(dm, pv[i])
                    if ppe.is_valid() and Int(ppe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(ppe.raw)]:
                            case .value(.type_val(it0)) | .value(
                                .singleton_val(it0)
                            ) | .type_param(it0, _):
                                if it0.is_valid():
                                    queue.append(it0)
                            case .value(.struct_val(sv_ty, _)):
                                if sv_ty.is_valid():
                                    queue.append(sv_ty)
                            case .value(
                                .param_list_val(_, pl_sp)
                            ) | .param_list_concat(pl_sp, _):
                                var pl_els = (
                                    dm.arenas.param_exprs._snapshot_args(pl_sp)
                                )
                                for pi in range(len(pl_els)):
                                    var ple = unwrap_upcast_downcast_pe(
                                        dm, pl_els[pi]
                                    )
                                    if ple.is_valid() and Int(ple.raw) < len(
                                        dm.arenas.param_exprs.nodes
                                    ):
                                        match dm.arenas.param_exprs.nodes[
                                            Int(ple.raw)
                                        ]:
                                            case .value(
                                                .type_val(it1)
                                            ) | .value(
                                                .singleton_val(it1)
                                            ) | .type_param(
                                                it1, _
                                            ):
                                                if it1.is_valid():
                                                    queue.append(it1)
                                            case _:
                                                pass
                            case _:
                                pass
            case _:
                pass
    return False


def _ast_type_expr_has_subscript_or_fn(ast: FileAstArena, expr: ExprId) -> Bool:
    """True when an AST type annotation contains a member-type subscript
    (`Outer2[Int].M[Plain]`) or `fn_type` (`def(OnlySpecial[Plain]) thin -> Int`),
    ensuring Phase 3 AST re-evaluation validates chained alias & nested fn bounds
    without disturbing already-materialized variadic/keyword structs like `VariadicPack`.
    """
    if not expr.is_valid():
        return False
    var stack: List[ExprId] = [expr]
    var steps = 0
    while len(stack) > 0 and steps < 256:
        steps += 1
        var cur = ast.unwrap_parens(stack.pop())
        if not cur.is_valid():
            continue
        match ast.get_expr(cur).kind:
            case (
                .fn_type(_)
                | .magic_call(AstMagicKind.magic_type_of, _)
                | .call(_, _)
            ):
                return True
            case .subscript(base, args_span):
                var bu = ast.unwrap_parens(base)
                if bu.is_valid():
                    if case .attr_ref(_, _, _) = ast.get_expr(bu).kind:
                        return True
                    stack.append(bu)
                var av = ast.view_call_args(args_span)
                for i in range(len(av)):
                    stack.append(av[i].value)
            case .attr_ref(base, _, _):
                stack.append(base)
            case .binary_op(_, lhs, rhs):
                stack.append(lhs)
                stack.append(rhs)
            case .tuple_lit(sp):
                var ev = ast.view_expr_ids(sp)
                for i in range(len(ev)):
                    stack.append(ev[i])
            case _:
                pass
    return False


def _ast_type_expr_has_non_self_attr_ref(
    ast: FileAstArena, expr: ExprId
) -> Bool:
    """True when an AST type annotation contains an attribute projection whose
    base is not bare `Self` (e.g. `Outer.Alias`, `Outer2.M[String]`,
    `List[Outer.Alias]`), ensuring Phase 3 validates unbound outer params via
    `find_unbound_outer_param_in_member_alias` even without a trailing subscript.
    """
    if not expr.is_valid():
        return False
    var stack: List[ExprId] = [expr]
    var steps = 0
    while len(stack) > 0 and steps < 256:
        steps += 1
        var cur = ast.unwrap_parens(stack.pop())
        if not cur.is_valid():
            continue
        match ast.get_expr(cur).kind:
            case .attr_ref(base, _, _):
                var bu = ast.unwrap_parens(base)
                if bu.is_valid():
                    var is_bare_self = False
                    if case .decl_ref(bsym, _) = ast.get_expr(bu).kind:
                        if bsym == StringInterner.SYM_SELF_TYPE:
                            is_bare_self = True
                    if not is_bare_self:
                        return True
            case .subscript(base, args_span):
                stack.append(base)
                var av = ast.view_call_args(args_span)
                for i in range(len(av)):
                    stack.append(av[i].value)
            case .binary_op(_, lhs, rhs):
                stack.append(lhs)
                stack.append(rhs)
            case .unary_op(_, inner):
                stack.append(inner)
            case .tuple_lit(sp):
                var ev = ast.view_expr_ids(sp)
                for i in range(len(ev)):
                    stack.append(ev[i])
            case .fn_type(_):
                return True
            case _:
                pass
    return False


def _origin_has_method_param(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    oid: OriginId,
    enc_u: DeclId,
) -> Bool:
    if not oid.is_valid() or Int(oid.raw) >= Int(dm.arenas.origins.count()):
        return False
    var work_o = List[OriginId]()
    var seen_o = Set[OriginId]()
    work_o.append(oid)
    while len(work_o) > 0:
        var cur_o = work_o.pop()
        if (
            not cur_o.is_valid()
            or Int(cur_o.raw) >= Int(dm.arenas.origins.count())
            or cur_o in seen_o
        ):
            continue
        seen_o.add(cur_o)
        match dm.arenas.origins.get(cur_o):
            case .param_decl_ref(opd, _):
                var opd_c = opd
                if dm.arenas.decls.is_valid_id(opd_c):
                    var o_ent = dm.arenas.decls.get_entry(opd_c).copy()
                    var o_par = _unwrap_import_decl(
                        dm, diag, o_ent.parent_decl, FileSpan.INVALID
                    )
                    if not (
                        o_ent.kind == DeclKind.param_decl
                        and enc_u.is_valid()
                        and o_par == enc_u
                    ):
                        return True
            case .param_index_ref(odepth, _, _) | .implicit_origin_ref(
                odepth, _, _
            ):
                if odepth > 0 or not enc_u.is_valid():
                    return True
            case .origin_union(usp, _):
                var uv = dm.arenas.origins.snapshot_union_ids(usp)
                for ui in range(len(uv)):
                    work_o.append(uv[ui])
            case .origin_mut_cast(_, sub_o) | .origin_subtree(
                sub_o, _
            ) | .origin_field(sub_o, _, _, _) | .origin_element(
                sub_o, _, _
            ) | .interior_origin(
                sub_o, _, _
            ):
                work_o.append(sub_o)
            case _:
                pass
    return False


def _is_assoc_or_deferred_witness_type(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    tid: TypeId,
    enclosing_struct: DeclId,
) -> Bool:
    """Iterative visited-set check: True only when `tid` contains an unresolved
    associated-type projection, MLIR deferred type, `type_type`, or a method-level
    generic param (NOT a rigid parameter of `enclosing_struct` like `T` in `Box[T]`).
    """
    if not tid.is_valid():
        return False
    var enc_u = _unwrap_import_decl(
        dm, diag, enclosing_struct, FileSpan.INVALID
    ) if dm.arenas.decls.is_valid_id(enclosing_struct) else DeclId.INVALID
    var work_t = List[TypeId]()
    var seen_t = Set[TypeId]()
    work_t.append(tid)
    while len(work_t) > 0:
        var cur = work_t.pop()
        if not cur.is_valid():
            continue
        var ct = pre_align_param(cur, dm.arenas.types)
        if (
            not ct.is_valid()
            or Int(ct.raw) >= Int(dm.arenas.types.count())
            or ct in seen_t
        ):
            continue
        seen_t.add(ct)
        match dm.arenas.types.get(ct).kind:
            case (
                .type_projection(_, _, _)
                | .param_list_type(_)
                | .mlir_deferred_type(_)
                | .type_type()
            ):
                return True
            case .param_decl_type(pd):
                var pd_c = pd
                if dm.arenas.decls.is_valid_id(pd_c):
                    var pd_ent = dm.arenas.decls.get_entry(pd_c).copy()
                    var p_par = _unwrap_import_decl(
                        dm,
                        diag,
                        pd_ent.parent_decl,
                        FileSpan.INVALID,
                    )
                    if (
                        pd_ent.kind == DeclKind.param_decl
                        and enc_u.is_valid()
                        and p_par == enc_u
                    ):
                        continue
                    if pd_ent.name_sym == StringInterner.SYM_SELF_TYPE:
                        continue
                return True
            case .param_index_type(pdepth, _):
                if (
                    pdepth == 0
                    and enc_u.is_valid()
                    and dm.arenas.decls.has_signature(enc_u)
                    and not dm.arenas.decls.get_signature(
                        enc_u
                    ).param_decls.is_empty()
                ):
                    continue
                return True
            case .ref_type(inner, ro_id, _):
                var inner_c = inner
                var ro_c = ro_id
                if _origin_has_method_param(dm, diag, ro_c, enc_u):
                    return True
                work_t.append(inner_c)
            case .pointer_type(inner, _, _) | .meta_type(inner):
                work_t.append(inner)
            case .tuple_type(elems):
                var ev = dm.arenas.types.type_slice_view(elems)
                for i in range(len(ev)):
                    work_t.append(ev[i])
            case .fn_type(p_sp, a_sp, ret_t, meta_id):
                var p_sp_c = p_sp
                var a_sp_c = a_sp
                var ret_c = ret_t
                var meta_c = meta_id
                var pv_fn = _snapshot_fn_params(dm.arenas.types, p_sp_c)
                for i in range(len(pv_fn)):
                    work_t.append(pv_fn[i].type_id)
                var av_fn = _snapshot_fn_params(dm.arenas.types, a_sp_c)
                for i in range(len(av_fn)):
                    work_t.append(av_fn[i].type_id)
                work_t.append(ret_c)
                if Int(meta_c) < len(dm.arenas.types._fn_metadata_pool):
                    var err_t = dm.arenas.types.fn_metadata(meta_c).error_type
                    if err_t.is_valid():
                        work_t.append(err_t)
            case .struct_type(_, pspan):
                var pspan_c = pspan
                var pv = dm.arenas.types.param_slice_view(pspan_c)
                var pe_work = List[ParamExprId](capacity=len(pv))
                var pe_seen = Set[ParamExprId]()
                for i in range(len(pv)):
                    pe_work.append(pv[i])
                while len(pe_work) > 0:
                    var pe_raw = pe_work.pop()
                    var pe = unwrap_upcast_downcast_pe(dm, pe_raw)
                    if (
                        not pe.is_valid()
                        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
                        or pe in pe_seen
                    ):
                        continue
                    pe_seen.add(pe)
                    var pe_node = dm.arenas.param_exprs.nodes[Int(pe.raw)]
                    match pe_node:
                        case .value(.type_val(tv)) | .value(
                            .singleton_val(tv)
                        ) | .type_param(tv, _):
                            work_t.append(tv)
                        case .value(
                            .param_list_val(_, pl_sp)
                        ) | .param_list_concat(pl_sp, _):
                            var pl_args = dm.arenas.param_exprs._snapshot_args(
                                pl_sp
                            )
                            for pi in range(len(pl_args)):
                                pe_work.append(pl_args[pi])
                        case .value(.struct_val(sv_t, sv_fsp)):
                            work_t.append(sv_t)
                            var sv_args = dm.arenas.param_exprs._snapshot_args(
                                sv_fsp
                            )
                            for si in range(len(sv_args)):
                                pe_work.append(sv_args[si])
                        case .value(.origin_val(ov_id)):
                            var ov_c = ov_id
                            if _origin_has_method_param(dm, diag, ov_c, enc_u):
                                return True
                        case .param_decl_ref(pd, _):
                            var pd_c2 = pd
                            if dm.arenas.decls.is_valid_id(pd_c2):
                                var pd_ent2 = dm.arenas.decls.get_entry(
                                    pd_c2
                                ).copy()
                                var p_par = _unwrap_import_decl(
                                    dm,
                                    diag,
                                    pd_ent2.parent_decl,
                                    FileSpan.INVALID,
                                )
                                if not (
                                    pd_ent2.kind == DeclKind.param_decl
                                    and enc_u.is_valid()
                                    and p_par == enc_u
                                ):
                                    return True
                        case .param_op(_, _, _) | .apply(_, _, _) | .unpacked(
                            _
                        ) | .struct_extract(_, _, _) | .struct_extract_named(
                            _, _, _
                        ) | .bind_params(
                            _, _, _
                        ) | .quote_node(
                            _
                        ) | .param_list_size(
                            _
                        ) | .param_list_get(
                            _, _, _
                        ) | .get_witness(
                            _, _, _, _
                        ):
                            return True
                        case _:
                            pass
            case _:
                pass
    return False


def _needs_ast_param_type_re_eval_structural(
    tid: TypeId,
    dm: DeclMaterializer,
    start_depth: Int = 0,
) -> Bool:
    """Single-pass iterative BFS O(|V|) structural check for `_needs_ast_param_type_re_eval`.

    Deduplicates DAG diamond sharing via `seen` so depth <= 4 visits each distinct
    reachable node at most once instead of 63x recursive re-walks.
    """
    var queue = List[Tuple[TypeId, Int]]()
    queue.append((tid, start_depth))
    var q_head = 0
    var seen = Set[UInt32]()
    while q_head < len(queue):
        var cur_tid = queue[q_head][0]
        var cur_d = queue[q_head][1]
        q_head += 1
        if cur_d > 4:
            continue
        if not cur_tid.is_valid():
            return True
        var ct = pre_align_param(cur_tid, dm.arenas.types)
        if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
            return True
        if ct.raw in seen:
            continue
        seen.add(ct.raw)
        match dm.arenas.types.get(ct).kind:
            case .none_type():
                if cur_d == 0:
                    return True
            case (
                .type_type()
                | .non_struct_type()
                | .generator_type(_, _, _)
                | .mlir_deferred_type(_)
            ):
                return True
            case .type_projection(bt, md, tp_pe):
                if not dm.arenas.decls.is_valid_id(md):
                    if (
                        not bt.is_valid()
                        and tp_pe.is_valid()
                        and Int(tp_pe.raw) < len(dm.arenas.param_exprs.nodes)
                    ):
                        if case .param_list_get(_, _, _) = (
                            dm.arenas.param_exprs.nodes[Int(tp_pe.raw)]
                        ):
                            continue
                    return True
                if bt.is_valid():
                    queue.append((bt, cur_d + 1))
            case .ref_type(inner, _, _):
                queue.append((inner, cur_d + 1))
            case .tuple_type(elems):
                var ev = dm.arenas.types.type_slice_view(elems)
                for i in range(len(ev)):
                    queue.append((ev[i], cur_d + 1))
            case .fn_type(tps, aspan, ret, _):
                if ret.is_valid() and _type_has_unresolved_placeholder(ret, dm):
                    return True
                var tpv = dm.arenas.types.fn_param_slice_view(tps)
                for i in range(len(tpv)):
                    var tpc = pre_align_param(tpv[i].type_id, dm.arenas.types)
                    if tpc.is_valid() and Int(tpc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(tpc).kind:
                            case (
                                .type_type()
                                | .non_struct_type()
                                | .error_type(_)
                                | .mlir_deferred_type(_)
                            ):
                                return True
                            case _:
                                pass
                var apv = dm.arenas.types.fn_param_slice_view(aspan)
                for i in range(len(apv)):
                    if apv[
                        i
                    ].type_id.is_valid() and _type_has_unresolved_placeholder(
                        apv[i].type_id, dm
                    ):
                        return True
            case .struct_type(sd, pspan):
                if pspan.is_empty() and dm.arenas.decls.is_valid_id(sd):
                    if not dm.arenas.decls.get_param_specs(sd).is_empty():
                        return True
                    if dm.arenas.decls.has_signature(sd):
                        var st = pre_align_param(
                            dm.arenas.decls.get_signature(sd).type_id,
                            dm.arenas.types,
                        )
                        if st.is_valid() and Int(st.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .type_signature(ps) = dm.arenas.types.get(
                                st
                            ).kind:
                                if not ps.is_empty():
                                    return True
                        if not dm.arenas.decls.get_signature(
                            sd
                        ).param_decls.is_empty():
                            return True
                if not pspan.is_empty() and dm.arenas.decls.is_valid_id(sd):
                    var gp_span = dm.arenas.decls.get_param_specs(sd)
                    if gp_span.is_empty() and dm.arenas.decls.has_signature(sd):
                        var st2 = pre_align_param(
                            dm.arenas.decls.get_signature(sd).type_id,
                            dm.arenas.types,
                        )
                        if st2.is_valid() and Int(st2.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .type_signature(ps2) = dm.arenas.types.get(
                                st2
                            ).kind:
                                gp_span = ps2
                    var gp_v = dm.arenas.types.fn_param_slice_view(gp_span)
                    var pv = dm.arenas.types.param_slice_view(pspan)
                    for pvi in range(len(pv)):
                        var ppe = unwrap_upcast_downcast_pe(dm, pv[pvi])
                        if ppe.is_valid() and Int(ppe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(ppe.raw)]:
                                case .value(.string_val(ssym_q)):
                                    var s_raw_q = String(
                                        dm.arenas.interner.resolve_ref(ssym_q)
                                    )
                                    if (
                                        strip_string_lit_quotes(s_raw_q)
                                        != s_raw_q
                                    ):
                                        return True
                                case .value(.type_val(it0)) | .value(
                                    .singleton_val(it0)
                                ) | .type_param(it0, _):
                                    if _type_has_unresolved_placeholder(
                                        it0, dm, cur_d + 1
                                    ):
                                        return True
                                case .value(
                                    .param_list_val(_, pl_sp0)
                                ) | .param_list_concat(pl_sp0, _):
                                    if pl_sp0.is_empty():
                                        return True
                                    var pl_els = (
                                        dm.arenas.param_exprs._snapshot_args(
                                            pl_sp0
                                        )
                                    )
                                    for ple_i in range(len(pl_els)):
                                        var ple = unwrap_upcast_downcast_pe(
                                            dm, pl_els[ple_i]
                                        )
                                        if ple.is_valid() and Int(
                                            ple.raw
                                        ) < len(dm.arenas.param_exprs.nodes):
                                            match dm.arenas.param_exprs.nodes[
                                                Int(ple.raw)
                                            ]:
                                                case .value(
                                                    .type_val(it1)
                                                ) | .value(
                                                    .singleton_val(it1)
                                                ) | .type_param(
                                                    it1, _
                                                ):
                                                    if _type_has_unresolved_placeholder(
                                                        it1, dm, cur_d + 1
                                                    ):
                                                        return True
                                                case _:
                                                    pass
                                case _:
                                    pass
                    var n_chk = len(pv) if len(pv) < len(gp_v) else len(gp_v)
                    for i in range(n_chk):
                        var pe = pv[i]
                        if pe.is_valid() and Int(pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            var gnm = dm.arenas.interner.resolve_ref(
                                gp_v[i].name_sym
                            )
                            if "._mlir_origin" in gnm or gnm == "mut":
                                match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                                    case (
                                        .value(.type_val(_))
                                        | .type_param(_, _)
                                        | .value(.none_val())
                                    ):
                                        return True
                                    case .value(.ellipsis_val()):
                                        var is_poly_mut_slot = False
                                        if gnm == "mut" and len(pv) == len(
                                            gp_v
                                        ):
                                            var sd_u_m = (
                                                unwrap_import_decl_fast(dm, sd)
                                            )
                                            if dm.arenas.decls.is_valid_id(
                                                sd_u_m
                                            ) and dm.is_std_package_decl(
                                                sd_u_m
                                            ):
                                                for sj in range(len(pv)):
                                                    if sj == i:
                                                        continue
                                                    var sgnm = dm.arenas.interner.resolve_ref(
                                                        gp_v[sj].name_sym
                                                    )
                                                    if (
                                                        "._mlir_origin"
                                                        not in sgnm
                                                        and sgnm != "origin"
                                                    ):
                                                        continue
                                                    var spe = pv[sj]
                                                    if spe.is_valid() and Int(
                                                        spe.raw
                                                    ) < len(
                                                        dm.arenas.param_exprs.nodes
                                                    ):
                                                        var spn = dm.arenas.param_exprs.nodes[
                                                            Int(spe.raw)
                                                        ]
                                                        if case .value(
                                                            .origin_val(sov)
                                                        ) = spn:
                                                            if (
                                                                sov.is_valid()
                                                                and Int(sov.raw)
                                                                < Int(
                                                                    dm.arenas.origins.count()
                                                                )
                                                                and not _is_untracked_origin_sema(
                                                                    dm.arenas.origins,
                                                                    sov,
                                                                )
                                                            ):
                                                                if case .parametric(
                                                                    _
                                                                ) = dm.arenas.origins.mutability_of(
                                                                    sov
                                                                ):
                                                                    is_poly_mut_slot = (
                                                                        True
                                                                    )
                                                                    break
                                                        elif case .value(
                                                            .struct_val(_, sfsp)
                                                        ) = spn:
                                                            var sfv = dm.arenas.param_exprs.args_view(
                                                                sfsp
                                                            )
                                                            for sfi in range(
                                                                len(sfv)
                                                            ):
                                                                var sfpe = sfv[
                                                                    sfi
                                                                ]
                                                                if sfpe.is_valid() and Int(
                                                                    sfpe.raw
                                                                ) < len(
                                                                    dm.arenas.param_exprs.nodes
                                                                ):
                                                                    if case .value(
                                                                        .origin_val(
                                                                            sfov
                                                                        )
                                                                    ) = dm.arenas.param_exprs.nodes[
                                                                        Int(
                                                                            sfpe.raw
                                                                        )
                                                                    ]:
                                                                        if (
                                                                            sfov.is_valid()
                                                                            and Int(
                                                                                sfov.raw
                                                                            )
                                                                            < Int(
                                                                                dm.arenas.origins.count()
                                                                            )
                                                                            and not _is_untracked_origin_sema(
                                                                                dm.arenas.origins,
                                                                                sfov,
                                                                            )
                                                                        ):
                                                                            if case .parametric(
                                                                                _
                                                                            ) = dm.arenas.origins.mutability_of(
                                                                                sfov
                                                                            ):
                                                                                is_poly_mut_slot = True
                                                                                break
                                                            if is_poly_mut_slot:
                                                                break
                                        if not is_poly_mut_slot:
                                            return True
                                    case .value(.origin_val(_)):
                                        if gnm == "mut":
                                            return True
                                    case .value(.bool_val(_)):
                                        if "._mlir_origin" in gnm:
                                            return True
                                    case .param_decl_ref(
                                        _, ptid
                                    ) | .param_index_ref(_, _, ptid):
                                        if gnm == "mut":
                                            var is_bool_pt = False
                                            var pc = pre_align_param(
                                                ptid, dm.arenas.types
                                            )
                                            if pc.is_valid() and Int(
                                                pc.raw
                                            ) < Int(dm.arenas.types.count()):
                                                match dm.arenas.types.get(
                                                    pc
                                                ).kind:
                                                    case .mlir_int_type(
                                                        bits, _
                                                    ):
                                                        if bits == 1:
                                                            is_bool_pt = True
                                                    case .struct_type(bsd_r, _):
                                                        var bsd = unwrap_import_decl_fast(
                                                            dm, bsd_r
                                                        )
                                                        if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                                            bsd,
                                                            dm.arenas.decls,
                                                            dm.arenas.interner,
                                                            StdSymbolKind.bool_type,
                                                        ):
                                                            is_bool_pt = True
                                                    case _:
                                                        pass
                                            if not is_bool_pt:
                                                return True
                                    case _:
                                        pass
                            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                                case .value(.type_val(tv)) | .type_param(tv, _):
                                    if cur_d < 4:
                                        queue.append((tv, cur_d + 1))
                                case _:
                                    pass
            case _:
                pass
    return False


def _needs_ast_param_type_re_eval(
    tid: TypeId,
    dm: DeclMaterializer,
    depth: Int = 0,
) -> Bool:
    if depth > 4:
        return False
    if (
        not tid.is_valid()
        or _type_contains_error(tid, dm)
        or _type_contains_quote_or_non_struct(tid, dm)
    ):
        return True
    return _needs_ast_param_type_re_eval_structural(tid, dm, depth)


def _needs_ast_param_type_re_eval_cached(
    tid: TypeId,
    dm: DeclMaterializer,
    mut solver: SolverContext,
) -> Bool:
    """Amortized O(1) per-decl re-eval check using persistent error/quote clean caches.
    """
    if (
        not tid.is_valid()
        or _type_contains_error_cached(tid, dm, solver)
        or _type_contains_quote_or_non_struct_cached(tid, dm, solver)
    ):
        return True
    return _needs_ast_param_type_re_eval_structural(tid, dm, 0)


def _make_enclosing_struct_self_type(
    mut dm: DeclMaterializer,
    enc_type: DeclId,
) -> TypeId:
    """Builds the self `struct_type(enc_type, ...)` including declared struct parameters.
    """
    if not dm.arenas.decls.is_valid_id(enc_type):
        return TypeId.INVALID
    if dm.arenas.decls.has_signature(enc_type):
        var esig = dm.arenas.decls.get_signature(enc_type).copy()
        if esig.type_id.is_valid():
            if case .some(mi) = _is_meta_type_val(dm, esig.type_id):
                return mi
        var epd = dm.arenas.decls.decl_ids_view(esig.param_decls)
        var gp_span = dm.arenas.decls.get_param_specs(enc_type)
        if gp_span.is_empty() and esig.type_id.is_valid():
            var st = pre_align_param(esig.type_id, dm.arenas.types)
            if st.is_valid() and Int(st.raw) < Int(dm.arenas.types.count()):
                if case .type_signature(ps) = dm.arenas.types.get(st).kind:
                    gp_span = ps
        var gp_v = dm.arenas.types.fn_param_slice_view(gp_span)
        var n_sp = len(epd) if len(epd) > len(gp_v) else len(gp_v)
        if n_sp > 0:
            var sp_pids = List[ParamExprId](capacity=n_sp)
            for si in range(n_sp):
                if si < len(epd):
                    var spd = epd[si]
                    var ptid = gp_v[si].type_id if si < len(gp_v) else (
                        dm.arenas.decls.get_signature(
                            spd
                        ).type_id if dm.arenas.decls.has_signature(
                            spd
                        ) else TypeId.INVALID
                    )
                    sp_pids.append(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(spd, ptid)
                        )
                    )
                else:
                    sp_pids.append(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_index_ref(
                                UInt16(0), UInt16(si), gp_v[si].type_id
                            )
                        )
                    )
            return dm.arenas.types.intern(
                TypeKind.struct_type(
                    enc_type,
                    dm.arenas.types.intern_param_slice(ImmSpan(sp_pids)),
                )
            )
    return dm.arenas.types.intern(
        TypeKind.struct_type(enc_type, SliceSpan.EMPTY)
    )


def _is_assoc_alias_in_trait_or_impl(
    msym: UInt32,
    t_decl: DeclId,
    tm_parent_d: DeclId,
    impl_ms: ScopeId,
    dm: DeclMaterializer,
) -> Bool:
    if msym == 0:
        return False
    if dm.arenas.decls.is_valid_id(
        tm_parent_d
    ) and dm.arenas.decls.has_signature(tm_parent_d):
        var pms = dm.arenas.decls.get_signature(tm_parent_d).members_scope
        if pms.is_valid():
            var ph = dm.arenas.scopes.lookup_local(pms, msym)
            for i in range(len(ph)):
                if dm.arenas.decls.get_entry(ph[i]).kind == DeclKind.alias_decl:
                    return True
    if (
        dm.arenas.decls.is_valid_id(t_decl)
        and t_decl != tm_parent_d
        and dm.arenas.decls.has_signature(t_decl)
    ):
        var tms = dm.arenas.decls.get_signature(t_decl).members_scope
        if tms.is_valid():
            var th = dm.arenas.scopes.lookup_local(tms, msym)
            for i in range(len(th)):
                if dm.arenas.decls.get_entry(th[i]).kind == DeclKind.alias_decl:
                    return True
    if impl_ms.is_valid():
        var ih = dm.arenas.scopes.lookup_local(impl_ms, msym)
        for i in range(len(ih)):
            if dm.arenas.decls.get_entry(ih[i]).kind == DeclKind.alias_decl:
                return True
    return False


def _ast_type_contains_trait_self_assoc(
    ast: FileAstArena,
    expr: ExprId,
    t_decl: DeclId,
    tm_parent_d: DeclId,
    impl_ms: ScopeId,
    dm: DeclMaterializer,
    depth: Int = 0,
) -> Bool:
    if depth > 24 or not expr.is_valid():
        return False
    var u = ast.unwrap_parens(expr)
    if not u.is_valid():
        return False
    match ast.get_expr(u).kind:
        case .attr_ref(base_e, msym, _):
            var bu = ast.unwrap_parens(base_e)
            if bu.is_valid():
                var is_self_t = False
                match ast.get_expr(bu).kind:
                    case .self_type_lit():
                        is_self_t = True
                    case .decl_ref(bsym, _):
                        if bsym == StringInterner.SYM_SELF_TYPE:
                            is_self_t = True
                    case _:
                        pass
                if is_self_t and _is_assoc_alias_in_trait_or_impl(
                    msym, t_decl, tm_parent_d, impl_ms, dm
                ):
                    return True
            return _ast_type_contains_trait_self_assoc(
                ast, base_e, t_decl, tm_parent_d, impl_ms, dm, depth + 1
            )
        case .subscript(base_e, args_sp) | .call(base_e, args_sp):
            if _ast_type_contains_trait_self_assoc(
                ast, base_e, t_decl, tm_parent_d, impl_ms, dm, depth + 1
            ):
                return True
            var av = ast.view_call_args(args_sp)
            for i in range(len(av)):
                if _ast_type_contains_trait_self_assoc(
                    ast,
                    av[i].value,
                    t_decl,
                    tm_parent_d,
                    impl_ms,
                    dm,
                    depth + 1,
                ):
                    return True
            return False
        case .tuple_lit(esp) | .list_lit(esp):
            var ev = ast.view_expr_ids(esp)
            for i in range(len(ev)):
                if _ast_type_contains_trait_self_assoc(
                    ast, ev[i], t_decl, tm_parent_d, impl_ms, dm, depth + 1
                ):
                    return True
            return False
        case .binary_op(_, l_e, r_e):
            return _ast_type_contains_trait_self_assoc(
                ast, l_e, t_decl, tm_parent_d, impl_ms, dm, depth + 1
            ) or _ast_type_contains_trait_self_assoc(
                ast, r_e, t_decl, tm_parent_d, impl_ms, dm, depth + 1
            )
        case .unary_op(_, inner_e):
            return _ast_type_contains_trait_self_assoc(
                ast, inner_e, t_decl, tm_parent_d, impl_ms, dm, depth + 1
            )
        case .fn_type(fs_idx):
            var fsig = ast.get_fn_sig(fs_idx)
            var pv = ast.view_params(fsig.params)
            for i in range(len(pv)):
                if _ast_type_contains_trait_self_assoc(
                    ast,
                    pv[i].type_expr,
                    t_decl,
                    tm_parent_d,
                    impl_ms,
                    dm,
                    depth + 1,
                ):
                    return True
            var av = ast.view_params(fsig.args)
            for i in range(len(av)):
                if _ast_type_contains_trait_self_assoc(
                    ast,
                    av[i].type_expr,
                    t_decl,
                    tm_parent_d,
                    impl_ms,
                    dm,
                    depth + 1,
                ):
                    return True
            if _ast_type_contains_trait_self_assoc(
                ast,
                fsig.return_type,
                t_decl,
                tm_parent_d,
                impl_ms,
                dm,
                depth + 1,
            ):
                return True
            return _ast_type_contains_trait_self_assoc(
                ast,
                fsig.error_type,
                t_decl,
                tm_parent_d,
                impl_ms,
                dm,
                depth + 1,
            )
        case _:
            return False


def _eval_trait_assoc_type_for_impl(
    hooks: InferHooks,
    tm: DeclId,
    tm_fid: FileId,
    tm_ast_idx: UInt32,
    ast_te: ExprId,
    t_decl: DeclId,
    tm_parent_d: DeclId,
    type_decl: DeclId,
    impl_ms: ScopeId,
    target_ty: TypeId,
    orig_tat: TypeId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[TypeId]:
    """Evaluates a `mojo_source` trait method parameter/return type AST containing
    `Self.<alias>` (e.g. `Tuple[Self.Elem, Int]`, `Optional[Self.Elem]`,
    `List[Self.Elem]`) in the conforming struct's member scope so `Self.<alias>`
    resolves concretely against the struct's `comptime` alias definition."""
    if (
        not ast_te.is_valid()
        or not impl_ms.is_valid()
        or tm_ast_idx == 0xFFFF_FFFF
        or Int(tm_ast_idx) >= len(dm.files.asts)
    ):
        return None
    if not _ast_type_contains_trait_self_assoc(
        dm.files.asts[Int(tm_ast_idx)],
        ast_te,
        t_decl,
        tm_parent_d,
        impl_ms,
        dm,
    ):
        return None

    var tm_scope = dm.arenas.decls.get_entry(tm).scope
    if dm.arenas.decls.has_signature(tm):
        var tm_ms = dm.arenas.decls.get_signature(tm).members_scope
        if tm_ms.is_valid():
            tm_scope = tm_ms
    if (
        not tm_scope.is_valid()
        and dm.arenas.decls.is_valid_id(tm_parent_d)
        and dm.arenas.decls.has_signature(tm_parent_d)
    ):
        tm_scope = dm.arenas.decls.get_signature(tm_parent_d).members_scope
    if not tm_scope.is_valid():
        return None

    var saved_fid = cursor.file_id
    var saved_ast = cursor.ast_idx
    var saved_scope = cursor.scope
    var saved_enc = cursor.enclosing_decl
    var saved_enc_type = cursor.enclosing_type_decl
    var saved_sym_cvals = cursor.local_sym_cvalues.copy()
    var saved_sym_decls = cursor.local_sym_decls.copy()
    var saved_self_match_scope = cf_ctx.exec.self_override_match_scope
    var saved_self_scope = cf_ctx.exec.self_override_scope
    var saved_self_type = cf_ctx.exec.self_override_type

    cursor.file_id = tm_fid
    cursor.ast_idx = tm_ast_idx
    cursor.scope = tm_scope
    cursor.enclosing_decl = tm
    cursor.enclosing_type_decl = type_decl
    cursor.local_sym_cvalues = Dict[UInt32, CValue]()
    cursor.local_sym_decls = Dict[UInt32, DeclId]()
    cf_ctx.exec.self_override_match_scope = tm_scope
    cf_ctx.exec.self_override_scope = impl_ms
    cf_ctx.exec.self_override_type = target_ty
    if target_ty.is_valid():
        var self_o = dm.arenas.origins.intern_untracked_origin(
            OriginMutability.imm()
        )
        cursor.local_sym_cvalues[StringInterner.SYM_SELF] = CValue(
            target_ty, self_o, ValueCategory.lvalue, False, None
        )
    if dm.arenas.decls.is_valid_id(tm) and dm.arenas.decls.has_signature(tm):
        var tm_pds = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(tm).param_decls
        )
        var tm_pd_snap = List[DeclId](capacity=len(tm_pds))
        for pi in range(len(tm_pds)):
            tm_pd_snap.append(tm_pds[pi])
        for pi in range(len(tm_pd_snap)):
            var pd = tm_pd_snap[pi]
            if dm.arenas.decls.is_valid_id(pd):
                var psym = dm.arenas.decls.get_entry(pd).name_sym
                if psym != 0 and psym != StringInterner.SYM_WILDCARD:
                    cursor.local_sym_decls[psym] = pd

    var _sp_tmp_d = diag.begin_spec_scope()
    var sp_tok = solver.eval_ctx.begin_speculative_diags()
    var ev_t = _eval_type_expr(
        hooks, cursor, cf_ctx, solver, dm, diag, ast_te, tm_scope
    )
    diag.end_spec_scope_rollback(_sp_tmp_d)
    solver.eval_ctx.discard_speculative_diags(sp_tok, diag)
    solver.eval_ctx.end_speculative_diags(sp_tok, diag, commit=False)

    cf_ctx.exec.self_override_match_scope = saved_self_match_scope
    cf_ctx.exec.self_override_scope = saved_self_scope
    cf_ctx.exec.self_override_type = saved_self_type
    cursor.file_id = saved_fid
    cursor.ast_idx = saved_ast
    cursor.scope = saved_scope
    cursor.enclosing_decl = saved_enc
    cursor.enclosing_type_decl = saved_enc_type
    cursor.local_sym_cvalues = saved_sym_cvals^
    cursor.local_sym_decls = saved_sym_decls^

    if (
        not ev_t.is_valid()
        or dm.arenas.types.is_error_type(ev_t)
        or _type_contains_error(ev_t, dm)
    ):
        return None

    var norm_ev = _normalize_enclosing_param_index_to_decl(
        subst_trait_self_type(
            resolve_type_projection_sema(ev_t, solver, dm, diag, span),
            t_decl,
            tm_parent_d,
            target_ty,
            dm,
        ),
        type_decl,
        dm,
    )
    var orig_c = pre_align_param(orig_tat, dm.arenas.types)
    var norm_c = pre_align_param(norm_ev, dm.arenas.types)
    if (
        orig_c.is_valid()
        and Int(orig_c.raw) < Int(dm.arenas.types.count())
        and norm_c.is_valid()
        and Int(norm_c.raw) < Int(dm.arenas.types.count())
    ):
        if case .ref_type(_, ro, ra) = dm.arenas.types.get(orig_c).kind:
            var ro_c = ro
            var ra_c = ra
            var already_ref = False
            if case .ref_type(_, _, _) = dm.arenas.types.get(norm_c).kind:
                already_ref = True
            if not already_ref:
                norm_ev = dm.arenas.types.intern(
                    TypeKind.ref_type(norm_ev, ro_c, ra_c)
                )
    return Optional[TypeId](norm_ev)


def _validate_field_type_annotation_bounds(
    hooks: InferHooks,
    field_decl: DeclId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    """Read-only Phase 3 bound validation for `mojo_source` field annotations.

    Never mutates `DeclSignature`: emits bound/type errors into `diag` and
    records poisoned fields in `solver.m4.decl_poisoned`.
    """
    if not dm.arenas.decls.is_valid_id(field_decl):
        return
    var fe = dm.arenas.decls.get_entry(field_decl).copy()
    if (
        fe.is_erroneous
        or fe.source_kind != DeclOriginSource.mojo_source
        or fe.kind != DeclKind.field_decl
    ):
        return
    if not dm.arenas.decls.has_signature(field_decl):
        try:
            _ = solver.materialize_decl_sig(dm, diag, field_decl, fe.span)
        except:
            pass
    if not dm.arenas.decls.has_signature(field_decl):
        return
    var fsig = dm.arenas.decls.get_signature(field_decl).copy()
    var field_needs_sig_check = _needs_ast_param_type_re_eval_cached(
        fsig.type_id, dm, solver
    )
    var field_needs_bound_check = False
    if not field_needs_sig_check:
        if case .some(fref_chk) = dm.decl_ast_ref.find(field_decl):
            if dm.files.has_file(fref_chk[0]):
                var fai_chk = dm.files.entries[Int(fref_chk[0].raw)].ast_idx
                if fai_chk != 0xFFFF_FFFF and Int(fai_chk) < len(dm.files.asts):
                    if case .var_decl(_, _, fann_chk, _, _) = (
                        dm.files.asts[Int(fai_chk)].get_stmt(fref_chk[1]).kind
                    ):
                        if fann_chk.is_valid() and (
                            _ast_type_expr_has_subscript_or_fn(
                                dm.files.asts[Int(fai_chk)], fann_chk
                            )
                            or _ast_type_expr_has_non_self_attr_ref(
                                dm.files.asts[Int(fai_chk)], fann_chk
                            )
                        ):
                            field_needs_bound_check = True
    if not field_needs_sig_check and not field_needs_bound_check:
        return
    if case .some(fref) = dm.decl_ast_ref.find(field_decl):
        var ffid = fref[0]
        var fsid = fref[1]
        if dm.files.has_file(ffid):
            var fast_idx = dm.files.entries[Int(ffid.raw)].ast_idx
            if fast_idx != 0xFFFF_FFFF and Int(fast_idx) < len(dm.files.asts):
                if case .var_decl(_, _, fann, _, _) = (
                    dm.files.asts[Int(fast_idx)].get_stmt(fsid).kind
                ):
                    var fann_c = fann
                    if fann_c.is_valid():
                        var sv_fid = cursor.file_id
                        var sv_ast = cursor.ast_idx
                        var sv_sc = cursor.scope
                        var sv_enc_t = cursor.enclosing_type_decl
                        var sv_sym_cvals = cursor.local_sym_cvalues.copy()
                        var sv_sym_decls = cursor.local_sym_decls.copy()
                        cursor.local_sym_cvalues = Dict[UInt32, CValue]()
                        cursor.local_sym_decls = Dict[UInt32, DeclId]()
                        var sv_eval_fd = solver.eval_ctx.push_frame(
                            isolated=True
                        )
                        var enc_td = DeclId.INVALID
                        if dm.arenas.decls.is_valid_id(fe.parent_decl):
                            enc_td = _unwrap_import_decl(
                                dm, diag, fe.parent_decl, fe.span
                            )
                        var eff_sc = (
                            fsig.members_scope if fsig.members_scope.is_valid() else fe.scope
                        )
                        if (
                            not eff_sc.is_valid()
                            and dm.arenas.decls.is_valid_id(enc_td)
                            and dm.arenas.decls.has_signature(enc_td)
                        ):
                            eff_sc = dm.arenas.decls.get_signature(
                                enc_td
                            ).members_scope
                        cursor.file_id = ffid
                        cursor.ast_idx = fast_idx
                        if eff_sc.is_valid():
                            cursor.scope = eff_sc
                        cursor.enclosing_type_decl = enc_td
                        var _sp_fd = diag.begin_spec_scope()
                        var ftok = solver.begin_trial(diag)
                        var new_ft = _eval_type_expr(
                            hooks,
                            cursor,
                            cf_ctx,
                            solver,
                            dm,
                            diag,
                            fann_c,
                            cursor.scope,
                        )
                        var f_errs = List[Tuple[String, FileSpan, String]]()
                        if _type_contains_error(new_ft, dm):
                            for r_i in range(
                                Int(_sp_fd), len(diag.spec_records)
                            ):
                                if (
                                    not diag.is_record_discarded(
                                        diag.spec_records[r_i].id
                                    )
                                    and diag.spec_records[r_i].severity
                                    == DiagnosticSeverity.error
                                    and (
                                        diag.spec_records[r_i].code
                                        == "trait-not-implemented"
                                        or diag.spec_records[r_i].code
                                        == "invalid-param-value"
                                        or diag.spec_records[r_i].code
                                        == "unsatisfied-where"
                                        or diag.spec_records[r_i].code
                                        == "param-unbound-member-alias"
                                        or (
                                            diag.spec_records[r_i].code
                                            == "type-mismatch"
                                            and "MutOrigin"
                                            in diag.spec_records[r_i].message
                                        )
                                        or (
                                            field_needs_sig_check
                                            and (
                                                diag.spec_records[r_i].code
                                                == "undeclared-identifier"
                                                or diag.spec_records[r_i].code
                                                == "undefined-member"
                                                or diag.spec_records[r_i].code
                                                == "closure-trait-composition"
                                                or diag.spec_records[r_i].code
                                                == "invalid-trait-composition"
                                                or diag.spec_records[r_i].code
                                                == "trait-composition-alias-conflict"
                                                or diag.spec_records[r_i].code
                                                == "inferred-member-in-type-annotation"
                                            )
                                        )
                                    )
                                ):
                                    f_errs.append(
                                        (
                                            diag.spec_records[r_i].code,
                                            diag.spec_records[r_i].span,
                                            diag.spec_records[r_i].message,
                                        )
                                    )
                        solver.rollback_trial(ftok, diag)
                        diag.end_spec_scope_rollback(_sp_fd)
                        solver.eval_ctx.pop_frame(sv_eval_fd)
                        cursor.file_id = sv_fid
                        cursor.ast_idx = sv_ast
                        cursor.scope = sv_sc
                        cursor.enclosing_type_decl = sv_enc_t
                        cursor.local_sym_cvalues = sv_sym_cvals^
                        cursor.local_sym_decls = sv_sym_decls^
                        if len(f_errs) > 0:
                            var last_fd = DiagId.INVALID
                            for fe_i in range(len(f_errs)):
                                last_fd = diag.emit(
                                    f_errs[fe_i][0],
                                    f_errs[fe_i][1],
                                    f_errs[fe_i][2],
                                )
                            if last_fd.is_valid():
                                solver.m4.decl_poisoned[field_decl] = last_fd


def _synthesize_mojo_source_alias_decl(
    hooks: InferHooks,
    ad: DeclId,
    enc_struct_tid: TypeId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[CValue]:
    if not dm.arenas.decls.is_valid_id(ad) or ad in cursor.active_decl_checks:
        return None
    if ad in cursor.failed_alias_decls:
        return None
    if cursor.alias_synth_depth >= 64:
        return None
    if not enc_struct_tid.is_valid():
        if ad in cursor.failed_synth_aliases:
            return None
        if case .some(cached_acv) = cursor.synthesized_alias_cache.find(ad):
            return cached_acv.copy()
    var entry = dm.arenas.decls.get_entry(ad).copy()
    if entry.is_erroneous or entry.source_kind != DeclOriginSource.mojo_source:
        return None
    if entry.kind != DeclKind.alias_decl:
        return None
    var ref_opt = dm.decl_ast_ref.find(ad)
    if not ref_opt:
        return None
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return None
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return None
    var sk = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
    if case .comptime_decl(cd_idx) = sk:
        var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
        cursor.active_decl_checks.add(ad)
        cursor.alias_synth_depth += 1
        var saved_fid = cursor.file_id
        var saved_ast = cursor.ast_idx
        var saved_scope = cursor.scope
        var saved_enc = cursor.enclosing_decl
        var saved_enc_type = cursor.enclosing_type_decl
        var saved_ct = cursor.in_comptime_context

        var enc_type = DeclId.INVALID
        if dm.arenas.decls.is_valid_id(entry.parent_decl):
            var pd = _unwrap_import_decl(dm, diag, entry.parent_decl, span)
            if dm.arenas.decls.is_valid_id(pd):
                var pk = dm.arenas.decls.get_entry(pd).kind
                if (
                    pk == DeclKind.struct_decl
                    or pk == DeclKind.enum_decl
                    or pk == DeclKind.union_decl
                    or pk == DeclKind.trait_decl
                    or pk == DeclKind.extension_decl
                ):
                    enc_type = pd

        cursor.file_id = fid
        cursor.ast_idx = ast_idx
        cursor.scope = entry.scope
        if dm.arenas.decls.is_valid_id(
            enc_type
        ) and dm.arenas.decls.has_signature(enc_type):
            var es = dm.arenas.decls.get_signature(enc_type).members_scope
            if es.is_valid():
                cursor.scope = es
        if (
            not cd.params.is_empty()
            and not dm.arenas.decls.has_signature(ad)
            and not dm.active_decls.contains(ad)
        ):
            try:
                _ = solver.materialize_decl_sig(dm, diag, ad, span)
            except:
                pass
        if dm.arenas.decls.has_signature(ad):
            var ad_ms = dm.arenas.decls.get_signature(ad).members_scope
            if ad_ms.is_valid():
                cursor.scope = ad_ms
        cursor.enclosing_decl = ad
        cursor.enclosing_type_decl = enc_type
        cursor.in_comptime_context = True

        var out_tid = TypeId.INVALID
        var out_pv = Optional[PValue](None)
        if cd.init_expr.is_valid():
            var _sp_syn = diag.begin_spec_scope()
            var syn_tok = solver.begin_trial(diag)
            var syn_av = hooks.synthesize(
                cursor, cf_ctx, solver, dm, diag, cd.init_expr
            )
            solver.rollback_trial(syn_tok, diag)
            diag.end_spec_scope_rollback(_sp_syn)
            if case .cvalue_idx(cvi) = syn_av:
                if Int(cvi) < len(solver.m4.cvalues):
                    var scv = solver.m4.cvalues[Int(cvi)].copy()
                    if (
                        scv.type_id.is_valid()
                        and not dm.arenas.types.is_error_type(scv.type_id)
                    ):
                        out_tid = scv.type_id
                        out_pv = scv.pval
                        if case .some(pv) = out_pv:
                            if case .type_val(tv) = pv:
                                out_tid = dm.arenas.types.make_meta_type(tv)
        var out_is_type_val = False
        if case .some(.type_val(_)) = out_pv:
            out_is_type_val = True
        if cd.type_ann.is_valid() and not out_is_type_val:
            var _sp_ann = diag.begin_spec_scope()
            var ann_tok = solver.begin_trial(diag)
            var ann_t = _eval_type_expr(
                hooks,
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                cd.type_ann,
                cursor.scope,
            )
            solver.rollback_trial(ann_tok, diag)
            diag.end_spec_scope_rollback(_sp_ann)
            if ann_t.is_valid() and not dm.arenas.types.is_error_type(ann_t):
                if not out_tid.is_valid():
                    out_tid = ann_t
                elif _is_concrete_comptime_value_type(dm, diag, ann_t):
                    out_tid = resolve_type_projection_sema(
                        ann_t, solver, dm, diag, span
                    )

        cursor.file_id = saved_fid
        cursor.ast_idx = saved_ast
        cursor.scope = saved_scope
        cursor.enclosing_decl = saved_enc
        cursor.enclosing_type_decl = saved_enc_type
        cursor.in_comptime_context = saved_ct
        cursor.alias_synth_depth -= 1
        cursor.active_decl_checks.discard(ad)

        if out_tid.is_valid() and not dm.arenas.types.is_error_type(out_tid):
            var raw_tid = _normalize_enclosing_param_index_to_decl(
                resolve_type_projection_sema(out_tid, solver, dm, diag, span),
                enc_type,
                dm,
            )
            var cur_sig_t = dm.arenas.decls.get_signature(
                ad
            ).type_id if dm.arenas.decls.has_signature(ad) else TypeId.INVALID
            var raw_is_concrete_val_t = False
            if (
                cur_sig_t == dm.arenas.types.type_type()
                and cd.params.is_empty()
            ):
                var out_pv_is_type = False
                if case .some(.type_val(_)) = out_pv:
                    out_pv_is_type = True
                if not out_pv_is_type:
                    var rc_raw = dm.arenas.types.resolve_canonical(raw_tid)
                    if rc_raw.is_valid() and Int(rc_raw.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(rc_raw).kind:
                            case (
                                .type_type()
                                | .meta_type(_)
                                | .trait_type(_)
                                | .trait_intersection(_)
                                | .some_trait(_)
                                | .generator_type(_, _, _)
                                | .type_signature(_)
                                | .error_type(_)
                                | .none_type()
                                | .never_type()
                            ):
                                pass
                            case _:
                                raw_is_concrete_val_t = True
            if (
                not cur_sig_t.is_valid()
                or dm.arenas.types.is_error_type(cur_sig_t)
                or cur_sig_t == dm.arenas.types.string_type()
                or raw_is_concrete_val_t
            ):
                _update_decl_resolved_type(dm, solver, ad, raw_tid)
            var final_tid = raw_tid
            var final_pv = out_pv
            if enc_struct_tid.is_valid():
                var eff_enc_tid = resolve_type_projection_sema(
                    enc_struct_tid, solver, dm, diag, span
                )
                final_tid = resolve_type_projection_sema(
                    subst_mojoc_base_type_params(raw_tid, eff_enc_tid, dm),
                    solver,
                    dm,
                    diag,
                    span,
                )
                if case .some(.type_val(pv_t)) = out_pv:
                    var sub_pv_t = resolve_type_projection_sema(
                        subst_mojoc_base_type_params(
                            _normalize_enclosing_param_index_to_decl(
                                pv_t, enc_type, dm
                            ),
                            eff_enc_tid,
                            dm,
                        ),
                        solver,
                        dm,
                        diag,
                        span,
                    )
                    if sub_pv_t.is_valid():
                        final_pv = Optional[PValue](PValue.type_val(sub_pv_t))
                        final_tid = dm.arenas.types.make_meta_type(sub_pv_t)
            var res_acv = CValue(
                final_tid,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                final_pv,
            )
            if (
                not enc_struct_tid.is_valid()
                and len(solver.eval_ctx.active_spec_stack) == 0
            ):
                cursor.synthesized_alias_cache[ad] = res_acv.copy()
            return res_acv^
        if (
            not enc_struct_tid.is_valid()
            and len(solver.eval_ctx.active_spec_stack) == 0
        ):
            cursor.failed_synth_aliases.add(ad)
    return None
