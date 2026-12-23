"""Phase 4 origin mutability analysis, assignment immutability checks, and expr mutability scanner."""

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
    StmtId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.param_expr import PValue, ParamExprNode
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import (
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import (
    AstArgConvention,
    AstBinaryOp,
    AstCompClause,
    AstDefDecl,
    AstMagicKind,
    AstUnaryOp,
    FileAstArena,
)
from .assumptions import (
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
)
from .stage1_fold import (
    IndexParameterReplacer,
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)
from .variadics import (
    _substitute_bound_type_for_reflect,
    validate_variadic_pack_index,
)
from .comptime_core import (
    ComptimeCFContext,
    ComptimeEvalDispatch,
    LoopUnrollCaptureBinding,
    _collect_ast_target_syms,
    _eval_diag_id,
    _extract_container_elem_type,
    _extract_tuple_elem_types,
    _infer_pvalue_type_id,
    _is_assign_or_aug_op,
    _is_uninstantiated_generic_fn,
    _pvalue_is_concrete,
    _shadow_runtime_syms_in_frame,
    _unwrap_import_decl,
    _unwrap_ref_and_canon,
    pe_contains_origin_eq,
)
from .comptime_params_where import (
    _check_type_ann_struct_where,
    _check_type_struct_where_recursive,
    _discharge_fn_where_constraints,
    _discharge_struct_where_constraints,
    _resolve_fn_param_slots,
)
from .comptime_type_resolve import (
    _decl_is_alias_cf,
    _effective_fn_arg_type,
    _enclosing_spec_key,
    _extract_raw_fn_ret_type,
    _is_call_resolved_to_staticmethod,
    _is_comptime_alias_attr_or_sub,
    _is_param_subscript_base,
    _is_runtime_var_expr,
    _lookup_lexical_cf,
    _lookup_with_wildcards_cf,
    _origin_mutability_to_tribool,
    _resolve_attr_callee,
    _resolve_expr_type_for_mat,
    _select_fn_candidate,
    _should_check_stmt_or_discard_mat,
)
from .comptime_mat_scan import (
    _bind_safe_tuple_pattern_types,
    _check_container_or_comp_mat,
    _check_def_sig_ann_and_type_of,
    _check_runtime_comptime_materialization,
    _infer_safe_var_init_type,
)
from .comptime_mojoc_eval import _try_eval_mojoc_lit_fn_body


def _try_resolve_inferred_attr_param_arg(
    target_pt: TypeId,
    msym: UInt32,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_span: FileSpan,
) -> Optional[PValue]:
    """Resolves a contextual `.member` explicit parameter argument (e.g. `.float32` for
    `DType` or `.GENERIC` for `AddressSpace`) against its parameter's target struct type.
    """
    if not target_pt.is_valid():
        return None
    var ct = dm.arenas.types.resolve_canonical(target_pt)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    var sd = DeclId.INVALID
    var is_dt = False
    var sd_raw = DeclId.INVALID
    match dm.arenas.types.get(ct).kind:
        case .struct_type(sdr, _):
            sd_raw = sdr
        case .dtype_type():
            is_dt = True
        case _:
            return None
    if is_dt:
        if dm.arenas.std_symbols.numeric.dtype_decl.is_valid():
            sd = dm.arenas.std_symbols.numeric.dtype_decl
        else:
            var dt_sym = dm.arenas.interner.intern(
                StdSymbols.canonical_name(StdSymbolKind.dtype)
            )
            var dt_hits = dm.lookup_prelude_symbol(diag, dt_sym)
            if len(dt_hits) > 0:
                sd = _unwrap_import_decl(dm, diag, dt_hits[0], call_span)
    elif sd_raw.is_valid():
        sd = _unwrap_import_decl(dm, diag, sd_raw, call_span)
    if not dm.arenas.decls.is_valid_id(sd):
        return None
    if not dm.arenas.decls.has_signature(sd) and not dm.active_decls.contains(
        sd
    ):
        try:
            _ = dm.resolve_decl_signature(diag, sd, call_span)
        except:
            pass
    if not dm.arenas.decls.has_body(sd) and not dm.active_decls.contains(sd):
        try:
            _ = dm.materialize_decl_body(diag, sd, call_span)
        except:
            pass
    if not dm.arenas.decls.has_signature(sd):
        return None
    var msc = dm.arenas.decls.get_signature(sd).members_scope
    if not msc.is_valid():
        return None
    var hits = dm.arenas.scopes.lookup_local(msc, msym)
    for hi in range(len(hits)):
        var md = _unwrap_import_decl(dm, diag, hits[hi], call_span)
        if not dm.arenas.decls.is_valid_id(md):
            continue
        if dm.arenas.decls.get_entry(md).kind != DeclKind.alias_decl:
            continue
        if not dm.arenas.decls.has_body(md) and not dm.active_decls.contains(
            md
        ):
            try:
                _ = dm.materialize_decl_body(diag, md, call_span)
            except:
                pass
        if dm.arenas.decls.has_body(md):
            var cv_opt = dm.arenas.decls.get_body(md).comptime_value
            if case .some(cv) = cv_opt:
                if case .symbolic_param_expr(spe) = cv:
                    var _sp_ms = diag.begin_spec_scope()
                    var ev = eval_param_expr_with_inliner(
                        spe,
                        ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        cf_ctx.memo.inliner,
                        diag,
                        call_span,
                        emit_div_zero_error=False,
                    )
                    diag.end_spec_scope_rollback(_sp_ms)
                    if ev.kind == EvalOutcomeKind.folded:
                        return Optional[PValue](ev.value)
                return Optional[PValue](cv)
    return None


def _check_fn_call_specialization[
    H: ComptimeEvalDispatch
](
    in_fd: DeclId,
    sargs: List[Tuple[UInt32, ExprId]],
    call_arg_count: Int,
    call_span: FileSpan,
    file_id: FileId,
    ast_idx: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    call_arg_kws: List[UInt32] = List[UInt32](),
    enclosing_struct_decls: List[DeclId] = List[DeclId](),
    enclosing_struct_vals: List[PValue] = List[PValue](),
    enclosing_struct_concrete: Bool = True,
    enclosing_struct_key: String = String(""),
    receiver_is_instance: Bool = False,
) -> Optional[DiagId]:
    var fd = _unwrap_import_decl(dm, diag, in_fd, call_span)
    var fe = dm.arenas.decls.get_entry(fd).copy()
    if fe.kind == DeclKind.fn_decl and not dm.arenas.decls.has_signature(fd):
        try:
            _ = dm.resolve_decl_signature(diag, fd, call_span)
        except err:
            return ctx._emit_diag(
                diag,
                "decl-materialization-error",
                call_span,
                String(err),
            )
        fe = dm.arenas.decls.get_entry(fd).copy()
    if fe.is_erroneous:
        return fe.primary_diag
    var spec_call_cap = Int(ctx.budget.max_call_depth)
    if spec_call_cap > 64:
        spec_call_cap = 64
    if not (
        fe.kind == DeclKind.fn_decl
        and dm.arenas.decls.has_signature(fd)
        and len(cf_ctx.recursion.active_ct_calls) < spec_call_cap
    ):
        return None
    var fsig = dm.arenas.decls.get_signature(fd).copy()
    if (
        fsig.param_decls.is_empty()
        and fe.source_kind == DeclOriginSource.mojo_source
        and fsig.where_constraints.is_empty()
        and len(enclosing_struct_decls) == 0
    ):
        if (
            not cf_ctx.exec.in_uninstantiated_generic
            and dm.arenas.decls.is_valid_id(fe.parent_decl)
        ):
            var p_decl = _unwrap_import_decl(
                dm, diag, fe.parent_decl, call_span
            )
            if dm.arenas.decls.is_valid_id(p_decl):
                var pk = dm.arenas.decls.get_entry(p_decl).kind
                if (
                    pk == DeclKind.struct_decl
                    or pk == DeclKind.enum_decl
                    or pk == DeclKind.union_decl
                ):
                    return _check_source_fn_decl_ret[H](
                        fd, dm, diag, ctx, cf_ctx
                    )
        return None

    var p_span = SliceSpan.EMPTY
    var a_span = SliceSpan.EMPTY
    var f_tid = dm.arenas.types.resolve_canonical(fsig.type_id)
    for _ in range(4):
        if not f_tid.is_valid() or Int(f_tid.raw) >= Int(
            dm.arenas.types.count()
        ):
            break
        if case .fn_type(ps, aspan, _, _) = dm.arenas.types.get(f_tid).kind:
            if p_span.is_empty():
                p_span = ps
            a_span = aspan
            break
        if case .generator_type(ps, body_tid, _) = dm.arenas.types.get(
            f_tid
        ).kind:
            p_span = ps
            f_tid = dm.arenas.types.resolve_canonical(body_tid)
            continue
        break

    var pdecls_view = dm.arenas.decls.decl_ids_view(fsig.param_decls)
    var pdecls = List[DeclId](capacity=len(pdecls_view))
    for pi in range(len(pdecls_view)):
        pdecls.append(pdecls_view[pi])
    var n_params = len(pdecls)
    var p_specs_v = dm.arenas.types.fn_param_slice_view(p_span)
    var p_specs = List[FnParamSpec](capacity=len(p_specs_v))
    for psi in range(len(p_specs_v)):
        p_specs.append(p_specs_v[psi])
    var pos_pslot = 0
    var explicit_vals = List[Tuple[UInt32, PValue]](capacity=len(sargs))
    for si in range(len(sargs)):
        var kw_s = sargs[si][0]
        var target_pt = TypeId.INVALID
        if kw_s != 0:
            for psi in range(len(p_specs)):
                if p_specs[psi].name_sym == kw_s:
                    target_pt = p_specs[psi].type_id
                    break
        else:
            while (
                pos_pslot < len(p_specs)
                and p_specs[pos_pslot].passing == PassingKind.infer_only
            ):
                pos_pslot += 1
            if pos_pslot < len(p_specs):
                target_pt = p_specs[pos_pslot].type_id
                pos_pslot += 1
        var resolved_inferred = False
        if sargs[si][1].is_valid():
            var su = dm.files.asts[Int(ast_idx)].unwrap_parens(sargs[si][1])
            if su.is_valid():
                var msym_p = UInt32(0)
                if case .inferred_attr_ref(msym_ref, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(su).kind
                ):
                    msym_p = msym_ref
                if msym_p != 0:
                    if case .some(inferred_pv) = (
                        _try_resolve_inferred_attr_param_arg(
                            target_pt, msym_p, dm, diag, ctx, cf_ctx, call_span
                        )
                    ):
                        explicit_vals.append((kw_s, inferred_pv))
                        resolved_inferred = True
        if resolved_inferred:
            continue
        var sr = H.eval_comptime_ast_expr(
            file_id,
            ast_idx,
            sargs[si][1],
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=True,
        )
        if sr.kind == EvalOutcomeKind.error_poisoned:
            return _eval_diag_id(sr)
        explicit_vals.append((kw_s, sr.value))

    var slot_res = _resolve_fn_param_slots[H](
        fd,
        fsig,
        p_span,
        explicit_vals,
        call_arg_count,
        dm,
        diag,
        ctx,
        cf_ctx,
        call_span,
        call_arg_kws=call_arg_kws,
        receiver_is_instance=receiver_is_instance,
    )
    if slot_res.err_diag:
        return slot_res.err_diag
    var sub_vals = slot_res.sub_vals.copy()
    var all_concrete = slot_res.all_concrete and enclosing_struct_concrete
    var spec_key = slot_res.spec_key.copy()

    for pi in range(len(sub_vals)):
        var is_def_filled = (
            pi < len(slot_res.slot_filled)
            and slot_res.slot_filled[pi]
            and (
                pi >= len(slot_res.slot_arg_idx)
                or slot_res.slot_arg_idx[pi] < 0
            )
        )
        if is_def_filled:
            var def_tid = TypeId.INVALID
            if case .type_val(t0) = sub_vals[pi]:
                def_tid = t0
            elif case .singleton_val(t0) = sub_vals[pi]:
                def_tid = t0
            if def_tid.is_valid():
                var visited_def = Set[TypeId]()
                if case .some(werr) = _check_type_struct_where_recursive[H](
                    def_tid, dm, diag, ctx, cf_ctx, call_span, visited_def
                ):
                    return werr

    if not fsig.where_constraints.is_empty():
        var wguard = ctx.push_assumption_scope()
        var wfdepth = ctx.push_frame()
        for si in range(
            min(len(enclosing_struct_decls), len(enclosing_struct_vals))
        ):
            var sdp = enclosing_struct_decls[si]
            if sdp.is_valid():
                ctx.bind_decl(sdp, enclosing_struct_vals[si])
                var spsym = dm.arenas.decls.get_entry(sdp).name_sym
                if spsym != 0:
                    ctx.bind_local(spsym, enclosing_struct_vals[si])
        for pi in range(n_params):
            if pi < len(sub_vals) and (
                pi >= len(slot_res.slot_filled) or slot_res.slot_filled[pi]
            ):
                ctx.bind_decl(pdecls[pi], sub_vals[pi])
                var psym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
                if psym != 0:
                    ctx.bind_local(psym, sub_vals[pi])
        var werr = _discharge_fn_where_constraints[H](
            fd,
            fsig,
            p_span,
            sub_vals,
            all_concrete,
            dm,
            diag,
            ctx,
            cf_ctx,
            call_span,
            slot_res.slot_filled,
            enclosing_struct_vals=enclosing_struct_vals,
        )
        ctx.pop_frame(wfdepth)
        ctx.pop_assumption_scope(wguard)
        if werr:
            return werr

    var eff_spec_key = (
        enclosing_struct_key + "|" + spec_key if enclosing_struct_key
        != "" else spec_key
    ) + (
        _enclosing_spec_key(fd, ctx, dm) if len(
            cf_ctx.recursion.active_ct_calls
        )
        > 0 else String("")
    )
    if (
        all_concrete
        and not cf_ctx.exec.in_uninstantiated_generic
        and fe.source_kind == DeclOriginSource.mojo_source
        and eff_spec_key not in cf_ctx.memo.checked_fn_specs
    ):
        cf_ctx.memo.checked_fn_specs.add(eff_spec_key)
        try:
            _ = dm.materialize_decl_body(diag, fd, call_span)
        except err:
            return ctx._emit_diag(
                diag,
                "decl-materialization-error",
                call_span,
                String(err),
            )
        var fe_mat = dm.arenas.decls.get_entry(fd).copy()
        if fe_mat.is_erroneous:
            return fe_mat.primary_diag
        var ref_opt = dm.decl_ast_ref.get(fd)
        if dm.arenas.decls.has_body(fd) and ref_opt:
            var ri = ref_opt.value()
            var ffid = ri[0]
            var fsid = ri[1]
            var fast = dm.files.entries[Int(ffid.raw)].ast_idx
            var fsk = dm.files.asts[Int(fast)].get_stmt(fsid).kind
            if case .def_decl(dd_idx) = fsk:
                var dd = dm.files.asts[Int(fast)].get_def_decl(dd_idx)
                var bv = dm.files.asts[Int(fast)].view_stmt_ids(dd.body)
                var bstmts = List[StmtId](capacity=len(bv))
                for bi in range(len(bv)):
                    bstmts.append(bv[bi])
                var saved_rt = cf_ctx.exec.runtime_arg_syms.copy()
                var saved_rt_t = cf_ctx.exec.runtime_arg_types.copy()
                var saved_vp = cf_ctx.exec.variadic_pack_syms.copy()
                var saved_enc = cf_ctx.exec.encountered_var_decls.copy()
                var saved_enc_alias = cf_ctx.exec.encountered_alias_decls.copy()
                var saved_imm = cf_ctx.exec.immutable_bindings.copy()
                var saved_uninst = cf_ctx.exec.in_uninstantiated_generic
                var is_nested_fn_closure = (
                    dm.arenas.decls.is_valid_id(fe.parent_decl)
                    and dm.arenas.decls.get_entry(fe.parent_decl).kind
                    == DeclKind.fn_decl
                )
                if is_nested_fn_closure:
                    cf_ctx.exec.runtime_arg_syms = saved_rt.copy()
                    cf_ctx.exec.runtime_arg_types = saved_rt_t.copy()
                    cf_ctx.exec.variadic_pack_syms = saved_vp.copy()
                else:
                    cf_ctx.exec.runtime_arg_syms = Set[UInt32]()
                    cf_ctx.exec.runtime_arg_types = Dict[UInt32, TypeId]()
                    cf_ctx.exec.variadic_pack_syms = Set[UInt32]()
                cf_ctx.exec.encountered_var_decls = Set[DeclId]()
                cf_ctx.exec.encountered_alias_decls = Set[DeclId]()
                cf_ctx.exec.immutable_bindings = Set[UInt32]()
                cf_ctx.exec.in_uninstantiated_generic = saved_uninst
                var a_specs_v = dm.arenas.types.fn_param_slice_view(a_span)
                var a_specs = List[FnParamSpec](capacity=len(a_specs_v))
                for ai in range(len(a_specs_v)):
                    a_specs.append(a_specs_v[ai])
                for ai in range(len(a_specs)):
                    if a_specs[ai].name_sym != 0:
                        cf_ctx.exec.runtime_arg_syms.add(a_specs[ai].name_sym)
                        var a_eff_t1 = _effective_fn_arg_type(
                            a_specs[ai], fe, dm, diag, enclosing_struct_vals
                        )
                        cf_ctx.exec.runtime_arg_types[
                            a_specs[ai].name_sym
                        ] = a_eff_t1
                        var is_vp_arg1 = (
                            a_specs[ai].passing == PassingKind.variadic_types
                        )
                        if not is_vp_arg1 and a_eff_t1.is_valid():
                            var a_c1 = dm.arenas.types.resolve_canonical(
                                a_eff_t1
                            )
                            if a_c1.is_valid() and Int(a_c1.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .ref_type(ar_in1, _, _) = (
                                    dm.arenas.types.get(a_c1).kind
                                ):
                                    a_c1 = dm.arenas.types.resolve_canonical(
                                        ar_in1
                                    )
                            if a_c1.is_valid() and Int(a_c1.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(vsd1_r, _) = (
                                    dm.arenas.types.get(a_c1).kind
                                ):
                                    var vsd1 = _unwrap_import_decl(
                                        dm, diag, vsd1_r, fe.span
                                    )
                                    if dm.arenas.std_symbols.is_kind(
                                        vsd1, StdSymbolKind.variadic_pack
                                    ):
                                        is_vp_arg1 = True
                        if (
                            not is_vp_arg1
                            and a_specs[ai].name_sym == StringInterner.SYM_SELF
                            and dm.arenas.std_symbols.is_kind(
                                fe.parent_decl, StdSymbolKind.variadic_pack
                            )
                        ):
                            is_vp_arg1 = True
                        if is_vp_arg1:
                            cf_ctx.exec.variadic_pack_syms.add(
                                a_specs[ai].name_sym
                            )
                cf_ctx.recursion.active_ct_calls.append(fd)
                var scope_guard = ctx.push_assumption_scope()
                var fdepth = ctx.push_frame()
                for si in range(
                    min(len(enclosing_struct_decls), len(enclosing_struct_vals))
                ):
                    var sdp = enclosing_struct_decls[si]
                    if sdp.is_valid():
                        ctx.bind_decl(sdp, enclosing_struct_vals[si])
                        var spsym = dm.arenas.decls.get_entry(sdp).name_sym
                        if spsym != 0:
                            ctx.bind_local(spsym, enclosing_struct_vals[si])
                            cf_ctx.exec.immutable_bindings.add(spsym)
                for pi in range(n_params):
                    if pi < len(sub_vals) and (
                        pi >= len(slot_res.slot_filled)
                        or slot_res.slot_filled[pi]
                    ):
                        ctx.bind_decl(pdecls[pi], sub_vals[pi])
                        var psym = dm.arenas.decls.get_entry(
                            pdecls[pi]
                        ).name_sym
                        if psym != 0:
                            ctx.bind_local(psym, sub_vals[pi])
                            cf_ctx.exec.immutable_bindings.add(psym)
                for ai in range(len(a_specs)):
                    if a_specs[ai].name_sym != 0:
                        _ = cf_ctx.exec.immutable_bindings.discard(
                            a_specs[ai].name_sym
                        )
                if len(cf_ctx.exec.runtime_arg_types) > 0 and (
                    n_params > 0 or len(enclosing_struct_vals) > 0
                ):
                    var fn_slot_exprs = List[ParamExprId](capacity=n_params)
                    for pi in range(n_params):
                        if pi < len(sub_vals) and (
                            pi >= len(slot_res.slot_filled)
                            or slot_res.slot_filled[pi]
                        ):
                            fn_slot_exprs.append(
                                _pvalue_to_param_expr(
                                    dm.arenas.param_exprs, sub_vals[pi]
                                )
                            )
                        else:
                            fn_slot_exprs.append(ParamExprId.INVALID)
                    var struct_slot_exprs = List[ParamExprId](
                        capacity=len(enclosing_struct_vals)
                    )
                    for si in range(len(enclosing_struct_vals)):
                        struct_slot_exprs.append(
                            _pvalue_to_param_expr(
                                dm.arenas.param_exprs, enclosing_struct_vals[si]
                            )
                        )
                    var rt_updates = List[Tuple[UInt32, TypeId]]()
                    for rt_entry in cf_ctx.exec.runtime_arg_types.items():
                        var sub_rt = rt_entry.value
                        if sub_rt.is_valid():
                            if len(fn_slot_exprs) > 0:
                                var fn_repl = IndexParameterReplacer.full(
                                    ImmSpan(fn_slot_exprs)
                                )
                                sub_rt = fn_repl.replace_type(
                                    sub_rt,
                                    dm.arenas.param_exprs,
                                    dm.arenas.types,
                                    dm.arenas.origins,
                                    dm.arenas.constraints,
                                    diag,
                                    call_span,
                                )
                            if len(struct_slot_exprs) > 0:
                                var st_repl = IndexParameterReplacer.full(
                                    ImmSpan(struct_slot_exprs)
                                )
                                sub_rt = st_repl.replace_type(
                                    sub_rt,
                                    dm.arenas.param_exprs,
                                    dm.arenas.types,
                                    dm.arenas.origins,
                                    dm.arenas.constraints,
                                    diag,
                                    call_span,
                                )
                            sub_rt = _substitute_bound_type_for_reflect(
                                sub_rt,
                                ctx,
                                dm,
                                diag,
                                cf_ctx.memo.inliner,
                                call_span,
                                emit_div_zero_error=False,
                            )
                            rt_updates.append((rt_entry.key, sub_rt))
                    for ui in range(len(rt_updates)):
                        cf_ctx.exec.runtime_arg_types[
                            rt_updates[ui][0]
                        ] = rt_updates[ui][1]
                if not fsig.where_constraints.is_empty() and not (
                    cf_ctx.phase3.phase3_completed
                    and not cf_ctx.exec.in_comptime_expr
                ):
                    _ = _discharge_fn_where_constraints[H](
                        fd,
                        fsig,
                        p_span,
                        sub_vals,
                        all_concrete,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        call_span,
                        slot_res.slot_filled,
                        enclosing_struct_vals=enclosing_struct_vals,
                    )
                var fn_scp = (
                    fsig.members_scope if fsig.members_scope.is_valid() else fe.scope
                )
                var fcf = H.eval_comptime_block(
                    ffid,
                    fast,
                    bstmts,
                    fn_scp,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    in_fn_body=True,
                    interpret_runtime=False,
                )
                ctx.pop_frame(fdepth)
                ctx.pop_assumption_scope(scope_guard)
                _ = cf_ctx.recursion.active_ct_calls.pop()
                cf_ctx.exec.in_uninstantiated_generic = saved_uninst
                cf_ctx.exec.immutable_bindings = saved_imm^
                cf_ctx.exec.encountered_alias_decls = saved_enc_alias^
                cf_ctx.exec.encountered_var_decls = saved_enc^
                cf_ctx.exec.variadic_pack_syms = saved_vp^
                cf_ctx.exec.runtime_arg_syms = saved_rt^
                cf_ctx.exec.runtime_arg_types = saved_rt_t^
                if case .error_poisoned(edid) = fcf.outcome:
                    return edid
    var all_concrete_for_mojoc = all_concrete
    if (
        not all_concrete_for_mojoc
        and enclosing_struct_concrete
        and fe.source_kind != DeclOriginSource.mojo_source
    ):
        all_concrete_for_mojoc = True
        var n_p_specs = Int(p_span.count)
        for pi in range(n_params):
            if pi < len(slot_res.slot_filled) and slot_res.slot_filled[pi]:
                if not _pvalue_is_concrete(sub_vals[pi], dm):
                    all_concrete_for_mojoc = False
                    break
            else:
                var p_pk = (
                    dm.arenas.types.fn_param_slice_view(p_span)[
                        pi
                    ].passing if pi
                    < n_p_specs else PassingKind.pos_or_kw
                )
                if p_pk == PassingKind.implicit:
                    continue
                if p_pk == PassingKind.infer_only or pi >= n_p_specs:
                    var ptid = (
                        dm.arenas.types.fn_param_slice_view(p_span)[
                            pi
                        ].type_id if pi
                        < n_p_specs else TypeId.INVALID
                    )
                    if (
                        not ptid.is_valid()
                        and pi < len(pdecls)
                        and pdecls[pi].is_valid()
                        and dm.arenas.decls.has_signature(pdecls[pi])
                    ):
                        ptid = dm.arenas.decls.get_signature(pdecls[pi]).type_id
                    var is_orig_slot = False
                    if ptid.is_valid():
                        var ct = dm.arenas.types.resolve_canonical(ptid)
                        var depth = 0
                        while (
                            depth < 4
                            and ct.is_valid()
                            and Int(ct.raw) < Int(dm.arenas.types.count())
                        ):
                            var tk = dm.arenas.types.get(ct).kind
                            if case .generator_type(_, body_tid, _) = tk:
                                ct = dm.arenas.types.resolve_canonical(body_tid)
                                depth += 1
                            elif case .meta_type(inner_tid) = tk:
                                ct = dm.arenas.types.resolve_canonical(
                                    inner_tid
                                )
                                depth += 1
                            elif case .origin_type(_) = tk:
                                is_orig_slot = True
                                break
                            elif case .struct_type(osd_raw, _) = tk:
                                var osd = _unwrap_import_decl(
                                    dm, diag, osd_raw, call_span
                                )
                                var osk = dm.arenas.std_symbols.kind_of_decl(
                                    osd
                                )
                                if (
                                    osk == StdSymbolKind.origin
                                    or osk == StdSymbolKind.mut_origin
                                    or osk == StdSymbolKind.imm_origin
                                ):
                                    is_orig_slot = True
                                break
                            else:
                                break
                    if is_orig_slot:
                        continue
                all_concrete_for_mojoc = False
                break
    if (
        all_concrete_for_mojoc
        and not cf_ctx.exec.in_uninstantiated_generic
        and fe.source_kind != DeclOriginSource.mojo_source
        and eff_spec_key not in cf_ctx.memo.checked_fn_specs
    ):
        cf_ctx.memo.checked_fn_specs.add(eff_spec_key)
        var wguard2 = ctx.push_assumption_scope()
        var wf2 = ctx.push_frame()
        for si in range(
            min(len(enclosing_struct_decls), len(enclosing_struct_vals))
        ):
            var sdp = enclosing_struct_decls[si]
            if sdp.is_valid():
                ctx.bind_decl(sdp, enclosing_struct_vals[si])
                var spsym = dm.arenas.decls.get_entry(sdp).name_sym
                if spsym != 0:
                    ctx.bind_local(spsym, enclosing_struct_vals[si])
        var lit_res = _try_eval_mojoc_lit_fn_body[H](
            fd,
            fe,
            fsig,
            sub_vals,
            List[PValue](),
            dm,
            diag,
            ctx,
            cf_ctx,
            call_span,
            check_comptime_only=True,
        )
        ctx.pop_frame(wf2)
        ctx.pop_assumption_scope(wguard2)
        if lit_res:
            var lrv = lit_res.take()
            if lrv.kind == EvalOutcomeKind.error_poisoned:
                return _eval_diag_id(lrv)
    return None


def _origin_type_mutability[
    H: ComptimeEvalDispatch
](
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> TriBool:
    if depth > 8 or not tid.is_valid():
        return TriBool.unknown
    var ct = _unwrap_ref_and_canon(tid, dm)
    var unwrap_steps = 0
    while (
        unwrap_steps < 8
        and ct.is_valid()
        and Int(ct.raw) < Int(dm.arenas.types.count())
    ):
        match dm.arenas.types.get(ct).kind:
            case .meta_type(inner_m):
                ct = _unwrap_ref_and_canon(inner_m, dm)
                unwrap_steps += 1
            case .generator_type(_, body_t, _):
                ct = _unwrap_ref_and_canon(body_t, dm)
                unwrap_steps += 1
            case _:
                break
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return TriBool.unknown
    match dm.arenas.types.get(ct).kind:
        case .origin_type(omut):
            var omut_c = omut
            return _origin_mutability_to_tribool(
                omut_c,
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
        case .struct_type(osd_raw, opspan):
            var opspan_c = opspan
            var osd = _unwrap_import_decl(dm, diag, osd_raw, span)
            var osk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                osd, dm.arenas.decls, dm.arenas.interner
            )
            if (
                StdSymbols.is_imm_origin_kind(osk)
                or osk == StdSymbolKind.static_origin
            ):
                return TriBool.no
            if StdSymbols.is_mut_origin_kind(osk):
                return TriBool.yes
            if (
                osk == StdSymbolKind.origin
                or osk == StdSymbolKind.any_origin
                or osk == StdSymbolKind.untracked_origin
            ):
                var opv = dm.arenas.types.param_slice_view(opspan_c)
                var ops = List[ParamExprId](capacity=len(opv))
                for oi in range(len(opv)):
                    ops.append(opv[oi])
                for oi in range(len(ops)):
                    var om = _origin_param_expr_mutability[H](
                        ops[oi], dm, diag, ctx, cf_ctx, span, depth + 1
                    )
                    if om != TriBool.unknown:
                        return om
        case _:
            pass
    return TriBool.unknown


def _origin_param_expr_mutability[
    H: ComptimeEvalDispatch
](
    pe: ParamExprId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> TriBool:
    if depth > 8 or not pe.is_valid():
        return TriBool.unknown
    var ev = eval_param_expr_with_inliner(
        pe,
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
    if ev.kind == EvalOutcomeKind.error_poisoned:
        return TriBool.unknown
    match ev.value:
        case .bool_val(b):
            return TriBool.yes if b else TriBool.no
        case .int_val(iv, itid):
            if itid.is_valid() and Int(itid.raw) < Int(dm.arenas.types.count()):
                if case .mlir_int_type(bw, _) = dm.arenas.types.get(itid).kind:
                    if bw == 1:
                        return TriBool.yes if iv != 0 else TriBool.no
        case .origin_val(oid):
            return _origin_mutability_to_tribool(
                dm.arenas.origins.mutability_of(oid),
                dm,
                diag,
                ctx,
                cf_ctx,
                span,
                depth + 1,
            )
        case .type_val(tv) | .singleton_val(tv):
            return _origin_type_mutability[H](
                tv, dm, diag, ctx, cf_ctx, span, depth + 1
            )
        case .struct_val(sv_tid, fspan):
            var sv_tid_c = sv_tid
            var fspan_c = fspan
            var tm = _origin_type_mutability[H](
                sv_tid_c, dm, diag, ctx, cf_ctx, span, depth + 1
            )
            if tm != TriBool.unknown:
                return tm
            var sct = _unwrap_ref_and_canon(sv_tid_c, dm)
            if sct.is_valid() and Int(sct.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(ssd_raw, _) = dm.arenas.types.get(
                    sct
                ).kind:
                    var ssd = _unwrap_import_decl(dm, diag, ssd_raw, span)
                    var ssk = (
                        dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                            ssd, dm.arenas.decls, dm.arenas.interner
                        )
                    )
                    if ssk == StdSymbolKind.bool_type:
                        var fargs = dm.arenas.param_exprs._snapshot_args(
                            fspan_c
                        )
                        if len(fargs) >= 1:
                            var fev = eval_param_expr_with_inliner(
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
                            if fev.kind != EvalOutcomeKind.error_poisoned:
                                if case .bool_val(fb) = fev.value:
                                    return TriBool.yes if fb else TriBool.no
                                elif case .int_val(fiv, _) = fev.value:
                                    return TriBool.yes if (
                                        fiv != 0
                                    ) else TriBool.no
                    elif (
                        ssk == StdSymbolKind.origin
                        or ssk == StdSymbolKind.any_origin
                        or ssk == StdSymbolKind.untracked_origin
                    ):
                        var fargs = dm.arenas.param_exprs._snapshot_args(
                            fspan_c
                        )
                        for fi in range(len(fargs)):
                            var fm = _origin_param_expr_mutability[H](
                                fargs[fi],
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                span,
                                depth + 1,
                            )
                            if fm != TriBool.unknown:
                                return fm
        case .symbolic_param_expr(spe):
            if spe.is_valid() and Int(spe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                    case .param_decl_ref(pd_raw, ptid):
                        var pd_raw_c = pd_raw
                        var ptid_c = ptid
                        var pd = _unwrap_import_decl(dm, diag, pd_raw_c, span)
                        if dm.arenas.decls.is_valid_id(pd):
                            var psk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                                pd, dm.arenas.decls, dm.arenas.interner
                            )
                            if (
                                StdSymbols.is_imm_origin_kind(psk)
                                or psk == StdSymbolKind.static_origin
                            ):
                                return TriBool.no
                            if StdSymbols.is_mut_origin_kind(psk):
                                return TriBool.yes
                            if (
                                dm.arenas.decls.get_entry(pd).kind
                                == DeclKind.alias_decl
                            ):
                                var ar = H.eval_alias_decl_value(
                                    pd, dm, diag, ctx, cf_ctx, span
                                )
                                if ar.kind != EvalOutcomeKind.error_poisoned:
                                    if case .origin_val(oid) = ar.value:
                                        var om = _origin_mutability_to_tribool(
                                            dm.arenas.origins.mutability_of(
                                                oid
                                            ),
                                            dm,
                                            diag,
                                            ctx,
                                            cf_ctx,
                                            span,
                                            depth + 1,
                                        )
                                        if om != TriBool.unknown:
                                            return om
                                    elif case .type_val(atv) = ar.value:
                                        var om = _origin_type_mutability[H](
                                            atv,
                                            dm,
                                            diag,
                                            ctx,
                                            cf_ctx,
                                            span,
                                            depth + 1,
                                        )
                                        if om != TriBool.unknown:
                                            return om
                                    elif case .singleton_val(atv) = ar.value:
                                        var om = _origin_type_mutability[H](
                                            atv,
                                            dm,
                                            diag,
                                            ctx,
                                            cf_ctx,
                                            span,
                                            depth + 1,
                                        )
                                        if om != TriBool.unknown:
                                            return om
                        if ptid_c.is_valid():
                            return _origin_type_mutability[H](
                                ptid_c, dm, diag, ctx, cf_ctx, span, depth + 1
                            )
                    case .param_index_ref(_, _, ptid):
                        var ptid_i = ptid
                        if ptid_i.is_valid():
                            return _origin_type_mutability[H](
                                ptid_i, dm, diag, ctx, cf_ctx, span, depth + 1
                            )
                    case .apply(fn_pe, args_span, _):
                        var fn_pe_c = fn_pe
                        var args_span_c = args_span
                        if fn_pe_c.is_valid() and Int(fn_pe_c.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .param_decl_ref(fpd_raw, _) = (
                                dm.arenas.param_exprs.nodes[Int(fn_pe_c.raw)]
                            ):
                                var fpd = _unwrap_import_decl(
                                    dm, diag, fpd_raw, span
                                )
                                if dm.arenas.decls.is_valid_id(fpd):
                                    var fsym = dm.arenas.decls.get_entry(
                                        fpd
                                    ).name_sym
                                    if (
                                        fsym == StringInterner.SYM_ORIGIN_OF
                                        or fsym
                                        == StringInterner.SYM_DUNDER_ORIGIN_OF
                                    ):
                                        var fargs = dm.arenas.param_exprs._snapshot_args(
                                            args_span_c
                                        )
                                        var acc = TriBool.yes
                                        for fi in range(len(fargs)):
                                            var fm = (
                                                _origin_param_expr_mutability[
                                                    H
                                                ](
                                                    fargs[fi],
                                                    dm,
                                                    diag,
                                                    ctx,
                                                    cf_ctx,
                                                    span,
                                                    depth + 1,
                                                )
                                            )
                                            acc = acc.logical_and(fm)
                                            if acc == TriBool.no:
                                                return TriBool.no
                                        return acc
                    case _:
                        pass
        case _:
            pass
    return TriBool.unknown


def _ptr_or_span_subscript_mutability[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    base_e: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> Optional[TriBool]:
    if depth > 8:
        return None
    var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
    if not bu.is_valid():
        return None
    var bu_kind = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
    if case .if_else(then_e, _, else_e) = bu_kind:
        var then_c = then_e
        var else_c = else_e
        var t_mut = _ptr_or_span_subscript_mutability[H](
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
        var e_mut = _ptr_or_span_subscript_mutability[H](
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
        if t_mut and e_mut:
            return t_mut.value().logical_and(e_mut.value())
        if case .some(tm) = t_mut:
            if tm == TriBool.no:
                return TriBool.no
        if case .some(em) = e_mut:
            if em == TriBool.no:
                return TriBool.no
    if case .call(_, _) = bu_kind:
        if case .some(ast_pm) = _ast_fn_ptr_or_span_ret_mutability[H](
            file_id, ast_idx, bu, scope, dm, diag, ctx, cf_ctx, span
        ):
            if ast_pm != TriBool.unknown:
                return ast_pm
    var tid = TypeId.INVALID
    if case .decl_ref(bsym, _) = bu_kind:
        var bsym_u: UInt32 = bsym
        if case .some(rt_tid) = cf_ctx.exec.runtime_arg_types.find(bsym_u):
            tid = rt_tid
        elif case .some(lv) = ctx.lookup_local(bsym_u):
            tid = _infer_pvalue_type_id(lv, dm, cf_ctx)
        if not tid.is_valid() or tid == dm.arenas.types.type_type():
            var hits = _lookup_lexical_cf(dm, cf_ctx, scope, bsym_u)
            if len(hits) > 0:
                var bd = _unwrap_import_decl(dm, diag, hits[0], span)
                if dm.arenas.decls.is_valid_id(bd):
                    if not dm.arenas.decls.has_signature(bd):
                        try:
                            _ = dm.resolve_decl_signature(diag, bd, span)
                        except:
                            pass
                    if dm.arenas.decls.has_signature(bd):
                        var sig_tid = dm.arenas.decls.get_signature(bd).type_id
                        if sig_tid.is_valid():
                            tid = sig_tid
    if not tid.is_valid() or tid == dm.arenas.types.type_type():
        if case .some(rt_t) = _resolve_expr_type_for_mat[H](
            file_id,
            ast_idx,
            bu,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            allow_type_expr=False,
        ):
            tid = rt_t
    if not tid.is_valid():
        return None
    var ct = _unwrap_ref_and_canon(tid, dm)
    var unwrap_steps = 0
    while (
        unwrap_steps < 8
        and ct.is_valid()
        and Int(ct.raw) < Int(dm.arenas.types.count())
    ):
        match dm.arenas.types.get(ct).kind:
            case .meta_type(inner_m):
                ct = _unwrap_ref_and_canon(inner_m, dm)
                unwrap_steps += 1
            case .generator_type(_, body_t, _):
                ct = _unwrap_ref_and_canon(body_t, dm)
                unwrap_steps += 1
            case _:
                break
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(ct).kind:
        case .struct_type(sd_raw, pspan):
            var st_pspan = pspan
            var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
            var ssk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            if (
                ssk == StdSymbolKind.imm_pointer
                or ssk == StdSymbolKind.imm_span
            ):
                return TriBool.no
            if (
                ssk == StdSymbolKind.mut_pointer
                or ssk == StdSymbolKind.mut_span
            ):
                return TriBool.yes
            if ssk == StdSymbolKind.pointer or ssk == StdSymbolKind.span:
                var pv = dm.arenas.types.param_slice_view(st_pspan)
                var params = List[ParamExprId](capacity=len(pv))
                for pi in range(len(pv)):
                    params.append(pv[pi])
                for pi in range(len(params)):
                    var pm = _origin_param_expr_mutability[H](
                        params[pi], dm, diag, ctx, cf_ctx, span
                    )
                    if pm != TriBool.unknown:
                        return pm
                return TriBool.unknown
        case _:
            pass
    return None


def _resolve_attr_base_decl_for_immut[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    base_e: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[DeclId]:
    var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
    if not bu.is_valid():
        return None
    var tid = TypeId.INVALID
    var br_tok = ctx.begin_speculative_diags()
    var br = H.eval_comptime_ast_expr(
        file_id,
        ast_idx,
        bu,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        require_comptime=False,
        is_unevaluated=True,
    )
    ctx.discard_speculative_diags(br_tok, diag)
    ctx.end_speculative_diags(br_tok, diag, commit=False)
    if br.kind != EvalOutcomeKind.error_poisoned:
        match br.value:
            case (
                .type_val(bt)
                | .singleton_val(bt)
                | .struct_val(bt, _)
                | .enum_val(bt, _, _)
            ):
                tid = bt
            case .symbolic_param_expr(spe):
                if case .some(rt_info) = cf_ctx.exec.runtime_expr_types.find(
                    spe
                ):
                    if rt_info[1].is_valid():
                        tid = rt_info[1]
                elif spe.is_valid() and Int(spe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .param_decl_ref(md_raw, pt) = (
                        dm.arenas.param_exprs.nodes[Int(spe.raw)]
                    ):
                        var md_raw_c = md_raw
                        var pt_c = pt
                        var md = _unwrap_import_decl(dm, diag, md_raw_c, span)
                        if dm.arenas.decls.is_valid_id(md):
                            var mk = dm.arenas.decls.get_entry(md).kind
                            if (
                                mk == DeclKind.package_decl
                                or mk == DeclKind.file_module_decl
                                or (
                                    mk == DeclKind.import_decl
                                    and md in dm.import_resolved_module
                                )
                            ):
                                return md
                        if (
                            pt_c.is_valid()
                            and pt_c != dm.arenas.types.type_type()
                        ):
                            tid = pt_c
            case _:
                pass
    if not tid.is_valid() or tid == dm.arenas.types.type_type():
        if case .some(rt_t) = _resolve_expr_type_for_mat[H](
            file_id,
            ast_idx,
            bu,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            allow_type_expr=True,
        ):
            tid = rt_t
    if not tid.is_valid() or tid == dm.arenas.types.type_type():
        var bk = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
        if case .decl_ref(bsym, _) = bk:
            if bsym == StringInterner.SYM_SELF:
                var shits = dm.arenas.scopes.lookup_lexical(
                    scope, StringInterner.SYM_SELF_TYPE
                )
                if len(shits) > 0:
                    var sd = _unwrap_import_decl(dm, diag, shits[0], span)
                    if dm.arenas.decls.is_valid_id(sd):
                        var sk = dm.arenas.decls.get_entry(sd).kind
                        if (
                            sk == DeclKind.struct_decl
                            or sk == DeclKind.enum_decl
                            or sk == DeclKind.union_decl
                            or sk == DeclKind.trait_decl
                        ):
                            return sd
    if not tid.is_valid():
        return None
    var ct = _unwrap_ref_and_canon(tid, dm)
    if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
        if case .meta_type(inner_m) = dm.arenas.types.get(ct).kind:
            ct = _unwrap_ref_and_canon(inner_m, dm)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(ct).kind:
        case .struct_type(sd_raw, _):
            var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
            if dm.arenas.decls.is_valid_id(sd):
                return sd
        case .trait_type(tref):
            var td = _unwrap_import_decl(
                dm, diag, dm.arenas.traits.get(tref).decl, span
            )
            if dm.arenas.decls.is_valid_id(td):
                return td
        case _:
            pass
    return None


def _resolve_sym_std_kind_ms(
    sym: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> StdSymbolKind:
    if not dm.arenas.std_symbols.mounted:
        return StdSymbols.classify_sym(sym, dm.arenas.interner)[0]
    var hits: List[DeclId]
    try:
        hits = _lookup_with_wildcards_cf(dm, diag, cf_ctx, scope, sym, span)
    except:
        hits = _lookup_lexical_cf(dm, cf_ctx, scope, sym)
    if len(hits) == 0:
        hits = dm.lookup_prelude_symbol(diag, sym)
    if len(hits) == 0:
        return StdSymbolKind.none
    var d = _unwrap_import_decl(dm, diag, hits[0], span)
    return dm.arenas.std_symbols.kind_of_decl(d)


def _ast_expr_has_origin_of_root(
    ast: FileAstArena, expr_id: ExprId, interner: StringInterner
) -> Bool:
    _ = interner
    var cur = expr_id
    var steps = 0
    while steps < 16 and cur.is_valid():
        var u = ast.unwrap_parens(cur)
        if not u.is_valid():
            return False
        match ast.get_expr(u).kind:
            case .magic_call(mk, _):
                return mk == AstMagicKind.magic_origin_of
            case .call(callee, _):
                var cu = ast.unwrap_parens(callee)
                if cu.is_valid():
                    if case .decl_ref(csym, _) = ast.get_expr(cu).kind:
                        if (
                            csym == StringInterner.SYM_ORIGIN_OF
                            or csym == StringInterner.SYM_DUNDER_ORIGIN_OF
                        ):
                            return True
                return False
            case .attr_ref(base_e, _, _) | .subscript(base_e, _):
                cur = base_e
                steps += 1
            case _:
                return False
    return False


def _ast_ref_origin_expr_mutability[
    H: ComptimeEvalDispatch
](
    ro_expr: ExprId,
    fid: FileId,
    ast_idx: UInt32,
    fd: DeclId,
    fentry: DeclEntry,
    dd: AstDefDecl,
    fn_sub_vals: List[PValue],
    struct_sub_vals: List[PValue],
    struct_all_concrete: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    err_span: FileSpan,
    depth: Int = 0,
) -> TriBool:
    if depth > 8 or not ro_expr.is_valid():
        return TriBool.unknown
    var ro_u = dm.files.asts[Int(ast_idx)].unwrap_parens(ro_expr)
    if not ro_u.is_valid():
        return TriBool.unknown
    var ro_kind = dm.files.asts[Int(ast_idx)].get_expr(ro_u).kind
    match ro_kind:
        case .decl_ref(rsym, _):
            var r_scope = fentry.scope
            if dm.arenas.decls.has_signature(fd):
                var fms = dm.arenas.decls.get_signature(fd).members_scope
                if fms.is_valid():
                    r_scope = fms
            var rsk = _resolve_sym_std_kind_ms(
                rsym, r_scope, dm, diag, cf_ctx, err_span
            )
            if (
                StdSymbols.is_imm_origin_kind(rsk)
                or rsk == StdSymbolKind.static_origin
            ):
                return TriBool.no
            if StdSymbols.is_mut_origin_kind(rsk):
                return TriBool.yes
            var aview = dm.files.asts[Int(ast_idx)].view_params(dd.sig.args)
            for ai in range(len(aview)):
                if aview[ai].name_sym == rsym:
                    if aview[ai].convention == AstArgConvention.mut:
                        return TriBool.yes
                    if (
                        aview[ai].convention == AstArgConvention.imm
                        or aview[ai].convention == AstArgConvention.unspecified
                        or aview[ai].convention
                        == AstArgConvention.read_deprecated
                    ):
                        return TriBool.no
                    if aview[ai].convention == AstArgConvention.ref_arg:
                        if aview[ai].ref_origin_expr.is_valid():
                            return _ast_ref_origin_expr_mutability[H](
                                aview[ai].ref_origin_expr,
                                fid,
                                ast_idx,
                                fd,
                                fentry,
                                dd,
                                fn_sub_vals,
                                struct_sub_vals,
                                struct_all_concrete,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                err_span,
                                depth + 1,
                            )
                        return TriBool.unknown
                    return TriBool.unknown
            var pview = dm.files.asts[Int(ast_idx)].view_params(dd.sig.params)
            for pi in range(len(pview)):
                if pview[pi].name_sym == rsym:
                    if pi < len(fn_sub_vals):
                        if case .type_val(tv) = fn_sub_vals[pi]:
                            return _origin_type_mutability[H](
                                tv, dm, diag, ctx, cf_ctx, err_span
                            )
                        elif case .origin_val(oid) = fn_sub_vals[pi]:
                            return _origin_mutability_to_tribool(
                                dm.arenas.origins.mutability_of(oid),
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                err_span,
                            )
                    if dm.arenas.decls.has_signature(fd):
                        var pdecls = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_signature(fd).param_decls
                        )
                        if pi < len(pdecls):
                            var p_tid = dm.arenas.decls.get_signature(
                                pdecls[pi]
                            ).type_id
                            return _origin_type_mutability[H](
                                p_tid, dm, diag, ctx, cf_ctx, err_span
                            )
                    return TriBool.unknown
            var parent_d = _unwrap_import_decl(
                dm, diag, fentry.parent_decl, err_span
            )
            if dm.arenas.decls.is_valid_id(
                parent_d
            ) and dm.arenas.decls.has_signature(parent_d):
                var spdecls = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(parent_d).param_decls
                )
                for spi in range(len(spdecls)):
                    if dm.arenas.decls.get_entry(spdecls[spi]).name_sym == rsym:
                        if struct_all_concrete and spi < len(struct_sub_vals):
                            if case .type_val(tv) = struct_sub_vals[spi]:
                                return _origin_type_mutability[H](
                                    tv, dm, diag, ctx, cf_ctx, err_span
                                )
                            elif case .origin_val(oid) = struct_sub_vals[spi]:
                                return _origin_mutability_to_tribool(
                                    dm.arenas.origins.mutability_of(oid),
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    err_span,
                                )
                        if dm.arenas.decls.has_signature(spdecls[spi]):
                            var sp_tid = dm.arenas.decls.get_signature(
                                spdecls[spi]
                            ).type_id
                            return _origin_type_mutability[H](
                                sp_tid, dm, diag, ctx, cf_ctx, err_span
                            )
                        return TriBool.unknown
        case .magic_call(mk, args_span):
            if mk == AstMagicKind.magic_origin_of:
                var aview = dm.files.asts[Int(ast_idx)].view_call_args(
                    args_span
                )
                if len(aview) == 0:
                    return TriBool.unknown
                var cargs = List[ExprId](capacity=len(aview))
                for ai in range(len(aview)):
                    cargs.append(aview[ai].value)
                var acc = TriBool.yes
                for ai in range(len(cargs)):
                    var root_a = cargs[ai]
                    var peel_steps = 0
                    while peel_steps < 16 and root_a.is_valid():
                        var au = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            root_a
                        )
                        if not au.is_valid():
                            break
                        match dm.files.asts[Int(ast_idx)].get_expr(au).kind:
                            case .attr_ref(base_a, _, _) | .subscript(
                                base_a, _
                            ):
                                root_a = base_a
                                peel_steps += 1
                            case _:
                                root_a = au
                                break
                    var m = _ast_ref_origin_expr_mutability[H](
                        root_a,
                        fid,
                        ast_idx,
                        fd,
                        fentry,
                        dd,
                        fn_sub_vals,
                        struct_sub_vals,
                        struct_all_concrete,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        err_span,
                        depth + 1,
                    )
                    acc = acc.logical_and(m)
                    if acc == TriBool.no:
                        return TriBool.no
                return acc
        case .call(callee, args_span):
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
            if cu.is_valid():
                if case .decl_ref(csym, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                ):
                    if (
                        csym == StringInterner.SYM_ORIGIN_OF
                        or csym == StringInterner.SYM_DUNDER_ORIGIN_OF
                    ):
                        var aview = dm.files.asts[Int(ast_idx)].view_call_args(
                            args_span
                        )
                        if len(aview) == 0:
                            return TriBool.unknown
                        var cargs = List[ExprId](capacity=len(aview))
                        for ai in range(len(aview)):
                            cargs.append(aview[ai].value)
                        var acc = TriBool.yes
                        for ai in range(len(cargs)):
                            var root_a = cargs[ai]
                            var peel_steps = 0
                            while peel_steps < 16 and root_a.is_valid():
                                var au = dm.files.asts[
                                    Int(ast_idx)
                                ].unwrap_parens(root_a)
                                if not au.is_valid():
                                    break
                                match (
                                    dm.files.asts[Int(ast_idx)]
                                    .get_expr(au)
                                    .kind
                                ):
                                    case .attr_ref(base_a, _, _) | .subscript(
                                        base_a, _
                                    ):
                                        root_a = base_a
                                        peel_steps += 1
                                    case _:
                                        root_a = au
                                        break
                            var m = _ast_ref_origin_expr_mutability[H](
                                root_a,
                                fid,
                                ast_idx,
                                fd,
                                fentry,
                                dd,
                                fn_sub_vals,
                                struct_sub_vals,
                                struct_all_concrete,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                err_span,
                                depth + 1,
                            )
                            acc = acc.logical_and(m)
                            if acc == TriBool.no:
                                return TriBool.no
                        return acc
        case .attr_ref(base_o, _, _) | .subscript(base_o, _):
            if _ast_expr_has_origin_of_root(
                dm.files.asts[Int(ast_idx)], base_o, dm.arenas.interner
            ):
                return _ast_ref_origin_expr_mutability[H](
                    base_o,
                    fid,
                    ast_idx,
                    fd,
                    fentry,
                    dd,
                    fn_sub_vals,
                    struct_sub_vals,
                    struct_all_concrete,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    err_span,
                    depth + 1,
                )
        case _:
            pass

    var eval_scope = fentry.scope
    if dm.arenas.decls.has_signature(fd):
        var ms = dm.arenas.decls.get_signature(fd).members_scope
        if ms.is_valid():
            eval_scope = ms
    if eval_scope.is_valid():
        var ef = ctx.push_frame()
        var parent_d = _unwrap_import_decl(
            dm, diag, fentry.parent_decl, err_span
        )
        if (
            struct_all_concrete
            and len(struct_sub_vals) > 0
            and dm.arenas.decls.is_valid_id(parent_d)
            and dm.arenas.decls.has_signature(parent_d)
        ):
            var spdecls = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(parent_d).param_decls
            )
            for spi in range(min(len(spdecls), len(struct_sub_vals))):
                ctx.bind_decl(spdecls[spi], struct_sub_vals[spi])
                var ssym = dm.arenas.decls.get_entry(spdecls[spi]).name_sym
                if ssym != 0:
                    ctx.bind_local(ssym, struct_sub_vals[spi])
        if len(fn_sub_vals) > 0 and dm.arenas.decls.has_signature(fd):
            var fpdecls = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(fd).param_decls
            )
            for fpi in range(min(len(fpdecls), len(fn_sub_vals))):
                ctx.bind_decl(fpdecls[fpi], fn_sub_vals[fpi])
                var fsym = dm.arenas.decls.get_entry(fpdecls[fpi]).name_sym
                if fsym != 0:
                    ctx.bind_local(fsym, fn_sub_vals[fpi])
        var or_tok = ctx.begin_speculative_diags()
        var or_res = H.eval_comptime_ast_expr(
            fid,
            ast_idx,
            ro_u,
            eval_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        ctx.discard_speculative_diags(or_tok, diag)
        ctx.end_speculative_diags(or_tok, diag, commit=False)
        ctx.pop_frame(ef)
        if or_res.kind != EvalOutcomeKind.error_poisoned:
            if case .origin_val(oid) = or_res.value:
                return _origin_mutability_to_tribool(
                    dm.arenas.origins.mutability_of(oid),
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    err_span,
                )
            elif case .type_val(tv) = or_res.value:
                return _origin_type_mutability[H](
                    tv, dm, diag, ctx, cf_ctx, err_span
                )
            elif case .singleton_val(tv) = or_res.value:
                return _origin_type_mutability[H](
                    tv, dm, diag, ctx, cf_ctx, err_span
                )
    return TriBool.unknown


def _ast_fn_ref_ret_mutability[
    H: ComptimeEvalDispatch
](
    cand_fd: DeclId,
    fn_sub_vals: List[PValue],
    struct_sub_vals: List[PValue],
    struct_all_concrete: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    err_span: FileSpan,
) -> TriBool:
    var fd = _unwrap_import_decl(dm, diag, cand_fd, err_span)
    if (
        not dm.arenas.decls.is_valid_id(fd)
        or dm.arenas.decls.get_entry(fd).kind != DeclKind.fn_decl
    ):
        return TriBool.unknown
    var fentry = dm.arenas.decls.get_entry(fd).copy()
    if fentry.source_kind != DeclOriginSource.mojo_source:
        return TriBool.unknown
    if case .some(ri) = dm.decl_ast_ref.get(fd):
        var fid = ri[0]
        var sid = ri[1]
        if not dm.files.has_file(fid):
            return TriBool.unknown
        var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
        var snode_kind = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
        if case .def_decl(dd_idx) = snode_kind:
            var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
            if not dd.sig.return_type.is_valid():
                return TriBool.unknown
            var rt_u = dm.files.asts[Int(ast_idx)].unwrap_parens(
                dd.sig.return_type
            )
            if not rt_u.is_valid():
                return TriBool.unknown
            if case .binary_op(bop, ref_orig_e, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(rt_u).kind
            ):
                if bop != AstBinaryOp.type_pat:
                    return TriBool.unknown
                return _ast_ref_origin_expr_mutability[H](
                    ref_orig_e,
                    fid,
                    ast_idx,
                    fd,
                    fentry,
                    dd,
                    fn_sub_vals,
                    struct_sub_vals,
                    struct_all_concrete,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    err_span,
                )
    return TriBool.unknown


def _ast_ptr_or_span_type_expr_mutability[
    H: ComptimeEvalDispatch
](
    rt_expr: ExprId,
    fid: FileId,
    ast_idx: UInt32,
    fd: DeclId,
    fentry: DeclEntry,
    dd: AstDefDecl,
    fn_sub_vals: List[PValue],
    struct_sub_vals: List[PValue],
    struct_all_concrete: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    err_span: FileSpan,
    depth: Int = 0,
) -> Optional[TriBool]:
    if depth > 8 or not rt_expr.is_valid():
        return None
    var rt_u = dm.files.asts[Int(ast_idx)].unwrap_parens(rt_expr)
    if not rt_u.is_valid():
        return None
    var fn_scope = dm.arenas.decls.get_signature(fd).members_scope if (
        dm.arenas.decls.has_signature(fd)
        and dm.arenas.decls.get_signature(fd).members_scope.is_valid()
    ) else fentry.scope
    var rt_kind = dm.files.asts[Int(ast_idx)].get_expr(rt_u).kind
    if case .decl_ref(asym, _) = rt_kind:
        var asym_u: UInt32 = asym
        var hits: List[DeclId]
        try:
            hits = _lookup_with_wildcards_cf(
                dm, diag, cf_ctx, fn_scope, asym_u, err_span
            )
        except:
            hits = _lookup_lexical_cf(dm, cf_ctx, fn_scope, asym_u)
        if len(hits) > 0:
            var ad = _unwrap_import_decl(dm, diag, hits[0], err_span)
            if (
                dm.arenas.decls.is_valid_id(ad)
                and dm.arenas.decls.get_entry(ad).kind == DeclKind.alias_decl
                and dm.arenas.decls.get_entry(ad).source_kind
                == DeclOriginSource.mojo_source
            ):
                if case .some(ari) = dm.decl_ast_ref.get(ad):
                    var afid = ari[0]
                    var asid = ari[1]
                    if dm.files.has_file(afid):
                        var aast = dm.files.entries[Int(afid.raw)].ast_idx
                        if case .comptime_decl(cd_idx) = (
                            dm.files.asts[Int(aast)].get_stmt(asid).kind
                        ):
                            var cd = dm.files.asts[Int(aast)].get_comptime_decl(
                                cd_idx
                            )
                            if (
                                len(
                                    dm.files.asts[Int(aast)].view_params(
                                        cd.params
                                    )
                                )
                                == 0
                                and cd.init_expr.is_valid()
                            ):
                                return _ast_ptr_or_span_type_expr_mutability[H](
                                    cd.init_expr,
                                    afid,
                                    aast,
                                    fd,
                                    fentry,
                                    dd,
                                    fn_sub_vals,
                                    struct_sub_vals,
                                    struct_all_concrete,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    err_span,
                                    depth + 1,
                                )
        return None
    if case .subscript(rt_base, rt_sargs_span) = rt_kind:
        var rbu = dm.files.asts[Int(ast_idx)].unwrap_parens(rt_base)
        if not rbu.is_valid():
            return None
        var base_decl = DeclId.INVALID
        var base_kind = StdSymbolKind.none
        match dm.files.asts[Int(ast_idx)].get_expr(rbu).kind:
            case .decl_ref(bsym, _):
                var bsym_u: UInt32 = bsym
                base_kind = _resolve_sym_std_kind_ms(
                    bsym_u, fn_scope, dm, diag, cf_ctx, err_span
                )
            case .attr_ref(attr_b, msym, _):
                var attr_b_c = attr_b
                var msym_c: UInt32 = msym
                if case .some(parent_d) = _resolve_attr_base_decl_for_immut[H](
                    fid,
                    ast_idx,
                    attr_b_c,
                    fn_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    err_span,
                ):
                    if dm.arenas.decls.has_signature(parent_d):
                        var pms = dm.arenas.decls.get_signature(
                            parent_d
                        ).members_scope
                        if pms.is_valid():
                            var mhits = dm.arenas.scopes.lookup_local(
                                pms, msym_c
                            )
                            if len(mhits) > 0:
                                base_decl = _unwrap_import_decl(
                                    dm, diag, mhits[0], err_span
                                )
                if dm.arenas.decls.is_valid_id(base_decl):
                    base_kind = (
                        dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                            base_decl, dm.arenas.decls, dm.arenas.interner
                        )
                    )
                elif not dm.arenas.std_symbols.mounted:
                    base_kind = StdSymbols.classify_sym(
                        msym_c, dm.arenas.interner
                    )[0]
            case _:
                pass
        if (
            base_kind == StdSymbolKind.imm_span
            or base_kind == StdSymbolKind.imm_pointer
        ):
            return TriBool.no
        if (
            base_kind == StdSymbolKind.mut_span
            or base_kind == StdSymbolKind.mut_pointer
        ):
            return TriBool.yes
        if (
            base_kind == StdSymbolKind.span
            or base_kind == StdSymbolKind.pointer
        ):
            var aview = dm.files.asts[Int(ast_idx)].view_call_args(
                rt_sargs_span
            )
            var pos_args = List[ExprId](capacity=len(aview))
            var mut_expr = ExprId.INVALID
            var origin_expr = ExprId.INVALID
            for ai in range(len(aview)):
                var kw = aview[ai].keyword_sym
                if kw == 0:
                    pos_args.append(aview[ai].value)
                elif kw == StringInterner.SYM_MUT:
                    mut_expr = aview[ai].value
                elif kw == StringInterner.SYM_ORIGIN:
                    origin_expr = aview[ai].value
            if mut_expr.is_valid():
                var mu = dm.files.asts[Int(ast_idx)].unwrap_parens(mut_expr)
                if mu.is_valid():
                    if case .bool_lit(mb) = (
                        dm.files.asts[Int(ast_idx)].get_expr(mu).kind
                    ):
                        return TriBool.yes if mb else TriBool.no
                var mm = _ast_ref_origin_expr_mutability[H](
                    mut_expr,
                    fid,
                    ast_idx,
                    fd,
                    fentry,
                    dd,
                    fn_sub_vals,
                    struct_sub_vals,
                    struct_all_concrete,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    err_span,
                    depth + 1,
                )
                if mm != TriBool.unknown:
                    return mm
                var ef = ctx.push_frame()
                var parent_d = _unwrap_import_decl(
                    dm, diag, fentry.parent_decl, err_span
                )
                if (
                    struct_all_concrete
                    and len(struct_sub_vals) > 0
                    and dm.arenas.decls.is_valid_id(parent_d)
                    and dm.arenas.decls.has_signature(parent_d)
                ):
                    var spdecls = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(parent_d).param_decls
                    )
                    for spi in range(min(len(spdecls), len(struct_sub_vals))):
                        ctx.bind_decl(spdecls[spi], struct_sub_vals[spi])
                        var ssym = dm.arenas.decls.get_entry(
                            spdecls[spi]
                        ).name_sym
                        if ssym != 0:
                            ctx.bind_local(ssym, struct_sub_vals[spi])
                if len(fn_sub_vals) > 0 and dm.arenas.decls.has_signature(fd):
                    var fpdecls = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(fd).param_decls
                    )
                    for fpi in range(min(len(fpdecls), len(fn_sub_vals))):
                        ctx.bind_decl(fpdecls[fpi], fn_sub_vals[fpi])
                        var fsym = dm.arenas.decls.get_entry(
                            fpdecls[fpi]
                        ).name_sym
                        if fsym != 0:
                            ctx.bind_local(fsym, fn_sub_vals[fpi])
                var mr_tok = ctx.begin_speculative_diags()
                var mr = H.eval_comptime_ast_expr(
                    fid,
                    ast_idx,
                    mut_expr,
                    fn_scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=True,
                )
                ctx.discard_speculative_diags(mr_tok, diag)
                ctx.end_speculative_diags(mr_tok, diag, commit=False)
                ctx.pop_frame(ef)
                if mr.kind != EvalOutcomeKind.error_poisoned:
                    if case .bool_val(mb) = mr.value:
                        return TriBool.yes if mb else TriBool.no
                    elif case .int_val(miv, mtid) = mr.value:
                        if mtid.is_valid() and Int(mtid.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .mlir_int_type(bw, _) = (
                                dm.arenas.types.get(mtid).kind
                            ):
                                if bw == 1:
                                    return (
                                        TriBool.yes if miv != 0 else TriBool.no
                                    )
            if origin_expr.is_valid():
                var om = _ast_ref_origin_expr_mutability[H](
                    origin_expr,
                    fid,
                    ast_idx,
                    fd,
                    fentry,
                    dd,
                    fn_sub_vals,
                    struct_sub_vals,
                    struct_all_concrete,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    err_span,
                    depth + 1,
                )
                if om != TriBool.unknown:
                    return om
            if len(pos_args) >= 2:
                var pos_origin_idx = 2 if len(pos_args) >= 3 else 1
                var om = _ast_ref_origin_expr_mutability[H](
                    pos_args[pos_origin_idx],
                    fid,
                    ast_idx,
                    fd,
                    fentry,
                    dd,
                    fn_sub_vals,
                    struct_sub_vals,
                    struct_all_concrete,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    err_span,
                    depth + 1,
                )
                if om != TriBool.unknown:
                    return om
    return None


def _ast_fn_ptr_or_span_ret_mutability_from_decl[
    H: ComptimeEvalDispatch
](
    cand_fd: DeclId,
    fn_sub_vals: List[PValue],
    struct_sub_vals: List[PValue],
    struct_all_concrete: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    err_span: FileSpan,
) -> Optional[TriBool]:
    var fd = _unwrap_import_decl(dm, diag, cand_fd, err_span)
    if (
        not dm.arenas.decls.is_valid_id(fd)
        or dm.arenas.decls.get_entry(fd).kind != DeclKind.fn_decl
    ):
        return None
    var fentry = dm.arenas.decls.get_entry(fd).copy()
    if fentry.source_kind != DeclOriginSource.mojo_source:
        return None
    if case .some(ri) = dm.decl_ast_ref.get(fd):
        var fid = ri[0]
        var sid = ri[1]
        if not dm.files.has_file(fid):
            return None
        var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
        if case .def_decl(dd_idx) = (
            dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
        ):
            var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
            if not dd.sig.return_type.is_valid():
                return None
            return _ast_ptr_or_span_type_expr_mutability[H](
                dd.sig.return_type,
                fid,
                ast_idx,
                fd,
                fentry,
                dd,
                fn_sub_vals,
                struct_sub_vals,
                struct_all_concrete,
                dm,
                diag,
                ctx,
                cf_ctx,
                err_span,
            )
    return None


def _ast_fn_ptr_or_span_ret_mutability[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    call_expr: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    err_span: FileSpan,
) -> Optional[TriBool]:
    var cnode = dm.files.asts[Int(ast_idx)].get_expr(call_expr)
    if case .call(callee, args_span) = cnode.kind:
        var n_cargs = len(dm.files.asts[Int(ast_idx)].view_call_args(args_span))
        var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
        if not cu.is_valid():
            return None
        var target = cu
        var sub_vals = List[PValue]()
        var sub_kws = List[UInt32]()
        if case .subscript(sb, sspan) = (
            dm.files.asts[Int(ast_idx)].get_expr(cu).kind
        ):
            target = dm.files.asts[Int(ast_idx)].unwrap_parens(sb)
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sspan)
            var sexprs = List[ExprId](capacity=len(sview))
            for si in range(len(sview)):
                sub_kws.append(sview[si].keyword_sym)
                sexprs.append(sview[si].value)
            for si in range(len(sexprs)):
                var sr_tok1 = ctx.begin_speculative_diags()
                var sr = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    sexprs[si],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=True,
                )
                ctx.discard_speculative_diags(sr_tok1, diag)
                ctx.end_speculative_diags(sr_tok1, diag, commit=False)
                sub_vals.append(sr.value)
        if not target.is_valid():
            return None
        var tk = dm.files.asts[Int(ast_idx)].get_expr(target).kind
        if case .decl_ref(fsym, _) = tk:
            var fhits: List[DeclId]
            try:
                fhits = _lookup_with_wildcards_cf(
                    dm, diag, cf_ctx, scope, fsym, err_span
                )
            except:
                fhits = _lookup_lexical_cf(dm, cf_ctx, scope, fsym)
            if case .some(cand_fd) = _select_fn_candidate(
                fhits, len(sub_vals), sub_kws, n_cargs, dm, diag, err_span
            ):
                return _ast_fn_ptr_or_span_ret_mutability_from_decl[H](
                    cand_fd,
                    sub_vals,
                    List[PValue](),
                    True,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    err_span,
                )
        elif case .attr_ref(rec_e, msym, _) = tk:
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
                err_span,
            )
            if resolved.matched and not resolved.err_diag:
                if case .some(cand_fd) = _select_fn_candidate(
                    resolved.fn_hits,
                    len(sub_vals),
                    sub_kws,
                    n_cargs,
                    dm,
                    diag,
                    err_span,
                    receiver_is_instance=resolved.receiver_is_instance,
                ):
                    return _ast_fn_ptr_or_span_ret_mutability_from_decl[H](
                        cand_fd,
                        sub_vals,
                        resolved.struct_sub_vals,
                        resolved.struct_all_concrete,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        err_span,
                    )
    return None


def _is_raw_ret_type_rvalue_or_imm_ref(
    raw_ret: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    err_span: FileSpan,
) -> Bool:
    if not raw_ret.is_valid():
        return False
    var ct = dm.arenas.types.resolve_canonical(raw_ret)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .ref_type(_, oid, _):
            var om = dm.arenas.origins.mutability_of(oid)
            var tb = _origin_mutability_to_tribool(
                om, dm, diag, ctx, cf_ctx, err_span
            )
            return tb == TriBool.no
        case .type_type() | .meta_type(_):
            return False
        case .none_type() | .never_type():
            return False
        case _:
            return True


def _is_call_rvalue_or_imm_ref[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    call_expr: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    err_span: FileSpan,
) -> Bool:
    var cnode = dm.files.asts[Int(ast_idx)].get_expr(call_expr)
    if case .call(callee, args_span) = cnode.kind:
        var n_cargs = len(dm.files.asts[Int(ast_idx)].view_call_args(args_span))
        var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
        if not cu.is_valid():
            return False
        var target = cu
        var sub_vals = List[PValue]()
        var sub_kws = List[UInt32]()
        if case .subscript(sb, sspan) = (
            dm.files.asts[Int(ast_idx)].get_expr(cu).kind
        ):
            target = dm.files.asts[Int(ast_idx)].unwrap_parens(sb)
            var sview = dm.files.asts[Int(ast_idx)].view_call_args(sspan)
            var sexprs = List[ExprId](capacity=len(sview))
            for si in range(len(sview)):
                sub_kws.append(sview[si].keyword_sym)
                sexprs.append(sview[si].value)
            for si in range(len(sexprs)):
                var sr_tok1 = ctx.begin_speculative_diags()
                var sr = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    sexprs[si],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=True,
                )
                ctx.discard_speculative_diags(sr_tok1, diag)
                ctx.end_speculative_diags(sr_tok1, diag, commit=False)
                sub_vals.append(sr.value)
        if not target.is_valid():
            return False
        var tk = dm.files.asts[Int(ast_idx)].get_expr(target).kind
        if case .decl_ref(fsym, _) = tk:
            var fhits = _lookup_lexical_cf(dm, cf_ctx, scope, fsym)
            if case .some(cand_fd) = _select_fn_candidate(
                fhits, len(sub_vals), sub_kws, n_cargs, dm, diag, err_span
            ):
                var raw_ret = _extract_raw_fn_ret_type(
                    cand_fd,
                    sub_vals,
                    List[PValue](),
                    True,
                    dm,
                    diag,
                    ctx,
                    err_span,
                )
                if raw_ret == dm.arenas.types.none_type():
                    var ref_tb = _ast_fn_ref_ret_mutability[H](
                        cand_fd,
                        sub_vals,
                        List[PValue](),
                        True,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        err_span,
                    )
                    if ref_tb == TriBool.no:
                        return True
                    if ref_tb != TriBool.unknown:
                        return False
                return _is_raw_ret_type_rvalue_or_imm_ref(
                    raw_ret, dm, diag, ctx, cf_ctx, err_span
                )
            for fhi in range(len(fhits)):
                var fd = _unwrap_import_decl(dm, diag, fhits[fhi], err_span)
                if dm.arenas.decls.is_valid_id(fd):
                    var dk = dm.arenas.decls.get_entry(fd).kind
                    if (
                        dk == DeclKind.struct_decl
                        or dk == DeclKind.enum_decl
                        or dk == DeclKind.union_decl
                    ):
                        return True
                    if dk == DeclKind.alias_decl:
                        var ar_tok = ctx.begin_speculative_diags()
                        var ar = H.eval_comptime_ast_expr(
                            file_id,
                            ast_idx,
                            target,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            require_comptime=False,
                            is_unevaluated=True,
                        )
                        ctx.discard_speculative_diags(ar_tok, diag)
                        ctx.end_speculative_diags(ar_tok, diag, commit=False)
                        if ar.kind != EvalOutcomeKind.error_poisoned:
                            var atid = TypeId.INVALID
                            if case .type_val(t0) = ar.value:
                                atid = t0
                            elif case .singleton_val(t0) = ar.value:
                                atid = t0
                            if atid.is_valid():
                                var act = dm.arenas.types.resolve_canonical(
                                    atid
                                )
                                if act.is_valid() and Int(act.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .struct_type(_, _) = (
                                        dm.arenas.types.get(act).kind
                                    ):
                                        return True
            if case .some(lv) = ctx.lookup_local(fsym):
                var ltid = TypeId.INVALID
                if case .type_val(t0) = lv:
                    ltid = t0
                elif case .singleton_val(t0) = lv:
                    ltid = t0
                if ltid.is_valid():
                    var lct = dm.arenas.types.resolve_canonical(ltid)
                    if lct.is_valid() and Int(lct.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(_, _) = (
                            dm.arenas.types.get(lct).kind
                        ):
                            return True
        elif case .attr_ref(rec_e, msym, _) = tk:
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
                err_span,
            )
            if resolved.matched and not resolved.err_diag:
                if case .some(cand_fd) = _select_fn_candidate(
                    resolved.fn_hits,
                    len(sub_vals),
                    sub_kws,
                    n_cargs,
                    dm,
                    diag,
                    err_span,
                    receiver_is_instance=resolved.receiver_is_instance,
                ):
                    var raw_ret = _extract_raw_fn_ret_type(
                        cand_fd,
                        sub_vals,
                        resolved.struct_sub_vals,
                        resolved.struct_all_concrete,
                        dm,
                        diag,
                        ctx,
                        err_span,
                    )
                    if raw_ret == dm.arenas.types.none_type():
                        var ref_tb = _ast_fn_ref_ret_mutability[H](
                            cand_fd,
                            sub_vals,
                            resolved.struct_sub_vals,
                            resolved.struct_all_concrete,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            err_span,
                        )
                        if ref_tb == TriBool.no:
                            return True
                        if ref_tb != TriBool.unknown:
                            return False
                    return _is_raw_ret_type_rvalue_or_imm_ref(
                        raw_ret, dm, diag, ctx, cf_ctx, err_span
                    )
            var tr_tok = ctx.begin_speculative_diags()
            var tr = H.eval_comptime_ast_expr(
                file_id,
                ast_idx,
                target,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=True,
            )
            ctx.discard_speculative_diags(tr_tok, diag)
            ctx.end_speculative_diags(tr_tok, diag, commit=False)
            if tr.kind != EvalOutcomeKind.error_poisoned:
                var ttid = TypeId.INVALID
                if case .type_val(t0) = tr.value:
                    ttid = t0
                elif case .singleton_val(t0) = tr.value:
                    ttid = t0
                if ttid.is_valid():
                    var tct = dm.arenas.types.resolve_canonical(ttid)
                    if tct.is_valid() and Int(tct.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(_, _) = (
                            dm.arenas.types.get(tct).kind
                        ):
                            return True
    return False


def _check_assign_lhs_immutability[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    lhs_expr: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    err_span: FileSpan,
    depth: Int = 0,
    in_attr_base: Bool = False,
    allow_imm_call: Bool = True,
) -> Optional[DiagId]:
    if depth > 32 or not lhs_expr.is_valid():
        return None
    var lu = dm.files.asts[Int(ast_idx)].unwrap_parens(lhs_expr)
    if not lu.is_valid():
        return None
    match dm.files.asts[Int(ast_idx)].get_expr(lu).kind:
        case .decl_ref(lsym, _):
            var lsym_u: UInt32 = lsym
            if lsym_u != 0 and lsym_u != StringInterner.SYM_WILDCARD:
                var is_imm_binding = lsym_u in cf_ctx.exec.immutable_bindings
                if (
                    not is_imm_binding
                    and not ctx.lookup_local(lsym_u)
                    and lsym_u not in cf_ctx.exec.runtime_arg_syms
                    and _decl_is_alias_cf(
                        dm, diag, cf_ctx, scope, lsym_u, err_span
                    )
                ):
                    is_imm_binding = True
                if is_imm_binding:
                    return ctx._emit_diag(
                        diag,
                        "cannot-mutate-immutable",
                        err_span,
                        "expression must be mutable in assignment",
                    )
        case .attr_ref(base_e, attr_sym, _):
            var base_c = base_e
            var attr_u: UInt32 = attr_sym
            var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_c)
            var is_self_type = False
            if bu.is_valid():
                var bk = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
                if case .self_type_lit() = bk:
                    is_self_type = True
                elif case .decl_ref(bsym, _) = bk:
                    if bsym == StringInterner.SYM_SELF_TYPE:
                        is_self_type = True
            if is_self_type:
                var self_imm = attr_u in cf_ctx.exec.immutable_bindings
                if not self_imm:
                    var shits = dm.arenas.scopes.lookup_lexical(
                        scope, StringInterner.SYM_SELF_TYPE
                    )
                    if len(shits) > 0:
                        var sd = _unwrap_import_decl(
                            dm, diag, shits[0], err_span
                        )
                        if dm.arenas.decls.is_valid_id(
                            sd
                        ) and dm.arenas.decls.has_signature(sd):
                            var ssig = dm.arenas.decls.get_signature(sd).copy()
                            var pdecls = dm.arenas.decls.decl_ids_view(
                                ssig.param_decls
                            )
                            for pi in range(len(pdecls)):
                                if (
                                    dm.arenas.decls.get_entry(
                                        pdecls[pi]
                                    ).name_sym
                                    == attr_u
                                ):
                                    self_imm = True
                                    break
                            if not self_imm and ssig.members_scope.is_valid():
                                var mhits = dm.arenas.scopes.lookup_local(
                                    ssig.members_scope, attr_u
                                )
                                for mi in range(len(mhits)):
                                    var md = _unwrap_import_decl(
                                        dm, diag, mhits[mi], err_span
                                    )
                                    if dm.arenas.decls.is_valid_id(md):
                                        var mk = dm.arenas.decls.get_entry(
                                            md
                                        ).kind
                                        if (
                                            mk == DeclKind.alias_decl
                                            or mk == DeclKind.param_decl
                                        ):
                                            self_imm = True
                                            break
                if self_imm:
                    return ctx._emit_diag(
                        diag,
                        "cannot-mutate-immutable",
                        err_span,
                        "expression must be mutable in assignment",
                    )
                return None
            if case .some(sd) = _resolve_attr_base_decl_for_immut[H](
                file_id, ast_idx, base_c, scope, dm, diag, ctx, cf_ctx, err_span
            ):
                if not dm.arenas.decls.has_signature(
                    sd
                ) and not dm.active_decls.contains(sd):
                    try:
                        _ = dm.resolve_decl_signature(diag, sd, err_span)
                    except:
                        pass
                if not dm.arenas.decls.has_body(
                    sd
                ) and not dm.active_decls.contains(sd):
                    try:
                        _ = dm.materialize_decl_body(diag, sd, err_span)
                    except:
                        pass
                if dm.arenas.decls.has_signature(sd):
                    var ssig = dm.arenas.decls.get_signature(sd).copy()
                    var member_imm = False
                    var pdecls = dm.arenas.decls.decl_ids_view(ssig.param_decls)
                    for pi in range(len(pdecls)):
                        if (
                            dm.arenas.decls.get_entry(pdecls[pi]).name_sym
                            == attr_u
                        ):
                            member_imm = True
                            break
                    if not member_imm and ssig.members_scope.is_valid():
                        var mhits = dm.arenas.scopes.lookup_local(
                            ssig.members_scope, attr_u
                        )
                        for mi in range(len(mhits)):
                            var md = _unwrap_import_decl(
                                dm, diag, mhits[mi], err_span
                            )
                            if dm.arenas.decls.is_valid_id(md):
                                var mk = dm.arenas.decls.get_entry(md).kind
                                if (
                                    mk == DeclKind.alias_decl
                                    or mk == DeclKind.param_decl
                                ):
                                    member_imm = True
                                    break
                    if member_imm:
                        return ctx._emit_diag(
                            diag,
                            "cannot-mutate-immutable",
                            err_span,
                            "expression must be mutable in assignment",
                        )
            return _check_assign_lhs_immutability[H](
                file_id,
                ast_idx,
                base_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                err_span,
                depth + 1,
                in_attr_base=True,
                allow_imm_call=True,
            )
        case .subscript(base_e, sargs_span):
            var base_c = base_e
            _ = sargs_span
            var ps_mut_opt = _ptr_or_span_subscript_mutability[H](
                file_id, ast_idx, base_c, scope, dm, diag, ctx, cf_ctx, err_span
            )
            if case .some(ps_mut) = ps_mut_opt:
                if ps_mut == TriBool.yes:
                    return None
                if ps_mut == TriBool.no:
                    return ctx._emit_diag(
                        diag,
                        "cannot-mutate-immutable",
                        err_span,
                        "expression must be mutable in assignment",
                    )
            return _check_assign_lhs_immutability[H](
                file_id,
                ast_idx,
                base_c,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                err_span,
                depth + 1,
                in_attr_base=False,
                allow_imm_call=(not Bool(ps_mut_opt)),
            )
        case .if_else(then_e, _, else_e):
            if in_attr_base or allow_imm_call:
                var then_c = then_e
                var else_c = else_e
                if case .some(err) = _check_assign_lhs_immutability[H](
                    file_id,
                    ast_idx,
                    then_c,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    err_span,
                    depth + 1,
                    in_attr_base=True,
                    allow_imm_call=True,
                ):
                    return err
                return _check_assign_lhs_immutability[H](
                    file_id,
                    ast_idx,
                    else_c,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    err_span,
                    depth + 1,
                    in_attr_base=True,
                    allow_imm_call=True,
                )
        case .call(_, _):
            if (in_attr_base or allow_imm_call) and _is_call_rvalue_or_imm_ref[
                H
            ](file_id, ast_idx, lu, scope, dm, diag, ctx, cf_ctx, err_span):
                return ctx._emit_diag(
                    diag,
                    "cannot-mutate-immutable",
                    err_span,
                    "expression must be mutable in assignment",
                )
        case .tuple_lit(espan) | .list_lit(espan):
            if in_attr_base:
                return ctx._emit_diag(
                    diag,
                    "cannot-mutate-immutable",
                    err_span,
                    "expression must be mutable in assignment",
                )
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var subs = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                subs.append(ev[i])
            for i in range(len(subs)):
                if case .some(err) = _check_assign_lhs_immutability[H](
                    file_id,
                    ast_idx,
                    subs[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    err_span,
                    depth + 1,
                    in_attr_base=False,
                    allow_imm_call=True,
                ):
                    return err
        case (
            .int_lit(_, _, _)
            | .float_lit(_)
            | .bool_lit(_)
            | .none_lit()
            | .string_lit(_, _)
            | .tstring_lit(_, _)
            | .dict_lit(_)
            | .set_init_lit(_)
            | .list_comp(_, _)
            | .set_comp(_, _)
            | .dict_comp(_, _, _)
            | .binary_op(_, _, _)
            | .unary_op(_, _)
            | .lambda_expr(_, _)
            | .slice_lit(_, _, _)
        ):
            if in_attr_base:
                return ctx._emit_diag(
                    diag,
                    "cannot-mutate-immutable",
                    err_span,
                    "expression must be mutable in assignment",
                )

        case _:
            pass
    return None


def _check_lhs_base_materialization[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    lhs_expr: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[DiagId]:
    if not lhs_expr.is_valid():
        return None
    var lu = dm.files.asts[Int(ast_idx)].unwrap_parens(lhs_expr)
    if not lu.is_valid():
        return None
    match dm.files.asts[Int(ast_idx)].get_expr(lu).kind:
        case .subscript(lsb, lss):
            var lsb_c = lsb
            var lss_c = lss
            if case .some(berr) = _check_lhs_base_materialization[H](
                file_id, ast_idx, lsb_c, scope, dm, diag, ctx, cf_ctx, span
            ):
                return berr
            if not _is_param_subscript_base[H](
                file_id, ast_idx, lsb_c, scope, dm, diag, ctx, cf_ctx, span
            ):
                var lhs_sv = dm.files.asts[Int(ast_idx)].view_call_args(lss_c)
                var lhs_sargs = List[ExprId](capacity=len(lhs_sv))
                for lsi in range(len(lhs_sv)):
                    lhs_sargs.append(lhs_sv[lsi].value)
                for lsi in range(len(lhs_sargs)):
                    if case .some(lerr) = (
                        _check_runtime_comptime_materialization[H](
                            file_id,
                            ast_idx,
                            lhs_sargs[lsi],
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            span,
                        )
                    ):
                        return lerr
        case .attr_ref(rec_e, _, _):
            return _check_lhs_base_materialization[H](
                file_id, ast_idx, rec_e, scope, dm, diag, ctx, cf_ctx, span
            )
        case .unary_op(_, inner):
            return _check_lhs_base_materialization[H](
                file_id, ast_idx, inner, scope, dm, diag, ctx, cf_ctx, span
            )
        case .tuple_lit(espan) | .list_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var elist = List[ExprId](capacity=len(ev))
            for ei in range(len(ev)):
                elist.append(ev[ei])
            for ei in range(len(elist)):
                if case .some(eerr) = _check_lhs_base_materialization[H](
                    file_id,
                    ast_idx,
                    elist[ei],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                ):
                    return eerr
        case .call(_, _):
            return _check_runtime_comptime_materialization[H](
                file_id, ast_idx, lu, scope, dm, diag, ctx, cf_ctx, span
            )

        case _:
            pass
    return None


def _check_union_enum_payload_runtime_args[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    cu: ExprId,
    rec_e: ExprId,
    sargs_span: SliceSpan,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    interpret_runtime: Bool,
) -> Tuple[Bool, Optional[DiagId]]:
    """Checks runtime args to synthetic `union._unsafe_get_enum_payload[...]`
    (for `comptime for` bodies skipped by Phase 3), gated strictly on
    `DeclKind.union_decl` and deduplicated via `phase3_poisoned_exprs`."""
    if interpret_runtime:
        return (False, None)
    var p3_sub_key = (UInt64(file_id.raw) << 32) | UInt64(cu.raw)
    if (
        cf_ctx.phase3.phase3_completed
        and not cf_ctx.exec.in_comptime_expr
        and p3_sub_key in cf_ctx.phase3.phase3_poisoned_exprs
    ):
        return (True, None)
    var utid_opt = _resolve_expr_type_for_mat[H](
        file_id,
        ast_idx,
        rec_e,
        scope,
        dm,
        diag,
        ctx,
        cf_ctx,
        span,
        allow_type_expr=False,
    )
    if not utid_opt:
        return (False, None)
    var uct = _unwrap_ref_and_canon(utid_opt.value(), dm)
    if not uct.is_valid() or Int(uct.raw) >= Int(dm.arenas.types.count()):
        return (False, None)
    var usd_raw = DeclId.INVALID
    if case .struct_type(sd_r, _) = dm.arenas.types.get(uct).kind:
        usd_raw = sd_r
    var usd = _unwrap_import_decl(dm, diag, usd_raw, span)
    if (
        not dm.arenas.decls.is_valid_id(usd)
        or dm.arenas.decls.get_entry(usd).kind != DeclKind.union_decl
    ):
        return (False, None)
    var ep_sv = dm.files.asts[Int(ast_idx)].view_call_args(sargs_span)
    var ep_args = List[ExprId](capacity=len(ep_sv))
    for si in range(len(ep_sv)):
        ep_args.append(ep_sv[si].value)
    for si in range(len(ep_args)):
        var rchk = _is_runtime_var_expr[H](
            file_id, ast_idx, ep_args[si], scope, dm, diag, ctx, cf_ctx, span
        )
        if rchk[0]:
            var did = ctx._emit_diag(
                diag,
                "non-comptime-value-in-comptime",
                span,
                "cannot use a dynamic value '"
                + rchk[1]
                + "' in parameter list",
            )
            return (True, did)
    return (True, None)


def _scan_expr_for_comptime_and_mut[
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
    loop_iter_idx: Optional[UInt64],
    interpret_runtime: Bool = False,
) -> Optional[DiagId]:
    if not expr_id.is_valid():
        return None
    var cur = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not cur.is_valid():
        return None
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    match node.kind:
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.comptime_expr:
                var prev = cf_ctx.exec.in_comptime_expr
                cf_ctx.exec.in_comptime_expr = True
                var r = H.eval_comptime_ast_expr(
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
                cf_ctx.exec.in_comptime_expr = prev
                if r.kind == EvalOutcomeKind.error_poisoned:
                    return _eval_diag_id(r)
                return None
            return _scan_expr_for_comptime_and_mut[H](
                file_id,
                ast_idx,
                inner,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                loop_iter_idx,
                interpret_runtime,
            )

        case .binary_op(bop, lhs, rhs):
            var p3_cur_key = (UInt64(file_id.raw) << 32) | UInt64(cur.raw)
            var p3_rhs_key = (UInt64(file_id.raw) << 32) | UInt64(rhs.raw)
            var p3_assign_done = (
                cf_ctx.phase3.phase3_completed
                and not cf_ctx.exec.in_comptime_expr
                and not interpret_runtime
                and (
                    p3_cur_key in cf_ctx.phase3.phase3_handled_assign_exprs
                    or p3_cur_key in cf_ctx.phase3.phase3_poisoned_exprs
                )
            )
            if _is_assign_or_aug_op(bop) and not p3_assign_done:
                if case .some(imm_err) = _check_assign_lhs_immutability[H](
                    file_id,
                    ast_idx,
                    lhs,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    node.span,
                ):
                    return imm_err
            if (
                cf_ctx.phase3.phase3_completed
                and not cf_ctx.exec.in_comptime_expr
                and not interpret_runtime
                and p3_cur_key in cf_ctx.phase3.phase3_poisoned_exprs
            ):
                return None
            if not _is_assign_or_aug_op(bop):
                var mut_chain = List[ExprId]()
                var cur_l = lhs
                mut_chain.append(rhs)
                while cur_l.is_valid():
                    var lu_c = dm.files.asts[Int(ast_idx)].unwrap_parens(cur_l)
                    if not lu_c.is_valid():
                        break
                    if (
                        cf_ctx.phase3.phase3_completed
                        and not cf_ctx.exec.in_comptime_expr
                        and not interpret_runtime
                        and ((UInt64(file_id.raw) << 32) | UInt64(lu_c.raw))
                        in cf_ctx.phase3.phase3_poisoned_exprs
                    ):
                        cur_l = ExprId.INVALID
                        break
                    if case .binary_op(nbop, nlhs, nrhs) = (
                        dm.files.asts[Int(ast_idx)].get_expr(lu_c).kind
                    ):
                        if not _is_assign_or_aug_op(nbop):
                            mut_chain.append(nrhs)
                            cur_l = nlhs
                            continue
                    break
                if cur_l.is_valid():
                    var d0 = _scan_expr_for_comptime_and_mut[H](
                        file_id,
                        ast_idx,
                        cur_l,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        loop_iter_idx,
                        interpret_runtime,
                    )
                    if d0:
                        return d0
                for ci_m in range(len(mut_chain) - 1, -1, -1):
                    var dr = _scan_expr_for_comptime_and_mut[H](
                        file_id,
                        ast_idx,
                        mut_chain[ci_m],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        loop_iter_idx,
                        interpret_runtime,
                    )
                    if dr:
                        return dr
                return None
            var d1 = _scan_expr_for_comptime_and_mut[H](
                file_id,
                ast_idx,
                lhs,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                loop_iter_idx,
                interpret_runtime,
            )
            if d1:
                return d1
            if (
                _is_assign_or_aug_op(bop)
                and not interpret_runtime
                and not (
                    cf_ctx.phase3.phase3_completed
                    and not cf_ctx.exec.in_comptime_expr
                    and p3_rhs_key in cf_ctx.phase3.phase3_poisoned_exprs
                )
            ):
                var lu_mat = dm.files.asts[Int(ast_idx)].unwrap_parens(lhs)
                var is_discard_lhs = False
                if lu_mat.is_valid():
                    match dm.files.asts[Int(ast_idx)].get_expr(lu_mat).kind:
                        case .discard_lit():
                            is_discard_lhs = True
                        case .decl_ref(lsym_mat, _):
                            if lsym_mat == StringInterner.SYM_WILDCARD:
                                is_discard_lhs = True
                        case _:
                            if case .some(lhs_mat_err) = (
                                _check_lhs_base_materialization[H](
                                    file_id,
                                    ast_idx,
                                    lu_mat,
                                    scope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    node.span,
                                )
                            ):
                                return lhs_mat_err
                if not is_discard_lhs or _should_check_stmt_or_discard_mat(
                    dm.files.asts[Int(ast_idx)], rhs
                ):
                    var mat_err = _check_runtime_comptime_materialization[H](
                        file_id,
                        ast_idx,
                        rhs,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        node.span,
                    )
                    if mat_err:
                        return mat_err
            return _scan_expr_for_comptime_and_mut[H](
                file_id,
                ast_idx,
                rhs,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                loop_iter_idx,
                interpret_runtime,
            )

        case .call(callee, args_span):
            var p3_call_key = (UInt64(file_id.raw) << 32) | UInt64(cur.raw)
            if (
                cf_ctx.phase3.phase3_completed
                and not cf_ctx.exec.in_comptime_expr
                and not interpret_runtime
                and p3_call_key in cf_ctx.phase3.phase3_poisoned_exprs
            ):
                return None
            var aview_pre = dm.files.asts[Int(ast_idx)].view_call_args(
                args_span
            )
            var call_arg_count = len(aview_pre)
            var call_arg_kws = List[UInt32](capacity=call_arg_count)
            for ai in range(call_arg_count):
                call_arg_kws.append(aview_pre[ai].keyword_sym)
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
            if cu.is_valid():
                var cnode = dm.files.asts[Int(ast_idx)].get_expr(cu)
                if case .subscript(sb, sargs_span) = cnode.kind:
                    var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sb)
                    if sbu.is_valid():
                        if case .decl_ref(fsym, _) = (
                            dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
                        ):
                            var fsym_id: UInt32 = fsym
                            if (
                                dm.arenas.interner.resolve_ref(fsym_id)
                                == "materialize"
                            ):
                                var er = H.eval_comptime_ast_expr(
                                    file_id,
                                    ast_idx,
                                    cur,
                                    scope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    require_comptime=True,
                                )
                                if er.kind == EvalOutcomeKind.error_poisoned:
                                    return _eval_diag_id(er)
                                return None
                            if (
                                dm.arenas.interner.resolve_ref(fsym_id)
                                == "__getitem_param__"
                            ):
                                return None
                            # Specialized parameterized function instantiation check (`check_width[0]()`, `pick[False]()`, `f[0]()`)
                            var fhits = _lookup_lexical_cf(
                                dm, cf_ctx, scope, fsym_id
                            )
                            var sview = dm.files.asts[
                                Int(ast_idx)
                            ].view_call_args(sargs_span)
                            var sargs = List[Tuple[UInt32, ExprId]](
                                capacity=len(sview)
                            )
                            var skws = List[UInt32](capacity=len(sview))
                            for si in range(len(sview)):
                                sargs.append(
                                    (sview[si].keyword_sym, sview[si].value)
                                )
                                skws.append(sview[si].keyword_sym)
                            if case .some(cand_fd) = _select_fn_candidate(
                                fhits,
                                len(sargs),
                                skws,
                                call_arg_count,
                                dm,
                                diag,
                                node.span,
                            ):
                                var serr = _check_fn_call_specialization[H](
                                    cand_fd,
                                    sargs,
                                    call_arg_count,
                                    node.span,
                                    file_id,
                                    ast_idx,
                                    scope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    call_arg_kws=call_arg_kws,
                                )
                                if serr:
                                    return serr
                        elif case .attr_ref(rec_e, msym, _) = (
                            dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
                        ):
                            var rec_e_c = rec_e
                            var msym_c = msym
                            var sargs_span_c = sargs_span
                            var r_mname = dm.arenas.interner.resolve_ref(msym_c)
                            var is_union_ep = False
                            if r_mname == "_unsafe_get_enum_payload":
                                var ep_chk = (
                                    _check_union_enum_payload_runtime_args[H](
                                        file_id,
                                        ast_idx,
                                        cu,
                                        rec_e_c,
                                        sargs_span_c,
                                        scope,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                        node.span,
                                        interpret_runtime,
                                    )
                                )
                                is_union_ep = ep_chk[0]
                                if ep_chk[1]:
                                    return ep_chk[1]
                            if (
                                not is_union_ep
                                and r_mname != "unsafe_origin_cast"
                            ):
                                var resolved = _resolve_attr_callee[H](
                                    file_id,
                                    ast_idx,
                                    rec_e_c,
                                    msym_c,
                                    scope,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    node.span,
                                )
                                if resolved.err_diag:
                                    return resolved.err_diag
                                if resolved.matched:
                                    var sview = dm.files.asts[
                                        Int(ast_idx)
                                    ].view_call_args(sargs_span)
                                    var sargs = List[Tuple[UInt32, ExprId]](
                                        capacity=len(sview)
                                    )
                                    var skws = List[UInt32](capacity=len(sview))
                                    for si in range(len(sview)):
                                        sargs.append(
                                            (
                                                sview[si].keyword_sym,
                                                sview[si].value,
                                            )
                                        )
                                        skws.append(sview[si].keyword_sym)
                                    if case .some(cand_fd) = (
                                        _select_fn_candidate(
                                            resolved.fn_hits,
                                            len(sargs),
                                            skws,
                                            call_arg_count,
                                            dm,
                                            diag,
                                            node.span,
                                            receiver_is_instance=resolved.receiver_is_instance,
                                        )
                                    ):
                                        var serr = _check_fn_call_specialization[
                                            H
                                        ](
                                            cand_fd,
                                            sargs,
                                            call_arg_count,
                                            node.span,
                                            file_id,
                                            ast_idx,
                                            scope,
                                            dm,
                                            diag,
                                            ctx,
                                            cf_ctx,
                                            call_arg_kws=call_arg_kws,
                                            enclosing_struct_decls=resolved.struct_pdecls,
                                            enclosing_struct_vals=resolved.struct_sub_vals,
                                            enclosing_struct_concrete=resolved.struct_all_concrete,
                                            enclosing_struct_key=resolved.struct_spec_key,
                                            receiver_is_instance=resolved.receiver_is_instance,
                                        )
                                        if serr:
                                            return serr
                elif case .attr_ref(rec_e, msym, _) = cnode.kind:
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
                        node.span,
                    )
                    if resolved.err_diag:
                        return resolved.err_diag
                    if resolved.matched:
                        if case .some(cand_fd) = _select_fn_candidate(
                            resolved.fn_hits,
                            0,
                            List[UInt32](),
                            call_arg_count,
                            dm,
                            diag,
                            node.span,
                            receiver_is_instance=resolved.receiver_is_instance,
                        ):
                            var empty_sargs = List[Tuple[UInt32, ExprId]]()
                            var derr = _check_fn_call_specialization[H](
                                cand_fd,
                                empty_sargs,
                                call_arg_count,
                                node.span,
                                file_id,
                                ast_idx,
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                call_arg_kws=call_arg_kws,
                                enclosing_struct_decls=resolved.struct_pdecls,
                                enclosing_struct_vals=resolved.struct_sub_vals,
                                enclosing_struct_concrete=resolved.struct_all_concrete,
                                enclosing_struct_key=resolved.struct_spec_key,
                                receiver_is_instance=resolved.receiver_is_instance,
                            )
                            if derr:
                                return derr
                    else:
                        var cerr = _check_type_ann_struct_where[H](
                            file_id,
                            ast_idx,
                            callee,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            node.span,
                        )
                        if cerr:
                            return cerr
                elif case .decl_ref(fsym, _) = cnode.kind:
                    var fsym_id: UInt32 = fsym
                    var fhits = _lookup_lexical_cf(dm, cf_ctx, scope, fsym_id)
                    if case .some(cand_fd) = _select_fn_candidate(
                        fhits,
                        0,
                        List[UInt32](),
                        call_arg_count,
                        dm,
                        diag,
                        node.span,
                    ):
                        var empty_sargs = List[Tuple[UInt32, ExprId]]()
                        var derr = _check_fn_call_specialization[H](
                            cand_fd,
                            empty_sargs,
                            call_arg_count,
                            node.span,
                            file_id,
                            ast_idx,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            call_arg_kws=call_arg_kws,
                        )
                        if derr:
                            return derr
                    else:
                        var checked_struct_ctor = False
                        for fhi in range(len(fhits)):
                            var sd = _unwrap_import_decl(
                                dm, diag, fhits[fhi], node.span
                            )
                            if dm.arenas.decls.is_valid_id(sd):
                                var sk = dm.arenas.decls.get_entry(sd).kind
                                if (
                                    sk == DeclKind.struct_decl
                                    or sk == DeclKind.enum_decl
                                    or sk == DeclKind.union_decl
                                ):
                                    var stid = dm.arenas.types.intern(
                                        TypeKind.struct_type(
                                            sd, SliceSpan.EMPTY
                                        )
                                    )
                                    if case .some(werr) = (
                                        _discharge_struct_where_constraints[H](
                                            sd,
                                            stid,
                                            dm,
                                            diag,
                                            ctx,
                                            cf_ctx,
                                            node.span,
                                        )
                                    ):
                                        return werr
                                    checked_struct_ctor = True
                                    break
                        if not checked_struct_ctor:
                            if case .some(lv) = ctx.lookup_local(fsym_id):
                                var ltid = TypeId.INVALID
                                if case .type_val(t0) = lv:
                                    ltid = t0
                                elif case .singleton_val(t0) = lv:
                                    ltid = t0
                                if ltid.is_valid():
                                    var lct = dm.arenas.types.resolve_canonical(
                                        ltid
                                    )
                                    if lct.is_valid() and Int(lct.raw) < Int(
                                        dm.arenas.types.count()
                                    ):
                                        if case .struct_type(sd_raw, _) = (
                                            dm.arenas.types.get(lct).kind
                                        ):
                                            if case .some(werr) = (
                                                _discharge_struct_where_constraints[
                                                    H
                                                ](
                                                    sd_raw,
                                                    lct,
                                                    dm,
                                                    diag,
                                                    ctx,
                                                    cf_ctx,
                                                    node.span,
                                                )
                                            ):
                                                return werr
            var d0 = _scan_expr_for_comptime_and_mut[H](
                file_id,
                ast_idx,
                callee,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                loop_iter_idx,
                interpret_runtime,
            )
            if d0:
                return d0
            var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
            var alist = List[ExprId](capacity=len(aview))
            for i in range(len(aview)):
                alist.append(aview[i].value)
            var skip_call_mat = interpret_runtime
            var rec_mat_expr = ExprId.INVALID
            if not skip_call_mat and cu.is_valid():
                var cnode_mat = dm.files.asts[Int(ast_idx)].get_expr(cu)
                var callee_target = cu
                if case .subscript(sb_m, _) = cnode_mat.kind:
                    callee_target = dm.files.asts[Int(ast_idx)].unwrap_parens(
                        sb_m
                    )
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
                                        node.span,
                                        in_type_of=True,
                                        check_leaf_mat=False,
                                    )
                                ):
                                    return tmat_err
                            skip_call_mat = True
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
                                if rsym_m == StringInterner.SYM_REFLECT:
                                    is_ct_ns = True
                                else:
                                    var rsk_m = _resolve_sym_std_kind_ms(
                                        rsym_m,
                                        scope,
                                        dm,
                                        diag,
                                        cf_ctx,
                                        node.span,
                                    )
                                    if (
                                        rsk_m
                                        == StdSymbolKind.compilation_target
                                        or rsk_m == StdSymbolKind.type_list
                                        or rsk_m == StdSymbolKind.parameter_list
                                        or rsk_m == StdSymbolKind.reflected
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
                                        if rsym_m == StringInterner.SYM_REFLECT:
                                            is_ct_ns = True
                                        elif (
                                            _resolve_sym_std_kind_ms(
                                                rsym_m,
                                                scope,
                                                dm,
                                                diag,
                                                cf_ctx,
                                                node.span,
                                            )
                                            == StdSymbolKind.reflected
                                        ):
                                            is_ct_ns = True
                        if is_ct_ns:
                            skip_call_mat = True
                        elif not _is_call_resolved_to_staticmethod[H](
                            file_id,
                            ast_idx,
                            cu,
                            call_arg_count,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            node.span,
                        ):
                            var is_alias_ctor_sc = False
                            if _is_comptime_alias_attr_or_sub[H](
                                file_id,
                                ast_idx,
                                callee_target,
                                scope,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                node.span,
                            ):
                                var atr_tok_sc = ctx.begin_speculative_diags()
                                var atr_sc = H.eval_comptime_ast_expr(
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
                                ctx.discard_speculative_diags(atr_tok_sc, diag)
                                ctx.end_speculative_diags(
                                    atr_tok_sc, diag, commit=False
                                )
                                if (
                                    atr_sc.kind
                                    != EvalOutcomeKind.error_poisoned
                                ):
                                    match atr_sc.value:
                                        case .type_val(_) | .singleton_val(
                                            _
                                        ) | .generator_val(_, _):
                                            is_alias_ctor_sc = True
                                        case _:
                                            pass
                            if not is_alias_ctor_sc:
                                rec_mat_expr = rec_e_m
            if not skip_call_mat:
                if rec_mat_expr.is_valid():
                    var rmat_err = _check_runtime_comptime_materialization[H](
                        file_id,
                        ast_idx,
                        rec_mat_expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        node.span,
                    )
                    if rmat_err:
                        return rmat_err
                for i in range(len(alist)):
                    var amat_err = _check_runtime_comptime_materialization[H](
                        file_id,
                        ast_idx,
                        alist[i],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        node.span,
                    )
                    if amat_err:
                        return amat_err
            for i in range(len(alist)):
                var da = _scan_expr_for_comptime_and_mut[H](
                    file_id,
                    ast_idx,
                    alist[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                    interpret_runtime,
                )
                if da:
                    return da

        case .attr_ref(base_e, _, _):
            return _scan_expr_for_comptime_and_mut[H](
                file_id,
                ast_idx,
                base_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                loop_iter_idx,
                interpret_runtime,
            )

        case .subscript(base, args_span):
            # Check VariadicPack runtime Int index (if base is explicitly typed VariadicPack/ref_pack)
            var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base)
            var aview = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
            var alist = List[ExprId](capacity=len(aview))
            var akws = List[UInt32](capacity=len(aview))
            for i in range(len(aview)):
                alist.append(aview[i].value)
                akws.append(aview[i].keyword_sym)
            if bu.is_valid() and len(alist) == 1:
                if case .decl_ref(bsym, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(bu).kind
                ):
                    var bt = TypeId.INVALID
                    if case .some(rt_tid) = cf_ctx.exec.runtime_arg_types.find(
                        bsym
                    ):
                        bt = dm.arenas.types.resolve_canonical(rt_tid)
                    else:
                        var hits = _lookup_lexical_cf(dm, cf_ctx, scope, bsym)
                        if len(hits) > 0:
                            var bd = hits[0]
                            if dm.arenas.decls.has_signature(bd):
                                bt = dm.arenas.types.resolve_canonical(
                                    dm.arenas.decls.get_signature(bd).type_id
                                )
                    if bt.is_valid() and Int(bt.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(inner_bt, _, _) = (
                            dm.arenas.types.get(bt).kind
                        ):
                            bt = dm.arenas.types.resolve_canonical(inner_bt)
                    var is_variadic_pack = (
                        bsym in cf_ctx.exec.variadic_pack_syms
                    )
                    if (
                        not is_variadic_pack
                        and bt.is_valid()
                        and Int(bt.raw) < Int(dm.arenas.types.count())
                    ):
                        match dm.arenas.types.get(bt).kind:
                            case .ref_pack(_, _, _):
                                is_variadic_pack = True
                            case .struct_type(sd, _):
                                var sdu = _unwrap_import_decl(
                                    dm, diag, sd, node.span
                                )
                                if (
                                    dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                                        sdu, dm.arenas.decls, dm.arenas.interner
                                    )
                                    == StdSymbolKind.variadic_pack
                                ):
                                    is_variadic_pack = True
                            case _:
                                pass
                    if is_variadic_pack:
                        var is_rt = _is_runtime_var_expr[H](
                            file_id,
                            ast_idx,
                            alist[0],
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                        )[0]
                        if is_rt:
                            return validate_variadic_pack_index(
                                True, node.span, diag
                            )
            # Check runtime dynamic index into Tuple instance or parameterized comptime alias / type
            var is_origin_eq_method_sub = False
            if bu.is_valid():
                if case .attr_ref(_, msym_oe, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(bu).kind
                ):
                    var mnm_oe = dm.arenas.interner.resolve_ref(msym_oe)
                    if mnm_oe == "equals" or mnm_oe == "contains":
                        is_origin_eq_method_sub = True
            var need_sub_base_eval = (
                len(alist) == 1 and akws[0] == 0
            ) or is_origin_eq_method_sub
            if (
                not need_sub_base_eval
                and not interpret_runtime
                and len(alist) >= 1
            ):
                if _is_comptime_alias_attr_or_sub[H](
                    file_id,
                    ast_idx,
                    base,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    node.span,
                ) or _is_param_subscript_base[H](
                    file_id,
                    ast_idx,
                    base,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    node.span,
                ):
                    need_sub_base_eval = True
            var br_sub = EvalResult.ok(PValue.none_val())
            if need_sub_base_eval:
                var sub_probe_tok = ctx.begin_speculative_diags()
                br_sub = H.eval_comptime_ast_expr(
                    file_id,
                    ast_idx,
                    base,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    require_comptime=False,
                    is_unevaluated=True,
                )
                ctx.discard_speculative_diags(sub_probe_tok, diag)
                ctx.end_speculative_diags(sub_probe_tok, diag, commit=False)
            if (
                not interpret_runtime
                and need_sub_base_eval
                and br_sub.kind != EvalOutcomeKind.error_poisoned
            ):
                var is_param_base_val = False
                var is_struct_sub_base = False
                if case .generator_val(gd_raw, _) = br_sub.value:
                    var gd = _unwrap_import_decl(dm, diag, gd_raw, node.span)
                    if dm.arenas.decls.is_valid_id(gd):
                        var gkind = dm.arenas.decls.get_entry(gd).kind
                        if (
                            gkind == DeclKind.struct_decl
                            or gkind == DeclKind.enum_decl
                            or gkind == DeclKind.union_decl
                        ):
                            is_param_base_val = True
                            is_struct_sub_base = True
                        elif (
                            gkind == DeclKind.alias_decl
                            or gkind == DeclKind.trait_decl
                            or gkind == DeclKind.fn_decl
                        ):
                            is_param_base_val = True
                            if gkind == DeclKind.alias_decl and (
                                dm.arenas.decls.has_signature(gd)
                            ):
                                var g_tid = dm.arenas.types.resolve_canonical(
                                    dm.arenas.decls.get_signature(gd).type_id
                                )
                                if g_tid.is_valid() and Int(g_tid.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .generator_type(_, btid, _) = (
                                        dm.arenas.types.get(g_tid).kind
                                    ):
                                        var bct = (
                                            dm.arenas.types.resolve_canonical(
                                                btid
                                            )
                                        )
                                        if bct.is_valid() and Int(
                                            bct.raw
                                        ) < Int(dm.arenas.types.count()):
                                            var bk = dm.arenas.types.get(
                                                bct
                                            ).kind
                                            if case .meta_type(inner_b) = bk:
                                                bct = dm.arenas.types.resolve_canonical(
                                                    inner_b
                                                )
                                            if case .struct_type(_, _) = (
                                                dm.arenas.types.get(bct).kind
                                            ):
                                                is_struct_sub_base = True
                elif case .type_val(tv) = br_sub.value:
                    var ctv = dm.arenas.types.resolve_canonical(tv)
                    if ctv.is_valid() and Int(ctv.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(ctv).kind:
                            case .struct_type(sd_raw, _):
                                var sd = _unwrap_import_decl(
                                    dm, diag, sd_raw, node.span
                                )
                                if dm.arenas.decls.is_valid_id(sd):
                                    var skind = dm.arenas.decls.get_entry(
                                        sd
                                    ).kind
                                    if (
                                        skind == DeclKind.struct_decl
                                        or skind == DeclKind.enum_decl
                                        or skind == DeclKind.union_decl
                                    ):
                                        is_param_base_val = True
                                        is_struct_sub_base = True
                            case .trait_type(_):
                                is_param_base_val = True
                            case _:
                                pass
                elif case .singleton_val(tv) = br_sub.value:
                    var ctv = dm.arenas.types.resolve_canonical(tv)
                    if ctv.is_valid() and Int(ctv.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(ctv).kind:
                            case .struct_type(sd_raw, _):
                                var sd = _unwrap_import_decl(
                                    dm, diag, sd_raw, node.span
                                )
                                if dm.arenas.decls.is_valid_id(sd):
                                    var skind = dm.arenas.decls.get_entry(
                                        sd
                                    ).kind
                                    if (
                                        skind == DeclKind.struct_decl
                                        or skind == DeclKind.enum_decl
                                        or skind == DeclKind.union_decl
                                    ):
                                        is_param_base_val = True
                                        is_struct_sub_base = True
                            case .trait_type(_):
                                is_param_base_val = True
                            case _:
                                pass
                if is_param_base_val:
                    for si in range(len(alist)):
                        var au = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            alist[si]
                        )
                        var is_hole = False
                        if au.is_valid():
                            var ak = (
                                dm.files.asts[Int(ast_idx)].get_expr(au).kind
                            )
                            if case .ellipsis_lit() = ak:
                                is_hole = True
                            elif case .discard_lit() = ak:
                                is_hole = True
                            elif case .decl_ref(hsym, _) = ak:
                                if hsym == StringInterner.SYM_WILDCARD:
                                    is_hole = True
                        if is_hole:
                            continue
                        if case .some(tmat_al) = H.check_type_of_container_mat(
                            file_id,
                            ast_idx,
                            alist[si],
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            node.span,
                        ):
                            return tmat_al
                        var rchk_al = _is_runtime_var_expr[H](
                            file_id,
                            ast_idx,
                            alist[si],
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            node.span,
                        )
                        if rchk_al[0]:
                            return ctx._emit_diag(
                                diag,
                                "non-comptime-value-in-comptime",
                                node.span,
                                "cannot use a dynamic value '"
                                + rchk_al[1]
                                + "' in parameter list",
                            )
                        var sr_al = H.eval_comptime_ast_expr(
                            file_id,
                            ast_idx,
                            alist[si],
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            require_comptime=True,
                        )
                        if sr_al.kind == EvalOutcomeKind.error_poisoned:
                            return _eval_diag_id(sr_al)
                    if is_struct_sub_base:
                        var sub_err = _check_type_ann_struct_where[H](
                            file_id,
                            ast_idx,
                            cur,
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            node.span,
                        )
                        if sub_err:
                            return sub_err
            if (
                not interpret_runtime
                and not cf_ctx.exec.in_unevaluated_probe
                and (is_origin_eq_method_sub or need_sub_base_eval)
            ):
                var should_probe_oe = is_origin_eq_method_sub
                if (
                    not should_probe_oe
                    and br_sub.kind != EvalOutcomeKind.error_poisoned
                ):
                    if case .generator_val(gd_oe_r, _) = br_sub.value:
                        var gd_oe = _unwrap_import_decl(
                            dm, diag, gd_oe_r, node.span
                        )
                        if (
                            dm.arenas.decls.is_valid_id(gd_oe)
                            and dm.arenas.decls.get_entry(gd_oe).kind
                            == DeclKind.alias_decl
                        ):
                            should_probe_oe = True
                if should_probe_oe:
                    var oe_tok = ctx.begin_speculative_diags()
                    var oe_res = H.eval_comptime_ast_expr(
                        file_id,
                        ast_idx,
                        cur,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        require_comptime=False,
                        is_unevaluated=False,
                    )
                    ctx.discard_speculative_diags(oe_tok, diag)
                    ctx.end_speculative_diags(oe_tok, diag, commit=False)
                    if oe_res.kind != EvalOutcomeKind.error_poisoned:
                        var oe_pe = _pvalue_to_param_expr(
                            dm.arenas.param_exprs, oe_res.value
                        )
                        if oe_pe.is_valid() and pe_contains_origin_eq(
                            dm.arenas.param_exprs, oe_pe
                        ):
                            cf_ctx.summary.origin_eq_in_comptime_cf.append(
                                node.span
                            )
            if len(alist) == 1 and akws[0] == 0:
                var base_rt_tid = TypeId.INVALID
                var base_is_tup_inst = False
                if br_sub.kind != EvalOutcomeKind.error_poisoned:
                    if case .struct_val(sv_tid, _) = br_sub.value:
                        base_is_tup_inst = True
                        base_rt_tid = sv_tid
                    elif case .param_list_val(pl_tid, _) = br_sub.value:
                        if pl_tid.is_valid():
                            var cpl = dm.arenas.types.resolve_canonical(pl_tid)
                            if cpl.is_valid() and Int(cpl.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .tuple_type(_) = dm.arenas.types.get(
                                    cpl
                                ).kind:
                                    base_is_tup_inst = True
                                    base_rt_tid = cpl
                    elif case .symbolic_param_expr(spe) = br_sub.value:
                        if case .some(
                            rt_info
                        ) = cf_ctx.exec.runtime_expr_types.find(spe):
                            if rt_info[0] and rt_info[1].is_valid():
                                base_is_tup_inst = True
                                base_rt_tid = rt_info[1]
                        elif spe.is_valid() and Int(spe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .param_decl_ref(md_raw, _) = (
                                dm.arenas.param_exprs.nodes[Int(spe.raw)]
                            ):
                                var md_b = _unwrap_import_decl(
                                    dm, diag, md_raw, node.span
                                )
                                if (
                                    dm.arenas.decls.is_valid_id(md_b)
                                    and dm.arenas.decls.get_entry(md_b).kind
                                    == DeclKind.var_decl
                                ):
                                    base_is_tup_inst = True
                                    if dm.arenas.decls.has_signature(md_b):
                                        base_rt_tid = (
                                            dm.arenas.decls.get_signature(
                                                md_b
                                            ).type_id
                                        )
                if (
                    not base_is_tup_inst or not base_rt_tid.is_valid()
                ) and bu.is_valid():
                    if case .decl_ref(bsym, _) = (
                        dm.files.asts[Int(ast_idx)].get_expr(bu).kind
                    ):
                        var bsym_u: UInt32 = bsym
                        if (
                            not ctx.lookup_local(bsym_u)
                            and bsym_u in cf_ctx.exec.runtime_arg_syms
                            and bsym_u not in cf_ctx.exec.variadic_pack_syms
                        ):
                            base_is_tup_inst = True
                            if case .some(
                                rt_t
                            ) = cf_ctx.exec.runtime_arg_types.find(bsym_u):
                                base_rt_tid = rt_t
                if (
                    not base_is_tup_inst or not base_rt_tid.is_valid()
                ) and not _is_param_subscript_base[H](
                    file_id,
                    ast_idx,
                    base,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    node.span,
                ):
                    var inf_bt = _infer_safe_var_init_type[H](
                        file_id,
                        ast_idx,
                        base,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        node.span,
                    )
                    if inf_bt.is_valid():
                        base_is_tup_inst = True
                        base_rt_tid = inf_bt
                if base_is_tup_inst and base_rt_tid.is_valid():
                    if case .some(_) = _extract_tuple_elem_types(
                        base_rt_tid, dm, diag, ctx, cf_ctx, node.span
                    ):
                        var rchk = _is_runtime_var_expr[H](
                            file_id,
                            ast_idx,
                            alist[0],
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                        )
                        if rchk[0]:
                            return ctx._emit_diag(
                                diag,
                                "non-comptime-value-in-comptime",
                                node.span,
                                "cannot index Tuple with dynamic runtime"
                                " value '"
                                + rchk[1]
                                + "'",
                            )
                        var idx_r = H.eval_comptime_ast_expr(
                            file_id,
                            ast_idx,
                            alist[0],
                            scope,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            require_comptime=True,
                        )
                        if idx_r.kind == EvalOutcomeKind.error_poisoned:
                            return _eval_diag_id(idx_r)
            var db = _scan_expr_for_comptime_and_mut[H](
                file_id,
                ast_idx,
                base,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                loop_iter_idx,
                interpret_runtime,
            )
            if db:
                return db
            for i in range(len(alist)):
                var da = _scan_expr_for_comptime_and_mut[H](
                    file_id,
                    ast_idx,
                    alist[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                    interpret_runtime,
                )
                if da:
                    return da

        case .lambda_expr(sig_idx, body_e):
            if loop_iter_idx:
                var iter_id = loop_iter_idx.value()
                var cap_map = Dict[UInt32, PValue]()
                for fi in range(len(ctx.frames)):
                    for entry in ctx.frames[fi].local_slots.items():
                        cap_map[entry.key] = entry.value
                cf_ctx.exec.unrolled_captures[(cur, iter_id)] = cap_map.copy()
                var cap_list = List[Tuple[DeclId, PValue]]()
                for entry in cap_map.items():
                    var c_hits = dm.arenas.scopes.lookup_lexical(
                        scope, entry.key
                    )
                    var c_did = c_hits[0] if len(c_hits) > 0 else DeclId.INVALID
                    cap_list.append((c_did, entry.value))
                var updated_rec = False
                for ri in range(len(cf_ctx.exec.loop_unroll_records)):
                    if (
                        cf_ctx.exec.loop_unroll_records[ri].iteration_idx
                        == iter_id
                    ):
                        cf_ctx.exec.loop_unroll_records[ri].lambda_captures[
                            cur
                        ] = cap_list.copy()
                        updated_rec = True
                if not updated_rec:
                    var lc_dict = Dict[ExprId, List[Tuple[DeclId, PValue]]]()
                    lc_dict[cur] = cap_list^
                    cf_ctx.exec.loop_unroll_records.append(
                        LoopUnrollCaptureBinding(
                            iter_id,
                            DeclId.INVALID,
                            0,
                            PValue.none_val(),
                            lc_dict^,
                        )
                    )
            var lam_sig = dm.files.asts[Int(ast_idx)].get_fn_sig(sig_idx)
            var lam_p_syms = List[UInt32]()
            var lam_pv = dm.files.asts[Int(ast_idx)].view_params(lam_sig.params)
            for lpi in range(len(lam_pv)):
                if lam_pv[lpi].name_sym != 0:
                    lam_p_syms.append(lam_pv[lpi].name_sym)
            var lam_a_syms = List[UInt32]()
            var lam_av = dm.files.asts[Int(ast_idx)].view_params(lam_sig.args)
            for lai in range(len(lam_av)):
                if lam_av[lai].name_sym != 0:
                    lam_a_syms.append(lam_av[lai].name_sym)
            if len(lam_p_syms) > 0 or len(lam_a_syms) > 0:
                var saved_uninst_l = cf_ctx.exec.in_uninstantiated_generic
                var saved_rt_l = cf_ctx.exec.runtime_arg_syms.copy()
                var lf_d = ctx.push_frame()
                if len(lam_p_syms) > 0:
                    cf_ctx.exec.in_uninstantiated_generic = True
                    var idx_tl = dm.arenas.types.intern(
                        TypeKind.mlir_index_type()
                    )
                    for lpi in range(len(lam_p_syms)):
                        var lpe = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_index_ref(
                                0, UInt16(lpi), idx_tl
                            )
                        )
                        ctx.bind_local(
                            lam_p_syms[lpi], PValue.symbolic_param_expr(lpe)
                        )
                        _ = cf_ctx.exec.runtime_arg_syms.discard(
                            lam_p_syms[lpi]
                        )
                for lai in range(len(lam_a_syms)):
                    cf_ctx.exec.runtime_arg_syms.add(lam_a_syms[lai])
                    ctx.shadow_local(lam_a_syms[lai])
                var lam_res = _scan_expr_for_comptime_and_mut[H](
                    file_id,
                    ast_idx,
                    body_e,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                )
                ctx.pop_frame(lf_d)
                cf_ctx.exec.in_uninstantiated_generic = saved_uninst_l
                cf_ctx.exec.runtime_arg_syms = saved_rt_l^
                return lam_res
            return _scan_expr_for_comptime_and_mut[H](
                file_id,
                ast_idx,
                body_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                loop_iter_idx,
            )

        case .tuple_lit(espan) | .list_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var subs = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                subs.append(ev[i])
            for i in range(len(subs)):
                var sd = _scan_expr_for_comptime_and_mut[H](
                    file_id,
                    ast_idx,
                    subs[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                    interpret_runtime,
                )
                if sd:
                    return sd

        case .dict_lit(dspan) | .set_init_lit(dspan):
            var dv = dm.files.asts[Int(ast_idx)].view_dict_entries(dspan)
            var entries = List[Tuple[ExprId, ExprId]](capacity=len(dv))
            for i in range(len(dv)):
                entries.append((dv[i].key, dv[i].value))
            for i in range(len(entries)):
                if entries[i][0].is_valid():
                    var kd = _scan_expr_for_comptime_and_mut[H](
                        file_id,
                        ast_idx,
                        entries[i][0],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        loop_iter_idx,
                        interpret_runtime,
                    )
                    if kd:
                        return kd
                if entries[i][1].is_valid():
                    var vd = _scan_expr_for_comptime_and_mut[H](
                        file_id,
                        ast_idx,
                        entries[i][1],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        loop_iter_idx,
                        interpret_runtime,
                    )
                    if vd:
                        return vd

        case .slice_lit(s_start, s_stop, s_step):
            if s_start.is_valid():
                var d1 = _scan_expr_for_comptime_and_mut[H](
                    file_id,
                    ast_idx,
                    s_start,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                    interpret_runtime,
                )
                if d1:
                    return d1
            if s_stop.is_valid():
                var d2 = _scan_expr_for_comptime_and_mut[H](
                    file_id,
                    ast_idx,
                    s_stop,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                    interpret_runtime,
                )
                if d2:
                    return d2
            if s_step.is_valid():
                return _scan_expr_for_comptime_and_mut[H](
                    file_id,
                    ast_idx,
                    s_step,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                    interpret_runtime,
                )

        case .if_else(then_e, cond_e, else_e):
            var cd = _scan_expr_for_comptime_and_mut[H](
                file_id,
                ast_idx,
                cond_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                loop_iter_idx,
                interpret_runtime,
            )
            if cd:
                return cd
            var td = _scan_expr_for_comptime_and_mut[H](
                file_id,
                ast_idx,
                then_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                loop_iter_idx,
                interpret_runtime,
            )
            if td:
                return td
            return _scan_expr_for_comptime_and_mut[H](
                file_id,
                ast_idx,
                else_e,
                scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                loop_iter_idx,
                interpret_runtime,
            )

        case .chained_cmp(ops_span, _):
            var ov = dm.files.asts[Int(ast_idx)].view_expr_ids(ops_span)
            var ops = List[ExprId](capacity=len(ov))
            for i in range(len(ov)):
                ops.append(ov[i])
            for i in range(len(ops)):
                var od = _scan_expr_for_comptime_and_mut[H](
                    file_id,
                    ast_idx,
                    ops[i],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                    interpret_runtime,
                )
                if od:
                    return od

        case .list_comp(elem, cspan) | .set_comp(elem, cspan):
            return _scan_comp_expr_for_comptime_and_mut[H](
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
                loop_iter_idx,
                interpret_runtime,
            )

        case .dict_comp(k_e, v_e, cspan):
            return _scan_comp_expr_for_comptime_and_mut[H](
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
                loop_iter_idx,
                interpret_runtime,
            )

        case .magic_call(mk, args_span):
            if (
                mk == AstMagicKind.magic_type_of
                or mk == AstMagicKind.magic_origin_of
            ) and not interpret_runtime:
                var aview_m = dm.files.asts[Int(ast_idx)].view_call_args(
                    args_span
                )
                var alist_m = List[ExprId](capacity=len(aview_m))
                for i in range(len(aview_m)):
                    alist_m.append(aview_m[i].value)
                for i in range(len(alist_m)):
                    if case .some(tmat_err) = _check_container_or_comp_mat[H](
                        file_id,
                        ast_idx,
                        alist_m[i],
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        node.span,
                        in_type_of=True,
                        check_leaf_mat=False,
                    ):
                        return tmat_err

        case .decl_ref(dsym_oe, _):
            if (
                not interpret_runtime
                and not cf_ctx.exec.in_unevaluated_probe
                and dsym_oe != 0
                and dsym_oe not in cf_ctx.exec.runtime_arg_syms
            ):
                var hit_oe_ref = False
                if case .some(lv_oe) = ctx.lookup_local(dsym_oe):
                    var lpe_oe = _pvalue_to_param_expr(
                        dm.arenas.param_exprs, lv_oe
                    )
                    if lpe_oe.is_valid() and pe_contains_origin_eq(
                        dm.arenas.param_exprs, lpe_oe
                    ):
                        hit_oe_ref = True
                if not hit_oe_ref:
                    var oe_hits = _lookup_lexical_cf(dm, cf_ctx, scope, dsym_oe)
                    for ohi in range(len(oe_hits)):
                        var od = _unwrap_import_decl(
                            dm, diag, oe_hits[ohi], node.span
                        )
                        if (
                            dm.arenas.decls.is_valid_id(od)
                            and dm.arenas.decls.get_entry(od).kind
                            == DeclKind.alias_decl
                        ):
                            if case .some(dv_oe) = ctx.lookup_decl(od):
                                var dpe_oe = _pvalue_to_param_expr(
                                    dm.arenas.param_exprs, dv_oe
                                )
                                if dpe_oe.is_valid() and pe_contains_origin_eq(
                                    dm.arenas.param_exprs, dpe_oe
                                ):
                                    hit_oe_ref = True
                                    break
                if hit_oe_ref:
                    cf_ctx.summary.origin_eq_in_comptime_cf.append(node.span)

        case .tstring_lit(parts_span, _):
            var pv_ts = dm.files.asts[Int(ast_idx)].view_interp_parts(
                parts_span
            )
            var ts_es = List[ExprId]()
            for tsi in range(len(pv_ts)):
                if pv_ts[tsi].is_expr and pv_ts[tsi].expr.is_valid():
                    ts_es.append(pv_ts[tsi].expr)
            for tsi in range(len(ts_es)):
                var tsd = _scan_expr_for_comptime_and_mut[H](
                    file_id,
                    ast_idx,
                    ts_es[tsi],
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                    interpret_runtime,
                )
                if tsd:
                    return tsd

        case _:
            pass
    return None


def _scan_comp_expr_for_comptime_and_mut[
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
    loop_iter_idx: Optional[UInt64],
    interpret_runtime: Bool,
) -> Optional[DiagId]:
    var cview = dm.files.asts[Int(ast_idx)].view_comp_clauses(clauses_span)
    var clauses = List[AstCompClause](capacity=len(cview))
    for i in range(len(cview)):
        clauses.append(cview[i])
    var fdepth = ctx.push_frame()
    var saved_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
    var saved_rt_types = cf_ctx.exec.runtime_arg_types.copy()
    var saved_imm = cf_ctx.exec.immutable_bindings.copy()
    var err: Optional[DiagId] = None
    for ci in range(len(clauses)):
        var cl = clauses[ci]
        if cl.is_for:
            if cl.expr.is_valid():
                err = _scan_expr_for_comptime_and_mut[H](
                    file_id,
                    ast_idx,
                    cl.expr,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                    interpret_runtime,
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
                    if (
                        tleaves[ti][0] != 0
                        and tleaves[ti][0] != StringInterner.SYM_WILDCARD
                    ):
                        _ = cf_ctx.exec.immutable_bindings.discard(
                            tleaves[ti][0]
                        )
                _shadow_runtime_syms_in_frame(tsyms, ctx, cf_ctx)
                if cl.expr.is_valid():
                    var cspan = (
                        dm.files.asts[Int(ast_idx)].get_expr(cl.expr).span
                    )
                    var seq_tid = _infer_safe_var_init_type[H](
                        file_id,
                        ast_idx,
                        cl.expr,
                        scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        cspan,
                    )
                    if seq_tid.is_valid():
                        if case .some(elem_tid) = _extract_container_elem_type(
                            seq_tid, dm, diag, ctx, cf_ctx, cspan
                        ):
                            _bind_safe_tuple_pattern_types(
                                ast_idx,
                                cl.target,
                                elem_tid,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                cspan,
                            )
        else:
            if cl.expr.is_valid():
                err = _scan_expr_for_comptime_and_mut[H](
                    file_id,
                    ast_idx,
                    cl.expr,
                    scope,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    loop_iter_idx,
                    interpret_runtime,
                )
                if err:
                    break
    if not err and expr_a.is_valid():
        err = _scan_expr_for_comptime_and_mut[H](
            file_id,
            ast_idx,
            expr_a,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            loop_iter_idx,
            interpret_runtime,
        )
    if not err and expr_b.is_valid():
        err = _scan_expr_for_comptime_and_mut[H](
            file_id,
            ast_idx,
            expr_b,
            scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            loop_iter_idx,
            interpret_runtime,
        )
    cf_ctx.exec.immutable_bindings = saved_imm^
    cf_ctx.exec.runtime_arg_syms = saved_rt_syms^
    cf_ctx.exec.runtime_arg_types = saved_rt_types^
    ctx.pop_frame(fdepth)
    return err


def _check_source_fn_decl_ret[
    H: ComptimeEvalDispatch
](
    fn_decl: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> Optional[DiagId]:
    if (
        fn_decl in cf_ctx.memo.evaluated_decls
        or not dm.arenas.decls.is_valid_id(fn_decl)
    ):
        return None
    cf_ctx.memo.evaluated_decls.add(fn_decl)
    var fe = dm.arenas.decls.get_entry(fn_decl).copy()
    if fe.is_erroneous or fe.source_kind != DeclOriginSource.mojo_source:
        return None
    try:
        _ = dm.resolve_decl_signature(diag, fn_decl, fe.span)
        _ = dm.materialize_decl_body(diag, fn_decl, fe.span)
    except err:
        return ctx._emit_diag(
            diag,
            "decl-materialization-error",
            fe.span,
            String(err),
        )
    var fe_after = dm.arenas.decls.get_entry(fn_decl).copy()
    var ref_opt = dm.decl_ast_ref.get(fn_decl)
    if fe_after.is_erroneous or not ref_opt:
        return None
    var ref_info = ref_opt.value()
    var fid = ref_info[0]
    var sid = ref_info[1]
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if case .def_decl(dd_idx) = (
        dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
    ):
        var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
        var bv = dm.files.asts[Int(ast_idx)].view_stmt_ids(dd.body)
        var bstmts = List[StmtId](capacity=len(bv))
        for bi in range(len(bv)):
            bstmts.append(bv[bi])
        var fn_scope = dm.arenas.decls.get_signature(
            fn_decl
        ).members_scope if dm.arenas.decls.has_signature(
            fn_decl
        ) else fe_after.scope
        var saved_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
        var saved_rt_types = cf_ctx.exec.runtime_arg_types.copy()
        var saved_vp_syms = cf_ctx.exec.variadic_pack_syms.copy()
        var saved_enc = cf_ctx.exec.encountered_var_decls.copy()
        var saved_enc_alias = cf_ctx.exec.encountered_alias_decls.copy()
        var saved_imm = cf_ctx.exec.immutable_bindings.copy()
        var saved_uninst = cf_ctx.exec.in_uninstantiated_generic
        cf_ctx.exec.runtime_arg_syms = Set[UInt32]()
        cf_ctx.exec.runtime_arg_types = Dict[UInt32, TypeId]()
        cf_ctx.exec.variadic_pack_syms = Set[UInt32]()
        cf_ctx.exec.encountered_var_decls = Set[DeclId]()
        cf_ctx.exec.encountered_alias_decls = Set[DeclId]()
        cf_ctx.exec.immutable_bindings = Set[UInt32]()
        cf_ctx.exec.in_uninstantiated_generic = _is_uninstantiated_generic_fn(
            fn_decl, dm
        )
        var scope_guard = ctx.push_assumption_scope()
        var fdepth = ctx.push_frame()
        if dm.arenas.decls.has_signature(fn_decl):
            if dm.arenas.decls.is_valid_id(fe_after.parent_decl):
                var enc_d = _unwrap_import_decl(
                    dm, diag, fe_after.parent_decl, fe_after.span
                )
                if dm.arenas.decls.is_valid_id(
                    enc_d
                ) and dm.arenas.decls.has_signature(enc_d):
                    var enc_pk = dm.arenas.decls.get_entry(enc_d).kind
                    if (
                        enc_pk == DeclKind.struct_decl
                        or enc_pk == DeclKind.enum_decl
                        or enc_pk == DeclKind.union_decl
                        or enc_pk == DeclKind.trait_decl
                    ):
                        var ep_view = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_signature(enc_d).param_decls
                        )
                        for epi in range(len(ep_view)):
                            if dm.arenas.decls.is_valid_id(ep_view[epi]):
                                var epsym = dm.arenas.decls.get_entry(
                                    ep_view[epi]
                                ).name_sym
                                if epsym != 0:
                                    cf_ctx.exec.immutable_bindings.add(epsym)
            var fsig = dm.arenas.decls.get_signature(fn_decl).copy()
            var fp_view = dm.arenas.decls.decl_ids_view(fsig.param_decls)
            for fpi in range(len(fp_view)):
                if dm.arenas.decls.is_valid_id(fp_view[fpi]):
                    var fpsym = dm.arenas.decls.get_entry(fp_view[fpi]).name_sym
                    if fpsym != 0:
                        cf_ctx.exec.immutable_bindings.add(fpsym)
            var ft = dm.arenas.types.resolve_canonical(fsig.type_id)
            if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
                var a_span = SliceSpan.EMPTY
                if case .fn_type(_, aspan, _, _) = (
                    dm.arenas.types.get(ft).kind
                ):
                    a_span = aspan
                elif case .generator_type(_, body_tid, _) = (
                    dm.arenas.types.get(ft).kind
                ):
                    var bt = dm.arenas.types.resolve_canonical(body_tid)
                    if bt.is_valid() and Int(bt.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .fn_type(_, aspan, _, _) = (
                            dm.arenas.types.get(bt).kind
                        ):
                            a_span = aspan
                var a_specs_v = dm.arenas.types.fn_param_slice_view(a_span)
                var a_specs = List[FnParamSpec](capacity=len(a_specs_v))
                for ai in range(len(a_specs_v)):
                    a_specs.append(a_specs_v[ai])
                for ai in range(len(a_specs)):
                    if a_specs[ai].name_sym != 0:
                        cf_ctx.exec.runtime_arg_syms.add(a_specs[ai].name_sym)
                        _ = cf_ctx.exec.immutable_bindings.discard(
                            a_specs[ai].name_sym
                        )
                        var a_eff_t2 = _effective_fn_arg_type(
                            a_specs[ai], fe_after, dm, diag, List[PValue]()
                        )
                        cf_ctx.exec.runtime_arg_types[
                            a_specs[ai].name_sym
                        ] = a_eff_t2
                        var is_vp_arg2 = (
                            a_specs[ai].passing == PassingKind.variadic_types
                        )
                        if not is_vp_arg2 and a_eff_t2.is_valid():
                            var a_c2 = dm.arenas.types.resolve_canonical(
                                a_eff_t2
                            )
                            if a_c2.is_valid() and Int(a_c2.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .ref_type(ar_in2, _, _) = (
                                    dm.arenas.types.get(a_c2).kind
                                ):
                                    a_c2 = dm.arenas.types.resolve_canonical(
                                        ar_in2
                                    )
                            if a_c2.is_valid() and Int(a_c2.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(vsd2_r, _) = (
                                    dm.arenas.types.get(a_c2).kind
                                ):
                                    var vsd2 = _unwrap_import_decl(
                                        dm, diag, vsd2_r, fe_after.span
                                    )
                                    if dm.arenas.std_symbols.is_kind(
                                        vsd2, StdSymbolKind.variadic_pack
                                    ):
                                        is_vp_arg2 = True
                        if (
                            not is_vp_arg2
                            and a_specs[ai].name_sym == StringInterner.SYM_SELF
                            and dm.arenas.std_symbols.is_kind(
                                fe_after.parent_decl,
                                StdSymbolKind.variadic_pack,
                            )
                        ):
                            is_vp_arg2 = True
                        if is_vp_arg2:
                            cf_ctx.exec.variadic_pack_syms.add(
                                a_specs[ai].name_sym
                            )
            var wc = dm.arenas.decls.constraints_view(fsig.where_constraints)
            for wi in range(len(wc)):
                var cid = wc[wi]
                if dm.arenas.constraints.is_valid_id(cid):
                    var cnode = dm.arenas.constraints.get(cid)
                    ctx.assumptions.push_cond_assumptions(
                        cnode.proposition,
                        dm.arenas.param_exprs,
                        dm.arenas.traits,
                        invert=False,
                    )
        if case .some(sig_err) = _check_def_sig_ann_and_type_of[H](
            fid, ast_idx, dd, fn_scope, dm, diag, ctx, cf_ctx
        ):
            ctx.pop_frame(fdepth)
            ctx.pop_assumption_scope(scope_guard)
            cf_ctx.exec.in_uninstantiated_generic = saved_uninst
            cf_ctx.exec.immutable_bindings = saved_imm^
            cf_ctx.exec.encountered_alias_decls = saved_enc_alias^
            cf_ctx.exec.encountered_var_decls = saved_enc^
            cf_ctx.exec.variadic_pack_syms = saved_vp_syms^
            cf_ctx.exec.runtime_arg_syms = saved_rt_syms^
            cf_ctx.exec.runtime_arg_types = saved_rt_types^
            return sig_err
        var bres = H.eval_comptime_block(
            fid,
            ast_idx,
            bstmts,
            fn_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=True,
            interpret_runtime=False,
        )
        ctx.pop_frame(fdepth)
        ctx.pop_assumption_scope(scope_guard)
        cf_ctx.exec.in_uninstantiated_generic = saved_uninst
        cf_ctx.exec.immutable_bindings = saved_imm^
        cf_ctx.exec.encountered_alias_decls = saved_enc_alias^
        cf_ctx.exec.encountered_var_decls = saved_enc^
        cf_ctx.exec.variadic_pack_syms = saved_vp_syms^
        cf_ctx.exec.runtime_arg_syms = saved_rt_syms^
        cf_ctx.exec.runtime_arg_types = saved_rt_types^
        if case .error_poisoned(edid) = bres.outcome:
            return edid
    return None
