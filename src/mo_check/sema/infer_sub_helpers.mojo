"""Phase 3 Subscript, Parametric Alias & Implicit `//` Inference Helpers.

Cohesive helpers extracted from `sema/infer_attr_sub.mojo` and shared with
`sema/infer_type_eval.mojo` to keep all modules compact and acyclic:
- Structural `//` (`infer_only`) parameter inference from explicitly bound
  function-typed and `Origin[mut=...]` operands (B18.1, B19c, B19d.2).
- Generic `fn_decl` subscript specialization preserving `FnMetadata` (`is_async`,
  `is_thin`, etc.) (B18.1).
- Parametric member alias partial specialization on specialized outer structs
  (`reflect[T].field`, `par.comptime_run`) (B17.2, B18.2).
- `reflect_query` evaluation & Rule E1 diagnostic commitment inside specialized
  generator bodies / struct parameters (B17.3).
- Parametric `comptime` value alias resolution (`F[...]`, `AF[...]`, `Sync[...]`,
  `par.comptime_run[4]`, `AnyOrigin[mut=True]`) returning concrete value `CValue`
  instead of `meta_type` (B18.2, B20.5).
"""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.eval.assumptions import (
    EvalBudget,
    EvalContext,
    EvalOutcomeKind,
    WhereAssumptionSet,
)
from mo_check.eval.target_env import DefinesTable
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    eval_comptime_ast_expr,
    resolve_comptime_expr_type,
)
from mo_check.eval.comptime_core import _get_host_target_descriptor
from mo_check.eval.stage1_fold import (
    IndexParameterReplacer,
    M3FnParamSpec,
    ParamPassingMode,
    eval_param_expr_with_inliner,
)
from mo_check.eval.variadics import eval_reflect_query
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
)
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    OriginId,
    ParamExprId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.transform import (
    subst_decl_refs_in_pe,
    subst_decl_refs_in_type,
)
from mo_check.ir.types import (
    ArgConvention,
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.overload import check_param_slot_bounds_and_types_kind
from mo_check.sema.overload_bounds import (
    CandidateFailKind,
    _substitute_type_with_struct_and_fn,
    _unpack_struct_param_specs,
)
from mo_check.sema.param_helpers import (
    extract_bool_from_pe,
    extract_origin_mut_from_pe,
    extract_origin_mut_from_type,
    extract_type_from_pe,
    is_std_none_or_none_struct_type,
    struct_param_specs_snap,
    unwrap_upcast_downcast_pe,
)
from mo_check.sema.param_inf import (
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    assign_operands_to_pogs,
    is_origin_struct_type,
    infer_struct_leading_origin_mut_pe,
    pre_align_param,
    unwrap_import_decl_fast,
)
from mo_check.sema.solver_ctx import (
    AnyValuePayload,
    ArgUnpackStyle,
    CValue,
    CallOperand,
    SolverContext,
    ValueCategory,
)
from mo_check.syntax.ast import AstBinaryOp, AstCallArg, AstUnaryOp
from .infer_common_type import (
    _is_meta_type_val,
    resolve_type_projection_sema,
    safe_intern_pvalue,
    subst_gen_decl_refs_in_type,
)
from .infer_core import (
    InferCursor,
    _record_expr,
    p3_expr_key,
)
from .infer_type_eval import _needs_ast_param_type_re_eval


def _pe_is_symbolic_default_node(pe: ParamExprId, dm: DeclMaterializer) -> Bool:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return True
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case (
            .value(.ellipsis_val())
            | .value(.symbolic_param_expr(_))
            | .param_index_ref(_, _, _)
            | .param_decl_ref(_, _)
            | .param_op(_, _, _)
            | .apply(_, _, _)
            | .quote_node(_)
            | .struct_extract(_, _, _)
            | .struct_extract_named(_, _, _)
        ):
            return True
        case _:
            return False


def _fill_struct_default_ellipsis_params(
    tid: TypeId, mut dm: DeclMaterializer
) -> TypeId:
    """Replaces `.mojoc` opaque/symbolic defaults on defaulted struct-typed
    parameters (e.g., `address_space: AddressSpace = .GENERIC`) with concrete
    `PValue.struct_val(dt, EMPTY)` so trait checks aren't inconclusive.
    """
    var tid_in = infer_struct_leading_origin_mut_pe(tid, dm)
    var ct = pre_align_param(tid_in, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid_in
    var sd: DeclId
    var psp: SliceSpan
    if case .struct_type(s_raw, ps) = dm.arenas.types.get(ct).kind:
        sd = unwrap_import_decl_fast(dm, s_raw)
        psp = ps
    else:
        return tid
    if not dm.arenas.decls.is_valid_id(sd):
        return tid
    var gp_span = dm.arenas.decls.get_param_specs(sd)
    if gp_span.is_empty() and dm.arenas.decls.has_signature(sd):
        var st_sig = pre_align_param(
            dm.arenas.decls.get_signature(sd).type_id, dm.arenas.types
        )
        if st_sig.is_valid() and Int(st_sig.raw) < Int(dm.arenas.types.count()):
            if case .type_signature(ps_sig) = dm.arenas.types.get(st_sig).kind:
                gp_span = ps_sig
    if gp_span.is_empty():
        return tid
    var gp_v = dm.arenas.types.fn_param_slice_view(gp_span)
    var pv = dm.arenas.types.param_slice_view(psp)
    var n_gp = len(gp_v)
    if len(pv) != n_gp:
        return tid
    var new_pids = List[ParamExprId](capacity=n_gp)
    var changed = False
    for i in range(n_gp):
        var pe = pv[i]
        var u_pe = pe
        if u_pe.is_valid() and Int(u_pe.raw) < len(dm.arenas.param_exprs.nodes):
            if case .value(.symbolic_param_expr(inner_pe)) = (
                dm.arenas.param_exprs.nodes[Int(u_pe.raw)]
            ):
                u_pe = inner_pe
        var def_pe = gp_v[i].default_expr
        var is_opaque = False
        if u_pe.is_valid() and Int(u_pe.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(u_pe.raw)]:
                case .value(.ellipsis_val()) | .param_index_ref(_, _, _):
                    is_opaque = True
                case _:
                    if (
                        gp_v[i].has_default
                        and def_pe.is_valid()
                        and u_pe == def_pe
                        and _pe_is_symbolic_default_node(def_pe, dm)
                    ):
                        is_opaque = True
        if is_opaque and gp_v[i].has_default:
            var def_ok = def_pe.is_valid() and not _pe_is_symbolic_default_node(
                def_pe, dm
            )
            if def_ok:
                new_pids.append(def_pe)
                changed = True
                continue
            var dt = pre_align_param(gp_v[i].type_id, dm.arenas.types)
            if dt.is_valid() and Int(dt.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(dt_sd_r, dt_psp_r) = dm.arenas.types.get(
                    dt
                ).kind:
                    var keep_sym_ct_default = False
                    if (
                        dt_psp_r.is_empty()
                        and dm.arenas.std_symbols.is_kind(
                            unwrap_import_decl_fast(dm, dt_sd_r),
                            StdSymbolKind.compilation_target,
                        )
                        and u_pe.is_valid()
                    ):
                        if Int(u_pe.raw) < len(dm.arenas.param_exprs.nodes):
                            match dm.arenas.param_exprs.nodes[Int(u_pe.raw)]:
                                case (
                                    .value(.ellipsis_val())
                                    | .param_index_ref(_, _, _)
                                ):
                                    pass
                                case _:
                                    keep_sym_ct_default = True
                    if not keep_sym_ct_default:
                        new_pids.append(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.struct_val(dt, SliceSpan.EMPTY)
                                )
                            )
                        )
                        changed = True
                        continue
        if (
            is_opaque
            and gp_v[i].passing == PassingKind.infer_only
            and gp_v[i].name_sym != 0
            and dm.arenas.interner.resolve_ref(gp_v[i].name_sym) == "mut"
        ):
            var inferred_mb: Optional[Bool] = None
            for oj in range(n_gp):
                if oj != i and pv[oj].is_valid():
                    if case .some(ob) = extract_origin_mut_from_pe(dm, pv[oj]):
                        inferred_mb = ob
                        break
            if case .some(ob_v) = inferred_mb:
                new_pids.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(ob_v))
                    )
                )
                changed = True
                continue
        if (
            is_opaque
            and gp_v[i].passing == PassingKind.infer_only
            and pe.is_valid()
            and Int(pe.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            if case .param_index_ref(_, _, _) = dm.arenas.param_exprs.nodes[
                Int(pe.raw)
            ]:
                new_pids.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.ellipsis_val())
                    )
                )
                changed = True
                continue
        new_pids.append(pe)
    if not changed:
        return tid_in
    var new_sp = dm.arenas.types.intern_param_slice(ImmSpan(new_pids))
    return dm.arenas.types.intern(TypeKind.struct_type(sd, new_sp))


def _find_infer_only_slot_idx(
    pspecs: List[M3FnParamSpec],
    pdecls: List[DeclId],
    target_idx: Int,
    target_decl: DeclId,
) -> Int:
    """Returns the slot index if it refers to an `infer_only` (`//`) parameter,
    else `-1`."""
    if target_idx >= 0 and target_idx < len(pspecs):
        if pspecs[target_idx].passing_mode == ParamPassingMode.infer_only:
            return target_idx
    if target_decl.is_valid():
        var i = 0
        var n = min(len(pspecs), len(pdecls))
        while i < n:
            if (
                pdecls[i] == target_decl
                and pspecs[i].passing_mode == ParamPassingMode.infer_only
            ):
                return i
            i += 1
    return -1


def _bind_implicit_slot_if_unbound(
    slot_idx: Int,
    pe: ParamExprId,
    mut sub_exprs: List[ParamExprId],
) -> Bool:
    if (
        slot_idx < 0
        or slot_idx >= len(sub_exprs)
        or sub_exprs[slot_idx].is_valid()
        or not pe.is_valid()
    ):
        return False
    sub_exprs[slot_idx] = pe
    return True


def _extract_concrete_fn_type_from_pe(
    pe: ParamExprId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    """Extracts the concrete (specialized if bound) `fn_type` of a function
    `ParamExprId` (`generator_val(fn_decl, bound_span)` or `param_decl_ref`)."""
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return TypeId.INVALID
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.generator_val(gd_raw, bound_sp)):
            var bound_sp_v = bound_sp
            var fd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, gd_raw, span
            )
            if not dm.arenas.decls.is_valid_id(fd):
                return TypeId.INVALID
            if dm.arenas.decls.get_entry(fd).kind != DeclKind.fn_decl:
                return TypeId.INVALID
            if not dm.arenas.decls.has_signature(fd):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, fd, span)
                except:
                    pass
            if not dm.arenas.decls.has_signature(fd):
                return TypeId.INVALID
            var f_tid = pre_align_param(
                dm.arenas.decls.get_signature(fd).type_id, dm.arenas.types
            )
            if bound_sp_v.is_empty():
                return f_tid
            var b_args = dm.arenas.param_exprs._snapshot_args(bound_sp_v)
            if len(b_args) == 0:
                return f_tid
            return _specialize_fn_type_with_params(
                fd, f_tid, b_args, dm, diag, span
            )
        case .value(.type_val(fl_tv)) | .type_param(fl_tv, _):
            var fl_c = pre_align_param(fl_tv, dm.arenas.types)
            if fl_c.is_valid() and Int(fl_c.raw) < Int(dm.arenas.types.count()):
                if case .fn_literal(fl_d_raw, fl_sp) = dm.arenas.types.get(
                    fl_c
                ).kind:
                    var fl_sp_v = fl_sp
                    var fd = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, fl_d_raw, span
                    )
                    if dm.arenas.decls.is_valid_id(fd):
                        if not dm.arenas.decls.has_signature(fd):
                            try:
                                _ = solver.materialize_decl_sig(
                                    dm, diag, fd, span
                                )
                            except:
                                pass
                        if dm.arenas.decls.has_signature(fd):
                            var f_tid = pre_align_param(
                                dm.arenas.decls.get_signature(fd).type_id,
                                dm.arenas.types,
                            )
                            if fl_sp_v.is_empty():
                                return f_tid
                            var b_args = dm.arenas.types.param_slice_view(
                                fl_sp_v
                            )
                            var b_list = List[ParamExprId](capacity=len(b_args))
                            for bi in range(len(b_args)):
                                b_list.append(b_args[bi])
                            if len(b_list) == 0:
                                return f_tid
                            return _specialize_fn_type_with_params(
                                fd, f_tid, b_list, dm, diag, span
                            )
            return TypeId.INVALID
        case .param_decl_ref(_, ptid) | .param_index_ref(_, _, ptid):
            return pre_align_param(ptid, dm.arenas.types)
        case _:
            return TypeId.INVALID


def _specialize_fn_type_with_params(
    fd: DeclId,
    raw_fn_tid: TypeId,
    bound_params: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    """Substitutes `bound_params` into `fn_type` arguments and return type while
    preserving `FnMetadata` (`is_async`, `is_thin`, `raises`, etc.)."""
    var ft = pre_align_param(raw_fn_tid, dm.arenas.types)
    if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
        return raw_fn_tid
    var fn_args_sp: SliceSpan
    var fn_ret_t: TypeId
    var fn_meta_idx: UInt32
    match dm.arenas.types.get(ft).kind:
        case .fn_type(_, a_sp, r_t, midx):
            fn_args_sp = a_sp
            fn_ret_t = r_t
            fn_meta_idx = midx
        case .generator_type(_, inner_t, _):
            var ic = pre_align_param(inner_t, dm.arenas.types)
            if ic.is_valid() and Int(ic.raw) < Int(dm.arenas.types.count()):
                if case .fn_type(_, a_sp2, r_t2, midx2) = dm.arenas.types.get(
                    ic
                ).kind:
                    fn_args_sp = a_sp2
                    fn_ret_t = r_t2
                    fn_meta_idx = midx2
                else:
                    return ft
            else:
                return ft
        case _:
            return ft
    var raw_args = _snapshot_fn_params(dm.arenas.types, fn_args_sp)
    var sub_args = List[FnParamSpec](capacity=len(raw_args))
    var i = 0
    while i < len(raw_args):
        var a = raw_args[i]
        var at = _substitute_type_with_struct_and_fn(
            a.type_id,
            TypeId.INVALID,
            DeclId.INVALID,
            SliceSpan.EMPTY,
            fd,
            bound_params,
            dm,
            diag,
            span,
            fn_scope_resolved=True,
        )
        sub_args.append(
            FnParamSpec(
                a.name_sym,
                at,
                a.convention,
                a.passing,
                a.has_default,
                a.default_expr,
            )
        )
        i += 1
    var sub_ret = _substitute_type_with_struct_and_fn(
        fn_ret_t,
        TypeId.INVALID,
        DeclId.INVALID,
        SliceSpan.EMPTY,
        fd,
        bound_params,
        dm,
        diag,
        span,
        fn_scope_resolved=True,
    )
    return dm.arenas.types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            dm.arenas.types.intern_fn_param_slice(ImmSpan(sub_args)),
            sub_ret,
            fn_meta_idx,
        )
    )


def _unify_formal_pe_with_actual_pe(
    formal_pe: ParamExprId,
    actual_pe: ParamExprId,
    pspecs: List[M3FnParamSpec],
    pdecls: List[DeclId],
    mut sub_exprs: List[ParamExprId],
    mut dm: DeclMaterializer,
) -> Bool:
    if not formal_pe.is_valid() or not actual_pe.is_valid():
        return False
    var fp = unwrap_upcast_downcast_pe(dm, formal_pe)
    if not fp.is_valid() or Int(fp.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(fp.raw)]:
        case .param_index_ref(d, idx, _):
            if d == 0:
                var si = _find_infer_only_slot_idx(
                    pspecs, pdecls, Int(idx), DeclId.INVALID
                )
                return _bind_implicit_slot_if_unbound(si, actual_pe, sub_exprs)
        case .param_decl_ref(pd, _):
            var si = _find_infer_only_slot_idx(pspecs, pdecls, -1, pd)
            return _bind_implicit_slot_if_unbound(si, actual_pe, sub_exprs)
        case _:
            pass
    return False


def _unify_formal_type_with_actual(
    formal_t: TypeId,
    actual_t: TypeId,
    actual_pe: ParamExprId,
    pspecs: List[M3FnParamSpec],
    pdecls: List[DeclId],
    mut sub_exprs: List[ParamExprId],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    depth: Int,
    fn_depth: Int = 0,
) -> Bool:
    if depth > 8 or not formal_t.is_valid():
        return False
    var fc = pre_align_param(formal_t, dm.arenas.types)
    if not fc.is_valid() or Int(fc.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .meta_type(fi) = dm.arenas.types.get(fc).kind:
        fc = pre_align_param(fi, dm.arenas.types)
    if not fc.is_valid() or Int(fc.raw) >= Int(dm.arenas.types.count()):
        return False

    var ac = TypeId.INVALID
    if actual_t.is_valid():
        ac = pre_align_param(actual_t, dm.arenas.types)
        if ac.is_valid() and Int(ac.raw) < Int(dm.arenas.types.count()):
            if case .meta_type(ai) = dm.arenas.types.get(ac).kind:
                ac = pre_align_param(ai, dm.arenas.types)

    var changed = False
    match dm.arenas.types.get(fc).kind:
        case .param_index_type(d, idx):
            if (d == 0 or Int(d) == fn_depth) and ac.is_valid():
                var si = _find_infer_only_slot_idx(
                    pspecs, pdecls, Int(idx), DeclId.INVALID
                )
                if si >= 0 and not sub_exprs[si].is_valid():
                    var pe_t = safe_intern_pvalue(
                        dm, diag, PValue.type_val(ac), span
                    )
                    if _bind_implicit_slot_if_unbound(si, pe_t, sub_exprs):
                        return True
            return False

        case .param_decl_type(pd):
            if ac.is_valid():
                var si = _find_infer_only_slot_idx(pspecs, pdecls, -1, pd)
                if si >= 0 and not sub_exprs[si].is_valid():
                    var pe_t = safe_intern_pvalue(
                        dm, diag, PValue.type_val(ac), span
                    )
                    if _bind_implicit_slot_if_unbound(si, pe_t, sub_exprs):
                        return True
            return False

        case .generator_type(_, fg_body, _):
            return _unify_formal_type_with_actual(
                fg_body,
                ac,
                actual_pe,
                pspecs,
                pdecls,
                sub_exprs,
                solver,
                dm,
                diag,
                span,
                depth + 1,
                fn_depth,
            )

        case .fn_type(_, fa_sp, fret, _):
            var fa_sp_v = fa_sp
            var fret_v = fret
            var act_fn = ac
            if not act_fn.is_valid() or Int(act_fn.raw) >= Int(
                dm.arenas.types.count()
            ):
                act_fn = _extract_concrete_fn_type_from_pe(
                    actual_pe, solver, dm, diag, span
                )
            else:
                if case .fn_type(_, _, _, _) = dm.arenas.types.get(act_fn).kind:
                    pass
                else:
                    var fb_fn = _extract_concrete_fn_type_from_pe(
                        actual_pe, solver, dm, diag, span
                    )
                    if fb_fn.is_valid():
                        act_fn = fb_fn
            if not act_fn.is_valid() or Int(act_fn.raw) >= Int(
                dm.arenas.types.count()
            ):
                return False
            var aa_sp: SliceSpan
            var aret: TypeId
            match dm.arenas.types.get(act_fn).kind:
                case .fn_type(_, a2, r2, _):
                    aa_sp = a2
                    aret = r2
                case .generator_type(_, gt_in, _):
                    var gtc = pre_align_param(gt_in, dm.arenas.types)
                    if gtc.is_valid() and Int(gtc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .fn_type(_, a3, r3, _) = dm.arenas.types.get(
                            gtc
                        ).kind:
                            aa_sp = a3
                            aret = r3
                        else:
                            return False
                    else:
                        return False
                case .fn_literal(fl_d_raw, fl_sp):
                    var fl_sp_v = fl_sp
                    var fd_fl = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, fl_d_raw, span
                    )
                    if not dm.arenas.decls.is_valid_id(fd_fl):
                        return False
                    if not dm.arenas.decls.has_signature(fd_fl):
                        try:
                            _ = solver.materialize_decl_sig(
                                dm, diag, fd_fl, span
                            )
                        except:
                            pass
                    if not dm.arenas.decls.has_signature(fd_fl):
                        return False
                    var f_tid_fl = pre_align_param(
                        dm.arenas.decls.get_signature(fd_fl).type_id,
                        dm.arenas.types,
                    )
                    if not fl_sp_v.is_empty():
                        var fl_pv = dm.arenas.types.param_slice_view(fl_sp_v)
                        var fl_bl = List[ParamExprId](capacity=len(fl_pv))
                        for fli in range(len(fl_pv)):
                            fl_bl.append(fl_pv[fli])
                        if len(fl_bl) > 0:
                            f_tid_fl = _specialize_fn_type_with_params(
                                fd_fl, f_tid_fl, fl_bl, dm, diag, span
                            )
                    var fl_sig_opt = _unpack_fn_or_generator_sig(
                        dm.arenas.types, f_tid_fl
                    )
                    if not fl_sig_opt:
                        return False
                    aa_sp = fl_sig_opt.value()[1]
                    aret = fl_sig_opt.value()[2]
                case _:
                    return False
            var f_args_all = _snapshot_fn_params(dm.arenas.types, fa_sp_v)
            var a_args_all = _snapshot_fn_params(dm.arenas.types, aa_sp)
            var err_sym_fn = dm.arenas.interner.intern("__error__")
            var res_sym_fn = dm.arenas.interner.intern("__result__")
            var self_sym_fn = dm.arenas.interner.intern("self")
            var f_args = List[FnParamSpec](capacity=len(f_args_all))
            var f_out_ret = TypeId.INVALID
            for fi_a in range(len(f_args_all)):
                var fsp_a = f_args_all[fi_a]
                if fsp_a.name_sym == err_sym_fn:
                    continue
                if fsp_a.name_sym == res_sym_fn or (
                    fsp_a.convention == ArgConvention.out
                    and fsp_a.name_sym != self_sym_fn
                ):
                    if not f_out_ret.is_valid():
                        var fot_c = pre_align_param(
                            fsp_a.type_id, dm.arenas.types
                        )
                        if fot_c.is_valid() and Int(fot_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .ref_type(fot_in, _, _) = (
                                dm.arenas.types.get(fot_c).kind
                            ):
                                f_out_ret = fot_in
                            else:
                                f_out_ret = fot_c
                    continue
                f_args.append(fsp_a)
            var a_args = List[FnParamSpec](capacity=len(a_args_all))
            var a_out_ret = TypeId.INVALID
            for ai_a in range(len(a_args_all)):
                var asp_a = a_args_all[ai_a]
                if asp_a.name_sym == err_sym_fn:
                    continue
                if asp_a.name_sym == res_sym_fn or (
                    asp_a.convention == ArgConvention.out
                    and asp_a.name_sym != self_sym_fn
                ):
                    if not a_out_ret.is_valid():
                        var aot_c = pre_align_param(
                            asp_a.type_id, dm.arenas.types
                        )
                        if aot_c.is_valid() and Int(aot_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .ref_type(aot_in, _, _) = (
                                dm.arenas.types.get(aot_c).kind
                            ):
                                a_out_ret = aot_in
                            else:
                                a_out_ret = aot_c
                    continue
                a_args.append(asp_a)
            if f_out_ret.is_valid() and (
                not fret_v.is_valid()
                or is_std_none_or_none_struct_type(dm, fret_v)
            ):
                fret_v = f_out_ret
            if a_out_ret.is_valid() and (
                not aret.is_valid() or is_std_none_or_none_struct_type(dm, aret)
            ):
                aret = a_out_ret
            var n_a = min(len(f_args), len(a_args))
            var ai = 0
            while ai < n_a:
                if _unify_formal_type_with_actual(
                    f_args[ai].type_id,
                    a_args[ai].type_id,
                    ParamExprId.INVALID,
                    pspecs,
                    pdecls,
                    sub_exprs,
                    solver,
                    dm,
                    diag,
                    span,
                    depth + 1,
                    fn_depth + 1,
                ):
                    changed = True
                ai += 1
            if _unify_formal_type_with_actual(
                fret_v,
                aret,
                ParamExprId.INVALID,
                pspecs,
                pdecls,
                sub_exprs,
                solver,
                dm,
                diag,
                span,
                depth + 1,
                fn_depth + 1,
            ):
                changed = True
            return changed

        case .origin_type(om_f):
            if case .parametric(f_mut_pe) = om_f:
                var f_mut_pe_v = f_mut_pe
                var act_mut_pe = _extract_origin_mut_pe_for_infer(
                    actual_pe, ac, dm, diag, span
                )
                if act_mut_pe.is_valid():
                    if _unify_formal_pe_with_actual_pe(
                        f_mut_pe_v, act_mut_pe, pspecs, pdecls, sub_exprs, dm
                    ):
                        return True
                    if not f_mut_pe_v.is_valid():
                        for mi in range(min(len(pspecs), len(sub_exprs))):
                            if (
                                pspecs[mi].passing_mode
                                == ParamPassingMode.infer_only
                                and not sub_exprs[mi].is_valid()
                                and dm.arenas.interner.resolve_ref(
                                    pspecs[mi].base.name_sym
                                )
                                == "mut"
                            ):
                                sub_exprs[mi] = act_mut_pe
                                return True
            return False

        case .struct_type(fd_raw, f_pspan):
            var f_pspan_v = f_pspan
            var fd = unwrap_import_decl_fast(dm, fd_raw)
            if is_origin_struct_type(dm, fc):
                var act_mut_pe = _extract_origin_mut_pe_for_infer(
                    actual_pe, ac, dm, diag, span
                )
                var fpv = dm.arenas.types.param_slice_view(f_pspan_v)
                var has_fpv0 = len(fpv) > 0
                var fpv0 = fpv[0] if has_fpv0 else ParamExprId.INVALID
                if act_mut_pe.is_valid():
                    if has_fpv0:
                        if _unify_formal_pe_with_actual_pe(
                            fpv0, act_mut_pe, pspecs, pdecls, sub_exprs, dm
                        ):
                            return True
                    if not has_fpv0 or not fpv0.is_valid():
                        for mi in range(min(len(pspecs), len(sub_exprs))):
                            if (
                                pspecs[mi].passing_mode
                                == ParamPassingMode.infer_only
                                and not sub_exprs[mi].is_valid()
                                and dm.arenas.interner.resolve_ref(
                                    pspecs[mi].base.name_sym
                                )
                                == "mut"
                            ):
                                sub_exprs[mi] = act_mut_pe
                                return True
                return False
            if ac.is_valid() and Int(ac.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(ad_raw, a_pspan) = dm.arenas.types.get(
                    ac
                ).kind:
                    var a_pspan_v = a_pspan
                    var ad = unwrap_import_decl_fast(dm, ad_raw)
                    if fd.is_valid() and fd == ad:
                        var fpv_s = dm.arenas.types.param_slice_view(f_pspan_v)
                        var apv_s = dm.arenas.types.param_slice_view(a_pspan_v)
                        var fpv2 = List[ParamExprId](capacity=len(fpv_s))
                        var apv2 = List[ParamExprId](capacity=len(apv_s))
                        for k in range(len(fpv_s)):
                            fpv2.append(fpv_s[k])
                        for k in range(len(apv_s)):
                            apv2.append(apv_s[k])
                        var n_p = min(len(fpv2), len(apv2))
                        var pi = 0
                        while pi < n_p:
                            if _unify_formal_pe_with_actual_pe(
                                fpv2[pi],
                                apv2[pi],
                                pspecs,
                                pdecls,
                                sub_exprs,
                                dm,
                            ):
                                changed = True
                            else:
                                var ft_el = _pe_as_type_id(dm, fpv2[pi])
                                var at_el = _pe_as_type_id(dm, apv2[pi])
                                if ft_el.is_valid():
                                    if _unify_formal_type_with_actual(
                                        ft_el,
                                        at_el,
                                        apv2[pi],
                                        pspecs,
                                        pdecls,
                                        sub_exprs,
                                        solver,
                                        dm,
                                        diag,
                                        span,
                                        depth + 1,
                                    ):
                                        changed = True
                            pi += 1
            return changed

        case .ref_type(f_in, _, _):
            var f_in_v = f_in
            if ac.is_valid() and Int(ac.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(a_in, _, _) = dm.arenas.types.get(ac).kind:
                    var a_in_v = a_in
                    return _unify_formal_type_with_actual(
                        f_in_v,
                        a_in_v,
                        ParamExprId.INVALID,
                        pspecs,
                        pdecls,
                        sub_exprs,
                        solver,
                        dm,
                        diag,
                        span,
                        depth + 1,
                    )
            return False

        case _:
            return False


def _pe_as_type_id(mut dm: DeclMaterializer, pe: ParamExprId) -> TypeId:
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return TypeId.INVALID
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.type_val(tv)) | .value(.singleton_val(tv)):
            return tv
        case .type_param(tv, _):
            return tv
        case .param_index_ref(d, idx, _):
            return dm.arenas.types.intern(TypeKind.param_index_type(d, idx))
        case .param_decl_ref(pd, _):
            return dm.arenas.types.intern(TypeKind.param_decl_type(pd))
        case _:
            return TypeId.INVALID


def _extract_origin_mut_pe_for_infer(
    actual_pe: ParamExprId,
    actual_t: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> ParamExprId:
    """Extracts a `Bool` `ParamExprId` (`bool_val(True/False)` or parametric
    `mut_pe`) representing the mutability of an `Origin` operand."""
    if actual_pe.is_valid():
        if case .some(b) = extract_origin_mut_from_pe(dm, actual_pe):
            return safe_intern_pvalue(dm, diag, PValue.bool_val(b), span)
        var cur = unwrap_upcast_downcast_pe(dm, actual_pe)
        if cur.is_valid() and Int(cur.raw) < len(dm.arenas.param_exprs.nodes):
            if case .value(.origin_val(oid)) = dm.arenas.param_exprs.nodes[
                Int(cur.raw)
            ]:
                if oid.is_valid() and Int(oid.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    if case .parametric(mpe) = dm.arenas.origins.mutability_of(
                        oid
                    ):
                        if mpe.is_valid():
                            return mpe
    if actual_t.is_valid():
        if case .some(b2) = extract_origin_mut_from_type(dm, actual_t):
            return safe_intern_pvalue(dm, diag, PValue.bool_val(b2), span)
        var atc = pre_align_param(actual_t, dm.arenas.types)
        if atc.is_valid() and Int(atc.raw) < Int(dm.arenas.types.count()):
            if case .origin_type(.parametric(mpe2)) = dm.arenas.types.get(
                atc
            ).kind:
                if mpe2.is_valid():
                    return mpe2
            elif case .struct_type(_, psp) = dm.arenas.types.get(atc).kind:
                if is_origin_struct_type(dm, atc):
                    var pv = dm.arenas.types.param_slice_view(psp)
                    if len(pv) > 0 and pv[0].is_valid():
                        return pv[0]
    return ParamExprId.INVALID


def infer_dependent_implicit_params_from_bound_ops(
    target_decl: DeclId,
    pspecs: List[M3FnParamSpec],
    mut sub_exprs: List[ParamExprId],
    explicit_types: List[TypeId],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
):
    """Structurally unifies explicitly bound parameter operands' formal types
    (e.g. `Func: def(In) thin -> Out`, `origin: Origin[mut=mut]`) against their
    actual concrete types/values to infer unbound `//` (`infer_only`) slots."""
    var pdecls = List[DeclId]()
    if dm.arenas.decls.is_valid_id(
        target_decl
    ) and dm.arenas.decls.has_signature(target_decl):
        var pv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(target_decl).param_decls
        )
        for i in range(len(pv)):
            pdecls.append(pv[i])
    var n = min(len(pspecs), len(sub_exprs))
    var round = 0
    while round < 4:
        var changed = False
        var j = 0
        while j < n:
            var act_t = (
                explicit_types[j] if j < len(explicit_types) else TypeId.INVALID
            )
            if sub_exprs[j].is_valid() or act_t.is_valid():
                if _unify_formal_type_with_actual(
                    pspecs[j].base.type_id,
                    act_t,
                    sub_exprs[j],
                    pspecs,
                    pdecls,
                    sub_exprs,
                    solver,
                    dm,
                    diag,
                    span,
                    0,
                ):
                    changed = True
            j += 1
        if not changed:
            break
        round += 1


def pre_infer_implicit_slots_from_assign(
    target_decl: DeclId,
    pspecs: List[M3FnParamSpec],
    explicit_vals: List[Optional[PValue]],
    explicit_types: List[TypeId],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> List[ParamExprId]:
    """Pre-infers unbound `//` (`infer_only`) parameter slots from explicitly
    bound operands before trait-placeholder fallbacks run."""
    var has_infer = False
    for i in range(len(pspecs)):
        if pspecs[i].passing_mode == ParamPassingMode.infer_only:
            has_infer = True
            break
    var subs = List[ParamExprId](capacity=len(pspecs))
    for i in range(len(pspecs)):
        if i < len(explicit_vals) and explicit_vals[i].__bool__():
            var pv = explicit_vals[i].value()
            if case .ellipsis_val() = pv:
                subs.append(ParamExprId.INVALID)
            else:
                subs.append(safe_intern_pvalue(dm, diag, pv, span))
        else:
            subs.append(ParamExprId.INVALID)
    if not has_infer:
        return subs^
    infer_dependent_implicit_params_from_bound_ops(
        target_decl, pspecs, subs, explicit_types, solver, dm, diag, span
    )
    return subs^


def generator_requires_phase3_subscript_eval(
    base_pval: Optional[PValue], mut dm: DeclMaterializer
) -> Bool:
    """Returns True when subscripting a generator alias must use Phase 3's
    full generator path (checking `MutOrigin` bounds, evaluating parametric
    value aliases, committing `reflect-missing-field`, or substituting outer
    struct params)."""
    if not base_pval:
        return False
    if case .generator_val(gd_raw, bound_sp) = base_pval.value():
        if not bound_sp.is_empty():
            return True
        var gd = unwrap_import_decl_fast(dm, gd_raw)
        if not dm.arenas.decls.is_valid_id(gd):
            return False
        var ge = dm.arenas.decls.get_entry(gd).copy()
        if ge.kind != DeclKind.alias_decl:
            return False
        var gk = dm.arenas.std_symbols.kind_of_decl(gd)
        if (
            gk == StdSymbolKind.any_origin
            or gk == StdSymbolKind.untracked_origin
        ):
            return True
        # Check if any parameter requires MutOrigin (e.g. MutTileTensor, MutPointer)
        var ps = dm.arenas.decls.get_param_specs(gd)
        if not ps.is_empty():
            var pv = dm.arenas.types.fn_param_slice_view(ps)
            for i in range(len(pv)):
                if case .some(req_m) = extract_origin_mut_from_type(
                    dm, pv[i].type_id
                ):
                    if req_m:
                        return True
        # Check if Mojo-source comptime value alias (`F[...] = Function[Func]()`, `: Self.O`)
        if ge.source_kind == DeclOriginSource.mojo_source:
            if case .some(aref) = dm.decl_ast_ref.find(gd):
                var fid = aref[0]
                var sid = aref[1]
                if dm.files.has_file(fid):
                    var aidx = dm.files.entries[Int(fid.raw)].ast_idx
                    if aidx != 0xFFFF_FFFF and Int(aidx) < len(dm.files.asts):
                        var sk_gd = dm.files.asts[Int(aidx)].get_stmt(sid).kind
                        if case .comptime_decl(cdi) = sk_gd:
                            var cd = dm.files.asts[Int(aidx)].get_comptime_decl(
                                cdi
                            )
                            if cd.type_ann.is_valid():
                                return True
                            if cd.init_expr.is_valid():
                                var iu = dm.files.asts[Int(aidx)].unwrap_parens(
                                    cd.init_expr
                                )
                                if iu.is_valid():
                                    var iuk = (
                                        dm.files.asts[Int(aidx)]
                                        .get_expr(iu)
                                        .kind
                                    )
                                    if case .call(_, _) = iuk:
                                        return True
    return False


def coerce_single_fn_overload_param_ops(
    mut p_ops: List[CallOperand],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
):
    """Coerces any single-decl `fn_decl` `.uvalue(.overload_set(os_idx))`
    inside parameter operands (`F[int_to_float]`, `AF[async_itof]`,
    `Sync[parse_int]`) into a concrete `CValue` carrying `fn_type` and
    `PValue.generator_val(fd, EMPTY)` so `assign_operands_to_pogs` populates
    `explicit_vals` and `explicit_types`."""
    for oi in range(len(p_ops)):
        if case .uvalue(.overload_set(os_idx)) = p_ops[oi].value:
            if Int(os_idx) >= len(solver.m4.overload_sets):
                continue
            var os = solver.m4.overload_sets[Int(os_idx)].copy()
            var dv = os.fn_decls.view(ImmSpan(solver.m4.decl_pool))
            if len(dv) != 1:
                continue
            var fd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, dv[0], span
            )
            if not dm.arenas.decls.is_valid_id(fd):
                continue
            if dm.arenas.decls.get_entry(fd).kind != DeclKind.fn_decl:
                continue
            if not dm.arenas.decls.has_signature(fd):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, fd, span)
                except:
                    pass
            if not dm.arenas.decls.has_signature(fd):
                continue
            var f_tid = pre_align_param(
                dm.arenas.decls.get_signature(fd).type_id, dm.arenas.types
            )
            var cvi = solver.m4.push_cvalue(
                CValue(
                    f_tid,
                    OriginId.INVALID,
                    ValueCategory.pvalue,
                    True,
                    Optional[PValue](PValue.generator_val(fd, SliceSpan.EMPTY)),
                )
            )
            p_ops[oi].value = AnyValuePayload.cvalue_idx(cvi)


def try_specialize_fn_overload_subscript(
    os_idx: UInt32,
    p_ops: List[CallOperand],
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    """Specializes a subscripted function reference (e.g. `add_k[1]`,
    `async_mul[2]`) into a concrete `fn_type` `CValue` with
    `PValue.generator_val(fd, bound_span)`, preserving `FnMetadata` (`is_async`,
    `is_thin`, etc.)."""
    if Int(os_idx) >= len(solver.m4.overload_sets):
        return None
    var os = solver.m4.overload_sets[Int(os_idx)].copy()
    var dv = os.fn_decls.view(ImmSpan(solver.m4.decl_pool))
    if len(dv) != 1:
        return None
    var fd = _unwrap_import_decl_for_param_inf(dm, diag, solver, dv[0], span)
    if not dm.arenas.decls.is_valid_id(fd):
        return None
    if dm.arenas.decls.get_entry(fd).kind != DeclKind.fn_decl:
        return None
    if not dm.arenas.decls.has_signature(fd):
        try:
            _ = solver.materialize_decl_sig(dm, diag, fd, span)
        except:
            pass
    if not dm.arenas.decls.has_signature(fd):
        return None
    var f_sig_t = pre_align_param(
        dm.arenas.decls.get_signature(fd).type_id, dm.arenas.types
    )
    var tup_opt = _unpack_fn_or_generator_sig(dm.arenas.types, f_sig_t)
    if not tup_opt:
        return None
    var raw_ps = _snapshot_fn_params(dm.arenas.types, tup_opt.value()[0])
    if len(raw_ps) == 0:
        return None
    var f_pspecs = List[M3FnParamSpec](capacity=len(raw_ps))
    for i in range(len(raw_ps)):
        f_pspecs.append(
            M3FnParamSpec(
                raw_ps[i], ParamPassingMode.from_passing_kind(raw_ps[i].passing)
            )
        )
    var assign = assign_operands_to_pogs(
        ImmSpan(f_pspecs),
        ImmSpan(p_ops),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        span,
        is_param_list=True,
        is_speculative=True,
    )
    if not assign.success:
        return None
    var sub_exprs = List[ParamExprId](capacity=len(f_pspecs))
    var exp_types = List[TypeId](capacity=len(f_pspecs))
    for pi in range(len(f_pspecs)):
        exp_types.append(
            assign.explicit_types[pi] if pi
            < len(assign.explicit_types) else TypeId.INVALID
        )
        if (
            pi < len(assign.explicit_vals)
            and assign.explicit_vals[pi].__bool__()
        ):
            sub_exprs.append(
                safe_intern_pvalue(
                    dm, diag, assign.explicit_vals[pi].value(), span
                )
            )
        elif (
            f_pspecs[pi].base.has_default
            and f_pspecs[pi].base.default_expr.is_valid()
        ):
            sub_exprs.append(f_pspecs[pi].base.default_expr)
        else:
            sub_exprs.append(ParamExprId.INVALID)
    infer_dependent_implicit_params_from_bound_ops(
        fd, f_pspecs, sub_exprs, exp_types, solver, dm, diag, span
    )
    var spec_fn_t = _specialize_fn_type_with_params(
        fd, f_sig_t, sub_exprs, dm, diag, span
    )
    var bound_all = List[ParamExprId]()
    if os.self_result_type.is_valid():
        var ost_c = pre_align_param(os.self_result_type, dm.arenas.types)
        if ost_c.is_valid() and Int(ost_c.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(psd_r, psp_r) = dm.arenas.types.get(
                ost_c
            ).kind:
                var psd_v = psd_r
                var psp_v = psp_r
                var psd = _unwrap_import_decl_for_param_inf(
                    dm, diag, solver, psd_v, span
                )
                var fpar = _unwrap_import_decl_for_param_inf(
                    dm,
                    diag,
                    solver,
                    dm.arenas.decls.get_entry(fd).parent_decl,
                    span,
                )
                if (
                    dm.arenas.decls.is_valid_id(psd)
                    and psd == fpar
                    and not psp_v.is_empty()
                ):
                    spec_fn_t = _substitute_type_with_struct_and_fn(
                        spec_fn_t,
                        os.self_result_type,
                        psd,
                        psp_v,
                        fd,
                        List[ParamExprId](),
                        dm,
                        diag,
                        span,
                        fn_scope_resolved=False,
                    )
                    var outer_st_t = dm.arenas.types.intern(
                        TypeKind.struct_type(psd, psp_v)
                    )
                    bound_all.append(
                        dm.arenas.param_exprs.make_enclosing_struct_ctx(
                            outer_st_t
                        )
                    )
    for bi in range(len(sub_exprs)):
        bound_all.append(sub_exprs[bi])
    var bound_sp = dm.arenas.param_exprs.push_args(ImmSpan(bound_all))
    _record_expr(cursor, solver, expr, spec_fn_t)
    var cvi = solver.m4.push_cvalue(
        CValue(
            spec_fn_t,
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            Optional[PValue](PValue.generator_val(fd, bound_sp)),
        )
    )
    return AnyValuePayload.cvalue_idx(cvi)


def build_parametric_member_alias_generator_cvalue(
    hd: DeclId,
    self_tid: TypeId,
    struct_decl: DeclId,
    bound_exprs: List[ParamExprId],
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> AnyValuePayload:
    """Preserves a parametric member alias (`hd_has_own_params == True`) as a
    callable generator even when accessed on a specialized outer struct
    (`len(bound_exprs) > 0`, e.g. `reflect[Mode].field`, `par.comptime_run`)."""
    var gen_tid = dm.arenas.decls.get_signature(
        hd
    ).type_id if dm.arenas.decls.has_signature(
        hd
    ) else dm.arenas.types.type_type()
    var bound_span = SliceSpan.EMPTY
    if len(bound_exprs) > 0:
        bound_span = dm.arenas.param_exprs.push_args(ImmSpan(bound_exprs))
        var st_pspan = dm.arenas.types.intern_param_slice(ImmSpan(bound_exprs))
        var sub_gt = _substitute_type_with_struct_and_fn(
            gen_tid,
            self_tid,
            struct_decl,
            st_pspan,
            hd,
            List[ParamExprId](),
            dm,
            diag,
            span,
            fn_scope_resolved=False,
        )
        if sub_gt.is_valid() and not dm.arenas.types.is_error_type(sub_gt):
            gen_tid = sub_gt
    _record_expr(cursor, solver, expr, gen_tid)
    var cvi = solver.m4.push_cvalue(
        CValue(
            gen_tid,
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            Optional[PValue](PValue.generator_val(hd, bound_span)),
        )
    )
    return AnyValuePayload.cvalue_idx(cvi)


def try_build_parametric_member_alias_for_type(
    d: DeclId,
    owner_tid: TypeId,
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    """If `d` is a member `alias_decl` with its own parameters (`reflect[T].field`,
    `par.comptime_run`), returns a callable generator `CValue` carrying the
    specialized outer `owner_tid`'s bound parameters."""
    if not dm.arenas.decls.is_valid_id(d):
        return None
    var has_own = not dm.arenas.decls.get_param_specs(d).is_empty()
    if not has_own and dm.arenas.decls.has_signature(d):
        var dsig = dm.arenas.decls.get_signature(d).copy()
        if not dsig.param_decls.is_empty():
            has_own = True
        elif dsig.type_id.is_valid():
            var dst = pre_align_param(dsig.type_id, dm.arenas.types)
            if dst.is_valid() and Int(dst.raw) < Int(dm.arenas.types.count()):
                if case .generator_type(_, _, _) = dm.arenas.types.get(
                    dst
                ).kind:
                    has_own = True
    if not has_own:
        return None
    var sd = DeclId.INVALID
    var bound_exprs = List[ParamExprId]()
    var oc = pre_align_param(owner_tid, dm.arenas.types)
    if oc.is_valid() and Int(oc.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(sd_r, psp) = dm.arenas.types.get(oc).kind:
            sd = unwrap_import_decl_fast(dm, sd_r)
            var pv = dm.arenas.types.param_slice_view(psp)
            for i in range(len(pv)):
                bound_exprs.append(pv[i])
    return build_parametric_member_alias_generator_cvalue(
        d, owner_tid, sd, bound_exprs, cursor, solver, dm, diag, expr, span
    )


def subst_outer_bound_params_in_pe_and_type(
    gen_gd: DeclId,
    bound_outer_span: SliceSpan,
    gen_body_pid: ParamExprId,
    gen_body_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Tuple[ParamExprId, TypeId]:
    """Substitutes outer enclosing struct parameters carried in
    `PValue.generator_val(gen_gd, bound_outer_span)` at depth 1 (and outer
    `param_decl_ref`s) into `gen_body_pid` and `gen_body_tid`."""
    if bound_outer_span.is_empty():
        return (gen_body_pid, gen_body_tid)
    var outer_pes = dm.arenas.param_exprs._snapshot_args(bound_outer_span)
    if len(outer_pes) == 0:
        return (gen_body_pid, gen_body_tid)
    var outer_sd = DeclId.INVALID
    if dm.arenas.decls.is_valid_id(gen_gd):
        outer_sd = unwrap_import_decl_fast(
            dm, dm.arenas.decls.get_entry(gen_gd).parent_decl
        )
    var dmap = Dict[DeclId, ParamExprId]()
    if dm.arenas.decls.is_valid_id(outer_sd) and dm.arenas.decls.has_signature(
        outer_sd
    ):
        var opds = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(outer_sd).param_decls
        )
        var n_o = min(len(opds), len(outer_pes))
        for oi in range(n_o):
            if outer_pes[oi].is_valid():
                dmap[opds[oi]] = outer_pes[oi]
    var all_outer = True
    for oi in range(len(outer_pes)):
        if not outer_pes[oi].is_valid():
            all_outer = False
            break
    var outer_repl = IndexParameterReplacer.full(
        ImmSpan(outer_pes)
    ) if all_outer else IndexParameterReplacer.partial(ImmSpan(outer_pes))
    var out_pid = gen_body_pid
    if out_pid.is_valid():
        var q_in = dm.arenas.param_exprs.intern(
            ParamExprNode.quote_node(out_pid)
        )
        var q_sub = outer_repl.replace_expr(
            q_in,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            diag,
            span,
        )
        if q_sub.is_valid() and Int(q_sub.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .quote_node(inner_sub) = dm.arenas.param_exprs.nodes[
                Int(q_sub.raw)
            ]:
                out_pid = inner_sub
        if len(dmap) > 0:
            out_pid = subst_decl_refs_in_pe(
                out_pid,
                dmap,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=False,
                unwrap_upcast=False,
            )
    var out_tid = gen_body_tid
    if out_tid.is_valid():
        var wrapped = dm.arenas.types.intern(
            TypeKind.fn_type(
                SliceSpan.EMPTY, SliceSpan.EMPTY, out_tid, 0xFFFF_FFFF
            )
        )
        var sub_w = outer_repl.replace_type(
            wrapped,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            diag,
            span,
        )
        if sub_w.is_valid() and Int(sub_w.raw) < Int(dm.arenas.types.count()):
            if case .fn_type(_, _, inner_out, _) = dm.arenas.types.get(
                sub_w
            ).kind:
                out_tid = inner_out
        if len(dmap) > 0:
            out_tid = subst_decl_refs_in_type(
                out_tid,
                dmap,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=False,
                unwrap_upcast=False,
            )
    return (out_pid, out_tid)


def _eval_single_reflect_query_pe(
    pe: ParamExprId,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Tuple[ParamExprId, Optional[DiagId]]:
    """Evaluates a `reflect_query` `ParamExprId`, committing any
    `reflect-missing-field` (or other reflect error) diagnostic into Phase 3's
    `diag` per Rule E1."""
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return (pe, None)
    if case .reflect_query(rop, tgt_pe, aux_idx, aux_expr, res_tid) = (
        dm.arenas.param_exprs.nodes[Int(cur.raw)]
    ):
        var prev_dm_len = len(diag.records)
        var prev_spec_len = len(diag.spec_records)
        var rtok = solver.eval_ctx.begin_speculative_diags()
        var rr = eval_reflect_query(
            rop,
            tgt_pe,
            aux_idx,
            res_tid,
            solver.eval_ctx,
            dm,
            diag,
            solver.inliner,
            cf_ctx.config.target,
            span,
            aux_expr,
        )
        var err_code = String("")
        var err_msg = String("")
        if rr.kind == EvalOutcomeKind.error_poisoned:
            if diag.is_in_spec_scope():
                var si = prev_spec_len
                while si < len(diag.spec_records):
                    if (
                        not diag._spec_discarded[si]
                        and diag.spec_records[si].severity
                        == DiagnosticSeverity.error
                    ):
                        err_code = diag.spec_records[si].code
                        err_msg = diag.spec_records[si].message
                        break
                    si += 1
            if err_code.byte_length() == 0:
                var di = prev_dm_len
                while di < len(diag.records):
                    if (
                        not diag.is_discarded[di]
                        and diag.records[di].severity
                        == DiagnosticSeverity.error
                    ):
                        err_code = diag.records[di].code
                        err_msg = diag.records[di].message
                        break
                    di += 1
        solver.eval_ctx.discard_speculative_diags(rtok, diag)
        solver.eval_ctx.end_speculative_diags(rtok, diag, commit=False)
        if rr.kind == EvalOutcomeKind.error_poisoned:
            var code_out = err_code if err_code.byte_length() > 0 else String(
                "reflect-error"
            )
            var msg_out = err_msg if err_msg.byte_length() > 0 else String(
                "invalid reflection query"
            )
            var committed = diag.emit(code_out, span, msg_out)
            return (ParamExprId.INVALID, committed)
        if rr.kind == EvalOutcomeKind.folded:
            return (safe_intern_pvalue(dm, diag, rr.value, span), None)
    return (pe, None)


def eval_reflect_queries_in_specialized_type(
    tid: TypeId,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Tuple[TypeId, Optional[DiagId]]:
    """Evaluates any `ParamExprNode.reflect_query` embedded in a specialized
    struct type's parameters (e.g. `Reflected[reflect_query(...)]`), committing
    `reflect-missing-field` errors instead of discarding them."""
    if not tid.is_valid():
        return (tid, None)
    var tc = pre_align_param(tid, dm.arenas.types)
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return (tid, None)
    if case .struct_type(sd, pspan) = dm.arenas.types.get(tc).kind:
        var sd_v = sd
        var pspan_v = pspan
        if pspan_v.is_empty():
            return (tid, None)
        var pv_s = dm.arenas.types.param_slice_view(pspan_v)
        var pv = List[ParamExprId](capacity=len(pv_s))
        for k in range(len(pv_s)):
            pv.append(pv_s[k])
        var new_pes = List[ParamExprId](capacity=len(pv))
        var any_changed = False
        var i = 0
        while i < len(pv):
            var r_pe = _eval_single_reflect_query_pe(
                pv[i], cf_ctx, solver, dm, diag, span
            )
            if r_pe[1]:
                return (TypeId.INVALID, r_pe[1])
            if r_pe[0] != pv[i]:
                any_changed = True
            new_pes.append(r_pe[0])
            i += 1
        if any_changed:
            var n_pspan = dm.arenas.types.intern_param_slice(ImmSpan(new_pes))
            return (
                dm.arenas.types.intern(TypeKind.struct_type(sd_v, n_pspan)),
                None,
            )
    return (tid, None)


def eval_reflect_query_in_spid(
    spid: ParamExprId,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Tuple[ParamExprId, Optional[DiagId]]:
    """Evaluates top-level or nested `reflect_query` inside a substituted
    generator body `ParamExprId`, committing `reflect-missing-field` errors."""
    if not spid.is_valid() or Int(spid.raw) >= len(dm.arenas.param_exprs.nodes):
        return (spid, None)
    var top = _eval_single_reflect_query_pe(
        spid, cf_ctx, solver, dm, diag, span
    )
    if top[1]:
        return top
    if top[0] != spid:
        return top
    match dm.arenas.param_exprs.nodes[Int(spid.raw)]:
        case .value(.type_val(tv)):
            var tv_v = tv
            var rt = eval_reflect_queries_in_specialized_type(
                tv_v, cf_ctx, solver, dm, diag, span
            )
            if rt[1]:
                return (ParamExprId.INVALID, rt[1])
            if rt[0] != tv_v:
                return (
                    safe_intern_pvalue(dm, diag, PValue.type_val(rt[0]), span),
                    None,
                )
        case .value(.singleton_val(tv)):
            var tv_v = tv
            var rt = eval_reflect_queries_in_specialized_type(
                tv_v, cf_ctx, solver, dm, diag, span
            )
            if rt[1]:
                return (ParamExprId.INVALID, rt[1])
            if rt[0] != tv_v:
                return (
                    safe_intern_pvalue(dm, diag, PValue.type_val(rt[0]), span),
                    None,
                )
        case _:
            pass
    return (spid, None)


def _lookup_alias_param_subst_pe(
    sym: UInt32,
    g_pspecs: List[M3FnParamSpec],
    sub_exprs: List[ParamExprId],
) -> ParamExprId:
    var n = min(len(g_pspecs), len(sub_exprs))
    var i = 0
    while i < n:
        if g_pspecs[i].base.name_sym == sym and sub_exprs[i].is_valid():
            return sub_exprs[i]
        i += 1
    return ParamExprId.INVALID


def _is_concrete_value_type_ann(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var tc = pre_align_param(tid, dm.arenas.types)
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(tc).kind:
        case (
            .meta_type(_)
            | .type_type()
            | .trait_type(_)
            | .trait_intersection(_)
            | .some_trait(_)
            | .generator_type(_, _, _)
            | .error_type(_)
        ):
            return False
        case _:
            return True


def try_resolve_parametric_value_alias_subscript(
    gen_gd: DeclId,
    g_pspecs: List[M3FnParamSpec],
    sub_exprs: List[ParamExprId],
    explicit_types: List[TypeId],
    bound_outer_span: SliceSpan,
    resolved_tid: TypeId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    """Resolves a parametric `comptime` **value** alias (e.g. `F[fn]`, `AF[fn]`,
    `Sync[fn]`, `par.comptime_run[4]`, `AnyOrigin[mut=True]`) into a concrete
    value `CValue` (NEVER wrapped in `make_meta_type`)."""
    if not dm.arenas.decls.is_valid_id(gen_gd):
        return None
    var ge = dm.arenas.decls.get_entry(gen_gd).copy()
    if ge.kind != DeclKind.alias_decl:
        return None

    # Stdlib parametric origin value aliases (`AnyOrigin[mut=...]`, `UnsafeAnyOrigin`, `UntrackedOrigin`, `UnsafeUntrackedOrigin`)
    var gk = dm.arenas.std_symbols.kind_of_decl(gen_gd)
    if gk == StdSymbolKind.any_origin or gk == StdSymbolKind.untracked_origin:
        var om = OriginMutability.imm()
        var mut_pe = ParamExprId.INVALID
        var pi = 0
        var np = min(len(g_pspecs), len(sub_exprs))
        while pi < np:
            if (
                dm.arenas.interner.resolve_ref(g_pspecs[pi].base.name_sym)
                == "mut"
                and sub_exprs[pi].is_valid()
            ):
                mut_pe = sub_exprs[pi]
                break
            pi += 1
        if not mut_pe.is_valid() and len(sub_exprs) > 0:
            mut_pe = sub_exprs[0]
        if mut_pe.is_valid():
            if case .some(b) = extract_bool_from_pe(dm, mut_pe):
                om = OriginMutability.mut() if b else OriginMutability.imm()
            else:
                om = OriginMutability.parametric(mut_pe)
        var oid = dm.arenas.origins.intern_untracked_origin(om) if (
            gk == StdSymbolKind.untracked_origin
        ) else dm.arenas.origins.intern_any_origin(om)
        var orig_t = dm.arenas.types.intern(TypeKind.origin_type(om))
        _record_expr(cursor, solver, expr, orig_t)
        var cvi = solver.m4.push_cvalue(
            CValue(
                orig_t,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](PValue.origin_val(oid)),
            )
        )
        return AnyValuePayload.cvalue_idx(cvi)

    if ge.source_kind != DeclOriginSource.mojo_source:
        return None
    var ref_opt = dm.decl_ast_ref.find(gen_gd)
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
        var is_call_init = False
        var call_callee_e = ExprId.INVALID
        if cd.init_expr.is_valid():
            var iu = dm.files.asts[Int(ast_idx)].unwrap_parens(cd.init_expr)
            if iu.is_valid():
                var iuk = dm.files.asts[Int(ast_idx)].get_expr(iu).kind
                if case .call(ce, _) = iuk:
                    is_call_init = True
                    call_callee_e = dm.files.asts[Int(ast_idx)].unwrap_parens(
                        ce
                    )

        # Case 1: Constructor-call value alias (`comptime F[...] = Function[Func]()`)
        if is_call_init and call_callee_e.is_valid():
            var ccek = dm.files.asts[Int(ast_idx)].get_expr(call_callee_e).kind
            if case .subscript(cbase_e, cpargs_sp) = ccek:
                var cpargs_sp_v = cpargs_sp
                var cbu = dm.files.asts[Int(ast_idx)].unwrap_parens(cbase_e)
                if cbu.is_valid():
                    var cbuk = dm.files.asts[Int(ast_idx)].get_expr(cbu).kind
                    if case .decl_ref(cbsym, _) = cbuk:
                        var cbsym_v = cbsym
                        var cbhits = List[DeclId]()
                        try:
                            cbhits = dm.lookup_in_scope_with_wildcards(
                                diag, ge.scope, cbsym_v, span
                            )
                        except:
                            pass
                        if len(cbhits) == 0:
                            cbhits = dm.lookup_prelude_symbol(diag, cbsym_v)
                        if len(cbhits) > 0:
                            var ctor_sd = _unwrap_import_decl_for_param_inf(
                                dm, diag, solver, cbhits[0], span
                            )
                            if (
                                dm.arenas.decls.is_valid_id(ctor_sd)
                                and dm.arenas.decls.get_entry(ctor_sd).kind
                                == DeclKind.struct_decl
                            ):
                                if not dm.arenas.decls.has_signature(ctor_sd):
                                    try:
                                        _ = solver.materialize_decl_sig(
                                            dm, diag, ctor_sd, span
                                        )
                                    except:
                                        pass
                                var c_pspecs = _unpack_struct_param_specs(
                                    dm, ctor_sd
                                )
                                var ast_cp = dm.files.asts[
                                    Int(ast_idx)
                                ].view_call_args(cpargs_sp_v)
                                var cp_snap = List[AstCallArg](
                                    capacity=len(ast_cp)
                                )
                                for ci in range(len(ast_cp)):
                                    cp_snap.append(ast_cp[ci])
                                var c_ops = List[CallOperand](
                                    capacity=len(cp_snap)
                                )
                                var all_cp_ok = True
                                for ci in range(len(cp_snap)):
                                    var cpa = cp_snap[ci]
                                    var cpe = ParamExprId.INVALID
                                    var cpt = TypeId.INVALID
                                    var au = dm.files.asts[
                                        Int(ast_idx)
                                    ].unwrap_parens(cpa.value)
                                    if au.is_valid():
                                        if case .decl_ref(asym, _) = (
                                            dm.files.asts[Int(ast_idx)]
                                            .get_expr(au)
                                            .kind
                                        ):
                                            cpe = _lookup_alias_param_subst_pe(
                                                asym, g_pspecs, sub_exprs
                                            )
                                            var k_i = 0
                                            var nk = min(
                                                len(g_pspecs),
                                                len(explicit_types),
                                            )
                                            while k_i < nk:
                                                if (
                                                    g_pspecs[k_i].base.name_sym
                                                    == asym
                                                ):
                                                    cpt = explicit_types[k_i]
                                                    break
                                                k_i += 1
                                    if not cpe.is_valid():
                                        all_cp_ok = False
                                        break
                                    var pv_c = PValue.symbolic_param_expr(cpe)
                                    if Int(cpe.raw) < len(
                                        dm.arenas.param_exprs.nodes
                                    ):
                                        if case .value(v_inner) = (
                                            dm.arenas.param_exprs.nodes[
                                                Int(cpe.raw)
                                            ]
                                        ):
                                            pv_c = v_inner
                                    if not cpt.is_valid():
                                        cpt = _extract_concrete_fn_type_from_pe(
                                            cpe, solver, dm, diag, span
                                        )
                                    if not cpt.is_valid():
                                        cpt = dm.arenas.types.type_type()
                                    var op_cvi = solver.m4.push_cvalue(
                                        CValue(
                                            cpt,
                                            OriginId.INVALID,
                                            ValueCategory.pvalue,
                                            True,
                                            Optional[PValue](pv_c),
                                        )
                                    )
                                    var ust = (
                                        ArgUnpackStyle.keyword if cpa.keyword_sym
                                        != 0 else ArgUnpackStyle.positional
                                    )
                                    c_ops.append(
                                        CallOperand(
                                            cpa.value,
                                            AnyValuePayload.cvalue_idx(op_cvi),
                                            cpa.keyword_sym,
                                            ust,
                                        )
                                    )
                                if all_cp_ok and len(c_pspecs) > 0:
                                    var c_assign = assign_operands_to_pogs(
                                        ImmSpan(c_pspecs),
                                        ImmSpan(c_ops),
                                        solver.m4,
                                        solver.eval_ctx,
                                        diag,
                                        dm.arenas.interner,
                                        span,
                                        is_param_list=True,
                                        is_speculative=True,
                                    )
                                    if c_assign.success:
                                        var c_subs = List[ParamExprId](
                                            capacity=len(c_pspecs)
                                        )
                                        var c_ts = List[TypeId](
                                            capacity=len(c_pspecs)
                                        )
                                        for pi in range(len(c_pspecs)):
                                            c_ts.append(
                                                c_assign.explicit_types[
                                                    pi
                                                ] if pi
                                                < len(
                                                    c_assign.explicit_types
                                                ) else TypeId.INVALID
                                            )
                                            if (
                                                pi < len(c_assign.explicit_vals)
                                                and c_assign.explicit_vals[
                                                    pi
                                                ].__bool__()
                                            ):
                                                c_subs.append(
                                                    safe_intern_pvalue(
                                                        dm,
                                                        diag,
                                                        c_assign.explicit_vals[
                                                            pi
                                                        ].value(),
                                                        span,
                                                    )
                                                )
                                            elif (
                                                c_pspecs[pi].base.has_default
                                                and c_pspecs[
                                                    pi
                                                ].base.default_expr.is_valid()
                                            ):
                                                c_subs.append(
                                                    c_pspecs[
                                                        pi
                                                    ].base.default_expr
                                                )
                                            else:
                                                c_subs.append(
                                                    ParamExprId.INVALID
                                                )
                                        infer_dependent_implicit_params_from_bound_ops(
                                            ctor_sd,
                                            c_pspecs,
                                            c_subs,
                                            c_ts,
                                            solver,
                                            dm,
                                            diag,
                                            span,
                                        )
                                        var all_c_valid = True
                                        for pi in range(len(c_subs)):
                                            if not c_subs[pi].is_valid():
                                                all_c_valid = False
                                                break
                                        if all_c_valid:
                                            var c_pspan = dm.arenas.types.intern_param_slice(
                                                ImmSpan(c_subs)
                                            )
                                            var st_t = _fill_struct_default_ellipsis_params(
                                                dm.arenas.types.intern(
                                                    TypeKind.struct_type(
                                                        ctor_sd, c_pspan
                                                    )
                                                ),
                                                dm,
                                            )
                                            _record_expr(
                                                cursor, solver, expr, st_t
                                            )
                                            var cvi = solver.m4.push_cvalue(
                                                CValue(
                                                    st_t,
                                                    OriginId.INVALID,
                                                    ValueCategory.pvalue,
                                                    True,
                                                    Optional[PValue](
                                                        PValue.struct_val(
                                                            st_t,
                                                            SliceSpan.EMPTY,
                                                        )
                                                    ),
                                                )
                                            )
                                            return AnyValuePayload.cvalue_idx(
                                                cvi
                                            )

        # Case 2: Annotated or value-init member/module alias
        # (e.g. `comptime comptime_run[v: Self.I]: Self.O = ...`,
        #  `comptime _AssertMode[cpu_default: Bool] = "safe" if ... else "none"`).
        var is_value_expr_init = False
        var mlir_attr_val_t = TypeId.INVALID
        if (
            not is_call_init
            and not cd.type_ann.is_valid()
            and cd.init_expr.is_valid()
        ):
            var iu_v = dm.files.asts[Int(ast_idx)].unwrap_parens(cd.init_expr)
            if iu_v.is_valid():
                var iuk_v = dm.files.asts[Int(ast_idx)].get_expr(iu_v).kind
                match iuk_v:
                    case (
                        .string_lit(_, _)
                        | .int_lit(_, _, _)
                        | .float_lit(_)
                        | .bool_lit(_)
                        | .binary_op(_, _, _)
                        | .unary_op(_, _)
                    ):
                        is_value_expr_init = True
                    case .subscript(ma_sb, ma_sargs):
                        var ma_sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            ma_sb
                        )
                        if ma_sbu.is_valid():
                            if case .decl_ref(ma_bsym, _) = (
                                dm.files.asts[Int(ast_idx)]
                                .get_expr(ma_sbu)
                                .kind
                            ):
                                if (
                                    dm.arenas.interner.resolve_ref(ma_bsym)
                                    == "__mlir_attr"
                                ):
                                    var ma_av = dm.files.asts[
                                        Int(ast_idx)
                                    ].view_call_args(ma_sargs)
                                    var ma_txt = String("")
                                    var ma_last_e = ExprId.INVALID
                                    var ma_last_txt = False
                                    for mai in range(len(ma_av)):
                                        var mau = dm.files.asts[
                                            Int(ast_idx)
                                        ].unwrap_parens(ma_av[mai].value)
                                        if not mau.is_valid():
                                            continue
                                        var mak = (
                                            dm.files.asts[Int(ast_idx)]
                                            .get_expr(mau)
                                            .kind
                                        )
                                        if case .decl_ref(ms_id, is_esc) = mak:
                                            if is_esc:
                                                ma_txt += String(
                                                    dm.arenas.interner.resolve_ref(
                                                        ms_id
                                                    )
                                                )
                                                ma_last_txt = True
                                            else:
                                                ma_last_e = mau
                                                ma_last_txt = False
                                        elif case .string_lit(sp_ma, _) = mak:
                                            var sv_ma = dm.files.asts[
                                                Int(ast_idx)
                                            ].view_syms(sp_ma)
                                            for svi in range(len(sv_ma)):
                                                ma_txt += String(
                                                    dm.arenas.interner.resolve_ref(
                                                        sv_ma[svi]
                                                    )
                                                )
                                            ma_last_txt = True
                                        else:
                                            ma_last_e = mau
                                            ma_last_txt = False
                                    if (
                                        not ma_last_txt
                                        and ma_last_e.is_valid()
                                        and ma_txt.strip().endswith(":")
                                    ):
                                        var ma_te = ma_last_e
                                        if case .unary_op(uop_m, in_m) = (
                                            dm.files.asts[Int(ast_idx)]
                                            .get_expr(ma_te)
                                            .kind
                                        ):
                                            if uop_m == AstUnaryOp.pos:
                                                ma_te = dm.files.asts[
                                                    Int(ast_idx)
                                                ].unwrap_parens(in_m)
                                        if ma_te.is_valid():
                                            if case .decl_ref(ma_tsym, _) = (
                                                dm.files.asts[Int(ast_idx)]
                                                .get_expr(ma_te)
                                                .kind
                                            ):
                                                var ma_tsym_v = ma_tsym
                                                var ma_slot = -1
                                                for gpi in range(len(g_pspecs)):
                                                    if (
                                                        g_pspecs[
                                                            gpi
                                                        ].base.name_sym
                                                        == ma_tsym_v
                                                    ):
                                                        ma_slot = gpi
                                                        break
                                                if ma_slot >= 0:
                                                    var cand_vt = TypeId.INVALID
                                                    if (
                                                        ma_slot < len(sub_exprs)
                                                        and sub_exprs[
                                                            ma_slot
                                                        ].is_valid()
                                                    ):
                                                        cand_vt = extract_type_from_pe(
                                                            dm,
                                                            sub_exprs[ma_slot],
                                                        )
                                                    if not cand_vt.is_valid():
                                                        var gpds_ma = dm.arenas.decls.decl_ids_view(
                                                            dm.arenas.decls.get_signature(
                                                                gen_gd
                                                            ).param_decls
                                                        )
                                                        var target_pd = (
                                                            gpds_ma[
                                                                ma_slot
                                                            ] if ma_slot
                                                            < len(
                                                                gpds_ma
                                                            ) else DeclId.INVALID
                                                        )
                                                        for gpi2 in range(
                                                            len(g_pspecs)
                                                        ):
                                                            if (
                                                                gpi2 == ma_slot
                                                                or gpi2
                                                                >= len(
                                                                    explicit_types
                                                                )
                                                                or not explicit_types[
                                                                    gpi2
                                                                ].is_valid()
                                                            ):
                                                                continue
                                                            var p2_c = pre_align_param(
                                                                g_pspecs[
                                                                    gpi2
                                                                ].base.type_id,
                                                                dm.arenas.types,
                                                            )
                                                            var matches_p = (
                                                                False
                                                            )
                                                            if p2_c.is_valid() and Int(
                                                                p2_c.raw
                                                            ) < Int(
                                                                dm.arenas.types.count()
                                                            ):
                                                                match dm.arenas.types.get(
                                                                    p2_c
                                                                ).kind:
                                                                    case .param_decl_type(
                                                                        pd2_m
                                                                    ):
                                                                        if (
                                                                            target_pd.is_valid()
                                                                            and pd2_m
                                                                            == target_pd
                                                                        ):
                                                                            matches_p = True
                                                                    case .param_index_type(
                                                                        0,
                                                                        pidx2_m,
                                                                    ):
                                                                        if (
                                                                            Int(
                                                                                pidx2_m
                                                                            )
                                                                            == ma_slot
                                                                        ):
                                                                            matches_p = True
                                                                    case _:
                                                                        pass
                                                            if matches_p:
                                                                cand_vt = explicit_types[
                                                                    gpi2
                                                                ]
                                                                break
                                                    if cand_vt.is_valid() and _is_concrete_value_type_ann(
                                                        dm, cand_vt
                                                    ):
                                                        mlir_attr_val_t = (
                                                            cand_vt
                                                        )
                                                        is_value_expr_init = (
                                                            True
                                                        )
                    case .if_else(_, then_e, else_e):
                        var tu_v = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            then_e
                        )
                        var eu_v = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            else_e
                        )
                        var then_is_val = False
                        var else_is_val = False
                        if tu_v.is_valid():
                            match dm.files.asts[Int(ast_idx)].get_expr(
                                tu_v
                            ).kind:
                                case (
                                    .string_lit(_, _)
                                    | .int_lit(_, _, _)
                                    | .float_lit(_)
                                    | .bool_lit(_)
                                    | .call(_, _)
                                    | .binary_op(_, _, _)
                                    | .unary_op(_, _)
                                ):
                                    then_is_val = True
                                case _:
                                    pass
                        if eu_v.is_valid():
                            match dm.files.asts[Int(ast_idx)].get_expr(
                                eu_v
                            ).kind:
                                case (
                                    .string_lit(_, _)
                                    | .int_lit(_, _, _)
                                    | .float_lit(_)
                                    | .bool_lit(_)
                                    | .call(_, _)
                                    | .binary_op(_, _, _)
                                    | .unary_op(_, _)
                                ):
                                    else_is_val = True
                                case _:
                                    pass
                        if then_is_val or else_is_val:
                            is_value_expr_init = True
                    case _:
                        pass
        var ann_is_trait_bound = False
        if cd.type_ann.is_valid():
            var tau = dm.files.asts[Int(ast_idx)].unwrap_parens(cd.type_ann)
            if tau.is_valid():
                var tauk = dm.files.asts[Int(ast_idx)].get_expr(tau).kind
                if case .binary_op(bop_ta, _, _) = tauk:
                    if bop_ta == AstBinaryOp.bit_and:
                        ann_is_trait_bound = True
                elif case .decl_ref(ta_sym, _) = tauk:
                    var tah = List[DeclId]()
                    try:
                        tah = dm.lookup_in_scope_with_wildcards(
                            diag, ge.scope, ta_sym, span
                        )
                    except:
                        pass
                    if len(tah) == 0:
                        tah = dm.lookup_prelude_symbol(diag, ta_sym)
                    for ti_a in range(len(tah)):
                        var tad = _unwrap_import_decl_for_param_inf(
                            dm, diag, solver, tah[ti_a], span
                        )
                        if (
                            dm.arenas.decls.is_valid_id(tad)
                            and dm.arenas.decls.get_entry(tad).kind
                            == DeclKind.trait_decl
                        ):
                            ann_is_trait_bound = True
                            break
        if (
            is_call_init
            or (cd.type_ann.is_valid() and not ann_is_trait_bound)
            or is_value_expr_init
        ):
            var val_t = (
                mlir_attr_val_t if mlir_attr_val_t.is_valid() else resolved_tid
            )
            if val_t.is_valid():
                if case .some(mt_in) = _is_meta_type_val(dm, val_t):
                    val_t = mt_in
                if not bound_outer_span.is_empty():
                    var sub_o = subst_outer_bound_params_in_pe_and_type(
                        gen_gd,
                        bound_outer_span,
                        ParamExprId.INVALID,
                        val_t,
                        dm,
                        diag,
                        span,
                    )
                    if sub_o[1].is_valid():
                        val_t = sub_o[1]
                val_t = resolve_type_projection_sema(
                    val_t, solver, dm, diag, span
                )
                if _is_concrete_value_type_ann(dm, val_t):
                    _record_expr(cursor, solver, expr, val_t)
                    var cvi = solver.m4.push_cvalue(
                        CValue(
                            val_t,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            Optional[PValue](
                                PValue.struct_val(val_t, SliceSpan.EMPTY)
                            ),
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi)
            var val_t_unres = (
                not val_t.is_valid()
                or val_t == dm.arenas.types.type_type()
                or val_t == dm.arenas.types.non_struct_type()
            )
            if (
                not val_t_unres
                and val_t.is_valid()
                and Int(val_t.raw) < Int(dm.arenas.types.count())
            ):
                var grt_vc = TypeId.INVALID
                var is_gen_vt = False
                if case .generator_type(_, grt_v, _) = dm.arenas.types.get(
                    pre_align_param(val_t, dm.arenas.types)
                ).kind:
                    grt_vc = grt_v
                    is_gen_vt = True
                if is_gen_vt and (
                    not grt_vc.is_valid()
                    or grt_vc == dm.arenas.types.type_type()
                    or grt_vc == dm.arenas.types.non_struct_type()
                ):
                    val_t_unres = True
            if (
                is_call_init
                and val_t_unres
                and cd.init_expr.is_valid()
                and not cd.type_ann.is_valid()
                and not ann_is_trait_bound
            ):
                # Parametric value alias initialized by a method/function call
                # (e.g. `comptime byte_length[idx: Int] = LABELS[idx].byte_length()`,
                # `Origin._get_owned_interior[name] = Origin[...]()`)
                var gpds_ev = List[DeclId]()
                var eval_sc_ev = ge.scope
                if dm.arenas.decls.has_signature(gen_gd):
                    var gsig_ev = dm.arenas.decls.get_signature(gen_gd).copy()
                    var gpds_v_ev = dm.arenas.decls.decl_ids_view(
                        gsig_ev.param_decls
                    )
                    for gpi_ev in range(len(gpds_v_ev)):
                        gpds_ev.append(gpds_v_ev[gpi_ev])
                    if gsig_ev.members_scope.is_valid():
                        eval_sc_ev = gsig_ev.members_scope
                var fdepth_ev = solver.eval_ctx.push_frame()
                if (
                    not bound_outer_span.is_empty()
                    and dm.arenas.decls.is_valid_id(ge.parent_decl)
                    and dm.arenas.decls.get_entry(ge.parent_decl).kind
                    == DeclKind.struct_decl
                ):
                    var opv_ev = dm.arenas.param_exprs._snapshot_args(
                        bound_outer_span
                    )
                    if len(opv_ev) > 0:
                        var outer_ps_ev = dm.arenas.types.intern_param_slice(
                            ImmSpan(opv_ev)
                        )
                        var outer_st_ev = dm.arenas.types.intern(
                            TypeKind.struct_type(ge.parent_decl, outer_ps_ev)
                        )
                        solver.eval_ctx.bind_local(
                            dm.arenas.interner.SYM_SELF_TYPE,
                            PValue.type_val(outer_st_ev),
                        )
                        if dm.arenas.decls.has_signature(ge.parent_decl):
                            var opds_ev = dm.arenas.decls.decl_ids_view(
                                dm.arenas.decls.get_signature(
                                    ge.parent_decl
                                ).param_decls
                            )
                            var n_ob_ev = min(len(opds_ev), len(opv_ev))
                            for obi_ev in range(n_ob_ev):
                                var ob_pe = opv_ev[obi_ev]
                                if ob_pe.is_valid() and Int(ob_pe.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    var ob_pv = PValue.symbolic_param_expr(
                                        ob_pe
                                    )
                                    if case .value(ob_v) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(ob_pe.raw)
                                        ]
                                    ):
                                        ob_pv = ob_v
                                    solver.eval_ctx.bind_decl(
                                        opds_ev[obi_ev], ob_pv
                                    )
                                    if dm.arenas.decls.is_valid_id(
                                        opds_ev[obi_ev]
                                    ):
                                        var ob_ns = dm.arenas.decls.get_entry(
                                            opds_ev[obi_ev]
                                        ).name_sym
                                        if ob_ns != 0:
                                            solver.eval_ctx.bind_local(
                                                ob_ns, ob_pv
                                            )
                var n_bind_ev = min(len(gpds_ev), len(sub_exprs))
                for bi_ev in range(n_bind_ev):
                    var bpe_ev = sub_exprs[bi_ev]
                    if bpe_ev.is_valid() and Int(bpe_ev.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        var bind_pv_ev = PValue.symbolic_param_expr(bpe_ev)
                        if case .value(bpv_ev) = dm.arenas.param_exprs.nodes[
                            Int(bpe_ev.raw)
                        ]:
                            bind_pv_ev = bpv_ev
                        solver.eval_ctx.bind_decl(gpds_ev[bi_ev], bind_pv_ev)
                        if dm.arenas.decls.is_valid_id(gpds_ev[bi_ev]):
                            var p_nsym_ev = dm.arenas.decls.get_entry(
                                gpds_ev[bi_ev]
                            ).name_sym
                            if p_nsym_ev != 0:
                                solver.eval_ctx.bind_local(
                                    p_nsym_ev, bind_pv_ev
                                )
                var sp_tok_ev = solver.eval_ctx.begin_speculative_diags()
                var ct_ev = eval_comptime_ast_expr(
                    fid,
                    ast_idx,
                    cd.init_expr,
                    eval_sc_ev,
                    dm,
                    diag,
                    solver.eval_ctx,
                    cf_ctx,
                    require_comptime=True,
                )
                var resolved_init_t: Optional[TypeId] = None
                var need_type_resolve_ev = (
                    ct_ev.kind == EvalOutcomeKind.error_poisoned
                )
                if not need_type_resolve_ev:
                    if case .symbolic_param_expr(_) = ct_ev.value:
                        need_type_resolve_ev = True
                if need_type_resolve_ev:
                    resolved_init_t = resolve_comptime_expr_type(
                        fid,
                        ast_idx,
                        cd.init_expr,
                        eval_sc_ev,
                        dm,
                        diag,
                        solver.eval_ctx,
                        cf_ctx,
                        span,
                    )
                solver.eval_ctx.discard_speculative_diags(sp_tok_ev, diag)
                solver.eval_ctx.end_speculative_diags(
                    sp_tok_ev, diag, commit=False
                )
                solver.eval_ctx.pop_frame(fdepth_ev)
                var ev_val_t = TypeId.INVALID
                var ev_pval_opt: Optional[PValue] = None
                if ct_ev.kind != EvalOutcomeKind.error_poisoned:
                    ev_pval_opt = Optional[PValue](ct_ev.value)
                    match ct_ev.value:
                        case .int_val(_, t_iv):
                            ev_val_t = t_iv
                        case .bigint_val(_, _, t_bv):
                            ev_val_t = t_bv
                        case .float_val(_, t_fv):
                            ev_val_t = t_fv
                        case .simd_val(_, t_sv):
                            ev_val_t = t_sv
                        case .struct_val(t_st, _):
                            ev_val_t = t_st
                        case .origin_val(ov_ev):
                            var om_ev = (
                                dm.arenas.origins.mutability_of(
                                    ov_ev
                                ) if ov_ev.is_valid()
                                and Int(ov_ev.raw)
                                < Int(
                                    dm.arenas.origins.count()
                                ) else OriginMutability.imm()
                            )
                            ev_val_t = dm.arenas.types.intern(
                                TypeKind.origin_type(om_ev)
                            )
                        case .enum_val(t_en, _, _):
                            ev_val_t = t_en
                        case .bool_val(_):
                            if (
                                dm.arenas.std_symbols.numeric.bool_tid.is_valid()
                            ):
                                ev_val_t = (
                                    dm.arenas.std_symbols.numeric.bool_tid
                                )
                            else:
                                var bh = dm.lookup_prelude_symbol(
                                    diag,
                                    dm.arenas.interner.intern(
                                        StdSymbols.canonical_name(
                                            StdSymbolKind.bool_type
                                        )
                                    ),
                                )
                                if len(bh) > 0:
                                    var bsd = _unwrap_import_decl_for_param_inf(
                                        dm, diag, solver, bh[0], span
                                    )
                                    if dm.arenas.decls.is_valid_id(bsd):
                                        ev_val_t = dm.arenas.types.intern(
                                            TypeKind.struct_type(
                                                bsd, SliceSpan.EMPTY
                                            )
                                        )
                        case .symbolic_param_expr(spe_ev):
                            if case .some(
                                rt_ev
                            ) = cf_ctx.exec.runtime_expr_types.find(spe_ev):
                                if rt_ev[1].is_valid():
                                    ev_val_t = rt_ev[1]
                            if (
                                not ev_val_t.is_valid()
                                and spe_ev.is_valid()
                                and Int(spe_ev.raw)
                                < len(dm.arenas.param_exprs.nodes)
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(spe_ev.raw)
                                ]:
                                    case .apply(_, _, app_rt):
                                        ev_val_t = app_rt
                                    case .param_decl_ref(_, pdr_rt):
                                        ev_val_t = pdr_rt
                                    case .param_op(_, _, pop_rt):
                                        ev_val_t = pop_rt
                                    case _:
                                        pass
                        case _:
                            pass
                if (
                    not ev_val_t.is_valid()
                    or not _is_concrete_value_type_ann(dm, ev_val_t)
                ) and resolved_init_t.__bool__():
                    ev_val_t = resolved_init_t.value()
                var is_orig_call_val_ev = False
                if is_call_init and ev_val_t.is_valid():
                    if is_origin_struct_type(dm, ev_val_t):
                        is_orig_call_val_ev = True
                    else:
                        var ev_ct_o = pre_align_param(ev_val_t, dm.arenas.types)
                        if ev_ct_o.is_valid() and Int(ev_ct_o.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .origin_type(_) = dm.arenas.types.get(
                                ev_ct_o
                            ).kind:
                                is_orig_call_val_ev = True
                if ev_val_t.is_valid() and (
                    is_orig_call_val_ev
                    or (
                        not is_origin_struct_type(dm, ev_val_t)
                        and _is_concrete_value_type_ann(dm, ev_val_t)
                    )
                ):
                    _record_expr(cursor, solver, expr, ev_val_t)
                    var cvi_ev = solver.m4.push_cvalue(
                        CValue(
                            ev_val_t,
                            OriginId.INVALID,
                            ValueCategory.pvalue,
                            True,
                            ev_pval_opt if ev_pval_opt.__bool__() else Optional[
                                PValue
                            ](PValue.struct_val(ev_val_t, SliceSpan.EMPTY)),
                        )
                    )
                    return AnyValuePayload.cvalue_idx(cvi_ev)
    return None


def finalize_generator_subscript_eval(
    gen_gd: DeclId,
    g_pspecs: List[M3FnParamSpec],
    sub_exprs_in: List[ParamExprId],
    explicit_types: List[TypeId],
    gen_bound_outer: SliceSpan,
    gen_body_pid_in: ParamExprId,
    gen_body_tid_in: TypeId,
    has_unbound: Bool,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    expr: ExprId,
    span: FileSpan,
) -> Optional[AnyValuePayload]:
    """Substitutes outer & own parameters into a generator alias body, evaluates
    and commits `reflect_query` diagnostics, resolves parametric value aliases,
    and falls back to `meta_type(resolved_tid)` for type aliases."""
    var sub_exprs = sub_exprs_in.copy()
    if len(g_pspecs) > 0 and len(sub_exprs) > 0:
        var chk_pspecs = List[M3FnParamSpec](capacity=len(g_pspecs))
        for pi_c in range(len(g_pspecs)):
            var psp_c = g_pspecs[pi_c]
            var pt_c = psp_c.base.type_id
            if pt_c.is_valid() and not gen_bound_outer.is_empty():
                var sub_pt = subst_outer_bound_params_in_pe_and_type(
                    gen_gd,
                    gen_bound_outer,
                    ParamExprId.INVALID,
                    pt_c,
                    dm,
                    diag,
                    span,
                )
                if sub_pt[1].is_valid():
                    pt_c = resolve_type_projection_sema(
                        sub_pt[1], solver, dm, diag, span
                    )
            chk_pspecs.append(
                M3FnParamSpec(
                    FnParamSpec(
                        psp_c.base.name_sym,
                        pt_c,
                        psp_c.base.convention,
                        psp_c.base.passing,
                        psp_c.base.has_default,
                        psp_c.base.default_expr,
                    ),
                    psp_c.passing_mode,
                )
            )
        var g_bnd = check_param_slot_bounds_and_types_kind(
            ImmSpan(chk_pspecs),
            ImmSpan(sub_exprs),
            ImmSpan(explicit_types),
            solver,
            dm,
            diag,
            span,
            check_inferred_val_params=False,
            enc_decl=cursor.enclosing_decl,
            enc_type=cursor.enclosing_type_decl,
            target_decl=gen_gd,
        )
        if not g_bnd[0]:
            var g_code = (
                "trait-not-implemented" if g_bnd[2]
                == CandidateFailKind.trait_bound else "type-mismatch"
            )
            var g_did = diag.emit(g_code, span, g_bnd[1])
            if cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(p3_expr_key(cursor.file_id, expr))
            return AnyValuePayload.error_val(g_did)
    for pi_o in range(min(len(g_pspecs), len(sub_exprs))):
        if not sub_exprs[pi_o].is_valid():
            continue
        if case .some(req_m) = extract_origin_mut_from_type(
            dm, g_pspecs[pi_o].base.type_id
        ):
            if not req_m:
                var pe_u = unwrap_upcast_downcast_pe(dm, sub_exprs[pi_o])
                if pe_u.is_valid() and Int(pe_u.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.origin_val(oid_in)) = (
                        dm.arenas.param_exprs.nodes[Int(pe_u.raw)]
                    ):
                        var oid_v = oid_in
                        if (
                            oid_v.is_valid()
                            and Int(oid_v.raw) < Int(dm.arenas.origins.count())
                            and dm.arenas.origins.mutability_of(oid_v)
                            == OriginMutability.mut()
                        ):
                            var imm_oid = dm.arenas.origins.intern_mut_cast(
                                oid_v, OriginMutability.imm()
                            )
                            sub_exprs[pi_o] = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.origin_val(imm_oid))
                            )
    var sub_outer = subst_outer_bound_params_in_pe_and_type(
        gen_gd,
        gen_bound_outer,
        gen_body_pid_in,
        gen_body_tid_in,
        dm,
        diag,
        span,
    )
    var gen_body_pid = sub_outer[0]
    var gen_body_tid = sub_outer[1]
    var repl = IndexParameterReplacer.partial(
        ImmSpan(sub_exprs)
    ) if has_unbound else IndexParameterReplacer.full(ImmSpan(sub_exprs))
    var gen_dmap = Dict[DeclId, ParamExprId]()
    if dm.arenas.decls.is_valid_id(gen_gd) and dm.arenas.decls.has_signature(
        gen_gd
    ):
        var gpds = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(gen_gd).param_decls
        )
        var ng = min(len(gpds), len(sub_exprs))
        for gi in range(ng):
            if gpds[gi].is_valid() and sub_exprs[gi].is_valid():
                gen_dmap[gpds[gi]] = sub_exprs[gi]
    var resolved_tid = TypeId.INVALID
    if gen_body_pid.is_valid():
        var spid = repl.replace_expr(
            gen_body_pid,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            diag,
            span,
        )
        if len(gen_dmap) > 0:
            spid = subst_decl_refs_in_pe(
                spid,
                gen_dmap,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                fold_ops=False,
                unwrap_upcast=False,
            )
        var rq_res = eval_reflect_query_in_spid(
            spid, cf_ctx, solver, dm, diag, span
        )
        if rq_res[1]:
            if cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(p3_expr_key(cursor.file_id, expr))
            return AnyValuePayload.error_val(rq_res[1].value())
        spid = rq_res[0]
        var ev_tok = solver.eval_ctx.begin_speculative_diags()
        var ev_r = eval_param_expr_with_inliner(
            spid,
            solver.eval_ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            solver.inliner,
            diag,
            span,
        )
        solver.eval_ctx.discard_speculative_diags(ev_tok, diag)
        solver.eval_ctx.end_speculative_diags(ev_tok, diag, commit=False)
        if ev_r.kind != EvalOutcomeKind.error_poisoned:
            if case .type_val(rt) = ev_r.value:
                resolved_tid = subst_gen_decl_refs_in_type(
                    rt, gen_gd, sub_exprs, dm
                )
            elif case .singleton_val(rt) = ev_r.value:
                resolved_tid = subst_gen_decl_refs_in_type(
                    rt, gen_gd, sub_exprs, dm
                )
    if (
        not resolved_tid.is_valid()
        or _needs_ast_param_type_re_eval(resolved_tid, dm)
    ) and gen_body_tid.is_valid():
        var inner_bt = gen_body_tid
        if case .some(ibt) = _is_meta_type_val(dm, inner_bt):
            inner_bt = ibt
        var rt2 = repl.replace_type(
            inner_bt,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            diag,
            span,
        )
        rt2 = subst_gen_decl_refs_in_type(rt2, gen_gd, sub_exprs, dm)
        if rt2.is_valid() and not has_unbound:
            rt2 = _fill_struct_default_ellipsis_params(rt2, dm)
            rt2 = infer_struct_leading_implicit_params_after_alias(
                rt2, solver, dm, diag, span
            )
        if rt2.is_valid() and not _needs_ast_param_type_re_eval(rt2, dm):
            resolved_tid = rt2
    if resolved_tid.is_valid():
        var rq_t = eval_reflect_queries_in_specialized_type(
            resolved_tid, cf_ctx, solver, dm, diag, span
        )
        if rq_t[1]:
            if cursor.file_id.is_valid():
                cursor.poisoned_exprs.add(p3_expr_key(cursor.file_id, expr))
            return AnyValuePayload.error_val(rq_t[1].value())
        resolved_tid = rq_t[0]
    if case .some(val_alias_av) = try_resolve_parametric_value_alias_subscript(
        gen_gd,
        g_pspecs,
        sub_exprs,
        explicit_types,
        gen_bound_outer,
        resolved_tid,
        cursor,
        cf_ctx,
        solver,
        dm,
        diag,
        expr,
        span,
    ):
        return val_alias_av
    if resolved_tid.is_valid() and not has_unbound:
        resolved_tid = _fill_struct_default_ellipsis_params(resolved_tid, dm)
        resolved_tid = infer_struct_leading_implicit_params_after_alias(
            resolved_tid, solver, dm, diag, span
        )
    if resolved_tid.is_valid() and not _needs_ast_param_type_re_eval(
        resolved_tid, dm
    ):
        if has_unbound:
            resolved_tid = _fill_struct_default_ellipsis_params(
                resolved_tid, dm
            )
            resolved_tid = infer_struct_leading_implicit_params_after_alias(
                resolved_tid, solver, dm, diag, span
            )
        # Preserve concrete origin mutability and wildcard `_` origin from
        # aliases like `MutPointer[T, _]` / `MutSpan[T, _]` / `ImmSpan[T, _]`
        # when the user supplies `_` for the alias's `MutOrigin` / `ImmOrigin`
        # parameter (`motoml:569`, `T4A-R3 #3c`, `t4b6b_wild_span_pos`).
        var alias_orig_mut = Optional[Bool](None)
        var alias_orig_unbound = False
        for gpi in range(len(g_pspecs)):
            if case .some(gm_b) = extract_origin_mut_from_type(
                dm, g_pspecs[gpi].base.type_id
            ):
                alias_orig_mut = gm_b
                if (
                    has_unbound
                    and gpi < len(sub_exprs)
                    and not sub_exprs[gpi].is_valid()
                ):
                    alias_orig_unbound = True
                break
        if alias_orig_mut:
            var rct_m = pre_align_param(resolved_tid, dm.arenas.types)
            if rct_m.is_valid() and Int(rct_m.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(rsd_m, rpsp_m) = dm.arenas.types.get(
                    rct_m
                ).kind:
                    var rsd_mc = rsd_m
                    var rpsp_mc = rpsp_m
                    var rsd_mu = unwrap_import_decl_fast(dm, rsd_mc)
                    if (
                        dm.arenas.decls.is_valid_id(rsd_mu)
                        and dm.arenas.decls.has_signature(rsd_mu)
                        and not rpsp_mc.is_empty()
                    ):
                        var rsm_pv = struct_param_specs_snap(dm, rsd_mu)
                        var rpv_v = dm.arenas.types.param_slice_view(rpsp_mc)
                        if len(rsm_pv) > 0 and len(rpv_v) == len(rsm_pv):
                            var npv_m = List[ParamExprId](capacity=len(rpv_v))
                            for ri_m in range(len(rpv_v)):
                                npv_m.append(rpv_v[ri_m])
                            var patched_m = False
                            if rsm_pv[
                                0
                            ].passing == PassingKind.infer_only and "mut" in dm.arenas.interner.resolve_ref(
                                rsm_pv[0].name_sym
                            ):
                                var rpv0 = unwrap_upcast_downcast_pe(
                                    dm, npv_m[0]
                                )
                                var need_mut_fill = False
                                if alias_orig_unbound:
                                    if not extract_bool_from_pe(dm, rpv0):
                                        need_mut_fill = True
                                elif rpv0.is_valid() and Int(rpv0.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .value(.ellipsis_val()) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(rpv0.raw)
                                        ]
                                    ):
                                        need_mut_fill = True
                                if need_mut_fill:
                                    npv_m[0] = dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.bool_val(
                                                alias_orig_mut.value()
                                            )
                                        )
                                    )
                                    patched_m = True
                            if alias_orig_unbound:
                                var ell_pe_m = dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(PValue.ellipsis_val())
                                )
                                for oi_m in range(len(rsm_pv)):
                                    var opt_m = pre_align_param(
                                        rsm_pv[oi_m].type_id, dm.arenas.types
                                    )
                                    var is_orig_slot_m = False
                                    if opt_m.is_valid() and Int(
                                        opt_m.raw
                                    ) < Int(dm.arenas.types.count()):
                                        match dm.arenas.types.get(opt_m).kind:
                                            case (
                                                .origin_type(_)
                                                | .origin_set_type()
                                            ):
                                                is_orig_slot_m = True
                                            case _:
                                                is_orig_slot_m = (
                                                    is_origin_struct_type(
                                                        dm, opt_m
                                                    )
                                                )
                                    if (
                                        is_orig_slot_m
                                        and npv_m[oi_m] != ell_pe_m
                                    ):
                                        npv_m[oi_m] = ell_pe_m
                                        patched_m = True
                            if patched_m:
                                resolved_tid = dm.arenas.types.intern(
                                    TypeKind.struct_type(
                                        rsd_mc,
                                        dm.arenas.types.intern_param_slice(
                                            ImmSpan(npv_m)
                                        ),
                                    )
                                )
        var mt_res = dm.arenas.types.make_meta_type(resolved_tid)
        _record_expr(cursor, solver, expr, mt_res)
        var cvi = solver.m4.push_cvalue(
            CValue(
                mt_res,
                OriginId.INVALID,
                ValueCategory.pvalue,
                True,
                Optional[PValue](PValue.type_val(resolved_tid)),
            )
        )
        return AnyValuePayload.cvalue_idx(cvi)
    return None


def eval_generator_ast_default_pe(
    gen_gd: DeclId,
    pi: Int,
    g_pspecs: List[M3FnParamSpec],
    sub_exprs: List[ParamExprId],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> ParamExprId:
    """Evaluates an unlowered/symbolic Mojo-source default parameter expression
    on a generic alias (e.g. `Engine = DefaultEngine[element_width=1]`,
    `address_space: AddressSpace = .GENERIC`,
    `linear_idx_type = _get_index_type[LayoutType](address_space)`) in a
    speculative `EvalContext` with prior `sub_exprs[0..pi-1]` bound."""
    if not dm.arenas.decls.is_valid_id(gen_gd) or pi < 0 or pi >= len(g_pspecs):
        return ParamExprId.INVALID
    var ge = dm.arenas.decls.get_entry(gen_gd).copy()
    if ge.source_kind != DeclOriginSource.mojo_source:
        return ParamExprId.INVALID
    var ref_opt = dm.decl_ast_ref.find(gen_gd)
    if not ref_opt:
        return ParamExprId.INVALID
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return ParamExprId.INVALID
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return ParamExprId.INVALID
    var def_expr = ExprId.INVALID
    match dm.files.asts[Int(ast_idx)].get_stmt(sid).kind:
        case .comptime_decl(cd_i):
            var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_i)
            var pv = dm.files.asts[Int(ast_idx)].view_params(cd.params)
            if pi < len(pv) and pv[pi].default_expr.is_valid():
                def_expr = pv[pi].default_expr
        case .type_decl(td_i):
            var td = dm.files.asts[Int(ast_idx)].get_type_decl(td_i)
            var pv = dm.files.asts[Int(ast_idx)].view_params(td.params)
            if pi < len(pv) and pv[pi].default_expr.is_valid():
                def_expr = pv[pi].default_expr
        case _:
            return ParamExprId.INVALID
    if not def_expr.is_valid():
        return ParamExprId.INVALID
    var def_u = dm.files.asts[Int(ast_idx)].unwrap_parens(def_expr)
    if def_u.is_valid():
        if case .inferred_attr_ref(msym_d, _) = (
            dm.files.asts[Int(ast_idx)].get_expr(def_u).kind
        ):
            var msym_dv = msym_d
            var pt_c = pre_align_param(
                g_pspecs[pi].base.type_id, dm.arenas.types
            )
            if pt_c.is_valid() and Int(pt_c.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(psd_r, _) = dm.arenas.types.get(pt_c).kind:
                    var psd_rv = psd_r
                    var psd = unwrap_import_decl_fast(dm, psd_rv)
                    if dm.arenas.decls.is_valid_id(psd):
                        if not dm.arenas.decls.has_signature(
                            psd
                        ) and not dm.active_decls.contains(psd):
                            try:
                                _ = solver.materialize_decl_sig(
                                    dm, diag, psd, span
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
                                    var md_d = unwrap_import_decl_fast(
                                        dm, mhits[0]
                                    )
                                    if dm.arenas.decls.is_valid_id(md_d):
                                        if (
                                            dm.arenas.decls.get_entry(md_d).kind
                                            == DeclKind.alias_decl
                                        ):
                                            if not dm.arenas.decls.has_body(
                                                md_d
                                            ) and not dm.active_decls.contains(
                                                md_d
                                            ):
                                                try:
                                                    _ = dm.materialize_decl_body(
                                                        diag, md_d, span
                                                    )
                                                except:
                                                    pass
                                            if dm.arenas.decls.has_body(md_d):
                                                if case .some(cv_m) = (
                                                    dm.arenas.decls.get_body(
                                                        md_d
                                                    ).comptime_value
                                                ):
                                                    var cv_m_v = cv_m
                                                    return safe_intern_pvalue(
                                                        dm, diag, cv_m_v, span
                                                    )
                                            return dm.arenas.param_exprs.intern(
                                                ParamExprNode.param_decl_ref(
                                                    md_d, pt_c
                                                )
                                            )
                                        elif (
                                            dm.arenas.decls.get_entry(md_d).kind
                                            == DeclKind.enum_case_decl
                                        ):
                                            return safe_intern_pvalue(
                                                dm,
                                                diag,
                                                PValue.enum_val(
                                                    pt_c, 0, SliceSpan.EMPTY
                                                ),
                                                span,
                                            )
    var def_scope = ge.scope
    if dm.arenas.decls.has_signature(gen_gd):
        var ms = dm.arenas.decls.get_signature(gen_gd).members_scope
        if ms.is_valid():
            def_scope = ms
    var pdecls = List[DeclId]()
    if dm.arenas.decls.has_signature(gen_gd):
        var pdv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(gen_gd).param_decls
        )
        for j in range(len(pdv)):
            pdecls.append(pdv[j])
    var tmp_ctx = EvalContext(
        EvalBudget.default_checker(), WhereAssumptionSet.empty()
    )
    var tmp_cf = ComptimeCFContext(
        DefinesTable(), _get_host_target_descriptor()
    )
    var sp_tok = tmp_ctx.begin_speculative_diags()
    var af = tmp_ctx.push_frame()
    var nb = min(pi, len(sub_exprs))
    for j in range(nb):
        if not sub_exprs[j].is_valid():
            continue
        var ev_j = eval_param_expr_with_inliner(
            sub_exprs[j],
            tmp_ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            tmp_cf.memo.inliner,
            diag,
            span,
            emit_div_zero_error=False,
        )
        var bv = (
            ev_j.value if ev_j.kind
            != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                sub_exprs[j]
            )
        )
        if j < len(pdecls) and pdecls[j].is_valid():
            tmp_ctx.bind_decl(pdecls[j], bv)
        if j < len(g_pspecs) and g_pspecs[j].base.name_sym != 0:
            tmp_ctx.bind_local(g_pspecs[j].base.name_sym, bv)
    var sv_hdr_g = dm.active_struct_header_decl
    if (
        ge.kind == DeclKind.struct_decl
        or ge.kind == DeclKind.enum_decl
        or ge.kind == DeclKind.union_decl
    ):
        dm.active_struct_header_decl = gen_gd
    var ev_d = eval_comptime_ast_expr(
        fid,
        ast_idx,
        def_expr,
        def_scope,
        dm,
        diag,
        tmp_ctx,
        tmp_cf,
        require_comptime=True,
    )
    dm.active_struct_header_decl = sv_hdr_g
    tmp_ctx.pop_frame(af)
    tmp_ctx.discard_speculative_diags(sp_tok, diag)
    tmp_ctx.end_speculative_diags(sp_tok, diag, commit=False)
    if (
        ev_d.kind != EvalOutcomeKind.error_poisoned
        and tmp_cf.exec.next_opaque_fallback_id == 0
    ):
        match ev_d.value:
            case .none_val() | .error_pval(_) | .ellipsis_val():
                return ParamExprId.INVALID
            case .type_val(tv_d):
                if (
                    not tv_d.is_valid()
                    or dm.arenas.types.is_error_type(tv_d)
                    or tv_d == dm.arenas.types.type_type()
                ):
                    return ParamExprId.INVALID
                return safe_intern_pvalue(dm, diag, ev_d.value, span)
            case .struct_val(sv_t_d, sv_f_d):
                var sv_tc_d = pre_align_param(sv_t_d, dm.arenas.types)
                if (
                    sv_f_d.is_empty()
                    and sv_tc_d.is_valid()
                    and Int(sv_tc_d.raw) < Int(dm.arenas.types.count())
                ):
                    if case .struct_type(sv_sd_d, sv_psp_d) = (
                        dm.arenas.types.get(sv_tc_d).kind
                    ):
                        if (
                            sv_psp_d.is_empty()
                            and dm.arenas.std_symbols.is_kind(
                                unwrap_import_decl_fast(dm, sv_sd_d),
                                StdSymbolKind.compilation_target,
                            )
                        ):
                            return ParamExprId.INVALID
                return safe_intern_pvalue(dm, diag, ev_d.value, span)
            case _:
                return safe_intern_pvalue(dm, diag, ev_d.value, span)
    return ParamExprId.INVALID


def infer_struct_leading_implicit_params_after_alias(
    tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    """After substituting a generic alias body like `ImmTileTensor` /
    `MutTileTensor` -> `TileTensor[ell, dtype, LayoutType, origin, ...]`,
    infers any remaining unresolved `infer_only` slots (e.g. `mut: Bool` from
    `origin: Origin[mut=mut]`)."""
    var tid_in = infer_struct_leading_origin_mut_pe(tid, dm)
    var ct = pre_align_param(tid_in, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid_in
    var sd_raw: DeclId
    var pspan: SliceSpan
    if case .struct_type(sd_v, ps_v) = dm.arenas.types.get(ct).kind:
        sd_raw = sd_v
        pspan = ps_v
    else:
        return tid_in
    var sd = unwrap_import_decl_fast(dm, sd_raw)
    if not dm.arenas.decls.is_valid_id(sd) or pspan.is_empty():
        return tid_in
    var c_pspecs = _unpack_struct_param_specs(dm, sd)
    var pv_s = dm.arenas.types.param_slice_view(pspan)
    if len(c_pspecs) == 0 or len(c_pspecs) != len(pv_s):
        return tid_in
    var pv = List[ParamExprId](capacity=len(pv_s))
    for i in range(len(pv_s)):
        pv.append(pv_s[i])
    var subs = List[ParamExprId](capacity=len(c_pspecs))
    var needs_inf = False
    for i in range(len(c_pspecs)):
        var is_inf_slot = (
            c_pspecs[i].passing_mode == ParamPassingMode.infer_only
        )
        var cur_pe = pv[i]
        var is_unres_inf = False
        if is_inf_slot:
            if not cur_pe.is_valid():
                is_unres_inf = True
            elif Int(cur_pe.raw) < len(dm.arenas.param_exprs.nodes):
                match dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]:
                    case (
                        .value(.ellipsis_val())
                        | .param_index_ref(_, _, _)
                        | .param_decl_ref(_, _)
                    ):
                        is_unres_inf = True
                    case _:
                        pass
        if is_unres_inf:
            subs.append(ParamExprId.INVALID)
            needs_inf = True
        else:
            subs.append(cur_pe)
    if not needs_inf:
        return tid_in
    var empty_ts = List[TypeId]()
    infer_dependent_implicit_params_from_bound_ops(
        sd, c_pspecs, subs, empty_ts, solver, dm, diag, span
    )
    var changed = False
    for i in range(len(c_pspecs)):
        if subs[i].is_valid() and subs[i] != pv[i]:
            pv[i] = subs[i]
            changed = True
    if not changed:
        return tid_in
    return dm.arenas.types.intern(
        TypeKind.struct_type(
            sd, dm.arenas.types.intern_param_slice(ImmSpan(pv))
        )
    )
