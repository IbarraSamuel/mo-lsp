"""Phase 4 DAG unary/binary/if/sequence/fn-type step handlers."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
)
from std.memory import bitcast
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclKind
from mo_check.ir.ids import (
    FileSpan,
    ParamExprId,
    SliceSpan,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.std_symbols import StdSymbolKind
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
from mo_check.ir.types import (
    TypeKind,
    kgen_dtype_byte_size,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstUnaryOp,
)
from .assumptions import (
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    prove_bool_expr,
)
from .stage1_fold import (
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
    unify_types,
)
from .comptime_core import (
    ComptimeCFContext,
    ComptimeEvalDispatch,
    _eval_comptime_bit_and_traits,
    _infer_pvalue_type_id,
    _lookup_std_decl_by_name,
    _type_id_is_concrete,
    _unwrap_dtype_from_param_expr,
    _unwrap_import_decl,
    is_unsigned_int_tid_ct,
)
from .comptime_params_where import _is_pop_float_literal_type
from .comptime_type_resolve import _unwrap_std_float_literal_pvalue
from .comptime_param_lists import (
    _pvalues_equal_for_comptime,
    _unwrap_param_list_pvalue,
)
from .comptime_mat_scan import _scan_comptime_cond_for_runtime_value
from .comptime_ast_leaf_calls import (
    _advance_fn_type_dag_idx,
    _eval_comptime_ast_expr_fallback,
    _finish_fn_type_dag_from_vals,
)
from .comptime_dag_ctrl import (
    _AstDagFrame,
    _AstDagFrameKind,
    _unwrap_import_decl_fast_dag,
    _unwind_ast_dag_stack,
)


def _fixed_shift_bitwidth_ct(
    dm: DeclMaterializer, tid: TypeId
) -> Tuple[Int64, String]:
    """Returns `(bitwidth, type_label)` for fixed-width integral types in comptime AST eval (`#6545`).
    Returns `(0, "")` for arbitrary-precision `IntLiteral` or unknown/symbolic types.
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return (Int64(0), String(""))
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return (Int64(0), String(""))
    match dm.arenas.types.get(ct).kind:
        case .pop_int_literal_type():
            return (Int64(0), String(""))
        case .mlir_int_type(bits, is_signed):
            if bits > 1:
                var lbl = String("si" if is_signed else "ui", String(bits))
                return (Int64(bits), String("scalar<", lbl, ">"))
        case .simd_type(dt_pe, _):
            if case .some(dt) = _unwrap_dtype_from_param_expr(dt_pe, dm):
                if dt == 3 or dt == 4 or (dt >= 134 and dt <= 145):
                    if case .some(bsz) = kgen_dtype_byte_size(dt):
                        return (bsz * 8, String("SIMD"))
        case .struct_type(sd_r, pspan):
            var sd = _unwrap_import_decl_fast_dag(dm, sd_r)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if sk != StdSymbolKind.none:
                var nm = String(
                    dm.arenas.interner.resolve_ref(
                        dm.arenas.decls.get_entry(sd).name_sym
                    )
                )
                match sk:
                    case .int_literal:
                        return (Int64(0), String(""))
                    case .int_type | .uint_type | .int64 | .uint64:
                        return (Int64(64), nm)
                    case .int8 | .uint8:
                        return (Int64(8), nm)
                    case .int16 | .uint16:
                        return (Int64(16), nm)
                    case .int32 | .uint32:
                        return (Int64(32), nm)
                    case .int128 | .uint128:
                        return (Int64(128), nm)
                    case .int256 | .uint256:
                        return (Int64(256), nm)
                    case .simd | .scalar:
                        var pv = dm.arenas.types.param_slice_view(pspan)
                        if len(pv) >= 1 and pv[0].is_valid():
                            if case .some(dt) = _unwrap_dtype_from_param_expr(
                                pv[0], dm
                            ):
                                if (
                                    dt == 3
                                    or dt == 4
                                    or (dt >= 134 and dt <= 145)
                                ):
                                    if case .some(bsz) = kgen_dtype_byte_size(
                                        dt
                                    ):
                                        return (bsz * 8, nm)
                    case _:
                        pass
        case _:
            pass
    return (Int64(0), String(""))


def _checked_int_pow_ct(base: Int64, exp: Int64) -> Optional[Int64]:
    if exp < 0:
        return None
    if exp == 0:
        return Int64(1)
    var acc: Int64 = 1
    var b = base
    var e = exp
    while e > 0:
        if (e & 1) != 0:
            if case .some(p) = _checked_mul(acc, b):
                acc = p
            else:
                return None
        e >>= 1
        if e > 0:
            if case .some(b2) = _checked_mul(b, b):
                b = b2
            else:
                return None
    return acc


@inline(.never)
def _dag_step_fn_type_or_seq[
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
    early_ret = True
    var k = frame.kind
    match k:
        case .fn_type_collect:
            var er = last_res.copy()
            if er.kind == EvalOutcomeKind.error_poisoned:
                if frame.saved_int >= 0:
                    ctx.pop_frame(frame.saved_int)
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return er^
            frame.vals.append(er.value)
            var bsym_c = frame.kws[frame.idx]
            if bsym_c != 0 and bsym_c != StringInterner.SYM_WILDCARD:
                ctx.bind_local(
                    bsym_c,
                    PValue.type_val(dm.arenas.types.type_type()) if frame.bools[
                        frame.idx
                    ] else PValue.none_val(),
                )
            var next_fi = _advance_fn_type_dag_idx(
                frame.idx + 1,
                frame.exprs,
                frame.kws,
                frame.bools,
                frame.vals,
                dm,
                ctx,
            )
            if next_fi >= len(frame.exprs):
                if frame.saved_int >= 0:
                    ctx.pop_frame(frame.saved_int)
                last_res = _finish_fn_type_dag_from_vals(
                    frame.file_id,
                    frame.ast_idx,
                    frame.scope,
                    frame.sym,
                    frame.vals,
                    dm,
                    diag,
                )
            else:
                frame.idx = next_fi
                var next_fe = frame.exprs[next_fi]
                var f_fid = frame.file_id
                var f_aidx = frame.ast_idx
                var f_sc = frame.scope
                var f_rq = frame.require_comptime
                var f_un = frame.is_unevaluated
                stack.append(frame^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_fid,
                        f_aidx,
                        next_fe,
                        f_sc,
                        require_comptime=f_rq,
                        is_unevaluated=f_un,
                    )
                )

        case .seq_lit_collect:
            var er = last_res.copy()
            if er.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return er^
            frame.pes.append(
                _pvalue_to_param_expr(dm.arenas.param_exprs, er.value)
            )
            frame.types.append(_infer_pvalue_type_id(er.value, dm, cf_ctx))
            var next_idx = frame.idx + 1
            if next_idx < len(frame.exprs):
                var next_e = frame.exprs[next_idx]
                var f_id = frame.file_id
                var a_idx = frame.ast_idx
                var f_scope = frame.scope
                var f_req = frame.require_comptime
                var f_uneval = frame.is_unevaluated
                frame.idx = next_idx
                stack.append(frame^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id, a_idx, next_e, f_scope, f_req, f_uneval
                    )
                )
            elif not frame.saved_bool:
                var tup_tid = dm.arenas.types.intern(
                    TypeKind.tuple_type(
                        dm.arenas.types.intern_type_slice(ImmSpan(frame.types))
                    )
                )
                last_res = EvalResult.ok(
                    PValue.param_list_val(
                        tup_tid,
                        dm.arenas.param_exprs.push_args(ImmSpan(frame.pes)),
                    )
                )
            else:
                var elem0_tid = (
                    frame.types[0] if len(frame.types)
                    > 0 else dm.arenas.types.type_type()
                )
                var sz_pe = dm.arenas.param_exprs.make_int(
                    Int64(len(frame.pes)), int_tid
                )
                var arr_tid: TypeId
                if case .some(arr_decl) = _lookup_std_decl_by_name(
                    "Array", frame.scope, dm, diag, frame.eff_site
                ):
                    var elem0_pe = dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.type_val(elem0_tid))
                    )
                    var arr_args: List[ParamExprId] = [elem0_pe, sz_pe]
                    arr_tid = dm.arenas.types.intern(
                        TypeKind.struct_type(
                            arr_decl,
                            dm.arenas.types.intern_param_slice(
                                ImmSpan(arr_args)
                            ),
                        )
                    )
                else:
                    arr_tid = dm.arenas.types.intern(
                        TypeKind.pop_array_type(sz_pe, elem0_tid)
                    )
                last_res = EvalResult.ok(
                    PValue.param_list_val(
                        arr_tid,
                        dm.arenas.param_exprs.push_args(ImmSpan(frame.pes)),
                    )
                )

        case .restore_in_comptime:
            cf_ctx.exec.in_comptime_expr = frame.saved_bool

        case _:
            pass
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_unary_finish[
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
    early_ret = True
    var ir = last_res.copy()
    if ir.kind == EvalOutcomeKind.error_poisoned:
        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
        return ir^
    var handled = False
    if frame.uop == AstUnaryOp.neg:
        if case .int_val(iv, it) = ir.value:
            if case .some(nv) = _checked_neg(iv):
                last_res = EvalResult.ok(PValue.int_val(nv, it))
                handled = True
        elif case .float_val(fbits, ftid) = ir.value:
            var fv = -bitcast[.float64](fbits)
            last_res = EvalResult.ok(
                PValue.float_val(bitcast[.uint64](fv), ftid)
            )
            handled = True
        elif case .some(fl_u) = _unwrap_std_float_literal_pvalue(
            ir.value, dm, diag, ctx, cf_ctx, frame.eff_site
        ):
            var fv = -bitcast[.float64](fl_u[0])
            last_res = EvalResult.ok(
                PValue.float_val(bitcast[.uint64](fv), fl_u[1])
            )
            handled = True
    elif frame.uop == AstUnaryOp.pos or frame.uop == AstUnaryOp.transfer_caret:
        last_res = ir^
        handled = True
    elif frame.uop == AstUnaryOp.bool_not:
        var bv = prove_bool_expr(
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            ir.value,
        )
        if bv == TriBool.yes:
            last_res = EvalResult.ok(PValue.bool_val(False))
            handled = True
        elif bv == TriBool.no:
            last_res = EvalResult.ok(PValue.bool_val(True))
            handled = True
        else:
            var ipe = _pvalue_to_param_expr(dm.arenas.param_exprs, ir.value)
            var args: List[ParamExprId] = [ipe]
            var np = dm.arenas.param_exprs.fold_param_op(
                ParamOpCode.logical_not,
                dm.arenas.param_exprs.push_args(ImmSpan(args)),
                dm.arenas.types.intern(TypeKind.mlir_int_type(1, False)),
            )
            last_res = EvalResult.ok(PValue.symbolic_param_expr(np))
            handled = True
    elif frame.uop == AstUnaryOp.invert:
        if case .int_val(iv, it) = ir.value:
            last_res = EvalResult.ok(PValue.int_val(iv ^ Int64(-1), it))
            handled = True
        elif case .bool_val(bv_inv) = ir.value:
            last_res = EvalResult.ok(PValue.bool_val(not bv_inv))
            handled = True
        else:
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
                last_res = EvalResult.ok(pv_inv)
            else:
                last_res = EvalResult.ok(PValue.symbolic_param_expr(np))
            handled = True
    elif frame.uop == AstUnaryOp.unpack_star:
        if case .some(pl_unw) = _unwrap_param_list_pvalue(ir.value, dm, cf_ctx):
            if case .param_list_val(_, _) = pl_unw[0]:
                last_res = EvalResult.ok(pl_unw[0])
                handled = True
        if not handled:
            var ipe_u = _pvalue_to_param_expr(dm.arenas.param_exprs, ir.value)
            last_res = EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.intern(ParamExprNode.unpacked(ipe_u))
                )
            )
            handled = True
    if not handled:
        last_res = _eval_comptime_ast_expr_fallback[H](
            frame.file_id,
            frame.ast_idx,
            frame.expr_id,
            frame.scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            frame.eff_site,
            frame.require_comptime,
        )
        if last_res.kind == EvalOutcomeKind.error_poisoned:
            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
            return last_res.copy()

    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_bin_assign_and_bool[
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
        case .bin_assign_finish:
            var rr = last_res.copy()
            if rr.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return rr^
            var lu = dm.files.asts[Int(frame.ast_idx)].unwrap_parens(
                frame.expr_id
            )
            if lu.is_valid():
                if case .decl_ref(lsym, _) = (
                    dm.files.asts[Int(frame.ast_idx)].get_expr(lu).kind
                ):
                    ctx.update_local(lsym, rr.value)
            last_res = rr^

        case .bin_aug_after_lhs:
            var lr = last_res.copy()
            if lr.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return lr^
            var bf = _AstDagFrame(_AstDagFrameKind.bin_aug_after_rhs)
            bf.ast_idx = frame.ast_idx
            bf.expr_id = frame.expr_id
            bf.bop = frame.bop
            bf.saved_val = lr.value
            var rhs_e = frame.expr_id_2
            var f_id = frame.file_id
            var a_idx = frame.ast_idx
            var f_scope = frame.scope
            var f_req = frame.require_comptime
            var f_uneval = frame.is_unevaluated
            stack.append(bf^)
            stack.append(
                _AstDagFrame.eval_expr(
                    f_id, a_idx, rhs_e, f_scope, f_req, f_uneval
                )
            )

        case .bin_aug_after_rhs:
            var rr = last_res.copy()
            if rr.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return rr^
            var new_val = rr.value
            if case .int_val(la, ltid) = frame.saved_val:
                if case .int_val(rb, _) = rr.value:
                    if frame.bop == AstBinaryOp.aug_add:
                        if case .some(v) = _checked_add(la, rb):
                            new_val = PValue.int_val(v, ltid)
                    elif frame.bop == AstBinaryOp.aug_sub:
                        if case .some(v) = _checked_sub(la, rb):
                            new_val = PValue.int_val(v, ltid)
                    elif frame.bop == AstBinaryOp.aug_mul:
                        if case .some(v) = _checked_mul(la, rb):
                            new_val = PValue.int_val(v, ltid)
                    elif frame.bop == AstBinaryOp.aug_floor_div:
                        if case .some(v) = _checked_floordiv(la, rb):
                            new_val = PValue.int_val(v, ltid)
                    elif frame.bop == AstBinaryOp.aug_mod:
                        if case .some(v) = _checked_mod(la, rb):
                            new_val = PValue.int_val(v, ltid)
            var lu = dm.files.asts[Int(frame.ast_idx)].unwrap_parens(
                frame.expr_id
            )
            if lu.is_valid():
                if case .decl_ref(lsym, _) = (
                    dm.files.asts[Int(frame.ast_idx)].get_expr(lu).kind
                ):
                    ctx.update_local(lsym, new_val)
            last_res = EvalResult.ok(new_val)

        case .bin_bool_after_lhs:
            var lr = last_res.copy()
            if lr.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return lr^
            var is_and = frame.saved_bool
            var lv = prove_bool_expr(
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                lr.value,
            )
            if is_and and lv == TriBool.no:
                if frame.require_comptime and not frame.is_unevaluated:
                    var rchk = _scan_comptime_cond_for_runtime_value[H](
                        frame.file_id,
                        frame.ast_idx,
                        frame.expr_id,
                        frame.scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        frame.eff_site,
                    )
                    if rchk:
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return EvalResult.failed(rchk.value())
                last_res = EvalResult.ok(PValue.bool_val(False))
            elif (not is_and) and lv == TriBool.yes:
                if frame.require_comptime and not frame.is_unevaluated:
                    var rchk = _scan_comptime_cond_for_runtime_value[H](
                        frame.file_id,
                        frame.ast_idx,
                        frame.expr_id,
                        frame.scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        frame.eff_site,
                    )
                    if rchk:
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return EvalResult.failed(rchk.value())
                last_res = EvalResult.ok(PValue.bool_val(True))
            elif (is_and and lv == TriBool.yes) or (
                (not is_and) and lv == TriBool.no
            ):
                stack.append(
                    _AstDagFrame.eval_expr(
                        frame.file_id,
                        frame.ast_idx,
                        frame.expr_id,
                        frame.scope,
                        frame.require_comptime,
                        frame.is_unevaluated,
                    )
                )
            else:
                var lhs_pe = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, lr.value
                )
                var scope_guard = ctx.push_assumption_scope()
                ctx.assumptions.push_cond_assumptions(
                    lhs_pe,
                    dm.arenas.param_exprs,
                    dm.arenas.traits,
                    invert=(not is_and),
                )
                var bf = _AstDagFrame(_AstDagFrameKind.bin_bool_after_rhs)
                bf.saved_bool = is_and
                bf.saved_u64 = UInt64(lhs_pe.raw)
                bf.assump_guard = scope_guard
                var rhs_e = frame.expr_id
                var f_id = frame.file_id
                var a_idx = frame.ast_idx
                var f_scope = frame.scope
                var f_req = frame.require_comptime
                var f_uneval = frame.is_unevaluated
                stack.append(bf^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id, a_idx, rhs_e, f_scope, f_req, f_uneval
                    )
                )

        case .bin_bool_after_rhs:
            ctx.pop_assumption_scope(frame.assump_guard)
            var rr = last_res.copy()
            if rr.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return rr^
            var lhs_pe = ParamExprId(UInt32(frame.saved_u64))
            var rhs_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, rr.value)
            var op_args: List[ParamExprId] = [lhs_pe, rhs_pe]
            var bool_tid = dm.arenas.types.intern(
                TypeKind.mlir_int_type(1, False)
            )
            var res_pe = dm.arenas.param_exprs.fold_param_op(
                ParamOpCode.logical_and if frame.saved_bool else ParamOpCode.logical_or,
                dm.arenas.param_exprs.push_args(ImmSpan(op_args)),
                bool_tid,
            )
            last_res = EvalResult.ok(PValue.symbolic_param_expr(res_pe))

        case _:
            pass
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_bin_after_lhs[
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
    var lr = last_res.copy()
    if lr.kind == EvalOutcomeKind.error_poisoned:
        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
        return lr^
    var bf = _AstDagFrame(_AstDagFrameKind.bin_after_rhs)
    bf.file_id = frame.file_id
    bf.ast_idx = frame.ast_idx
    bf.expr_id = frame.expr_id
    bf.scope = frame.scope
    bf.eff_site = frame.eff_site
    bf.require_comptime = frame.require_comptime
    bf.is_unevaluated = frame.is_unevaluated
    bf.bop = frame.bop
    bf.saved_val = lr.value
    var rhs_e = frame.expr_id_2
    var f_id = frame.file_id
    var a_idx = frame.ast_idx
    var f_scope = frame.scope
    var f_req = frame.require_comptime
    var f_uneval = frame.is_unevaluated
    var resolved_rhs_ia: Optional[EvalResult] = None
    if (
        (frame.bop == AstBinaryOp.cmp_eq or frame.bop == AstBinaryOp.cmp_ne)
        and rhs_e.is_valid()
        and Int(a_idx) < len(dm.files.asts)
    ):
        var ru_b = dm.files.asts[Int(a_idx)].unwrap_parens(rhs_e)
        if ru_b.is_valid():
            if case .inferred_attr_ref(msym_b, _) = (
                dm.files.asts[Int(a_idx)].get_expr(ru_b).kind
            ):
                var msym_bv: UInt32 = msym_b
                var lhs_ia_tid = TypeId.INVALID
                match lr.value:
                    case .struct_val(sv_t, _) | .enum_val(sv_t, _, _):
                        lhs_ia_tid = sv_t
                    case .symbolic_param_expr(spe_b):
                        if spe_b.is_valid() and Int(spe_b.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(spe_b.raw)]:
                                case .param_decl_ref(lpd_b, lpt_b):
                                    lhs_ia_tid = lpt_b
                                    if (
                                        not lhs_ia_tid.is_valid()
                                        and dm.arenas.decls.is_valid_id(lpd_b)
                                        and dm.arenas.decls.has_signature(lpd_b)
                                    ):
                                        lhs_ia_tid = (
                                            dm.arenas.decls.get_signature(
                                                lpd_b
                                            ).type_id
                                        )
                                case .param_index_ref(
                                    _, _, lpt_b
                                ) | .struct_extract_named(_, _, lpt_b):
                                    lhs_ia_tid = lpt_b
                                case _:
                                    pass
                    case _:
                        pass
                if lhs_ia_tid.is_valid():
                    var ltc_b = dm.arenas.types.resolve_canonical(lhs_ia_tid)
                    if ltc_b.is_valid() and Int(ltc_b.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(lsd_r, _) = (
                            dm.arenas.types.get(ltc_b).kind
                        ):
                            var lsd_b = _unwrap_import_decl(
                                dm, diag, lsd_r, frame.eff_site
                            )
                            if dm.arenas.decls.is_valid_id(lsd_b):
                                if not dm.arenas.decls.has_signature(
                                    lsd_b
                                ) and not dm.active_decls.contains(lsd_b):
                                    try:
                                        _ = dm.resolve_decl_signature(
                                            diag,
                                            lsd_b,
                                            frame.eff_site,
                                        )
                                    except:
                                        pass
                                if dm.arenas.decls.has_signature(lsd_b):
                                    var lmsc = dm.arenas.decls.get_signature(
                                        lsd_b
                                    ).members_scope
                                    if lmsc.is_valid():
                                        var lhits = (
                                            dm.arenas.scopes.lookup_local(
                                                lmsc, msym_bv
                                            )
                                        )
                                        if len(lhits) > 0:
                                            var lmd = _unwrap_import_decl(
                                                dm,
                                                diag,
                                                lhits[0],
                                                frame.eff_site,
                                            )
                                            if dm.arenas.decls.is_valid_id(lmd):
                                                var lmk = (
                                                    dm.arenas.decls.get_entry(
                                                        lmd
                                                    ).kind
                                                )
                                                if lmk == DeclKind.alias_decl:
                                                    resolved_rhs_ia = (
                                                        H.eval_alias_decl_value(
                                                            lmd,
                                                            dm,
                                                            diag,
                                                            ctx,
                                                            cf_ctx,
                                                            frame.eff_site,
                                                            bind_result=True,
                                                        )
                                                    )
                                                elif (
                                                    lmk
                                                    == DeclKind.enum_case_decl
                                                ):
                                                    resolved_rhs_ia = (
                                                        EvalResult.ok(
                                                            PValue.enum_val(
                                                                ltc_b,
                                                                0,
                                                                SliceSpan.EMPTY,
                                                            )
                                                        )
                                                    )
    stack.append(bf^)
    if resolved_rhs_ia:
        last_res = resolved_rhs_ia.value().copy()
    else:
        stack.append(
            _AstDagFrame.eval_expr(f_id, a_idx, rhs_e, f_scope, f_req, f_uneval)
        )

    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_bin_rhs_cmp_and_flt(
    bop: AstBinaryOp,
    l_val: PValue,
    r_val: PValue,
    eff_site: FileSpan,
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
    if bop == AstBinaryOp.bit_and:
        if case .some(amp_er) = _eval_comptime_bit_and_traits(
            l_val, r_val, dm, diag, ctx, cf_ctx, eff_site
        ):
            if amp_er.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return amp_er.copy()
            last_res = amp_er.copy()
            handled = True

    if not handled:
        if case .string_val(sa) = l_val:
            if case .string_val(sb) = r_val:
                if bop == AstBinaryOp.cmp_eq:
                    last_res = EvalResult.ok(PValue.bool_val(sa == sb))
                    handled = True
                elif bop == AstBinaryOp.cmp_ne:
                    last_res = EvalResult.ok(PValue.bool_val(sa != sb))
                    handled = True
    if not handled:
        if case .bool_val(ba) = l_val:
            if case .bool_val(bb) = r_val:
                if bop == AstBinaryOp.cmp_eq:
                    last_res = EvalResult.ok(PValue.bool_val(ba == bb))
                    handled = True
                elif bop == AstBinaryOp.cmp_ne:
                    last_res = EvalResult.ok(PValue.bool_val(ba != bb))
                    handled = True
    if not handled:
        if case .dtype_val(da) = l_val:
            if case .dtype_val(db) = r_val:
                if bop == AstBinaryOp.cmp_eq:
                    last_res = EvalResult.ok(PValue.bool_val(da == db))
                    handled = True
                elif bop == AstBinaryOp.cmp_ne:
                    last_res = EvalResult.ok(PValue.bool_val(da != db))
                    handled = True
    if not handled and (bop == AstBinaryOp.cmp_eq or bop == AstBinaryOp.cmp_ne):
        if case .some(eq_b) = _pvalues_equal_for_comptime(
            l_val, r_val, dm, diag, ctx, cf_ctx, eff_site
        ):
            last_res = EvalResult.ok(
                PValue.bool_val(eq_b if bop == AstBinaryOp.cmp_eq else not eq_b)
            )
            handled = True
        else:
            var ta_opt: Optional[TypeId] = None
            var tb_opt: Optional[TypeId] = None
            if case .type_val(ta) = l_val:
                ta_opt = ta
            elif case .singleton_val(ta) = l_val:
                ta_opt = ta
            if case .type_val(tb) = r_val:
                tb_opt = tb
            elif case .singleton_val(tb) = r_val:
                tb_opt = tb
            if ta_opt and tb_opt:
                var ta = ta_opt.value()
                var tb = tb_opt.value()
                if _type_id_is_concrete(ta, dm) and _type_id_is_concrete(
                    tb, dm
                ):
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
                    last_res = EvalResult.ok(
                        PValue.bool_val(
                            teq if bop == AstBinaryOp.cmp_eq else not teq
                        )
                    )
                    handled = True
    if not handled:
        var l_flt: Optional[Tuple[UInt64, TypeId]] = None
        var r_flt: Optional[Tuple[UInt64, TypeId]] = None
        var l_is_std_fl = False
        var r_is_std_fl = False
        if case .float_val(fa_bits, ftid) = l_val:
            l_flt = (fa_bits, ftid)
        elif case .some(fl_a) = _unwrap_std_float_literal_pvalue(
            l_val, dm, diag, ctx, cf_ctx, eff_site
        ):
            l_flt = fl_a
            l_is_std_fl = True
        if case .float_val(fb_bits, rtid) = r_val:
            r_flt = (fb_bits, rtid)
        elif case .some(fl_b) = _unwrap_std_float_literal_pvalue(
            r_val, dm, diag, ctx, cf_ctx, eff_site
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
                last_res = EvalResult.ok(PValue.bool_val(fa == fb))
                handled = True
            elif bop == AstBinaryOp.cmp_ne:
                last_res = EvalResult.ok(PValue.bool_val(fa != fb))
                handled = True
            elif bop == AstBinaryOp.cmp_lt:
                last_res = EvalResult.ok(PValue.bool_val(fa < fb))
                handled = True
            elif bop == AstBinaryOp.cmp_le:
                last_res = EvalResult.ok(PValue.bool_val(fa <= fb))
                handled = True
            elif bop == AstBinaryOp.cmp_gt:
                last_res = EvalResult.ok(PValue.bool_val(fa > fb))
                handled = True
            elif bop == AstBinaryOp.cmp_ge:
                last_res = EvalResult.ok(PValue.bool_val(fa >= fb))
                handled = True
            elif bop == AstBinaryOp.add:
                last_res = EvalResult.ok(
                    PValue.float_val(bitcast[.uint64](fa + fb), ftid)
                )
                handled = True
            elif bop == AstBinaryOp.sub:
                last_res = EvalResult.ok(
                    PValue.float_val(bitcast[.uint64](fa - fb), ftid)
                )
                handled = True
            elif bop == AstBinaryOp.mul:
                last_res = EvalResult.ok(
                    PValue.float_val(bitcast[.uint64](fa * fb), ftid)
                )
                handled = True
            elif bop == AstBinaryOp.true_div:
                if fb == 0.0 and is_fl_lit:
                    last_res = EvalResult.ok(
                        PValue.float_val(CANONICAL_NAN_BITS, ftid)
                    )
                else:
                    last_res = EvalResult.ok(
                        PValue.float_val(bitcast[.uint64](fa / fb), ftid)
                    )
                handled = True
            elif bop == AstBinaryOp.floor_div:
                if fb == 0.0 and is_fl_lit:
                    last_res = EvalResult.ok(
                        PValue.float_val(CANONICAL_NAN_BITS, ftid)
                    )
                else:
                    last_res = EvalResult.ok(
                        PValue.float_val(bitcast[.uint64](fa // fb), ftid)
                    )
                handled = True
            elif bop == AstBinaryOp.mod:
                if fb == 0.0 and is_fl_lit:
                    last_res = EvalResult.ok(
                        PValue.float_val(CANONICAL_NAN_BITS, ftid)
                    )
                else:
                    last_res = EvalResult.ok(
                        PValue.float_val(bitcast[.uint64](fa % fb), ftid)
                    )
                handled = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_bin_rhs_int(
    bop: AstBinaryOp,
    l_val: PValue,
    r_val: PValue,
    eff_site: FileSpan,
    f_req: Bool,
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
    if not handled:
        if (
            bop == AstBinaryOp.bit_or
            or bop == AstBinaryOp.bit_and
            or bop == AstBinaryOp.bit_xor
        ):
            if case .bool_val(lb_b) = l_val:
                if bop == AstBinaryOp.bit_or and lb_b:
                    last_res = EvalResult.ok(PValue.bool_val(True))
                    handled = True
                elif bop == AstBinaryOp.bit_and and not lb_b:
                    last_res = EvalResult.ok(PValue.bool_val(False))
                    handled = True
                elif case .bool_val(rb_b) = r_val:
                    if bop == AstBinaryOp.bit_or:
                        last_res = EvalResult.ok(PValue.bool_val(lb_b or rb_b))
                    elif bop == AstBinaryOp.bit_and:
                        last_res = EvalResult.ok(PValue.bool_val(lb_b and rb_b))
                    else:
                        last_res = EvalResult.ok(PValue.bool_val(lb_b != rb_b))
                    handled = True
            elif case .bool_val(rb_b) = r_val:
                if bop == AstBinaryOp.bit_or and rb_b:
                    last_res = EvalResult.ok(PValue.bool_val(True))
                    handled = True
                elif bop == AstBinaryOp.bit_and and not rb_b:
                    last_res = EvalResult.ok(PValue.bool_val(False))
                    handled = True
    if not handled:
        if case .int_val(la, ltid) = l_val:
            if case .int_val(rb, rtid_d) = r_val:
                if bop == AstBinaryOp.add:
                    if case .some(s) = _checked_add(la, rb):
                        last_res = EvalResult.ok(PValue.int_val(s, ltid))
                        handled = True
                elif bop == AstBinaryOp.sub:
                    if case .some(d) = _checked_sub(la, rb):
                        last_res = EvalResult.ok(PValue.int_val(d, ltid))
                        handled = True
                elif bop == AstBinaryOp.mul:
                    if case .some(p) = _checked_mul(la, rb):
                        last_res = EvalResult.ok(PValue.int_val(p, ltid))
                        handled = True
                elif bop == AstBinaryOp.floor_div:
                    if rb == 0 and f_req:
                        var did = ctx._emit_diag(
                            diag,
                            "comptime-div-by-zero",
                            eff_site,
                            "division by zero in comptime expression",
                        )
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return EvalResult.failed(did)
                    if case .some(q) = _checked_floordiv(la, rb):
                        last_res = EvalResult.ok(PValue.int_val(q, ltid))
                        handled = True
                elif bop == AstBinaryOp.mod:
                    if rb == 0 and f_req:
                        var did = ctx._emit_diag(
                            diag,
                            "comptime-div-by-zero",
                            eff_site,
                            "modulo by zero in comptime expression",
                        )
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return EvalResult.failed(did)
                    if case .some(r) = _checked_mod(la, rb):
                        last_res = EvalResult.ok(PValue.int_val(r, ltid))
                        handled = True
                elif bop == AstBinaryOp.pow:
                    if rb >= 0:
                        if case .some(pw) = _checked_int_pow_ct(la, rb):
                            last_res = EvalResult.ok(PValue.int_val(pw, ltid))
                            handled = True
                    else:
                        # Mojo 1.3.0: `IntLiteral ** -k` promotes to FloatLiteral
                        # (`1.0 / (base ** k)`, or canonical `nan` when `base == 0`).
                        var fl_tid_pow = dm.arenas.types.intern(
                            TypeKind.pop_float_literal_type()
                        )
                        if la == 0:
                            last_res = EvalResult.ok(
                                PValue.float_val(CANONICAL_NAN_BITS, fl_tid_pow)
                            )
                            handled = True
                        else:
                            var pos_e = -rb
                            var denom: Float64 = 1.0
                            var bf = Float64(la)
                            var pe_i = pos_e
                            while pe_i > 0:
                                if (pe_i & 1) != 0:
                                    denom *= bf
                                pe_i >>= 1
                                if pe_i > 0:
                                    bf *= bf
                            var inv = 1.0 / denom
                            last_res = EvalResult.ok(
                                PValue.float_val(
                                    bitcast[.uint64](inv),
                                    fl_tid_pow,
                                )
                            )
                            handled = True
                elif bop == AstBinaryOp.lshift or bop == AstBinaryOp.rshift:
                    var bw_ct = _fixed_shift_bitwidth_ct(dm, ltid)
                    if bw_ct[0] > 0 and (rb < 0 or rb >= bw_ct[0]):
                        if f_req:
                            var did = ctx._emit_diag(
                                diag,
                                "comptime-shift-out-of-range",
                                eff_site,
                                String(
                                    "shift amount ",
                                    String(rb),
                                    " is outside the valid range 0..",
                                    String(bw_ct[0] - 1),
                                    " for ",
                                    bw_ct[1],
                                ),
                            )
                            _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                            return EvalResult.failed(did)
                    elif rb < 0 and f_req:
                        var did = ctx._emit_diag(
                            diag,
                            "comptime-shift-out-of-range",
                            eff_site,
                            String("negative shift count ", String(rb)),
                        )
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return EvalResult.failed(did)
                    elif rb >= 0 and rb < 64:
                        var sv = (
                            la << rb if bop == AstBinaryOp.lshift else la >> rb
                        )
                        last_res = EvalResult.ok(PValue.int_val(sv, ltid))
                        handled = True
                elif bop == AstBinaryOp.bit_and:
                    last_res = EvalResult.ok(PValue.int_val(la & rb, ltid))
                    handled = True
                elif bop == AstBinaryOp.bit_or:
                    last_res = EvalResult.ok(PValue.int_val(la | rb, ltid))
                    handled = True
                elif bop == AstBinaryOp.bit_xor:
                    last_res = EvalResult.ok(PValue.int_val(la ^ rb, ltid))
                    handled = True
                elif bop == AstBinaryOp.cmp_eq:
                    last_res = EvalResult.ok(PValue.bool_val(la == rb))
                    handled = True
                elif bop == AstBinaryOp.cmp_ne:
                    last_res = EvalResult.ok(PValue.bool_val(la != rb))
                    handled = True
                elif bop == AstBinaryOp.cmp_lt:
                    var is_u_d = is_unsigned_int_tid_ct(
                        dm, ltid
                    ) or is_unsigned_int_tid_ct(dm, rtid_d)
                    last_res = EvalResult.ok(
                        PValue.bool_val(
                            (UInt64(la) < UInt64(rb)) if is_u_d else (la < rb)
                        )
                    )
                    handled = True
                elif bop == AstBinaryOp.cmp_le:
                    var is_u_d = is_unsigned_int_tid_ct(
                        dm, ltid
                    ) or is_unsigned_int_tid_ct(dm, rtid_d)
                    last_res = EvalResult.ok(
                        PValue.bool_val(
                            (UInt64(la) <= UInt64(rb)) if is_u_d else (la <= rb)
                        )
                    )
                    handled = True
                elif bop == AstBinaryOp.cmp_gt:
                    var is_u_d = is_unsigned_int_tid_ct(
                        dm, ltid
                    ) or is_unsigned_int_tid_ct(dm, rtid_d)
                    last_res = EvalResult.ok(
                        PValue.bool_val(
                            (UInt64(la) > UInt64(rb)) if is_u_d else (la > rb)
                        )
                    )
                    handled = True
                elif bop == AstBinaryOp.cmp_ge:
                    var is_u_d = is_unsigned_int_tid_ct(
                        dm, ltid
                    ) or is_unsigned_int_tid_ct(dm, rtid_d)
                    last_res = EvalResult.ok(
                        PValue.bool_val(
                            (UInt64(la) >= UInt64(rb)) if is_u_d else (la >= rb)
                        )
                    )
                    handled = True
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_bin_rhs_str_and_fold[
    H: ComptimeEvalDispatch
](
    frame: _AstDagFrame,
    bop: AstBinaryOp,
    l_val: PValue,
    r_val: PValue,
    eff_site: FileSpan,
    int_tid: TypeId,
    f_req: Bool,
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
    if not handled:
        if (bop == AstBinaryOp.lshift or bop == AstBinaryOp.rshift) and f_req:
            if case .int_val(rb_sv, _) = r_val:
                var l_sv_tid = _infer_pvalue_type_id(l_val, dm, cf_ctx)
                var bw_sv = _fixed_shift_bitwidth_ct(dm, l_sv_tid)
                if bw_sv[0] > 0 and (rb_sv < 0 or rb_sv >= bw_sv[0]):
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-shift-out-of-range",
                        eff_site,
                        String(
                            "shift amount ",
                            String(rb_sv),
                            " is outside the valid range 0..",
                            String(bw_sv[0] - 1),
                            " for ",
                            bw_sv[1],
                        ),
                    )
                    _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                    return EvalResult.failed(did)
        if case .string_val(lsym_sd) = l_val:
            if case .string_val(rsym_sd) = r_val:
                var ls_sd = String(dm.arenas.interner.resolve_ref(lsym_sd))
                var rs_sd = String(dm.arenas.interner.resolve_ref(rsym_sd))
                if bop == AstBinaryOp.add:
                    last_res = EvalResult.ok(
                        PValue.string_val(
                            dm.arenas.interner.intern(ls_sd + rs_sd)
                        )
                    )
                    handled = True
                elif bop == AstBinaryOp.cmp_eq:
                    last_res = EvalResult.ok(PValue.bool_val(ls_sd == rs_sd))
                    handled = True
                elif bop == AstBinaryOp.cmp_ne:
                    last_res = EvalResult.ok(PValue.bool_val(ls_sd != rs_sd))
                    handled = True
                elif bop == AstBinaryOp.cmp_lt:
                    last_res = EvalResult.ok(PValue.bool_val(ls_sd < rs_sd))
                    handled = True
                elif bop == AstBinaryOp.cmp_le:
                    last_res = EvalResult.ok(PValue.bool_val(ls_sd <= rs_sd))
                    handled = True
                elif bop == AstBinaryOp.cmp_gt:
                    last_res = EvalResult.ok(PValue.bool_val(ls_sd > rs_sd))
                    handled = True
                elif bop == AstBinaryOp.cmp_ge:
                    last_res = EvalResult.ok(PValue.bool_val(ls_sd >= rs_sd))
                    handled = True
    if not handled:
        var lpe = _pvalue_to_param_expr(dm.arenas.param_exprs, l_val)
        var rpe = _pvalue_to_param_expr(dm.arenas.param_exprs, r_val)
        var poc: Optional[ParamOpCode] = None
        var rtid = int_tid
        if bop == AstBinaryOp.add:
            var is_str_add = False
            if case .string_val(_) = l_val:
                is_str_add = True
            elif case .string_val(_) = r_val:
                is_str_add = True
            if is_str_add:
                rtid = dm.arenas.types.intern(TypeKind.string_type())
        if rtid == int_tid:
            if case .float_val(_, lft_d) = l_val:
                if lft_d.is_valid() and not dm.arenas.types.is_error_type(
                    lft_d
                ):
                    rtid = lft_d
            elif case .struct_val(lst_d, _) = l_val:
                if lst_d.is_valid() and not dm.arenas.types.is_error_type(
                    lst_d
                ):
                    rtid = lst_d
            elif case .float_val(_, rft_d) = r_val:
                if rft_d.is_valid() and not dm.arenas.types.is_error_type(
                    rft_d
                ):
                    rtid = rft_d
            elif case .struct_val(rst_d, _) = r_val:
                if rst_d.is_valid() and not dm.arenas.types.is_error_type(
                    rst_d
                ):
                    rtid = rst_d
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
            case .bit_and:
                poc = ParamOpCode.bit_and
            case .bit_or:
                poc = ParamOpCode.bit_or
            case .bit_xor:
                poc = ParamOpCode.bit_xor
            case .lshift:
                poc = ParamOpCode.shl
            case .rshift:
                poc = ParamOpCode.shr
            case _:
                pass
        if poc:
            var op_args: List[ParamExprId] = [lpe, rpe]
            var folded = dm.arenas.param_exprs.fold_param_op(
                poc.value(),
                dm.arenas.param_exprs.push_args(ImmSpan(op_args)),
                rtid,
            )
            last_res = eval_param_expr_with_inliner(
                folded,
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cf_ctx.memo.inliner,
                diag,
                eff_site,
                emit_div_zero_error=f_req,
            )
            if last_res.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return last_res.copy()
            if (
                bop == AstBinaryOp.cmp_eq
                or bop == AstBinaryOp.cmp_ne
                or bop == AstBinaryOp.cmp_lt
                or bop == AstBinaryOp.cmp_le
                or bop == AstBinaryOp.cmp_gt
                or bop == AstBinaryOp.cmp_ge
            ):
                if case .symbolic_param_expr(_) = last_res.value:
                    var cmp_pv = prove_bool_expr(
                        ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        last_res.value,
                    )
                    if cmp_pv == TriBool.yes:
                        last_res = EvalResult.ok(PValue.bool_val(True))
                    elif cmp_pv == TriBool.no:
                        last_res = EvalResult.ok(PValue.bool_val(False))
        else:
            last_res = _eval_comptime_ast_expr_fallback[H](
                frame.file_id,
                frame.ast_idx,
                frame.expr_id,
                frame.scope,
                dm,
                diag,
                ctx,
                cf_ctx,
                eff_site,
                f_req,
            )
            if last_res.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return last_res.copy()

    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_bin_after_rhs[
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
    var rr = last_res.copy()
    if rr.kind == EvalOutcomeKind.error_poisoned:
        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
        early_ret = True
        return rr^
    var l_val = frame.saved_val
    var r_val = rr.value
    var bop = frame.bop
    var eff_site = frame.eff_site
    var f_req = frame.require_comptime
    var handled = False
    var r1 = _dag_step_bin_rhs_cmp_and_flt(
        bop,
        l_val,
        r_val,
        eff_site,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled,
        early_ret,
    )
    if early_ret or handled:
        return r1^
    var r2 = _dag_step_bin_rhs_int(
        bop,
        l_val,
        r_val,
        eff_site,
        f_req,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled,
        early_ret,
    )
    if early_ret or handled:
        return r2^
    return _dag_step_bin_rhs_str_and_fold[H](
        frame,
        bop,
        l_val,
        r_val,
        eff_site,
        int_tid,
        f_req,
        last_res,
        stack,
        dm,
        diag,
        ctx,
        cf_ctx,
        handled,
        early_ret,
    )


@inline(.never)
def _dag_step_if_frames[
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
        case .if_after_cond:
            var cr = last_res.copy()
            if cr.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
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
                if frame.require_comptime and not frame.is_unevaluated:
                    var ed = _scan_comptime_cond_for_runtime_value[H](
                        frame.file_id,
                        frame.ast_idx,
                        frame.expr_id_2,
                        frame.scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        frame.eff_site,
                    )
                    if ed:
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return EvalResult.failed(ed.value())
                stack.append(
                    _AstDagFrame.eval_expr(
                        frame.file_id,
                        frame.ast_idx,
                        frame.expr_id,
                        frame.scope,
                        frame.require_comptime,
                        frame.is_unevaluated,
                    )
                )
            elif cv == TriBool.no:
                if frame.require_comptime and not frame.is_unevaluated:
                    var td = _scan_comptime_cond_for_runtime_value[H](
                        frame.file_id,
                        frame.ast_idx,
                        frame.expr_id,
                        frame.scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        frame.eff_site,
                    )
                    if td:
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return EvalResult.failed(td.value())
                stack.append(
                    _AstDagFrame.eval_expr(
                        frame.file_id,
                        frame.ast_idx,
                        frame.expr_id_2,
                        frame.scope,
                        frame.require_comptime,
                        frame.is_unevaluated,
                    )
                )
            else:
                if frame.require_comptime and not frame.is_unevaluated:
                    var td_u = _scan_comptime_cond_for_runtime_value[H](
                        frame.file_id,
                        frame.ast_idx,
                        frame.expr_id,
                        frame.scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        frame.eff_site,
                    )
                    if td_u:
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return EvalResult.failed(td_u.value())
                    var ed_u = _scan_comptime_cond_for_runtime_value[H](
                        frame.file_id,
                        frame.ast_idx,
                        frame.expr_id_2,
                        frame.scope,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        frame.eff_site,
                    )
                    if ed_u:
                        _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                        return EvalResult.failed(ed_u.value())
                var cond_pe = _pvalue_to_param_expr(
                    dm.arenas.param_exprs, cr.value
                )
                var tok_t = ctx.begin_speculative_diags()
                var g1 = ctx.push_assumption_scope()
                ctx.assumptions.push_cond_assumptions(
                    cond_pe,
                    dm.arenas.param_exprs,
                    dm.arenas.traits,
                    invert=False,
                )
                var sf = _AstDagFrame(_AstDagFrameKind.if_select_after_then)
                sf.file_id = frame.file_id
                sf.ast_idx = frame.ast_idx
                sf.expr_id_2 = frame.expr_id_2
                sf.scope = frame.scope
                sf.is_unevaluated = frame.is_unevaluated
                sf.saved_u64 = UInt64(cond_pe.raw)
                sf.spec_tok = tok_t
                sf.assump_guard = g1
                var then_e = frame.expr_id
                var f_id = frame.file_id
                var a_idx = frame.ast_idx
                var f_scope = frame.scope
                var f_uneval = frame.is_unevaluated
                stack.append(sf^)
                stack.append(
                    _AstDagFrame.eval_expr(
                        f_id,
                        a_idx,
                        then_e,
                        f_scope,
                        require_comptime=False,
                        is_unevaluated=f_uneval,
                    )
                )

        case .if_select_after_then:
            var tr = last_res.copy()
            ctx.pop_assumption_scope(frame.assump_guard)
            ctx.end_speculative_diags(frame.spec_tok, diag, commit=False)
            if tr.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return tr^
            var cond_pe = ParamExprId(UInt32(frame.saved_u64))
            var tok_e = ctx.begin_speculative_diags()
            var g2 = ctx.push_assumption_scope()
            ctx.assumptions.push_cond_assumptions(
                cond_pe,
                dm.arenas.param_exprs,
                dm.arenas.traits,
                invert=True,
            )
            var sf = _AstDagFrame(_AstDagFrameKind.if_select_after_else)
            sf.saved_u64 = frame.saved_u64
            sf.saved_val = tr.value
            sf.spec_tok = tok_e
            sf.assump_guard = g2
            var else_e = frame.expr_id_2
            var f_id = frame.file_id
            var a_idx = frame.ast_idx
            var f_scope = frame.scope
            var f_uneval = frame.is_unevaluated
            stack.append(sf^)
            stack.append(
                _AstDagFrame.eval_expr(
                    f_id,
                    a_idx,
                    else_e,
                    f_scope,
                    require_comptime=False,
                    is_unevaluated=f_uneval,
                )
            )

        case .if_select_after_else:
            var er = last_res.copy()
            ctx.pop_assumption_scope(frame.assump_guard)
            ctx.end_speculative_diags(frame.spec_tok, diag, commit=False)
            if er.kind == EvalOutcomeKind.error_poisoned:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
                return er^
            var cond_pe = ParamExprId(UInt32(frame.saved_u64))
            var sel_args: List[ParamExprId] = [
                cond_pe,
                _pvalue_to_param_expr(dm.arenas.param_exprs, frame.saved_val),
                _pvalue_to_param_expr(dm.arenas.param_exprs, er.value),
            ]
            var sel_tid = dm.arenas.types.type_type()
            match frame.saved_val:
                case (
                    .int_val(_, bt)
                    | .float_val(_, bt)
                    | .struct_val(bt, _)
                    | .mem_ref_val(_, bt)
                    | .param_list_val(bt, _)
                    | .simd_val(_, bt)
                ):
                    if bt.is_valid() and bt != dm.arenas.types.type_type():
                        sel_tid = bt
                case .bool_val(_):
                    sel_tid = dm.arenas.types.intern(
                        TypeKind.mlir_int_type(1, False)
                    )
                case .string_val(_):
                    sel_tid = dm.arenas.types.intern(TypeKind.string_type())
                case .dtype_val(_):
                    sel_tid = dm.arenas.types.intern(TypeKind.dtype_type())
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
                                    sel_tid = bt2
                            case _:
                                pass
                case _:
                    pass
            if sel_tid == dm.arenas.types.type_type():
                if case .string_val(_) = er.value:
                    sel_tid = dm.arenas.types.intern(TypeKind.string_type())
            last_res = EvalResult.ok(
                PValue.symbolic_param_expr(
                    dm.arenas.param_exprs.fold_param_op(
                        ParamOpCode.select,
                        dm.arenas.param_exprs.push_args(ImmSpan(sel_args)),
                        sel_tid,
                    )
                )
            )

        case _:
            pass
    early_ret = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _dag_step_ops_bin[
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
        case .bin_after_lhs:
            return _dag_step_bin_after_lhs[H](
                frame^, last_res, stack, dm, diag, ctx, cf_ctx, early_ret
            )
        case .bin_after_rhs:
            return _dag_step_bin_after_rhs[H](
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
        case _:
            return _dag_step_bin_assign_and_bool[H](
                frame^, last_res, stack, dm, diag, ctx, cf_ctx, early_ret
            )


@inline(.never)
def _dag_step_ops[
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
        case .fn_type_collect | .seq_lit_collect | .restore_in_comptime:
            return _dag_step_fn_type_or_seq[H](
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
        case .unary_finish:
            return _dag_step_unary_finish[H](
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
        case .if_after_cond | .if_select_after_then | .if_select_after_else:
            return _dag_step_if_frames[H](
                frame^, last_res, stack, dm, diag, ctx, cf_ctx, early_ret
            )
        case _:
            return _dag_step_ops_bin[H](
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
