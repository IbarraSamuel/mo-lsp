"""Phase 4 .mojoc bytecode region evaluator, comptime_assert checker, and comptime fn calls."""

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
    DeclSignature,
)
from mo_check.ir.ids import (
    DeclId,
    FileSpan,
    ParamExprId,
    SliceSpan,
    StmtId,
    TriBool,
    TypeId,
)
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.transform import (
    DAG_KIND_TYPE,
    DeclMapSubstHook,
    run_ir_transform,
)
from mo_check.ir.types import (
    FnMetadata,
    PassingKind,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.mojoc.dialects import (
    HlcfComptimeIfProps,
    KgenParamAssertProps,
    KgenParamConstantProps,
    LitCallProps,
)
from mo_check.mojoc.mlir_bytecode import (
    BytecodeHandleCodec,
    MLIRBytecodeFile,
    MojocOpKind,
)
from .assumptions import (
    EvalBudget,
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    WhereAssumptionSet,
    _type_id_may_be_float,
    eval_defined_bool,
    eval_defined_int,
    eval_defined_string,
    prove_bool_expr,
)
from .comptime_where_guard import is_std_bool_struct_type_wg
from .comptime_mem import check_comptime_call_eligibility
from .target_env import (
    DefinesTable,
    TargetDescriptor,
)
from .stage1_fold import (
    IndexParameterReplacer,
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)
from .comptime_core import (
    ComptimeCFContext,
    ComptimeEvalDispatch,
    _CT_LIST_BLOB_TAG,
    _eval_diag_id,
    _get_host_target_descriptor,
    _pvalue_is_concrete,
    _pvalue_spec_key,
    _unwrap_dtype_from_pvalue,
    _unwrap_import_decl,
    is_floating_dtype_code,
)
from .comptime_params_where import (
    _discharge_fn_where_constraints,
    _resolve_fn_param_slots,
)


def _mojoc_extract_int(pv: PValue, dm: DeclMaterializer) -> Optional[Int64]:
    match pv:
        case .int_val(iv, _):
            return iv
        case .struct_val(_, sp) | .simd_val(sp, _):
            var args = dm.arenas.param_exprs._snapshot_args(sp)
            if (
                len(args) == 1
                and args[0].is_valid()
                and Int(args[0].raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .value(inner_pv) = dm.arenas.param_exprs.nodes[
                    Int(args[0].raw)
                ]:
                    return _mojoc_extract_int(inner_pv, dm)
        case _:
            pass
    return None


def _mojoc_extract_string(
    pv: PValue, dm: DeclMaterializer, depth: Int = 0
) -> Optional[String]:
    if depth > 10:
        return None
    match pv:
        case .string_val(sym):
            return String(dm.arenas.interner.resolve_ref(sym))
        case .symbolic_param_expr(se):
            if se.is_valid() and Int(se.raw) < len(dm.arenas.param_exprs.nodes):
                match dm.arenas.param_exprs.nodes[Int(se.raw)]:
                    case .value(inner_pv):
                        return _mojoc_extract_string(inner_pv, dm, depth + 1)
                    case .param_op(opc, aspan, _):
                        if (
                            opc == ParamOpCode.string_address
                            or opc == ParamOpCode.ptr_bitcast
                            or opc == ParamOpCode.data_to_str
                            or opc == ParamOpCode.rebind
                            or opc == ParamOpCode.apply
                            or opc == ParamOpCode.apply_result_slot
                        ):
                            var args = dm.arenas.param_exprs._snapshot_args(
                                aspan
                            )
                            for i in range(len(args)):
                                var a = args[i]
                                if a.is_valid() and Int(a.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .some(s) = _mojoc_extract_string(
                                        PValue.symbolic_param_expr(a),
                                        dm,
                                        depth + 1,
                                    ):
                                        return s
                    case _:
                        pass
        case .struct_val(_, sp) | .generator_val(_, sp):
            var args = dm.arenas.param_exprs._snapshot_args(sp)
            for i in range(len(args)):
                var a = args[i]
                if a.is_valid() and Int(a.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .some(s) = _mojoc_extract_string(
                        PValue.symbolic_param_expr(a), dm, depth + 1
                    ):
                        return s
        case _:
            pass
    return None


def _defines_fingerprint(defines: DefinesTable) -> String:
    """Deterministic sorted `-D` fingerprint for `dm.mojoc_assert_cache` keys.
    Returns empty string when `defines` is empty (zero overhead)."""
    if len(defines.entries) == 0:
        return String("")
    var keys = List[String](capacity=len(defines.entries))
    for entry in defines.entries.items():
        keys.append(entry.key)
    for i in range(1, len(keys)):
        var k = keys[i]
        var j = i - 1
        while j >= 0 and keys[j] > k:
            keys[j + 1] = keys[j]
            j -= 1
        keys[j + 1] = k^
    var out = String("|D:")
    for i in range(len(keys)):
        var k = keys[i]
        var v = defines.entries.find(k).or_else(String(""))
        out += String(
            len(k.as_bytes()), ":", k, "=", len(v.as_bytes()), ":", v, ";"
        )
    return out^


def _mojoc_extract_range_state(
    pv: PValue, dm: DeclMaterializer
) -> Optional[Tuple[Int64, Int64, Int64, TypeId]]:
    if case .struct_val(rtid, sp) = pv:
        var args = dm.arenas.param_exprs._snapshot_args(sp)
        if len(args) == 3:
            var vals = List[Int64](capacity=3)
            for i in range(3):
                var a = args[i]
                if a.is_valid() and Int(a.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.int_val(iv, _)) = (
                        dm.arenas.param_exprs.nodes[Int(a.raw)]
                    ):
                        vals.append(iv)
                    else:
                        return None
                else:
                    return None
            return (vals[0], vals[1], vals[2], rtid)
    return None


def _mojoc_make_range_state(
    cur: Int64,
    stop: Int64,
    step: Int64,
    rtid: TypeId,
    mut dm: DeclMaterializer,
) -> PValue:
    var idx_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var f_args: List[ParamExprId] = [
        dm.arenas.param_exprs.make_int(cur, idx_t),
        dm.arenas.param_exprs.make_int(stop, idx_t),
        dm.arenas.param_exprs.make_int(step, idx_t),
    ]
    return PValue.struct_val(
        rtid, dm.arenas.param_exprs.push_args(ImmSpan(f_args))
    )


def _eval_mojoc_pe_with_apply[
    H: ComptimeEvalDispatch
](
    pe: ParamExprId,
    loop_iter_val: Optional[PValue],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> EvalResult:
    """Evaluates a `.mojoc` `ParamExprId` with support for `ParamOpCode.apply`,
    `rebind`/`apply_result_slot`, `struct_extract_named("_mlir_value")`,
    `upcast`/`downcast`, HLCF `comptime for` range iterator helpers, and
    recursive `.mojoc` `lit.fn` evaluation."""
    if (
        depth > 32
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return eval_param_expr_with_inliner(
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
    var node = dm.arenas.param_exprs.nodes[Int(pe.raw)]
    match node:
        case .param_decl_ref(pd, _):
            if not pd.is_valid():
                if case .some(lv) = loop_iter_val:
                    return EvalResult.ok(lv)
        case .upcast(inner_u, _) | .downcast(inner_u, _):
            var ir = _eval_mojoc_pe_with_apply[H](
                inner_u, loop_iter_val, dm, diag, ctx, cf_ctx, span, depth + 1
            )
            if ir.kind == EvalOutcomeKind.error_poisoned:
                return ir^
            match ir.value:
                case .type_val(_) | .singleton_val(_):
                    return ir^
                case _:
                    pass
        case .struct_extract_named(base_e, fsym_e, rtid_e):
            var br = _eval_mojoc_pe_with_apply[H](
                base_e, loop_iter_val, dm, diag, ctx, cf_ctx, span, depth + 1
            )
            if br.kind == EvalOutcomeKind.error_poisoned:
                return br^
            var fname = dm.arenas.interner.resolve_ref(fsym_e)
            if fname == "_mlir_value":
                var inner_v = br.value
                var unwrapped = False
                match inner_v:
                    case .struct_val(_, sp) | .simd_val(sp, _):
                        var fa = dm.arenas.param_exprs._snapshot_args(sp)
                        if len(fa) == 1:
                            var fr = _eval_mojoc_pe_with_apply[H](
                                fa[0],
                                loop_iter_val,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                span,
                                depth + 1,
                            )
                            if fr.kind == EvalOutcomeKind.error_poisoned:
                                return fr^
                            inner_v = fr.value
                            unwrapped = True
                    case _:
                        pass
                match inner_v:
                    case .dtype_val(dt):
                        var eff_t = rtid_e if rtid_e.is_valid() else dm.arenas.types.intern(
                            TypeKind.mlir_index_type()
                        )
                        return EvalResult.ok(PValue.int_val(Int64(dt), eff_t))
                    case .int_val(iv, old_t):
                        return EvalResult.ok(
                            PValue.int_val(
                                iv, rtid_e if rtid_e.is_valid() else old_t
                            )
                        )
                    case .bool_val(bv):
                        return EvalResult.ok(PValue.bool_val(bv))
                    case .float_val(fb, old_t):
                        return EvalResult.ok(
                            PValue.float_val(
                                fb, rtid_e if rtid_e.is_valid() else old_t
                            )
                        )
                    case _:
                        if unwrapped:
                            return EvalResult.ok(inner_v)
            var nb_pe = _pvalue_to_param_expr(dm.arenas.param_exprs, br.value)
            var rebuilt_se = dm.arenas.param_exprs.intern(
                ParamExprNode.struct_extract_named(nb_pe, fsym_e, rtid_e)
            )
            return eval_param_expr_with_inliner(
                rebuilt_se,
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
        case .param_list_size(le):
            var lr = _eval_mojoc_pe_with_apply[H](
                le, loop_iter_val, dm, diag, ctx, cf_ctx, span, depth + 1
            )
            if lr.kind == EvalOutcomeKind.error_poisoned:
                return lr^
            if case .param_list_val(_, sp) = lr.value:
                return EvalResult.ok(
                    PValue.int_val(
                        Int64(sp.count),
                        dm.arenas.types.intern(TypeKind.mlir_index_type()),
                    )
                )
        case .param_list_get(le, ie, rtid_g):
            var lr = _eval_mojoc_pe_with_apply[H](
                le, loop_iter_val, dm, diag, ctx, cf_ctx, span, depth + 1
            )
            if lr.kind == EvalOutcomeKind.error_poisoned:
                return lr^
            var ir = _eval_mojoc_pe_with_apply[H](
                ie, loop_iter_val, dm, diag, ctx, cf_ctx, span, depth + 1
            )
            if ir.kind == EvalOutcomeKind.error_poisoned:
                return ir^
            if case .param_list_val(_, sp) = lr.value:
                if case .some(idx_v) = _mojoc_extract_int(ir.value, dm):
                    var elems = dm.arenas.param_exprs._snapshot_args(sp)
                    if idx_v >= 0 and Int(idx_v) < len(elems):
                        return _eval_mojoc_pe_with_apply[H](
                            elems[Int(idx_v)],
                            loop_iter_val,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            span,
                            depth + 1,
                        )
            var nl = _pvalue_to_param_expr(dm.arenas.param_exprs, lr.value)
            var ni = _pvalue_to_param_expr(dm.arenas.param_exprs, ir.value)
            var reb_g = dm.arenas.param_exprs.intern(
                ParamExprNode.param_list_get(nl, ni, rtid_g)
            )
            return eval_param_expr_with_inliner(
                reb_g,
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
        case .param_identical(args_span):
            var raw_args = dm.arenas.param_exprs._snapshot_args(args_span)
            var evaled_vals = List[PValue](capacity=len(raw_args))
            var evaled_pes = List[ParamExprId](capacity=len(raw_args))
            for i in range(len(raw_args)):
                var ar = _eval_mojoc_pe_with_apply[H](
                    raw_args[i],
                    loop_iter_val,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if ar.kind == EvalOutcomeKind.error_poisoned:
                    return ar^
                evaled_vals.append(ar.value)
                evaled_pes.append(
                    _pvalue_to_param_expr(dm.arenas.param_exprs, ar.value)
                )
            if len(evaled_vals) == 2:
                var v0 = evaled_vals[0]
                var v1 = evaled_vals[1]
                match v0:
                    case .int_val(iv0, _):
                        match v1:
                            case .int_val(iv1, _):
                                return EvalResult.ok(
                                    PValue.bool_val(iv0 == iv1)
                                )
                            case .dtype_val(dt1):
                                return EvalResult.ok(
                                    PValue.bool_val(iv0 == Int64(dt1))
                                )
                            case _:
                                pass
                    case .dtype_val(dt0):
                        match v1:
                            case .dtype_val(dt1):
                                return EvalResult.ok(
                                    PValue.bool_val(dt0 == dt1)
                                )
                            case .int_val(iv1, _):
                                return EvalResult.ok(
                                    PValue.bool_val(Int64(dt0) == iv1)
                                )
                            case _:
                                pass
                    case .bool_val(b0):
                        if case .bool_val(b1) = v1:
                            return EvalResult.ok(PValue.bool_val(b0 == b1))
                    case _:
                        pass
            var nsp = dm.arenas.param_exprs.push_args(ImmSpan(evaled_pes))
            var id_pe = dm.arenas.param_exprs.intern(
                ParamExprNode.param_identical(nsp)
            )
            return eval_param_expr_with_inliner(
                id_pe,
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
        case .value(.struct_val(sv_tid, sv_sp)):
            var raw_f = dm.arenas.param_exprs._snapshot_args(sv_sp)
            var new_f = List[ParamExprId](capacity=len(raw_f))
            var any_ch = False
            for i in range(len(raw_f)):
                var fr = _eval_mojoc_pe_with_apply[H](
                    raw_f[i],
                    loop_iter_val,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if fr.kind == EvalOutcomeKind.error_poisoned:
                    return fr^
                var fpe = _pvalue_to_param_expr(dm.arenas.param_exprs, fr.value)
                if fpe != raw_f[i]:
                    any_ch = True
                new_f.append(fpe)
            if any_ch:
                return EvalResult.ok(
                    PValue.struct_val(
                        sv_tid, dm.arenas.param_exprs.push_args(ImmSpan(new_f))
                    )
                )
            return EvalResult.ok(PValue.struct_val(sv_tid, sv_sp))
        case .param_op(opc, args_span, rtid_op):
            var raw_args = dm.arenas.param_exprs._snapshot_args(args_span)
            # Short-circuit `select`, `logical_and`, `logical_or` BEFORE evaluating
            # untaken branches (e.g., `select(is_defined["X"](), get_defined_string["X"](), "none")`).
            if opc == ParamOpCode.select and len(raw_args) == 3:
                var c_res = _eval_mojoc_pe_with_apply[H](
                    raw_args[0],
                    loop_iter_val,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if c_res.kind == EvalOutcomeKind.error_poisoned:
                    return c_res^
                var sel_b: Optional[Bool] = None
                if case .bool_val(cb) = c_res.value:
                    sel_b = cb
                elif case .struct_val(c_sv_tid, csp) = c_res.value:
                    if is_std_bool_struct_type_wg(dm, c_sv_tid):
                        var cfa = dm.arenas.param_exprs._snapshot_args(csp)
                        if (
                            len(cfa) == 1
                            and cfa[0].is_valid()
                            and Int(cfa[0].raw)
                            < len(dm.arenas.param_exprs.nodes)
                        ):
                            if case .value(.bool_val(cb)) = (
                                dm.arenas.param_exprs.nodes[Int(cfa[0].raw)]
                            ):
                                sel_b = cb
                if sel_b:
                    return _eval_mojoc_pe_with_apply[H](
                        raw_args[1] if sel_b.value() else raw_args[2],
                        loop_iter_val,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    )
                return EvalResult.ok(PValue.symbolic_param_expr(pe))
            if (
                opc == ParamOpCode.logical_and or opc == ParamOpCode.logical_or
            ) and len(raw_args) >= 1:
                var is_and = opc == ParamOpCode.logical_and
                var rem_pes = List[ParamExprId]()
                for i in range(len(raw_args)):
                    var ar = _eval_mojoc_pe_with_apply[H](
                        raw_args[i],
                        loop_iter_val,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    )
                    if ar.kind == EvalOutcomeKind.error_poisoned:
                        return ar^
                    var b_opt: Optional[Bool] = None
                    if case .bool_val(bv) = ar.value:
                        b_opt = bv
                    elif case .struct_val(b_sv_tid, bsp) = ar.value:
                        if is_std_bool_struct_type_wg(dm, b_sv_tid):
                            var bfa = dm.arenas.param_exprs._snapshot_args(bsp)
                            if (
                                len(bfa) == 1
                                and bfa[0].is_valid()
                                and Int(bfa[0].raw)
                                < len(dm.arenas.param_exprs.nodes)
                            ):
                                if case .value(.bool_val(bv)) = (
                                    dm.arenas.param_exprs.nodes[Int(bfa[0].raw)]
                                ):
                                    b_opt = bv
                    if b_opt:
                        if is_and and not b_opt.value():
                            return EvalResult.ok(PValue.bool_val(False))
                        if not is_and and b_opt.value():
                            return EvalResult.ok(PValue.bool_val(True))
                    else:
                        rem_pes.append(
                            _pvalue_to_param_expr(
                                dm.arenas.param_exprs, ar.value
                            )
                        )
                if len(rem_pes) == 0:
                    return EvalResult.ok(PValue.bool_val(is_and))
                var nsp_l = dm.arenas.param_exprs.push_args(ImmSpan(rem_pes))
                var folded_l = dm.arenas.param_exprs.fold_param_op(
                    opc, nsp_l, rtid_op
                )
                return eval_param_expr_with_inliner(
                    folded_l,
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
            var evaled_vals = List[PValue](capacity=len(raw_args))
            var evaled_pes = List[ParamExprId](capacity=len(raw_args))
            for i in range(len(raw_args)):
                var ar = _eval_mojoc_pe_with_apply[H](
                    raw_args[i],
                    loop_iter_val,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if ar.kind == EvalOutcomeKind.error_poisoned:
                    return ar^
                evaled_vals.append(ar.value)
                evaled_pes.append(
                    _pvalue_to_param_expr(dm.arenas.param_exprs, ar.value)
                )
            if (
                opc == ParamOpCode.data_to_str or opc == ParamOpCode.str_concat
            ) and len(evaled_vals) >= 1:
                var cat_s = String("")
                var all_str_ok = True
                for si in range(len(evaled_vals)):
                    var sv = evaled_vals[si]
                    if case .param_list_val(_, pl_sp) = sv:
                        var pl_els = dm.arenas.param_exprs._snapshot_args(pl_sp)
                        for pi in range(len(pl_els)):
                            if case .some(ps) = _mojoc_extract_string(
                                PValue.symbolic_param_expr(pl_els[pi]), dm
                            ):
                                cat_s += ps
                            else:
                                all_str_ok = False
                                break
                        if not all_str_ok:
                            break
                    elif case .some(ps) = _mojoc_extract_string(sv, dm):
                        cat_s += ps
                    else:
                        all_str_ok = False
                        break
                if all_str_ok:
                    return EvalResult.ok(
                        PValue.string_val(dm.arenas.interner.intern(cat_s))
                    )
            if opc == ParamOpCode.get_env and len(evaled_vals) >= 1:
                if case .some(env_key) = _mojoc_extract_string(
                    evaled_vals[0], dm
                ):
                    var rt_c = dm.arenas.types.resolve_canonical(
                        rtid_op
                    ) if rtid_op.is_valid() else TypeId.INVALID
                    if rt_c.is_valid() and Int(rt_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(rt_c).kind:
                            case .mlir_int_type(w, _):
                                if w == 1:
                                    return EvalResult.ok(
                                        PValue.bool_val(
                                            cf_ctx.config.defines.is_defined(
                                                env_key
                                            )
                                        )
                                    )
                                return eval_defined_int(
                                    cf_ctx.config.defines,
                                    env_key,
                                    None,
                                    ctx,
                                    diag,
                                    span,
                                    rt_c,
                                )
                            case .mlir_index_type():
                                return eval_defined_int(
                                    cf_ctx.config.defines,
                                    env_key,
                                    None,
                                    ctx,
                                    diag,
                                    span,
                                    rt_c,
                                )
                            case .string_type():
                                return eval_defined_string(
                                    cf_ctx.config.defines,
                                    env_key,
                                    None,
                                    ctx,
                                    diag,
                                    span,
                                    dm.arenas.interner,
                                )
                            case _:
                                pass
            if (
                opc == ParamOpCode.current_target
                or opc == ParamOpCode.target_has_feature
                or opc == ParamOpCode.target_get_field
                or opc == ParamOpCode.accelerator_arch
                or opc == ParamOpCode.cross_compilation
            ):
                var t_arg = String("")
                for tai in range(len(evaled_vals)):
                    if case .some(ts) = _mojoc_extract_string(
                        evaled_vals[tai], dm
                    ):
                        t_arg = ts
                        break
                var idx_t_op = dm.arenas.types.intern(
                    TypeKind.mlir_index_type()
                )
                return EvalResult.ok(
                    cf_ctx.config.target.eval_target_op(
                        opc, t_arg, dm.arenas.interner, idx_t_op
                    )
                )
            if opc == ParamOpCode.rebind and len(evaled_vals) == 1:
                var rv = evaled_vals[0]
                if rtid_op.is_valid():
                    match rv:
                        case .int_val(iv, _):
                            return EvalResult.ok(PValue.int_val(iv, rtid_op))
                        case .dtype_val(dv):
                            return EvalResult.ok(
                                PValue.int_val(Int64(dv), rtid_op)
                            )
                        case .float_val(fb, _):
                            return EvalResult.ok(PValue.float_val(fb, rtid_op))
                        case .struct_val(_, sp):
                            return EvalResult.ok(PValue.struct_val(rtid_op, sp))
                        case .simd_val(sp, _):
                            return EvalResult.ok(PValue.simd_val(sp, rtid_op))
                        case _:
                            pass
                return EvalResult.ok(rv)
            if (
                opc == ParamOpCode.apply or opc == ParamOpCode.apply_result_slot
            ) and len(evaled_vals) >= 1:
                if case .generator_val(gd_raw, gspan) = evaled_vals[0]:
                    var gd = _unwrap_import_decl(dm, diag, gd_raw, span)
                    if dm.arenas.decls.is_valid_id(gd):
                        var gnm = dm.arenas.interner.resolve_ref(
                            dm.arenas.decls.get_entry(gd).name_sym
                        )
                        var n_rt = len(evaled_vals) - 1
                        if (
                            dm.is_std_package_decl(gd)
                            and n_rt == 0
                            and (
                                gnm == "is_defined"
                                or gnm == "get_defined_int"
                                or gnm == "get_defined_bool"
                                or gnm == "get_defined_string"
                            )
                        ):
                            var d_items = dm.arenas.param_exprs._snapshot_args(
                                gspan
                            )
                            var d_subs = List[PValue](capacity=len(d_items))
                            for di in range(len(d_items)):
                                var dr = _eval_mojoc_pe_with_apply[H](
                                    d_items[di],
                                    loop_iter_val,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    span,
                                    depth + 1,
                                )
                                if dr.kind == EvalOutcomeKind.error_poisoned:
                                    return dr^
                                d_subs.append(dr.value)
                            if len(d_subs) >= 1:
                                if case .some(dkey) = _mojoc_extract_string(
                                    d_subs[0], dm
                                ):
                                    if gnm == "is_defined":
                                        return EvalResult.ok(
                                            PValue.bool_val(
                                                cf_ctx.config.defines.is_defined(
                                                    dkey
                                                )
                                            )
                                        )
                                    if gnm == "get_defined_int":
                                        var def_i: Optional[Int64] = None
                                        if len(d_subs) >= 2:
                                            def_i = _mojoc_extract_int(
                                                d_subs[1], dm
                                            )
                                            if (
                                                not def_i
                                                and not cf_ctx.config.defines.is_defined(
                                                    dkey
                                                )
                                            ):
                                                return EvalResult.ok(d_subs[1])
                                        var idx_t_d = dm.arenas.types.intern(
                                            TypeKind.mlir_index_type()
                                        )
                                        return eval_defined_int(
                                            cf_ctx.config.defines,
                                            dkey,
                                            def_i,
                                            ctx,
                                            diag,
                                            span,
                                            idx_t_d,
                                        )
                                    if gnm == "get_defined_bool":
                                        var def_b: Optional[Bool] = None
                                        if len(d_subs) >= 2:
                                            if case .bool_val(bv) = d_subs[1]:
                                                def_b = bv
                                            elif case .struct_val(
                                                _, bsp
                                            ) = d_subs[1]:
                                                var bfa = dm.arenas.param_exprs._snapshot_args(
                                                    bsp
                                                )
                                                if (
                                                    len(bfa) == 1
                                                    and bfa[0].is_valid()
                                                    and Int(bfa[0].raw)
                                                    < len(
                                                        dm.arenas.param_exprs.nodes
                                                    )
                                                ):
                                                    if case .value(
                                                        .bool_val(bv)
                                                    ) = dm.arenas.param_exprs.nodes[
                                                        Int(bfa[0].raw)
                                                    ]:
                                                        def_b = bv
                                        return eval_defined_bool(
                                            cf_ctx.config.defines,
                                            dkey,
                                            def_b,
                                            ctx,
                                            diag,
                                            span,
                                        )
                                    if gnm == "get_defined_string":
                                        var def_s: Optional[String] = None
                                        if len(d_subs) >= 2:
                                            def_s = _mojoc_extract_string(
                                                d_subs[1], dm
                                            )
                                        return eval_defined_string(
                                            cf_ctx.config.defines,
                                            dkey,
                                            def_s,
                                            ctx,
                                            diag,
                                            span,
                                            dm.arenas.interner,
                                        )
                        if gnm == "range" and n_rt >= 1 and n_rt <= 3:
                            var r_ints = List[Int64](capacity=n_rt)
                            var r_ok = True
                            for ri in range(n_rt):
                                if case .some(iv) = _mojoc_extract_int(
                                    evaled_vals[1 + ri], dm
                                ):
                                    r_ints.append(iv)
                                else:
                                    r_ok = False
                                    break
                            if r_ok:
                                var r_start = Int64(0)
                                var r_stop = r_ints[0]
                                var r_step = Int64(1)
                                if n_rt == 2:
                                    r_start = r_ints[0]
                                    r_stop = r_ints[1]
                                elif n_rt == 3:
                                    r_start = r_ints[0]
                                    r_stop = r_ints[1]
                                    r_step = r_ints[2]
                                if r_step != 0:
                                    return EvalResult.ok(
                                        _mojoc_make_range_state(
                                            r_start, r_stop, r_step, rtid_op, dm
                                        )
                                    )
                        elif gnm == "__iter__" and n_rt == 1:
                            if case .some(rs) = _mojoc_extract_range_state(
                                evaled_vals[1], dm
                            ):
                                return EvalResult.ok(
                                    _mojoc_make_range_state(
                                        rs[0], rs[1], rs[2], rs[3], dm
                                    )
                                )
                        elif gnm == "paramfor_has_next":
                            if n_rt == 0:
                                return EvalResult.ok(evaled_vals[0])
                            if n_rt == 1:
                                if case .some(rs) = _mojoc_extract_range_state(
                                    evaled_vals[1], dm
                                ):
                                    var has_n = (
                                        rs[0]
                                        < rs[1] if rs[2]
                                        > 0 else rs[0]
                                        > rs[1]
                                    )
                                    return EvalResult.ok(PValue.bool_val(has_n))
                        elif gnm == "paramfor_next_value":
                            if n_rt == 0:
                                return EvalResult.ok(evaled_vals[0])
                            if n_rt == 1:
                                if case .some(rs) = _mojoc_extract_range_state(
                                    evaled_vals[1], dm
                                ):
                                    return EvalResult.ok(
                                        PValue.int_val(
                                            rs[0],
                                            dm.arenas.types.intern(
                                                TypeKind.mlir_index_type()
                                            ),
                                        )
                                    )
                        elif gnm == "paramfor_next_iter":
                            if n_rt == 0:
                                return EvalResult.ok(evaled_vals[0])
                            if n_rt == 1:
                                if case .some(rs) = _mojoc_extract_range_state(
                                    evaled_vals[1], dm
                                ):
                                    return EvalResult.ok(
                                        _mojoc_make_range_state(
                                            rs[0] + rs[2],
                                            rs[1],
                                            rs[2],
                                            rs[3],
                                            dm,
                                        )
                                    )
                        # General `.mojoc` `lit.fn` call evaluation
                        if gd not in cf_ctx.recursion.active_ct_calls:
                            if not dm.arenas.decls.has_signature(gd):
                                try:
                                    _ = dm.resolve_decl_signature(
                                        diag, gd, span
                                    )
                                except:
                                    pass
                            var ge = dm.arenas.decls.get_entry(gd).copy()
                            if (
                                ge.kind == DeclKind.fn_decl
                                and not ge.is_erroneous
                                and ge.source_kind
                                != DeclOriginSource.mojo_source
                                and dm.arenas.decls.has_signature(gd)
                            ):
                                var gsig = dm.arenas.decls.get_signature(
                                    gd
                                ).copy()
                                # Count expected runtime args; if 0 args supplied but fn expects >0, return fn ref.
                                var exp_rt_args = 0
                                var gft = dm.arenas.types.resolve_canonical(
                                    gsig.type_id
                                )
                                if gft.is_valid() and Int(gft.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    var g_args_sp = SliceSpan.EMPTY
                                    match dm.arenas.types.get(gft).kind:
                                        case .fn_type(_, asp, _, _):
                                            g_args_sp = asp
                                        case .generator_type(_, bt, _):
                                            var btc = dm.arenas.types.resolve_canonical(
                                                bt
                                            )
                                            if btc.is_valid() and Int(
                                                btc.raw
                                            ) < Int(dm.arenas.types.count()):
                                                if case .fn_type(
                                                    _, asp, _, _
                                                ) = dm.arenas.types.get(
                                                    btc
                                                ).kind:
                                                    g_args_sp = asp
                                        case _:
                                            pass
                                    exp_rt_args = Int(g_args_sp.count)
                                if n_rt == 0 and exp_rt_args > 0:
                                    return EvalResult.ok(evaled_vals[0])
                                var g_items = (
                                    dm.arenas.param_exprs._snapshot_args(gspan)
                                )
                                var cal_subs = List[PValue](
                                    capacity=len(g_items)
                                )
                                var cal_concrete = True
                                for gi in range(len(g_items)):
                                    var gr = _eval_mojoc_pe_with_apply[H](
                                        g_items[gi],
                                        loop_iter_val,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                        span,
                                        depth + 1,
                                    )
                                    if (
                                        gr.kind
                                        == EvalOutcomeKind.error_poisoned
                                    ):
                                        return gr^
                                    if not _pvalue_is_concrete(
                                        gr.value, dm
                                    ) and not _mojoc_extract_string(
                                        gr.value, dm
                                    ):
                                        cal_concrete = False
                                    cal_subs.append(gr.value)
                                if cal_concrete:
                                    var rt_call_vals = List[PValue](
                                        capacity=n_rt
                                    )
                                    for ri in range(n_rt):
                                        rt_call_vals.append(evaled_vals[1 + ri])
                                    var cp_view = dm.arenas.decls.decl_ids_view(
                                        gsig.param_decls
                                    )
                                    var parent_pdecls = List[DeclId]()
                                    if dm.arenas.decls.is_valid_id(
                                        ge.parent_decl
                                    ) and len(cal_subs) > len(cp_view):
                                        if not dm.arenas.decls.has_signature(
                                            ge.parent_decl
                                        ):
                                            try:
                                                _ = dm.resolve_decl_signature(
                                                    diag, ge.parent_decl, span
                                                )
                                            except:
                                                pass
                                        if dm.arenas.decls.has_signature(
                                            ge.parent_decl
                                        ):
                                            var ppv = dm.arenas.decls.decl_ids_view(
                                                dm.arenas.decls.get_signature(
                                                    ge.parent_decl
                                                ).param_decls
                                            )
                                            for ppi in range(len(ppv)):
                                                parent_pdecls.append(ppv[ppi])
                                    var method_subs = List[PValue]()
                                    var parent_sub_count = 0
                                    if len(parent_pdecls) > 0 and len(
                                        cal_subs
                                    ) >= len(parent_pdecls):
                                        parent_sub_count = len(parent_pdecls)
                                        for msi in range(
                                            parent_sub_count, len(cal_subs)
                                        ):
                                            method_subs.append(cal_subs[msi])
                                    else:
                                        for msi in range(len(cal_subs)):
                                            method_subs.append(cal_subs[msi])
                                    var wg_a = ctx.push_assumption_scope()
                                    var wf_a = ctx.push_frame()
                                    for ppi in range(parent_sub_count):
                                        ctx.bind_decl(
                                            parent_pdecls[ppi], cal_subs[ppi]
                                        )
                                    var sub_ev = _try_eval_mojoc_lit_fn_body[H](
                                        gd,
                                        ge,
                                        gsig,
                                        method_subs,
                                        rt_call_vals,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                        span,
                                        check_comptime_only=False,
                                    )
                                    ctx.pop_frame(wf_a)
                                    ctx.pop_assumption_scope(wg_a)
                                    if sub_ev:
                                        return sub_ev.take()
                elif len(evaled_vals) == 1:
                    return EvalResult.ok(evaled_vals[0])
            var nsp_op = dm.arenas.param_exprs.push_args(ImmSpan(evaled_pes))
            var folded_op = dm.arenas.param_exprs.fold_param_op(
                opc, nsp_op, rtid_op
            )
            return eval_param_expr_with_inliner(
                folded_op,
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
        case _:
            pass
    return eval_param_expr_with_inliner(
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


def _eval_mojoc_lit_fn_region[
    H: ComptimeEvalDispatch
](
    archive_idx: UInt16,
    reg_start: Int,
    reg_end: Int,
    fn_decl: DeclId,
    parent_decl: DeclId,
    sub_pes: List[ParamExprId],
    call_arg_vals: List[PValue],
    is_entry_block: Bool,
    check_comptime_only: Bool,
    mut ssa_vals: List[Optional[PValue]],
    mut steps: Int,
    max_steps: Int,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    loop_iter_val: Optional[PValue] = None,
    use_assert_cache: Bool = False,
) raises -> Tuple[Bool, Optional[EvalResult], Int, UInt8]:
    dm.mojoc.archives[Int(archive_idx)].ensure_raw_loaded()
    var cur_pos = reg_start
    var rc0 = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(cur_pos, reg_end)
    var reg = MLIRBytecodeFile.read_region_header(rc0)
    cur_pos = rc0.pos
    _ = rc0^
    if reg.num_blocks != 1:
        return (False, None, reg_end, UInt8(0))

    var rc1 = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(cur_pos, reg_end)
    var blk = MLIRBytecodeFile.read_block_header(rc1)
    cur_pos = rc1.pos
    _ = rc1^
    for ai in range(len(blk.args)):
        if is_entry_block and ai < len(call_arg_vals):
            ssa_vals.append(Optional(call_arg_vals[ai]))
        else:
            ssa_vals.append(None)

    var repl = IndexParameterReplacer.full(ImmSpan(sub_pes))

    for _ in range(blk.num_ops):
        steps += 1
        if steps > max_steps:
            cf_ctx.exec.assert_eval_hit_limit = True
            var did = ctx._emit_diag(
                diag,
                "comptime-step-limit",
                span,
                "comptime evaluation exceeded step limit",
            )
            return (True, Optional(EvalResult.failed(did)), reg_end, UInt8(3))

        var rc2 = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
            cur_pos, reg_end
        )
        var oh = dm.mojoc.archives[Int(archive_idx)].bc.read_op_header(rc2)
        cur_pos = rc2.pos
        _ = rc2^
        var bc_ops_idx = oh.op_name_idx
        var d_idx = Int(
            dm.mojoc.archives[Int(archive_idx)].bc.ops[bc_ops_idx].dialect_idx
        )
        var op_name = String(
            dm.mojoc.archives[Int(archive_idx)].bc.dialects[d_idx],
            ".",
            dm.mojoc.archives[Int(archive_idx)].bc.ops[bc_ops_idx].name,
        )

        if op_name == "kgen.param.assert":
            if oh.prop_idx < 0:
                if oh.num_regions > 0:
                    var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                        cur_pos, reg_end
                    )
                    dm.mojoc.archives[Int(archive_idx)].bc.skip_op_regions(
                        rsc, oh
                    )
                    cur_pos = rsc.pos
                    _ = rsc^
                if check_comptime_only:
                    continue
                return (False, None, reg_end, UInt8(0))
            var pc = dm.mojoc.archives[Int(archive_idx)].bc.prop_cursor(
                oh.prop_idx
            )
            var props = KgenParamAssertProps.read(pc)
            _ = pc^
            var cond_pe = dm.mojoc.lower_attr_with_fn_resolver(
                archive_idx, Int(props.cond), fn_decl, parent_decl, dm.arenas
            )
            cond_pe = repl.replace_expr(
                cond_pe,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.constraints,
                diag,
                span,
            )
            var cev = _eval_mojoc_pe_with_apply[H](
                cond_pe, loop_iter_val, dm, diag, ctx, cf_ctx, span
            )
            if cev.kind == EvalOutcomeKind.error_poisoned:
                return (True, Optional(cev^), reg_end, UInt8(3))
            var verdict = prove_bool_expr(
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                cev.value,
            )
            if verdict == TriBool.no:
                var msg = String("comptime assertion failed")
                var msg_pe = dm.mojoc.lower_attr_with_fn_resolver(
                    archive_idx,
                    Int(props.message),
                    fn_decl,
                    parent_decl,
                    dm.arenas,
                )
                msg_pe = repl.replace_expr(
                    msg_pe,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.constraints,
                    diag,
                    span,
                )
                var mev = _eval_mojoc_pe_with_apply[H](
                    msg_pe, loop_iter_val, dm, diag, ctx, cf_ctx, span
                )
                if mev.kind != EvalOutcomeKind.error_poisoned:
                    if case .string_val(msym) = mev.value:
                        var s = String(dm.arenas.interner.resolve_ref(msym))
                        if s.byte_length() > 0:
                            msg = s^
                var did = ctx._emit_diag(
                    diag, "comptime-assert-failed", span, msg
                )
                return (
                    True,
                    Optional(EvalResult.failed(did)),
                    reg_end,
                    UInt8(3),
                )
            if verdict == TriBool.unknown:
                if check_comptime_only:
                    continue
                return (False, None, reg_end, UInt8(0))

        elif op_name == "hlcf.comptime.if":
            if oh.prop_idx < 0:
                if oh.num_regions > 0:
                    var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                        cur_pos, reg_end
                    )
                    dm.mojoc.archives[Int(archive_idx)].bc.skip_op_regions(
                        rsc, oh
                    )
                    cur_pos = rsc.pos
                    _ = rsc^
                for _ in range(len(oh.results)):
                    ssa_vals.append(None)
                if check_comptime_only:
                    continue
                return (False, None, reg_end, UInt8(0))
            var pc = dm.mojoc.archives[Int(archive_idx)].bc.prop_cursor(
                oh.prop_idx
            )
            var props = HlcfComptimeIfProps.read(pc)
            _ = pc^
            var cond_attrs = dm.mojoc.get_attr_child_attrs(
                archive_idx, Int(props.conds), dm.arenas.interner
            )
            var target_ri = -1
            var cond_unknown = False
            for ci in range(len(cond_attrs)):
                var c_pe = dm.mojoc.lower_attr_with_fn_resolver(
                    archive_idx, cond_attrs[ci], fn_decl, parent_decl, dm.arenas
                )
                c_pe = repl.replace_expr(
                    c_pe,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.constraints,
                    diag,
                    span,
                )
                var cev = _eval_mojoc_pe_with_apply[H](
                    c_pe, loop_iter_val, dm, diag, ctx, cf_ctx, span
                )
                if cev.kind == EvalOutcomeKind.error_poisoned:
                    return (True, Optional(cev^), reg_end, UInt8(3))
                var cv = prove_bool_expr(
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    cev.value,
                )
                if cv == TriBool.yes:
                    target_ri = ci
                    break
                if cv == TriBool.unknown:
                    cond_unknown = True
                    break
            if cond_unknown:
                if oh.num_regions > 0:
                    var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                        cur_pos, reg_end
                    )
                    dm.mojoc.archives[Int(archive_idx)].bc.skip_op_regions(
                        rsc, oh
                    )
                    cur_pos = rsc.pos
                    _ = rsc^
                for _ in range(len(oh.results)):
                    ssa_vals.append(None)
                if check_comptime_only:
                    continue
                return (False, None, reg_end, UInt8(0))
            if target_ri < 0:
                target_ri = len(cond_attrs)
            if target_ri >= oh.num_regions:
                if oh.num_regions > 0:
                    var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                        cur_pos, reg_end
                    )
                    dm.mojoc.archives[Int(archive_idx)].bc.skip_op_regions(
                        rsc, oh
                    )
                    cur_pos = rsc.pos
                    _ = rsc^
                for _ in range(len(oh.results)):
                    ssa_vals.append(None)
                if len(oh.results) == 0 or check_comptime_only:
                    continue
                return (False, None, reg_end, UInt8(0))

            var r_cur = (
                oh.region_payload_start if oh.is_isolated_from_above else cur_pos
            )
            var r_limit = (
                oh.region_payload_start + oh.region_payload_len
            ) if oh.is_isolated_from_above else reg_end
            for ri in range(oh.num_regions):
                var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                    r_cur, r_limit
                )
                dm.mojoc.archives[Int(archive_idx)].bc._skip_region(rsc)
                var r_next = rsc.pos
                _ = rsc^
                if ri == target_ri:
                    var sub_res: Tuple[Bool, Optional[EvalResult], Int, UInt8]
                    var sub_limit = r_next
                    if oh.is_isolated_from_above:
                        var inner_ssa = List[Optional[PValue]]()
                        sub_res = _eval_mojoc_lit_fn_region[H](
                            archive_idx,
                            r_cur,
                            sub_limit,
                            fn_decl,
                            parent_decl,
                            sub_pes,
                            call_arg_vals,
                            False,
                            check_comptime_only,
                            inner_ssa,
                            steps,
                            max_steps,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            span,
                            loop_iter_val,
                            use_assert_cache,
                        )
                    else:
                        sub_res = _eval_mojoc_lit_fn_region[H](
                            archive_idx,
                            r_cur,
                            sub_limit,
                            fn_decl,
                            parent_decl,
                            sub_pes,
                            call_arg_vals,
                            False,
                            check_comptime_only,
                            ssa_vals,
                            steps,
                            max_steps,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                            span,
                            loop_iter_val,
                            use_assert_cache,
                        )
                    if sub_res[1]:
                        return (True, sub_res[1].copy(), reg_end, UInt8(3))
                    if sub_res[3] == 1 or sub_res[3] == 2:
                        return (True, None, reg_end, sub_res[3])
                    if not sub_res[0] and not check_comptime_only:
                        return (False, None, reg_end, UInt8(0))
                    r_cur = sub_limit if oh.is_isolated_from_above else r_next
                else:
                    r_cur = r_next
            cur_pos = (
                oh.region_payload_start + oh.region_payload_len
            ) if oh.is_isolated_from_above else r_cur
            for _ in range(len(oh.results)):
                ssa_vals.append(None)

        elif op_name == "hlcf.comptime.for":
            var r_cur = (
                oh.region_payload_start if oh.is_isolated_from_above else cur_pos
            )
            var r_limit = (
                oh.region_payload_start + oh.region_payload_len
            ) if oh.is_isolated_from_above else reg_end
            var body_start = -1
            var body_end = -1
            var else_start = -1
            var else_end = -1
            for ri in range(oh.num_regions):
                var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                    r_cur, r_limit
                )
                dm.mojoc.archives[Int(archive_idx)].bc._skip_region(rsc)
                var r_next = rsc.pos
                _ = rsc^
                if ri == 0:
                    body_start = r_cur
                    body_end = r_next
                elif ri == 1:
                    else_start = r_cur
                    else_end = r_next
                r_cur = r_next
            cur_pos = (
                oh.region_payload_start + oh.region_payload_len
            ) if oh.is_isolated_from_above else r_cur
            for _ in range(len(oh.results)):
                ssa_vals.append(None)

            var for_ok = False
            if oh.prop_idx >= 0 and body_start >= 0:
                var pc_f = dm.mojoc.archives[Int(archive_idx)].bc.prop_cursor(
                    oh.prop_idx
                )
                var iter_init_attr = -1
                if pc_f.remaining() >= 4:
                    _ = pc_f.read_bool()
                    _ = pc_f.read_bool()
                    _ = pc_f.read_varint()  # next_iter
                    _ = pc_f.read_varint()  # has_next
                    iter_init_attr = Int(pc_f.read_varint())
                _ = pc_f^
                if iter_init_attr >= 0:
                    var init_pe = dm.mojoc.lower_attr_with_fn_resolver(
                        archive_idx,
                        iter_init_attr,
                        fn_decl,
                        parent_decl,
                        dm.arenas,
                    )
                    init_pe = repl.replace_expr(
                        init_pe,
                        dm.arenas.param_exprs,
                        dm.arenas.types,
                        dm.arenas.origins,
                        dm.arenas.constraints,
                        diag,
                        span,
                    )
                    var init_ev = _eval_mojoc_pe_with_apply[H](
                        init_pe, loop_iter_val, dm, diag, ctx, cf_ctx, span
                    )
                    if init_ev.kind == EvalOutcomeKind.error_poisoned:
                        return (True, Optional(init_ev^), reg_end, UInt8(3))
                    if case .some(rs0) = _mojoc_extract_range_state(
                        init_ev.value, dm
                    ):
                        var cur_i = rs0[0]
                        var stop_i = rs0[1]
                        var step_i = rs0[2]
                        var r_tid = rs0[3]
                        var iter_count = 0
                        var goto_else = False
                        var loop_aborted = False
                        while iter_count < 512 and steps <= max_steps:
                            iter_count += 1
                            var cur_st = _mojoc_make_range_state(
                                cur_i, stop_i, step_i, r_tid, dm
                            )
                            var inner_ssa = List[Optional[PValue]]()
                            var b_res = _eval_mojoc_lit_fn_region[H](
                                archive_idx,
                                body_start,
                                body_end,
                                fn_decl,
                                parent_decl,
                                sub_pes,
                                call_arg_vals,
                                False,
                                check_comptime_only,
                                inner_ssa,
                                steps,
                                max_steps,
                                dm,
                                diag,
                                ctx,
                                cf_ctx,
                                span,
                                Optional(cur_st),
                                use_assert_cache,
                            )
                            if b_res[1]:
                                return (
                                    True,
                                    b_res[1].copy(),
                                    reg_end,
                                    UInt8(3),
                                )
                            if b_res[3] == 2:
                                goto_else = True
                                break
                            if b_res[3] == 1:
                                cur_i += step_i
                                continue
                            loop_aborted = True
                            break
                        if (
                            not goto_else
                            and not loop_aborted
                            and (iter_count >= 512 or steps > max_steps)
                        ):
                            cf_ctx.exec.assert_eval_hit_limit = True
                        if not loop_aborted and goto_else:
                            for_ok = True
                            if else_start >= 0:
                                var e_ssa = List[Optional[PValue]]()
                                var e_res = _eval_mojoc_lit_fn_region[H](
                                    archive_idx,
                                    else_start,
                                    else_end,
                                    fn_decl,
                                    parent_decl,
                                    sub_pes,
                                    call_arg_vals,
                                    False,
                                    check_comptime_only,
                                    e_ssa,
                                    steps,
                                    max_steps,
                                    dm,
                                    diag,
                                    ctx,
                                    cf_ctx,
                                    span,
                                    loop_iter_val,
                                    use_assert_cache,
                                )
                                if e_res[1]:
                                    return (
                                        True,
                                        e_res[1].copy(),
                                        reg_end,
                                        UInt8(3),
                                    )
            if not for_ok and not check_comptime_only:
                return (False, None, reg_end, UInt8(0))

        elif op_name == "hlcf.comptime.for.continue":
            if oh.num_regions > 0:
                var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                    cur_pos, reg_end
                )
                dm.mojoc.archives[Int(archive_idx)].bc.skip_op_regions(rsc, oh)
                cur_pos = rsc.pos
                _ = rsc^
            return (True, None, cur_pos, UInt8(1))

        elif op_name == "hlcf.comptime.for.goto.else":
            if oh.num_regions > 0:
                var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                    cur_pos, reg_end
                )
                dm.mojoc.archives[Int(archive_idx)].bc.skip_op_regions(rsc, oh)
                cur_pos = rsc.pos
                _ = rsc^
            return (True, None, cur_pos, UInt8(2))

        elif op_name == "kgen.param.constant":
            if oh.prop_idx < 0 or len(oh.results) != 1:
                for _ in range(len(oh.results)):
                    ssa_vals.append(None)
                if check_comptime_only:
                    continue
                return (False, None, reg_end, UInt8(0))
            var pc = dm.mojoc.archives[Int(archive_idx)].bc.prop_cursor(
                oh.prop_idx
            )
            var props = KgenParamConstantProps.read(pc)
            _ = pc^
            var v_pe = dm.mojoc.lower_attr_with_fn_resolver(
                archive_idx, Int(props.value), fn_decl, parent_decl, dm.arenas
            )
            v_pe = repl.replace_expr(
                v_pe,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.constraints,
                diag,
                span,
            )
            var vev = _eval_mojoc_pe_with_apply[H](
                v_pe, loop_iter_val, dm, diag, ctx, cf_ctx, span
            )
            if vev.kind == EvalOutcomeKind.error_poisoned:
                return (True, Optional(vev^), reg_end, UInt8(3))
            ssa_vals.append(Optional(vev.value))

        elif op_name == "lit.return":
            if oh.num_regions > 0:
                var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                    cur_pos, reg_end
                )
                dm.mojoc.archives[Int(archive_idx)].bc.skip_op_regions(rsc, oh)
                cur_pos = rsc.pos
                _ = rsc^
            if check_comptime_only and not is_entry_block:
                return (True, None, cur_pos, UInt8(0))
            if len(oh.operands) == 0:
                return (
                    True,
                    Optional(EvalResult.ok(PValue.none_val())),
                    cur_pos,
                    UInt8(3),
                )
            if len(oh.operands) == 1:
                var oi = oh.operands[0]
                if oi >= 0 and oi < len(ssa_vals) and ssa_vals[oi]:
                    return (
                        True,
                        Optional(EvalResult.ok(ssa_vals[oi].value())),
                        cur_pos,
                        UInt8(3),
                    )
            if check_comptime_only:
                return (True, None, cur_pos, UInt8(0))
            return (False, None, reg_end, UInt8(0))

        elif op_name == "hlcf.comptime.yield":
            if oh.num_regions > 0:
                var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                    cur_pos, reg_end
                )
                dm.mojoc.archives[Int(archive_idx)].bc.skip_op_regions(rsc, oh)
                cur_pos = rsc.pos
                _ = rsc^
            if len(oh.operands) == 0:
                return (True, None, cur_pos, UInt8(0))
            if check_comptime_only:
                return (True, None, cur_pos, UInt8(0))
            return (False, None, reg_end, UInt8(0))

        elif op_name == "lit.end_fn":
            return (True, None, cur_pos, UInt8(0))

        elif op_name == "lit.call":
            if oh.num_regions > 0:
                var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                    cur_pos, reg_end
                )
                dm.mojoc.archives[Int(archive_idx)].bc.skip_op_regions(rsc, oh)
                cur_pos = rsc.pos
                _ = rsc^
            for _ in range(len(oh.results)):
                ssa_vals.append(None)
            if check_comptime_only and oh.prop_idx >= 0:
                var pc = dm.mojoc.archives[Int(archive_idx)].bc.prop_cursor(
                    oh.prop_idx
                )
                var cprops = LitCallProps.read(pc)
                _ = pc^
                if cprops.callee >= 0:
                    var cal_pe = dm.mojoc.lower_attr_with_fn_resolver(
                        archive_idx,
                        Int(cprops.callee),
                        fn_decl,
                        parent_decl,
                        dm.arenas,
                    )
                    cal_pe = repl.replace_expr(
                        cal_pe,
                        dm.arenas.param_exprs,
                        dm.arenas.types,
                        dm.arenas.origins,
                        dm.arenas.constraints,
                        diag,
                        span,
                    )
                    var cal_ev = _eval_mojoc_pe_with_apply[H](
                        cal_pe, loop_iter_val, dm, diag, ctx, cf_ctx, span
                    )
                    if cal_ev.kind == EvalOutcomeKind.error_poisoned:
                        return (True, Optional(cal_ev^), reg_end, UInt8(3))
                    if case .generator_val(gd_raw, gspan) = cal_ev.value:
                        var gd = _unwrap_import_decl(dm, diag, gd_raw, span)
                        if (
                            dm.arenas.decls.is_valid_id(gd)
                            and gd not in cf_ctx.recursion.active_ct_calls
                        ):
                            if not dm.arenas.decls.has_signature(gd):
                                _ = dm.resolve_decl_signature(diag, gd, span)
                            var ge = dm.arenas.decls.get_entry(gd).copy()
                            if (
                                ge.kind == DeclKind.fn_decl
                                and not ge.is_erroneous
                                and ge.source_kind
                                != DeclOriginSource.mojo_source
                                and dm.arenas.decls.has_signature(gd)
                            ):
                                var gsig = dm.arenas.decls.get_signature(
                                    gd
                                ).copy()
                                var g_items = (
                                    dm.arenas.param_exprs._snapshot_args(gspan)
                                )
                                var cal_subs = List[PValue](
                                    capacity=len(g_items)
                                )
                                var cal_concrete = True
                                var any_cal_concrete = False
                                for gi in range(len(g_items)):
                                    var gr = _eval_mojoc_pe_with_apply[H](
                                        g_items[gi],
                                        loop_iter_val,
                                        dm,
                                        diag,
                                        ctx,
                                        cf_ctx,
                                        span,
                                    )
                                    if (
                                        gr.kind
                                        == EvalOutcomeKind.error_poisoned
                                    ):
                                        return (
                                            True,
                                            Optional(gr^),
                                            reg_end,
                                            UInt8(3),
                                        )
                                    if _pvalue_is_concrete(gr.value, dm):
                                        any_cal_concrete = True
                                    else:
                                        cal_concrete = False
                                    cal_subs.append(gr.value)
                                if (
                                    cal_concrete
                                    or (use_assert_cache and any_cal_concrete)
                                ) and (
                                    len(cal_subs) > 0
                                    or gsig.param_decls.is_empty()
                                    or not gsig.where_constraints.is_empty()
                                ):
                                    var cal_key = String(gd.raw) + "["
                                    for gi in range(len(cal_subs)):
                                        if gi > 0:
                                            cal_key += ","
                                        cal_key += _pvalue_spec_key(
                                            cal_subs[gi], dm
                                        )
                                    cal_key += "]"
                                    if (
                                        cal_key
                                        not in cf_ctx.memo.checked_fn_specs
                                    ):
                                        cf_ctx.memo.checked_fn_specs.add(
                                            cal_key
                                        )
                                        var cal_p_span = SliceSpan.EMPTY
                                        var has_cal_p_span = False
                                        var gf_tid = (
                                            dm.arenas.types.resolve_canonical(
                                                gsig.type_id
                                            )
                                        )
                                        if gf_tid.is_valid() and Int(
                                            gf_tid.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .fn_type(
                                                ps, _, _, _
                                            ) = dm.arenas.types.get(
                                                gf_tid
                                            ).kind:
                                                cal_p_span = ps
                                                has_cal_p_span = True
                                            elif case .generator_type(
                                                ps, _, _
                                            ) = dm.arenas.types.get(
                                                gf_tid
                                            ).kind:
                                                cal_p_span = ps
                                                has_cal_p_span = True
                                        var n_fn_cparams = Int(
                                            cal_p_span.count
                                        ) if has_cal_p_span else Int(
                                            gsig.param_decls.count
                                        )
                                        var parent_pdecls = List[DeclId]()
                                        if (
                                            dm.arenas.decls.is_valid_id(
                                                ge.parent_decl
                                            )
                                            and len(cal_subs) > n_fn_cparams
                                        ):
                                            if not dm.arenas.decls.has_signature(
                                                ge.parent_decl
                                            ):
                                                _ = dm.resolve_decl_signature(
                                                    diag, ge.parent_decl, span
                                                )
                                            if dm.arenas.decls.has_signature(
                                                ge.parent_decl
                                            ):
                                                var psig = dm.arenas.decls.get_signature(
                                                    ge.parent_decl
                                                ).copy()
                                                var ppv = dm.arenas.decls.decl_ids_view(
                                                    psig.param_decls
                                                )
                                                for ppi in range(len(ppv)):
                                                    parent_pdecls.append(
                                                        ppv[ppi]
                                                    )
                                        var method_subs = List[PValue]()
                                        var parent_sub_count = 0
                                        if len(parent_pdecls) > 0 and len(
                                            cal_subs
                                        ) >= len(parent_pdecls):
                                            parent_sub_count = len(
                                                parent_pdecls
                                            )
                                            for msi in range(
                                                parent_sub_count, len(cal_subs)
                                            ):
                                                method_subs.append(
                                                    cal_subs[msi]
                                                )
                                        else:
                                            for msi in range(len(cal_subs)):
                                                method_subs.append(
                                                    cal_subs[msi]
                                                )
                                        var cp_view = (
                                            dm.arenas.decls.decl_ids_view(
                                                gsig.param_decls
                                            )
                                        )
                                        if (
                                            cal_concrete
                                            and not gsig.where_constraints.is_empty()
                                            and len(method_subs) <= len(cp_view)
                                        ):
                                            var wg = ctx.push_assumption_scope()
                                            var wf = ctx.push_frame()
                                            for ppi in range(parent_sub_count):
                                                ctx.bind_decl(
                                                    parent_pdecls[ppi],
                                                    cal_subs[ppi],
                                                )
                                            var cal_slot_filled = List[Bool](
                                                capacity=len(cp_view)
                                            )
                                            for cpi in range(len(cp_view)):
                                                if cpi < len(method_subs):
                                                    ctx.bind_decl(
                                                        cp_view[cpi],
                                                        method_subs[cpi],
                                                    )
                                                    cal_slot_filled.append(True)
                                                else:
                                                    cal_slot_filled.append(
                                                        False
                                                    )
                                            var w_tok = (
                                                ctx.begin_speculative_diags()
                                            )
                                            var werr = (
                                                _discharge_fn_where_constraints[
                                                    H
                                                ](
                                                    gd,
                                                    gsig,
                                                    cal_p_span,
                                                    method_subs,
                                                    len(method_subs)
                                                    == n_fn_cparams,
                                                    dm,
                                                    diag,
                                                    ctx,
                                                    cf_ctx,
                                                    span,
                                                    cal_slot_filled,
                                                )
                                            )
                                            var wv_err = ctx.end_speculative_diags_commit_matching(
                                                w_tok,
                                                diag,
                                                "where-violated",
                                            )
                                            ctx.pop_frame(wf)
                                            ctx.pop_assumption_scope(wg)
                                            if wv_err:
                                                return (
                                                    True,
                                                    Optional(
                                                        EvalResult.failed(
                                                            wv_err.value()
                                                        )
                                                    ),
                                                    reg_end,
                                                    UInt8(3),
                                                )
                                            _ = werr
                                        var sub_assert_key = String("")
                                        if use_assert_cache:
                                            sub_assert_key = (
                                                String(gd.raw) + "|"
                                            )
                                            for ppi in range(parent_sub_count):
                                                if ppi > 0:
                                                    sub_assert_key += ","
                                                sub_assert_key += (
                                                    _pvalue_spec_key(
                                                        cal_subs[ppi], dm
                                                    )
                                                )
                                            sub_assert_key += "|"
                                            for msi in range(len(method_subs)):
                                                if msi > 0:
                                                    sub_assert_key += ","
                                                sub_assert_key += (
                                                    _pvalue_spec_key(
                                                        method_subs[msi], dm
                                                    )
                                                )
                                            sub_assert_key += (
                                                _defines_fingerprint(
                                                    cf_ctx.config.defines
                                                )
                                            )
                                            if case .some(sub_cached) = (
                                                dm.mojoc_assert_cache.find(
                                                    sub_assert_key
                                                )
                                            ):
                                                if not sub_cached[0]:
                                                    var cdid = ctx._emit_diag(
                                                        diag,
                                                        "comptime-assert-failed",
                                                        span,
                                                        sub_cached[1],
                                                    )
                                                    return (
                                                        True,
                                                        Optional(
                                                            EvalResult.failed(
                                                                cdid
                                                            )
                                                        ),
                                                        reg_end,
                                                        UInt8(3),
                                                    )
                                                continue
                                        var prev_sub_hit_limit = (
                                            cf_ctx.exec.assert_eval_hit_limit
                                        )
                                        cf_ctx.exec.assert_eval_hit_limit = (
                                            False
                                        )
                                        var wg2 = ctx.push_assumption_scope()
                                        var wf2 = ctx.push_frame()
                                        for ppi in range(parent_sub_count):
                                            ctx.bind_decl(
                                                parent_pdecls[ppi],
                                                cal_subs[ppi],
                                            )
                                        var sub_res = _try_eval_mojoc_lit_fn_body[
                                            H
                                        ](
                                            gd,
                                            ge,
                                            gsig,
                                            method_subs,
                                            List[PValue](),
                                            dm,
                                            diag,
                                            ctx,
                                            cf_ctx,
                                            span,
                                            check_comptime_only=True,
                                            use_assert_cache=use_assert_cache,
                                        )
                                        ctx.pop_frame(wf2)
                                        ctx.pop_assumption_scope(wg2)
                                        var sub_hit_limit = (
                                            cf_ctx.exec.assert_eval_hit_limit
                                        )
                                        if sub_res:
                                            var lrv = sub_res.take()
                                            if (
                                                lrv.kind
                                                == EvalOutcomeKind.error_poisoned
                                            ):
                                                if use_assert_cache:
                                                    var ldid = _eval_diag_id(
                                                        lrv
                                                    )
                                                    if diag.has_record(ldid):
                                                        var lcode = (
                                                            diag.get_record(
                                                                ldid
                                                            ).code
                                                        )
                                                        if (
                                                            lcode
                                                            == "comptime-assert-failed"
                                                        ):
                                                            dm.mojoc_assert_cache[
                                                                sub_assert_key
                                                            ] = (
                                                                False,
                                                                diag.get_record(
                                                                    ldid
                                                                ).message,
                                                            )
                                                        elif (
                                                            lcode
                                                            == "comptime-recursion-limit"
                                                            or lcode
                                                            == "comptime-step-limit"
                                                        ):
                                                            cf_ctx.exec.assert_eval_hit_limit = (
                                                                True
                                                            )
                                                            continue
                                                cf_ctx.exec.assert_eval_hit_limit = (
                                                    prev_sub_hit_limit
                                                    or sub_hit_limit
                                                )
                                                return (
                                                    True,
                                                    Optional(lrv^),
                                                    reg_end,
                                                    UInt8(3),
                                                )
                                        if (
                                            use_assert_cache
                                            and not sub_hit_limit
                                        ):
                                            dm.mojoc_assert_cache[
                                                sub_assert_key
                                            ] = (True, String(""))
                                        cf_ctx.exec.assert_eval_hit_limit = (
                                            prev_sub_hit_limit or sub_hit_limit
                                        )

        else:
            if oh.num_regions > 0:
                var rsc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
                    cur_pos, reg_end
                )
                dm.mojoc.archives[Int(archive_idx)].bc.skip_op_regions(rsc, oh)
                cur_pos = rsc.pos
                _ = rsc^
            for _ in range(len(oh.results)):
                ssa_vals.append(None)

    return (True, None, cur_pos, UInt8(0))


def _try_eval_mojoc_lit_fn_body[
    H: ComptimeEvalDispatch
](
    fn_decl: DeclId,
    fe: DeclEntry,
    fsig: DeclSignature,
    resolved_sub_vals: List[PValue],
    call_arg_vals: List[PValue],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    check_comptime_only: Bool = False,
    use_assert_cache: Bool = False,
) -> Optional[EvalResult]:
    if dm.mojoc.decl_op_kind(fn_decl) != MojocOpKind.lit_fn:
        return None
    var arch_opt = dm.mojoc.decl_to_archive.find(fn_decl)
    if not arch_opt:
        return None
    var archive_idx = arch_opt.value()
    var reg_off = BytecodeHandleCodec.region_offset(fe.bytecode_handle)
    if reg_off == 0:
        return None

    var call_cap = Int(ctx.budget.max_call_depth)
    if call_cap > 58:
        call_cap = 58
    if len(cf_ctx.recursion.active_ct_calls) >= call_cap:
        cf_ctx.exec.assert_eval_hit_limit = True
        var did = ctx._emit_diag(
            diag,
            "comptime-recursion-limit",
            span,
            "comptime call exceeded recursion limit",
        )
        return EvalResult.failed(did)

    var reg_start: Int
    var reg_end: Int
    try:
        dm.mojoc.archives[Int(archive_idx)].ensure_raw_loaded()
        var bc_len = dm.mojoc.archives[Int(archive_idx)].bc.raw_len()
        var sc = dm.mojoc.archives[Int(archive_idx)].bc.cursor_at(
            reg_off, bc_len
        )
        var sec = MLIRBytecodeFile.read_section_header(sc)
        _ = sc^
        reg_start = sec.payload_start
        reg_end = sec.payload_start + sec.payload_len
    except err:
        var did = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            span,
            String(err),
        )
        return EvalResult.failed(did)

    var pdecls = dm.arenas.decls.decl_ids_view(fsig.param_decls)
    var sub_pes = List[ParamExprId](capacity=len(resolved_sub_vals))
    for si in range(len(resolved_sub_vals)):
        sub_pes.append(
            _pvalue_to_param_expr(dm.arenas.param_exprs, resolved_sub_vals[si])
        )

    cf_ctx.recursion.active_ct_calls.append(fn_decl)
    var fdepth = ctx.push_frame()
    for pi in range(len(pdecls)):
        if pi < len(resolved_sub_vals):
            ctx.bind_decl(pdecls[pi], resolved_sub_vals[pi])
            var p_sym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
            if p_sym != 0:
                ctx.bind_local(p_sym, resolved_sub_vals[pi])

    var ssa_vals = List[Optional[PValue]]()
    var steps = 0
    var max_steps = Int(ctx.budget.max_steps)
    if max_steps <= 0:
        max_steps = 4096
    var out_res: Optional[EvalResult] = None
    try:
        var r = _eval_mojoc_lit_fn_region[H](
            archive_idx,
            reg_start,
            reg_end,
            fn_decl,
            fe.parent_decl,
            sub_pes,
            call_arg_vals,
            True,
            check_comptime_only,
            ssa_vals,
            steps,
            max_steps,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            use_assert_cache=use_assert_cache,
        )
        if r[0] and r[1]:
            out_res = r[1].copy()
    except err:
        var did = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            span,
            String(err),
        )
        out_res = EvalResult.failed(did)

    ctx.pop_frame(fdepth)
    _ = cf_ctx.recursion.active_ct_calls.pop()
    return out_res^


def _pe_to_concrete_pval_for_assert(
    pe: ParamExprId, dm: DeclMaterializer
) -> Optional[PValue]:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(pv):
            match pv:
                case .ellipsis_val() | .error_pval(_) | .symbolic_param_expr(_):
                    return None
                case _:
                    if _pvalue_is_concrete(pv, dm):
                        return pv
                    return None
        case .type_param(tv, _):
            var pv = PValue.type_val(tv)
            if _pvalue_is_concrete(pv, dm):
                return pv
            return None
        case _:
            return None


def check_mojoc_fn_comptime_asserts_impl[
    H: ComptimeEvalDispatch
](
    fn_decl: DeclId,
    struct_decl: DeclId,
    struct_pspan: SliceSpan,
    resolved_fn_params: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ctx: EvalContext,
    span: FileSpan,
    defines: DefinesTable = DefinesTable(),
    target: TargetDescriptor = _get_host_target_descriptor(),
) -> Optional[String]:
    """Speculatively checks `kgen.param.assert` ops inside a concrete `.mojoc`
    `lit.fn` (and its static `lit.call` helpers) with bounded fuel and zero
    leaked diagnostics. Returns `Some(msg)` only when a `kgen.param.assert`
    provably evaluates to `False`.
    """
    if not dm.arenas.decls.is_valid_id(
        fn_decl
    ) or not dm.arenas.decls.has_signature(fn_decl):
        return None
    var fe = dm.arenas.decls.get_entry(fn_decl).copy()
    if (
        fe.source_kind != DeclOriginSource.mojoc_bytecode
        or fe.is_erroneous
        or fe.kind != DeclKind.fn_decl
    ):
        return None
    if dm.mojoc.decl_op_kind(fn_decl) != MojocOpKind.lit_fn:
        return None
    if BytecodeHandleCodec.region_offset(fe.bytecode_handle) == 0:
        return None
    if struct_pspan.is_empty() and len(resolved_fn_params) == 0:
        return None

    var eff_struct_decl = _unwrap_import_decl(dm, diag, struct_decl, span)
    var struct_pdecls = List[DeclId]()
    var struct_vals = List[PValue]()
    var any_concrete_param = False
    if (
        dm.arenas.decls.is_valid_id(eff_struct_decl)
        and dm.arenas.decls.has_signature(eff_struct_decl)
        and not struct_pspan.is_empty()
    ):
        var spv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(eff_struct_decl).param_decls
        )
        var sargs = dm.arenas.types.param_slice_view(struct_pspan)
        if len(sargs) < len(spv):
            return None
        for i in range(len(spv)):
            var pv_opt = _pe_to_concrete_pval_for_assert(sargs[i], dm)
            struct_pdecls.append(spv[i])
            if pv_opt:
                struct_vals.append(pv_opt.value())
                any_concrete_param = True
            else:
                struct_vals.append(PValue.symbolic_param_expr(sargs[i]))

    var fn_vals = List[PValue](capacity=len(resolved_fn_params))
    for i in range(len(resolved_fn_params)):
        var pv_opt = _pe_to_concrete_pval_for_assert(resolved_fn_params[i], dm)
        if pv_opt:
            fn_vals.append(pv_opt.value())
            any_concrete_param = True
        else:
            fn_vals.append(PValue.symbolic_param_expr(resolved_fn_params[i]))
    if not any_concrete_param:
        return None

    _ = ctx
    var cache_key = String(fn_decl.raw) + "|"
    for i in range(len(struct_vals)):
        if i > 0:
            cache_key += ","
        cache_key += _pvalue_spec_key(struct_vals[i], dm)
    cache_key += "|"
    for i in range(len(fn_vals)):
        if i > 0:
            cache_key += ","
        cache_key += _pvalue_spec_key(fn_vals[i], dm)
    cache_key += _defines_fingerprint(defines)
    if case .some(cached) = dm.mojoc_assert_cache.find(cache_key):
        if cached[0]:
            return None
        return Optional(cached[1])

    var fsig = dm.arenas.decls.get_signature(fn_decl).copy()
    var tmp_budget = EvalBudget.default_checker()
    tmp_budget.max_steps = 4096
    tmp_budget.max_call_depth = 8
    var tmp_ctx = EvalContext(tmp_budget^, WhereAssumptionSet.empty())
    var tmp_cf = ComptimeCFContext(defines.copy(), target.copy())
    var _sp_mojoc_assert = diag.begin_spec_scope()
    var sp_tok = tmp_ctx.begin_speculative_diags()
    var wg = tmp_ctx.push_assumption_scope()
    var wf = tmp_ctx.push_frame()
    for si in range(len(struct_pdecls)):
        if struct_pdecls[si].is_valid():
            tmp_ctx.bind_decl(struct_pdecls[si], struct_vals[si])
            var spsym = dm.arenas.decls.get_entry(struct_pdecls[si]).name_sym
            if spsym != 0:
                tmp_ctx.bind_local(spsym, struct_vals[si])
    var lit_res = _try_eval_mojoc_lit_fn_body[H](
        fn_decl,
        fe,
        fsig,
        fn_vals,
        List[PValue](),
        dm,
        diag,
        tmp_ctx,
        tmp_cf,
        span,
        check_comptime_only=True,
        use_assert_cache=True,
    )
    var fail_msg = String("")
    var saw_limit = tmp_cf.exec.assert_eval_hit_limit
    if lit_res:
        var lrv = lit_res.take()
        if lrv.kind == EvalOutcomeKind.error_poisoned:
            var edid = _eval_diag_id(lrv)
            if diag.has_record(edid):
                var ecode = diag.get_record(edid).code
                if ecode == "comptime-assert-failed":
                    fail_msg = diag.get_record(edid).message
                elif (
                    ecode == "comptime-step-limit"
                    or ecode == "comptime-recursion-limit"
                ):
                    saw_limit = True
    tmp_ctx.pop_frame(wf)
    tmp_ctx.pop_assumption_scope(wg)
    tmp_ctx.discard_speculative_diags(sp_tok, diag)
    tmp_ctx.end_speculative_diags(sp_tok, diag, commit=False)
    diag.end_spec_scope_rollback(_sp_mojoc_assert)

    if fail_msg != "":
        dm.mojoc_assert_cache[cache_key] = (False, fail_msg)
        return Optional(fail_msg^)
    if not saw_limit:
        dm.mojoc_assert_cache[cache_key] = (True, String(""))
    return None


def _make_symbolic_apply_fn_eval_result(
    fn_decl: DeclId,
    ft: TypeId,
    fn_meta: FnMetadata,
    resolved_sub_vals: List[PValue],
    call_arg_vals: List[PValue],
    receiver_is_instance: Bool,
    receiver_val: Optional[PValue],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> EvalResult:
    var ret_tid = dm.arenas.types.type_type()
    var fn_arg_span = SliceSpan.EMPTY
    var fn_has_gen_params = False
    if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
        if case .fn_type(fa_sp, _, rtid, _) = dm.arenas.types.get(ft).kind:
            ret_tid = rtid
            fn_arg_span = fa_sp
        elif case .generator_type(gp_sp, body_tid, _) = dm.arenas.types.get(
            ft
        ).kind:
            fn_has_gen_params = not gp_sp.is_empty()
            var bt = dm.arenas.types.resolve_canonical(body_tid)
            if bt.is_valid() and Int(bt.raw) < Int(dm.arenas.types.count()):
                if case .fn_type(fa_sp, _, rtid, _) = dm.arenas.types.get(
                    bt
                ).kind:
                    ret_tid = rtid
                    fn_arg_span = fa_sp
    var eff_ret_tid = ret_tid
    var all_sub_unbound = True
    for si in range(len(resolved_sub_vals)):
        var is_unb_si = False
        match resolved_sub_vals[si]:
            case .ellipsis_val():
                is_unb_si = True
            case .symbolic_param_expr(su_pe):
                if su_pe.is_valid() and Int(su_pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(su_pe.raw)]:
                        case .param_decl_ref(su_pd, _):
                            if (
                                dm.arenas.decls.is_valid_id(su_pd)
                                and dm.arenas.decls.get_entry(su_pd).parent_decl
                                == fn_decl
                            ):
                                is_unb_si = True
                        case .param_index_ref(0, _, _):
                            is_unb_si = True
                        case _:
                            pass
            case _:
                pass
        if not is_unb_si:
            all_sub_unbound = False
            break
    var inferred_ret_from_arg = False
    if (
        all_sub_unbound
        and fn_has_gen_params
        and not fn_arg_span.is_empty()
        and ret_tid.is_valid()
    ):
        var ret_can = dm.arenas.types.resolve_canonical(ret_tid)
        var a_specs_sym = dm.arenas.types.fn_param_slice_view(fn_arg_span)
        var arg_off_sym = 1 if (
            receiver_is_instance and not fn_meta.is_static
        ) else 0
        for ai in range(len(call_arg_vals)):
            var spec_i = ai + arg_off_sym
            if spec_i >= len(a_specs_sym):
                break
            var arg_spec_can = dm.arenas.types.resolve_canonical(
                a_specs_sym[spec_i].type_id
            )
            if arg_spec_can.is_valid() and arg_spec_can == ret_can:
                var inferred_arg_t = TypeId.INVALID
                match call_arg_vals[ai]:
                    case .int_val(_, iv_t):
                        inferred_arg_t = iv_t
                    case .float_val(_, fv_t):
                        inferred_arg_t = fv_t
                    case .struct_val(sv_t, _):
                        inferred_arg_t = sv_t
                    case .symbolic_param_expr(spe_a):
                        if spe_a.is_valid() and Int(spe_a.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(spe_a.raw)]:
                                case .apply(_, _, pe_t):
                                    inferred_arg_t = pe_t
                                case .param_op(_, _, pe_t):
                                    inferred_arg_t = pe_t
                                case .param_decl_ref(_, pe_t):
                                    inferred_arg_t = pe_t
                                case .param_index_ref(_, _, pe_t):
                                    inferred_arg_t = pe_t
                                case _:
                                    pass
                    case _:
                        pass
                if (
                    inferred_arg_t.is_valid()
                    and inferred_arg_t != dm.arenas.types.type_type()
                    and not dm.arenas.types.is_error_type(inferred_arg_t)
                ):
                    eff_ret_tid = inferred_arg_t
                    inferred_ret_from_arg = True
                    break
    if not inferred_ret_from_arg and len(resolved_sub_vals) > 0:
        var r_pes = List[ParamExprId](capacity=len(resolved_sub_vals))
        for si in range(len(resolved_sub_vals)):
            r_pes.append(
                _pvalue_to_param_expr(
                    dm.arenas.param_exprs, resolved_sub_vals[si]
                )
            )
        var ret_repl = IndexParameterReplacer.full(ImmSpan(r_pes))
        eff_ret_tid = ret_repl.replace_type(
            ret_tid,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.origins,
            dm.arenas.constraints,
            diag,
            span,
        )
        if dm.arenas.decls.is_valid_id(
            fn_decl
        ) and dm.arenas.decls.has_signature(fn_decl):
            var fn_pds = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(fn_decl).param_decls
            )
            var dmap = Dict[DeclId, ParamExprId]()
            for si in range(min(len(fn_pds), len(r_pes))):
                if fn_pds[si].is_valid() and r_pes[si].is_valid():
                    dmap[fn_pds[si]] = r_pes[si]
            if len(dmap) > 0 and eff_ret_tid.is_valid():
                var dhook = DeclMapSubstHook(
                    dmap, fold_ops=True, unwrap_upcast=False
                )
                eff_ret_tid = TypeId(
                    run_ir_transform(
                        DAG_KIND_TYPE,
                        eff_ret_tid.raw,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        dhook,
                    )
                )
    var fn_ref = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(
            fn_decl, ft if ft.is_valid() else dm.arenas.types.type_type()
        )
    )
    var apply_args = List[ParamExprId](
        capacity=len(resolved_sub_vals)
        + len(call_arg_vals)
        + (
            1 if (
                receiver_is_instance
                and not fn_meta.is_static
                and Bool(receiver_val)
            ) else 0
        )
    )
    for si in range(len(resolved_sub_vals)):
        apply_args.append(
            _pvalue_to_param_expr(dm.arenas.param_exprs, resolved_sub_vals[si])
        )
    if receiver_is_instance and not fn_meta.is_static:
        if case .some(rv) = receiver_val:
            apply_args.append(_pvalue_to_param_expr(dm.arenas.param_exprs, rv))
    for ai in range(len(call_arg_vals)):
        apply_args.append(
            _pvalue_to_param_expr(dm.arenas.param_exprs, call_arg_vals[ai])
        )
    var res_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.apply(
            fn_ref,
            dm.arenas.param_exprs.push_args(ImmSpan(apply_args)),
            eff_ret_tid,
        )
    )
    if _type_id_may_be_float(
        eff_ret_tid, dm.arenas.types, dm.arenas.param_exprs
    ):
        dm.arenas.param_exprs.mark_may_be_float(res_pe)
    return EvalResult.ok(PValue.symbolic_param_expr(res_pe))


def _eval_comptime_fn_call[
    H: ComptimeEvalDispatch
](
    in_fn_decl: DeclId,
    sub_arg_vals: List[Tuple[UInt32, PValue]],
    call_arg_vals: List[PValue],
    has_runtime_var_arg: Bool,
    runtime_var_name: String,
    is_unevaluated: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    call_arg_kws: List[UInt32] = List[UInt32](),
    enclosing_struct_decls: List[DeclId] = List[DeclId](),
    enclosing_struct_vals: List[PValue] = List[PValue](),
    enclosing_struct_concrete: Bool = True,
    receiver_is_instance: Bool = False,
    receiver_val: Optional[PValue] = None,
    require_comptime: Bool = True,
) -> EvalResult:
    var fn_decl = _unwrap_import_decl(dm, diag, in_fn_decl, span)
    if not dm.arenas.decls.is_valid_id(fn_decl):
        return EvalResult.ok(PValue.none_val())
    try:
        _ = dm.resolve_decl_signature(diag, fn_decl, span)
    except err:
        var did = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            span,
            String(err),
        )
        return EvalResult.failed(did)
    var fe = dm.arenas.decls.get_entry(fn_decl).copy()
    if fe.is_erroneous:
        return EvalResult.failed(fe.primary_diag)
    var fn_name = String(dm.arenas.interner.resolve_ref(fe.name_sym))
    if (
        not cf_ctx.config.strict_target_asserts
        and fn_name == "unsupported_target_error"
        and dm.is_std_package_decl(fn_decl)
    ):
        return EvalResult.ok(PValue.none_val())
    if (
        receiver_is_instance
        and len(call_arg_vals) == 0
        and dm.arenas.decls.is_valid_id(fe.parent_decl)
        and dm.arenas.std_symbols.is_kind(
            _unwrap_import_decl(dm, diag, fe.parent_decl, span),
            StdSymbolKind.dtype,
        )
    ):
        if case .some(rv_dt) = receiver_val:
            if case .some(dt_c) = _unwrap_dtype_from_pvalue(rv_dt, dm):
                if dt_c != 0:
                    var is_non_idx_int = (dt_c & 0x80) != 0
                    var is_int_dt = dt_c == 3 or dt_c == 4 or is_non_idx_int
                    var is_fp_dt = is_floating_dtype_code(dt_c)
                    if fn_name == "_is_non_index_integral":
                        return EvalResult.ok(PValue.bool_val(is_non_idx_int))
                    if fn_name == "is_integral":
                        return EvalResult.ok(PValue.bool_val(is_int_dt))
                    if fn_name == "is_unsigned":
                        return EvalResult.ok(
                            PValue.bool_val(
                                dt_c == 4
                                or (is_non_idx_int and (dt_c & 1) == 0)
                            )
                        )
                    if fn_name == "is_signed":
                        return EvalResult.ok(
                            PValue.bool_val(
                                is_fp_dt
                                or dt_c == 3
                                or (is_non_idx_int and (dt_c & 1) != 0)
                            )
                        )
                    if fn_name == "is_floating_point":
                        return EvalResult.ok(PValue.bool_val(is_fp_dt))
                    if fn_name == "is_half_float":
                        return EvalResult.ok(
                            PValue.bool_val(dt_c == 79 or dt_c == 80)
                        )
                    if fn_name == "is_float8":
                        return EvalResult.ok(
                            PValue.bool_val(dt_c >= 73 and dt_c <= 78)
                        )
                    if fn_name == "is_numeric":
                        return EvalResult.ok(
                            PValue.bool_val(is_int_dt or is_fp_dt)
                        )
    if not dm.arenas.decls.has_signature(fn_decl):
        return EvalResult.ok(
            PValue.symbolic_param_expr(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(
                        fn_decl, dm.arenas.types.type_type()
                    )
                )
            )
        )

    var fsig = dm.arenas.decls.get_signature(fn_decl).copy()
    var ft = dm.arenas.types.resolve_canonical(fsig.type_id)
    var fn_meta = FnMetadata(
        False,
        TypeId.INVALID,
        False,
        False,
        False,
        False,
        False,
        False,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
    )
    var p_span = SliceSpan.EMPTY
    var a_span = SliceSpan.EMPTY
    var cur_ft = ft
    for _ in range(4):
        if not cur_ft.is_valid() or Int(cur_ft.raw) >= Int(
            dm.arenas.types.count()
        ):
            break
        if case .fn_type(ps, aspan, _, meta_idx) = dm.arenas.types.get(
            cur_ft
        ).kind:
            if p_span.is_empty():
                p_span = ps
            a_span = aspan
            fn_meta = dm.arenas.types.fn_metadata(meta_idx)
            break
        if case .generator_type(ps, body_tid, _) = dm.arenas.types.get(
            cur_ft
        ).kind:
            p_span = ps
            cur_ft = dm.arenas.types.resolve_canonical(body_tid)
            continue
        break

    if not require_comptime and (fn_meta.is_raising or fn_meta.is_async):
        return EvalResult.ok(
            PValue.symbolic_param_expr(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(
                        fn_decl, dm.arenas.types.type_type()
                    )
                )
            )
        )
    var elig = check_comptime_call_eligibility(
        fn_meta,
        fn_name,
        has_runtime_var_arg,
        runtime_var_name,
        is_unevaluated,
        dm.arenas.types,
        dm.arenas.origins,
        ctx,
        diag,
        span,
    )
    if elig[0]:
        return EvalResult.failed(elig[0].value())

    var slot_res = _resolve_fn_param_slots[H](
        fn_decl,
        fsig,
        p_span,
        sub_arg_vals,
        len(call_arg_vals),
        dm,
        diag,
        ctx,
        cf_ctx,
        span,
        call_arg_kws=call_arg_kws,
        receiver_is_instance=receiver_is_instance,
    )
    if slot_res.err_diag:
        return EvalResult.failed(slot_res.err_diag.value())
    var resolved_sub_vals = slot_res.sub_vals.copy()
    var all_concrete = slot_res.all_concrete and enclosing_struct_concrete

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
    if not fsig.where_constraints.is_empty():
        var wfdepth = ctx.push_frame()
        var pdecls = dm.arenas.decls.decl_ids_view(fsig.param_decls)
        for pi in range(len(pdecls)):
            if pi < len(resolved_sub_vals) and (
                pi >= len(slot_res.slot_filled) or slot_res.slot_filled[pi]
            ):
                ctx.bind_decl(pdecls[pi], resolved_sub_vals[pi])
                var p_sym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
                if p_sym != 0:
                    ctx.bind_local(p_sym, resolved_sub_vals[pi])
        var werr = _discharge_fn_where_constraints[H](
            fn_decl,
            fsig,
            p_span,
            resolved_sub_vals,
            all_concrete,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
            slot_res.slot_filled,
            enclosing_struct_vals=enclosing_struct_vals,
        )
        ctx.pop_frame(wfdepth)
        if werr:
            ctx.pop_frame(struct_fdepth)
            ctx.pop_assumption_scope(wguard)
            return EvalResult.failed(werr.value())

    if fe.source_kind != DeclOriginSource.mojo_source:
        var lit_res = _try_eval_mojoc_lit_fn_body[H](
            fn_decl,
            fe,
            fsig,
            resolved_sub_vals,
            call_arg_vals,
            dm,
            diag,
            ctx,
            cf_ctx,
            span,
        )
        ctx.pop_frame(struct_fdepth)
        ctx.pop_assumption_scope(wguard)
        if lit_res:
            return lit_res.take()
        var has_unfilled_fn_slot = False
        for sfi in range(len(slot_res.slot_filled)):
            if not slot_res.slot_filled[sfi]:
                has_unfilled_fn_slot = True
                break
        if has_unfilled_fn_slot:
            var mojoc_ret_t = dm.arenas.types.none_type()
            if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
                if case .fn_type(_, _, rt_m, _) = dm.arenas.types.get(ft).kind:
                    mojoc_ret_t = rt_m
                elif case .generator_type(_, bt_m, _) = dm.arenas.types.get(
                    ft
                ).kind:
                    var btc_m = dm.arenas.types.resolve_canonical(bt_m)
                    if btc_m.is_valid() and Int(btc_m.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .fn_type(_, _, rt_m2, _) = dm.arenas.types.get(
                            btc_m
                        ).kind:
                            mojoc_ret_t = rt_m2
            var mrc_chk = dm.arenas.types.resolve_canonical(mojoc_ret_t)
            var mret_is_type_or_dtype = False
            if mrc_chk.is_valid() and Int(mrc_chk.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(mrc_chk).kind:
                    case .dtype_type() | .type_type():
                        mret_is_type_or_dtype = True
                    case .struct_type(msd_r, _):
                        var msd_u = _unwrap_import_decl(dm, diag, msd_r, span)
                        if dm.arenas.std_symbols.is_kind(
                            msd_u, StdSymbolKind.dtype
                        ):
                            mret_is_type_or_dtype = True
                    case _:
                        pass
            if not mret_is_type_or_dtype:
                return EvalResult.ok(
                    PValue.symbolic_param_expr(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(
                                fn_decl, dm.arenas.types.type_type()
                            )
                        )
                    )
                )
        return _make_symbolic_apply_fn_eval_result(
            fn_decl,
            ft,
            fn_meta,
            resolved_sub_vals,
            call_arg_vals,
            receiver_is_instance,
            receiver_val,
            dm,
            diag,
            span,
        )

    var is_recursive_ct_call = fn_decl in cf_ctx.recursion.active_ct_calls
    if is_recursive_ct_call:
        var args_all_concrete = all_concrete and enclosing_struct_concrete
        if args_all_concrete:
            for ai in range(len(call_arg_vals)):
                if not _pvalue_is_concrete(call_arg_vals[ai], dm):
                    args_all_concrete = False
                    break
        if args_all_concrete and receiver_is_instance and not fn_meta.is_static:
            if case .some(rv) = receiver_val:
                if not _pvalue_is_concrete(rv, dm):
                    args_all_concrete = False
        if not args_all_concrete:
            ctx.pop_frame(struct_fdepth)
            ctx.pop_assumption_scope(wguard)
            return _make_symbolic_apply_fn_eval_result(
                fn_decl,
                ft,
                fn_meta,
                resolved_sub_vals,
                call_arg_vals,
                receiver_is_instance,
                receiver_val,
                dm,
                diag,
                span,
            )

    var call_cap = Int(ctx.budget.max_call_depth)
    if call_cap > 58:
        call_cap = 58
    if len(cf_ctx.recursion.active_ct_calls) >= call_cap:
        ctx.pop_frame(struct_fdepth)
        ctx.pop_assumption_scope(wguard)
        var did = ctx._emit_diag(
            diag,
            "comptime-recursion-limit",
            span,
            "comptime call exceeded recursion limit",
        )
        return EvalResult.failed(did)

    if not enclosing_struct_concrete:
        ctx.pop_frame(struct_fdepth)
        ctx.pop_assumption_scope(wguard)
        return EvalResult.ok(
            PValue.symbolic_param_expr(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(
                        fn_decl, dm.arenas.types.type_type()
                    )
                )
            )
        )

    if is_unevaluated and has_runtime_var_arg:
        ctx.pop_frame(struct_fdepth)
        ctx.pop_assumption_scope(wguard)
        return _make_symbolic_apply_fn_eval_result(
            fn_decl,
            ft,
            fn_meta,
            resolved_sub_vals,
            call_arg_vals,
            receiver_is_instance,
            receiver_val,
            dm,
            diag,
            span,
        )

    try:
        _ = dm.materialize_decl_body(diag, fn_decl, span)
    except err:
        ctx.pop_frame(struct_fdepth)
        ctx.pop_assumption_scope(wguard)
        var did = ctx._emit_diag(
            diag,
            "decl-materialization-error",
            span,
            String(err),
        )
        return EvalResult.failed(did)
    var ref_opt = dm.decl_ast_ref.get(fn_decl)
    if not dm.arenas.decls.has_body(fn_decl) or not ref_opt:
        ctx.pop_frame(struct_fdepth)
        ctx.pop_assumption_scope(wguard)
        return EvalResult.ok(PValue.none_val())

    var ref_info = ref_opt.value()
    var fid = ref_info[0]
    var sid = ref_info[1]
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if case .def_decl(dd_idx) = (
        dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
    ):
        var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
        var body_stmts = List[StmtId]()
        var bv = dm.files.asts[Int(ast_idx)].view_stmt_ids(dd.body)
        for bi in range(len(bv)):
            body_stmts.append(bv[bi])

        cf_ctx.recursion.active_ct_calls.append(fn_decl)
        var saved_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
        var saved_rt_types = cf_ctx.exec.runtime_arg_types.copy()
        var saved_vp_syms = cf_ctx.exec.variadic_pack_syms.copy()
        var saved_enc_vars = cf_ctx.exec.encountered_var_decls.copy()
        var saved_enc_aliases = cf_ctx.exec.encountered_alias_decls.copy()
        var saved_imm = cf_ctx.exec.immutable_bindings.copy()
        var saved_uninst = cf_ctx.exec.in_uninstantiated_generic
        cf_ctx.exec.runtime_arg_syms = Set[UInt32]()
        cf_ctx.exec.runtime_arg_types = Dict[UInt32, TypeId]()
        cf_ctx.exec.variadic_pack_syms = Set[UInt32]()
        cf_ctx.exec.encountered_var_decls = Set[DeclId]()
        cf_ctx.exec.encountered_alias_decls = Set[DeclId]()
        cf_ctx.exec.immutable_bindings = Set[UInt32]()
        cf_ctx.exec.in_uninstantiated_generic = saved_uninst or (
            (not all_concrete) if not fsig.param_decls.is_empty() else False
        )
        var fdepth = ctx.push_frame()

        for si in range(
            min(len(enclosing_struct_decls), len(enclosing_struct_vals))
        ):
            var sd_p = enclosing_struct_decls[si]
            if sd_p.is_valid():
                var sp_sym = dm.arenas.decls.get_entry(sd_p).name_sym
                if sp_sym != 0:
                    cf_ctx.exec.immutable_bindings.add(sp_sym)
        var pdecls = dm.arenas.decls.decl_ids_view(fsig.param_decls)
        for pi in range(len(pdecls)):
            if pi < len(resolved_sub_vals):
                ctx.bind_decl(pdecls[pi], resolved_sub_vals[pi])
                var p_sym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
                if p_sym != 0:
                    ctx.bind_local(p_sym, resolved_sub_vals[pi])
                    cf_ctx.exec.immutable_bindings.add(p_sym)

        for ai in range(Int(a_span.count)):
            var a_spec_i = dm.arenas.types.fn_param_slice_view(a_span)[ai]
            if a_spec_i.name_sym != 0:
                _ = cf_ctx.exec.immutable_bindings.discard(a_spec_i.name_sym)
                var is_vp_mc = a_spec_i.passing == PassingKind.variadic_types
                if not is_vp_mc and a_spec_i.type_id.is_valid():
                    var mc_t = dm.arenas.types.resolve_canonical(
                        a_spec_i.type_id
                    )
                    if mc_t.is_valid() and Int(mc_t.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(mc_in, _, _) = dm.arenas.types.get(
                            mc_t
                        ).kind:
                            mc_t = dm.arenas.types.resolve_canonical(mc_in)
                    if mc_t.is_valid() and Int(mc_t.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(mc_sd_r, _) = dm.arenas.types.get(
                            mc_t
                        ).kind:
                            var mc_sd = _unwrap_import_decl(
                                dm, diag, mc_sd_r, fe.span
                            )
                            if dm.arenas.std_symbols.is_kind(
                                mc_sd, StdSymbolKind.variadic_pack
                            ):
                                is_vp_mc = True
                if is_vp_mc:
                    cf_ctx.exec.variadic_pack_syms.add(a_spec_i.name_sym)
        var a_specs = dm.arenas.types.fn_param_slice_view(a_span)
        var arg_offset = 1 if (
            receiver_is_instance and not fn_meta.is_static
        ) else 0
        if arg_offset == 1 and len(a_specs) > 0 and a_specs[0].name_sym != 0:
            if case .some(rv) = receiver_val:
                ctx.bind_local(a_specs[0].name_sym, rv)
            else:
                cf_ctx.exec.runtime_arg_syms.add(a_specs[0].name_sym)
                if a_specs[0].type_id.is_valid():
                    cf_ctx.exec.runtime_arg_types[
                        a_specs[0].name_sym
                    ] = a_specs[0].type_id
        for ai in range(len(call_arg_vals)):
            var spec_idx = ai + arg_offset
            if spec_idx < len(a_specs) and a_specs[spec_idx].name_sym != 0:
                ctx.bind_local(a_specs[spec_idx].name_sym, call_arg_vals[ai])

        var fn_scope = (
            fsig.members_scope if fsig.members_scope.is_valid() else fe.scope
        )
        var cf_res = H.eval_comptime_block(
            fid,
            ast_idx,
            body_stmts,
            fn_scope,
            dm,
            diag,
            ctx,
            cf_ctx,
            in_fn_body=True,
            interpret_runtime=True,
        )
        ctx.pop_frame(fdepth)
        ctx.pop_frame(struct_fdepth)
        ctx.pop_assumption_scope(wguard)
        cf_ctx.exec.in_uninstantiated_generic = saved_uninst
        cf_ctx.exec.immutable_bindings = saved_imm^
        cf_ctx.exec.encountered_alias_decls = saved_enc_aliases^
        cf_ctx.exec.encountered_var_decls = saved_enc_vars^
        cf_ctx.exec.variadic_pack_syms = saved_vp_syms^
        cf_ctx.exec.runtime_arg_syms = saved_rt_syms^
        cf_ctx.exec.runtime_arg_types = saved_rt_types^
        _ = cf_ctx.recursion.active_ct_calls.pop()

        match cf_res.outcome:
            case .error_poisoned(did):
                return EvalResult.failed(did)
            case .returned(rv):
                if case .mem_ref_val(raw_id, _) = rv:
                    if (raw_id & _CT_LIST_BLOB_TAG) != 0:
                        var lidx = Int(raw_id & UInt32(0x3FFF_FFFF))
                        if (
                            lidx < len(cf_ctx.exec.ct_lists)
                            and len(cf_ctx.exec.ct_lists[lidx]) == 0
                            and lidx < len(cf_ctx.exec.ct_list_kind_names)
                            and cf_ctx.exec.ct_list_kind_names[lidx]
                            == StdSymbols.canonical_name(StdSymbolKind.dict)
                        ):
                            var fn_ret_c = dm.arenas.types.none_type()
                            if ft.is_valid() and Int(ft.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .fn_type(
                                    _, _, rtid_r, _
                                ) = dm.arenas.types.get(ft).kind:
                                    fn_ret_c = rtid_r
                                elif case .generator_type(
                                    _, btid_r, _
                                ) = dm.arenas.types.get(ft).kind:
                                    var btc_r = (
                                        dm.arenas.types.resolve_canonical(
                                            btid_r
                                        )
                                    )
                                    if btc_r.is_valid() and Int(
                                        btc_r.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .fn_type(
                                            _, _, rtid_r2, _
                                        ) = dm.arenas.types.get(btc_r).kind:
                                            fn_ret_c = rtid_r2
                            var rc_ret = dm.arenas.types.resolve_canonical(
                                fn_ret_c
                            )
                            var ret_is_dict = False
                            if rc_ret.is_valid() and Int(rc_ret.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(
                                    rsd_ret, _
                                ) = dm.arenas.types.get(rc_ret).kind:
                                    var rsd_ret_u = _unwrap_import_decl(
                                        dm, diag, rsd_ret, span
                                    )
                                    if dm.arenas.std_symbols.is_kind(
                                        rsd_ret_u, StdSymbolKind.dict
                                    ):
                                        ret_is_dict = True
                            if not ret_is_dict:
                                if (
                                    dm.arenas.interner.resolve_ref(fe.name_sym)
                                    == "ceildiv"
                                    and len(call_arg_vals) == 2
                                ):
                                    if case .int_val(a_v, a_t) = call_arg_vals[
                                        0
                                    ]:
                                        if case .int_val(
                                            b_v, _
                                        ) = call_arg_vals[1]:
                                            if b_v != 0:
                                                var q_v: Int64
                                                if (a_v >= 0 and b_v > 0) or (
                                                    a_v <= 0 and b_v < 0
                                                ):
                                                    q_v = (
                                                        a_v
                                                        + b_v
                                                        - (
                                                            Int64(1) if b_v
                                                            > 0 else Int64(-1)
                                                        )
                                                    ) // b_v
                                                else:
                                                    q_v = a_v // b_v
                                                return EvalResult.ok(
                                                    PValue.int_val(q_v, a_t)
                                                )
                                    var a_pe = _pvalue_to_param_expr(
                                        dm.arenas.param_exprs,
                                        call_arg_vals[0],
                                    )
                                    var b_pe = _pvalue_to_param_expr(
                                        dm.arenas.param_exprs,
                                        call_arg_vals[1],
                                    )
                                    var cd_args: List[ParamExprId] = [
                                        a_pe,
                                        b_pe,
                                    ]
                                    var cd_tid = rc_ret if rc_ret.is_valid() and rc_ret != dm.arenas.types.none_type() else dm.arenas.types.intern(
                                        TypeKind.pop_int_literal_type()
                                    )
                                    var cd_pe = dm.arenas.param_exprs.intern(
                                        ParamExprNode.param_op(
                                            ParamOpCode.ceildiv,
                                            dm.arenas.param_exprs.intern_args(
                                                ImmSpan(cd_args)
                                            ),
                                            cd_tid,
                                        )
                                    )
                                    return EvalResult.ok(
                                        PValue.symbolic_param_expr(cd_pe)
                                    )
                return EvalResult.ok(rv)
            case _:
                var last_is_none_val = False
                if case .none_val() = cf_res.last_value:
                    last_is_none_val = True
                if not all_concrete or last_is_none_val:
                    var fn_ret_t = dm.arenas.types.none_type()
                    if ft.is_valid() and Int(ft.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .fn_type(_, _, rtid_c, _) = dm.arenas.types.get(
                            ft
                        ).kind:
                            fn_ret_t = rtid_c
                        elif case .generator_type(
                            _, btid_c, _
                        ) = dm.arenas.types.get(ft).kind:
                            var btc_c = dm.arenas.types.resolve_canonical(
                                btid_c
                            )
                            if btc_c.is_valid() and Int(btc_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .fn_type(
                                    _, _, rtid_c2, _
                                ) = dm.arenas.types.get(btc_c).kind:
                                    fn_ret_t = rtid_c2
                    var rc_chk = dm.arenas.types.resolve_canonical(fn_ret_t)
                    var ret_is_none = (
                        not rc_chk.is_valid()
                        or rc_chk == dm.arenas.types.none_type()
                        or rc_chk == dm.arenas.types.never_type()
                    )
                    var ret_is_variadic_list = False
                    if not ret_is_none and Int(rc_chk.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(rsd_r, _) = dm.arenas.types.get(
                            rc_chk
                        ).kind:
                            var rsd_u = _unwrap_import_decl(
                                dm, diag, rsd_r, span
                            )
                            if dm.arenas.std_symbols.is_kind(
                                rsd_u, StdSymbolKind.none_type
                            ):
                                ret_is_none = True
                            elif (
                                dm.arenas.std_symbols.is_kind(
                                    rsd_u, StdSymbolKind.type_list
                                )
                                or dm.arenas.std_symbols.is_kind(
                                    rsd_u, StdSymbolKind.parameter_list
                                )
                                or (
                                    dm.arenas.decls.is_valid_id(rsd_u)
                                    and StdSymbols.is_variadic_list_kind(
                                        StdSymbols.classify_sym(
                                            dm.arenas.decls.get_entry(
                                                rsd_u
                                            ).name_sym,
                                            dm.arenas.interner,
                                        )[0]
                                    )
                                )
                            ):
                                ret_is_variadic_list = True
                    var ret_is_type_or_dtype = False
                    if rc_chk.is_valid() and Int(rc_chk.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(rc_chk).kind:
                            case .dtype_type() | .type_type():
                                ret_is_type_or_dtype = True
                            case .struct_type(rsd_t, _):
                                var rsd_tu = _unwrap_import_decl(
                                    dm, diag, rsd_t, span
                                )
                                if dm.arenas.std_symbols.is_kind(
                                    rsd_tu, StdSymbolKind.dtype
                                ):
                                    ret_is_type_or_dtype = True
                            case _:
                                pass
                    var fn_is_init = (
                        dm.arenas.interner.resolve_ref(fe.name_sym)
                        == "__init__"
                    )
                    if not ret_is_none and (
                        ret_is_type_or_dtype
                        or (
                            last_is_none_val
                            and not fn_is_init
                            and not ret_is_variadic_list
                        )
                    ):
                        return _make_symbolic_apply_fn_eval_result(
                            fn_decl,
                            ft,
                            fn_meta,
                            resolved_sub_vals,
                            call_arg_vals,
                            receiver_is_instance,
                            receiver_val,
                            dm,
                            diag,
                            span,
                        )
                return EvalResult.ok(cf_res.last_value)

    ctx.pop_frame(struct_fdepth)
    ctx.pop_assumption_scope(wguard)
    return EvalResult.ok(PValue.none_val())
