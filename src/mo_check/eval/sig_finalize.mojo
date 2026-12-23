"""Phase 2b `SignatureFinalizer` & `LayeredComptimeEvaluator(ComptimeEvalBridge)`.

Lives in Layer L3 (`eval/`) and implements the acyclic `ComptimeEvalBridge`
trait defined in `loader/bridge_types.mojo` (L2 -> L3 inversion, zero circular
imports).

Replaces:
1. The retired duplicated AST comptime evaluator in `loader/`, delegating alias,
   float/SIMD, and struct specialization classification to the single real
   `eval/` evaluator (`eval_comptime_ast_expr`, `stage1_fold`,
   `comptime_source_alias`).
2. All lazy Phase 3 signature-mutation repair paths in `sema/infer_type_eval.mojo`,
   finalizing `field_decl`, `fn_decl`, `type_decl`, and `alias_decl` signatures
   before Phase 3 so `DeclSignature` remains immutable across Phases 3 and 5.
"""

from std.collections import Dict, ImmSpan, List, Optional, Set
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
    TypeConvention,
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
    StmtId,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena, OriginMutability
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
)
from mo_check.ir.traits_ir import ConformanceSpec
from mo_check.ir.transform import (
    DeclMapSubstHook,
    IndexToDeclHook,
    run_ir_transform_origin,
    run_ir_transform_type,
    type_contains_error,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.bridge_ast_helpers import (
    _combine_trait_bit_and_type,
    _lower_ast_binary_op_pe_syntactic,
    _lower_ast_chained_cmp_pe_syntactic,
    _lower_ast_unary_op_pe_syntactic,
    _pe_is_unsigned_int_type_syntactic,
    make_some_trait_type,
)
from mo_check.loader.bridge_origins import extract_origin_from_pvalue
from mo_check.loader.bridge_types import (
    ComptimeEvalBridge,
    ParameterScopeKind,
    _classify_float_or_simd_type_fn,
    _classify_param_expr_float_or_simd_fn,
    _map_ast_arg_convention,
    _map_ast_passing_kind,
    _normalize_never_error_type_fn,
    _unwrap_dtype_param_expr_fn,
    is_std_package_decl_fn,
    strip_string_lit_quotes,
    unwrap_import_decl_cached,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.loader.module_loader import PackageGraphArena, SourceFileTable
from mo_check.mojoc.materializer import MojocArenas
from mo_check.syntax.ast import (
    AstArgConvention,
    AstBinaryOp,
    AstMagicKind,
    AstParamSpec,
    AstPassingKind,
    AstUnaryOp,
    FileAstArena,
)
from .assumptions import (
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    TriBool,
    materialize_decl_with_cycle_guard,
    prove_bool_expr,
)
from .comptime_cf import (
    ComptimeCFContext,
    _unwrap_import_decl,
    eval_comptime_ast_expr,
    is_floating_dtype_code,
    resolve_mojo_source_alias_refs_in_pe,
    resolve_mojo_source_struct_type_projection,
)
from .comptime_ffi import ComptimeFFIPolicy
from .dag_walk import is_symbolic_type_for_bound
from .stage1_fold import eval_param_expr_with_inliner
from .target_env import DefinesTable, TargetDescriptor

comptime _CMP_ALLOW_BUILTIN: UInt8 = 0
comptime _CMP_TRY_TRP_INLINE: UInt8 = 1
comptime _CMP_REJECT_NON_BUILTIN: UInt8 = 2


# ---------------------------------------------------------------------------
# Pure IR / Arena Helpers (shared by LayeredComptimeEvaluator & SignatureFinalizer)
# ---------------------------------------------------------------------------


def _set_sig_preserving_resolvedness_eval(
    mut dm: DeclMaterializer,
    decl: DeclId,
    var sig: DeclSignature,
):
    if not dm.arenas.decls.is_valid_id(decl):
        return
    var was_body = (
        dm.arenas.decls.get_entry(decl).resolvedness == DeclResolvedness.body
    )
    _ = dm.arenas.decls.set_signature(decl, sig^)
    if was_body:
        dm.arenas.decls.set_resolvedness(decl, DeclResolvedness.body)


def _set_sig_preserving_resolvedness_arenas(
    mut arenas: MojocArenas,
    decl: DeclId,
    var sig: DeclSignature,
):
    if not arenas.decls.is_valid_id(decl):
        return
    var was_body = (
        arenas.decls.get_entry(decl).resolvedness == DeclResolvedness.body
    )
    _ = arenas.decls.set_signature(decl, sig^)
    if was_body:
        arenas.decls.set_resolvedness(decl, DeclResolvedness.body)


def _unwrap_import_fast_sf(
    arenas: MojocArenas,
    import_resolved_target: Dict[DeclId, DeclId],
    d: DeclId,
) -> DeclId:
    return unwrap_import_decl_cached(arenas.decls, import_resolved_target, d)


def _unwrap_pe_sf(arenas: MojocArenas, pe_in: ParamExprId) -> ParamExprId:
    var cur = pe_in
    for _ in range(8):
        if not cur.is_valid() or Int(cur.raw) >= len(arenas.param_exprs.nodes):
            break
        match arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(inner, _) | .downcast(inner, _):
                cur = inner
            case .value(.symbolic_param_expr(inner)):
                cur = inner
            case _:
                break
    return cur


def _extract_bool_pe_sf(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    pe: ParamExprId,
) -> Optional[Bool]:
    var cur = _unwrap_pe_sf(arenas, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(arenas.param_exprs.nodes):
        return None
    match arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.bool_val(bv)):
            return bv
        case .value(.int_val(iv, itid)):
            var itc = arenas.types.resolve_canonical(itid)
            if itc.is_valid() and Int(itc.raw) < Int(arenas.types.count()):
                if case .mlir_int_type(1, _) = arenas.types.get(itc).kind:
                    return iv != 0
            return None
        case .value(.struct_val(sv_tid, fsp)):
            var svc = arenas.types.resolve_canonical(sv_tid)
            if (
                fsp.count == 1
                and svc.is_valid()
                and Int(svc.raw) < Int(arenas.types.count())
            ):
                if case .struct_type(sd_r, _) = arenas.types.get(svc).kind:
                    var sd = _unwrap_import_fast_sf(
                        arenas, import_resolved_target, sd_r
                    )
                    if arenas.std_symbols.is_kind(sd, StdSymbolKind.bool_type):
                        var fv = arenas.param_exprs.args_view(fsp)
                        if len(fv) == 1:
                            return _extract_bool_pe_sf(
                                arenas, pg, import_resolved_target, fv[0]
                            )
            return None
        case _:
            return None


def _extract_origin_mut_type_sf(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
) -> Optional[Bool]:
    var ct = arenas.types.resolve_canonical(tid)
    for _ in range(6):
        if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
            return None
        match arenas.types.get(ct).kind:
            case .generator_type(_, body_t, _):
                ct = arenas.types.resolve_canonical(body_t)
            case .meta_type(m_in):
                ct = arenas.types.resolve_canonical(m_in)
            case .ref_type(r_in, _, _):
                ct = arenas.types.resolve_canonical(r_in)
            case _:
                break
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return None
    match arenas.types.get(ct).kind:
        case .origin_type(om):
            if om == OriginMutability.mut():
                return True
            if om == OriginMutability.imm():
                return False
            if case .parametric(mpe) = om:
                return _extract_bool_pe_sf(
                    arenas, pg, import_resolved_target, mpe
                )
        case .struct_type(sd_r, pspan):
            var sd = _unwrap_import_fast_sf(
                arenas, import_resolved_target, sd_r
            )
            var sk = arenas.std_symbols.kind_of_decl(sd)
            if StdSymbols.is_mut_origin_kind(sk):
                return True
            if StdSymbols.is_imm_origin_kind(sk):
                return False
            if sk != StdSymbolKind.origin and sk != StdSymbolKind.origin_set:
                return None
            var pv = arenas.types.param_slice_view(pspan)
            for k in range(len(pv)):
                if case .some(b) = _extract_bool_pe_sf(
                    arenas, pg, import_resolved_target, pv[k]
                ):
                    return b
                var p_cur = _unwrap_pe_sf(arenas, pv[k])
                if p_cur.is_valid() and Int(p_cur.raw) < len(
                    arenas.param_exprs.nodes
                ):
                    if case .value(.origin_val(oid2)) = (
                        arenas.param_exprs.nodes[Int(p_cur.raw)]
                    ):
                        if oid2.is_valid() and Int(oid2.raw) < Int(
                            arenas.origins.count()
                        ):
                            var m2 = arenas.origins.mutability_of(oid2)
                            if m2 == OriginMutability.mut():
                                return True
                            if m2 == OriginMutability.imm():
                                return False
        case _:
            pass
    return None


def _extract_origin_mut_pe_sf(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    pe: ParamExprId,
    depth: Int = 0,
) -> Optional[Bool]:
    if depth > 6:
        return None
    var cur = _unwrap_pe_sf(arenas, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(arenas.param_exprs.nodes):
        return None
    match arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.origin_val(oid)):
            if oid.is_valid() and Int(oid.raw) < Int(arenas.origins.count()):
                var om = arenas.origins.mutability_of(oid)
                if om == OriginMutability.mut():
                    return True
                if om == OriginMutability.imm():
                    return False
            return None
        case .value(.struct_val(stid, fsp)):
            if case .some(mb_t) = _extract_origin_mut_type_sf(
                arenas, pg, import_resolved_target, stid
            ):
                return mb_t
            var fv = arenas.param_exprs.args_view(fsp)
            for i in range(len(fv)):
                if case .some(mb) = _extract_origin_mut_pe_sf(
                    arenas, pg, import_resolved_target, fv[i], depth + 1
                ):
                    return mb
            return None
        case .value(.type_val(stid)) | .value(
            .singleton_val(stid)
        ) | .type_param(stid, _):
            return _extract_origin_mut_type_sf(
                arenas, pg, import_resolved_target, stid
            )
        case .param_decl_ref(pd, ptid):
            if case .some(b) = _extract_origin_mut_type_sf(
                arenas, pg, import_resolved_target, ptid
            ):
                return b
            var du = _unwrap_import_fast_sf(arenas, import_resolved_target, pd)
            if arenas.decls.is_valid_id(du):
                if arenas.decls.has_signature(du):
                    if case .some(b2) = _extract_origin_mut_type_sf(
                        arenas,
                        pg,
                        import_resolved_target,
                        arenas.decls.get_signature(du).type_id,
                    ):
                        return b2
                if arenas.decls.has_body(du):
                    if case .some(cv_d) = arenas.decls.get_body(
                        du
                    ).comptime_value:
                        match cv_d:
                            case .origin_val(oid_d):
                                if oid_d.is_valid() and Int(oid_d.raw) < Int(
                                    arenas.origins.count()
                                ):
                                    var md = arenas.origins.mutability_of(oid_d)
                                    if md == OriginMutability.mut():
                                        return True
                                    if md == OriginMutability.imm():
                                        return False
                            case .struct_val(sv_t, _):
                                if case .some(b3) = _extract_origin_mut_type_sf(
                                    arenas, pg, import_resolved_target, sv_t
                                ):
                                    return b3
                            case .symbolic_param_expr(spe_d):
                                if spe_d != cur:
                                    if case .some(b4) = (
                                        _extract_origin_mut_pe_sf(
                                            arenas,
                                            pg,
                                            import_resolved_target,
                                            spe_d,
                                            depth + 1,
                                        )
                                    ):
                                        return b4
                            case _:
                                pass
            return None
        case .param_index_ref(_, _, ptid):
            return _extract_origin_mut_type_sf(
                arenas, pg, import_resolved_target, ptid
            )
        case _:
            return None


def _struct_param_specs_snap_arenas(
    arenas: MojocArenas, sd: DeclId
) -> List[FnParamSpec]:
    var out = List[FnParamSpec]()
    if not arenas.decls.is_valid_id(sd):
        return out^
    var gp = arenas.decls.get_param_specs(sd)
    if gp.is_empty() and arenas.decls.has_signature(sd):
        var st = arenas.types.resolve_canonical(
            arenas.decls.get_signature(sd).type_id
        )
        if st.is_valid() and Int(st.raw) < Int(arenas.types.count()):
            if case .generator_type(gp2, _, _) = arenas.types.get(st).kind:
                gp = gp2
    if not gp.is_empty():
        var v = arenas.types.fn_param_slice_view(gp)
        for i in range(len(v)):
            out.append(v[i])
    return out^


@inline(.never)
def infer_struct_leading_origin_mut_pe_arenas(
    tid: TypeId,
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
) -> TypeId:
    """Infers any unresolved leading `infer_only` `mut: Bool` slot on a
    parameterized struct (`Span`, `Pointer`, `TileTensor`, etc.) from its bound
    `Origin[mut=mut]` slot, handling both full and leading-omitted param lists.
    """
    var ct = arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return tid
    var sd_raw: DeclId
    var pspan: SliceSpan
    if case .struct_type(sd_v, ps_v) = arenas.types.get(ct).kind:
        sd_raw = sd_v
        pspan = ps_v
    else:
        return tid
    var sd = _unwrap_import_fast_sf(arenas, import_resolved_target, sd_raw)
    if (
        not arenas.decls.is_valid_id(sd)
        or not arenas.decls.has_signature(sd)
        or pspan.is_empty()
    ):
        return tid
    var s_specs = _struct_param_specs_snap_arenas(arenas, sd)
    var pv_s = arenas.types.param_slice_view(pspan)
    if len(s_specs) == 0:
        return tid
    var n_lead_inf = 0
    while (
        n_lead_inf < len(s_specs)
        and s_specs[n_lead_inf].passing == PassingKind.infer_only
    ):
        n_lead_inf += 1
    if n_lead_inf == 0:
        return tid
    var pv0_is_lead_slot = False
    var pv0_u = _unwrap_pe_sf(arenas, pv_s[0])
    if not pv0_u.is_valid():
        pv0_is_lead_slot = True
    elif Int(pv0_u.raw) < len(arenas.param_exprs.nodes):
        if case .some(_) = _extract_bool_pe_sf(
            arenas, pg, import_resolved_target, pv0_u
        ):
            pv0_is_lead_slot = True
        else:
            match arenas.param_exprs.nodes[Int(pv0_u.raw)]:
                case .value(.ellipsis_val()):
                    pv0_is_lead_slot = True
                case .param_decl_ref(_, pt0) | .param_index_ref(_, _, pt0):
                    var pt0_c = arenas.types.resolve_canonical(pt0)
                    if pt0_c.is_valid() and Int(pt0_c.raw) < Int(
                        arenas.types.count()
                    ):
                        match arenas.types.get(pt0_c).kind:
                            case .mlir_int_type(bw0, _):
                                if bw0 == 1:
                                    pv0_is_lead_slot = True
                            case .struct_type(bsd0, _):
                                var bsd0_u = _unwrap_import_fast_sf(
                                    arenas, import_resolved_target, bsd0
                                )
                                if arenas.std_symbols.is_kind(
                                    bsd0_u, StdSymbolKind.bool_type
                                ):
                                    pv0_is_lead_slot = True
                            case _:
                                pass
                case _:
                    pass
    var pv = List[ParamExprId](capacity=len(s_specs))
    if len(pv_s) == len(s_specs) or (
        len(pv_s) < len(s_specs) and pv0_is_lead_slot
    ):
        for i in range(len(pv_s)):
            pv.append(pv_s[i])
    elif (
        not pv0_is_lead_slot
        and len(pv_s) + n_lead_inf <= len(s_specs)
        and s_specs[0].name_sym == StringInterner.SYM_MUT
    ):
        for _ in range(n_lead_inf):
            pv.append(
                arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.ellipsis_val())
                )
            )
        for i in range(len(pv_s)):
            pv.append(pv_s[i])
    else:
        return tid
    var pdecls = List[DeclId]()
    var pdv = arenas.decls.decl_ids_view(
        arenas.decls.get_signature(sd).param_decls
    )
    for i in range(len(pdv)):
        pdecls.append(pdv[i])
    var changed = False
    var n_eff = min(len(s_specs), len(pv))
    for i in range(n_eff):
        if s_specs[i].passing != PassingKind.infer_only:
            continue
        var cur_pe = _unwrap_pe_sf(arenas, pv[i])
        var is_unres = not cur_pe.is_valid()
        if not is_unres and Int(cur_pe.raw) < len(arenas.param_exprs.nodes):
            match arenas.param_exprs.nodes[Int(cur_pe.raw)]:
                case (
                    .value(.ellipsis_val())
                    | .param_index_ref(_, _, _)
                    | .param_decl_ref(_, _)
                ):
                    is_unres = True
                case _:
                    pass
        if not is_unres:
            continue
        var slot_decl = pdecls[i] if i < len(pdecls) else DeclId.INVALID
        var inferred_mut: Optional[Bool] = None
        for j in range(n_eff):
            if j == i:
                continue
            var fpt = arenas.types.resolve_canonical(s_specs[j].type_id)
            if not fpt.is_valid() or Int(fpt.raw) >= Int(arenas.types.count()):
                continue
            var refs_i = False
            match arenas.types.get(fpt).kind:
                case .origin_type(om_f):
                    if case .parametric(mp_f) = om_f:
                        var mpu = _unwrap_pe_sf(arenas, mp_f)
                        if not mpu.is_valid() and n_lead_inf == 1:
                            refs_i = True
                        elif mpu.is_valid() and Int(mpu.raw) < len(
                            arenas.param_exprs.nodes
                        ):
                            match arenas.param_exprs.nodes[Int(mpu.raw)]:
                                case .param_index_ref(_, pi_r, _):
                                    if Int(pi_r) == i:
                                        refs_i = True
                                case .param_decl_ref(pd_r, _):
                                    if (
                                        slot_decl.is_valid()
                                        and pd_r == slot_decl
                                    ):
                                        refs_i = True
                                case _:
                                    pass
                case .struct_type(osd, opsp):
                    var osd_u = _unwrap_import_fast_sf(
                        arenas, import_resolved_target, osd
                    )
                    if arenas.std_symbols.is_kind(osd_u, StdSymbolKind.origin):
                        if opsp.is_empty():
                            if n_lead_inf == 1:
                                refs_i = True
                        else:
                            var opv = arenas.types.param_slice_view(opsp)
                            var mpu = _unwrap_pe_sf(arenas, opv[0])
                            if not mpu.is_valid() and n_lead_inf == 1:
                                refs_i = True
                            elif mpu.is_valid() and Int(mpu.raw) < len(
                                arenas.param_exprs.nodes
                            ):
                                match arenas.param_exprs.nodes[Int(mpu.raw)]:
                                    case .param_index_ref(_, pi_r, _):
                                        if Int(pi_r) == i:
                                            refs_i = True
                                    case .param_decl_ref(pd_r, _):
                                        if (
                                            slot_decl.is_valid()
                                            and pd_r == slot_decl
                                        ):
                                            refs_i = True
                                    case _:
                                        pass
                case _:
                    pass
            if refs_i:
                if case .some(om_b) = _extract_origin_mut_pe_sf(
                    arenas, pg, import_resolved_target, pv[j]
                ):
                    inferred_mut = om_b
                    break
        if case .some(im_b) = inferred_mut:
            pv[i] = arenas.param_exprs.intern(
                ParamExprNode.value(PValue.bool_val(im_b))
            )
            changed = True
    if not changed:
        return tid
    return arenas.types.intern(
        TypeKind.struct_type(sd, arenas.types.intern_param_slice(ImmSpan(pv)))
    )


def infer_struct_leading_origin_mut_pe_eval(
    tid: TypeId, mut dm: DeclMaterializer
) -> TypeId:
    """`DeclMaterializer` wrapper for `infer_struct_leading_origin_mut_pe_arenas`.
    """
    return infer_struct_leading_origin_mut_pe_arenas(
        tid, dm.arenas, dm.pg, dm.import_resolved_target
    )


def _normalize_leading_origin_mut_deep_eval(
    tid: TypeId, mut dm: DeclMaterializer, depth: Int = 0
) -> TypeId:
    """Recursively normalizes leading `infer_only` `mut: Bool` origin slots
    across nested `struct_type`, `tuple_type`, `ref_type`, and `fn_type`."""
    if depth > 8 or not tid.is_valid():
        return tid
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid
    match dm.arenas.types.get(ct).kind:
        case .struct_type(sd_c, psp_c):
            var sd_copy = sd_c
            var psp_copy = psp_c
            var pv_v = dm.arenas.types.param_slice_view(psp_copy)
            var pv = List[ParamExprId](capacity=len(pv_v))
            for i in range(len(pv_v)):
                pv.append(pv_v[i])
            var np = List[ParamExprId](capacity=len(pv))
            var ch = False
            for i in range(len(pv)):
                var pe = pv[i]
                var npe = pe
                if pe.is_valid() and Int(pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                        case .value(.type_val(tv)):
                            var tv_c = tv
                            var ntv = _normalize_leading_origin_mut_deep_eval(
                                tv_c, dm, depth + 1
                            )
                            if ntv != tv_c:
                                npe = dm.arenas.param_exprs.make_type(ntv)
                                ch = True
                        case .type_param(tv, _):
                            var tv_c = tv
                            var ntv = _normalize_leading_origin_mut_deep_eval(
                                tv_c, dm, depth + 1
                            )
                            if ntv != tv_c:
                                npe = dm.arenas.param_exprs.make_type(ntv)
                                ch = True
                        case _:
                            pass
                np.append(npe)
            var out_t = tid
            if ch:
                out_t = dm.arenas.types.intern(
                    TypeKind.struct_type(
                        sd_copy,
                        dm.arenas.types.intern_param_slice(ImmSpan(np)),
                    )
                )
            return infer_struct_leading_origin_mut_pe_eval(out_t, dm)
        case .tuple_type(tsp_c):
            var tsp_copy = tsp_c
            var tv_v = dm.arenas.types.type_slice_view(tsp_copy)
            var snap = List[TypeId](capacity=len(tv_v))
            for i in range(len(tv_v)):
                snap.append(tv_v[i])
            var nt = List[TypeId](capacity=len(snap))
            var ch = False
            for i in range(len(snap)):
                var nti = _normalize_leading_origin_mut_deep_eval(
                    snap[i], dm, depth + 1
                )
                if nti != snap[i]:
                    ch = True
                nt.append(nti)
            if ch:
                return dm.arenas.types.intern(
                    TypeKind.tuple_type(
                        dm.arenas.types.intern_type_slice(ImmSpan(nt))
                    )
                )
            return tid
        case .ref_type(inn_c, ro_c, ra_c):
            var inn_copy = inn_c
            var ro_copy = ro_c
            var ra_copy = ra_c
            var ninn = _normalize_leading_origin_mut_deep_eval(
                inn_copy, dm, depth + 1
            )
            if ninn != inn_copy:
                return dm.arenas.types.intern(
                    TypeKind.ref_type(ninn, ro_copy, ra_copy)
                )
            return tid
        case .fn_type(ps_c, asp_c, rt_c, m_c):
            var ps_copy = ps_c
            var asp_copy = asp_c
            var rt_copy = rt_c
            var m_copy = m_c
            var av = dm.arenas.types.fn_param_slice_view(asp_copy)
            var asnap = List[FnParamSpec](capacity=len(av))
            for i in range(len(av)):
                asnap.append(av[i])
            var ch = False
            for i in range(len(asnap)):
                var nat = _normalize_leading_origin_mut_deep_eval(
                    asnap[i].type_id, dm, depth + 1
                )
                if nat != asnap[i].type_id:
                    asnap[i].type_id = nat
                    ch = True
            var nrt = _normalize_leading_origin_mut_deep_eval(
                rt_copy, dm, depth + 1
            )
            if nrt != rt_copy:
                ch = True
            if ch:
                return dm.arenas.types.intern(
                    TypeKind.fn_type(
                        ps_copy,
                        dm.arenas.types.intern_fn_param_slice(ImmSpan(asnap)),
                        nrt,
                        m_copy,
                    )
                )
            return tid
        case _:
            return tid


def _is_untracked_origin_sf(origins: OriginArena, oid: OriginId) -> Bool:
    if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return True
    var base = origins.strip_mut_cast(oid)
    if not base.is_valid() or Int(base.raw) >= Int(origins.count()):
        return True
    if case .untracked_origin(_) = origins.get(base):
        return True
    return False


def _is_meta_type_val_sf(arenas: MojocArenas, tid: TypeId) -> Optional[TypeId]:
    if not tid.is_valid() or Int(tid.raw) >= Int(arenas.types.count()):
        return None
    var ct = arenas.types.resolve_canonical(tid)
    if ct.is_valid() and Int(ct.raw) < Int(arenas.types.count()):
        if case .meta_type(inner) = arenas.types.get(ct).kind:
            return inner
    return None


def _is_typelist_type_sf(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .struct_type(sd_r, _) = dm.arenas.types.get(ct).kind:
        var sd = _unwrap_import_fast_sf(
            dm.arenas, dm.import_resolved_target, sd_r
        )
        return (
            dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            == StdSymbolKind.type_list
        )
    return False


def _expr_is_none_lit_sf(
    dm: DeclMaterializer, ast_idx: UInt32, expr: ExprId
) -> Bool:
    if not expr.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return False
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr)
    if not eu.is_valid():
        return False
    match dm.files.asts[Int(ast_idx)].get_expr(eu).kind:
        case .none_lit():
            return True
        case .decl_ref(sym, _):
            var nm = dm.arenas.interner.resolve_ref(sym)
            return (
                nm == "None"
                or StdSymbols.classify_name(nm)[0] == StdSymbolKind.none_type
            )
        case _:
            return False


def _rewrap_ref_if_orig_ref_sf(
    orig_tid: TypeId, rep_tid: TypeId, mut types: TypeArena
) -> TypeId:
    var orig_c = types.resolve_canonical(orig_tid)
    if orig_c.is_valid() and Int(orig_c.raw) < Int(types.count()):
        if case .ref_type(_, ro, ra) = types.get(orig_c).kind:
            var ro_c = ro
            var ra_c = ra
            return types.intern(TypeKind.ref_type(rep_tid, ro_c, ra_c))
    return rep_tid


def _make_canonical_f64_simd_tid_sf(mut arenas: MojocArenas) -> TypeId:
    var idx_tid = arenas.types.intern(TypeKind.mlir_index_type())
    var dt_pe = arenas.param_exprs.intern(
        ParamExprNode.value(PValue.dtype_val(UInt16(8)))
    )
    var w_pe = arenas.param_exprs.make_int(1, idx_tid)
    var f64_tid = arenas.types.intern(TypeKind.simd_type(dt_pe, w_pe))
    arenas.param_exprs.mark_may_be_float_type(f64_tid)
    return f64_tid


def _normalize_enclosing_param_index_to_decl_sf(
    tid: TypeId, enc_type: DeclId, mut dm: DeclMaterializer
) -> TypeId:
    if (
        not tid.is_valid()
        or not dm.arenas.decls.is_valid_id(enc_type)
        or not dm.arenas.decls.has_signature(enc_type)
    ):
        return tid
    var pdecls_sp = dm.arenas.decls.get_signature(enc_type).param_decls
    if pdecls_sp.is_empty():
        return tid
    var pv = dm.arenas.decls.decl_ids_view(pdecls_sp)
    var plist = List[DeclId](capacity=len(pv))
    for i in range(len(pv)):
        plist.append(pv[i])
    var hook = IndexToDeclHook(ImmSpan(plist), target_depth=1)
    return run_ir_transform_type(
        tid,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        hook,
    )


def _make_enclosing_struct_self_type_sf(
    mut dm: DeclMaterializer, enc_type: DeclId
) -> TypeId:
    if not dm.arenas.decls.is_valid_id(enc_type):
        return TypeId.INVALID
    if dm.arenas.decls.get_entry(enc_type).kind == DeclKind.extension_decl:
        if case .some(ext_t) = dm.extension_target_type.find(enc_type):
            if case .some(mi_ext) = _is_meta_type_val_sf(dm.arenas, ext_t):
                return mi_ext
            if ext_t.is_valid():
                return ext_t
    if dm.arenas.decls.has_signature(enc_type):
        var esig_t = dm.arenas.decls.get_signature(enc_type).type_id
        if esig_t.is_valid():
            if case .some(mi_s) = _is_meta_type_val_sf(dm.arenas, esig_t):
                return mi_s
    var p_pes = List[ParamExprId]()
    if dm.arenas.decls.has_signature(enc_type):
        var pv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(enc_type).param_decls
        )
        var pds = List[DeclId](capacity=len(pv))
        for i in range(len(pv)):
            pds.append(pv[i])
        for i in range(len(pds)):
            var pd = pds[i]
            var pt = dm.arenas.decls.get_signature(
                pd
            ).type_id if dm.arenas.decls.has_signature(
                pd
            ) else dm.arenas.types.type_type()
            p_pes.append(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(pd, pt)
                )
            )
    return dm.arenas.types.intern(
        TypeKind.struct_type(
            enc_type, dm.arenas.types.intern_param_slice(ImmSpan(p_pes))
        )
    )


def _type_contains_error_sf(tid: TypeId, dm: DeclMaterializer) -> Bool:
    return type_contains_error(
        tid,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        invalid_is_error=True,
    )


def _type_contains_quote_or_non_struct_sf(
    tid: TypeId, dm: DeclMaterializer
) -> Bool:
    if not tid.is_valid():
        return False
    var queue: List[TypeId] = [tid]
    var head = 0
    var seen = Set[UInt32]()
    while head < len(queue):
        var cur = queue[head]
        head += 1
        var ct = dm.arenas.types.resolve_canonical(cur)
        if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
            continue
        if ct.raw in seen:
            continue
        seen.add(ct.raw)
        match dm.arenas.types.get(ct).kind:
            case .non_struct_type():
                return True
            case .tuple_type(tsp):
                var tv = dm.arenas.types.type_slice_view(tsp)
                for i in range(len(tv)):
                    queue.append(tv[i])
            case .pointer_type(inner, _, _) | .ref_type(
                inner, _, _
            ) | .meta_type(inner):
                queue.append(inner)
            case .type_projection(bt, _, pe):
                if bt.is_valid():
                    queue.append(bt)
                if pe.is_valid() and Int(pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .quote_node(_) = dm.arenas.param_exprs.nodes[
                        Int(pe.raw)
                    ]:
                        return True
            case .struct_type(_, psp):
                var pv = dm.arenas.types.param_slice_view(psp)
                for i in range(len(pv)):
                    var pe = pv[i]
                    if pe.is_valid() and Int(pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                            case .quote_node(_):
                                return True
                            case .value(.generator_val(gv_d, gv_sp)):
                                if (
                                    not gv_sp.is_empty()
                                    and dm.arenas.decls.is_valid_id(gv_d)
                                ):
                                    var gv_u = _unwrap_import_fast_sf(
                                        dm.arenas,
                                        dm.import_resolved_target,
                                        gv_d,
                                    )
                                    if (
                                        dm.arenas.decls.is_valid_id(gv_u)
                                        and dm.arenas.decls.get_entry(gv_u).kind
                                        == DeclKind.alias_decl
                                    ):
                                        return True
                            case .value(.type_val(tv)) | .type_param(tv, _):
                                queue.append(tv)
                            case _:
                                pass
            case _:
                pass
    return False


@inline(.never)
def _needs_sig_type_re_eval_sf(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """Returns True if a Phase 2 syntactic signature `TypeId` contains
    unresolved placeholders, projections, `MetaType`, `TypeList`, or
    `non_struct_type`/`quote_node` requiring Phase 2b AST/comptime evaluation.
    """
    if (
        not tid.is_valid()
        or _type_contains_error_sf(tid, dm)
        or _type_contains_quote_or_non_struct_sf(tid, dm)
    ):
        return True
    var queue: List[Tuple[TypeId, Int]] = [(tid, 0)]
    var head = 0
    var seen = Set[UInt32]()
    while head < len(queue):
        var cur = queue[head][0]
        var d = queue[head][1]
        head += 1
        if d > 4 or not cur.is_valid():
            continue
        var ct = dm.arenas.types.resolve_canonical(cur)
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
                | .generator_type(_, _, _)
                | .mlir_deferred_type(_)
                | .meta_type(_)
            ):
                return True
            case .type_projection(bt, md, _):
                if not dm.arenas.decls.is_valid_id(md):
                    return True
                queue.append((bt, d + 1))
            case .tuple_type(tsp):
                var tv = dm.arenas.types.type_slice_view(tsp)
                for i in range(len(tv)):
                    queue.append((tv[i], d + 1))
            case .pointer_type(inner, _, _) | .ref_type(inner, _, _):
                queue.append((inner, d + 1))
            case .fn_type(ft_ps, ft_as, ft_rt, _):
                if ft_rt.is_valid():
                    queue.append((ft_rt, d + 1))
                var ft_pv = dm.arenas.types.fn_param_slice_view(ft_ps)
                for i in range(len(ft_pv)):
                    if ft_pv[i].type_id.is_valid():
                        queue.append((ft_pv[i].type_id, d + 1))
                var ft_av = dm.arenas.types.fn_param_slice_view(ft_as)
                for i in range(len(ft_av)):
                    if (
                        ft_av[i].passing != PassingKind.variadic_vals
                        and ft_av[i].passing != PassingKind.variadic_types
                        and ft_av[i].type_id.is_valid()
                        and not _is_typelist_type_sf(dm, ft_av[i].type_id)
                    ):
                        queue.append((ft_av[i].type_id, d + 1))
            case .simd_type(dt_e, w_e):
                for pe in [dt_e, w_e]:
                    if pe.is_valid() and Int(pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .quote_node(_) = dm.arenas.param_exprs.nodes[
                            Int(pe.raw)
                        ]:
                            return True
            case .struct_type(sd_r, psp):
                var sd = _unwrap_import_fast_sf(
                    dm.arenas, dm.import_resolved_target, sd_r
                )
                if dm.arenas.decls.is_valid_id(sd):
                    var sk_sf = (
                        dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                            sd, dm.arenas.decls, dm.arenas.interner
                        )
                    )
                    if sk_sf == StdSymbolKind.type_list:
                        return True
                    var specs = _struct_param_specs_snap_arenas(dm.arenas, sd)
                    var sk_strict = dm.arenas.std_symbols.kind_of_decl(sd)
                    var is_unparam_std_lit = (
                        sk_strict == StdSymbolKind.float_literal
                        or sk_strict == StdSymbolKind.int_literal
                    )
                    if (
                        psp.is_empty()
                        and len(specs) > 0
                        and not is_unparam_std_lit
                    ):
                        var has_req = False
                        for si in range(len(specs)):
                            if (
                                not specs[si].has_default
                                and specs[si].passing != PassingKind.infer_only
                                and specs[si].passing != PassingKind.implicit
                            ):
                                has_req = True
                                break
                        if has_req:
                            return True
                    var pv = dm.arenas.types.param_slice_view(psp)
                    var n_mchk = min(len(pv), len(specs))
                    for i in range(n_mchk):
                        var pe_m = pv[i]
                        if pe_m.is_valid() and Int(pe_m.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            var gnm = dm.arenas.interner.resolve_ref(
                                specs[i].name_sym
                            )
                            if "._mlir_origin" in gnm or gnm == "mut":
                                match dm.arenas.param_exprs.nodes[
                                    Int(pe_m.raw)
                                ]:
                                    case (
                                        .value(.type_val(_))
                                        | .type_param(_, _)
                                        | .value(.none_val())
                                    ):
                                        return True
                                    case .value(.ellipsis_val()):
                                        var is_poly_mut_slot = False
                                        if (
                                            gnm == "mut"
                                            and len(pv) == len(specs)
                                            and dm.is_std_package_decl(sd)
                                        ):
                                            for sj in range(len(pv)):
                                                if sj == i:
                                                    continue
                                                var sgnm = dm.arenas.interner.resolve_ref(
                                                    specs[sj].name_sym
                                                )
                                                if (
                                                    "._mlir_origin" not in sgnm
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
                                                            and not _is_untracked_origin_sf(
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
                                                            var sfpe = sfv[sfi]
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
                                                                        and not _is_untracked_origin_sf(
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
                                            var pc = dm.arenas.types.resolve_canonical(
                                                ptid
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
                                                    case .struct_type(bsd, _):
                                                        var bsdu = _unwrap_import_fast_sf(
                                                            dm.arenas,
                                                            dm.import_resolved_target,
                                                            bsd,
                                                        )
                                                        if (
                                                            dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                                                                bsdu,
                                                                dm.arenas.decls,
                                                                dm.arenas.interner,
                                                            )
                                                            == StdSymbolKind.bool_type
                                                        ):
                                                            is_bool_pt = True
                                                    case _:
                                                        pass
                                            if not is_bool_pt:
                                                return True
                                    case _:
                                        pass
                    for i in range(len(pv)):
                        var pe = _unwrap_pe_sf(dm.arenas, pv[i])
                        if not pe.is_valid():
                            continue
                        if Int(pe.raw) < len(dm.arenas.param_exprs.nodes):
                            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                                case .quote_node(_):
                                    return True
                                case .value(.type_val(tv)) | .type_param(tv, _):
                                    queue.append((tv, d + 1))
                                case _:
                                    pass
            case _:
                pass
    return False


# ---------------------------------------------------------------------------
# Type Projection & Struct Param Normalization (Phase 2b)
# ---------------------------------------------------------------------------


@inline(.never)
def _resolve_sig_type_projections(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> TypeId:
    """Unwraps `MetaType`, resolves closed `type_projection` / alias refs, and
    normalizes leading origin mutability & folded `struct_type` parameters."""
    if depth > 6 or not tid.is_valid():
        return tid
    var cur = tid
    if case .some(mi) = _is_meta_type_val_sf(dm.arenas, cur):
        if mi.is_valid():
            cur = mi
    if depth <= 4:
        var ms = resolve_mojo_source_struct_type_projection(cur, dm, diag)
        if ms.is_valid() and ms != cur:
            cur = ms
    var ct = dm.arenas.types.resolve_canonical(cur)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return cur
    match dm.arenas.types.get(ct).kind:
        case .struct_type(sd_c, psp_c):
            var sd_copy = sd_c
            var psp_copy = psp_c
            var pv_v = dm.arenas.types.param_slice_view(psp_copy)
            var pv = List[ParamExprId](capacity=len(pv_v))
            for i in range(len(pv_v)):
                pv.append(pv_v[i])
            var np = List[ParamExprId](capacity=len(pv))
            var changed = False
            for i in range(len(pv)):
                var pe = pv[i]
                var new_pe = pe
                if pe.is_valid() and Int(pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                        case .value(.type_val(tv)):
                            var tv_c = tv
                            var rtv = _resolve_sig_type_projections(
                                tv_c,
                                dm,
                                diag,
                                eval_ctx,
                                cf_ctx,
                                span,
                                depth + 1,
                            )
                            if rtv.is_valid() and rtv != tv_c:
                                new_pe = dm.arenas.param_exprs.make_type(rtv)
                                changed = True
                        case .type_param(tv, _):
                            var tv_c = tv
                            var rtv = _resolve_sig_type_projections(
                                tv_c,
                                dm,
                                diag,
                                eval_ctx,
                                cf_ctx,
                                span,
                                depth + 1,
                            )
                            if rtv.is_valid() and rtv != tv_c:
                                new_pe = dm.arenas.param_exprs.make_type(rtv)
                                changed = True
                        case (
                            .struct_extract_named(_, _, _)
                            | .param_op(_, _, _)
                            | .apply(_, _, _)
                        ):
                            var res_se = resolve_mojo_source_alias_refs_in_pe(
                                dm, diag, pe
                            )
                            if res_se != pe and res_se.is_valid():
                                new_pe = res_se
                                changed = True
                            var pev_tok = eval_ctx.begin_speculative_diags()
                            var pev = eval_param_expr_with_inliner(
                                new_pe,
                                eval_ctx,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                cf_ctx.memo.inliner,
                                diag,
                                span,
                                emit_div_zero_error=False,
                            )
                            eval_ctx.discard_speculative_diags(pev_tok, diag)
                            eval_ctx.end_speculative_diags(
                                pev_tok, diag, commit=False
                            )
                            if pev.kind == EvalOutcomeKind.folded:
                                var accept_pev = False
                                match pev.value:
                                    case (
                                        .int_val(_, _)
                                        | .bool_val(_)
                                        | .dtype_val(_)
                                        | .string_val(_)
                                        | .type_val(_)
                                        | .singleton_val(_)
                                        | .origin_val(_)
                                        | .param_list_val(_, _)
                                    ):
                                        accept_pev = True
                                    case .struct_val(_, sv_fsp):
                                        var sv_concrete = True
                                        var sv_fv = (
                                            dm.arenas.param_exprs.args_view(
                                                sv_fsp
                                            )
                                        )
                                        for sfi in range(len(sv_fv)):
                                            var fpe = sv_fv[sfi]
                                            if fpe.is_valid() and Int(
                                                fpe.raw
                                            ) < len(
                                                dm.arenas.param_exprs.nodes
                                            ):
                                                match dm.arenas.param_exprs.nodes[
                                                    Int(fpe.raw)
                                                ]:
                                                    case .value(_):
                                                        pass
                                                    case _:
                                                        sv_concrete = False
                                                        break
                                        accept_pev = sv_concrete
                                    case _:
                                        pass
                                if accept_pev:
                                    new_pe = dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(pev.value)
                                    )
                                    changed = True
                        case _:
                            pass
                np.append(new_pe)
            var out_t = cur
            if changed:
                out_t = dm.arenas.types.intern(
                    TypeKind.struct_type(
                        sd_copy,
                        dm.arenas.types.intern_param_slice(ImmSpan(np)),
                    )
                )
            return infer_struct_leading_origin_mut_pe_eval(out_t, dm)
        case .type_projection(base_t, member_d, pe):
            var member_copy = member_d
            var pe_copy = pe
            var base_copy = base_t
            if (
                not dm.arenas.decls.is_valid_id(member_copy)
                and pe_copy.is_valid()
            ):
                var bc = dm.arenas.types.resolve_canonical(base_copy)
                var is_type_base = not bc.is_valid()
                if bc.is_valid() and Int(bc.raw) < Int(dm.arenas.types.count()):
                    if case .type_type() = dm.arenas.types.get(bc).kind:
                        is_type_base = True
                if is_type_base:
                    var ev_tok = eval_ctx.begin_speculative_diags()
                    var ev = eval_param_expr_with_inliner(
                        pe_copy,
                        eval_ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        cf_ctx.memo.inliner,
                        diag,
                        span,
                        emit_div_zero_error=False,
                    )
                    eval_ctx.discard_speculative_diags(ev_tok, diag)
                    eval_ctx.end_speculative_diags(ev_tok, diag, commit=False)
                    if ev.kind == EvalOutcomeKind.folded:
                        match ev.value:
                            case .type_val(tv) | .singleton_val(tv):
                                if tv.is_valid() and tv != cur:
                                    return _resolve_sig_type_projections(
                                        tv,
                                        dm,
                                        diag,
                                        eval_ctx,
                                        cf_ctx,
                                        span,
                                        depth + 1,
                                    )
                            case _:
                                pass
                    var pe_u = _unwrap_pe_sf(dm.arenas, pe_copy)
                    if pe_u.is_valid() and Int(pe_u.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(pe_u.raw)]:
                            case .value(.type_val(inner_tv)) | .value(
                                .singleton_val(inner_tv)
                            ) | .type_param(inner_tv, _):
                                if inner_tv.is_valid() and inner_tv != cur:
                                    return _resolve_sig_type_projections(
                                        inner_tv,
                                        dm,
                                        diag,
                                        eval_ctx,
                                        cf_ctx,
                                        span,
                                        depth + 1,
                                    )
                            case _:
                                pass
                    if Int(pe_copy.raw) < len(dm.arenas.param_exprs.nodes):
                        if case .param_op(
                            ParamOpCode.select, sel_sp, _
                        ) = dm.arenas.param_exprs.nodes[Int(pe_copy.raw)]:
                            var sel_av = dm.arenas.param_exprs._snapshot_args(
                                sel_sp
                            )
                            if len(sel_av) == 3:
                                var sel_v = prove_bool_expr(
                                    eval_ctx,
                                    dm.arenas.types,
                                    dm.arenas.param_exprs,
                                    dm.arenas.origins,
                                    dm.arenas.traits,
                                    PValue.symbolic_param_expr(sel_av[0]),
                                )
                                var pick = ParamExprId.INVALID
                                if sel_v == TriBool.yes:
                                    pick = sel_av[1]
                                elif sel_v == TriBool.no:
                                    pick = sel_av[2]
                                if pick.is_valid() and Int(pick.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    match dm.arenas.param_exprs.nodes[
                                        Int(pick.raw)
                                    ]:
                                        case .value(.type_val(ptv)) | .value(
                                            .singleton_val(ptv)
                                        ) | .type_param(ptv, _):
                                            if ptv.is_valid() and ptv != cur:
                                                return _resolve_sig_type_projections(
                                                    ptv,
                                                    dm,
                                                    diag,
                                                    eval_ctx,
                                                    cf_ctx,
                                                    span,
                                                    depth + 1,
                                                )
                                        case _:
                                            pass
            return cur
        case .ref_type(inner_r, ro_r, ra_r):
            var inner_c = inner_r
            var ro_c = ro_r
            var ra_c = ra_r
            var ri = _resolve_sig_type_projections(
                inner_c, dm, diag, eval_ctx, cf_ctx, span, depth + 1
            )
            if ri.is_valid() and ri != inner_c:
                return dm.arenas.types.intern(TypeKind.ref_type(ri, ro_c, ra_c))
            return cur
        case .tuple_type(tsp):
            var tsp_c = tsp
            var tv_v = dm.arenas.types.type_slice_view(tsp_c)
            var tv_snap = List[TypeId](capacity=len(tv_v))
            for i in range(len(tv_v)):
                tv_snap.append(tv_v[i])
            var nt = List[TypeId](capacity=len(tv_snap))
            var t_ch = False
            for i in range(len(tv_snap)):
                var et = tv_snap[i]
                var rt = _resolve_sig_type_projections(
                    et, dm, diag, eval_ctx, cf_ctx, span, depth + 1
                )
                if rt != et:
                    t_ch = True
                nt.append(rt)
            if t_ch:
                return dm.arenas.types.intern(
                    TypeKind.tuple_type(
                        dm.arenas.types.intern_type_slice(ImmSpan(nt))
                    )
                )
            return cur
        case _:
            return cur


# ---------------------------------------------------------------------------
# Shorthand `-> ref[self.data[0]] T` / `-> ref[e1, e2] T` Origin Resolution
# ---------------------------------------------------------------------------


def _resolve_place_expr_type_sf(
    ast_idx: UInt32,
    expr_id: ExprId,
    fn_decl: DeclId,
    enc_type: DeclId,
    enc_self_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    depth: Int = 0,
) -> TypeId:
    """Resolves the static `TypeId` of a place expression (`self`, `arg`,
    `self.field`) in a function signature's shorthand `ref[...]` origin."""
    if (
        depth > 8
        or not expr_id.is_valid()
        or Int(ast_idx) >= len(dm.files.asts)
    ):
        return TypeId.INVALID
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return TypeId.INVALID
    var ek = dm.files.asts[Int(ast_idx)].get_expr(eu).kind
    match ek:
        case .decl_ref(sym, _):
            if sym == StringInterner.SYM_SELF and enc_self_tid.is_valid():
                return enc_self_tid
            if case .some(ad) = dm.fn_arg_decls.find((fn_decl, sym)):
                if dm.arenas.decls.has_signature(ad):
                    var at = dm.arenas.decls.get_signature(ad).type_id
                    var ac = dm.arenas.types.resolve_canonical(at)
                    if ac.is_valid() and Int(ac.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(rin, _, _) = dm.arenas.types.get(
                            ac
                        ).kind:
                            return rin
                    return at
            return TypeId.INVALID
        case .attr_ref(base_e, msym, _):
            var bt = _resolve_place_expr_type_sf(
                ast_idx,
                base_e,
                fn_decl,
                enc_type,
                enc_self_tid,
                dm,
                diag,
                span,
                depth + 1,
            )
            var bc = dm.arenas.types.resolve_canonical(bt)
            if not bc.is_valid() or Int(bc.raw) >= Int(dm.arenas.types.count()):
                return TypeId.INVALID
            if case .ref_type(rin, _, _) = dm.arenas.types.get(bc).kind:
                bc = dm.arenas.types.resolve_canonical(rin)
            if not bc.is_valid() or Int(bc.raw) >= Int(dm.arenas.types.count()):
                return TypeId.INVALID
            if case .struct_type(sd_r, _) = dm.arenas.types.get(bc).kind:
                var sd = _unwrap_import_fast_sf(
                    dm.arenas, dm.import_resolved_target, sd_r
                )
                if dm.arenas.decls.is_valid_id(sd):
                    if not dm.arenas.decls.has_body(sd):
                        try:
                            _ = dm.materialize_decl_body(diag, sd, span)
                        except:
                            pass
                    if dm.arenas.decls.has_signature(sd):
                        var ms = dm.arenas.decls.get_signature(sd).members_scope
                        if ms.is_valid():
                            var hits = dm.arenas.scopes.lookup_local(ms, msym)
                            for hi in range(len(hits)):
                                var md = _unwrap_import_fast_sf(
                                    dm.arenas,
                                    dm.import_resolved_target,
                                    hits[hi],
                                )
                                if (
                                    dm.arenas.decls.is_valid_id(md)
                                    and dm.arenas.decls.get_entry(md).kind
                                    == DeclKind.field_decl
                                ):
                                    if not dm.arenas.decls.has_signature(md):
                                        try:
                                            _ = dm.resolve_decl_signature(
                                                diag, md, span
                                            )
                                        except:
                                            pass
                                    if dm.arenas.decls.has_signature(md):
                                        return dm.arenas.decls.get_signature(
                                            md
                                        ).type_id
            return TypeId.INVALID
        case _:
            return TypeId.INVALID


def _subst_getitem_return_origin_sf(
    base_oid: OriginId,
    getitem_decl: DeclId,
    mut dm: DeclMaterializer,
) -> OriginId:
    """Given a `__getitem__` method returning `ref[ret_o] T`, substitutes its
    `self` parameter origin with `base_oid` to yield the element/interior origin.
    """
    if (
        not base_oid.is_valid()
        or not dm.arenas.decls.is_valid_id(getitem_decl)
        or not dm.arenas.decls.has_signature(getitem_decl)
    ):
        return OriginId.INVALID
    var gsig = dm.arenas.decls.get_signature(getitem_decl).copy()
    var gct = dm.arenas.types.resolve_canonical(gsig.type_id)
    if not gct.is_valid() or Int(gct.raw) >= Int(dm.arenas.types.count()):
        return OriginId.INVALID
    var ret_t = TypeId.INVALID
    var args_sp = SliceSpan.EMPTY
    match dm.arenas.types.get(gct).kind:
        case .fn_type(_, a_sp, r_t, _):
            args_sp = a_sp
            ret_t = r_t
        case .generator_type(_, bt, _):
            var btc = dm.arenas.types.resolve_canonical(bt)
            if btc.is_valid() and Int(btc.raw) < Int(dm.arenas.types.count()):
                if case .fn_type(_, a_sp2, r_t2, _) = dm.arenas.types.get(
                    btc
                ).kind:
                    args_sp = a_sp2
                    ret_t = r_t2
        case _:
            return OriginId.INVALID
    var rc = dm.arenas.types.resolve_canonical(ret_t)
    if not rc.is_valid() or Int(rc.raw) >= Int(dm.arenas.types.count()):
        return OriginId.INVALID
    var ret_oid = OriginId.INVALID
    if case .ref_type(_, ro, _) = dm.arenas.types.get(rc).kind:
        ret_oid = ro
    if not ret_oid.is_valid() or _is_untracked_origin_sf(
        dm.arenas.origins, ret_oid
    ):
        return OriginId.INVALID

    # Find `self`'s origin ParamDeclId or De Bruijn param ref inside `getitem_decl`
    var self_decl_map = Dict[DeclId, ParamExprId]()
    var base_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.origin_val(base_oid))
    )
    if case .some(sad) = dm.fn_arg_decls.find(
        (getitem_decl, StringInterner.SYM_SELF)
    ):
        self_decl_map[sad] = base_pe
    var av = dm.arenas.types.fn_param_slice_view(args_sp)
    if len(av) > 0:
        var a0c = dm.arenas.types.resolve_canonical(av[0].type_id)
        if a0c.is_valid() and Int(a0c.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(_, a0_o, _) = dm.arenas.types.get(a0c).kind:
                var a0_u = dm.arenas.origins.strip_mut_cast(a0_o)
                if a0_u.is_valid() and Int(a0_u.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    if case .param_decl_ref(pd0, _) = dm.arenas.origins.get(
                        a0_u
                    ):
                        self_decl_map[pd0] = base_pe
    # Also check implicit origin parameter `param_decls` for `.mojoc` `List.__getitem__`
    var gp_v = dm.arenas.decls.decl_ids_view(gsig.param_decls)
    for pi in range(len(gp_v)):
        var pd = gp_v[pi]
        if dm.arenas.decls.is_valid_id(pd) and dm.arenas.decls.has_signature(
            pd
        ):
            var pty = dm.arenas.types.resolve_canonical(
                dm.arenas.decls.get_signature(pd).type_id
            )
            if pty.is_valid() and Int(pty.raw) < Int(dm.arenas.types.count()):
                if case .origin_type(_) = dm.arenas.types.get(pty).kind:
                    if pd not in self_decl_map:
                        self_decl_map[pd] = base_pe
    if len(self_decl_map) > 0:
        var hook = DeclMapSubstHook(
            self_decl_map, fold_ops=False, unwrap_upcast=False
        )
        var sub_o = run_ir_transform_origin(
            ret_oid,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            hook,
        )
        if (
            sub_o.is_valid()
            and sub_o != ret_oid
            and not _is_untracked_origin_sf(dm.arenas.origins, sub_o)
        ):
            return sub_o
    # Handle `.mojoc` `interior_origin(param_index_ref(...), tag)` -> rewrite base
    var ro_u = dm.arenas.origins.strip_mut_cast(ret_oid)
    if ro_u.is_valid() and Int(ro_u.raw) < Int(dm.arenas.origins.count()):
        if case .interior_origin(_, tag_sym, _) = dm.arenas.origins.get(ro_u):
            var tag_c = tag_sym
            try:
                return dm.arenas.origins.intern_interior(base_oid, tag_c)
            except:
                return base_oid
        if case .param_index_ref(_, _, _) = dm.arenas.origins.get(ro_u):
            return base_oid
    return OriginId.INVALID


@inline(.never)
def _resolve_shorthand_ref_origin_sf(
    file_id: FileId,
    ast_idx: UInt32,
    orig_e: ExprId,
    fn_scope: ScopeId,
    fn_decl: DeclId,
    enc_type: DeclId,
    enc_self_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> OriginId:
    """Resolves shorthand runtime origin expressions inside `-> ref[...]`
    (e.g., `-> ref[self.data[0]] String`, `-> ref[self.a[0], self.b[0]] Int`,
    `-> ref[origin_of(a, b)] T`) in Phase 2b without Phase 3 synthesis."""
    if not orig_e.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return OriginId.INVALID
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(orig_e)
    if not u.is_valid():
        return OriginId.INVALID

    # Unwrap multi-expr comma shorthand tuples & `origin_of(a, b, ...)`
    var exprs = List[ExprId]()
    var work: List[ExprId] = [u]
    var steps = 0
    while len(work) > 0 and steps < 64:
        steps += 1
        var cur = dm.files.asts[Int(ast_idx)].unwrap_parens(work.pop())
        if not cur.is_valid():
            continue
        match dm.files.asts[Int(ast_idx)].get_expr(cur).kind:
            case .tuple_lit(tup_sp):
                var tv = dm.files.asts[Int(ast_idx)].view_expr_ids(tup_sp)
                for i in range(len(tv) - 1, -1, -1):
                    if tv[i].is_valid():
                        work.append(tv[i])
            case .magic_call(mk, args_sp):
                if mk == AstMagicKind.magic_origin_of:
                    var av = dm.files.asts[Int(ast_idx)].view_call_args(args_sp)
                    for i in range(len(av) - 1, -1, -1):
                        if av[i].value.is_valid():
                            work.append(av[i].value)
                else:
                    exprs.append(cur)
            case .call(ce, args_sp):
                var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(ce)
                var is_oof = False
                if cu.is_valid():
                    if case .decl_ref(csym, _) = (
                        dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                    ):
                        if (
                            csym == StringInterner.SYM_ORIGIN_OF
                            or csym == StringInterner.SYM_DUNDER_ORIGIN_OF
                        ):
                            is_oof = True
                if is_oof:
                    var av = dm.files.asts[Int(ast_idx)].view_call_args(args_sp)
                    for i in range(len(av) - 1, -1, -1):
                        if av[i].value.is_valid():
                            work.append(av[i].value)
                else:
                    exprs.append(cur)
            case _:
                exprs.append(cur)

    if len(exprs) == 0:
        return OriginId.INVALID

    var collected = List[OriginId]()
    var getitem_sym = StringInterner.SYM_GETITEM
    for ei in range(len(exprs)):
        var ce = exprs[ei]
        # 1. Try comptime AST evaluator first (origin params / aliases / casts)
        var ct_tok = eval_ctx.begin_speculative_diags()
        var o_er = eval_comptime_ast_expr(
            file_id,
            ast_idx,
            ce,
            fn_scope,
            dm,
            diag,
            eval_ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        eval_ctx.discard_speculative_diags(ct_tok, diag)
        eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
        var got_o = OriginId.INVALID
        var mut_untracked_fb = OriginId.INVALID
        if o_er.kind != EvalOutcomeKind.error_poisoned:
            if case .some(ov) = extract_origin_from_pvalue(
                dm.arenas, dm.pg, dm.import_resolved_target, o_er.value
            ):
                if ov.is_valid():
                    if not _is_untracked_origin_sf(dm.arenas.origins, ov):
                        got_o = ov
                    elif (
                        dm.arenas.origins.mutability_of(ov)
                        == OriginMutability.mut()
                    ):
                        mut_untracked_fb = ov
        # 2. Try `dm._lower_ast_to_origin_id` (handles `self`, `self.field`, `p[].field`, `_get_owned_interior`, etc.)
        if not got_o.is_valid():
            var _sp_lo = diag.begin_spec_scope()
            var lo = dm._lower_ast_to_origin_id(
                diag, file_id, ast_idx, ce, fn_scope, span
            )
            diag.end_spec_scope_rollback(_sp_lo)
            if lo.is_valid():
                if not _is_untracked_origin_sf(dm.arenas.origins, lo):
                    got_o = lo
                elif (
                    not mut_untracked_fb.is_valid()
                    and dm.arenas.origins.mutability_of(lo)
                    == OriginMutability.mut()
                ):
                    mut_untracked_fb = lo
        # 3. Handle container subscript place expressions (`self.data[0]`, `xs[i]`)
        if not got_o.is_valid():
            if case .subscript(sub_base, sub_args) = (
                dm.files.asts[Int(ast_idx)].get_expr(ce).kind
            ):
                var sb_c = sub_base
                var sa_c = sub_args
                var _sp_sb = diag.begin_spec_scope()
                var base_o = dm._lower_ast_to_origin_id(
                    diag, file_id, ast_idx, sb_c, fn_scope, span
                )
                diag.end_spec_scope_rollback(_sp_sb)
                if base_o.is_valid() and not _is_untracked_origin_sf(
                    dm.arenas.origins, base_o
                ):
                    var base_t = _resolve_place_expr_type_sf(
                        ast_idx,
                        sb_c,
                        fn_decl,
                        enc_type,
                        enc_self_tid,
                        dm,
                        diag,
                        span,
                    )
                    var bt_c = dm.arenas.types.resolve_canonical(base_t)
                    if bt_c.is_valid() and Int(bt_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(bsd_r, _) = dm.arenas.types.get(
                            bt_c
                        ).kind:
                            var bsd = _unwrap_import_fast_sf(
                                dm.arenas, dm.import_resolved_target, bsd_r
                            )
                            if dm.arenas.decls.is_valid_id(bsd):
                                var bsk = dm.arenas.std_symbols.kind_of_decl(
                                    bsd
                                )
                                if (
                                    bsk == StdSymbolKind.tuple
                                    or bsk == StdSymbolKind.variadic_pack
                                    or bsk == StdSymbolKind.variadic_list
                                    or bsk == StdSymbolKind.variadic_list_mem
                                ):
                                    var sav = dm.files.asts[
                                        Int(ast_idx)
                                    ].view_call_args(sa_c)
                                    if len(sav) > 0 and sav[0].value.is_valid():
                                        var idx_e = sav[0].value
                                        var _sp_ix = diag.begin_spec_scope()
                                        try:
                                            var ix_r = (
                                                dm._lower_ast_to_param_expr(
                                                    diag,
                                                    file_id,
                                                    ast_idx,
                                                    idx_e,
                                                    fn_scope,
                                                    span,
                                                )
                                            )
                                            if (
                                                not ix_r[1]
                                                and ix_r[0].is_valid()
                                            ):
                                                got_o = dm.arenas.origins.intern_element(
                                                    base_o, ix_r[0]
                                                )
                                        except:
                                            pass
                                        diag.end_spec_scope_rollback(_sp_ix)
                                if not got_o.is_valid():
                                    if not dm.arenas.decls.has_body(bsd):
                                        try:
                                            _ = dm.materialize_decl_body(
                                                diag, bsd, span
                                            )
                                        except:
                                            pass
                                    if dm.arenas.decls.has_signature(bsd):
                                        var bms = dm.arenas.decls.get_signature(
                                            bsd
                                        ).members_scope
                                        if bms.is_valid():
                                            var ghits = (
                                                dm.arenas.scopes.lookup_local(
                                                    bms, getitem_sym
                                                )
                                            )
                                            for ghi in range(len(ghits)):
                                                var gd = _unwrap_import_fast_sf(
                                                    dm.arenas,
                                                    dm.import_resolved_target,
                                                    ghits[ghi],
                                                )
                                                if not dm.arenas.decls.has_signature(
                                                    gd
                                                ):
                                                    try:
                                                        _ = dm.resolve_decl_signature(
                                                            diag, gd, span
                                                        )
                                                    except:
                                                        pass
                                                var sub_o = _subst_getitem_return_origin_sf(
                                                    base_o, gd, dm
                                                )
                                                if sub_o.is_valid():
                                                    got_o = sub_o
                                                    break
                    if not got_o.is_valid():
                        got_o = base_o
        if not got_o.is_valid() and mut_untracked_fb.is_valid():
            got_o = mut_untracked_fb
        if got_o.is_valid():
            collected.append(got_o)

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


# ---------------------------------------------------------------------------
# AST Signature Type Evaluation (Phase 2b, pure `eval/`, zero `sema/`)
# ---------------------------------------------------------------------------


@inline(.never)
def _eval_typeof_arg_expr_sf(
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    enc_self_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> TypeId:
    """Synthesizes the static type of simple value expressions inside
    `-> type_of(...)` return annotations (e.g. `type_of(rhs / self)`,
    `type_of(rhs.__mod__(self))`, `type_of(numerator.__ceildiv__(denominator))`).
    """
    if (
        depth > 8
        or not expr_id.is_valid()
        or Int(ast_idx) >= len(dm.files.asts)
    ):
        return TypeId.INVALID
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return TypeId.INVALID
    var ek = dm.files.asts[Int(ast_idx)].get_expr(eu).kind
    match ek:
        case .decl_ref(sym, _):
            if sym == StringInterner.SYM_SELF and enc_self_tid.is_valid():
                return enc_self_tid
            if case .some(rt_t) = cf_ctx.exec.runtime_arg_types.find(sym):
                if rt_t.is_valid():
                    var rtc = dm.arenas.types.resolve_canonical(rt_t)
                    if rtc.is_valid() and Int(rtc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(in_t, _, _) = dm.arenas.types.get(
                            rtc
                        ).kind:
                            return in_t
                    return rt_t
            return TypeId.INVALID
        case .int_lit(_, _, _):
            return dm.arenas.types.intern(TypeKind.pop_int_literal_type())
        case .float_lit(_):
            return dm.arenas.types.intern(TypeKind.pop_float_literal_type())
        case .unary_op(_, inner_u):
            return _eval_typeof_arg_expr_sf(
                ast_idx,
                inner_u,
                scope,
                enc_self_tid,
                dm,
                diag,
                cf_ctx,
                span,
                depth + 1,
            )
        case .binary_op(_, l_e, r_e):
            var l_ec = l_e
            var r_ec = r_e
            var lt = _eval_typeof_arg_expr_sf(
                ast_idx,
                l_ec,
                scope,
                enc_self_tid,
                dm,
                diag,
                cf_ctx,
                span,
                depth + 1,
            )
            if lt.is_valid():
                return lt
            return _eval_typeof_arg_expr_sf(
                ast_idx,
                r_ec,
                scope,
                enc_self_tid,
                dm,
                diag,
                cf_ctx,
                span,
                depth + 1,
            )
        case .call(cal_e, _):
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(cal_e)
            if cu.is_valid():
                if case .attr_ref(be, msym, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                ):
                    var be_c = be
                    var msym_c = msym
                    var bt = _eval_typeof_arg_expr_sf(
                        ast_idx,
                        be_c,
                        scope,
                        enc_self_tid,
                        dm,
                        diag,
                        cf_ctx,
                        span,
                        depth + 1,
                    )
                    if bt.is_valid():
                        var btc = dm.arenas.types.resolve_canonical(bt)
                        if btc.is_valid() and Int(btc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(btc).kind:
                                case .pop_int_literal_type():
                                    var il_sd = dm.arenas.std_symbols.primary_decl_for_kind(
                                        StdSymbolKind.int_literal
                                    )
                                    if not dm.arenas.decls.is_valid_id(il_sd):
                                        var il_sym = dm.arenas.interner.intern(
                                            StdSymbols.canonical_name(
                                                StdSymbolKind.int_literal
                                            )
                                        )
                                        var il_hits = dm.lookup_prelude_symbol(
                                            diag, il_sym
                                        )
                                        if len(il_hits) > 0:
                                            il_sd = _unwrap_import_fast_sf(
                                                dm.arenas,
                                                dm.import_resolved_target,
                                                il_hits[0],
                                            )
                                    if dm.arenas.decls.is_valid_id(il_sd):
                                        return dm.arenas.types.intern(
                                            TypeKind.struct_type(
                                                il_sd, SliceSpan.EMPTY
                                            )
                                        )
                                    return bt
                                case .pop_float_literal_type():
                                    var fl_sd = dm.arenas.std_symbols.primary_decl_for_kind(
                                        StdSymbolKind.float_literal
                                    )
                                    if not dm.arenas.decls.is_valid_id(fl_sd):
                                        var fl_sym = dm.arenas.interner.intern(
                                            StdSymbols.canonical_name(
                                                StdSymbolKind.float_literal
                                            )
                                        )
                                        var fl_hits = dm.lookup_prelude_symbol(
                                            diag, fl_sym
                                        )
                                        if len(fl_hits) > 0:
                                            fl_sd = _unwrap_import_fast_sf(
                                                dm.arenas,
                                                dm.import_resolved_target,
                                                fl_hits[0],
                                            )
                                    if dm.arenas.decls.is_valid_id(fl_sd):
                                        return dm.arenas.types.intern(
                                            TypeKind.struct_type(
                                                fl_sd, SliceSpan.EMPTY
                                            )
                                        )
                                    return bt
                                case _:
                                    pass
                            if case .struct_type(
                                bsd_r, _
                            ) = dm.arenas.types.get(btc).kind:
                                var bsd = _unwrap_import_fast_sf(
                                    dm.arenas,
                                    dm.import_resolved_target,
                                    bsd_r,
                                )
                                if dm.arenas.decls.is_valid_id(bsd):
                                    var bsk = (
                                        dm.arenas.std_symbols.kind_of_decl(bsd)
                                    )
                                    if (
                                        bsk == StdSymbolKind.float_literal
                                        or bsk == StdSymbolKind.int_literal
                                    ):
                                        return bt
                                    if dm.arenas.decls.has_signature(bsd):
                                        var bms = dm.arenas.decls.get_signature(
                                            bsd
                                        ).members_scope
                                        if bms.is_valid():
                                            var mhits = (
                                                dm.arenas.scopes.lookup_local(
                                                    bms, msym_c
                                                )
                                            )
                                            for mi in range(len(mhits)):
                                                var md = _unwrap_import_fast_sf(
                                                    dm.arenas,
                                                    dm.import_resolved_target,
                                                    mhits[mi],
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    md
                                                ) and dm.arenas.decls.has_signature(
                                                    md
                                                ):
                                                    var mt = dm.arenas.types.resolve_canonical(
                                                        dm.arenas.decls.get_signature(
                                                            md
                                                        ).type_id
                                                    )
                                                    if mt.is_valid() and Int(
                                                        mt.raw
                                                    ) < Int(
                                                        dm.arenas.types.count()
                                                    ):
                                                        if case .fn_type(
                                                            _, _, mrt, _
                                                        ) = dm.arenas.types.get(
                                                            mt
                                                        ).kind:
                                                            var mrt_c = mrt
                                                            var none_t = (
                                                                dm.arenas.types.none_type()
                                                            )
                                                            if (
                                                                mrt_c.is_valid()
                                                                and not _is_placeholder_type_sf(
                                                                    dm.arenas,
                                                                    mrt_c,
                                                                )
                                                                and mrt_c
                                                                != none_t
                                                            ):
                                                                return mrt_c
                        return bt
            return TypeId.INVALID
        case _:
            return TypeId.INVALID


@inline(.never)
def _eval_sig_type_ast_ref_and_sub(
    file_id: FileId,
    ast_idx: UInt32,
    te_u: ExprId,
    scope: ScopeId,
    fn_decl: DeclId,
    enc_type: DeclId,
    enc_self_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int,
    mut handled: Bool,
) -> TypeId:
    handled = True
    var te_k = dm.files.asts[Int(ast_idx)].get_expr(te_u).kind
    if case .binary_op(AstBinaryOp.type_pat, orig_e, inner_e) = te_k:
        var orig_c = orig_e
        var inner_c = inner_e
        var inner_t = _eval_sig_type_ast_expr(
            file_id,
            ast_idx,
            inner_c,
            scope,
            fn_decl,
            enc_type,
            enc_self_tid,
            dm,
            diag,
            eval_ctx,
            cf_ctx,
            span,
            depth + 1,
        )
        if not inner_t.is_valid() or dm.arenas.types.is_error_type(inner_t):
            var _sp_it = diag.begin_spec_scope()
            try:
                var tr_i = dm._resolve_expr_for_cycles_and_type(
                    diag, file_id, ast_idx, inner_c, scope, span
                )
                if not tr_i[1] and tr_i[0]:
                    inner_t = tr_i[0].value()
            except:
                pass
            diag.end_spec_scope_rollback(_sp_it)
        if not inner_t.is_valid():
            return TypeId.INVALID
        var oid = _resolve_shorthand_ref_origin_sf(
            file_id,
            ast_idx,
            orig_c,
            scope,
            fn_decl,
            enc_type,
            enc_self_tid,
            dm,
            diag,
            eval_ctx,
            cf_ctx,
            span,
        )
        if not oid.is_valid():
            oid = dm.arenas.origins.intern_untracked_origin(
                OriginMutability.imm()
            )
        return dm.arenas.types.intern(TypeKind.ref_type(inner_t, oid, 0))

    # 2. `TraitA & TraitB`
    if case .binary_op(AstBinaryOp.bit_and, l_e, r_e) = te_k:
        var l_c = l_e
        var r_c = r_e
        var l_t = _eval_sig_type_ast_expr(
            file_id,
            ast_idx,
            l_c,
            scope,
            fn_decl,
            enc_type,
            enc_self_tid,
            dm,
            diag,
            eval_ctx,
            cf_ctx,
            span,
            depth + 1,
        )
        var r_t = _eval_sig_type_ast_expr(
            file_id,
            ast_idx,
            r_c,
            scope,
            fn_decl,
            enc_type,
            enc_self_tid,
            dm,
            diag,
            eval_ctx,
            cf_ctx,
            span,
            depth + 1,
        )
        if l_t.is_valid() and r_t.is_valid():
            if case .some(ti) = _combine_trait_bit_and_type(
                dm.arenas, l_t, r_t
            ):
                return ti
        return TypeId.INVALID

    # 3. `Some[Trait]`
    if case .subscript(sb, sargs) = te_k:
        var sb_c = sb
        var sa_c = sargs
        var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sb_c)
        if sbu.is_valid():
            if case .decl_ref(ssym, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
            ):
                if (
                    StdSymbols.classify_sym(ssym, dm.arenas.interner)[0]
                    == StdSymbolKind.some
                ):
                    var sh = dm.arenas.scopes.lookup_lexical(scope, ssym)
                    if len(sh) == 0:
                        sh = dm.lookup_prelude_symbol(diag, ssym)
                    if len(sh) > 0:
                        var sd = _unwrap_import_fast_sf(
                            dm.arenas, dm.import_resolved_target, sh[0]
                        )
                        if (
                            dm.arenas.std_symbols.is_kind(
                                sd, StdSymbolKind.some
                            )
                            and dm.arenas.decls.get_entry(sd).kind
                            == DeclKind.alias_decl
                        ):
                            var av = dm.files.asts[Int(ast_idx)].view_call_args(
                                sa_c
                            )
                            if len(av) == 1 and av[0].value.is_valid():
                                var in_t = _eval_sig_type_ast_expr(
                                    file_id,
                                    ast_idx,
                                    av[0].value,
                                    scope,
                                    fn_decl,
                                    enc_type,
                                    enc_self_tid,
                                    dm,
                                    diag,
                                    eval_ctx,
                                    cf_ctx,
                                    span,
                                    depth + 1,
                                )
                                if (
                                    in_t.is_valid()
                                    and not dm.arenas.types.is_error_type(in_t)
                                ):
                                    return make_some_trait_type(dm.arenas, in_t)

    # 3b. `type_of(expr)` for method/operator expressions on runtime args
    handled = False
    return TypeId.INVALID


@inline(.never)
def _eval_sig_type_ast_typeof_and_attr(
    file_id: FileId,
    ast_idx: UInt32,
    te_u: ExprId,
    scope: ScopeId,
    fn_decl: DeclId,
    enc_type: DeclId,
    enc_self_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int,
    mut handled: Bool,
) -> TypeId:
    handled = True
    var te_k = dm.files.asts[Int(ast_idx)].get_expr(te_u).kind
    if case .magic_call(mk_to, to_args_m) = te_k:
        if mk_to == AstMagicKind.magic_type_of:
            var to_av_m = dm.files.asts[Int(ast_idx)].view_call_args(to_args_m)
            if len(to_av_m) == 1 and to_av_m[0].value.is_valid():
                var to_arg_m = to_av_m[0].value
                var to_t_m = _eval_typeof_arg_expr_sf(
                    ast_idx,
                    to_arg_m,
                    scope,
                    enc_self_tid,
                    dm,
                    diag,
                    cf_ctx,
                    span,
                )
                if to_t_m.is_valid() and not dm.arenas.types.is_error_type(
                    to_t_m
                ):
                    return to_t_m
    if case .call(to_cal, to_args) = te_k:
        var to_cu = dm.files.asts[Int(ast_idx)].unwrap_parens(to_cal)
        if to_cu.is_valid():
            if case .decl_ref(to_sym, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(to_cu).kind
            ):
                var to_nm = dm.arenas.interner.resolve_ref(to_sym)
                if to_nm == "type_of" or to_nm == "__type_of":
                    var to_av = dm.files.asts[Int(ast_idx)].view_call_args(
                        to_args
                    )
                    if len(to_av) == 1 and to_av[0].value.is_valid():
                        var to_arg_c = to_av[0].value
                        var to_t = _eval_typeof_arg_expr_sf(
                            ast_idx,
                            to_arg_c,
                            scope,
                            enc_self_tid,
                            dm,
                            diag,
                            cf_ctx,
                            span,
                        )
                        if (
                            to_t.is_valid()
                            and not dm.arenas.types.is_error_type(to_t)
                        ):
                            return to_t

    # 3c. `<runtime_arg>.<TypeParam>` (e.g. `out result: handle.T` for `handle: Coroutine[...]`)
    if case .attr_ref(ar_base, ar_sym, _) = te_k:
        var ar_bu = dm.files.asts[Int(ast_idx)].unwrap_parens(ar_base)
        if ar_bu.is_valid():
            if case .decl_ref(arg_sym, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(ar_bu).kind
            ):
                if case .some(rt_t_raw) = cf_ctx.exec.runtime_arg_types.find(
                    arg_sym
                ):
                    var rtc_a = dm.arenas.types.resolve_canonical(rt_t_raw)
                    if rtc_a.is_valid() and Int(rtc_a.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(rt_in, _, _) = dm.arenas.types.get(
                            rtc_a
                        ).kind:
                            rtc_a = dm.arenas.types.resolve_canonical(rt_in)
                    if rtc_a.is_valid() and Int(rtc_a.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(rsd_r, rpsp) = (
                            dm.arenas.types.get(rtc_a).kind
                        ):
                            var rsd = _unwrap_import_fast_sf(
                                dm.arenas, dm.import_resolved_target, rsd_r
                            )
                            if dm.arenas.decls.is_valid_id(
                                rsd
                            ) and dm.arenas.decls.has_signature(rsd):
                                var rpds = dm.arenas.decls.decl_ids_view(
                                    dm.arenas.decls.get_signature(
                                        rsd
                                    ).param_decls
                                )
                                var rpv = dm.arenas.types.param_slice_view(rpsp)
                                var matched_pd = DeclId.INVALID
                                var matched_pe = ParamExprId.INVALID
                                for rpi in range(len(rpds)):
                                    var rpd = rpds[rpi]
                                    if (
                                        dm.arenas.decls.is_valid_id(rpd)
                                        and dm.arenas.decls.get_entry(
                                            rpd
                                        ).name_sym
                                        == ar_sym
                                    ):
                                        matched_pd = rpd
                                        if rpi < len(rpv):
                                            matched_pe = rpv[rpi]
                                        break
                                if dm.arenas.decls.is_valid_id(
                                    matched_pd
                                ) and dm.arenas.decls.has_signature(matched_pd):
                                    var mp_bt = (
                                        dm.arenas.types.resolve_canonical(
                                            dm.arenas.decls.get_signature(
                                                matched_pd
                                            ).type_id
                                        )
                                    )
                                    var is_tp_b = False
                                    if mp_bt.is_valid() and Int(
                                        mp_bt.raw
                                    ) < Int(dm.arenas.types.count()):
                                        match dm.arenas.types.get(mp_bt).kind:
                                            case (
                                                .type_type()
                                                | .trait_type(_)
                                                | .trait_intersection(_)
                                                | .some_trait(_)
                                                | .meta_type(_)
                                            ):
                                                is_tp_b = True
                                            case _:
                                                pass
                                    if is_tp_b:
                                        var mpe_u = _unwrap_pe_sf(
                                            dm.arenas, matched_pe
                                        )
                                        if mpe_u.is_valid() and Int(
                                            mpe_u.raw
                                        ) < len(dm.arenas.param_exprs.nodes):
                                            match dm.arenas.param_exprs.nodes[
                                                Int(mpe_u.raw)
                                            ]:
                                                case .value(
                                                    .type_val(btv)
                                                ) | .value(
                                                    .singleton_val(btv)
                                                ) | .type_param(
                                                    btv, _
                                                ):
                                                    if btv.is_valid():
                                                        return btv
                                                case _:
                                                    pass
                                        return dm.arenas.types.intern(
                                            TypeKind.param_decl_type(matched_pd)
                                        )

    handled = False
    return TypeId.INVALID


@inline(.never)
def _eval_sig_type_ast_sub_fallback_args(
    file_id: FileId,
    ast_idx: UInt32,
    fb_args_sp: SliceSpan,
    scope: ScopeId,
    fn_decl: DeclId,
    enc_type: DeclId,
    enc_self_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int,
    mut fb_akws: List[UInt32],
    mut fb_pes: List[ParamExprId],
    mut any_fb_ok: Bool,
    mut fb_has_ellipsis: Bool,
):
    var fb_av = dm.files.asts[Int(ast_idx)].view_call_args(fb_args_sp)
    var fb_aexprs = List[ExprId](capacity=len(fb_av))
    for fai in range(len(fb_av)):
        fb_aexprs.append(fb_av[fai].value)
        fb_akws.append(fb_av[fai].keyword_sym)
    for fai in range(len(fb_aexprs)):
        var fae = fb_aexprs[fai]
        var fpe = ParamExprId.INVALID
        var fae_is_hole = False
        if fae.is_valid():
            var fae_u = dm.files.asts[Int(ast_idx)].unwrap_parens(fae)
            if fae_u.is_valid():
                match (dm.files.asts[Int(ast_idx)].get_expr(fae_u).kind):
                    case .discard_lit():
                        fae_is_hole = True
                    case .ellipsis_lit():
                        fae_is_hole = True
                        fb_has_ellipsis = True
                    case .decl_ref(fws_h, _):
                        if fws_h == StringInterner.SYM_WILDCARD:
                            fae_is_hole = True
                    case _:
                        pass
        if fae.is_valid() and not fae_is_hole:
            var fa_tok = eval_ctx.begin_speculative_diags()
            var fa_er = eval_comptime_ast_expr(
                file_id,
                ast_idx,
                fae,
                scope,
                dm,
                diag,
                eval_ctx,
                cf_ctx,
                require_comptime=False,
                is_unevaluated=True,
            )
            eval_ctx.discard_speculative_diags(fa_tok, diag)
            eval_ctx.end_speculative_diags(fa_tok, diag, commit=False)
            if fa_er.kind != EvalOutcomeKind.error_poisoned:
                match fa_er.value:
                    case .type_val(fatv) | .singleton_val(fatv):
                        if (
                            fatv.is_valid()
                            and not _type_contains_error_sf(fatv, dm)
                            and not _type_contains_quote_or_non_struct_sf(
                                fatv, dm
                            )
                        ):
                            fpe = dm.arenas.param_exprs.make_type(fatv)
                            any_fb_ok = True
                    case .symbolic_param_expr(faspe):
                        if faspe.is_valid() and Int(faspe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            var faspe_is_q = False
                            if case .quote_node(_) = (
                                dm.arenas.param_exprs.nodes[Int(faspe.raw)]
                            ):
                                faspe_is_q = True
                            if not faspe_is_q:
                                fpe = faspe
                                any_fb_ok = True
                    case .origin_val(fa_ov):
                        if fa_ov.is_valid() and not _is_untracked_origin_sf(
                            dm.arenas.origins, fa_ov
                        ):
                            fpe = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(fa_er.value)
                            )
                            any_fb_ok = True
                    case .error_pval(_):
                        pass
                    case .generator_val(gv_d, gv_sp):
                        var is_partial_alias_gen = False
                        if not gv_sp.is_empty() and dm.arenas.decls.is_valid_id(
                            gv_d
                        ):
                            var gv_u = _unwrap_import_fast_sf(
                                dm.arenas,
                                dm.import_resolved_target,
                                gv_d,
                            )
                            if (
                                dm.arenas.decls.is_valid_id(gv_u)
                                and dm.arenas.decls.get_entry(gv_u).kind
                                == DeclKind.alias_decl
                            ):
                                is_partial_alias_gen = True
                        if not is_partial_alias_gen:
                            fpe = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(fa_er.value)
                            )
                            any_fb_ok = True
                    case _:
                        fpe = dm.arenas.param_exprs.intern(
                            ParamExprNode.value(fa_er.value)
                        )
                        any_fb_ok = True
            if not fpe.is_valid():
                var sp_fb = diag.begin_spec_scope()
                try:
                    var lr_fb = dm._lower_ast_to_param_expr(
                        diag,
                        file_id,
                        ast_idx,
                        fae,
                        scope,
                        span,
                    )
                    if not lr_fb[1] and lr_fb[0].is_valid():
                        var lr_is_q = False
                        if Int(lr_fb[0].raw) < len(dm.arenas.param_exprs.nodes):
                            if case .quote_node(_) = (
                                dm.arenas.param_exprs.nodes[Int(lr_fb[0].raw)]
                            ):
                                lr_is_q = True
                        if not lr_is_q:
                            fpe = lr_fb[0]
                except:
                    pass
                diag.end_spec_scope_rollback(sp_fb)
        if not fpe.is_valid():
            fpe = dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.ellipsis_val())
            )
        fb_pes.append(fpe)


@inline(.never)
def _eval_sig_type_ast_sub_fallback(
    file_id: FileId,
    ast_idx: UInt32,
    fb_sb: ExprId,
    fb_sargs: SliceSpan,
    scope: ScopeId,
    fn_decl: DeclId,
    enc_type: DeclId,
    enc_self_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int,
    mut ev_tv: TypeId,
):
    var fb_base_e = fb_sb
    var fb_args_sp = fb_sargs
    var fb_sd = DeclId.INVALID
    var fb_btok = eval_ctx.begin_speculative_diags()
    var fb_ber = eval_comptime_ast_expr(
        file_id,
        ast_idx,
        fb_base_e,
        scope,
        dm,
        diag,
        eval_ctx,
        cf_ctx,
        require_comptime=False,
        is_unevaluated=True,
    )
    eval_ctx.discard_speculative_diags(fb_btok, diag)
    eval_ctx.end_speculative_diags(fb_btok, diag, commit=False)
    if fb_ber.kind != EvalOutcomeKind.error_poisoned:
        match fb_ber.value:
            case .generator_val(g_sd_r, g_psp_r):
                if g_psp_r.is_empty():
                    var g_sd = _unwrap_import_fast_sf(
                        dm.arenas, dm.import_resolved_target, g_sd_r
                    )
                    if dm.arenas.decls.is_valid_id(g_sd):
                        var gk = dm.arenas.decls.get_entry(g_sd).kind
                        if (
                            gk == DeclKind.struct_decl
                            or gk == DeclKind.enum_decl
                            or gk == DeclKind.union_decl
                        ):
                            fb_sd = g_sd
            case .type_val(t_fb) | .singleton_val(t_fb):
                var fb_bc = dm.arenas.types.resolve_canonical(t_fb)
                if fb_bc.is_valid() and Int(fb_bc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(fb_sd_r, fb_bpsp) = (
                        dm.arenas.types.get(fb_bc).kind
                    ):
                        if fb_bpsp.is_empty():
                            fb_sd = _unwrap_import_fast_sf(
                                dm.arenas,
                                dm.import_resolved_target,
                                fb_sd_r,
                            )
            case _:
                pass
    if not dm.arenas.decls.is_valid_id(fb_sd):
        var fb_bu = dm.files.asts[Int(ast_idx)].unwrap_parens(fb_base_e)
        if fb_bu.is_valid():
            if case .decl_ref(fb_sym, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(fb_bu).kind
            ):
                var fb_hits = dm.arenas.scopes.lookup_lexical(scope, fb_sym)
                if len(fb_hits) == 0:
                    fb_hits = dm.lookup_prelude_symbol(diag, fb_sym)
                if len(fb_hits) > 0:
                    var cand_sd = _unwrap_import_fast_sf(
                        dm.arenas,
                        dm.import_resolved_target,
                        fb_hits[0],
                    )
                    if dm.arenas.decls.is_valid_id(cand_sd):
                        var ck = dm.arenas.decls.get_entry(cand_sd).kind
                        if (
                            ck == DeclKind.struct_decl
                            or ck == DeclKind.enum_decl
                            or ck == DeclKind.union_decl
                        ):
                            fb_sd = cand_sd
    if dm.arenas.decls.is_valid_id(fb_sd):
        var fb_akws = List[UInt32]()
        var fb_pes = List[ParamExprId]()
        var any_fb_ok = False
        var fb_has_ellipsis = False
        _eval_sig_type_ast_sub_fallback_args(
            file_id,
            ast_idx,
            fb_args_sp,
            scope,
            fn_decl,
            enc_type,
            enc_self_tid,
            dm,
            diag,
            eval_ctx,
            cf_ctx,
            span,
            depth,
            fb_akws,
            fb_pes,
            any_fb_ok,
            fb_has_ellipsis,
        )
        if any_fb_ok and len(fb_pes) > 0:
            var eff_fb_pes = fb_pes^
            var fb_specs = _struct_param_specs_snap_arenas(dm.arenas, fb_sd)
            if dm.is_std_package_decl(fb_sd) and len(fb_specs) > len(
                eff_fb_pes
            ):
                var has_inf_or_mlir = False
                for fsi in range(len(fb_specs)):
                    var fsnm = dm.arenas.interner.resolve_ref(
                        fb_specs[fsi].name_sym
                    )
                    if (
                        fb_specs[fsi].passing == PassingKind.infer_only
                        or fsnm == "mut"
                        or "._mlir_origin" in fsnm
                    ):
                        has_inf_or_mlir = True
                        break
                if has_inf_or_mlir:
                    var ell_pe_fb = dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.ellipsis_val())
                    )
                    var aligned_pes = List[ParamExprId](capacity=len(fb_specs))
                    var aligned_set = List[Bool](capacity=len(fb_specs))
                    for _ in range(len(fb_specs)):
                        aligned_pes.append(ell_pe_fb)
                        aligned_set.append(False)
                    var pos_slot = 0
                    var align_ok = True
                    for fai in range(len(eff_fb_pes)):
                        var fkw = fb_akws[fai]
                        if fkw != 0:
                            var kw_found = False
                            for fsi in range(len(fb_specs)):
                                if fb_specs[fsi].name_sym == fkw:
                                    aligned_pes[fsi] = eff_fb_pes[fai]
                                    aligned_set[fsi] = True
                                    kw_found = True
                                    break
                            if not kw_found:
                                align_ok = False
                                break
                        else:
                            while pos_slot < len(fb_specs):
                                var psnm = dm.arenas.interner.resolve_ref(
                                    fb_specs[pos_slot].name_sym
                                )
                                if (
                                    aligned_set[pos_slot]
                                    or fb_specs[pos_slot].passing
                                    == PassingKind.infer_only
                                    or "._mlir_origin" in psnm
                                ):
                                    pos_slot += 1
                                else:
                                    break
                            if pos_slot < len(fb_specs):
                                aligned_pes[pos_slot] = eff_fb_pes[fai]
                                aligned_set[pos_slot] = True
                                pos_slot += 1
                            else:
                                align_ok = False
                                break
                    if align_ok:
                        for fsi in range(len(fb_specs)):
                            if not aligned_set[fsi]:
                                var fsnm_sh = String(
                                    dm.arenas.interner.resolve_ref(
                                        fb_specs[fsi].name_sym
                                    )
                                )
                                if case .some(mpos_sh) = fsnm_sh.find(
                                    "._mlir_origin"
                                ):
                                    if mpos_sh > 0:
                                        var base_sh = String(
                                            fsnm_sh[byte=:mpos_sh]
                                        )
                                        for bsi in range(len(fb_specs)):
                                            if (
                                                aligned_set[bsi]
                                                and dm.arenas.interner.resolve_ref(
                                                    fb_specs[bsi].name_sym
                                                )
                                                == base_sh
                                            ):
                                                aligned_pes[fsi] = aligned_pes[
                                                    bsi
                                                ]
                                                aligned_set[fsi] = True
                                                break
                        if not fb_has_ellipsis:
                            for fsi in range(len(fb_specs)):
                                if (
                                    not aligned_set[fsi]
                                    and fb_specs[fsi].has_default
                                    and fb_specs[fsi].default_expr.is_valid()
                                    and Int(fb_specs[fsi].default_expr.raw)
                                    < len(dm.arenas.param_exprs.nodes)
                                ):
                                    var dpe_f = fb_specs[fsi].default_expr
                                    var dpe_bad = False
                                    match (
                                        dm.arenas.param_exprs.nodes[
                                            Int(dpe_f.raw)
                                        ]
                                    ):
                                        case (
                                            .quote_node(_)
                                            | .value(.ellipsis_val())
                                            | .value(.error_pval(_))
                                        ):
                                            dpe_bad = True
                                        case _:
                                            pass
                                    if not dpe_bad:
                                        aligned_pes[fsi] = dpe_f
                        eff_fb_pes = aligned_pes^
            ev_tv = dm.arenas.types.intern(
                TypeKind.struct_type(
                    fb_sd,
                    dm.arenas.types.intern_param_slice(ImmSpan(eff_fb_pes)),
                )
            )


def _eval_sig_type_ast_expr(
    file_id: FileId,
    ast_idx: UInt32,
    type_expr: ExprId,
    scope: ScopeId,
    fn_decl: DeclId,
    enc_type: DeclId,
    enc_self_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> TypeId:
    """Evaluates an AST type expression during Phase 2b signature finalization
    using `eval_comptime_ast_expr` + structural handling for `ref[...] T`,
    `Some[Trait]`, `TraitA & TraitB`, `TypeList[...][idx]`, and `type_of(arg)`.
    """
    if (
        depth > 12
        or not type_expr.is_valid()
        or Int(ast_idx) >= len(dm.files.asts)
    ):
        return TypeId.INVALID
    var te_u = dm.files.asts[Int(ast_idx)].unwrap_parens(type_expr)
    if not te_u.is_valid():
        return TypeId.INVALID
    var te_k = dm.files.asts[Int(ast_idx)].get_expr(te_u).kind

    # 1. `-> ref[orig_e] inner_ty_e`
    var sp_h1 = False
    var sp_r1 = _eval_sig_type_ast_ref_and_sub(
        file_id,
        ast_idx,
        te_u,
        scope,
        fn_decl,
        enc_type,
        enc_self_tid,
        dm,
        diag,
        eval_ctx,
        cf_ctx,
        span,
        depth,
        sp_h1,
    )
    if sp_h1:
        return sp_r1
    var sp_h2 = False
    var sp_r2 = _eval_sig_type_ast_typeof_and_attr(
        file_id,
        ast_idx,
        te_u,
        scope,
        fn_decl,
        enc_type,
        enc_self_tid,
        dm,
        diag,
        eval_ctx,
        cf_ctx,
        span,
        depth,
        sp_h2,
    )
    if sp_h2:
        return sp_r2
    # 4. General evaluation via `eval_comptime_ast_expr`
    var eval_expr = te_u
    var is_unpack_star = False
    if case .unary_op(AstUnaryOp.unpack_star, inner_unp) = te_k:
        is_unpack_star = True
        eval_expr = inner_unp
    var prev_opq = cf_ctx.exec.next_opaque_fallback_id
    var ct_tok = eval_ctx.begin_speculative_diags()
    var er = eval_comptime_ast_expr(
        file_id,
        ast_idx,
        eval_expr,
        scope,
        dm,
        diag,
        eval_ctx,
        cf_ctx,
        require_comptime=False,
        is_unevaluated=True,
    )
    eval_ctx.discard_speculative_diags(ct_tok, diag)
    eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
    var ev_tv = TypeId.INVALID
    if er.kind != EvalOutcomeKind.error_poisoned:
        match er.value:
            case .type_val(tv) | .singleton_val(tv):
                ev_tv = tv
            case .param_list_val(_, _):
                if is_unpack_star:
                    var pl_pe = dm.arenas.param_exprs.intern(
                        ParamExprNode.value(er.value)
                    )
                    return dm.arenas.types.intern(
                        TypeKind.type_projection(
                            TypeId.INVALID, DeclId.INVALID, pl_pe
                        )
                    )
            case .symbolic_param_expr(spe):
                if is_unpack_star and spe.is_valid():
                    return dm.arenas.types.intern(
                        TypeKind.type_projection(
                            TypeId.INVALID, DeclId.INVALID, spe
                        )
                    )
                var spe_u = _unwrap_pe_sf(dm.arenas, spe)
                if spe_u.is_valid() and Int(spe_u.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(spe_u.raw)]:
                        case .value(.type_val(tv2)) | .value(
                            .singleton_val(tv2)
                        ) | .type_param(tv2, _):
                            ev_tv = tv2
                        case _:
                            pass
            case _:
                pass
    if (
        not ev_tv.is_valid()
        or _type_contains_error_sf(ev_tv, dm)
        or _type_contains_quote_or_non_struct_sf(ev_tv, dm)
    ) and not is_unpack_star:
        # Piecewise subscript fallback (e.g. `Array[Byte, _darwin_pthread_sizes().cond_t]`):
        # preserve concrete type args like `Byte` even when a sibling value arg
        # cannot be folded at Phase 2b.
        if case .subscript(fb_sb, fb_sargs) = te_k:
            _eval_sig_type_ast_sub_fallback(
                file_id,
                ast_idx,
                fb_sb,
                fb_sargs,
                scope,
                fn_decl,
                enc_type,
                enc_self_tid,
                dm,
                diag,
                eval_ctx,
                cf_ctx,
                span,
                depth,
                ev_tv,
            )
    if not ev_tv.is_valid() or _type_contains_error_sf(ev_tv, dm):
        return TypeId.INVALID
    if cf_ctx.exec.next_opaque_fallback_id != prev_opq:
        if _type_contains_quote_or_non_struct_sf(ev_tv, dm):
            return TypeId.INVALID
    var ntv = _normalize_enclosing_param_index_to_decl_sf(ev_tv, enc_type, dm)
    ntv = _resolve_sig_type_projections(
        ntv, dm, diag, eval_ctx, cf_ctx, span, 0
    )
    ntv = infer_struct_leading_origin_mut_pe_eval(ntv, dm)
    # `TypeList[...][idx]` in type position is a symbolic element type, never `TypeList`
    if _is_typelist_type_sf(dm, ntv):
        if case .subscript(tl_sb, _) = te_k:
            var tl_sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(tl_sb)
            if tl_sbu.is_valid():
                if case .call(_, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(tl_sbu).kind
                ):
                    return dm.arenas.types.type_type()
    return ntv


# ---------------------------------------------------------------------------
# `where` Clause & Builtin Comparison Evaluator
# ---------------------------------------------------------------------------


def _cmp_bop_dunder_name_sf(bop: AstBinaryOp) -> Optional[String]:
    match bop:
        case .cmp_eq:
            return String("__eq__")
        case .cmp_ne:
            return String("__ne__")
        case .cmp_lt:
            return String("__lt__")
        case .cmp_le:
            return String("__le__")
        case .cmp_gt:
            return String("__gt__")
        case .cmp_ge:
            return String("__ge__")
        case _:
            return None


def _is_int_or_bool_dtype_code_sf(dt: UInt16) -> Bool:
    return dt != 0 and not is_floating_dtype_code(dt)


def _is_std_inlineable_int_or_bool_kind_sf(sk: StdSymbolKind) -> Bool:
    return (
        StdSymbols.is_int_scalar_kind(sk)
        or sk == StdSymbolKind.bool_type
        or sk == StdSymbolKind.int_literal
    )


def _is_std_float_literal_tid_sf(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
) -> Bool:
    if not tid.is_valid():
        return False
    var ct = arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return False
    match arenas.types.get(ct).kind:
        case .pop_float_literal_type():
            return True
        case .struct_type(sd_r, _):
            var sd = _unwrap_import_fast_sf(
                arenas, import_resolved_target, sd_r
            )
            return arenas.std_symbols.is_kind(sd, StdSymbolKind.float_literal)
        case _:
            return False


def _type_id_is_inlineable_int_or_bool_sf(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
    depth: Int = 0,
) -> Bool:
    if depth > 6 or not tid.is_valid():
        return False
    var ct = arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return False
    match arenas.types.get(ct).kind:
        case (
            .mlir_int_type(_, _) | .mlir_index_type() | .pop_int_literal_type()
        ):
            return True
        case .simd_type(dt_e, _):
            if case .some(dt) = _unwrap_dtype_param_expr_fn(arenas, dt_e):
                return _is_int_or_bool_dtype_code_sf(dt)
            return False
        case .struct_type(sd_r, psp):
            var sd = _unwrap_import_fast_sf(
                arenas, import_resolved_target, sd_r
            )
            var sk = arenas.std_symbols.kind_of_decl(sd)
            if _is_std_inlineable_int_or_bool_kind_sf(sk):
                return True
            if (
                sk == StdSymbolKind.simd or sk == StdSymbolKind.scalar
            ) and not psp.is_empty():
                var pv = arenas.types.param_slice_view(psp)
                if case .some(dt) = _unwrap_dtype_param_expr_fn(arenas, pv[0]):
                    return _is_int_or_bool_dtype_code_sf(dt)
            return False
        case .ref_type(inner, _, _):
            return _type_id_is_inlineable_int_or_bool_sf(
                arenas, pg, import_resolved_target, inner, depth + 1
            )
        case _:
            return False


def _is_std_trp_decl_sf(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    td_raw: DeclId,
) -> Bool:
    var td = _unwrap_import_fast_sf(arenas, import_resolved_target, td_raw)
    return arenas.std_symbols.has_trait_bit(
        td, StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
    )


def _struct_conforms_to_std_trp_sf(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    sd: DeclId,
) -> Bool:
    """Checks whether `sd` transitively conforms to `std.TrivialRegisterPassable`
    (rejecting shadowed local `trait TrivialRegisterPassable`)."""
    if not arenas.decls.is_valid_id(sd) or not arenas.decls.has_signature(sd):
        return False
    var sig = arenas.decls.get_signature(sd).copy()
    if sig.type_convention == TypeConvention.register_passable_trivial:
        return True
    var work = List[TraitRefId]()
    var seen = Set[UInt32]()
    var cv = arenas.decls.conformance_specs_view(sig.conformances)
    for i in range(len(cv)):
        if not cv[i].is_negated and not cv[i].condition.is_valid():
            if cv[i].trait_ref.is_valid():
                work.append(cv[i].trait_ref)
    var steps = 0
    while len(work) > 0 and steps < 128:
        steps += 1
        var tri = work.pop()
        if (
            not tri.is_valid()
            or Int(tri.raw) >= Int(arenas.traits.count())
            or tri.raw in seen
        ):
            continue
        seen.add(tri.raw)
        var tnode_decl = arenas.traits.get(tri).decl
        if _is_std_trp_decl_sf(arenas, pg, import_resolved_target, tnode_decl):
            return True
        var anc = arenas.traits.snapshot_canonical_ancestors(tri)
        for ai in range(len(anc)):
            if anc[ai].is_valid() and anc[ai].raw not in seen:
                work.append(anc[ai])
        var td = _unwrap_import_fast_sf(
            arenas, import_resolved_target, tnode_decl
        )
        if arenas.decls.is_valid_id(td) and arenas.decls.has_signature(td):
            var tcv = arenas.decls.conformance_specs_view(
                arenas.decls.get_signature(td).conformances
            )
            for ti in range(len(tcv)):
                if not tcv[ti].is_negated and not tcv[ti].condition.is_valid():
                    if (
                        tcv[ti].trait_ref.is_valid()
                        and tcv[ti].trait_ref.raw not in seen
                    ):
                        work.append(tcv[ti].trait_ref)
    return False


def _struct_type_matches_self_params_sf(
    arenas: MojocArenas,
    import_resolved_target: Dict[DeclId, DeclId],
    sd: DeclId,
    other_tid: TypeId,
) -> Bool:
    """Verifies that `other_tid` is `Self` (exact same struct `sd` with own
    params in canonical order, e.g. `Self`, `PMode[Self.N]`, `PMode2[B=Self.B, A=Self.A]`).
    """
    var ct = arenas.types.resolve_canonical(other_tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return False
    if case .ref_type(inner, _, _) = arenas.types.get(ct).kind:
        ct = arenas.types.resolve_canonical(inner)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return False
    if case .struct_type(osd_r, opsp) = arenas.types.get(ct).kind:
        var osd = _unwrap_import_fast_sf(arenas, import_resolved_target, osd_r)
        if osd != sd:
            return False
        if not arenas.decls.has_signature(sd):
            return opsp.is_empty()
        var pdv = arenas.decls.decl_ids_view(
            arenas.decls.get_signature(sd).param_decls
        )
        if len(pdv) == 0:
            return opsp.is_empty()
        if opsp.is_empty():
            return True
        var opv = arenas.types.param_slice_view(opsp)
        if len(opv) != len(pdv):
            return False
        for i in range(len(pdv)):
            var pe = _unwrap_pe_sf(arenas, opv[i])
            if not pe.is_valid() or Int(pe.raw) >= len(
                arenas.param_exprs.nodes
            ):
                return False
            var ok_i = False
            match arenas.param_exprs.nodes[Int(pe.raw)]:
                case .param_decl_ref(pd_r, _):
                    ok_i = pd_r == pdv[i]
                case .param_index_ref(_, idx_r, _):
                    ok_i = Int(idx_r) == i
                case .value(.type_val(tv)) | .type_param(tv, _):
                    var tvc = arenas.types.resolve_canonical(tv)
                    if tvc.is_valid() and Int(tvc.raw) < Int(
                        arenas.types.count()
                    ):
                        match arenas.types.get(tvc).kind:
                            case .param_decl_type(pd_r):
                                ok_i = pd_r == pdv[i]
                            case .param_index_type(_, idx_r):
                                ok_i = Int(idx_r) == i
                            case _:
                                pass
                case _:
                    pass
            if not ok_i:
                return False
        return True
    return False


def _decl_fn_takes_self_self_sf(
    arenas: MojocArenas,
    import_resolved_target: Dict[DeclId, DeclId],
    sd: DeclId,
    fn_d: DeclId,
) -> Bool:
    if not arenas.decls.is_valid_id(fn_d) or not arenas.decls.has_signature(
        fn_d
    ):
        return False
    var ft = arenas.types.resolve_canonical(
        arenas.decls.get_signature(fn_d).type_id
    )
    if not ft.is_valid() or Int(ft.raw) >= Int(arenas.types.count()):
        return False
    if case .generator_type(_, bt, _) = arenas.types.get(ft).kind:
        ft = arenas.types.resolve_canonical(bt)
    if not ft.is_valid() or Int(ft.raw) >= Int(arenas.types.count()):
        return False
    if case .fn_type(_, args_sp, _, midx) = arenas.types.get(ft).kind:
        if (
            arenas.types.has_fn_metadata(midx)
            and arenas.types.fn_metadata(midx).is_static
        ):
            return False
        var av = arenas.types.fn_param_slice_view(args_sp)
        if len(av) != 2:
            return False
        if av[0].name_sym != StringInterner.SYM_SELF:
            return False
        return _struct_type_matches_self_params_sf(
            arenas, import_resolved_target, sd, av[1].type_id
        )
    return False


def _struct_tids_have_mismatched_params_sf(
    arenas: MojocArenas,
    import_resolved_target: Dict[DeclId, DeclId],
    sd: DeclId,
    l_tid: TypeId,
    r_tid: TypeId,
) -> Bool:
    """Returns True if `l_tid` and `r_tid` are different specializations of
    parameterized struct `sd` (e.g. `PMode[1]` vs `PMode[2]`, `PMode[N]` vs `PMode[1]`).
    """
    if not arenas.decls.has_signature(sd):
        return False
    var pdv = arenas.decls.decl_ids_view(
        arenas.decls.get_signature(sd).param_decls
    )
    if len(pdv) == 0:
        return False
    var lc = arenas.types.resolve_canonical(l_tid)
    var rc = arenas.types.resolve_canonical(r_tid)
    if (
        not lc.is_valid()
        or not rc.is_valid()
        or Int(lc.raw) >= Int(arenas.types.count())
        or Int(rc.raw) >= Int(arenas.types.count())
    ):
        return True
    if lc == rc:
        return False
    var l_psp: SliceSpan
    var r_psp: SliceSpan
    if case .struct_type(lsd, lp) = arenas.types.get(lc).kind:
        if _unwrap_import_fast_sf(arenas, import_resolved_target, lsd) != sd:
            return True
        l_psp = lp
    else:
        return True
    if case .struct_type(rsd, rp) = arenas.types.get(rc).kind:
        if _unwrap_import_fast_sf(arenas, import_resolved_target, rsd) != sd:
            return True
        r_psp = rp
    else:
        return True
    var lpv = arenas.types.param_slice_view(l_psp)
    var rpv = arenas.types.param_slice_view(r_psp)
    if len(lpv) != len(rpv) or len(lpv) == 0:
        return True
    for i in range(len(lpv)):
        var lu = _unwrap_pe_sf(arenas, lpv[i])
        var ru = _unwrap_pe_sf(arenas, rpv[i])
        if lu == ru:
            continue
        if case .some(lv) = arenas.param_exprs._as_int_val(lu):
            if case .some(rv) = arenas.param_exprs._as_int_val(ru):
                if lv[0] == rv[0]:
                    continue
        return True
    return False


def _lower_inline_builtin_cmp_expr_sf(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    files: SourceFileTable,
    import_resolved_target: Dict[DeclId, DeclId],
    ast_idx: UInt32,
    expr_id: ExprId,
    field_idx_map: Dict[UInt32, Tuple[UInt32, TypeId]],
    self_sym: UInt32,
    other_sym: UInt32,
    lhs_pe: ParamExprId,
    rhs_pe: ParamExprId,
    locals_map: Dict[UInt32, ParamExprId],
    int_tid: TypeId,
    bool_tid: TypeId,
    depth: Int = 0,
) -> ParamExprId:
    """Lowers an `@always_inline("builtin")` comparison body expression over
    verified `std` int/bool fields into a `ParamExprId` using positional
    `ParamExprNode.struct_extract`."""
    if depth > 24 or not expr_id.is_valid() or Int(ast_idx) >= len(files.asts):
        return ParamExprId.INVALID
    var eu = files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return ParamExprId.INVALID
    var ek = files.asts[Int(ast_idx)].get_expr(eu).kind
    match ek:
        case .int_lit(iv, _, _):
            return arenas.param_exprs.make_int(Int64(iv), int_tid)
        case .bool_lit(bv):
            return arenas.param_exprs.make_bool(bv)
        case .decl_ref(sym, _):
            if case .some(lpe) = locals_map.find(sym):
                return lpe
            return ParamExprId.INVALID
        case .attr_ref(be, fsym, _):
            var bu = files.asts[Int(ast_idx)].unwrap_parens(be)
            if not bu.is_valid():
                return ParamExprId.INVALID
            var bk = files.asts[Int(ast_idx)].get_expr(bu).kind
            var recv_pe = ParamExprId.INVALID
            if case .decl_ref(bsym, _) = bk:
                if bsym == self_sym:
                    recv_pe = lhs_pe
                elif bsym == other_sym:
                    recv_pe = rhs_pe
            if not recv_pe.is_valid():
                return ParamExprId.INVALID
            var finfo_opt = field_idx_map.find(fsym)
            if not finfo_opt:
                return ParamExprId.INVALID
            var fidx = finfo_opt.value()[0]
            var field_tid = finfo_opt.value()[1]
            if not _type_id_is_inlineable_int_or_bool_sf(
                arenas, pg, import_resolved_target, field_tid
            ):
                return ParamExprId.INVALID
            var r_uw = _unwrap_pe_sf(arenas, recv_pe)
            if r_uw.is_valid() and Int(r_uw.raw) < len(
                arenas.param_exprs.nodes
            ):
                if case .value(.struct_val(_, sv_sp)) = (
                    arenas.param_exprs.nodes[Int(r_uw.raw)]
                ):
                    var sv_v = arenas.param_exprs.args_view(sv_sp)
                    if Int(fidx) < len(sv_v):
                        return sv_v[Int(fidx)]
            return arenas.param_exprs.intern(
                ParamExprNode.struct_extract(recv_pe, fidx, int_tid)
            )
        case .unary_op(uop, arg_e):
            var sub = _lower_inline_builtin_cmp_expr_sf(
                arenas,
                pg,
                files,
                import_resolved_target,
                ast_idx,
                arg_e,
                field_idx_map,
                self_sym,
                other_sym,
                lhs_pe,
                rhs_pe,
                locals_map,
                int_tid,
                bool_tid,
                depth + 1,
            )
            if not sub.is_valid():
                return ParamExprId.INVALID
            return _lower_ast_unary_op_pe_syntactic(arenas, uop, sub, int_tid)
        case .binary_op(bop_in, l_e, r_e):
            var lp = _lower_inline_builtin_cmp_expr_sf(
                arenas,
                pg,
                files,
                import_resolved_target,
                ast_idx,
                l_e,
                field_idx_map,
                self_sym,
                other_sym,
                lhs_pe,
                rhs_pe,
                locals_map,
                int_tid,
                bool_tid,
                depth + 1,
            )
            var rp = _lower_inline_builtin_cmp_expr_sf(
                arenas,
                pg,
                files,
                import_resolved_target,
                ast_idx,
                r_e,
                field_idx_map,
                self_sym,
                other_sym,
                lhs_pe,
                rhs_pe,
                locals_map,
                int_tid,
                bool_tid,
                depth + 1,
            )
            if not lp.is_valid() or not rp.is_valid():
                return ParamExprId.INVALID
            return _lower_ast_binary_op_pe_syntactic(
                arenas, pg, import_resolved_target, bop_in, lp, rp, int_tid
            )
        case _:
            return ParamExprId.INVALID


@inline(.never)
def _try_inline_builtin_cmp_ast_body_sf(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    files: SourceFileTable,
    decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    builtin_inline_fns: Set[DeclId],
    import_resolved_target: Dict[DeclId, DeclId],
    sd: DeclId,
    bop: AstBinaryOp,
    lhs_pe: ParamExprId,
    rhs_pe: ParamExprId,
    int_tid: TypeId,
    bool_tid: TypeId,
) -> ParamExprId:
    """Inlines a verified `@always_inline("builtin")` `(self, other: Self)`
    comparison dunder on a `std.TrivialRegisterPassable` struct."""
    if not _struct_conforms_to_std_trp_sf(
        arenas, pg, import_resolved_target, sd
    ):
        return ParamExprId.INVALID
    var dname_opt = _cmp_bop_dunder_name_sf(bop)
    if not dname_opt:
        return ParamExprId.INVALID
    if not arenas.decls.has_signature(sd) or not arenas.decls.has_body(sd):
        return ParamExprId.INVALID
    var ms = arenas.decls.get_signature(sd).members_scope
    if not ms.is_valid():
        return ParamExprId.INVALID
    var field_idx_map = Dict[UInt32, Tuple[UInt32, TypeId]]()
    var ch_v = arenas.decls.decl_ids_view(arenas.decls.get_body(sd).child_decls)
    var f_pos = UInt32(0)
    for ci in range(len(ch_v)):
        var cd = ch_v[ci]
        if (
            arenas.decls.is_valid_id(cd)
            and arenas.decls.get_entry(cd).kind == DeclKind.field_decl
        ):
            var fsym = arenas.decls.get_entry(cd).name_sym
            var ftid = arenas.decls.get_signature(
                cd
            ).type_id if arenas.decls.has_signature(cd) else TypeId.INVALID
            if fsym != 0:
                field_idx_map[fsym] = (f_pos, ftid)
            f_pos += 1
    var dsym = arenas.interner.intern(dname_opt.value())
    var hits = arenas.scopes.lookup_local(ms, dsym)
    var target_fn = DeclId.INVALID
    for hi in range(len(hits)):
        var fd = _unwrap_import_fast_sf(
            arenas, import_resolved_target, hits[hi]
        )
        if fd in builtin_inline_fns and _decl_fn_takes_self_self_sf(
            arenas, import_resolved_target, sd, fd
        ):
            target_fn = fd
            break
    if not target_fn.is_valid():
        return ParamExprId.INVALID
    var fref_opt = decl_ast_ref.find(target_fn)
    if not fref_opt:
        return ParamExprId.INVALID
    var ffid = fref_opt.value()[0]
    var fsid = fref_opt.value()[1]
    if not files.has_file(ffid):
        return ParamExprId.INVALID
    var fai = files.entries[Int(ffid.raw)].ast_idx
    if fai == 0xFFFF_FFFF or Int(fai) >= len(files.asts):
        return ParamExprId.INVALID
    if case .def_decl(dd_i) = files.asts[Int(fai)].get_stmt(fsid).kind:
        var dd = files.asts[Int(fai)].get_def_decl(dd_i)
        var av = files.asts[Int(fai)].view_params(dd.sig.args)
        if len(av) != 2:
            return ParamExprId.INVALID
        var self_sym = av[0].name_sym
        var other_sym = av[1].name_sym
        var bv = files.asts[Int(fai)].view_stmt_ids(dd.body)
        var bstmts = List[StmtId](capacity=len(bv))
        for bi in range(len(bv)):
            bstmts.append(bv[bi])
        var locals_map = Dict[UInt32, ParamExprId]()
        for bi in range(len(bstmts)):
            var sk = files.asts[Int(fai)].get_stmt(bstmts[bi]).kind
            match sk:
                case .var_decl(_, target_e, _, init_e, _):
                    if not target_e.is_valid() or not init_e.is_valid():
                        return ParamExprId.INVALID
                    var tu = files.asts[Int(fai)].unwrap_parens(target_e)
                    if not tu.is_valid():
                        return ParamExprId.INVALID
                    if case .decl_ref(vsym, _) = (
                        files.asts[Int(fai)].get_expr(tu).kind
                    ):
                        var vpe = _lower_inline_builtin_cmp_expr_sf(
                            arenas,
                            pg,
                            files,
                            import_resolved_target,
                            fai,
                            init_e,
                            field_idx_map,
                            self_sym,
                            other_sym,
                            lhs_pe,
                            rhs_pe,
                            locals_map,
                            int_tid,
                            bool_tid,
                        )
                        if not vpe.is_valid():
                            return ParamExprId.INVALID
                        locals_map[vsym] = vpe
                    else:
                        return ParamExprId.INVALID
                case .return_stmt(ret_e):
                    if not ret_e.is_valid():
                        return ParamExprId.INVALID
                    return _lower_inline_builtin_cmp_expr_sf(
                        arenas,
                        pg,
                        files,
                        import_resolved_target,
                        fai,
                        ret_e,
                        field_idx_map,
                        self_sym,
                        other_sym,
                        lhs_pe,
                        rhs_pe,
                        locals_map,
                        int_tid,
                        bool_tid,
                    )
                case .pass_stmt():
                    pass
                case _:
                    return ParamExprId.INVALID
    return ParamExprId.INVALID


def _is_placeholder_type_sf(arenas: MojocArenas, tid: TypeId) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(arenas.types.count()):
        return True
    var ct = arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return True
    match arenas.types.get(ct).kind:
        case .type_type() | .non_struct_type() | .error_type(_):
            return True
        case _:
            return False


def _classify_tid_cmp_sf(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
    bop: AstBinaryOp,
    depth: Int = 0,
) -> Tuple[UInt8, Bool, Bool, DeclId, TypeId]:
    """Classifies an IR `TypeId` for `where` comparison soundness.
    Returns `(allow_kind, may_be_float, is_concrete_float, struct_decl, struct_tid)`.
    """
    var is_eq = bop == AstBinaryOp.cmp_eq or bop == AstBinaryOp.cmp_ne
    if (
        depth > 8
        or not tid.is_valid()
        or Int(tid.raw) >= Int(arenas.types.count())
    ):
        return (
            _CMP_REJECT_NON_BUILTIN,
            False,
            False,
            DeclId.INVALID,
            TypeId.INVALID,
        )
    var ct = arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return (
            _CMP_REJECT_NON_BUILTIN,
            False,
            False,
            DeclId.INVALID,
            TypeId.INVALID,
        )
    match arenas.types.get(ct).kind:
        case (
            .mlir_int_type(_, _)
            | .mlir_index_type()
            | .pop_int_literal_type()
            | .string_type()
        ):
            return (
                _CMP_ALLOW_BUILTIN,
                False,
                False,
                DeclId.INVALID,
                TypeId.INVALID,
            )
        case .pop_float_literal_type():
            return (
                _CMP_ALLOW_BUILTIN,
                True,
                False,
                DeclId.INVALID,
                TypeId.INVALID,
            )
        case .mlir_opaque_type(msym):
            if StringInterner.is_float_mlir_sym(msym):
                return (
                    _CMP_REJECT_NON_BUILTIN,
                    True,
                    True,
                    DeclId.INVALID,
                    ct,
                )
            return (
                _CMP_ALLOW_BUILTIN,
                False,
                False,
                DeclId.INVALID,
                TypeId.INVALID,
            )
        case (
            .dtype_type()
            | .type_type()
            | .meta_type(_)
            | .trait_type(_)
            | .trait_intersection(_)
            | .some_trait(_)
            | .param_list_type(_)
            | .none_type()
            | .never_type()
        ):
            return (
                _CMP_ALLOW_BUILTIN if is_eq else _CMP_REJECT_NON_BUILTIN,
                False,
                False,
                DeclId.INVALID,
                TypeId.INVALID,
            )
        case .simd_type(dt_e, _):
            if case .some(dt) = _unwrap_dtype_param_expr_fn(arenas, dt_e):
                if _is_int_or_bool_dtype_code_sf(dt):
                    return (
                        _CMP_ALLOW_BUILTIN,
                        False,
                        False,
                        DeclId.INVALID,
                        TypeId.INVALID,
                    )
                return (
                    _CMP_REJECT_NON_BUILTIN,
                    True,
                    True,
                    DeclId.INVALID,
                    ct,
                )
            return (
                _CMP_ALLOW_BUILTIN,
                True,
                False,
                DeclId.INVALID,
                TypeId.INVALID,
            )
        case .param_decl_type(pd):
            var pdu = _unwrap_import_fast_sf(arenas, import_resolved_target, pd)
            if arenas.decls.is_valid_id(pdu) and arenas.decls.has_signature(
                pdu
            ):
                var pt_s = arenas.types.resolve_canonical(
                    arenas.decls.get_signature(pdu).type_id
                )
                if pt_s.is_valid() and Int(pt_s.raw) < Int(
                    arenas.types.count()
                ):
                    match arenas.types.get(pt_s).kind:
                        case (
                            .trait_type(_)
                            | .trait_intersection(_)
                            | .some_trait(_)
                            | .type_type()
                            | .meta_type(_)
                        ):
                            return (
                                _CMP_REJECT_NON_BUILTIN,
                                False,
                                False,
                                DeclId.INVALID,
                                TypeId.INVALID,
                            )
                        case _:
                            pass
                if pt_s.is_valid() and pt_s != ct:
                    return _classify_tid_cmp_sf(
                        arenas, pg, import_resolved_target, pt_s, bop, depth + 1
                    )
            return (
                _CMP_ALLOW_BUILTIN if is_eq else _CMP_REJECT_NON_BUILTIN,
                False,
                False,
                DeclId.INVALID,
                TypeId.INVALID,
            )
        case .struct_type(sd_r, psp):
            var sd = _unwrap_import_fast_sf(
                arenas, import_resolved_target, sd_r
            )
            if not arenas.decls.is_valid_id(sd):
                return (
                    _CMP_REJECT_NON_BUILTIN,
                    False,
                    False,
                    DeclId.INVALID,
                    TypeId.INVALID,
                )
            if arenas.decls.get_entry(sd).kind == DeclKind.enum_decl:
                return (
                    _CMP_ALLOW_BUILTIN if is_eq else _CMP_REJECT_NON_BUILTIN,
                    False,
                    False,
                    DeclId.INVALID,
                    TypeId.INVALID,
                )
            var sk_c = arenas.std_symbols.kind_of_decl(sd)
            if sk_c != StdSymbolKind.none:
                if _is_std_inlineable_int_or_bool_kind_sf(sk_c):
                    return (
                        _CMP_ALLOW_BUILTIN,
                        False,
                        False,
                        DeclId.INVALID,
                        TypeId.INVALID,
                    )
                if sk_c == StdSymbolKind.float_literal:
                    return (
                        _CMP_ALLOW_BUILTIN,
                        True,
                        False,
                        DeclId.INVALID,
                        TypeId.INVALID,
                    )
                if StdSymbols.is_float_scalar_kind(sk_c):
                    return (
                        _CMP_REJECT_NON_BUILTIN,
                        True,
                        True,
                        DeclId.INVALID,
                        ct,
                    )
                if (
                    sk_c == StdSymbolKind.string_literal
                    or sk_c == StdSymbolKind.static_string
                ):
                    return (
                        _CMP_ALLOW_BUILTIN,
                        False,
                        False,
                        DeclId.INVALID,
                        TypeId.INVALID,
                    )
                if (
                    sk_c == StdSymbolKind.dtype
                    or sk_c == StdSymbolKind.address_space
                ):
                    return (
                        _CMP_ALLOW_BUILTIN if is_eq else _CMP_REJECT_NON_BUILTIN,
                        False,
                        False,
                        DeclId.INVALID,
                        TypeId.INVALID,
                    )
                if sk_c == StdSymbolKind.simd or sk_c == StdSymbolKind.scalar:
                    if not psp.is_empty():
                        var pv = arenas.types.param_slice_view(psp)
                        if case .some(dt) = _unwrap_dtype_param_expr_fn(
                            arenas, pv[0]
                        ):
                            if _is_int_or_bool_dtype_code_sf(dt):
                                return (
                                    _CMP_ALLOW_BUILTIN,
                                    False,
                                    False,
                                    DeclId.INVALID,
                                    TypeId.INVALID,
                                )
                            return (
                                _CMP_REJECT_NON_BUILTIN,
                                True,
                                True,
                                DeclId.INVALID,
                                ct,
                            )
                        return (
                            _CMP_ALLOW_BUILTIN,
                            True,
                            False,
                            DeclId.INVALID,
                            TypeId.INVALID,
                        )
                    return (
                        _CMP_REJECT_NON_BUILTIN,
                        True,
                        True,
                        DeclId.INVALID,
                        ct,
                    )
                if (
                    sk_c == StdSymbolKind.origin
                    or sk_c == StdSymbolKind.origin_set
                ):
                    return (
                        _CMP_REJECT_NON_BUILTIN,
                        False,
                        False,
                        DeclId.INVALID,
                        TypeId.INVALID,
                    )
                return (_CMP_TRY_TRP_INLINE, False, False, sd, ct)
            return (_CMP_TRY_TRP_INLINE, False, False, sd, ct)
        case .ref_type(inner, _, _):
            return _classify_tid_cmp_sf(
                arenas, pg, import_resolved_target, inner, bop, depth + 1
            )
        case _:
            return (
                _CMP_REJECT_NON_BUILTIN,
                False,
                False,
                DeclId.INVALID,
                TypeId.INVALID,
            )


@inline(.never)
def _classify_pe_cmp_apply_sf(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    fn_e: ParamExprId,
    rtid: TypeId,
    bop: AstBinaryOp,
    depth: Int,
    is_eq: Bool,
) -> Tuple[UInt8, Bool, Bool, DeclId, TypeId]:
    var fn_u = fn_e
    if fn_u.is_valid() and Int(fn_u.raw) < len(arenas.param_exprs.nodes):
        if case .bind_params(bp_fn, _, _) = arenas.param_exprs.nodes[
            Int(fn_u.raw)
        ]:
            fn_u = bp_fn
    if fn_u.is_valid() and Int(fn_u.raw) < len(arenas.param_exprs.nodes):
        match arenas.param_exprs.nodes[Int(fn_u.raw)]:
            case .param_decl_ref(fd_r, _):
                var fd = _unwrap_import_fast_sf(
                    arenas, import_resolved_target, fd_r
                )
                if arenas.decls.is_valid_id(fd) and is_std_package_decl_fn(
                    arenas, pg, fd
                ):
                    return _classify_tid_cmp_sf(
                        arenas,
                        pg,
                        import_resolved_target,
                        rtid,
                        bop,
                        depth + 1,
                    )
                if (
                    arenas.decls.is_valid_id(fd)
                    and arenas.decls.get_entry(fd).kind == DeclKind.alias_decl
                    and arenas.decls.has_signature(fd)
                ):
                    var fst = arenas.types.resolve_canonical(
                        arenas.decls.get_signature(fd).type_id
                    )
                    if fst.is_valid() and Int(fst.raw) < Int(
                        arenas.types.count()
                    ):
                        if case .generator_type(_, fbt, _) = arenas.types.get(
                            fst
                        ).kind:
                            fst = arenas.types.resolve_canonical(fbt)
                    if fst.is_valid() and Int(fst.raw) < Int(
                        arenas.types.count()
                    ):
                        match arenas.types.get(fst).kind:
                            case (
                                .type_type()
                                | .meta_type(_)
                                | .trait_type(_)
                                | .trait_intersection(_)
                                | .some_trait(_)
                            ):
                                if not _is_placeholder_type_sf(arenas, rtid):
                                    return _classify_tid_cmp_sf(
                                        arenas,
                                        pg,
                                        import_resolved_target,
                                        rtid,
                                        bop,
                                        depth + 1,
                                    )
                                return (
                                    _CMP_ALLOW_BUILTIN if is_eq else _CMP_REJECT_NON_BUILTIN,
                                    False,
                                    False,
                                    DeclId.INVALID,
                                    TypeId.INVALID,
                                )
                            case .struct_type(_, _) | .simd_type(_, _):
                                if not _is_placeholder_type_sf(arenas, rtid):
                                    return _classify_tid_cmp_sf(
                                        arenas,
                                        pg,
                                        import_resolved_target,
                                        rtid,
                                        bop,
                                        depth + 1,
                                    )
                            case _:
                                pass
            case .value(.type_val(tv_a)):
                return _classify_tid_cmp_sf(
                    arenas,
                    pg,
                    import_resolved_target,
                    tv_a,
                    bop,
                    depth + 1,
                )
            case _:
                pass
    return (
        _CMP_REJECT_NON_BUILTIN,
        False,
        False,
        DeclId.INVALID,
        TypeId.INVALID,
    )


def _classify_pe_cmp_arenas(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    prelude_scope: ScopeId,
    pe: ParamExprId,
    bop: AstBinaryOp,
    depth: Int = 0,
) -> Tuple[UInt8, Bool, Bool, DeclId, TypeId]:
    """Pure IR classification of a `ParamExprId` for `where` comparison rules.
    """
    var is_eq = bop == AstBinaryOp.cmp_eq or bop == AstBinaryOp.cmp_ne
    if (
        depth > 8
        or not pe.is_valid()
        or Int(pe.raw) >= len(arenas.param_exprs.nodes)
    ):
        return (
            _CMP_REJECT_NON_BUILTIN,
            False,
            False,
            DeclId.INVALID,
            TypeId.INVALID,
        )
    match arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.int_val(_, _)) | .value(.bigint_val(_, _, _)) | .value(
            .bool_val(_)
        ) | .value(.string_val(_)):
            return (
                _CMP_ALLOW_BUILTIN,
                False,
                False,
                DeclId.INVALID,
                TypeId.INVALID,
            )
        case .value(.float_val(_, ftid)):
            if _is_std_float_literal_tid_sf(
                arenas, pg, import_resolved_target, ftid
            ):
                return (
                    _CMP_ALLOW_BUILTIN,
                    True,
                    False,
                    DeclId.INVALID,
                    TypeId.INVALID,
                )
            return (_CMP_REJECT_NON_BUILTIN, True, True, DeclId.INVALID, ftid)
        case .value(.simd_val(_, stid)):
            return _classify_tid_cmp_sf(
                arenas, pg, import_resolved_target, stid, bop, depth + 1
            )
        case .value(.dtype_val(_)) | .value(.type_val(_)) | .value(
            .none_val()
        ) | .value(.enum_val(_, _, _)) | .type_param(_, _):
            return (
                _CMP_ALLOW_BUILTIN if is_eq else _CMP_REJECT_NON_BUILTIN,
                False,
                False,
                DeclId.INVALID,
                TypeId.INVALID,
            )
        case .value(.singleton_val(sv_tid)) | .value(.struct_val(sv_tid, _)):
            return _classify_tid_cmp_sf(
                arenas, pg, import_resolved_target, sv_tid, bop, depth + 1
            )
        case .upcast(inner, _) | .downcast(inner, _) | .value(
            .symbolic_param_expr(inner)
        ):
            return _classify_pe_cmp_arenas(
                arenas,
                pg,
                import_resolved_target,
                prelude_scope,
                inner,
                bop,
                depth + 1,
            )
        case .param_op(op_p, sp_p, op_rtid):
            if op_p == ParamOpCode.select:
                var sv = arenas.param_exprs.args_view(sp_p)
                if len(sv) == 3:
                    var ta = _classify_pe_cmp_arenas(
                        arenas,
                        pg,
                        import_resolved_target,
                        prelude_scope,
                        sv[1],
                        bop,
                        depth + 1,
                    )
                    var fa = _classify_pe_cmp_arenas(
                        arenas,
                        pg,
                        import_resolved_target,
                        prelude_scope,
                        sv[2],
                        bop,
                        depth + 1,
                    )
                    return ta if ta[0] >= fa[0] else fa
            var rc = _classify_tid_cmp_sf(
                arenas, pg, import_resolved_target, op_rtid, bop, depth + 1
            )
            if rc[0] == _CMP_REJECT_NON_BUILTIN:
                return rc
            return (
                _CMP_ALLOW_BUILTIN,
                rc[1] or arenas.param_exprs._may_be_float(pe),
                rc[2],
                DeclId.INVALID,
                rc[4],
            )
        case .param_list_size(_) | .param_identical(
            _
        ) | .type_conforms_to_trait(_, _):
            if arenas.param_exprs._may_be_float(pe):
                return (
                    _CMP_REJECT_NON_BUILTIN,
                    True,
                    True,
                    DeclId.INVALID,
                    TypeId.INVALID,
                )
            return (
                _CMP_ALLOW_BUILTIN,
                False,
                False,
                DeclId.INVALID,
                TypeId.INVALID,
            )
        case .param_decl_ref(pd, ptid):
            var pdu = _unwrap_import_fast_sf(arenas, import_resolved_target, pd)
            if arenas.decls.is_valid_id(pdu):
                var pk = arenas.decls.get_entry(pdu).kind
                if (
                    pk == DeclKind.struct_decl
                    or pk == DeclKind.trait_decl
                    or pk == DeclKind.enum_decl
                    or pk == DeclKind.union_decl
                ):
                    return (
                        _CMP_ALLOW_BUILTIN if is_eq else _CMP_REJECT_NON_BUILTIN,
                        False,
                        False,
                        DeclId.INVALID,
                        TypeId.INVALID,
                    )
                var eff_tid = ptid
                if _is_placeholder_type_sf(
                    arenas, eff_tid
                ) and arenas.decls.has_signature(pdu):
                    eff_tid = arenas.decls.get_signature(pdu).type_id
                if not prelude_scope.is_valid() and _is_placeholder_type_sf(
                    arenas, eff_tid
                ):
                    return (
                        _CMP_ALLOW_BUILTIN,
                        False,
                        False,
                        DeclId.INVALID,
                        TypeId.INVALID,
                    )
                if pk == DeclKind.alias_decl and _is_placeholder_type_sf(
                    arenas, eff_tid
                ):
                    return (
                        _CMP_ALLOW_BUILTIN,
                        False,
                        False,
                        DeclId.INVALID,
                        TypeId.INVALID,
                    )
                return _classify_tid_cmp_sf(
                    arenas, pg, import_resolved_target, eff_tid, bop, depth + 1
                )
            if not prelude_scope.is_valid() and _is_placeholder_type_sf(
                arenas, ptid
            ):
                return (
                    _CMP_ALLOW_BUILTIN,
                    False,
                    False,
                    DeclId.INVALID,
                    TypeId.INVALID,
                )
            return _classify_tid_cmp_sf(
                arenas, pg, import_resolved_target, ptid, bop, depth + 1
            )
        case .param_index_ref(_, _, ptid):
            if not prelude_scope.is_valid() and _is_placeholder_type_sf(
                arenas, ptid
            ):
                return (
                    _CMP_ALLOW_BUILTIN,
                    False,
                    False,
                    DeclId.INVALID,
                    TypeId.INVALID,
                )
            return _classify_tid_cmp_sf(
                arenas, pg, import_resolved_target, ptid, bop, depth + 1
            )
        case .struct_extract_named(_, _, ptid) | .struct_extract(
            _, _, ptid
        ) | .param_list_get(_, _, ptid):
            if _is_placeholder_type_sf(arenas, ptid):
                return (
                    _CMP_ALLOW_BUILTIN,
                    False,
                    False,
                    DeclId.INVALID,
                    TypeId.INVALID,
                )
            return _classify_tid_cmp_sf(
                arenas, pg, import_resolved_target, ptid, bop, depth + 1
            )
        case .apply(fn_e, _, rtid):
            return _classify_pe_cmp_apply_sf(
                arenas,
                pg,
                import_resolved_target,
                fn_e,
                rtid,
                bop,
                depth,
                is_eq,
            )
        case _:
            return (
                _CMP_REJECT_NON_BUILTIN,
                False,
                False,
                DeclId.INVALID,
                TypeId.INVALID,
            )


@inline(.never)
def _eval_binary_op_with_cls_sf(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    files: SourceFileTable,
    decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    builtin_inline_fns: Set[DeclId],
    import_resolved_target: Dict[DeclId, DeclId],
    bop: AstBinaryOp,
    lhs_pe: ParamExprId,
    rhs_pe: ParamExprId,
    lcls: Tuple[UInt8, Bool, Bool, DeclId, TypeId],
    rcls: Tuple[UInt8, Bool, Bool, DeclId, TypeId],
    int_tid: TypeId,
) -> ParamExprId:
    """Evaluates a binary operator in a `where`/signature expression given
    exact `(allow_kind, may_be_float, is_concrete_float, struct_decl, struct_tid)`
    classifications for both operands."""
    var bool_tid = arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var args: List[ParamExprId] = [lhs_pe, rhs_pe]
    var span = arenas.param_exprs.push_args(ImmSpan(args))
    if lcls[1]:
        arenas.param_exprs.mark_may_be_float(lhs_pe)
    if rcls[1]:
        arenas.param_exprs.mark_may_be_float(rhs_pe)
    var is_cmp = (
        bop == AstBinaryOp.cmp_eq
        or bop == AstBinaryOp.cmp_ne
        or bop == AstBinaryOp.cmp_lt
        or bop == AstBinaryOp.cmp_le
        or bop == AstBinaryOp.cmp_gt
        or bop == AstBinaryOp.cmp_ge
    )
    var is_arith = (
        bop == AstBinaryOp.add
        or bop == AstBinaryOp.sub
        or bop == AstBinaryOp.mul
        or bop == AstBinaryOp.true_div
        or bop == AstBinaryOp.floor_div
        or bop == AstBinaryOp.mod
    )
    if is_arith and ((lcls[1] and lcls[2]) or (rcls[1] and rcls[2])):
        var flt_rtid = lcls[4] if (
            lcls[1] and lcls[2] and lcls[4].is_valid()
        ) else (
            rcls[4] if (
                rcls[1] and rcls[2] and rcls[4].is_valid()
            ) else _make_canonical_f64_simd_tid_sf(arenas)
        )
        var poc_a: ParamOpCode
        match bop:
            case .add:
                poc_a = ParamOpCode.add
            case .sub:
                poc_a = ParamOpCode.sub
            case .mul:
                poc_a = ParamOpCode.mul
            case .true_div:
                poc_a = ParamOpCode.div
            case .floor_div:
                poc_a = ParamOpCode.floordiv
            case _:
                poc_a = ParamOpCode.mod
        if not (
            Bool(arenas.param_exprs._as_float_val(lhs_pe))
            and Bool(arenas.param_exprs._as_float_val(rhs_pe))
        ):
            var pe_f = arenas.param_exprs.intern(
                ParamExprNode.param_op(poc_a, span, flt_rtid)
            )
            arenas.param_exprs.mark_may_be_float(pe_f)
            return pe_f
        return arenas.param_exprs.fold_param_op(poc_a, span, flt_rtid)

    if is_cmp:
        if (
            (lcls[0] == _CMP_TRY_TRP_INLINE or rcls[0] == _CMP_TRY_TRP_INLINE)
            and not lcls[1]
            and not rcls[1]
        ):
            var allow_bi = (
                lcls[0] == _CMP_TRY_TRP_INLINE
                and rcls[0] == _CMP_TRY_TRP_INLINE
                and lcls[3].is_valid()
                and lcls[3] == rcls[3]
                and not _struct_tids_have_mismatched_params_sf(
                    arenas,
                    import_resolved_target,
                    lcls[3],
                    lcls[4],
                    rcls[4],
                )
            )
            if not allow_bi:
                var fn_e = lhs_pe if lcls[0] == _CMP_TRY_TRP_INLINE else rhs_pe
                return arenas.param_exprs.intern(
                    ParamExprNode.apply(fn_e, span, bool_tid)
                )
            var cmp_sd = lcls[3]
            if cmp_sd in decl_ast_ref:
                var inl = _try_inline_builtin_cmp_ast_body_sf(
                    arenas,
                    pg,
                    files,
                    decl_ast_ref,
                    builtin_inline_fns,
                    import_resolved_target,
                    cmp_sd,
                    bop,
                    lhs_pe,
                    rhs_pe,
                    int_tid,
                    bool_tid,
                )
                if inl.is_valid():
                    return inl
                return arenas.param_exprs.intern(
                    ParamExprNode.apply(lhs_pe, span, bool_tid)
                )
            elif bop != AstBinaryOp.cmp_eq and bop != AstBinaryOp.cmp_ne:
                return arenas.param_exprs.intern(
                    ParamExprNode.apply(lhs_pe, span, bool_tid)
                )
        elif lcls[0] != _CMP_ALLOW_BUILTIN or rcls[0] != _CMP_ALLOW_BUILTIN:
            var fn_e = lhs_pe if lcls[0] != _CMP_ALLOW_BUILTIN else rhs_pe
            return arenas.param_exprs.intern(
                ParamExprNode.apply(fn_e, span, bool_tid)
            )

    return _lower_ast_binary_op_pe_syntactic(
        arenas, pg, import_resolved_target, bop, lhs_pe, rhs_pe, int_tid
    )


def _ast_expr_refs_free_param_sf(
    ast: FileAstArena,
    dm: DeclMaterializer,
    expr_id: ExprId,
    free_syms: Set[UInt32],
    depth: Int = 0,
) -> Bool:
    if depth > 32 or not expr_id.is_valid() or len(free_syms) == 0:
        return False
    var eu = ast.unwrap_parens(expr_id)
    if not eu.is_valid():
        return False
    match ast.get_expr(eu).kind:
        case .decl_ref(sym, _):
            return sym in free_syms
        case .self_type_lit():
            return StringInterner.SYM_SELF_TYPE in free_syms
        case .attr_ref(be, _, _):
            return _ast_expr_refs_free_param_sf(
                ast, dm, be, free_syms, depth + 1
            )
        case .unary_op(_, arg_e):
            return _ast_expr_refs_free_param_sf(
                ast, dm, arg_e, free_syms, depth + 1
            )
        case .binary_op(_, l_e, r_e):
            return _ast_expr_refs_free_param_sf(
                ast, dm, l_e, free_syms, depth + 1
            ) or _ast_expr_refs_free_param_sf(
                ast, dm, r_e, free_syms, depth + 1
            )
        case .chained_cmp(ops_sp, _):
            var ov = ast.view_expr_ids(ops_sp)
            for i in range(len(ov)):
                if _ast_expr_refs_free_param_sf(
                    ast, dm, ov[i], free_syms, depth + 1
                ):
                    return True
            return False
        case .subscript(sb, sargs) | .call(sb, sargs):
            if _ast_expr_refs_free_param_sf(ast, dm, sb, free_syms, depth + 1):
                return True
            var av = ast.view_call_args(sargs)
            for i in range(len(av)):
                if _ast_expr_refs_free_param_sf(
                    ast, dm, av[i].value, free_syms, depth + 1
                ):
                    return True
            return False
        case .if_else(t_e, c_e, f_e):
            return (
                _ast_expr_refs_free_param_sf(ast, dm, t_e, free_syms, depth + 1)
                or _ast_expr_refs_free_param_sf(
                    ast, dm, c_e, free_syms, depth + 1
                )
                or _ast_expr_refs_free_param_sf(
                    ast, dm, f_e, free_syms, depth + 1
                )
            )
        case _:
            return False


def _eval_member_alias_type_ann_sf(
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> TypeId:
    """When `expr_id` references a typed `mojo_source` alias (`comptime V: T = 0.0`
    or `S[...].V`), untyped alias chain to a typed alias (`comptime U = Self.T`),
    or std `SIMD.MAX`/`MIN` member constant, recovers the exact declared value
    `TypeId` via `eval_comptime_ast_expr`."""
    if (
        depth > 10
        or not expr_id.is_valid()
        or Int(ast_idx) >= len(dm.files.asts)
    ):
        return TypeId.INVALID
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return TypeId.INVALID
    var target_alias = DeclId.INVALID
    var recv_tid = TypeId.INVALID
    var msym_hit = UInt32(0)
    var ek = dm.files.asts[Int(ast_idx)].get_expr(eu).kind
    match ek:
        case .decl_ref(sym, _):
            var hits = dm.arenas.scopes.lookup_lexical(scope, sym)
            if len(hits) > 0:
                target_alias = _unwrap_import_fast_sf(
                    dm.arenas, dm.import_resolved_target, hits[0]
                )
        case .attr_ref(be, msym, _):
            msym_hit = msym
            var ct_tok = eval_ctx.begin_speculative_diags()
            var br = eval_comptime_ast_expr(
                file_id,
                ast_idx,
                be,
                scope,
                dm,
                diag,
                eval_ctx,
                cf_ctx,
                require_comptime=True,
                is_unevaluated=False,
            )
            eval_ctx.discard_speculative_diags(ct_tok, diag)
            eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
            if br.kind != EvalOutcomeKind.error_poisoned:
                var btv = TypeId.INVALID
                match br.value:
                    case .type_val(tv) | .singleton_val(tv):
                        btv = tv
                    case _:
                        pass
                var btc = dm.arenas.types.resolve_canonical(btv)
                if btc.is_valid() and Int(btc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(btc).kind:
                        case .simd_type(_, _):
                            var mnm = dm.arenas.interner.resolve_ref(msym)
                            if (
                                mnm == "MAX"
                                or mnm == "MIN"
                                or mnm == "MAX_FINITE"
                                or mnm == "MIN_FINITE"
                                or mnm == "MAX_OR_INF"
                                or mnm == "MIN_OR_NEG_INF"
                            ):
                                return btc
                        case .struct_type(sd_r, _):
                            var sd = _unwrap_import_fast_sf(
                                dm.arenas, dm.import_resolved_target, sd_r
                            )
                            recv_tid = btc
                            if dm.arenas.decls.is_valid_id(sd):
                                var sk_m = dm.arenas.std_symbols.kind_of_decl(
                                    sd
                                )
                                if sk_m != StdSymbolKind.none:
                                    var mnm = dm.arenas.interner.resolve_ref(
                                        msym
                                    )
                                    if (
                                        sk_m == StdSymbolKind.simd
                                        or sk_m == StdSymbolKind.scalar
                                        or StdSymbols.is_float_scalar_kind(sk_m)
                                        or _is_std_inlineable_int_or_bool_kind_sf(
                                            sk_m
                                        )
                                    ) and (
                                        mnm == "MAX"
                                        or mnm == "MIN"
                                        or mnm == "MAX_FINITE"
                                        or mnm == "MIN_FINITE"
                                        or mnm == "MAX_OR_INF"
                                        or mnm == "MIN_OR_NEG_INF"
                                    ):
                                        return btc
                                if not dm.arenas.decls.has_body(sd):
                                    try:
                                        _ = dm.materialize_decl_body(
                                            diag, sd, span
                                        )
                                    except:
                                        pass
                                if dm.arenas.decls.has_signature(sd):
                                    var ms = dm.arenas.decls.get_signature(
                                        sd
                                    ).members_scope
                                    if ms.is_valid():
                                        var mhits = (
                                            dm.arenas.scopes.lookup_local(
                                                ms, msym
                                            )
                                        )
                                        if len(mhits) > 0:
                                            target_alias = (
                                                _unwrap_import_fast_sf(
                                                    dm.arenas,
                                                    dm.import_resolved_target,
                                                    mhits[0],
                                                )
                                            )
                        case _:
                            pass
        case _:
            return TypeId.INVALID

    _ = msym_hit
    if (
        not dm.arenas.decls.is_valid_id(target_alias)
        or dm.arenas.decls.get_entry(target_alias).kind != DeclKind.alias_decl
    ):
        return TypeId.INVALID
    var aref_opt = dm.decl_ast_ref.find(target_alias)
    if not aref_opt:
        return TypeId.INVALID
    var afid = aref_opt.value()[0]
    var asid = aref_opt.value()[1]
    if not dm.files.has_file(afid):
        return TypeId.INVALID
    var aai = dm.files.entries[Int(afid.raw)].ast_idx
    if aai == 0xFFFF_FFFF or Int(aai) >= len(dm.files.asts):
        return TypeId.INVALID
    if case .comptime_decl(cdi) = dm.files.asts[Int(aai)].get_stmt(asid).kind:
        var cd = dm.files.asts[Int(aai)].get_comptime_decl(cdi)
        if not cd.params.is_empty():
            return TypeId.INVALID
        var a_scope = dm.arenas.decls.get_entry(target_alias).scope
        var pushed_f = eval_ctx.push_frame(isolated=True)
        if recv_tid.is_valid():
            eval_ctx.bind_local(
                StringInterner.SYM_SELF_TYPE, PValue.type_val(recv_tid)
            )
            if case .struct_type(rsd_r, rpsp) = dm.arenas.types.get(
                recv_tid
            ).kind:
                var rpsp_c = rpsp
                var rsd = _unwrap_import_fast_sf(
                    dm.arenas, dm.import_resolved_target, rsd_r
                )
                if dm.arenas.decls.is_valid_id(
                    rsd
                ) and dm.arenas.decls.has_signature(rsd):
                    var rpd_v = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(rsd).param_decls
                    )
                    var rpd_snap = List[DeclId](capacity=len(rpd_v))
                    for bi in range(len(rpd_v)):
                        rpd_snap.append(rpd_v[bi])
                    var rpv_v = dm.arenas.types.param_slice_view(rpsp_c)
                    var rpv_snap = List[ParamExprId](capacity=len(rpv_v))
                    for bi in range(len(rpv_v)):
                        rpv_snap.append(rpv_v[bi])
                    var nbind = min(len(rpd_snap), len(rpv_snap))
                    for bi in range(nbind):
                        var bpe = _unwrap_pe_sf(dm.arenas, rpv_snap[bi])
                        var bval_opt: Optional[PValue] = None
                        if bpe.is_valid() and Int(bpe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(bpv) = dm.arenas.param_exprs.nodes[
                                Int(bpe.raw)
                            ]:
                                bval_opt = bpv
                            else:
                                var res_b = (
                                    resolve_mojo_source_alias_refs_in_pe(
                                        dm, diag, bpe
                                    )
                                )
                                var evb_tok = eval_ctx.begin_speculative_diags()
                                var evb = eval_param_expr_with_inliner(
                                    res_b,
                                    eval_ctx,
                                    dm.arenas.types,
                                    dm.arenas.param_exprs,
                                    dm.arenas.origins,
                                    dm.arenas.traits,
                                    cf_ctx.memo.inliner,
                                    diag,
                                    span,
                                    emit_div_zero_error=False,
                                )
                                eval_ctx.discard_speculative_diags(
                                    evb_tok, diag
                                )
                                eval_ctx.end_speculative_diags(
                                    evb_tok, diag, commit=False
                                )
                                if evb.kind != EvalOutcomeKind.error_poisoned:
                                    bval_opt = evb.value
                        if case .some(bpv_f) = bval_opt:
                            eval_ctx.bind_decl(rpd_snap[bi], bpv_f)
                            var psym_b = dm.arenas.decls.get_entry(
                                rpd_snap[bi]
                            ).name_sym
                            if psym_b != 0:
                                eval_ctx.bind_local(psym_b, bpv_f)
        var out_tid = TypeId.INVALID
        if cd.type_ann.is_valid():
            var tt_tok = eval_ctx.begin_speculative_diags()
            var tr = eval_comptime_ast_expr(
                afid,
                aai,
                cd.type_ann,
                a_scope,
                dm,
                diag,
                eval_ctx,
                cf_ctx,
                require_comptime=True,
                is_unevaluated=False,
            )
            eval_ctx.discard_speculative_diags(tt_tok, diag)
            eval_ctx.end_speculative_diags(tt_tok, diag, commit=False)
            if tr.kind != EvalOutcomeKind.error_poisoned:
                match tr.value:
                    case .type_val(tv) | .singleton_val(tv):
                        if tv.is_valid() and not dm.arenas.types.is_error_type(
                            tv
                        ):
                            out_tid = _resolve_sig_type_projections(
                                tv, dm, diag, eval_ctx, cf_ctx, span, 0
                            )
                    case _:
                        pass
        elif cd.init_expr.is_valid():
            out_tid = _eval_member_alias_type_ann_sf(
                afid,
                aai,
                cd.init_expr,
                a_scope,
                dm,
                diag,
                eval_ctx,
                cf_ctx,
                span,
                depth + 1,
            )
        eval_ctx.pop_frame(pushed_f)
        return out_tid
    return TypeId.INVALID


def _infer_symbolic_member_alias_struct_tid_sf(
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[Tuple[DeclId, TypeId]]:
    """For symbolic struct member value aliases like `PMode[N].A` (`comptime A = Self(0)`)
    vs `PMode[N].OTHER_SPEC` (`comptime OTHER_SPEC = PMode[2](0)`), infers the
    exact result struct `(sd, struct_tid)` without concrete evaluation."""
    if not expr_id.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return None
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return None
    if case .attr_ref(be, msym, _) = (
        dm.files.asts[Int(ast_idx)].get_expr(eu).kind
    ):
        var be_c = be
        var msym_c = msym
        var _sp_b = diag.begin_spec_scope()
        var btid = TypeId.INVALID
        try:
            var bt_r = dm._resolve_expr_for_cycles_and_type(
                diag, file_id, ast_idx, be_c, scope, span
            )
            if not bt_r[1] and bt_r[0]:
                btid = bt_r[0].value()
        except:
            pass
        diag.end_spec_scope_rollback(_sp_b)
        var btc = dm.arenas.types.resolve_canonical(btid)
        if not btc.is_valid() or Int(btc.raw) >= Int(dm.arenas.types.count()):
            return None
        if case .struct_type(sd_r, _) = dm.arenas.types.get(btc).kind:
            var sd = _unwrap_import_fast_sf(
                dm.arenas, dm.import_resolved_target, sd_r
            )
            if not dm.arenas.decls.is_valid_id(sd):
                return None
            if not dm.arenas.decls.has_body(sd):
                try:
                    _ = dm.materialize_decl_body(diag, sd, span)
                except:
                    pass
            if not dm.arenas.decls.has_signature(sd):
                return None
            var ms = dm.arenas.decls.get_signature(sd).members_scope
            if not ms.is_valid():
                return None
            var hits = dm.arenas.scopes.lookup_local(ms, msym_c)
            if len(hits) == 0:
                return None
            var md = _unwrap_import_fast_sf(
                dm.arenas, dm.import_resolved_target, hits[0]
            )
            if (
                not dm.arenas.decls.is_valid_id(md)
                or dm.arenas.decls.get_entry(md).kind != DeclKind.alias_decl
            ):
                return None
            var cur_md = md
            var cur_recv = btc
            for _ in range(8):
                var aref_opt = dm.decl_ast_ref.find(cur_md)
                if not aref_opt:
                    break
                var afid = aref_opt.value()[0]
                var asid = aref_opt.value()[1]
                if not dm.files.has_file(afid):
                    break
                var aai = dm.files.entries[Int(afid.raw)].ast_idx
                if aai == 0xFFFF_FFFF or Int(aai) >= len(dm.files.asts):
                    break
                if case .comptime_decl(cdi) = (
                    dm.files.asts[Int(aai)].get_stmt(asid).kind
                ):
                    var cd = dm.files.asts[Int(aai)].get_comptime_decl(cdi)
                    if not cd.params.is_empty() or not cd.init_expr.is_valid():
                        break
                    var iu = dm.files.asts[Int(aai)].unwrap_parens(cd.init_expr)
                    if not iu.is_valid():
                        break
                    match dm.files.asts[Int(aai)].get_expr(iu).kind:
                        case .call(callee_e, _):
                            var cu = dm.files.asts[Int(aai)].unwrap_parens(
                                callee_e
                            )
                            if cu.is_valid():
                                var ck = (
                                    dm.files.asts[Int(aai)].get_expr(cu).kind
                                )
                                if case .self_type_lit() = ck:
                                    return (sd, cur_recv)
                                if case .decl_ref(csym, _) = ck:
                                    if csym == StringInterner.SYM_SELF_TYPE:
                                        return (sd, cur_recv)
                                var _sp_c = diag.begin_spec_scope()
                                var ctid = TypeId.INVALID
                                try:
                                    var ct_r = (
                                        dm._resolve_expr_for_cycles_and_type(
                                            diag,
                                            afid,
                                            aai,
                                            cu,
                                            dm.arenas.decls.get_entry(
                                                cur_md
                                            ).scope,
                                            span,
                                        )
                                    )
                                    if not ct_r[1] and ct_r[0]:
                                        ctid = ct_r[0].value()
                                except:
                                    pass
                                diag.end_spec_scope_rollback(_sp_c)
                                var ctc = dm.arenas.types.resolve_canonical(
                                    ctid
                                )
                                if ctc.is_valid() and Int(ctc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .struct_type(
                                        csd_r, _
                                    ) = dm.arenas.types.get(ctc).kind:
                                        var csd = _unwrap_import_fast_sf(
                                            dm.arenas,
                                            dm.import_resolved_target,
                                            csd_r,
                                        )
                                        if (
                                            csd == sd
                                            and _struct_type_matches_self_params_sf(
                                                dm.arenas,
                                                dm.import_resolved_target,
                                                sd,
                                                ctc,
                                            )
                                        ):
                                            return (sd, cur_recv)
                                        return (csd, ctc)
                            break
                        case .attr_ref(abe, amsym, _):
                            var abu = dm.files.asts[Int(aai)].unwrap_parens(abe)
                            var is_self_b = False
                            if abu.is_valid():
                                var abk = (
                                    dm.files.asts[Int(aai)].get_expr(abu).kind
                                )
                                if case .self_type_lit() = abk:
                                    is_self_b = True
                                elif case .decl_ref(absym, _) = abk:
                                    if absym == StringInterner.SYM_SELF_TYPE:
                                        is_self_b = True
                            if is_self_b:
                                var ah = dm.arenas.scopes.lookup_local(
                                    ms, amsym
                                )
                                if len(ah) > 0:
                                    var nxt = _unwrap_import_fast_sf(
                                        dm.arenas,
                                        dm.import_resolved_target,
                                        ah[0],
                                    )
                                    if (
                                        dm.arenas.decls.is_valid_id(nxt)
                                        and nxt != cur_md
                                    ):
                                        cur_md = nxt
                                        continue
                            break
                        case _:
                            break
    return None


@inline(.never)
def _classify_where_operand_sf(
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    pe: ParamExprId,
    scope: ScopeId,
    free_syms: Set[UInt32],
    bop: AstBinaryOp,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Tuple[UInt8, Bool, Bool, DeclId, TypeId]:
    """Classifies one operand of a `where` binary comparison/arithmetic op
    using `eval_comptime_ast_expr` (for closed expressions & typed alias chains)
    plus IR `TypeId` classification."""
    var ir_cls = _classify_pe_cmp_arenas(
        dm.arenas,
        dm.pg,
        dm.import_resolved_target,
        dm._prelude_scope,
        pe,
        bop,
    )
    if not expr_id.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return ir_cls
    # Preserve already-rejected opaque unary `-` on non-std user structs
    # (e.g. `(-InvMode.A) == (-InvMode.A)` must stay `where-inconclusive`).
    var eu_chk = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if eu_chk.is_valid():
        if case .unary_op(AstUnaryOp.neg, _) = (
            dm.files.asts[Int(ast_idx)].get_expr(eu_chk).kind
        ):
            var pe_u = _unwrap_pe_sf(dm.arenas, pe)
            if pe_u.is_valid() and Int(pe_u.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .apply(_, _, _) = dm.arenas.param_exprs.nodes[
                    Int(pe_u.raw)
                ]:
                    return (
                        _CMP_REJECT_NON_BUILTIN,
                        ir_cls[1],
                        ir_cls[2],
                        DeclId.INVALID,
                        TypeId.INVALID,
                    )
    var is_free = _ast_expr_refs_free_param_sf(
        dm.files.asts[Int(ast_idx)], dm, expr_id, free_syms
    )
    if not is_free:
        # 1. Check declared `cd.type_ann` on alias/member alias first (catches
        #    `comptime V: SIMD[Self.dt, 1] = 0.0`, `comptime F64: Float64 = 0.0`,
        #    `comptime V: Outer[DType.float64].I.FT = 0.0`, `mymod.S[1].FT`).
        var ann_tid = _eval_member_alias_type_ann_sf(
            file_id, ast_idx, expr_id, scope, dm, diag, eval_ctx, cf_ctx, span
        )
        if ann_tid.is_valid() and not _is_placeholder_type_sf(
            dm.arenas, ann_tid
        ):
            var ann_cls = _classify_tid_cmp_sf(
                dm.arenas, dm.pg, dm.import_resolved_target, ann_tid, bop
            )
            if ann_cls[0] != _CMP_ALLOW_BUILTIN or ann_cls[1]:
                return ann_cls
            return ann_cls

        # 2. Evaluate closed expression with the real comptime AST evaluator
        var ct_tok = eval_ctx.begin_speculative_diags()
        var ev = eval_comptime_ast_expr(
            file_id,
            ast_idx,
            expr_id,
            scope,
            dm,
            diag,
            eval_ctx,
            cf_ctx,
            require_comptime=True,
        )
        eval_ctx.discard_speculative_diags(ct_tok, diag)
        eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
        if ev.kind != EvalOutcomeKind.error_poisoned:
            var ev_pe = dm.arenas.param_exprs.intern(
                ParamExprNode.value(ev.value)
            )
            var ev_cls = _classify_pe_cmp_arenas(
                dm.arenas,
                dm.pg,
                dm.import_resolved_target,
                dm._prelude_scope,
                ev_pe,
                bop,
            )
            return ev_cls
    else:
        # Symbolic operand: refine member alias struct specialization (`PMode[N].A`
        # vs `PMode[N].OTHER_SPEC` / `S[dt].V`)!
        if case .some(sinfo) = _infer_symbolic_member_alias_struct_tid_sf(
            file_id, ast_idx, expr_id, scope, dm, diag, span
        ):
            return _classify_tid_cmp_sf(
                dm.arenas, dm.pg, dm.import_resolved_target, sinfo[1], bop
            )
        var sym_ann_tid = _eval_member_alias_type_ann_sf(
            file_id, ast_idx, expr_id, scope, dm, diag, eval_ctx, cf_ctx, span
        )
        if sym_ann_tid.is_valid() and not _is_placeholder_type_sf(
            dm.arenas, sym_ann_tid
        ):
            return _classify_tid_cmp_sf(
                dm.arenas, dm.pg, dm.import_resolved_target, sym_ann_tid, bop
            )
    return ir_cls


@inline(.never)
def _convert_where_alias_eval_to_pe(
    ev_w: EvalResult,
    target_decl: DeclId,
    init_expr: ExprId,
    type_ann: ExprId,
    afid: FileId,
    aai: UInt32,
    te_scope: ScopeId,
    span: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> Optional[ParamExprId]:
    if ev_w.kind != EvalOutcomeKind.error_poisoned:
        match ev_w.value:
            case .int_val(iv, it):
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.int_val(iv, it))
                )
            case .bool_val(bv):
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.bool_val(bv))
                )
            case .string_val(sv):
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.string_val(sv))
                )
            case .dtype_val(dv):
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.dtype_val(dv))
                )
            case .float_val(fv, ft):
                var eff_ft = ft
                if type_ann.is_valid():
                    var ann_t = _eval_sig_type_ast_expr(
                        afid,
                        aai,
                        type_ann,
                        te_scope,
                        DeclId.INVALID,
                        DeclId.INVALID,
                        TypeId.INVALID,
                        dm,
                        diag,
                        eval_ctx,
                        cf_ctx,
                        span,
                    )
                    if (
                        ann_t.is_valid()
                        and _classify_float_or_simd_type_fn(
                            dm.arenas,
                            dm.pg,
                            dm.import_resolved_target,
                            ann_t,
                        )[1]
                    ):
                        eff_ft = ann_t
                elif dm.arenas.decls.has_signature(target_decl):
                    var s_tid = dm.arenas.decls.get_signature(
                        target_decl
                    ).type_id
                    if (
                        s_tid.is_valid()
                        and _classify_float_or_simd_type_fn(
                            dm.arenas,
                            dm.pg,
                            dm.import_resolved_target,
                            s_tid,
                        )[1]
                    ):
                        eff_ft = s_tid
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.float_val(fv, eff_ft))
                )
            case .simd_val(sv, st):
                if st.is_valid() and not dm.arenas.types.is_error_type(st):
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.simd_val(sv, st))
                    )
                return None
            case .struct_val(sv_t, sv_sp):
                var eff_sv_t = dm.arenas.types.resolve_canonical(sv_t)
                if (
                    eff_sv_t.is_valid()
                    and not dm.arenas.types.is_error_type(eff_sv_t)
                    and eff_sv_t != dm.arenas.types.non_struct_type()
                    and not is_symbolic_type_for_bound(dm, eff_sv_t)
                ):
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.struct_val(eff_sv_t, sv_sp))
                    )
                return None
            case .type_val(tv) | .singleton_val(tv):
                var r_tv = _resolve_sig_type_projections(
                    tv, dm, diag, eval_ctx, cf_ctx, span, 0
                )
                var r_tc = dm.arenas.types.resolve_canonical(r_tv)
                if r_tc.is_valid() and Int(r_tc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(r_tc).kind:
                        case (
                            .trait_type(_)
                            | .trait_intersection(_)
                            | .some_trait(_)
                            | .type_type()
                            | .error_type(_)
                        ):
                            pass
                        case _:
                            return dm.arenas.param_exprs.make_type(r_tc)
            case _:
                pass
    # Fallback for type-valued aliases (`comptime Elem: AnyType = Int`)
    var init_tid = _eval_sig_type_ast_expr(
        afid,
        aai,
        init_expr,
        te_scope,
        DeclId.INVALID,
        DeclId.INVALID,
        TypeId.INVALID,
        dm,
        diag,
        eval_ctx,
        cf_ctx,
        span,
    )
    if init_tid.is_valid() and not dm.arenas.types.is_error_type(init_tid):
        var rc = dm.arenas.types.resolve_canonical(init_tid)
        if rc.is_valid() and Int(rc.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(rc).kind:
                case (
                    .trait_type(_)
                    | .trait_intersection(_)
                    | .some_trait(_)
                    | .type_type()
                    | .error_type(_)
                ):
                    return None
                case _:
                    return dm.arenas.param_exprs.make_type(rc)
    return None


def _try_resolve_comptime_alias_pe_for_where_sf(
    ast_idx: UInt32,
    side_expr: ExprId,
    enc_type: DeclId,
    fn_scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[ParamExprId]:
    """Resolves non-parametric `Self.<alias>` or `<alias>` leaves in a `where`
    clause to their concrete value/type `ParamExprId`, preserving symbolic
    non-literal member aliases on parametric structs/traits."""
    if not side_expr.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return None
    var su = dm.files.asts[Int(ast_idx)].unwrap_parens(side_expr)
    if not su.is_valid():
        return None
    var target_decl = DeclId.INVALID
    var sk = dm.files.asts[Int(ast_idx)].get_expr(su).kind
    match sk:
        case .attr_ref(be, msym, _):
            var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(be)
            var is_self_t = False
            var base_struct_d = DeclId.INVALID
            if bu.is_valid():
                var bk = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
                if case .self_type_lit() = bk:
                    is_self_t = True
                elif case .decl_ref(bsym, _) = bk:
                    if bsym == StringInterner.SYM_SELF_TYPE:
                        is_self_t = True
                    elif fn_scope.is_valid():
                        var bhits = dm.arenas.scopes.lookup_lexical(
                            fn_scope, bsym
                        )
                        if len(bhits) > 0:
                            var bd = _unwrap_import_decl(
                                dm, diag, bhits[0], span
                            )
                            if (
                                dm.arenas.decls.is_valid_id(bd)
                                and dm.arenas.decls.get_entry(bd).kind
                                == DeclKind.struct_decl
                                and dm.arenas.decls.get_entry(bd).source_kind
                                == DeclOriginSource.mojo_source
                                and not dm.is_std_package_decl(bd)
                            ):
                                if not dm.arenas.decls.has_signature(bd):
                                    try:
                                        _ = dm.resolve_decl_signature(
                                            diag, bd, span
                                        )
                                    except:
                                        pass
                                if not dm.arenas.decls.has_body(bd):
                                    try:
                                        _ = dm.materialize_decl_body(
                                            diag, bd, span
                                        )
                                    except:
                                        pass
                                if (
                                    dm.arenas.decls.has_signature(bd)
                                    and dm.arenas.decls.get_signature(
                                        bd
                                    ).param_decls.is_empty()
                                    and dm.arenas.decls.get_param_specs(
                                        bd
                                    ).is_empty()
                                ):
                                    base_struct_d = bd
            if (
                is_self_t
                and dm.arenas.decls.is_valid_id(enc_type)
                and dm.arenas.decls.has_signature(enc_type)
            ):
                var ms = dm.arenas.decls.get_signature(enc_type).members_scope
                if ms.is_valid():
                    var hits = dm.arenas.scopes.lookup_local(ms, msym)
                    if len(hits) > 0:
                        target_decl = _unwrap_import_decl(
                            dm, diag, hits[0], span
                        )
            elif dm.arenas.decls.is_valid_id(base_struct_d):
                var bms = dm.arenas.decls.get_signature(
                    base_struct_d
                ).members_scope
                if bms.is_valid():
                    var bhits2 = dm.arenas.scopes.lookup_local(bms, msym)
                    if len(bhits2) > 0:
                        target_decl = _unwrap_import_decl(
                            dm, diag, bhits2[0], span
                        )
        case .decl_ref(msym, _):
            if fn_scope.is_valid():
                var hits = dm.arenas.scopes.lookup_lexical(fn_scope, msym)
                if len(hits) > 0:
                    target_decl = _unwrap_import_decl(dm, diag, hits[0], span)
        case _:
            pass
    if not dm.arenas.decls.is_valid_id(target_decl):
        return None
    var te = dm.arenas.decls.get_entry(target_decl).copy()
    if (
        te.kind != DeclKind.alias_decl
        or te.source_kind != DeclOriginSource.mojo_source
    ):
        return None
    var aref_opt = dm.decl_ast_ref.find(target_decl)
    if not aref_opt:
        return None
    var afid = aref_opt.value()[0]
    var asid = aref_opt.value()[1]
    if not dm.files.has_file(afid):
        return None
    var aai = dm.files.entries[Int(afid.raw)].ast_idx
    if aai == 0xFFFF_FFFF or Int(aai) >= len(dm.files.asts):
        return None
    if case .comptime_decl(cd_i) = dm.files.asts[Int(aai)].get_stmt(asid).kind:
        var cd = dm.files.asts[Int(aai)].get_comptime_decl(cd_i)
        if not cd.params.is_empty() or not cd.init_expr.is_valid():
            return None
        # Never bake a call-site-independent non-literal value for a member alias
        # owned by a parametric struct/trait (e.g. `TileTensor.flat_rank`).
        if dm.arenas.decls.is_valid_id(te.parent_decl):
            var par_e = dm.arenas.decls.get_entry(te.parent_decl).copy()
            var par_is_param_owner = par_e.kind == DeclKind.trait_decl
            if not par_is_param_owner and par_e.kind == DeclKind.struct_decl:
                if (
                    dm.arenas.decls.has_signature(te.parent_decl)
                    and not dm.arenas.decls.get_signature(
                        te.parent_decl
                    ).param_decls.is_empty()
                ) or not dm.arenas.decls.get_param_specs(
                    te.parent_decl
                ).is_empty():
                    par_is_param_owner = True
            if par_is_param_owner:
                var iu_chk = dm.files.asts[Int(aai)].unwrap_parens(cd.init_expr)
                var is_lit_const = False
                if iu_chk.is_valid():
                    match dm.files.asts[Int(aai)].get_expr(iu_chk).kind:
                        case (
                            .int_lit(_, _, _)
                            | .bool_lit(_)
                            | .float_lit(_)
                            | .string_lit(_, _)
                        ):
                            is_lit_const = True
                        case _:
                            pass
                if not is_lit_const:
                    return None
        var pushed_self_w = False
        var sv_self_f = 0
        if dm.arenas.decls.is_valid_id(te.parent_decl):
            var par_sd_w = _unwrap_import_fast_sf(
                dm.arenas, dm.import_resolved_target, te.parent_decl
            )
            if (
                dm.arenas.decls.is_valid_id(par_sd_w)
                and dm.arenas.decls.get_entry(par_sd_w).kind
                == DeclKind.struct_decl
                and (
                    not dm.arenas.decls.has_signature(par_sd_w)
                    or dm.arenas.decls.get_signature(
                        par_sd_w
                    ).param_decls.is_empty()
                )
            ):
                var self_st_w = dm.arenas.types.intern(
                    TypeKind.struct_type(par_sd_w, SliceSpan.EMPTY)
                )
                sv_self_f = eval_ctx.push_frame(isolated=True)
                eval_ctx.bind_local(
                    StringInterner.SYM_SELF_TYPE, PValue.type_val(self_st_w)
                )
                pushed_self_w = True
        var ct_tok_w = eval_ctx.begin_speculative_diags()
        var ev_w = eval_comptime_ast_expr(
            afid,
            aai,
            cd.init_expr,
            te.scope,
            dm,
            diag,
            eval_ctx,
            cf_ctx,
            require_comptime=True,
        )
        eval_ctx.discard_speculative_diags(ct_tok_w, diag)
        eval_ctx.end_speculative_diags(ct_tok_w, diag, commit=False)
        if pushed_self_w:
            eval_ctx.pop_frame(sv_self_f)
        return _convert_where_alias_eval_to_pe(
            ev_w,
            target_decl,
            cd.init_expr,
            cd.type_ann,
            afid,
            aai,
            te.scope,
            span,
            dm,
            diag,
            eval_ctx,
            cf_ctx,
        )
    return None


def _is_supported_where_bop_sf(bop: AstBinaryOp) -> Bool:
    match bop:
        case (
            .add
            | .sub
            | .mul
            | .floor_div
            | .mod
            | .true_div
            | .pow
            | .bit_and
            | .bit_or
            | .bit_xor
            | .lshift
            | .rshift
            | .cmp_eq
            | .cmp_ne
            | .cmp_lt
            | .cmp_le
            | .cmp_gt
            | .cmp_ge
            | .bool_and
            | .bool_or
        ):
            return True
        case _:
            return False


def _rewrite_active_param_decls_to_index_sf(
    tid: TypeId, mut dm: DeclMaterializer
) -> TypeId:
    """Rewrites `param_decl_ref` references to active `dm.param_scope_stack`
    parameters inside `tid` into indexed `param_index_ref(depth, idx, ptid)`
    nodes so `IndexParameterReplacer` substitutes them at instantiation sites.
    """
    if not tid.is_valid() or len(dm.param_scope_stack) == 0:
        return tid
    var decl_map = Dict[DeclId, ParamExprId]()
    var n_scopes = len(dm.param_scope_stack)
    for d in range(n_scopes):
        var sc_idx = n_scopes - 1 - d
        var n_p = len(dm.param_scope_stack[sc_idx].param_decls)
        for pi in range(n_p):
            var pd = dm.param_scope_stack[sc_idx].param_decls[pi]
            if not dm.arenas.decls.is_valid_id(pd) or pd in decl_map:
                continue
            var ptid = dm.arenas.types.type_type()
            if dm.arenas.decls.has_signature(pd):
                var st = dm.arenas.decls.get_signature(pd).type_id
                if st.is_valid():
                    ptid = st
            decl_map[pd] = dm.arenas.param_exprs.intern(
                ParamExprNode.param_index_ref(UInt16(d), UInt16(pi), ptid)
            )
    if len(decl_map) == 0:
        return tid
    var hook = DeclMapSubstHook(decl_map, fold_ops=False, unwrap_upcast=False)
    var rewritten = run_ir_transform_type(
        tid,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        hook,
    )
    return rewritten if rewritten.is_valid() else tid


def _ensure_trp_cmp_struct_materialized_sf(
    sd: DeclId,
    bop: AstBinaryOp,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
):
    """Ensures a `mojo_source` TRP struct (e.g. an imported `Mode` struct) has
    its signature, body, field signatures, and comparison dunder signature
    materialized before `_try_inline_builtin_cmp_ast_body_sf` inspects it."""
    if not dm.arenas.decls.is_valid_id(sd) or sd not in dm.decl_ast_ref:
        return
    var _sp_m = diag.begin_spec_scope()
    if not dm.arenas.decls.has_signature(sd) and not dm.active_decls.contains(
        sd
    ):
        try:
            _ = dm.resolve_decl_signature(diag, sd, span)
        except:
            pass
    if not dm.arenas.decls.has_body(sd) and not dm.active_decls.contains(sd):
        try:
            _ = dm.materialize_decl_body(diag, sd, span)
        except:
            pass
    if dm.arenas.decls.has_body(sd):
        var ch_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(sd).child_decls
        )
        var ch_snap = List[DeclId](capacity=len(ch_v))
        for ci in range(len(ch_v)):
            ch_snap.append(ch_v[ci])
        var dname_opt = _cmp_bop_dunder_name_sf(bop)
        var dsym = dm.arenas.interner.intern(
            dname_opt.value()
        ) if dname_opt else UInt32(0)
        for ci in range(len(ch_snap)):
            var cd = ch_snap[ci]
            if not dm.arenas.decls.is_valid_id(cd):
                continue
            var ce = dm.arenas.decls.get_entry(cd).copy()
            if (
                (
                    ce.kind == DeclKind.field_decl
                    or (ce.kind == DeclKind.fn_decl and ce.name_sym == dsym)
                )
                and not dm.arenas.decls.has_signature(cd)
                and not dm.active_decls.contains(cd)
            ):
                try:
                    _ = dm.resolve_decl_signature(diag, cd, span)
                except:
                    pass
    diag.end_spec_scope_rollback(_sp_m)


@inline(.never)
@inline(.never)
def _relower_where_bin_or_chain_sf(
    au: ExprId,
    file_id: FileId,
    ast_idx: UInt32,
    fn_scope: ScopeId,
    enc_type: DeclId,
    free_syms: Set[UInt32],
    int_tid: TypeId,
    bool_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int,
    mut handled: Bool,
) -> Tuple[ParamExprId, Bool]:
    handled = True
    var ak = dm.files.asts[Int(ast_idx)].get_expr(au).kind
    match ak:
        case .binary_op(bop_w, l_w, r_w):
            var bop_c = bop_w
            var l_c = l_w
            var r_c = r_w
            if _is_supported_where_bop_sf(bop_c):
                var lr = _relower_where_ast_expr_sf(
                    l_c,
                    file_id,
                    ast_idx,
                    enc_type,
                    fn_scope,
                    free_syms,
                    dm,
                    diag,
                    eval_ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                var rr = _relower_where_ast_expr_sf(
                    r_c,
                    file_id,
                    ast_idx,
                    enc_type,
                    fn_scope,
                    free_syms,
                    dm,
                    diag,
                    eval_ctx,
                    cf_ctx,
                    span,
                    depth + 1,
                )
                if not lr[0].is_valid() or not rr[0].is_valid():
                    return (ParamExprId.INVALID, False)
                if not dm._prelude_checked:
                    _ = dm.lookup_prelude_symbol(diag, StringInterner.SYM_SELF)
                var lcls = _classify_where_operand_sf(
                    file_id,
                    ast_idx,
                    l_c,
                    lr[0],
                    fn_scope,
                    free_syms,
                    bop_c,
                    dm,
                    diag,
                    eval_ctx,
                    cf_ctx,
                    span,
                )
                var rcls = _classify_where_operand_sf(
                    file_id,
                    ast_idx,
                    r_c,
                    rr[0],
                    fn_scope,
                    free_syms,
                    bop_c,
                    dm,
                    diag,
                    eval_ctx,
                    cf_ctx,
                    span,
                )
                if lcls[0] == _CMP_TRY_TRP_INLINE and lcls[3].is_valid():
                    _ensure_trp_cmp_struct_materialized_sf(
                        lcls[3], bop_c, dm, diag, span
                    )
                if (
                    rcls[0] == _CMP_TRY_TRP_INLINE
                    and rcls[3].is_valid()
                    and rcls[3] != lcls[3]
                ):
                    _ensure_trp_cmp_struct_materialized_sf(
                        rcls[3], bop_c, dm, diag, span
                    )
                var b_pe = _eval_binary_op_with_cls_sf(
                    dm.arenas,
                    dm.pg,
                    dm.files,
                    dm.decl_ast_ref,
                    dm.builtin_inline_fns,
                    dm.import_resolved_target,
                    bop_c,
                    lr[0],
                    rr[0],
                    lcls,
                    rcls,
                    int_tid,
                )
                if not b_pe.is_valid():
                    return (ParamExprId.INVALID, False)
                return (b_pe, True)
        case .chained_cmp(op_sp_w, cop_sp_w):
            var op_sp_c = op_sp_w
            var cop_sp_c = cop_sp_w
            var op_v = dm.files.asts[Int(ast_idx)].view_expr_ids(op_sp_c)
            var cop_v = dm.files.asts[Int(ast_idx)].view_cmp_ops(cop_sp_c)
            var ops_snap = List[ExprId](capacity=len(op_v))
            for oi in range(len(op_v)):
                ops_snap.append(op_v[oi])
            var cops_snap = List[AstBinaryOp](capacity=len(cop_v))
            for ci in range(len(cop_v)):
                cops_snap.append(cop_v[ci].op)
            if len(ops_snap) >= 2 and len(cops_snap) == len(ops_snap) - 1:
                var pe_ops = List[ParamExprId](capacity=len(ops_snap))
                for oi in range(len(ops_snap)):
                    var or_i = _relower_where_ast_expr_sf(
                        ops_snap[oi],
                        file_id,
                        ast_idx,
                        enc_type,
                        fn_scope,
                        free_syms,
                        dm,
                        diag,
                        eval_ctx,
                        cf_ctx,
                        span,
                        depth + 1,
                    )
                    if not or_i[0].is_valid():
                        return (ParamExprId.INVALID, False)
                    pe_ops.append(or_i[0])
                if not dm._prelude_checked:
                    _ = dm.lookup_prelude_symbol(diag, StringInterner.SYM_SELF)
                var acc_pe = ParamExprId.INVALID
                for ci in range(len(cops_snap)):
                    var cop = cops_snap[ci]
                    var lcls = _classify_where_operand_sf(
                        file_id,
                        ast_idx,
                        ops_snap[ci],
                        pe_ops[ci],
                        fn_scope,
                        free_syms,
                        cop,
                        dm,
                        diag,
                        eval_ctx,
                        cf_ctx,
                        span,
                    )
                    var rcls = _classify_where_operand_sf(
                        file_id,
                        ast_idx,
                        ops_snap[ci + 1],
                        pe_ops[ci + 1],
                        fn_scope,
                        free_syms,
                        cop,
                        dm,
                        diag,
                        eval_ctx,
                        cf_ctx,
                        span,
                    )
                    if lcls[0] == _CMP_TRY_TRP_INLINE and lcls[3].is_valid():
                        _ensure_trp_cmp_struct_materialized_sf(
                            lcls[3], cop, dm, diag, span
                        )
                    if (
                        rcls[0] == _CMP_TRY_TRP_INLINE
                        and rcls[3].is_valid()
                        and rcls[3] != lcls[3]
                    ):
                        _ensure_trp_cmp_struct_materialized_sf(
                            rcls[3], cop, dm, diag, span
                        )
                    var cmp_pe = _eval_binary_op_with_cls_sf(
                        dm.arenas,
                        dm.pg,
                        dm.files,
                        dm.decl_ast_ref,
                        dm.builtin_inline_fns,
                        dm.import_resolved_target,
                        cop,
                        pe_ops[ci],
                        pe_ops[ci + 1],
                        lcls,
                        rcls,
                        int_tid,
                    )
                    if not cmp_pe.is_valid():
                        return (ParamExprId.INVALID, False)
                    if not acc_pe.is_valid():
                        acc_pe = cmp_pe
                    else:
                        var conj: List[ParamExprId] = [acc_pe, cmp_pe]
                        var conj_sp = dm.arenas.param_exprs.push_args(
                            ImmSpan(conj)
                        )
                        acc_pe = dm.arenas.param_exprs.fold_param_op(
                            ParamOpCode.logical_and, conj_sp, bool_tid
                        )
                return (acc_pe, True)
        case _:
            pass
    handled = False
    return (ParamExprId.INVALID, False)


def _relower_where_ast_expr_sf(
    ast_e: ExprId,
    file_id: FileId,
    ast_idx: UInt32,
    enc_type: DeclId,
    fn_scope: ScopeId,
    free_syms: Set[UInt32],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
    depth: Int = 0,
) -> Tuple[ParamExprId, Bool]:
    """Re-lowers a `where` clause AST expression in Phase 2b using the single
    real `eval/` comptime evaluator, handling alias leaves, N-operand chained
    comparisons, float/SIMD NaN soundness, and `TrivialRegisterPassable`
    `@always_inline("builtin")` struct comparison inlining."""
    if depth > 32 or not ast_e.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return (ParamExprId.INVALID, False)
    var au = dm.files.asts[Int(ast_idx)].unwrap_parens(ast_e)
    if not au.is_valid():
        return (ParamExprId.INVALID, False)
    var ak = dm.files.asts[Int(ast_idx)].get_expr(au).kind
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))

    match ak:
        case .attr_ref(_, _, _) | .decl_ref(_, _):
            if case .some(rep) = _try_resolve_comptime_alias_pe_for_where_sf(
                ast_idx,
                au,
                enc_type,
                fn_scope,
                dm,
                diag,
                eval_ctx,
                cf_ctx,
                span,
            ):
                return (rep, True)
        case .unary_op(uop_w, uarg_w):
            var uop_c = uop_w
            var uarg_c = uarg_w
            var sub_r = _relower_where_ast_expr_sf(
                uarg_c,
                file_id,
                ast_idx,
                enc_type,
                fn_scope,
                free_syms,
                dm,
                diag,
                eval_ctx,
                cf_ctx,
                span,
                depth + 1,
            )
            if not sub_r[0].is_valid():
                return (ParamExprId.INVALID, False)
            if uop_c == AstUnaryOp.neg:
                var ucls = _classify_where_operand_sf(
                    file_id,
                    ast_idx,
                    uarg_c,
                    sub_r[0],
                    fn_scope,
                    free_syms,
                    AstBinaryOp.cmp_eq,
                    dm,
                    diag,
                    eval_ctx,
                    cf_ctx,
                    span,
                )
                if ucls[0] == _CMP_TRY_TRP_INLINE or (
                    ucls[0] == _CMP_REJECT_NON_BUILTIN and not ucls[1]
                ):
                    # Non-builtin user struct unary `-` (e.g. `-FMode.A`) stays opaque!
                    var uargs: List[ParamExprId] = [sub_r[0]]
                    var uspan = dm.arenas.param_exprs.push_args(ImmSpan(uargs))
                    var rtid_u = ucls[4] if ucls[4].is_valid() else int_tid
                    return (
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.apply(sub_r[0], uspan, rtid_u)
                        ),
                        True,
                    )
                if ucls[1]:
                    dm.arenas.param_exprs.mark_may_be_float(sub_r[0])
                var u_neg_tid = ucls[4] if (
                    ucls[1] and ucls[2] and ucls[4].is_valid()
                ) else (
                    _make_canonical_f64_simd_tid_sf(dm.arenas) if (
                        ucls[1] and ucls[2]
                    ) else int_tid
                )
                var uargs: List[ParamExprId] = [sub_r[0]]
                var uspan = dm.arenas.param_exprs.push_args(ImmSpan(uargs))
                var res_neg = dm.arenas.param_exprs.fold_param_op(
                    ParamOpCode.neg, uspan, u_neg_tid
                )
                if ucls[1]:
                    dm.arenas.param_exprs.mark_may_be_float(res_neg)
                return (res_neg, True)
            return (
                _lower_ast_unary_op_pe_syntactic(
                    dm.arenas, uop_c, sub_r[0], int_tid
                ),
                sub_r[1],
            )
        case .binary_op(_, _, _) | .chained_cmp(_, _):
            var bh = False
            var br = _relower_where_bin_or_chain_sf(
                au,
                file_id,
                ast_idx,
                fn_scope,
                enc_type,
                free_syms,
                int_tid,
                bool_tid,
                dm,
                diag,
                eval_ctx,
                cf_ctx,
                span,
                depth,
                bh,
            )
            if bh:
                return br
        case .call(callee_w, args_w):
            var callee_c = callee_w
            var args_c = args_w
            var ctid = _eval_sig_type_ast_expr(
                file_id,
                ast_idx,
                callee_c,
                fn_scope,
                DeclId.INVALID,
                enc_type,
                TypeId.INVALID,
                dm,
                diag,
                eval_ctx,
                cf_ctx,
                span,
            )
            if ctid.is_valid():
                var ctid_idx = _rewrite_active_param_decls_to_index_sf(ctid, dm)
                var ccls = _classify_tid_cmp_sf(
                    dm.arenas,
                    dm.pg,
                    dm.import_resolved_target,
                    ctid_idx,
                    AstBinaryOp.cmp_eq,
                )
                var is_single_int_lit = False
                var cv_w = dm.files.asts[Int(ast_idx)].view_call_args(args_c)
                if len(cv_w) == 1:
                    var cu0 = dm.files.asts[Int(ast_idx)].unwrap_parens(
                        cv_w[0].value
                    )
                    if cu0.is_valid():
                        if case .int_lit(_, _, _) = (
                            dm.files.asts[Int(ast_idx)].get_expr(cu0).kind
                        ):
                            is_single_int_lit = True
                if ccls[1] and ccls[2] and not is_single_int_lit:
                    var f64_tid = ccls[4] if ccls[
                        4
                    ].is_valid() else _make_canonical_f64_simd_tid_sf(dm.arenas)
                    var fn_pe = dm.arenas.param_exprs.make_type(f64_tid)
                    var empty_args = List[ParamExprId]()
                    var c_span = dm.arenas.param_exprs.push_args(
                        ImmSpan(empty_args)
                    )
                    var res_call = dm.arenas.param_exprs.intern(
                        ParamExprNode.apply(fn_pe, c_span, f64_tid)
                    )
                    dm.arenas.param_exprs.mark_may_be_float(res_call)
                    return (res_call, True)
                if not _is_placeholder_type_sf(dm.arenas, ctid_idx):
                    var low_c_tok = eval_ctx.begin_speculative_diags()
                    var lres_c: Tuple[ParamExprId, Optional[DiagId]]
                    try:
                        lres_c = dm._lower_ast_to_param_expr(
                            diag, file_id, ast_idx, au, fn_scope, span
                        )
                    except:
                        lres_c = (ParamExprId.INVALID, None)
                    eval_ctx.discard_speculative_diags(low_c_tok, diag)
                    eval_ctx.end_speculative_diags(
                        low_c_tok, diag, commit=False
                    )
                    if not lres_c[1] and lres_c[0].is_valid():
                        var lpe_c = lres_c[0]
                        if Int(lpe_c.raw) < len(dm.arenas.param_exprs.nodes):
                            if case .apply(fn_p, args_p, old_rtid) = (
                                dm.arenas.param_exprs.nodes[Int(lpe_c.raw)]
                            ):
                                if (
                                    _is_placeholder_type_sf(dm.arenas, old_rtid)
                                    or old_rtid == int_tid
                                ):
                                    var fn_pc = fn_p
                                    var args_pc = args_p
                                    var typed_call = (
                                        dm.arenas.param_exprs.intern(
                                            ParamExprNode.apply(
                                                fn_pc, args_pc, ctid_idx
                                            )
                                        )
                                    )
                                    return (typed_call, True)
                        return (lpe_c, False)
        case _:
            pass

    var low_tok = eval_ctx.begin_speculative_diags()
    var lres: Tuple[ParamExprId, Optional[DiagId]]
    try:
        lres = dm._lower_ast_to_param_expr(
            diag, file_id, ast_idx, au, fn_scope, span
        )
    except:
        lres = (ParamExprId.INVALID, None)
    eval_ctx.discard_speculative_diags(low_tok, diag)
    eval_ctx.end_speculative_diags(low_tok, diag, commit=False)
    if lres[1] or not lres[0].is_valid():
        return (ParamExprId.INVALID, False)
    return (lres[0], False)


# ---------------------------------------------------------------------------
# Concrete `LayeredComptimeEvaluator(ComptimeEvalBridge)` (L3 implementation)
# ---------------------------------------------------------------------------


struct LayeredComptimeEvaluator(ComptimeEvalBridge, Movable):
    """Concrete L3 (`eval/`) implementation of `loader/bridge_types.ComptimeEvalBridge`.

    Wires `eval/` stage-1 folding, float/SIMD/TRP comparison rules, and
    signature normalization back into `loader/` via trait inversion with zero
    circular imports.
    """

    var defines: DefinesTable
    var target_triple: String
    var ffi_policy: ComptimeFFIPolicy

    def __init__(
        out self,
        var defines: DefinesTable = DefinesTable(),
        target_triple: String = String(""),
        ffi_policy: ComptimeFFIPolicy = ComptimeFFIPolicy.cli_opt_in_typed,
    ):
        self.defines = defines^
        self.target_triple = target_triple
        self.ffi_policy = ffi_policy

    def eval_sig_unary_op(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        uop: AstUnaryOp,
        operand_pe: ParamExprId,
        int_tid: TypeId,
    ) -> Optional[ParamExprId]:
        _ = files
        _ = decl_ast_ref
        _ = builtin_inline_fns
        _ = diag
        if uop == AstUnaryOp.neg:
            var ucls = _classify_pe_cmp_arenas(
                arenas,
                pg,
                import_resolved_target,
                prelude_scope,
                operand_pe,
                AstBinaryOp.cmp_eq,
            )
            if ucls[0] == _CMP_TRY_TRP_INLINE or (
                ucls[0] == _CMP_REJECT_NON_BUILTIN and not ucls[1]
            ):
                var uargs: List[ParamExprId] = [operand_pe]
                var uspan = arenas.param_exprs.push_args(ImmSpan(uargs))
                var rtid_u = ucls[4] if ucls[4].is_valid() else int_tid
                return arenas.param_exprs.intern(
                    ParamExprNode.apply(operand_pe, uspan, rtid_u)
                )
            if ucls[1]:
                arenas.param_exprs.mark_may_be_float(operand_pe)
            var neg_tid = ucls[4] if (
                ucls[1] and ucls[2] and ucls[4].is_valid()
            ) else (
                _make_canonical_f64_simd_tid_sf(arenas) if (
                    ucls[1] and ucls[2]
                ) else int_tid
            )
            var uargs: List[ParamExprId] = [operand_pe]
            var uspan = arenas.param_exprs.push_args(ImmSpan(uargs))
            var res = arenas.param_exprs.fold_param_op(
                ParamOpCode.neg, uspan, neg_tid
            )
            if ucls[1]:
                arenas.param_exprs.mark_may_be_float(res)
            return res
        return _lower_ast_unary_op_pe_syntactic(
            arenas, uop, operand_pe, int_tid
        )

    def eval_sig_binary_op(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        bop: AstBinaryOp,
        lhs_pe: ParamExprId,
        rhs_pe: ParamExprId,
        int_tid: TypeId,
    ) -> Optional[ParamExprId]:
        _ = diag
        var lcls = _classify_pe_cmp_arenas(
            arenas, pg, import_resolved_target, prelude_scope, lhs_pe, bop
        )
        var rcls = _classify_pe_cmp_arenas(
            arenas, pg, import_resolved_target, prelude_scope, rhs_pe, bop
        )
        var out = _eval_binary_op_with_cls_sf(
            arenas,
            pg,
            files,
            decl_ast_ref,
            builtin_inline_fns,
            import_resolved_target,
            bop,
            lhs_pe,
            rhs_pe,
            lcls,
            rcls,
            int_tid,
        )
        if out.is_valid():
            return out
        return None

    def eval_sig_chained_cmp(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        cops: ImmSpan[AstBinaryOp, _],
        pe_ops: ImmSpan[ParamExprId, _],
        int_tid: TypeId,
    ) -> Optional[ParamExprId]:
        if len(cops) == 0 or len(pe_ops) != len(cops) + 1:
            return None
        var bool_tid = arenas.types.intern(TypeKind.mlir_int_type(1, False))
        var acc = ParamExprId.INVALID
        for ci in range(len(cops)):
            var cmp_opt = self.eval_sig_binary_op(
                arenas,
                pg,
                files,
                decl_ast_ref,
                builtin_inline_fns,
                import_resolved_target,
                prelude_scope,
                diag,
                cops[ci],
                pe_ops[ci],
                pe_ops[ci + 1],
                int_tid,
            )
            if not cmp_opt or not cmp_opt.value().is_valid():
                return None
            if not acc.is_valid():
                acc = cmp_opt.value()
            else:
                var conj: List[ParamExprId] = [acc, cmp_opt.value()]
                var conj_sp = arenas.param_exprs.push_args(ImmSpan(conj))
                acc = arenas.param_exprs.fold_param_op(
                    ParamOpCode.logical_and, conj_sp, bool_tid
                )
        if acc.is_valid():
            return acc
        return None

    def eval_sig_expr(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        span: FileSpan,
    ) -> Optional[ParamExprId]:
        _ = pg
        _ = decl_ast_ref
        _ = builtin_inline_fns
        _ = prelude_scope
        _ = file_id
        _ = diag
        _ = span
        if not expr_id.is_valid() or Int(ast_idx) >= len(files.asts):
            return None
        var eu = files.asts[Int(ast_idx)].unwrap_parens(expr_id)
        if not eu.is_valid():
            return None
        var int_tid = arenas.types.intern(TypeKind.mlir_index_type())
        match files.asts[Int(ast_idx)].get_expr(eu).kind:
            case .int_lit(iv, _, _):
                return arenas.param_exprs.make_int(Int64(iv), int_tid)
            case .bool_lit(bv):
                return arenas.param_exprs.make_bool(bv)
            case .decl_ref(sym, _):
                var hits = arenas.scopes.lookup_lexical(scope, sym)
                if len(hits) > 0:
                    var td = _unwrap_import_fast_sf(
                        arenas, import_resolved_target, hits[0]
                    )
                    if (
                        arenas.decls.is_valid_id(td)
                        and arenas.decls.get_entry(td).kind
                        == DeclKind.alias_decl
                    ):
                        return self.eval_alias_rhs(
                            arenas,
                            pg,
                            files,
                            decl_ast_ref,
                            builtin_inline_fns,
                            import_resolved_target,
                            prelude_scope,
                            diag,
                            td,
                            span,
                        )
            case _:
                pass
        return None

    def eval_alias_rhs(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        alias_decl: DeclId,
        span: FileSpan,
    ) -> Optional[ParamExprId]:
        _ = pg
        _ = builtin_inline_fns
        _ = prelude_scope
        _ = diag
        _ = span
        var ad = _unwrap_import_fast_sf(
            arenas, import_resolved_target, alias_decl
        )
        if not arenas.decls.is_valid_id(ad):
            return None
        if arenas.decls.has_body(ad):
            if case .some(cv) = arenas.decls.get_body(ad).comptime_value:
                return arenas.param_exprs.intern(ParamExprNode.value(cv))
        if arenas.decls.has_signature(ad):
            var st = arenas.decls.get_signature(ad).type_id
            if case .some(mi) = _is_meta_type_val_sf(arenas, st):
                if mi.is_valid():
                    return arenas.param_exprs.make_type(mi)
        if case .some(aref) = decl_ast_ref.find(ad):
            var fid = aref[0]
            var sid = aref[1]
            if files.has_file(fid):
                var aai = files.entries[Int(fid.raw)].ast_idx
                if aai != 0xFFFF_FFFF and Int(aai) < len(files.asts):
                    if case .comptime_decl(cdi) = (
                        files.asts[Int(aai)].get_stmt(sid).kind
                    ):
                        var cd = files.asts[Int(aai)].get_comptime_decl(cdi)
                        if cd.params.is_empty() and cd.init_expr.is_valid():
                            var iu = files.asts[Int(aai)].unwrap_parens(
                                cd.init_expr
                            )
                            if iu.is_valid():
                                var int_tid = arenas.types.intern(
                                    TypeKind.mlir_index_type()
                                )
                                match files.asts[Int(aai)].get_expr(iu).kind:
                                    case .int_lit(iv, _, _):
                                        return arenas.param_exprs.make_int(
                                            Int64(iv), int_tid
                                        )
                                    case .bool_lit(bv):
                                        return arenas.param_exprs.make_bool(bv)
                                    case _:
                                        pass
        return None

    def finalize_decl_signature(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        span: FileSpan,
    ) -> Bool:
        """Arena-level signature normalization (unwraps `MetaType` on fields and
        normalizes leading origin mutability on struct/fn signatures)."""
        _ = files
        _ = decl_ast_ref
        _ = builtin_inline_fns
        _ = prelude_scope
        _ = diag
        _ = span
        if not arenas.decls.is_valid_id(decl) or not arenas.decls.has_signature(
            decl
        ):
            return False
        var ent = arenas.decls.get_entry(decl).copy()
        if ent.is_erroneous or ent.source_kind != DeclOriginSource.mojo_source:
            return False
        var sig = arenas.decls.get_signature(decl).copy()
        if ent.kind == DeclKind.field_decl:
            var ft = sig.type_id
            if case .some(mi) = _is_meta_type_val_sf(arenas, ft):
                if mi.is_valid() and not arenas.types.is_error_type(mi):
                    ft = mi
            ft = infer_struct_leading_origin_mut_pe_arenas(
                ft, arenas, pg, import_resolved_target
            )
            if ft != sig.type_id:
                sig.type_id = ft
                _set_sig_preserving_resolvedness_arenas(arenas, decl, sig^)
                return True
            return False
        if ent.kind == DeclKind.fn_decl:
            var ct = arenas.types.resolve_canonical(sig.type_id)
            if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
                return False
            if case .fn_type(tps, asp, ret_t, midx) = arenas.types.get(ct).kind:
                var tps_c = tps
                var ret_c = ret_t
                var midx_c = midx
                var av = arenas.types.fn_param_slice_view(asp)
                var args_snap = List[FnParamSpec](capacity=len(av))
                for i in range(len(av)):
                    args_snap.append(av[i])
                var changed = False
                for i in range(len(args_snap)):
                    var nt = infer_struct_leading_origin_mut_pe_arenas(
                        args_snap[i].type_id,
                        arenas,
                        pg,
                        import_resolved_target,
                    )
                    if nt != args_snap[i].type_id:
                        args_snap[i].type_id = nt
                        changed = True
                var nret = infer_struct_leading_origin_mut_pe_arenas(
                    ret_c, arenas, pg, import_resolved_target
                )
                if nret != ret_c:
                    ret_c = nret
                    changed = True
                if changed:
                    var new_asp = arenas.types.intern_fn_param_slice(
                        ImmSpan(args_snap)
                    )
                    sig.type_id = arenas.types.intern(
                        TypeKind.fn_type(tps_c, new_asp, ret_c, midx_c)
                    )
                    _set_sig_preserving_resolvedness_arenas(arenas, decl, sig^)
                    return True
        return False


# ---------------------------------------------------------------------------
# Phase 2b `SignatureFinalizer` (Full `DeclMaterializer` Finalization)
# ---------------------------------------------------------------------------


def _make_target_descriptor_sf(target_triple: String) -> TargetDescriptor:
    if target_triple.byte_length() > 0:
        if case .some(td) = TargetDescriptor.from_triple(target_triple):
            return td.copy()
    return TargetDescriptor.host()


def _finalize_where_clause_slice_sf(
    decl: DeclId,
    enc_type: DeclId,
    is_direct_type_method: Bool,
    file_id: FileId,
    ast_idx: UInt32,
    ast_wc_span: SliceSpan,
    eval_scope: ScopeId,
    orig_wc_span: SliceSpan,
    decl_param_decls: SliceSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut cf_ctx: ComptimeCFContext,
    mut eval_ctx: EvalContext,
) -> Optional[SliceSpan]:
    """Re-lowers all `where` clauses of a `mojo_source` decl (`fn_decl`,
    `type_decl`, or `alias_decl`) via `_relower_where_ast_expr_sf`."""
    if ast_wc_span.is_empty() or Int(ast_idx) >= len(dm.files.asts):
        return None
    var ast_wc_v = dm.files.asts[Int(ast_idx)].view_constraints(ast_wc_span)
    if len(ast_wc_v) == 0:
        return None
    var ast_wconds = List[ExprId](capacity=len(ast_wc_v))
    var ast_wmsgs = List[ExprId](capacity=len(ast_wc_v))
    var ast_wspans = List[FileSpan](capacity=len(ast_wc_v))
    for wi in range(len(ast_wc_v)):
        ast_wconds.append(ast_wc_v[wi].condition)
        ast_wmsgs.append(ast_wc_v[wi].else_msg_expr)
        ast_wspans.append(ast_wc_v[wi].span)

    var wc_v = dm.arenas.decls.constraints_view(orig_wc_span)
    var orig_wcids = List[ConstraintId](capacity=len(wc_v))
    for wi in range(len(wc_v)):
        orig_wcids.append(wc_v[wi])

    # Collect free parameter symbols in scope (enclosing type params + own params)
    var free_syms = Set[UInt32]()
    var pushed_wscopes = 0
    if (
        is_direct_type_method
        and dm.arenas.decls.is_valid_id(enc_type)
        and dm.arenas.decls.has_signature(enc_type)
    ):
        var enc_wsig = dm.arenas.decls.get_signature(enc_type).copy()
        if not enc_wsig.param_decls.is_empty():
            free_syms.add(StringInterner.SYM_SELF_TYPE)
            var enc_plist = List[DeclId]()
            var enc_pv = dm.arenas.decls.decl_ids_view(enc_wsig.param_decls)
            for pi in range(len(enc_pv)):
                enc_plist.append(enc_pv[pi])
                if dm.arenas.decls.is_valid_id(enc_pv[pi]):
                    var ps = dm.arenas.decls.get_entry(enc_pv[pi]).name_sym
                    if ps != 0:
                        free_syms.add(ps)
            dm._push_param_scope(
                enc_wsig.members_scope,
                ParameterScopeKind.type_signature,
                enc_type,
                enc_plist^,
            )
            pushed_wscopes += 1

    var own_plist = List[DeclId]()
    var own_pv = dm.arenas.decls.decl_ids_view(decl_param_decls)
    for pi in range(len(own_pv)):
        own_plist.append(own_pv[pi])
        if dm.arenas.decls.is_valid_id(own_pv[pi]):
            var ps = dm.arenas.decls.get_entry(own_pv[pi]).name_sym
            if ps != 0:
                free_syms.add(ps)
    var ek = dm.arenas.decls.get_entry(decl).kind
    if ek == DeclKind.fn_decl:
        dm._push_param_scope(
            eval_scope,
            ParameterScopeKind.fn_type_generator,
            decl,
            own_plist^,
        )
        pushed_wscopes += 1
    elif len(own_plist) > 0:
        var sk_p = (
            ParameterScopeKind.generator if ek
            == DeclKind.alias_decl else ParameterScopeKind.type_signature
        )
        dm._push_param_scope(eval_scope, sk_p, decl, own_plist^)
        pushed_wscopes += 1

    var wc_changed = False
    var same_wc_len = len(orig_wcids) == len(ast_wconds)
    var new_wcids = List[ConstraintId](capacity=len(ast_wconds))
    for wi in range(len(ast_wconds)):
        if same_wc_len and not dm.arenas.constraints.is_valid_id(
            orig_wcids[wi]
        ):
            new_wcids.append(orig_wcids[wi])
            continue
        var _sp_rw = diag.begin_spec_scope()
        var rep_pair = _relower_where_ast_expr_sf(
            ast_wconds[wi],
            file_id,
            ast_idx,
            enc_type,
            eval_scope,
            free_syms,
            dm,
            diag,
            eval_ctx,
            cf_ctx,
            ast_wspans[wi],
        )
        diag.end_spec_scope_rollback(_sp_rw)
        if same_wc_len:
            var cnode_w = dm.arenas.constraints.get(orig_wcids[wi])
            if (
                rep_pair[1]
                and rep_pair[0].is_valid()
                and rep_pair[0] != cnode_w.proposition
            ):
                new_wcids.append(
                    dm.arenas.constraints.intern(
                        rep_pair[0],
                        cnode_w.else_message_sym,
                        cnode_w.loc,
                    )
                )
                wc_changed = True
            else:
                new_wcids.append(orig_wcids[wi])
        elif rep_pair[0].is_valid():
            var emsg_w = UInt32(0)
            if ast_wmsgs[wi].is_valid():
                var mu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                    ast_wmsgs[wi]
                )
                if mu.is_valid():
                    if case .string_lit(ss_w, _) = (
                        dm.files.asts[Int(ast_idx)].get_expr(mu).kind
                    ):
                        var syms_w = dm.files.asts[Int(ast_idx)].view_syms(ss_w)
                        var joined_w = String("")
                        for si_w in range(len(syms_w)):
                            joined_w += strip_string_lit_quotes(
                                String(
                                    dm.arenas.interner.resolve_ref(syms_w[si_w])
                                )
                            )
                        emsg_w = dm.arenas.interner.intern(joined_w)
            new_wcids.append(
                dm.arenas.constraints.intern(
                    rep_pair[0], emsg_w, ast_wspans[wi]
                )
            )
            wc_changed = True

    for _ in range(pushed_wscopes):
        dm._pop_param_scope()
    if wc_changed and len(new_wcids) > 0:
        return dm.arenas.decls.push_constraints(ImmSpan(new_wcids))
    return None


@inline(.never)
def _finalize_field_decl_sig_sf(
    field_decl: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut cf_ctx: ComptimeCFContext,
    mut eval_ctx: EvalContext,
) -> Bool:
    var fe = dm.arenas.decls.get_entry(field_decl).copy()
    if not dm.arenas.decls.has_signature(field_decl):
        return False
    var fsig = dm.arenas.decls.get_signature(field_decl).copy()
    var orig_ft = fsig.type_id
    var enc_td = DeclId.INVALID
    if dm.arenas.decls.is_valid_id(fe.parent_decl):
        enc_td = _unwrap_import_decl(dm, diag, fe.parent_decl, fe.span)

    # 1. Unwrap `MetaType` + resolve projections
    if case .some(mi) = _is_meta_type_val_sf(dm.arenas, orig_ft):
        var um_ft = _resolve_sig_type_projections(
            mi, dm, diag, eval_ctx, cf_ctx, fe.span
        )
        if um_ft.is_valid() and not dm.arenas.types.is_error_type(um_ft):
            fsig.type_id = um_ft
            _set_sig_preserving_resolvedness_eval(dm, field_decl, fsig^)
            return True

    # 2. If syntactic type doesn't need AST re-eval, normalize projections & leading mut
    if not _needs_sig_type_re_eval_sf(orig_ft, dm):
        var rft = _resolve_sig_type_projections(
            orig_ft, dm, diag, eval_ctx, cf_ctx, fe.span
        )
        if rft.is_valid() and rft != orig_ft:
            fsig.type_id = rft
            _set_sig_preserving_resolvedness_eval(dm, field_decl, fsig^)
            return True
        return False

    # 3. Re-evaluate AST field type annotation via `eval/`
    var fref_opt = dm.decl_ast_ref.find(field_decl)
    if not fref_opt:
        return False
    var ffid = fref_opt.value()[0]
    var fsid = fref_opt.value()[1]
    if not dm.files.has_file(ffid):
        return False
    var fai = dm.files.entries[Int(ffid.raw)].ast_idx
    if fai == 0xFFFF_FFFF or Int(fai) >= len(dm.files.asts):
        return False
    if case .var_decl(_, _, fann, _, _) = (
        dm.files.asts[Int(fai)].get_stmt(fsid).kind
    ):
        var fann_c = fann
        if not fann_c.is_valid():
            return False
        var eff_sc = (
            fsig.members_scope if fsig.members_scope.is_valid() else fe.scope
        )
        if (
            not eff_sc.is_valid()
            and dm.arenas.decls.is_valid_id(enc_td)
            and dm.arenas.decls.has_signature(enc_td)
        ):
            eff_sc = dm.arenas.decls.get_signature(enc_td).members_scope
        var sv_f = eval_ctx.push_frame(isolated=True)
        var enc_ft = TypeId.INVALID
        if dm.arenas.decls.is_valid_id(enc_td):
            enc_ft = _make_enclosing_struct_self_type_sf(dm, enc_td)
            if enc_ft.is_valid():
                eval_ctx.bind_local(
                    StringInterner.SYM_SELF_TYPE, PValue.type_val(enc_ft)
                )
        var new_ft = _eval_sig_type_ast_expr(
            ffid,
            fai,
            fann_c,
            eff_sc,
            DeclId.INVALID,
            enc_td,
            enc_ft,
            dm,
            diag,
            eval_ctx,
            cf_ctx,
            fe.span,
        )
        eval_ctx.pop_frame(sv_f)
        if (
            new_ft.is_valid()
            and not dm.arenas.types.is_error_type(new_ft)
            and not _needs_sig_type_re_eval_sf(new_ft, dm)
        ):
            var rep_ft = _normalize_enclosing_param_index_to_decl_sf(
                _resolve_sig_type_projections(
                    new_ft, dm, diag, eval_ctx, cf_ctx, fe.span
                ),
                enc_td,
                dm,
            )
            # Preserve conditional `select` projections without collapsing to trait
            var orig_is_cond_proj = False
            var orig_fc = dm.arenas.types.resolve_canonical(orig_ft)
            if orig_fc.is_valid() and Int(orig_fc.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .type_projection(_, orig_md, orig_pe) = (
                    dm.arenas.types.get(orig_fc).kind
                ):
                    if (
                        not dm.arenas.decls.is_valid_id(orig_md)
                        and orig_pe.is_valid()
                        and Int(orig_pe.raw) < len(dm.arenas.param_exprs.nodes)
                    ):
                        if case .param_op(
                            ParamOpCode.select, _, _
                        ) = dm.arenas.param_exprs.nodes[Int(orig_pe.raw)]:
                            orig_is_cond_proj = True
            if orig_is_cond_proj and rep_ft.is_valid():
                var rfc = dm.arenas.types.resolve_canonical(rep_ft)
                if rfc.is_valid() and Int(rfc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(rfc).kind:
                        case (
                            .trait_type(_)
                            | .trait_intersection(_)
                            | .some_trait(_)
                            | .type_type()
                        ):
                            rep_ft = (
                                _normalize_enclosing_param_index_to_decl_sf(
                                    orig_ft, enc_td, dm
                                )
                            )
                        case _:
                            pass
            if rep_ft.is_valid() and rep_ft != orig_ft:
                fsig.type_id = rep_ft
                _set_sig_preserving_resolvedness_eval(dm, field_decl, fsig^)
                return True
    return False


def _finalize_param_defaults_sf(
    file_id: FileId,
    ast_idx: UInt32,
    ast_params_sp: SliceSpan,
    eval_scope: ScopeId,
    enc_type: DeclId,
    mut tp_specs: List[FnParamSpec],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut cf_ctx: ComptimeCFContext,
    mut eval_ctx: EvalContext,
    span: FileSpan,
) -> Bool:
    """Finalizes unresolved comptime parameter types & dependent default
    expressions (e.g. `comptime`/`Self` aliases or expressions that Phase 2
    syntactic lowering left invalid or unresolved)."""
    if (
        ast_params_sp.is_empty()
        or len(tp_specs) == 0
        or Int(ast_idx) >= len(dm.files.asts)
    ):
        return False
    var ap_v = dm.files.asts[Int(ast_idx)].view_params(ast_params_sp)
    var ap_snap = List[AstParamSpec](capacity=len(ap_v))
    for i in range(len(ap_v)):
        ap_snap.append(ap_v[i])
    var n = min(len(ap_snap), len(tp_specs))
    var free_syms = Set[UInt32]()
    if dm.arenas.decls.is_valid_id(enc_type):
        free_syms.add(StringInterner.SYM_SELF_TYPE)
    for i in range(n):
        if tp_specs[i].name_sym != 0:
            free_syms.add(tp_specs[i].name_sym)
    var changed = False
    for i in range(n):
        var nt = infer_struct_leading_origin_mut_pe_eval(
            tp_specs[i].type_id, dm
        )
        if nt != tp_specs[i].type_id:
            tp_specs[i].type_id = nt
            changed = True
        if (
            ap_snap[i].default_expr.is_valid()
            and not tp_specs[i].default_expr.is_valid()
            and not _ast_expr_refs_free_param_sf(
                dm.files.asts[Int(ast_idx)],
                dm,
                ap_snap[i].default_expr,
                free_syms,
            )
        ):
            var ct_tok = eval_ctx.begin_speculative_diags()
            var er = eval_comptime_ast_expr(
                file_id,
                ast_idx,
                ap_snap[i].default_expr,
                eval_scope,
                dm,
                diag,
                eval_ctx,
                cf_ctx,
                require_comptime=True,
            )
            eval_ctx.discard_speculative_diags(ct_tok, diag)
            eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
            if er.kind != EvalOutcomeKind.error_poisoned:
                var dpe = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(er.value)
                )
                if dpe.is_valid():
                    tp_specs[i].default_expr = dpe
                    changed = True
    return changed


def _find_enclosing_type_sf(
    dm: DeclMaterializer, entry_parent: DeclId
) -> Tuple[DeclId, Bool]:
    var walk_p = entry_parent
    for step in range(16):
        if not dm.arenas.decls.is_valid_id(walk_p):
            break
        var pd = _unwrap_import_fast_sf(
            dm.arenas, dm.import_resolved_target, walk_p
        )
        if not dm.arenas.decls.is_valid_id(pd):
            break
        var pk = dm.arenas.decls.get_entry(pd).kind
        if (
            pk == DeclKind.struct_decl
            or pk == DeclKind.enum_decl
            or pk == DeclKind.union_decl
            or pk == DeclKind.trait_decl
            or pk == DeclKind.extension_decl
        ):
            return (pd, step == 0)
        walk_p = dm.arenas.decls.get_entry(pd).parent_decl
    return (DeclId.INVALID, False)


@inline(.never)
@inline(.never)
def _finalize_fn_args_loop_sf(
    fn_decl: DeclId,
    fid: FileId,
    ast_idx: UInt32,
    fn_scope: ScopeId,
    enc_type: DeclId,
    enc_t: TypeId,
    entry_span: FileSpan,
    midx: UInt32,
    args_need: Bool,
    ast_args_snap: List[AstParamSpec],
    mut args_snap: List[FnParamSpec],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut cf_ctx: ComptimeCFContext,
    mut eval_ctx: EvalContext,
) -> Bool:
    var fmeta = dm.arenas.types.fn_metadata(midx)
    var any_arg_ch = False
    for ai in range(len(args_snap)):
        var spec = args_snap[ai]
        var self_has_expl_te = (
            ai == 0
            and not fmeta.is_static
            and spec.name_sym == StringInterner.SYM_SELF
            and len(ast_args_snap) > 0
            and ast_args_snap[0].name_sym == StringInterner.SYM_SELF
            and ast_args_snap[0].type_expr.is_valid()
        )
        if (
            ai == 0
            and not fmeta.is_static
            and spec.name_sym == StringInterner.SYM_SELF
            and not self_has_expl_te
            and enc_t.is_valid()
            and _needs_sig_type_re_eval_sf(spec.type_id, dm)
        ):
            spec.type_id = _rewrap_ref_if_orig_ref_sf(
                spec.type_id, enc_t, dm.arenas.types
            )
            any_arg_ch = True
        elif args_need:
            var matched_ast_te = ExprId.INVALID
            if (
                ai < len(ast_args_snap)
                and ast_args_snap[ai].name_sym == spec.name_sym
            ):
                matched_ast_te = ast_args_snap[ai].type_expr
            else:
                for aai in range(len(ast_args_snap)):
                    if ast_args_snap[aai].name_sym == spec.name_sym:
                        matched_ast_te = ast_args_snap[aai].type_expr
                        break
            var is_tl_sub_bug = False
            if matched_ast_te.is_valid() and _is_typelist_type_sf(
                dm, spec.type_id
            ):
                var au_te = dm.files.asts[Int(ast_idx)].unwrap_parens(
                    matched_ast_te
                )
                if au_te.is_valid():
                    if case .subscript(sb_b, _) = (
                        dm.files.asts[Int(ast_idx)].get_expr(au_te).kind
                    ):
                        var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            sb_b
                        )
                        if sbu.is_valid():
                            if case .call(_, _) = (
                                dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
                            ):
                                is_tl_sub_bug = True
            var is_custom_out_self = (
                spec.convention == ArgConvention.out
                and spec.name_sym == StringInterner.SYM_SELF
                and spec.type_id.is_valid()
                and not dm.arenas.types.is_error_type(spec.type_id)
            )
            if is_custom_out_self:
                var osc = dm.arenas.types.resolve_canonical(spec.type_id)
                if osc.is_valid() and Int(osc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(_, _) = dm.arenas.types.get(osc).kind:
                        pass
                    else:
                        is_custom_out_self = False
                else:
                    is_custom_out_self = False
            if is_tl_sub_bug:
                spec.type_id = dm.arenas.types.type_type()
                any_arg_ch = True
            elif (
                not is_custom_out_self
                and matched_ast_te.is_valid()
                and _needs_sig_type_re_eval_sf(spec.type_id, dm)
            ):
                var ast_pt = _eval_sig_type_ast_expr(
                    fid,
                    ast_idx,
                    matched_ast_te,
                    fn_scope,
                    fn_decl,
                    enc_type,
                    enc_t,
                    dm,
                    diag,
                    eval_ctx,
                    cf_ctx,
                    entry_span,
                )
                var ast_pt_ok = (
                    ast_pt.is_valid()
                    and not dm.arenas.types.is_error_type(ast_pt)
                )
                if ast_pt_ok and _needs_sig_type_re_eval_sf(ast_pt, dm):
                    ast_pt_ok = False
                    var apt_c = dm.arenas.types.resolve_canonical(ast_pt)
                    var old_c = dm.arenas.types.resolve_canonical(spec.type_id)
                    if (
                        apt_c != old_c
                        and apt_c.is_valid()
                        and Int(apt_c.raw) < Int(dm.arenas.types.count())
                    ):
                        if case .struct_type(apt_sd_r, apt_ps) = (
                            dm.arenas.types.get(apt_c).kind
                        ):
                            if not apt_ps.is_empty():
                                var apt_sd_c = apt_sd_r
                                var apt_sd = _unwrap_import_fast_sf(
                                    dm.arenas,
                                    dm.import_resolved_target,
                                    apt_sd_c,
                                )
                                var apt_specs = _struct_param_specs_snap_arenas(
                                    dm.arenas, apt_sd
                                )
                                var apt_pv_v = dm.arenas.types.param_slice_view(
                                    apt_ps
                                )
                                var apt_pv_snap = List[ParamExprId](
                                    capacity=len(apt_pv_v)
                                )
                                for api in range(len(apt_pv_v)):
                                    apt_pv_snap.append(apt_pv_v[api])
                                var has_pidx = False
                                var norm_pes = List[ParamExprId](
                                    capacity=len(apt_pv_snap)
                                )
                                var norm_changed = False
                                for api in range(len(apt_pv_snap)):
                                    var ape = apt_pv_snap[api]
                                    var is_pidx = False
                                    if ape.is_valid() and Int(ape.raw) < len(
                                        dm.arenas.param_exprs.nodes
                                    ):
                                        if case .param_index_ref(
                                            _, _, _
                                        ) = dm.arenas.param_exprs.nodes[
                                            Int(ape.raw)
                                        ]:
                                            is_pidx = True
                                    if is_pidx:
                                        var is_inf_orig_slot = False
                                        if (
                                            dm.arenas.decls.is_valid_id(apt_sd)
                                            and dm.is_std_package_decl(apt_sd)
                                            and len(apt_pv_snap)
                                            == len(apt_specs)
                                            and api < len(apt_specs)
                                        ):
                                            var anm = (
                                                dm.arenas.interner.resolve_ref(
                                                    apt_specs[api].name_sym
                                                )
                                            )
                                            if (
                                                apt_specs[api].passing
                                                == PassingKind.infer_only
                                                or anm == "mut"
                                                or "._mlir_origin" in anm
                                            ):
                                                is_inf_orig_slot = True
                                        if is_inf_orig_slot:
                                            norm_pes.append(
                                                dm.arenas.param_exprs.intern(
                                                    ParamExprNode.value(
                                                        PValue.ellipsis_val()
                                                    )
                                                )
                                            )
                                            norm_changed = True
                                        else:
                                            has_pidx = True
                                            norm_pes.append(ape)
                                    else:
                                        norm_pes.append(ape)
                                if not has_pidx:
                                    if norm_changed:
                                        ast_pt = dm.arenas.types.intern(
                                            TypeKind.struct_type(
                                                apt_sd_c,
                                                dm.arenas.types.intern_param_slice(
                                                    ImmSpan(norm_pes)
                                                ),
                                            )
                                        )
                                    ast_pt_ok = True
                if ast_pt_ok:
                    var rep_t = _normalize_enclosing_param_index_to_decl_sf(
                        _resolve_sig_type_projections(
                            ast_pt, dm, diag, eval_ctx, cf_ctx, entry_span
                        ),
                        enc_type,
                        dm,
                    )
                    spec.type_id = _rewrap_ref_if_orig_ref_sf(
                        spec.type_id, rep_t, dm.arenas.types
                    )
                    any_arg_ch = True
                else:
                    var r_old = _resolve_sig_type_projections(
                        spec.type_id, dm, diag, eval_ctx, cf_ctx, entry_span
                    )
                    if (
                        r_old.is_valid()
                        and r_old != spec.type_id
                        and not dm.arenas.types.is_error_type(r_old)
                    ):
                        spec.type_id = _rewrap_ref_if_orig_ref_sf(
                            spec.type_id, r_old, dm.arenas.types
                        )
                        any_arg_ch = True
        args_snap[ai] = spec
        if spec.name_sym != 0 and spec.type_id.is_valid():
            cf_ctx.exec.runtime_arg_types[spec.name_sym] = spec.type_id

    return any_arg_ch


@inline(.never)
def _finalize_fn_ret_type_sf(
    fn_decl: DeclId,
    fid: FileId,
    ast_idx: UInt32,
    eff_ret_expr: ExprId,
    fn_scope: ScopeId,
    enc_type: DeclId,
    enc_t: TypeId,
    entry_span: FileSpan,
    ret_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut cf_ctx: ComptimeCFContext,
    mut eval_ctx: EvalContext,
    mut new_ret: TypeId,
    mut changed: Bool,
):
    var ast_rt = _eval_sig_type_ast_expr(
        fid,
        ast_idx,
        eff_ret_expr,
        fn_scope,
        fn_decl,
        enc_type,
        enc_t,
        dm,
        diag,
        eval_ctx,
        cf_ctx,
        entry_span,
    )
    var ast_rt_ok = (
        ast_rt.is_valid()
        and not dm.arenas.types.is_error_type(ast_rt)
        and not _type_contains_quote_or_non_struct_sf(ast_rt, dm)
        and ast_rt != dm.arenas.types.none_type()
    )
    if ast_rt_ok and _needs_sig_type_re_eval_sf(ast_rt, dm):
        ast_rt_ok = False
        var art_c = dm.arenas.types.resolve_canonical(ast_rt)
        var ort_c = dm.arenas.types.resolve_canonical(ret_tid)
        if (
            art_c != ort_c
            and art_c.is_valid()
            and Int(art_c.raw) < Int(dm.arenas.types.count())
        ):
            if case .struct_type(art_sd_r, art_ps) = (
                dm.arenas.types.get(art_c).kind
            ):
                if not art_ps.is_empty():
                    var art_sd_c = art_sd_r
                    var art_sd = _unwrap_import_fast_sf(
                        dm.arenas, dm.import_resolved_target, art_sd_c
                    )
                    var art_specs = _struct_param_specs_snap_arenas(
                        dm.arenas, art_sd
                    )
                    var art_pv_v = dm.arenas.types.param_slice_view(art_ps)
                    var art_pv_snap = List[ParamExprId](capacity=len(art_pv_v))
                    for ari in range(len(art_pv_v)):
                        art_pv_snap.append(art_pv_v[ari])
                    var r_has_pidx = False
                    var r_norm_pes = List[ParamExprId](
                        capacity=len(art_pv_snap)
                    )
                    var r_norm_changed = False
                    for ari in range(len(art_pv_snap)):
                        var are = art_pv_snap[ari]
                        var is_r_pidx = False
                        if are.is_valid() and Int(are.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .param_index_ref(_, _, _) = (
                                dm.arenas.param_exprs.nodes[Int(are.raw)]
                            ):
                                is_r_pidx = True
                        if is_r_pidx:
                            var is_r_inf_slot = False
                            if (
                                dm.arenas.decls.is_valid_id(art_sd)
                                and dm.is_std_package_decl(art_sd)
                                and len(art_pv_snap) == len(art_specs)
                                and ari < len(art_specs)
                            ):
                                var rnm = dm.arenas.interner.resolve_ref(
                                    art_specs[ari].name_sym
                                )
                                if (
                                    art_specs[ari].passing
                                    == PassingKind.infer_only
                                    or rnm == "mut"
                                    or "._mlir_origin" in rnm
                                ):
                                    is_r_inf_slot = True
                            if is_r_inf_slot:
                                r_norm_pes.append(
                                    dm.arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.ellipsis_val()
                                        )
                                    )
                                )
                                r_norm_changed = True
                            else:
                                r_has_pidx = True
                                r_norm_pes.append(are)
                        else:
                            r_norm_pes.append(are)
                    if not r_has_pidx:
                        if r_norm_changed:
                            ast_rt = dm.arenas.types.intern(
                                TypeKind.struct_type(
                                    art_sd_c,
                                    dm.arenas.types.intern_param_slice(
                                        ImmSpan(r_norm_pes)
                                    ),
                                )
                            )
                        ast_rt_ok = True
    if ast_rt_ok:
        var cand_ret = _normalize_enclosing_param_index_to_decl_sf(
            _resolve_sig_type_projections(
                ast_rt, dm, diag, eval_ctx, cf_ctx, entry_span
            ),
            enc_type,
            dm,
        )
        var degrade_ref_origin = False
        var old_rc = dm.arenas.types.resolve_canonical(ret_tid)
        var new_rc = dm.arenas.types.resolve_canonical(cand_ret)
        if (
            old_rc.is_valid()
            and new_rc.is_valid()
            and Int(old_rc.raw) < Int(dm.arenas.types.count())
            and Int(new_rc.raw) < Int(dm.arenas.types.count())
        ):
            if case .ref_type(_, old_ro, _) = dm.arenas.types.get(old_rc).kind:
                var old_ro_c = old_ro
                if case .ref_type(_, new_ro, _) = dm.arenas.types.get(
                    new_rc
                ).kind:
                    var new_ro_c = new_ro
                    if not _is_untracked_origin_sf(
                        dm.arenas.origins, old_ro_c
                    ) and _is_untracked_origin_sf(dm.arenas.origins, new_ro_c):
                        degrade_ref_origin = True
        if not degrade_ref_origin and cand_ret != ret_tid:
            new_ret = cand_ret
            changed = True


def _finalize_fn_decl_types_sf(
    fn_decl: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut cf_ctx: ComptimeCFContext,
    mut eval_ctx: EvalContext,
) -> Bool:
    """Pass 1 finalization for a `mojo_source` `fn_decl`: leading origin mut,
    dependent parameter defaults, bare `ref` belt-and-suspenders check,
    dependent arg types (`TypeList` subscript, `type_of`, aliases), and return
    types (incl. `out res:` and `-> ref[self.data[0]] T` / `Span[..., origin_of(...)]`).
    """
    var entry = dm.arenas.decls.get_entry(fn_decl).copy()
    if not dm.arenas.decls.has_signature(fn_decl):
        return False
    var fsig = dm.arenas.decls.get_signature(fn_decl).copy()
    var ct = dm.arenas.types.resolve_canonical(fsig.type_id)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    var tps: SliceSpan
    var args_sp: SliceSpan
    var ret_tid: TypeId
    var midx: UInt32
    if case .fn_type(p, a, r, m) = dm.arenas.types.get(ct).kind:
        tps = p
        args_sp = a
        ret_tid = r
        midx = m
    else:
        return False
    var ref_opt = dm.decl_ast_ref.find(fn_decl)
    if not ref_opt:
        return False
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return False
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return False
    if case .def_decl(dd_idx) = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind:
        var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
        var ast_arg_view = dm.files.asts[Int(ast_idx)].view_params(dd.sig.args)
        var ast_args_snap = List[AstParamSpec](capacity=len(ast_arg_view))
        for aai in range(len(ast_arg_view)):
            ast_args_snap.append(ast_arg_view[aai])
        var eff_ret_expr = dd.sig.return_type
        if (
            not eff_ret_expr.is_valid()
            and entry.name_sym != StringInterner.SYM_INIT
        ):
            for oi in range(len(ast_args_snap)):
                if ast_args_snap[oi].convention == AstArgConvention.out:
                    eff_ret_expr = ast_args_snap[oi].type_expr
                    break

        var av_s = dm.arenas.types.fn_param_slice_view(args_sp)
        var args_snap = List[FnParamSpec](capacity=len(av_s))
        for ai in range(len(av_s)):
            args_snap.append(av_s[ai])
        var tpv_s = dm.arenas.types.fn_param_slice_view(tps)
        var tp_snap = List[FnParamSpec](capacity=len(tpv_s))
        for pi in range(len(tpv_s)):
            tp_snap.append(tpv_s[pi])

        var changed = False
        var enc_pair = _find_enclosing_type_sf(dm, entry.parent_decl)
        var enc_type = enc_pair[0]
        var is_direct_type_method = enc_pair[1]
        var is_trait_method = (
            is_direct_type_method
            and dm.arenas.decls.is_valid_id(enc_type)
            and dm.arenas.decls.get_entry(enc_type).kind == DeclKind.trait_decl
        )
        var fn_scope = (
            fsig.members_scope if fsig.members_scope.is_valid() else entry.scope
        )

        # 1. Finalize comptime param defaults first
        if _finalize_param_defaults_sf(
            fid,
            ast_idx,
            dd.sig.params,
            fn_scope,
            enc_type,
            tp_snap,
            dm,
            diag,
            cf_ctx,
            eval_ctx,
            entry.span,
        ):
            tps = dm.arenas.types.intern_fn_param_slice(ImmSpan(tp_snap))
            changed = True

        # 2. Check whether args or return need AST/comptime re-evaluation
        #    BEFORE running leading-origin-mut normalization (otherwise
        #    normalizing `Span[Int, ImmutAnyOrigin]` from 2 to 3 params would
        #    hide the missing `._mlir_origin` shadow slot from AST re-eval!).
        var args_need = False
        for ai in range(len(args_snap)):
            if _needs_sig_type_re_eval_sf(
                args_snap[ai].type_id, dm
            ) or _is_typelist_type_sf(dm, args_snap[ai].type_id):
                args_need = True
                break
        var ret_needs = (
            eff_ret_expr.is_valid()
            and not _expr_is_none_lit_sf(dm, ast_idx, eff_ret_expr)
            and (
                not ret_tid.is_valid()
                or dm.arenas.types.is_error_type(ret_tid)
                or ret_tid == dm.arenas.types.none_type()
                or _needs_sig_type_re_eval_sf(ret_tid, dm)
            )
        )
        if not ret_needs and eff_ret_expr.is_valid() and ret_tid.is_valid():
            var rc_u = dm.arenas.types.resolve_canonical(ret_tid)
            if rc_u.is_valid() and Int(rc_u.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(_, ro_chk, _) = dm.arenas.types.get(
                    rc_u
                ).kind:
                    if _is_untracked_origin_sf(dm.arenas.origins, ro_chk):
                        var re_u = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            eff_ret_expr
                        )
                        if re_u.is_valid():
                            if case .binary_op(
                                AstBinaryOp.type_pat, ro_e_chk, _
                            ) = (
                                dm.files.asts[Int(ast_idx)].get_expr(re_u).kind
                            ):
                                if ro_e_chk.is_valid():
                                    ret_needs = True

        if not args_need and not ret_needs:
            for ai in range(len(args_snap)):
                var mt = _normalize_leading_origin_mut_deep_eval(
                    args_snap[ai].type_id, dm
                )
                if mt != args_snap[ai].type_id:
                    args_snap[ai].type_id = mt
                    changed = True
            var nret_mut = _normalize_leading_origin_mut_deep_eval(ret_tid, dm)
            if nret_mut != ret_tid:
                ret_tid = nret_mut
                changed = True
            if changed:
                var new_asp = dm.arenas.types.intern_fn_param_slice(
                    ImmSpan(args_snap)
                )
                var new_ft = dm.arenas.types.intern(
                    TypeKind.fn_type(tps, new_asp, ret_tid, midx)
                )
                fsig.type_id = new_ft
                _set_sig_preserving_resolvedness_eval(dm, fn_decl, fsig^)
                if not tps.is_empty():
                    dm.arenas.decls.set_param_specs(fn_decl, tps)
                return True
            return False

        # 3. Compute enclosing `Self` type & bind runtime arg types into `cf_ctx`
        var enc_t = TypeId.INVALID
        if is_trait_method:
            enc_t = dm.arenas.types.intern(
                TypeKind.trait_type(dm.arenas.traits.intern_simple(enc_type))
            )
            if dm.arenas.decls.has_signature(enc_type):
                var tr_sc = dm.arenas.decls.get_signature(
                    enc_type
                ).members_scope
                if tr_sc.is_valid():
                    var shits = dm.arenas.scopes.lookup_local(
                        tr_sc, StringInterner.SYM_SELF_TYPE
                    )
                    if (
                        len(shits) > 0
                        and dm.arenas.decls.is_valid_id(shits[0])
                        and dm.arenas.decls.get_entry(shits[0]).kind
                        == DeclKind.param_decl
                    ):
                        enc_t = dm.arenas.types.intern(
                            TypeKind.param_decl_type(shits[0])
                        )
        elif dm.arenas.decls.is_valid_id(enc_type):
            enc_t = _make_enclosing_struct_self_type_sf(dm, enc_type)

        var is_nested_fn = (
            dm.arenas.decls.is_valid_id(entry.parent_decl)
            and dm.arenas.decls.get_entry(entry.parent_decl).kind
            == DeclKind.fn_decl
        )
        var sv_eval_f = eval_ctx.push_frame(isolated=not is_nested_fn)
        if is_nested_fn:
            var fpds_sh = dm.arenas.decls.decl_ids_view(fsig.param_decls)
            for fpi in range(len(fpds_sh)):
                if dm.arenas.decls.is_valid_id(fpds_sh[fpi]):
                    var psym = dm.arenas.decls.get_entry(fpds_sh[fpi]).name_sym
                    if psym != 0:
                        eval_ctx.shadow_local(psym)
        var sv_rt_syms = cf_ctx.exec.runtime_arg_syms.copy()
        var sv_rt_types = cf_ctx.exec.runtime_arg_types.copy()
        for aai in range(len(ast_args_snap)):
            var asym = ast_args_snap[aai].name_sym
            if asym != 0 and asym != StringInterner.SYM_WILDCARD:
                cf_ctx.exec.runtime_arg_syms.add(asym)
                if (
                    aai < len(args_snap)
                    and args_snap[aai].name_sym == asym
                    and args_snap[aai].type_id.is_valid()
                ):
                    cf_ctx.exec.runtime_arg_types[asym] = args_snap[aai].type_id
        if enc_t.is_valid():
            eval_ctx.bind_local(
                StringInterner.SYM_SELF_TYPE, PValue.type_val(enc_t)
            )
            cf_ctx.exec.runtime_arg_syms.add(StringInterner.SYM_SELF)
            if StringInterner.SYM_SELF not in cf_ctx.exec.runtime_arg_types:
                cf_ctx.exec.runtime_arg_types[StringInterner.SYM_SELF] = enc_t

        # 4. Finalize each arg type
        if _finalize_fn_args_loop_sf(
            fn_decl,
            fid,
            ast_idx,
            fn_scope,
            enc_type,
            enc_t,
            entry.span,
            midx,
            args_need,
            ast_args_snap,
            args_snap,
            dm,
            diag,
            cf_ctx,
            eval_ctx,
        ):
            changed = True

        # 5. Finalize return type (including `-> ref[self.data[0]] T`, never
        #    degrading a concrete `ref` origin to `untracked`)
        var new_ret = ret_tid
        if ret_needs:
            _finalize_fn_ret_type_sf(
                fn_decl,
                fid,
                ast_idx,
                eff_ret_expr,
                fn_scope,
                enc_type,
                enc_t,
                entry.span,
                ret_tid,
                dm,
                diag,
                cf_ctx,
                eval_ctx,
                new_ret,
                changed,
            )
        eval_ctx.pop_frame(sv_eval_f)
        cf_ctx.exec.runtime_arg_syms = sv_rt_syms^
        cf_ctx.exec.runtime_arg_types = sv_rt_types^

        # Post-pass: normalize any remaining unresolved leading origin mut slots
        for ai in range(len(args_snap)):
            var mt = _normalize_leading_origin_mut_deep_eval(
                args_snap[ai].type_id, dm
            )
            if mt != args_snap[ai].type_id:
                args_snap[ai].type_id = mt
                changed = True
        var nret_mut_post = _normalize_leading_origin_mut_deep_eval(new_ret, dm)
        if nret_mut_post != new_ret:
            new_ret = nret_mut_post
            changed = True

        if changed:
            var new_asp = dm.arenas.types.intern_fn_param_slice(
                ImmSpan(args_snap)
            )
            var new_ft = dm.arenas.types.intern(
                TypeKind.fn_type(tps, new_asp, new_ret, midx)
            )
            fsig.type_id = new_ft
            _set_sig_preserving_resolvedness_eval(dm, fn_decl, fsig^)
            if not tps.is_empty():
                dm.arenas.decls.set_param_specs(fn_decl, tps)
            return True
    return False


@inline(.never)
def _finalize_decl_where_sf(
    decl: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut cf_ctx: ComptimeCFContext,
    mut eval_ctx: EvalContext,
) -> Bool:
    """Pass 2 finalization: re-lowers `where` clauses (and conditional
    conformance `where` predicates) on `fn_decl`, `type_decl`, and `alias_decl`
    now that all structs, fields, aliases, and method signatures are finalized.
    """
    if not dm.arenas.decls.is_valid_id(
        decl
    ) or not dm.arenas.decls.has_signature(decl):
        return False
    var entry = dm.arenas.decls.get_entry(decl).copy()
    if entry.is_erroneous or entry.source_kind != DeclOriginSource.mojo_source:
        return False
    var ref_opt = dm.decl_ast_ref.find(decl)
    if not ref_opt:
        return False
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return False
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return False
    var sig = dm.arenas.decls.get_signature(decl).copy()
    var eval_sc = (
        sig.members_scope if sig.members_scope.is_valid() else entry.scope
    )
    var sk = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
    var sv_f = eval_ctx.push_frame(isolated=True)
    var updated = False
    match sk:
        case .def_decl(dd_idx):
            var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
            if not dd.sig.where_clauses.is_empty():
                var enc_pair = _find_enclosing_type_sf(dm, entry.parent_decl)
                if case .some(new_wc) = _finalize_where_clause_slice_sf(
                    decl,
                    enc_pair[0],
                    enc_pair[1],
                    fid,
                    ast_idx,
                    dd.sig.where_clauses,
                    eval_sc,
                    sig.where_constraints,
                    sig.param_decls,
                    dm,
                    diag,
                    cf_ctx,
                    eval_ctx,
                ):
                    sig.where_constraints = new_wc
                    _set_sig_preserving_resolvedness_eval(dm, decl, sig^)
                    updated = True
        case .type_decl(td_idx):
            var td = dm.files.asts[Int(ast_idx)].get_type_decl(td_idx)
            if not td.where_clauses.is_empty():
                if case .some(new_wc) = _finalize_where_clause_slice_sf(
                    decl,
                    decl,
                    False,
                    fid,
                    ast_idx,
                    td.where_clauses,
                    eval_sc,
                    sig.where_constraints,
                    sig.param_decls,
                    dm,
                    diag,
                    cf_ctx,
                    eval_ctx,
                ):
                    sig.where_constraints = new_wc
                    _set_sig_preserving_resolvedness_eval(dm, decl, sig^)
                    updated = True
        case .comptime_decl(cd_idx):
            var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
            if not cd.where_clauses.is_empty():
                var enc_pair = _find_enclosing_type_sf(dm, entry.parent_decl)
                if case .some(new_wc) = _finalize_where_clause_slice_sf(
                    decl,
                    enc_pair[0],
                    enc_pair[1],
                    fid,
                    ast_idx,
                    cd.where_clauses,
                    eval_sc,
                    sig.where_constraints,
                    sig.param_decls,
                    dm,
                    diag,
                    cf_ctx,
                    eval_ctx,
                ):
                    sig.where_constraints = new_wc
                    _set_sig_preserving_resolvedness_eval(dm, decl, sig^)
                    updated = True
        case _:
            pass
    eval_ctx.pop_frame(sv_f)
    return updated


@inline(.never)
def _finalize_type_or_alias_pass1_sf(
    decl: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut cf_ctx: ComptimeCFContext,
    mut eval_ctx: EvalContext,
) -> Bool:
    """Pass 1 finalization for `type_decl` and `alias_decl`: normalizes
    parameter types/defaults and unwraps `MetaType` on alias signatures."""
    if not dm.arenas.decls.has_signature(decl):
        return False
    var entry = dm.arenas.decls.get_entry(decl).copy()
    var ref_opt = dm.decl_ast_ref.find(decl)
    if not ref_opt:
        return False
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return False
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return False
    var sig = dm.arenas.decls.get_signature(decl).copy()
    var eval_sc = (
        sig.members_scope if sig.members_scope.is_valid() else entry.scope
    )
    var sk = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
    if case .type_decl(td_idx) = sk:
        var td = dm.files.asts[Int(ast_idx)].get_type_decl(td_idx)
        var gp = dm.arenas.decls.get_param_specs(decl)
        if not gp.is_empty():
            var gpv = dm.arenas.types.fn_param_slice_view(gp)
            var tp_snap = List[FnParamSpec](capacity=len(gpv))
            for i in range(len(gpv)):
                tp_snap.append(gpv[i])
            if _finalize_param_defaults_sf(
                fid,
                ast_idx,
                td.params,
                eval_sc,
                decl,
                tp_snap,
                dm,
                diag,
                cf_ctx,
                eval_ctx,
                entry.span,
            ):
                dm.arenas.decls.set_param_specs(
                    decl,
                    dm.arenas.types.intern_fn_param_slice(ImmSpan(tp_snap)),
                )
                return True
        return False
    if case .comptime_decl(cd_idx) = sk:
        var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
        var st = sig.type_id
        var sc = dm.arenas.types.resolve_canonical(st)
        var sc_unw = sc
        if sc_unw.is_valid() and Int(sc_unw.raw) < Int(dm.arenas.types.count()):
            if case .meta_type(mt_sc) = dm.arenas.types.get(sc_unw).kind:
                sc_unw = dm.arenas.types.resolve_canonical(mt_sc)
        if (
            cd.params.is_empty()
            and not cd.type_ann.is_valid()
            and cd.init_expr.is_valid()
            and (not sc_unw.is_valid() or sc_unw == dm.arenas.types.type_type())
        ):
            var init_u = dm.files.asts[Int(ast_idx)].unwrap_parens(cd.init_expr)
            if init_u.is_valid():
                if case .call(cal_e, _) = (
                    dm.files.asts[Int(ast_idx)].get_expr(init_u).kind
                ):
                    var cal_u = dm.files.asts[Int(ast_idx)].unwrap_parens(cal_e)
                    if cal_u.is_valid():
                        if case .decl_ref(csym, _) = (
                            dm.files.asts[Int(ast_idx)].get_expr(cal_u).kind
                        ):
                            var chits = dm.arenas.scopes.lookup_lexical(
                                eval_sc, csym
                            )
                            var found_ret = TypeId.INVALID
                            var multi_ret = False
                            for chi in range(len(chits)):
                                var cfn = _unwrap_import_decl(
                                    dm, diag, chits[chi], entry.span
                                )
                                if (
                                    dm.arenas.decls.is_valid_id(cfn)
                                    and dm.arenas.decls.get_entry(cfn).kind
                                    == DeclKind.fn_decl
                                ):
                                    if not dm.arenas.decls.has_signature(cfn):
                                        try:
                                            _ = dm.resolve_decl_signature(
                                                diag, cfn, entry.span
                                            )
                                        except:
                                            pass
                                    if (
                                        cfn not in dm.finalized_sig_decls
                                        and not dm.active_decls.contains(cfn)
                                    ):
                                        _ = SignatureFinalizer.finalize_decl_signature(
                                            dm,
                                            diag,
                                            cf_ctx,
                                            eval_ctx,
                                            cfn,
                                            entry.span,
                                            finalize_where=False,
                                        )
                                    if dm.arenas.decls.has_signature(cfn):
                                        var ft = (
                                            dm.arenas.types.resolve_canonical(
                                                dm.arenas.decls.get_signature(
                                                    cfn
                                                ).type_id
                                            )
                                        )
                                        var rtid = TypeId.INVALID
                                        if ft.is_valid() and Int(ft.raw) < Int(
                                            dm.arenas.types.count()
                                        ):
                                            if case .fn_type(
                                                _, _, fr, _
                                            ) = dm.arenas.types.get(ft).kind:
                                                rtid = fr
                                            elif case .generator_type(
                                                _, gb_f, _
                                            ) = dm.arenas.types.get(ft).kind:
                                                var gbf_c = dm.arenas.types.resolve_canonical(
                                                    gb_f
                                                )
                                                if gbf_c.is_valid() and Int(
                                                    gbf_c.raw
                                                ) < Int(
                                                    dm.arenas.types.count()
                                                ):
                                                    if case .fn_type(
                                                        _, _, fr2, _
                                                    ) = dm.arenas.types.get(
                                                        gbf_c
                                                    ).kind:
                                                        rtid = fr2
                                        if (
                                            rtid.is_valid()
                                            and rtid
                                            != dm.arenas.types.type_type()
                                            and rtid
                                            != dm.arenas.types.none_type()
                                            and not dm.arenas.types.is_error_type(
                                                rtid
                                            )
                                        ):
                                            if not found_ret.is_valid():
                                                found_ret = rtid
                                            elif found_ret != rtid:
                                                multi_ret = True
                                                break
                            if found_ret.is_valid() and not multi_ret:
                                sig.type_id = found_ret
                                _set_sig_preserving_resolvedness_eval(
                                    dm, decl, sig^
                                )
                                return True
        if sc.is_valid() and Int(sc.raw) < Int(dm.arenas.types.count()):
            if case .generator_type(gp, bt, cspan) = dm.arenas.types.get(
                sc
            ).kind:
                var gp_c = gp
                var bt_c = bt
                var cspan_c = cspan
                var gpv = dm.arenas.types.fn_param_slice_view(gp_c)
                var tp_snap = List[FnParamSpec](capacity=len(gpv))
                for i in range(len(gpv)):
                    tp_snap.append(gpv[i])
                var enc_p = _find_enclosing_type_sf(dm, entry.parent_decl)
                if _finalize_param_defaults_sf(
                    fid,
                    ast_idx,
                    cd.params,
                    eval_sc,
                    enc_p[0],
                    tp_snap,
                    dm,
                    diag,
                    cf_ctx,
                    eval_ctx,
                    entry.span,
                ):
                    var new_gp = dm.arenas.types.intern_fn_param_slice(
                        ImmSpan(tp_snap)
                    )
                    sig.type_id = dm.arenas.types.intern(
                        TypeKind.generator_type(new_gp, bt_c, cspan_c)
                    )
                    _set_sig_preserving_resolvedness_eval(dm, decl, sig^)
                    return True
    return False


struct SignatureFinalizer:
    """Phase 2b signature finalizer ensuring every `mojo_source` declaration
    has a complete, normalized, immutable `DeclSignature` before Phase 3 begins.
    """

    @staticmethod
    def finalize_decl_signature(
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut cf_ctx: ComptimeCFContext,
        mut eval_ctx: EvalContext,
        decl: DeclId,
        span: FileSpan = FileSpan.INVALID,
        finalize_where: Bool = True,
    ) -> Bool:
        """Idempotently finalizes a single `mojo_source` declaration's signature.
        """
        if not dm.arenas.decls.is_valid_id(decl):
            return False
        var entry = dm.arenas.decls.get_entry(decl).copy()
        if (
            entry.is_erroneous
            or entry.source_kind != DeclOriginSource.mojo_source
        ):
            return False
        if dm.active_decls.contains(decl):
            return False
        if not dm.arenas.decls.has_signature(decl):
            try:
                _ = dm.resolve_decl_signature(diag, decl, span)
            except:
                return False
        if not dm.arenas.decls.has_signature(decl):
            return False

        var changed = False
        if decl not in dm.finalized_sig_decls:
            dm.finalized_sig_decls.add(decl)
            if entry.kind == DeclKind.field_decl:
                changed = _finalize_field_decl_sig_sf(
                    decl, dm, diag, cf_ctx, eval_ctx
                )
            elif entry.kind == DeclKind.fn_decl:
                changed = _finalize_fn_decl_types_sf(
                    decl, dm, diag, cf_ctx, eval_ctx
                )
            elif (
                entry.kind == DeclKind.struct_decl
                or entry.kind == DeclKind.enum_decl
                or entry.kind == DeclKind.union_decl
                or entry.kind == DeclKind.trait_decl
                or entry.kind == DeclKind.extension_decl
                or entry.kind == DeclKind.alias_decl
            ):
                changed = _finalize_type_or_alias_pass1_sf(
                    decl, dm, diag, cf_ctx, eval_ctx
                )

        if finalize_where and decl not in dm.finalized_where_decls:
            dm.finalized_where_decls.add(decl)
            if (
                entry.kind == DeclKind.fn_decl
                or entry.kind == DeclKind.struct_decl
                or entry.kind == DeclKind.enum_decl
                or entry.kind == DeclKind.union_decl
                or entry.kind == DeclKind.trait_decl
                or entry.kind == DeclKind.extension_decl
                or entry.kind == DeclKind.alias_decl
            ):
                if _finalize_decl_where_sf(decl, dm, diag, cf_ctx, eval_ctx):
                    changed = True
        return changed

    @staticmethod
    @inline(.never)
    def finalize_all_loaded_decls_with_ctx(
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut cf_ctx: ComptimeCFContext,
        mut eval_ctx: EvalContext,
    ):
        """2-pass fixpoint over all loaded `mojo_source` declarations in `dm`:
        - Pass 1: types/aliases -> fields -> fn arg/ret types & defaults.
        - Pass 2: `where` clauses on all types, aliases, and functions (so
          forward-declared structs, aliases, fields, and TRP `__eq__`/`__lt__`
          dunders are already finalized).
        Repeats if finalizing triggers lazy loading of additional `mojo_source`
        declarations."""
        for _ in range(8):
            var total = Int(dm.arenas.decls.count())
            var type_decls = List[DeclId]()
            var alias_decls = List[DeclId]()
            var field_decls = List[DeclId]()
            var fn_decls = List[DeclId]()
            var where_decls = List[DeclId]()

            for di in range(total):
                var d = DeclId(UInt32(di))
                ref ent = dm.arenas.decls.get_entry(d)
                if (
                    ent.is_erroneous
                    or ent.source_kind != DeclOriginSource.mojo_source
                ):
                    continue
                if not dm.arenas.decls.has_signature(d):
                    continue
                var k = ent.kind
                if d not in dm.finalized_sig_decls:
                    if (
                        k == DeclKind.struct_decl
                        or k == DeclKind.enum_decl
                        or k == DeclKind.union_decl
                        or k == DeclKind.trait_decl
                        or k == DeclKind.extension_decl
                    ):
                        type_decls.append(d)
                    elif k == DeclKind.alias_decl:
                        alias_decls.append(d)
                    elif k == DeclKind.field_decl:
                        field_decls.append(d)
                    elif k == DeclKind.fn_decl:
                        fn_decls.append(d)
                if d not in dm.finalized_where_decls:
                    if (
                        k == DeclKind.fn_decl
                        or k == DeclKind.struct_decl
                        or k == DeclKind.enum_decl
                        or k == DeclKind.union_decl
                        or k == DeclKind.trait_decl
                        or k == DeclKind.extension_decl
                        or k == DeclKind.alias_decl
                    ):
                        where_decls.append(d)

            if (
                len(type_decls) == 0
                and len(alias_decls) == 0
                and len(field_decls) == 0
                and len(fn_decls) == 0
                and len(where_decls) == 0
            ):
                break

            # Ensure any conformed `mojo_source` traits have bodies & member
            # signatures materialized before Phase 3 witness matching.
            var tr_q = List[DeclId]()
            var tr_seen = Set[DeclId]()
            for ti in range(len(type_decls)):
                var td0 = type_decls[ti]
                if not dm.arenas.decls.has_signature(td0):
                    continue
                var init_confs = dm.arenas.decls.conformance_specs_view(
                    dm.arenas.decls.get_signature(td0).conformances
                )
                for ci in range(len(init_confs)):
                    var tri = init_confs[ci].trait_ref
                    if tri.is_valid() and Int(tri.raw) < Int(
                        dm.arenas.traits.count()
                    ):
                        var ctd = dm.arenas.traits.get(tri).decl
                        if (
                            dm.arenas.decls.is_valid_id(ctd)
                            and ctd not in tr_seen
                        ):
                            tr_seen.add(ctd)
                            tr_q.append(ctd)
            var tqi = 0
            while tqi < len(tr_q):
                var ctd = tr_q[tqi]
                tqi += 1
                var cte = dm.arenas.decls.get_entry(ctd).copy()
                if (
                    cte.is_erroneous
                    or cte.source_kind != DeclOriginSource.mojo_source
                ):
                    continue
                if not dm.arenas.decls.has_signature(ctd):
                    try:
                        _ = dm.resolve_decl_signature(diag, ctd, cte.span)
                    except:
                        pass
                if not dm.arenas.decls.has_body(ctd):
                    try:
                        _ = dm.materialize_decl_body(diag, ctd, cte.span)
                    except:
                        pass
                if dm.arenas.decls.has_body(ctd):
                    var tbd = dm.arenas.decls.get_body(ctd).copy()
                    var tmv = dm.arenas.decls.decl_ids_view(tbd.child_decls)
                    var tml = List[DeclId](capacity=len(tmv))
                    for tmi in range(len(tmv)):
                        tml.append(tmv[tmi])
                    for tmi in range(len(tml)):
                        var tmd = tml[tmi]
                        var tme = dm.arenas.decls.get_entry(tmd).copy()
                        if (
                            not tme.is_erroneous
                            and tme.source_kind == DeclOriginSource.mojo_source
                            and not dm.arenas.decls.has_signature(tmd)
                        ):
                            try:
                                _ = dm.resolve_decl_signature(
                                    diag, tmd, tme.span
                                )
                            except:
                                pass
                        if (
                            tme.kind == DeclKind.fn_decl
                            and tmd not in dm.finalized_sig_decls
                        ):
                            fn_decls.append(tmd)
                            where_decls.append(tmd)
                if dm.arenas.decls.has_signature(ctd):
                    var tconfs = dm.arenas.decls.conformance_specs_view(
                        dm.arenas.decls.get_signature(ctd).conformances
                    )
                    for tci in range(len(tconfs)):
                        var ptri = tconfs[tci].trait_ref
                        if ptri.is_valid() and Int(ptri.raw) < Int(
                            dm.arenas.traits.count()
                        ):
                            var ptd = dm.arenas.traits.get(ptri).decl
                            if (
                                dm.arenas.decls.is_valid_id(ptd)
                                and ptd not in tr_seen
                            ):
                                tr_seen.add(ptd)
                                tr_q.append(ptd)

            # Pass 1: types -> aliases -> fields -> fn arg/ret types
            for i in range(len(type_decls)):
                eval_ctx.budget.steps_used = 0
                _ = Self.finalize_decl_signature(
                    dm,
                    diag,
                    cf_ctx,
                    eval_ctx,
                    type_decls[i],
                    finalize_where=False,
                )
            for i in range(len(alias_decls)):
                eval_ctx.budget.steps_used = 0
                _ = Self.finalize_decl_signature(
                    dm,
                    diag,
                    cf_ctx,
                    eval_ctx,
                    alias_decls[i],
                    finalize_where=False,
                )
            for i in range(len(field_decls)):
                eval_ctx.budget.steps_used = 0
                _ = Self.finalize_decl_signature(
                    dm,
                    diag,
                    cf_ctx,
                    eval_ctx,
                    field_decls[i],
                    finalize_where=False,
                )
            for i in range(len(fn_decls)):
                eval_ctx.budget.steps_used = 0
                _ = Self.finalize_decl_signature(
                    dm,
                    diag,
                    cf_ctx,
                    eval_ctx,
                    fn_decls[i],
                    finalize_where=False,
                )

            # Pass 2: `where` clauses (all structs, aliases, fields & methods ready!)
            for i in range(len(where_decls)):
                eval_ctx.budget.steps_used = 0
                _ = Self.finalize_decl_signature(
                    dm,
                    diag,
                    cf_ctx,
                    eval_ctx,
                    where_decls[i],
                    finalize_where=True,
                )

            if Int(dm.arenas.decls.count()) == total:
                break

    @staticmethod
    def finalize_all_loaded_decls(
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        defines: DefinesTable = DefinesTable(),
        target_triple: String = String(""),
        ffi_policy: ComptimeFFIPolicy = ComptimeFFIPolicy.cli_opt_in_typed,
    ):
        var eval_ctx = EvalContext()
        var cf_ctx = ComptimeCFContext(
            defines.copy(),
            _make_target_descriptor_sf(target_triple),
            ffi_policy=ffi_policy,
        )
        Self.finalize_all_loaded_decls_with_ctx(dm, diag, cf_ctx, eval_ctx)


def materialize_and_finalize_decl_sig(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    decl: DeclId,
    use_site: FileSpan,
    mut eval_ctx: EvalContext,
) raises -> Optional[DiagId]:
    """Resolves a declaration signature with cycle guard and immediately runs
    Phase 2b `SignatureFinalizer` if the declaration is an unfinalized
    `mojo_source` declaration."""
    var err = materialize_decl_with_cycle_guard(
        dm, diag, decl, use_site, eval_ctx
    )
    if err:
        return err
    if (
        dm.arenas.decls.is_valid_id(decl)
        and dm.arenas.decls.get_entry(decl).source_kind
        == DeclOriginSource.mojo_source
        and (
            decl not in dm.finalized_sig_decls
            or decl not in dm.finalized_where_decls
        )
    ):
        var cf_ctx = ComptimeCFContext(
            DefinesTable(),
            TargetDescriptor.host(),
            ffi_policy=ComptimeFFIPolicy.cli_opt_in_typed,
        )
        var prev_steps = eval_ctx.budget.steps_used
        eval_ctx.budget.steps_used = 0
        _ = SignatureFinalizer.finalize_decl_signature(
            dm, diag, cf_ctx, eval_ctx, decl, use_site, finalize_where=True
        )
        eval_ctx.budget.steps_used = prev_steps
    return None


def relower_comptime_cond_pe_eval(
    cond_e: ExprId,
    file_id: FileId,
    ast_idx: UInt32,
    enc_decl: DeclId,
    enc_type: DeclId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut cf_ctx: ComptimeCFContext,
    mut eval_ctx: EvalContext,
    span: FileSpan,
) -> ParamExprId:
    """Lowers a `comptime if` / `comptime assert` condition expression through
    the exact same `eval/` TRP/float comparison lowering as Phase 2b `where`
    clauses so branch assumptions match `where` propositions canonically."""
    var free_syms = Set[UInt32]()
    if dm.arenas.decls.is_valid_id(enc_type) and dm.arenas.decls.has_signature(
        enc_type
    ):
        free_syms.add(StringInterner.SYM_SELF_TYPE)
        var epv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(enc_type).param_decls
        )
        for pi in range(len(epv)):
            if dm.arenas.decls.is_valid_id(epv[pi]):
                var ps = dm.arenas.decls.get_entry(epv[pi]).name_sym
                if ps != 0:
                    free_syms.add(ps)
    if dm.arenas.decls.is_valid_id(enc_decl) and dm.arenas.decls.has_signature(
        enc_decl
    ):
        var fpv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(enc_decl).param_decls
        )
        for pi in range(len(fpv)):
            if dm.arenas.decls.is_valid_id(fpv[pi]):
                var ps = dm.arenas.decls.get_entry(fpv[pi]).name_sym
                if ps != 0:
                    free_syms.add(ps)
    var _sp_cc = diag.begin_spec_scope()
    var res = _relower_where_ast_expr_sf(
        cond_e,
        file_id,
        ast_idx,
        enc_type,
        scope,
        free_syms,
        dm,
        diag,
        eval_ctx,
        cf_ctx,
        span,
    )
    diag.end_spec_scope_rollback(_sp_cc)
    return res[0]
