"""Phase 4 -> Phase 5 sealing boundary & pure read-only Phase 5 query primitives.

`seal_for_phase5` runs ONCE before Phase 5 (with `mut dm`) to pre-materialize:
- reachable decl signatures, bodies, and trait conformances
- well-known stdlib traits, structs, and primitive `TypeId`/`ParamExprId`s
- AST-lowered `comptime assert` / `comptime if` condition `ParamExprId`s + mirrors
- AST-lowered call parameter `OriginId`s and `union` case payload `TypeId`s
- per-function & per-nominal `EvalContext` assumptions (`WhereAssumptionSet`)
- generic `pspan`-substituted struct field & union payload `TypeId`s
- SIMD canonicalizations and conformance cache entries

All downstream `*_const` and `subst_struct_field_type` helpers take
`dm: DeclMaterializer` strictly by **`imm`**, enabling the compile-time proof
that `src/mo_check/lifetimes/*.mojo` never mutates `dm` or `dm.arenas`.
"""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.hash import hash

from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import (
    EvalContext,
    compute_affine_diff_interval,
    compute_expr_interval,
    prove_bool_expr,
    prove_ne_const,
)
from mo_check.eval.comptime_core import Phase4Summary
from mo_check.eval.stage1_fold import ApplyInlinerMemo
from mo_check.ir.decls import (
    ConformanceSpec,
    DeclKind,
    DeclOriginSource,
    TypeConvention,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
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
from mo_check.ir.param_expr import PValue, ParamExprNode, ParamOpCode
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import (
    ConformanceCacheKey,
    ConformanceQueryResult,
    ConformanceSourceKind,
)
from mo_check.ir.types import (
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.loader.bridge_types import unwrap_import_decl_cached
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    unwrap_import_decl,
)
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstCondClause,
    AstExceptClause,
    AstIfArm,
    AstMatchCase,
    AstWithItem,
    FileAstArena,
)

from .infer_core import Phase3Summary, p3_expr_key
from .param_helpers import (
    pre_align_param,
    struct_param_specs_snap,
    subst_mojoc_base_type_params,
)
from .solver_ctx import canonicalize_simd_type_for_unify
from .traits import (
    _is_raw_mlir_type_kind,
    _unwrap_meta_tid,
    check_trait_conformance_sema,
    register_struct_and_injected_conformances,
)


struct SealedAssumptionSpec(Copyable, Movable):
    """Copyable pre-interned assumption equations + propositions for a fn/nominal.
    """

    var eq_pairs: List[Tuple[ParamExprId, ParamExprId]]
    var props: List[ParamExprId]

    def __init__(out self):
        self.eq_pairs = List[Tuple[ParamExprId, ParamExprId]]()
        self.props = List[ParamExprId]()

    def __init__(out self, *, copy: Self):
        self.eq_pairs = copy.eq_pairs.copy()
        self.props = copy.props.copy()

    def apply_to(self, mut eval_ctx: EvalContext, dm: DeclMaterializer):
        for i in range(len(self.eq_pairs)):
            eval_ctx.assumptions.union_eq_in(
                dm.arenas.param_exprs, self.eq_pairs[i][0], self.eq_pairs[i][1]
            )
        for i in range(len(self.props)):
            eval_ctx.assumptions.push_cond_assumptions(
                self.props[i], dm.arenas.param_exprs, dm.arenas.traits, False
            )


struct Phase5SealedData(Copyable, Movable):
    """Immutable pre-materialized Phase 5 data produced by `seal_for_phase5`."""

    var std_trait_types: Dict[StdSymbolKind, TypeId]
    var std_struct_decls: Dict[StdSymbolKind, DeclId]
    var std_error_tid: TypeId
    var std_mlir_type_tid: TypeId
    var type_type_tid: TypeId
    var mlir_index_tid: TypeId
    var bool_true_pe: ParamExprId
    var ast_param_exprs: Dict[UInt64, ParamExprId]
    var ast_origins: Dict[UInt64, OriginId]
    var ast_resolved_types: Dict[UInt64, TypeId]
    var prop_mirrors: Dict[UInt64, List[ParamExprId]]
    var fn_assumption_specs: Dict[DeclId, SealedAssumptionSpec]
    var fn_eval_ctx_versions: Dict[DeclId, UInt64]
    var nominal_assumption_specs: Dict[DeclId, SealedAssumptionSpec]
    var subst_field_types: Dict[UInt64, TypeId]
    var canon_simd_types: Dict[TypeId, TypeId]
    var deinit_failing_constraints: Dict[TypeId, SliceSpan]
    var ctx_conformance_verdicts: Dict[UInt64, TriBool]
    var sealed: Bool

    def __init__(out self):
        self.std_trait_types = Dict[StdSymbolKind, TypeId]()
        self.std_struct_decls = Dict[StdSymbolKind, DeclId]()
        self.std_error_tid = TypeId.INVALID
        self.std_mlir_type_tid = TypeId.INVALID
        self.type_type_tid = TypeId.INVALID
        self.mlir_index_tid = TypeId.INVALID
        self.bool_true_pe = ParamExprId.INVALID
        self.ast_param_exprs = Dict[UInt64, ParamExprId]()
        self.ast_origins = Dict[UInt64, OriginId]()
        self.ast_resolved_types = Dict[UInt64, TypeId]()
        self.prop_mirrors = Dict[UInt64, List[ParamExprId]]()
        self.fn_assumption_specs = Dict[DeclId, SealedAssumptionSpec]()
        self.fn_eval_ctx_versions = Dict[DeclId, UInt64]()
        self.nominal_assumption_specs = Dict[DeclId, SealedAssumptionSpec]()
        self.subst_field_types = Dict[UInt64, TypeId]()
        self.canon_simd_types = Dict[TypeId, TypeId]()
        self.deinit_failing_constraints = Dict[TypeId, SliceSpan]()
        self.ctx_conformance_verdicts = Dict[UInt64, TriBool]()
        self.sealed = False

    def __init__(out self, *, copy: Self):
        self.std_trait_types = copy.std_trait_types.copy()
        self.std_struct_decls = copy.std_struct_decls.copy()
        self.std_error_tid = copy.std_error_tid
        self.std_mlir_type_tid = copy.std_mlir_type_tid
        self.type_type_tid = copy.type_type_tid
        self.mlir_index_tid = copy.mlir_index_tid
        self.bool_true_pe = copy.bool_true_pe
        self.ast_param_exprs = copy.ast_param_exprs.copy()
        self.ast_origins = copy.ast_origins.copy()
        self.ast_resolved_types = copy.ast_resolved_types.copy()
        self.prop_mirrors = copy.prop_mirrors.copy()
        self.fn_assumption_specs = copy.fn_assumption_specs.copy()
        self.fn_eval_ctx_versions = copy.fn_eval_ctx_versions.copy()
        self.nominal_assumption_specs = copy.nominal_assumption_specs.copy()
        self.subst_field_types = copy.subst_field_types.copy()
        self.canon_simd_types = copy.canon_simd_types.copy()
        self.deinit_failing_constraints = copy.deinit_failing_constraints.copy()
        self.ctx_conformance_verdicts = copy.ctx_conformance_verdicts.copy()
        self.sealed = copy.sealed

    def apply_fn_assumptions(
        self, fn_decl: DeclId, dm: DeclMaterializer, mut eval_ctx: EvalContext
    ) -> Bool:
        if case .some(spec) = self.fn_assumption_specs.find(fn_decl):
            spec.apply_to(eval_ctx, dm)
            return True
        if case .some(nspec) = self.nominal_assumption_specs.find(fn_decl):
            nspec.apply_to(eval_ctx, dm)
            return True
        return False


def _canon_tid_p5(dm: DeclMaterializer, tid: TypeId) -> TypeId:
    var nt = Int(dm.arenas.types.count())
    if not tid.is_valid() or Int(tid.raw) >= nt:
        return TypeId.INVALID
    var ct = dm.arenas.types.resolve_canonical(tid)
    return ct if ct.is_valid() and Int(ct.raw) < nt else TypeId.INVALID


def _ctx_conf_key(
    enc_decl: DeclId, target_tid: TypeId, trait_tid: TypeId
) -> UInt64:
    var h = hash(enc_decl.raw)
    h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(target_tid.raw)
    h = (h * 0x94D0_49BB_1331_11EB) ^ hash(trait_tid.raw)
    return h


def _eval_ctx_fact_sig(eval_ctx: EvalContext) -> UInt64:
    """Stable fingerprint of the active assumptions in `eval_ctx` that is
    invariant across empty `push_assumption_scope`/`pop_assumption_scope` pairs.
    """
    ref a = eval_ctx.assumptions
    var h = UInt64(len(a.raw_facts))
    h = (h * 0xBF58_476D_1CE4_E5B9) ^ UInt64(len(a.negated_raw_facts))
    h = (h * 0x94D0_49BB_1331_11EB) ^ UInt64(len(a.negated_eq_pairs))
    h = (h * 0xBF58_476D_1CE4_E5B9) ^ UInt64(len(a.eq_undo))
    h = (h * 0x94D0_49BB_1331_11EB) ^ UInt64(len(a.trait_undo))
    h = (h * 0xBF58_476D_1CE4_E5B9) ^ UInt64(len(a.neg_trait_undo))
    h = (h * 0x94D0_49BB_1331_11EB) ^ UInt64(len(a.int_undo))
    h = (h * 0xBF58_476D_1CE4_E5B9) ^ UInt64(len(a.bool_undo))
    return h


def _unwrap_pe_to_type_const(
    dm: DeclMaterializer, pe: ParamExprId, depth: Int = 0
) -> TypeId:
    if (
        depth > 8
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return TypeId.INVALID
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.type_val(t)) | .value(.singleton_val(t)) | .type_param(
            t, _
        ):
            return _canon_tid_p5(dm, t)
        case .value(.symbolic_param_expr(inner)) | .upcast(
            inner, _
        ) | .downcast(inner, _) | .unpacked(inner):
            return _unwrap_pe_to_type_const(dm, inner, depth + 1)
        case .param_decl_ref(pd, _):
            return dm.arenas.types.find_interned(TypeKind.param_decl_type(pd))
        case .param_index_ref(d, idx, _):
            return dm.arenas.types.find_interned(
                TypeKind.param_index_type(d, idx)
            )
        case _:
            return TypeId.INVALID


def _unwrap_pe_to_type_mut(
    mut dm: DeclMaterializer, pe: ParamExprId, depth: Int = 0
) -> TypeId:
    if (
        depth > 8
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return TypeId.INVALID
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.type_val(t)) | .value(.singleton_val(t)) | .type_param(
            t, _
        ):
            return _canon_tid_p5(dm, t)
        case .value(.symbolic_param_expr(inner)) | .upcast(
            inner, _
        ) | .downcast(inner, _) | .unpacked(inner):
            return _unwrap_pe_to_type_mut(dm, inner, depth + 1)
        case .param_decl_ref(pd, _):
            return dm.arenas.types.intern(TypeKind.param_decl_type(pd))
        case .param_index_ref(d, idx, _):
            return dm.arenas.types.intern(TypeKind.param_index_type(d, idx))
        case _:
            return TypeId.INVALID


def _collect_pe_types_into(
    mut dm: DeclMaterializer,
    pe: ParamExprId,
    mut work_tids: List[TypeId],
    depth: Int = 0,
):
    if (
        depth > 8
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.type_val(t)) | .value(.singleton_val(t)) | .type_param(
            t, _
        ):
            var ct = _canon_tid_p5(dm, t)
            if ct.is_valid():
                work_tids.append(ct)
        case .value(.symbolic_param_expr(inner)) | .upcast(
            inner, _
        ) | .downcast(inner, _) | .unpacked(inner):
            _collect_pe_types_into(dm, inner, work_tids, depth + 1)
        case .value(.param_list_val(_, args_sp)):
            var av = dm.arenas.param_exprs.args_view(args_sp)
            var ac = List[ParamExprId](capacity=len(av))
            for i in range(len(av)):
                ac.append(av[i])
            for i in range(len(ac)):
                _collect_pe_types_into(dm, ac[i], work_tids, depth + 1)
        case .value(.struct_val(sv_tid, sv_fsp)):
            var ct = _canon_tid_p5(dm, sv_tid)
            if ct.is_valid():
                work_tids.append(ct)
            var fv = dm.arenas.param_exprs.args_view(sv_fsp)
            var fc = List[ParamExprId](capacity=len(fv))
            for i in range(len(fv)):
                fc.append(fv[i])
            for i in range(len(fc)):
                _collect_pe_types_into(dm, fc[i], work_tids, depth + 1)
        case .param_decl_ref(pd, _):
            work_tids.append(
                dm.arenas.types.intern(TypeKind.param_decl_type(pd))
            )
        case .param_index_ref(d, idx, _):
            work_tids.append(
                dm.arenas.types.intern(TypeKind.param_index_type(d, idx))
            )
        case _:
            pass


def _align_struct_param_bindings_const(
    dm: DeclMaterializer, sd: DeclId, pspan: SliceSpan
) -> Tuple[List[DeclId], List[ParamExprId]]:
    """Aligns `sd`'s `param_decls` against `pspan` (skipping leading `infer_only`
    slots when `len(pspan) < len(param_decls)`).
    """
    var out_pds = List[DeclId]()
    var out_pes = List[ParamExprId]()
    if (
        pspan.is_empty()
        or not dm.arenas.decls.is_valid_id(sd)
        or not dm.arenas.decls.has_signature(sd)
    ):
        return (out_pds^, out_pes^)
    var pdv = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(sd).param_decls
    )
    var pv = dm.arenas.types.param_slice_view(pspan)
    var n_pd = len(pdv)
    var n_pv = len(pv)
    if n_pv == 0:
        return (out_pds^, out_pes^)
    if n_pd == 0:
        for i in range(n_pv):
            out_pds.append(DeclId.INVALID)
            out_pes.append(pv[i])
        return (out_pds^, out_pes^)
    if n_pv >= n_pd:
        for i in range(n_pv):
            out_pds.append(pdv[i] if i < n_pd else DeclId.INVALID)
            out_pes.append(pv[i])
        return (out_pds^, out_pes^)
    # `n_pv < n_pd`: check if leading `infer_only` slots were omitted
    var sp_span = dm.arenas.decls.get_param_specs(sd)
    if not sp_span.is_empty():
        var spv = dm.arenas.types.fn_param_slice_view(sp_span)
        if len(spv) == n_pd and spv[0].passing == PassingKind.infer_only:
            var exp_idxs = List[Int]()
            for i in range(n_pd):
                if spv[i].passing != PassingKind.infer_only:
                    exp_idxs.append(i)
            if len(exp_idxs) >= n_pv:
                for i in range(n_pd):
                    out_pds.append(pdv[i])
                    out_pes.append(ParamExprId.INVALID)
                for j in range(n_pv):
                    out_pes[exp_idxs[j]] = pv[j]
                return (out_pds^, out_pes^)
    for i in range(n_pd):
        out_pds.append(pdv[i])
        out_pes.append(pv[i] if i < n_pv else ParamExprId.INVALID)
    return (out_pds^, out_pes^)


def _subst_pe_in_struct_mut(
    pe: ParamExprId,
    pds: List[DeclId],
    pes: List[ParamExprId],
    sd: DeclId,
    pspan: SliceSpan,
    mut dm: DeclMaterializer,
    depth: Int,
) -> ParamExprId:
    if (
        depth > 12
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return pe
    var pnode = dm.arenas.param_exprs.nodes[Int(pe.raw)]
    match pnode:
        case .param_decl_ref(pd, _):
            for i in range(min(len(pds), len(pes))):
                if pds[i] == pd and pes[i].is_valid():
                    return pes[i]
            return pe
        case .param_index_ref(d, idx, _):
            if d == 0 and Int(idx) < len(pes) and pes[Int(idx)].is_valid():
                return pes[Int(idx)]
            return pe
        case .value(.type_val(t)):
            var nt = subst_struct_field_type_mut(t, sd, pspan, dm, depth + 1)
            if nt != t and nt.is_valid():
                return dm.arenas.param_exprs.make_type(nt)
            return pe
        case .value(.singleton_val(t)):
            var nt = subst_struct_field_type_mut(t, sd, pspan, dm, depth + 1)
            if nt != t and nt.is_valid():
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.singleton_val(nt))
                )
            return pe
        case .type_param(t, meta):
            var nt = subst_struct_field_type_mut(t, sd, pspan, dm, depth + 1)
            if nt != t and nt.is_valid():
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.type_param(nt, meta)
                )
            return pe
        case .value(.symbolic_param_expr(inner)):
            var ni = _subst_pe_in_struct_mut(
                inner, pds, pes, sd, pspan, dm, depth + 1
            )
            if ni != inner:
                return ni
            return pe
        case .upcast(inner, tr):
            var ni = _subst_pe_in_struct_mut(
                inner, pds, pes, sd, pspan, dm, depth + 1
            )
            if ni != inner:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.upcast(ni, tr)
                )
            return pe
        case .downcast(inner, tr):
            var ni = _subst_pe_in_struct_mut(
                inner, pds, pes, sd, pspan, dm, depth + 1
            )
            if ni != inner:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.downcast(ni, tr)
                )
            return pe
        case _:
            return pe


def subst_struct_field_type_mut(
    ftid: TypeId,
    sd_raw: DeclId,
    pspan: SliceSpan,
    mut dm: DeclMaterializer,
    depth: Int = 0,
) -> TypeId:
    """Mutating `pspan` substitution (used during `seal_for_phase5`) mapping
    BOTH `ParamDeclRef`/`param_decl_type` AND `ParamIndexRef(0, i)`/`param_index_type(0, i)`
    to `pspan[i]`, recursively substituting compound struct/tuple/ref/meta/projection types.
    """
    if pspan.is_empty() or not ftid.is_valid() or depth > 12:
        return ftid
    var sd = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, sd_raw
    )
    var ft = _canon_tid_p5(dm, ftid)
    if not ft.is_valid() or dm.arenas.types.is_error_type(ft):
        return ftid
    var aligned = _align_struct_param_bindings_const(dm, sd, pspan)
    var pds = aligned[0].copy()
    var pes = aligned[1].copy()
    if len(pes) == 0:
        return ft

    var tk = dm.arenas.types.get(ft).kind
    match tk:
        case .param_decl_type(pd):
            if dm.arenas.decls.is_valid_id(pd):
                var pd_nm = dm.arenas.interner.resolve_ref(
                    dm.arenas.decls.get_entry(pd).name_sym
                )
                if pd_nm == "Self" or pd_nm == "_Self":
                    return dm.arenas.types.intern(
                        TypeKind.struct_type(sd, pspan)
                    )
            for i in range(min(len(pds), len(pes))):
                if pds[i] == pd and pes[i].is_valid():
                    var res_t = _unwrap_pe_to_type_mut(dm, pes[i])
                    if res_t.is_valid():
                        return res_t
            return ft
        case .param_index_type(d, idx):
            if d == 0 and Int(idx) < len(pes) and pes[Int(idx)].is_valid():
                var res_t = _unwrap_pe_to_type_mut(dm, pes[Int(idx)])
                if res_t.is_valid():
                    return res_t
            return ft
        case .type_projection(tp_base, tp_md, tp_pe):
            var tp_mdu = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, tp_md
            )
            for i in range(min(len(pds), len(pes))):
                if (pds[i] == tp_md or pds[i] == tp_mdu) and pes[i].is_valid():
                    var res_t = _unwrap_pe_to_type_mut(dm, pes[i])
                    if res_t.is_valid():
                        return res_t
            var nbase = subst_struct_field_type_mut(
                tp_base, sd, pspan, dm, depth + 1
            )
            var npe = _subst_pe_in_struct_mut(
                tp_pe, pds, pes, sd, pspan, dm, depth + 1
            )
            if nbase != tp_base or npe != tp_pe:
                return dm.arenas.types.intern(
                    TypeKind.type_projection(nbase, tp_md, npe)
                )
            return ft
        case .struct_type(inner_sd, inner_psp):
            if inner_psp.is_empty():
                return ft
            var ipv_v = dm.arenas.types.param_slice_view(inner_psp)
            var ipv = List[ParamExprId](capacity=len(ipv_v))
            for i in range(len(ipv_v)):
                ipv.append(ipv_v[i])
            var new_args = List[ParamExprId](capacity=len(ipv))
            var changed = False
            for i in range(len(ipv)):
                var old_a = ipv[i]
                var new_a = _subst_pe_in_struct_mut(
                    old_a, pds, pes, sd, pspan, dm, depth + 1
                )
                if new_a != old_a:
                    changed = True
                new_args.append(new_a)
            if not changed:
                return ft
            var new_sp = dm.arenas.types.intern_param_slice(ImmSpan(new_args))
            return dm.arenas.types.intern(
                TypeKind.struct_type(inner_sd, new_sp)
            )
        case .tuple_type(espan):
            var ev_v = dm.arenas.types.type_slice_view(espan)
            var ev = List[TypeId](capacity=len(ev_v))
            for i in range(len(ev_v)):
                ev.append(ev_v[i])
            var new_es = List[TypeId](capacity=len(ev))
            var changed = False
            for i in range(len(ev)):
                var old_e = ev[i]
                var new_e = subst_struct_field_type_mut(
                    old_e, sd, pspan, dm, depth + 1
                )
                if new_e != old_e:
                    changed = True
                new_es.append(new_e)
            if not changed:
                return ft
            var new_sp = dm.arenas.types.intern_type_slice(ImmSpan(new_es))
            return dm.arenas.types.intern(TypeKind.tuple_type(new_sp))
        case .ref_type(inner_t, orig, is_mut):
            var nt = subst_struct_field_type_mut(
                inner_t, sd, pspan, dm, depth + 1
            )
            if nt != inner_t and nt.is_valid():
                return dm.arenas.types.intern(
                    TypeKind.ref_type(nt, orig, is_mut)
                )
            return ft
        case .meta_type(inner_t):
            var nt = subst_struct_field_type_mut(
                inner_t, sd, pspan, dm, depth + 1
            )
            if nt != inner_t and nt.is_valid():
                return dm.arenas.types.intern(TypeKind.meta_type(nt))
            return ft
        case _:
            return ft


def _subst_pe_in_struct_const(
    pe: ParamExprId,
    pds: List[DeclId],
    pes: List[ParamExprId],
    sd: DeclId,
    pspan: SliceSpan,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    depth: Int,
) -> ParamExprId:
    if (
        depth > 12
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return pe
    var pnode = dm.arenas.param_exprs.nodes[Int(pe.raw)]
    match pnode:
        case .param_decl_ref(pd, _):
            for i in range(min(len(pds), len(pes))):
                if pds[i] == pd and pes[i].is_valid():
                    return pes[i]
            return pe
        case .param_index_ref(d, idx, _):
            if d == 0 and Int(idx) < len(pes) and pes[Int(idx)].is_valid():
                return pes[Int(idx)]
            return pe
        case .value(.type_val(t)):
            var nt = subst_struct_field_type(
                t, sd, pspan, dm, sealed, TypeId.INVALID, depth + 1
            )
            if nt != t and nt.is_valid():
                var found = dm.arenas.param_exprs.find_type(nt)
                if found.is_valid():
                    return found
            return pe
        case .value(.singleton_val(t)):
            var nt = subst_struct_field_type(
                t, sd, pspan, dm, sealed, TypeId.INVALID, depth + 1
            )
            if nt != t and nt.is_valid():
                var found = dm.arenas.param_exprs.find_interned(
                    ParamExprNode.value(PValue.singleton_val(nt))
                )
                if found.is_valid():
                    return found
            return pe
        case .type_param(t, meta):
            var nt = subst_struct_field_type(
                t, sd, pspan, dm, sealed, TypeId.INVALID, depth + 1
            )
            if nt != t and nt.is_valid():
                var found = dm.arenas.param_exprs.find_interned(
                    ParamExprNode.type_param(nt, meta)
                )
                if found.is_valid():
                    return found
                var ft_pe = dm.arenas.param_exprs.find_type(nt)
                if ft_pe.is_valid():
                    return ft_pe
            return pe
        case .value(.symbolic_param_expr(inner)):
            var ni = _subst_pe_in_struct_const(
                inner, pds, pes, sd, pspan, dm, sealed, depth + 1
            )
            if ni != inner:
                return ni
            return pe
        case _:
            return pe


def subst_struct_field_type(
    ftid: TypeId,
    sd_raw: DeclId,
    pspan: SliceSpan,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    struct_tid: TypeId = TypeId.INVALID,
    depth: Int = 0,
) -> TypeId:
    """Shared pure read-only `pspan` substitution mapping BOTH `ParamDeclRef`
    and `ParamIndexRef(0, i) -> pspan[i]` across `value_sema_layout`,
    `lifecycle`, `match_space`, and `sum_types` (`dm` strictly `imm`).
    """
    if pspan.is_empty() or not ftid.is_valid() or depth > 12:
        return ftid
    var ft = _canon_tid_p5(dm, ftid)
    if not ft.is_valid() or dm.arenas.types.is_error_type(ft):
        return ftid
    if struct_tid.is_valid():
        var skey = (UInt64(struct_tid.raw) << 32) | UInt64(ft.raw)
        if case .some(cached) = sealed.subst_field_types.find(skey):
            return cached
        var skey_raw = (UInt64(struct_tid.raw) << 32) | UInt64(ftid.raw)
        if case .some(cached_raw) = sealed.subst_field_types.find(skey_raw):
            return cached_raw

    var sd = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, sd_raw
    )
    var aligned = _align_struct_param_bindings_const(dm, sd, pspan)
    var pds = aligned[0].copy()
    var pes = aligned[1].copy()
    if len(pes) == 0:
        return ft

    var tk = dm.arenas.types.get(ft).kind
    match tk:
        case .param_decl_type(pd):
            if dm.arenas.decls.is_valid_id(pd):
                var pd_nm = dm.arenas.interner.resolve_ref(
                    dm.arenas.decls.get_entry(pd).name_sym
                )
                if pd_nm == "Self" or pd_nm == "_Self":
                    if struct_tid.is_valid():
                        return struct_tid
                    var found_self = dm.arenas.types.find_interned(
                        TypeKind.struct_type(sd, pspan)
                    )
                    if found_self.is_valid():
                        return found_self
            for i in range(min(len(pds), len(pes))):
                if pds[i] == pd and pes[i].is_valid():
                    var res_t = _unwrap_pe_to_type_const(dm, pes[i])
                    if res_t.is_valid():
                        return res_t
            return ft
        case .param_index_type(d, idx):
            if d == 0 and Int(idx) < len(pes) and pes[Int(idx)].is_valid():
                var res_t = _unwrap_pe_to_type_const(dm, pes[Int(idx)])
                if res_t.is_valid():
                    return res_t
            return ft
        case .type_projection(tp_base, tp_md, tp_pe):
            var tp_mdu = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, tp_md
            )
            for i in range(min(len(pds), len(pes))):
                if (pds[i] == tp_md or pds[i] == tp_mdu) and pes[i].is_valid():
                    var res_t = _unwrap_pe_to_type_const(dm, pes[i])
                    if res_t.is_valid():
                        return res_t
            var nbase = subst_struct_field_type(
                tp_base, sd, pspan, dm, sealed, TypeId.INVALID, depth + 1
            )
            var npe = _subst_pe_in_struct_const(
                tp_pe, pds, pes, sd, pspan, dm, sealed, depth + 1
            )
            if nbase != tp_base or npe != tp_pe:
                var found_tp = dm.arenas.types.find_interned(
                    TypeKind.type_projection(nbase, tp_md, npe)
                )
                if found_tp.is_valid():
                    return found_tp
            return ft
        case .struct_type(inner_sd, inner_psp):
            if inner_psp.is_empty():
                return ft
            var ipv = dm.arenas.types.param_slice_view(inner_psp)
            var new_args = List[ParamExprId](capacity=len(ipv))
            var changed = False
            for i in range(len(ipv)):
                var old_a = ipv[i]
                var new_a = _subst_pe_in_struct_const(
                    old_a, pds, pes, sd, pspan, dm, sealed, depth + 1
                )
                if new_a != old_a:
                    changed = True
                new_args.append(new_a)
            if not changed:
                return ft
            if case .some(new_sp) = dm.arenas.types.find_param_slice(
                ImmSpan(new_args)
            ):
                var found_st = dm.arenas.types.find_interned(
                    TypeKind.struct_type(inner_sd, new_sp)
                )
                if found_st.is_valid():
                    return found_st
            return ft
        case .tuple_type(espan):
            var ev = dm.arenas.types.type_slice_view(espan)
            var new_es = List[TypeId](capacity=len(ev))
            var changed = False
            for i in range(len(ev)):
                var old_e = ev[i]
                var new_e = subst_struct_field_type(
                    old_e, sd, pspan, dm, sealed, TypeId.INVALID, depth + 1
                )
                if new_e != old_e:
                    changed = True
                new_es.append(new_e)
            if not changed:
                return ft
            if case .some(new_sp) = dm.arenas.types.find_type_slice(
                ImmSpan(new_es)
            ):
                var found_tu = dm.arenas.types.find_interned(
                    TypeKind.tuple_type(new_sp)
                )
                if found_tu.is_valid():
                    return found_tu
            return ft
        case .ref_type(inner_t, orig, is_mut):
            var nt = subst_struct_field_type(
                inner_t, sd, pspan, dm, sealed, TypeId.INVALID, depth + 1
            )
            if nt != inner_t and nt.is_valid():
                var found_r = dm.arenas.types.find_interned(
                    TypeKind.ref_type(nt, orig, is_mut)
                )
                if found_r.is_valid():
                    return found_r
            return ft
        case .meta_type(inner_t):
            var nt = subst_struct_field_type(
                inner_t, sd, pspan, dm, sealed, TypeId.INVALID, depth + 1
            )
            if nt != inner_t and nt.is_valid():
                var found_m = dm.arenas.types.find_interned(
                    TypeKind.meta_type(nt)
                )
                if found_m.is_valid():
                    return found_m
            return ft
        case _:
            return ft


def subst_type_with_base_const(
    tid: TypeId,
    base_tid: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
) -> TypeId:
    """Read-only replacement for `subst_mojoc_base_type_params`: unwraps `base_tid`
    to `struct_type(sd, pspan)` and delegates to `subst_struct_field_type`.
    """
    if not tid.is_valid() or not base_tid.is_valid():
        return tid
    var bt = _canon_tid_p5(dm, base_tid)
    for _ in range(8):
        if not bt.is_valid():
            return tid
        match dm.arenas.types.get(bt).kind:
            case .ref_type(bi, _, _) | .meta_type(bi) | .generator_type(
                _, bi, _
            ):
                bt = _canon_tid_p5(dm, bi)
            case _:
                break
    if not bt.is_valid():
        return tid
    if case .struct_type(sd, pspan) = dm.arenas.types.get(bt).kind:
        return subst_struct_field_type(tid, sd, pspan, dm, sealed, bt)
    return tid


def subst_optional_elem_type(
    sd: DeclId,
    pspan: SliceSpan,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
) -> TypeId:
    """Extracts the substituted payload element `TypeId` `T` of `Optional[T]`.
    """
    _ = sealed
    if pspan.is_empty():
        return TypeId.INVALID
    var pv = dm.arenas.types.param_slice_view(pspan)
    for i in range(len(pv)):
        var t = _unwrap_pe_to_type_const(dm, pv[i])
        if t.is_valid():
            return t
    var aligned = _align_struct_param_bindings_const(dm, sd, pspan)
    for i in range(len(aligned[1])):
        var t2 = _unwrap_pe_to_type_const(dm, aligned[1][i])
        if t2.is_valid():
            return t2
    return TypeId.INVALID


def _find_interned_trait_type_for_decl_const(
    dm: DeclMaterializer, hd: DeclId
) -> Optional[TypeId]:
    for ti in range(Int(dm.arenas.traits.count())):
        var tref = TraitRefId(UInt32(ti))
        if (
            not dm.arenas.traits.get(tref).is_closure_trait
            and unwrap_import_decl_cached(
                dm.arenas.decls,
                dm.import_resolved_target,
                dm.arenas.traits.get(tref).decl,
            )
            == hd
        ):
            var found = dm.arenas.types.find_interned(TypeKind.trait_type(tref))
            if found.is_valid():
                return found
    return None


def lookup_std_trait_type_const(
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    kind: StdSymbolKind,
) -> Optional[TypeId]:
    """Pure read-only lookup of a stdlib trait `TypeId` (`Deinitable`, `Movable`, etc.).
    """
    if case .some(tid) = sealed.std_trait_types.find(kind):
        if tid.is_valid():
            return tid
    # Read-only fallback when invoked from standalone unit tests without `seal_for_phase5`
    var pd = dm.arenas.std_symbols.primary_decl_for_kind(kind)
    if (
        dm.arenas.decls.is_valid_id(pd)
        and dm.arenas.decls.get_entry(pd).kind == DeclKind.trait_decl
    ):
        var f_pd = _find_interned_trait_type_for_decl_const(dm, pd)
        if f_pd:
            return f_pd
    var cname = StdSymbols.canonical_name(kind)
    if case .some(sym) = dm.arenas.interner.lookup(cname):
        var scopes_to_try = List[ScopeId]()
        if dm._prelude_scope.is_valid():
            scopes_to_try.append(dm._prelude_scope)
        if dm.pg.top_level_scope.is_valid():
            scopes_to_try.append(dm.pg.top_level_scope)
        for si in range(len(scopes_to_try)):
            var hits = dm.arenas.scopes.lookup_lexical(scopes_to_try[si], sym)
            for hi in range(len(hits)):
                var hd = unwrap_import_decl_cached(
                    dm.arenas.decls, dm.import_resolved_target, hits[hi]
                )
                if (
                    dm.arenas.decls.is_valid_id(hd)
                    and dm.is_std_package_decl(hd)
                    and dm.arenas.decls.get_entry(hd).kind
                    == DeclKind.trait_decl
                ):
                    var f_hd = _find_interned_trait_type_for_decl_const(dm, hd)
                    if f_hd:
                        return f_hd
    return None


def lookup_std_struct_decl_const(
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    kind: StdSymbolKind,
) -> Optional[DeclId]:
    """Pure read-only lookup of a stdlib struct `DeclId` (`Tuple`, `Optional`, etc.).
    """
    if case .some(sd) = sealed.std_struct_decls.find(kind):
        if sd.is_valid():
            return sd
    var pd = dm.arenas.std_symbols.primary_decl_for_kind(kind)
    if (
        dm.arenas.decls.is_valid_id(pd)
        and dm.arenas.decls.get_entry(pd).kind == DeclKind.struct_decl
    ):
        return pd
    var cname = StdSymbols.canonical_name(kind)
    if case .some(sym) = dm.arenas.interner.lookup(cname):
        var scopes_to_try = List[ScopeId]()
        if dm._prelude_scope.is_valid():
            scopes_to_try.append(dm._prelude_scope)
        if dm.pg.top_level_scope.is_valid():
            scopes_to_try.append(dm.pg.top_level_scope)
        for si in range(len(scopes_to_try)):
            var hits = dm.arenas.scopes.lookup_lexical(scopes_to_try[si], sym)
            for hi in range(len(hits)):
                var hd = unwrap_import_decl_cached(
                    dm.arenas.decls, dm.import_resolved_target, hits[hi]
                )
                if (
                    dm.arenas.decls.is_valid_id(hd)
                    and dm.is_std_package_decl(hd)
                    and dm.arenas.decls.get_entry(hd).kind
                    == DeclKind.struct_decl
                ):
                    return hd
    return None


def normalize_default_error_type_const(
    tid: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
) -> TypeId:
    """Pure read-only equivalent of `normalize_default_error_type`."""
    var ct = _canon_tid_p5(dm, tid)
    if not ct.is_valid():
        return tid
    if case .mlir_deferred_type(esym) = dm.arenas.types.get(ct).kind:
        if (
            StdSymbols.classify_sym(esym, dm.arenas.interner)[0]
            == StdSymbolKind.error
        ):
            if sealed.std_error_tid.is_valid():
                return sealed.std_error_tid
            if case .some(ed) = lookup_std_struct_decl_const(
                dm, sealed, StdSymbolKind.error
            ):
                var found = dm.arenas.types.find_interned(
                    TypeKind.struct_type(ed, SliceSpan.EMPTY)
                )
                if found.is_valid():
                    return found
    return tid


def canonicalize_simd_type_const(
    dm: DeclMaterializer,
    tid: TypeId,
    sealed: Phase5SealedData,
) -> TypeId:
    """Pure read-only SIMD canonicalization backed by `sealed.canon_simd_types`.
    """
    if not tid.is_valid():
        return tid
    if case .some(cached) = sealed.canon_simd_types.find(tid):
        return cached
    var ct = _canon_tid_p5(dm, tid)
    if not ct.is_valid():
        return tid
    if case .some(cached2) = sealed.canon_simd_types.find(ct):
        return cached2
    if case .generator_type(_, gb_simd, _) = dm.arenas.types.get(ct).kind:
        var gbc = _canon_tid_p5(dm, gb_simd)
        if gbc.is_valid():
            if case .some(cached3) = sealed.canon_simd_types.find(gbc):
                return cached3
            match dm.arenas.types.get(gbc).kind:
                case .struct_type(_, _) | .simd_type(_, _):
                    return gbc
                case _:
                    pass
    return ct


def _trait_ref_implies_target_const(
    dm: DeclMaterializer,
    src_tr: TraitRefId,
    target_tr: TraitRefId,
) -> Bool:
    """Pure read-only trait inheritance check over `TraitRefArena`."""
    if not src_tr.is_valid() or not target_tr.is_valid():
        return False
    if src_tr == target_tr:
        return True
    var n_tr = Int(dm.arenas.traits.count())
    if Int(src_tr.raw) >= n_tr or Int(target_tr.raw) >= n_tr:
        return False
    var tgt_node = dm.arenas.traits.get(target_tr).copy()
    var tgt_d = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, tgt_node.decl
    )
    if (
        not tgt_node.is_closure_trait
        and dm.arenas.decls.is_valid_id(tgt_d)
        and dm.is_std_package_decl(tgt_d)
        and dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
            tgt_d,
            dm.arenas.decls,
            dm.arenas.interner,
            StdSymbols.TRAIT_BIT_ANY_TYPE,
        )
    ):
        return True
    var src_node = dm.arenas.traits.get(src_tr).copy()
    var src_d = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, src_node.decl
    )
    if (
        not src_node.is_closure_trait
        and not tgt_node.is_closure_trait
        and dm.arenas.decls.is_valid_id(src_d)
        and src_d == tgt_d
    ):
        return True
    var work: List[TraitRefId] = [src_tr]
    var seen = Set[TraitRefId]()
    while len(work) > 0:
        var cur = work.pop()
        if not cur.is_valid() or Int(cur.raw) >= n_tr or cur in seen:
            continue
        seen.add(cur)
        if cur == target_tr:
            return True
        var cn = dm.arenas.traits.get(cur).copy()
        var cd = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, cn.decl
        )
        if (
            not cn.is_closure_trait
            and not tgt_node.is_closure_trait
            and dm.arenas.decls.is_valid_id(cd)
            and cd == tgt_d
        ):
            return True
        var ancs = dm.arenas.traits.snapshot_canonical_ancestors(cur)
        for ai in range(len(ancs)):
            work.append(ancs[ai])
        if dm.arenas.decls.is_valid_id(cd) and dm.arenas.decls.has_signature(
            cd
        ):
            var cs_v = dm.arenas.decls.conformance_specs_view(
                dm.arenas.decls.get_signature(cd).conformances
            )
            for si in range(len(cs_v)):
                if not cs_v[si].is_negated and cs_v[si].trait_ref.is_valid():
                    work.append(cs_v[si].trait_ref)
    return False


def _eval_cond_conformance_const(
    cond_prop: ParamExprId,
    target_decl: DeclId,
    pds: List[DeclId],
    pes: List[ParamExprId],
    dm: DeclMaterializer,
    mut eval_ctx: EvalContext,
    sealed: Phase5SealedData,
    enc_decl: DeclId,
    depth: Int,
) -> TriBool:
    """Pure read-only evaluator for conditional trait conformance propositions
    (e.g. `where conforms_to(T, Deinitable)`, `where N > 0`, `and`/`or`/`not`)
    requiring zero mutation of `dm.arenas`.
    """
    if (
        depth > 12
        or not cond_prop.is_valid()
        or Int(cond_prop.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return TriBool.unknown
    var node = dm.arenas.param_exprs.nodes[Int(cond_prop.raw)]
    match node:
        case .value(.bool_val(b)):
            return TriBool.yes if b else TriBool.no
        case .value(.int_val(iv, _)):
            return TriBool.yes if iv != 0 else TriBool.no
        case .value(.symbolic_param_expr(inner)) | .quote_node(inner):
            return _eval_cond_conformance_const(
                inner,
                target_decl,
                pds,
                pes,
                dm,
                eval_ctx,
                sealed,
                enc_decl,
                depth + 1,
            )
        case .param_decl_ref(pd, _):
            for i in range(min(len(pds), len(pes))):
                if pds[i] == pd and pes[i].is_valid():
                    return _eval_cond_conformance_const(
                        pes[i],
                        target_decl,
                        List[DeclId](),
                        List[ParamExprId](),
                        dm,
                        eval_ctx,
                        sealed,
                        enc_decl,
                        depth + 1,
                    )
            return prove_bool_expr(
                eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                PValue.symbolic_param_expr(cond_prop),
            )
        case .param_index_ref(d, idx, _):
            if d == 0 and Int(idx) < len(pes) and pes[Int(idx)].is_valid():
                return _eval_cond_conformance_const(
                    pes[Int(idx)],
                    target_decl,
                    List[DeclId](),
                    List[ParamExprId](),
                    dm,
                    eval_ctx,
                    sealed,
                    enc_decl,
                    depth + 1,
                )
            return prove_bool_expr(
                eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                PValue.symbolic_param_expr(cond_prop),
            )
        case .type_conforms_to_trait(te, tr):
            var sub_pe = _subst_pe_in_struct_const(
                te,
                pds,
                pes,
                target_decl,
                SliceSpan.EMPTY,
                dm,
                sealed,
                depth + 1,
            )
            # First resolve `sub_pe` directly to a `TypeId`
            var sub_tid = _unwrap_pe_to_type_const(dm, sub_pe)
            if sub_tid.is_valid():
                return _query_single_trait_conformance_const(
                    dm,
                    eval_ctx,
                    sub_tid,
                    tr,
                    sealed,
                    enc_decl,
                    False,
                    depth + 1,
                ).verdict
            # Direct `WhereAssumptionSet` check on `sub_pe`
            var da = eval_ctx.assumptions.conforms_under_assumptions(
                sub_pe, tr, dm.arenas.traits
            )
            if da != TriBool.unknown:
                return da
            return TriBool.unknown
        case .param_op(opc, asp, _):
            var av = dm.arenas.param_exprs.args_view(asp)
            if opc == ParamOpCode.logical_not and len(av) == 1:
                return _eval_cond_conformance_const(
                    av[0],
                    target_decl,
                    pds,
                    pes,
                    dm,
                    eval_ctx,
                    sealed,
                    enc_decl,
                    depth + 1,
                ).logical_not()
            if opc == ParamOpCode.logical_and:
                var acc = TriBool.yes
                for i in range(len(av)):
                    var sv = _eval_cond_conformance_const(
                        av[i],
                        target_decl,
                        pds,
                        pes,
                        dm,
                        eval_ctx,
                        sealed,
                        enc_decl,
                        depth + 1,
                    )
                    acc = acc.logical_and(sv)
                    if acc == TriBool.no:
                        return TriBool.no
                return acc
            if opc == ParamOpCode.logical_or:
                var acc = TriBool.no
                for i in range(len(av)):
                    var sv = _eval_cond_conformance_const(
                        av[i],
                        target_decl,
                        pds,
                        pes,
                        dm,
                        eval_ctx,
                        sealed,
                        enc_decl,
                        depth + 1,
                    )
                    acc = acc.logical_or(sv)
                    if acc == TriBool.yes:
                        return TriBool.yes
                return acc
            if len(av) == 2 and (
                opc == ParamOpCode.eq
                or opc == ParamOpCode.ne
                or opc == ParamOpCode.lt
                or opc == ParamOpCode.le
                or opc == ParamOpCode.gt
                or opc == ParamOpCode.ge
            ):
                var lhs = _subst_pe_in_struct_const(
                    av[0],
                    pds,
                    pes,
                    target_decl,
                    SliceSpan.EMPTY,
                    dm,
                    sealed,
                    depth + 1,
                )
                var rhs = _subst_pe_in_struct_const(
                    av[1],
                    pds,
                    pes,
                    target_decl,
                    SliceSpan.EMPTY,
                    dm,
                    sealed,
                    depth + 1,
                )
                var li = compute_expr_interval(
                    lhs, eval_ctx, dm.arenas.param_exprs
                )
                var ri = compute_expr_interval(
                    rhs, eval_ctx, dm.arenas.param_exprs
                )
                if li.has_lo and li.has_hi and ri.has_lo and ri.has_hi:
                    if li.lo == li.hi and ri.lo == ri.hi:
                        var lv = li.lo
                        var rv = ri.lo
                        if opc == ParamOpCode.eq:
                            return TriBool.yes if lv == rv else TriBool.no
                        if opc == ParamOpCode.ne:
                            return TriBool.yes if lv != rv else TriBool.no
                        if opc == ParamOpCode.lt:
                            return TriBool.yes if lv < rv else TriBool.no
                        if opc == ParamOpCode.le:
                            return TriBool.yes if lv <= rv else TriBool.no
                        if opc == ParamOpCode.gt:
                            return TriBool.yes if lv > rv else TriBool.no
                        if opc == ParamOpCode.ge:
                            return TriBool.yes if lv >= rv else TriBool.no
                if (
                    opc == ParamOpCode.gt
                    and li.has_lo
                    and ri.has_hi
                    and li.lo > ri.hi
                ):
                    return TriBool.yes
                if (
                    opc == ParamOpCode.gt
                    and li.has_hi
                    and ri.has_lo
                    and li.hi <= ri.lo
                ):
                    return TriBool.no
                if (
                    opc == ParamOpCode.ge
                    and li.has_lo
                    and ri.has_hi
                    and li.lo >= ri.hi
                ):
                    return TriBool.yes
                if (
                    opc == ParamOpCode.ge
                    and li.has_hi
                    and ri.has_lo
                    and li.hi < ri.lo
                ):
                    return TriBool.no
                if (
                    opc == ParamOpCode.lt
                    and li.has_hi
                    and ri.has_lo
                    and li.hi < ri.lo
                ):
                    return TriBool.yes
                if (
                    opc == ParamOpCode.lt
                    and li.has_lo
                    and ri.has_hi
                    and li.lo >= ri.hi
                ):
                    return TriBool.no
                if (
                    opc == ParamOpCode.le
                    and li.has_hi
                    and ri.has_lo
                    and li.hi <= ri.lo
                ):
                    return TriBool.yes
                if (
                    opc == ParamOpCode.le
                    and li.has_lo
                    and ri.has_hi
                    and li.lo > ri.hi
                ):
                    return TriBool.no
                if opc == ParamOpCode.eq and (
                    (li.has_hi and ri.has_lo and li.hi < ri.lo)
                    or (li.has_lo and ri.has_hi and li.lo > ri.hi)
                ):
                    return TriBool.no
                if opc == ParamOpCode.ne:
                    var nev = prove_ne_const(
                        eval_ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        lhs,
                        rhs,
                    )
                    if nev != TriBool.unknown:
                        return nev
                var diff_iv = compute_affine_diff_interval(
                    lhs, rhs, eval_ctx, dm.arenas.param_exprs
                )
                var iv_v = diff_iv.proves_rel_zero(opc)
                if iv_v != TriBool.unknown:
                    return iv_v
            if len(pes) == 0:
                return prove_bool_expr(
                    eval_ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    PValue.symbolic_param_expr(cond_prop),
                )
            return TriBool.unknown
        case _:
            if len(pes) == 0:
                return prove_bool_expr(
                    eval_ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    PValue.symbolic_param_expr(cond_prop),
                )
            return TriBool.unknown


def _query_single_trait_conformance_const(
    dm: DeclMaterializer,
    mut eval_ctx: EvalContext,
    target_tid: TypeId,
    trait_ref: TraitRefId,
    sealed: Phase5SealedData,
    enc_decl: DeclId = DeclId.INVALID,
    collect_details: Bool = False,
    depth: Int = 0,
) -> ConformanceQueryResult:
    """Pure read-only single-trait conformance query (`dm` strictly `imm`)."""
    if depth > 16:
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)
    var c_tid = _unwrap_meta_tid(dm.arenas.types, target_tid)
    if not c_tid.is_valid() or Int(c_tid.raw) >= Int(dm.arenas.types.count()):
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)
    if dm.arenas.types.is_error_type(c_tid):
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)
    if not trait_ref.is_valid() or Int(trait_ref.raw) >= Int(
        dm.arenas.traits.count()
    ):
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    # 0. Universal top trait (`AnyType`)
    if not dm.arenas.traits.get(trait_ref).is_closure_trait:
        var top_td = unwrap_import_decl_cached(
            dm.arenas.decls,
            dm.import_resolved_target,
            dm.arenas.traits.get(trait_ref).decl,
        )
        if dm.arenas.decls.is_valid_id(top_td) and dm.is_std_package_decl(
            top_td
        ):
            if dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
                top_td,
                dm.arenas.decls,
                dm.arenas.interner,
                StdSymbols.TRAIT_BIT_ANY_TYPE,
            ):
                return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)

    # 1. WhereAssumptionSet direct lookups (strictly read-only via `find_interned`)
    var t_val_pe = dm.arenas.param_exprs.find_type(c_tid)
    if t_val_pe.is_valid():
        var da = eval_ctx.assumptions.conforms_under_assumptions(
            t_val_pe, trait_ref, dm.arenas.traits
        )
        if da != TriBool.unknown:
            return ConformanceQueryResult(da, SliceSpan.EMPTY)

    var type_t_id = (
        sealed.type_type_tid if sealed.type_type_tid.is_valid() else dm.arenas.types.find_type_type()
    )
    var c_kind_0 = dm.arenas.types.get(c_tid).kind
    if case .param_decl_type(pd_a) = c_kind_0:
        if type_t_id.is_valid():
            var pd_pe = dm.arenas.param_exprs.find_interned(
                ParamExprNode.param_decl_ref(pd_a, type_t_id)
            )
            if pd_pe.is_valid():
                var pa = eval_ctx.assumptions.conforms_under_assumptions(
                    pd_pe, trait_ref, dm.arenas.traits
                )
                if pa != TriBool.unknown:
                    return ConformanceQueryResult(pa, SliceSpan.EMPTY)
        if dm.arenas.decls.is_valid_id(pd_a) and dm.arenas.decls.has_signature(
            pd_a
        ):
            var sig_t = dm.arenas.decls.get_signature(pd_a).type_id
            if sig_t.is_valid():
                var pd_sig_pe = dm.arenas.param_exprs.find_interned(
                    ParamExprNode.param_decl_ref(pd_a, sig_t)
                )
                if pd_sig_pe.is_valid():
                    var psa = eval_ctx.assumptions.conforms_under_assumptions(
                        pd_sig_pe, trait_ref, dm.arenas.traits
                    )
                    if psa != TriBool.unknown:
                        return ConformanceQueryResult(psa, SliceSpan.EMPTY)
        if eval_ctx.assumptions.has_assumptions():
            for tb_ent in eval_ctx.assumptions.trait_bounds.items():
                var kpe = tb_ent.key
                if not kpe.is_valid() or Int(kpe.raw) >= len(
                    dm.arenas.param_exprs.nodes
                ):
                    continue
                var matches_pd = False
                match dm.arenas.param_exprs.nodes[Int(kpe.raw)]:
                    case .param_decl_ref(k_pd, _):
                        if k_pd == pd_a:
                            matches_pd = True
                    case .value(.type_val(k_tv)) | .type_param(k_tv, _):
                        var k_tc = _canon_tid_p5(dm, k_tv)
                        if k_tc.is_valid():
                            if case .param_decl_type(k_pd2) = (
                                dm.arenas.types.get(k_tc).kind
                            ):
                                if k_pd2 == pd_a:
                                    matches_pd = True
                    case _:
                        pass
                if matches_pd:
                    var eff = eval_ctx.assumptions.effective_trait_bounds(
                        kpe, dm.arenas.traits
                    )
                    for m_tr in eff:
                        if _trait_ref_implies_target_const(dm, m_tr, trait_ref):
                            return ConformanceQueryResult(
                                TriBool.yes, SliceSpan.EMPTY
                            )
    elif case .param_index_type(d_a, i_a) = c_kind_0:
        if type_t_id.is_valid():
            var pi_pe = dm.arenas.param_exprs.find_interned(
                ParamExprNode.param_index_ref(d_a, i_a, type_t_id)
            )
            if pi_pe.is_valid():
                var pia = eval_ctx.assumptions.conforms_under_assumptions(
                    pi_pe, trait_ref, dm.arenas.traits
                )
                if pia != TriBool.unknown:
                    return ConformanceQueryResult(pia, SliceSpan.EMPTY)

    var expr_ref = dm.arenas.param_exprs.find_type(c_tid)
    var refined_tid = c_tid
    if expr_ref.is_valid():
        var root_r = eval_ctx.assumptions.find_eq_root(expr_ref)
        if root_r.is_valid() and Int(root_r.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .value(.type_val(ctid_r)) = dm.arenas.param_exprs.nodes[
                Int(root_r.raw)
            ]:
                var rc = _canon_tid_p5(dm, ctid_r)
                if rc.is_valid():
                    var rk = dm.arenas.types.get(rc).kind
                    var r_is_sym = False
                    if case .param_decl_type(_) = rk:
                        r_is_sym = True
                    elif case .param_index_type(_, _) = rk:
                        r_is_sym = True
                    elif case .type_projection(_, _, _) = rk:
                        r_is_sym = True
                    if not r_is_sym:
                        refined_tid = rc
        if refined_tid == c_tid:
            for entry_r in eval_ctx.assumptions.eq_parent.items():
                if eval_ctx.assumptions.find_eq_root(entry_r.key) == root_r:
                    if entry_r.key.is_valid() and Int(entry_r.key.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.type_val(etid_r)) = (
                            dm.arenas.param_exprs.nodes[Int(entry_r.key.raw)]
                        ):
                            var ce_r = _canon_tid_p5(dm, etid_r)
                            if ce_r.is_valid():
                                var ek_r = dm.arenas.types.get(ce_r).kind
                                var is_sym_r = False
                                if case .param_decl_type(_) = ek_r:
                                    is_sym_r = True
                                elif case .param_index_type(_, _) = ek_r:
                                    is_sym_r = True
                                elif case .type_projection(_, _, _) = ek_r:
                                    is_sym_r = True
                                if not is_sym_r:
                                    refined_tid = ce_r
                                    break
        if refined_tid == c_tid:
            if case .some(.type_val(ftid_r)) = (
                eval_ctx.assumptions.fixed_values.find(root_r)
            ):
                var fc_r = _canon_tid_p5(dm, ftid_r)
                if fc_r.is_valid():
                    var fk_r = dm.arenas.types.get(fc_r).kind
                    var f_is_sym = False
                    if case .param_decl_type(_) = fk_r:
                        f_is_sym = True
                    elif case .param_index_type(_, _) = fk_r:
                        f_is_sym = True
                    elif case .type_projection(_, _, _) = fk_r:
                        f_is_sym = True
                    if not f_is_sym:
                        refined_tid = fc_r
        var eff_bounds = eval_ctx.assumptions.effective_trait_bounds(
            expr_ref, dm.arenas.traits
        )
        for eb in eff_bounds:
            if _trait_ref_implies_target_const(dm, eb, trait_ref):
                return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)
    if refined_tid.is_valid() and refined_tid != c_tid:
        return _query_single_trait_conformance_const(
            dm,
            eval_ctx,
            refined_tid,
            trait_ref,
            sealed,
            enc_decl,
            collect_details,
            depth + 1,
        )

    var tkind = dm.arenas.types.get(c_tid).kind

    # 2. Declared trait bound on `param_decl_type`
    if case .param_decl_type(pd) = tkind:
        if dm.arenas.decls.is_valid_id(pd) and dm.arenas.decls.has_signature(
            pd
        ):
            var ptid = _unwrap_meta_tid(
                dm.arenas.types, dm.arenas.decls.get_signature(pd).type_id
            )
            if ptid.is_valid() and ptid != c_tid:
                var p_res = _query_single_trait_conformance_const(
                    dm,
                    eval_ctx,
                    ptid,
                    trait_ref,
                    sealed,
                    enc_decl,
                    collect_details,
                    depth + 1,
                )
                if p_res.verdict == TriBool.yes:
                    return p_res^
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    # 3. Trait / intersection / `Some[Trait]` / `fn_type` / `type_projection`
    if case .trait_type(self_tr) = tkind:
        return ConformanceQueryResult(
            TriBool.yes if _trait_ref_implies_target_const(
                dm, self_tr, trait_ref
            ) else TriBool.no,
            SliceSpan.EMPTY,
        )
    if case .trait_intersection(tspan) = tkind:
        var tv = dm.arenas.types.trait_ref_slice_view(tspan)
        for i in range(len(tv)):
            if _trait_ref_implies_target_const(dm, tv[i], trait_ref):
                return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)
        return ConformanceQueryResult(TriBool.no, SliceSpan.EMPTY)
    if case .some_trait(inner_t) = tkind:
        return _query_single_trait_conformance_const(
            dm,
            eval_ctx,
            inner_t,
            trait_ref,
            sealed,
            enc_decl,
            collect_details,
            depth + 1,
        )
    if case .fn_type(_, _, _, f_midx) = tkind:
        var is_thin_fn = dm.arenas.types.fn_metadata(
            f_midx
        ).is_thin if dm.arenas.types.has_fn_metadata(f_midx) else False
        if not dm.arenas.traits.get(trait_ref).is_closure_trait:
            var td_fn = unwrap_import_decl_cached(
                dm.arenas.decls,
                dm.import_resolved_target,
                dm.arenas.traits.get(trait_ref).decl,
            )
            if dm.arenas.decls.is_valid_id(td_fn) and dm.is_std_package_decl(
                td_fn
            ):
                var tb_fn = dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
                    td_fn, dm.arenas.decls, dm.arenas.interner
                )
                comptime ALWAYS_FN_MASK: UInt64 = (
                    StdSymbols.TRAIT_BIT_ANY_TYPE
                    | StdSymbols.TRAIT_BIT_DEINITABLE
                )
                comptime THIN_FN_MASK: UInt64 = (
                    StdSymbols.TRAIT_BIT_MOVABLE
                    | StdSymbols.TRAIT_BIT_COPYABLE
                    | StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
                    | StdSymbols.TRAIT_BIT_REGISTER_PASSABLE
                    | StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
                )
                if (tb_fn & ALWAYS_FN_MASK) != 0 or (
                    is_thin_fn and (tb_fn & THIN_FN_MASK) != 0
                ):
                    return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    if case .type_projection(tp_base, tp_md, _) = tkind:
        var tp_mdu = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, tp_md
        )
        if dm.arenas.decls.is_valid_id(
            tp_mdu
        ) and dm.arenas.decls.has_signature(tp_mdu):
            var tp_tid = _canon_tid_p5(
                dm, dm.arenas.decls.get_signature(tp_mdu).type_id
            )
            for _ in range(4):
                if not tp_tid.is_valid():
                    break
                var tptk = dm.arenas.types.get(tp_tid).kind
                if case .generator_type(_, gb_tp, _) = tptk:
                    tp_tid = _canon_tid_p5(dm, gb_tp)
                elif case .meta_type(mi_tp) = tptk:
                    tp_tid = _canon_tid_p5(dm, mi_tp)
                elif case .param_list_type(pl_tp) = tptk:
                    tp_tid = _canon_tid_p5(dm, pl_tp)
                else:
                    break
            if tp_base.is_valid():
                tp_tid = subst_type_with_base_const(tp_tid, tp_base, dm, sealed)
            if tp_tid.is_valid() and tp_tid != c_tid and tp_tid != type_t_id:
                var tp_res = _query_single_trait_conformance_const(
                    dm,
                    eval_ctx,
                    tp_tid,
                    trait_ref,
                    sealed,
                    enc_decl,
                    collect_details,
                    depth + 1,
                )
                if tp_res.verdict == TriBool.yes:
                    return tp_res^
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    # 4. Raw MLIR -> `__MLIRType`
    if _is_raw_mlir_type_kind(tkind):
        if sealed.std_mlir_type_tid.is_valid():
            return _query_single_trait_conformance_const(
                dm,
                eval_ctx,
                sealed.std_mlir_type_tid,
                trait_ref,
                sealed,
                enc_decl,
                collect_details,
                depth + 1,
            )
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    # 5. Nominal `struct_type` / `fn_literal`
    var target_decl: DeclId
    var pspan: SliceSpan
    if case .struct_type(sd_raw, psp) = tkind:
        target_decl = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, sd_raw
        )
        pspan = psp
    elif case .fn_literal(fd_raw, psp) = tkind:
        target_decl = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, fd_raw
        )
        pspan = psp
    else:
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    if not dm.arenas.decls.is_valid_id(target_decl):
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)
    if dm.arenas.decls.get_entry(target_decl).is_erroneous:
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    var has_caller_assumptions = (
        eval_ctx.assumptions.has_assumptions() or len(eval_ctx.frames) > 0
    )
    var cache_key = ConformanceCacheKey(target_decl, trait_ref, c_tid)
    if not has_caller_assumptions:
        if case .some(cached) = dm.arenas.conformances.cache.find(cache_key):
            var fspan = SliceSpan.EMPTY
            if collect_details and cached != TriBool.yes:
                if case .some(df) = sealed.deinit_failing_constraints.find(
                    c_tid
                ):
                    fspan = df
            return ConformanceQueryResult(cached, fspan)

    var aligned = _align_struct_param_bindings_const(dm, target_decl, pspan)
    var pds = aligned[0].copy()
    var pes = aligned[1].copy()

    var conf_ids = dm.arenas.conformances.conformances_for_target(target_decl)
    var verdict = TriBool.no
    var saw_unknown = False
    var matched_any_record = False
    for ci in range(len(conf_ids)):
        var rec = dm.arenas.conformances.get(conf_ids[ci]).copy()
        if rec.is_erroneous:
            continue
        if (
            rec.source_kind == ConformanceSourceKind.extension_decl
            and dm.arenas.decls.is_valid_id(rec.source_decl)
            and dm.arenas.decls.get_entry(rec.source_decl).is_erroneous
        ):
            continue
        var matches_trait = rec.spec.trait_ref == trait_ref
        if not matches_trait and not rec.spec.is_negated:
            if _trait_ref_implies_target_const(
                dm, rec.spec.trait_ref, trait_ref
            ):
                matches_trait = True
        if not matches_trait:
            continue
        matched_any_record = True
        if rec.spec.is_negated:
            verdict = TriBool.no
            saw_unknown = False
            break
        var cond_v = TriBool.yes
        if rec.spec.condition.is_valid() and dm.arenas.constraints.is_valid_id(
            rec.spec.condition
        ):
            var cond_prop = dm.arenas.constraints.get(
                rec.spec.condition
            ).proposition
            cond_v = _eval_cond_conformance_const(
                cond_prop,
                target_decl,
                pds,
                pes,
                dm,
                eval_ctx,
                sealed,
                enc_decl,
                depth + 1,
            )
        if cond_v == TriBool.yes:
            verdict = TriBool.yes
            break
        elif cond_v == TriBool.unknown:
            saw_unknown = True

    if verdict != TriBool.yes and not matched_any_record:
        if dm.arenas.decls.has_signature(target_decl):
            var cs_v = dm.arenas.decls.conformance_specs_view(
                dm.arenas.decls.get_signature(target_decl).conformances
            )
            for si in range(len(cs_v)):
                var sp = cs_v[si]
                var matches_sp = sp.trait_ref == trait_ref
                if not matches_sp and not sp.is_negated:
                    if _trait_ref_implies_target_const(
                        dm, sp.trait_ref, trait_ref
                    ):
                        matches_sp = True
                if not matches_sp:
                    continue
                if sp.is_negated:
                    verdict = TriBool.no
                    saw_unknown = False
                    break
                var cond_v = TriBool.yes
                if (
                    sp.condition.is_valid()
                    and dm.arenas.constraints.is_valid_id(sp.condition)
                ):
                    var cond_prop = dm.arenas.constraints.get(
                        sp.condition
                    ).proposition
                    cond_v = _eval_cond_conformance_const(
                        cond_prop,
                        target_decl,
                        pds,
                        pes,
                        dm,
                        eval_ctx,
                        sealed,
                        enc_decl,
                        depth + 1,
                    )
                if cond_v == TriBool.yes:
                    verdict = TriBool.yes
                    break
                elif cond_v == TriBool.unknown:
                    saw_unknown = True

    if verdict != TriBool.yes and saw_unknown:
        verdict = TriBool.unknown

    var fspan_out = SliceSpan.EMPTY
    if collect_details and verdict != TriBool.yes:
        if case .some(df) = sealed.deinit_failing_constraints.find(c_tid):
            fspan_out = df
    return ConformanceQueryResult(verdict, fspan_out)


def query_trait_conformance_const(
    dm: DeclMaterializer,
    mut eval_ctx: EvalContext,
    target_tid: TypeId,
    trait_tid: TypeId,
    sealed: Phase5SealedData,
    enc_decl: DeclId = DeclId.INVALID,
    collect_details: Bool = False,
    alias_depth: Int = 0,
) -> ConformanceQueryResult:
    """Pure read-only Phase 5 trait conformance query (`dm` strictly `imm`).

    Consults pre-sealed context verdicts (when `eval_ctx` hasn't been extended
    by block-local `comptime if` assumptions) and `dm.arenas.conformances.cache`,
    then performs a zero-mutation structural & assumption conformance check.
    """
    var c_target = _unwrap_meta_tid(dm.arenas.types, target_tid)
    var c_trait = _unwrap_meta_tid(dm.arenas.types, trait_tid)
    if not c_trait.is_valid() or Int(c_trait.raw) >= Int(
        dm.arenas.types.count()
    ):
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    if sealed.sealed and enc_decl.is_valid() and c_target.is_valid():
        var ck = _ctx_conf_key(enc_decl, c_target, c_trait)
        if case .some(cv) = sealed.ctx_conformance_verdicts.find(ck):
            var use_cached = cv == TriBool.yes
            if not use_cached:
                if case .some(base_sig) = sealed.fn_eval_ctx_versions.find(
                    enc_decl
                ):
                    if _eval_ctx_fact_sig(eval_ctx) == base_sig:
                        use_cached = True
            if use_cached:
                var fs = SliceSpan.EMPTY
                if collect_details and cv != TriBool.yes:
                    if case .some(df) = (
                        sealed.deinit_failing_constraints.find(c_target)
                    ):
                        fs = df
                return ConformanceQueryResult(cv, fs)

    match dm.arenas.types.get(c_trait).kind:
        case .trait_type(tref):
            var tref_c = tref
            if (
                alias_depth < 16
                and tref_c.is_valid()
                and Int(tref_c.raw) < Int(dm.arenas.traits.count())
            ):
                var tr_d = unwrap_import_decl_cached(
                    dm.arenas.decls,
                    dm.import_resolved_target,
                    dm.arenas.traits.get(tref_c).decl,
                )
                if (
                    dm.arenas.decls.is_valid_id(tr_d)
                    and dm.arenas.decls.get_entry(tr_d).kind
                    == DeclKind.alias_decl
                    and not dm.arenas.decls.get_entry(tr_d).is_erroneous
                    and dm.arenas.decls.has_body(tr_d)
                ):
                    if case .some(cv_tr) = dm.arenas.decls.get_body(
                        tr_d
                    ).comptime_value:
                        match cv_tr:
                            case .type_val(tv_tr) | .singleton_val(tv_tr):
                                var exp_tr = _unwrap_meta_tid(
                                    dm.arenas.types, tv_tr
                                )
                                if exp_tr.is_valid() and exp_tr != c_trait:
                                    return query_trait_conformance_const(
                                        dm,
                                        eval_ctx,
                                        target_tid,
                                        exp_tr,
                                        sealed,
                                        enc_decl,
                                        collect_details,
                                        alias_depth + 1,
                                    )
                            case _:
                                pass
            return _query_single_trait_conformance_const(
                dm,
                eval_ctx,
                target_tid,
                tref_c,
                sealed,
                enc_decl,
                collect_details,
            )
        case .trait_intersection(tspan):
            var tv = dm.arenas.types.trait_ref_slice_view(tspan)
            var acc = TriBool.yes
            var fspan = SliceSpan.EMPTY
            for i in range(len(tv)):
                var sub = _query_single_trait_conformance_const(
                    dm,
                    eval_ctx,
                    target_tid,
                    tv[i],
                    sealed,
                    enc_decl,
                    collect_details,
                )
                acc = acc.logical_and(sub.verdict)
                if (
                    collect_details
                    and fspan.is_empty()
                    and not sub.failing_constraints.is_empty()
                ):
                    fspan = sub.failing_constraints
                if acc == TriBool.no and not collect_details:
                    return ConformanceQueryResult(TriBool.no, SliceSpan.EMPTY)
            return ConformanceQueryResult(acc, fspan)
        case _:
            return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)


# ============================================================================
# `seal_for_phase5` — Pre-Phase-5 Materialization & Sealing Pass (`mut dm`)
# ============================================================================


def _push_param_decl_trait_bounds_seal(
    pds: List[DeclId],
    depth: UInt16,
    mut dm: DeclMaterializer,
    mut spec: SealedAssumptionSpec,
):
    var type_t = dm.arenas.types.type_type()
    for pi in range(len(pds)):
        var pd = pds[pi]
        if not dm.arenas.decls.is_valid_id(
            pd
        ) or not dm.arenas.decls.has_signature(pd):
            continue
        var b_tid = _canon_tid_p5(dm, dm.arenas.decls.get_signature(pd).type_id)
        if not b_tid.is_valid():
            continue
        var b_trefs = List[TraitRefId]()
        match dm.arenas.types.get(b_tid).kind:
            case .trait_type(btref):
                b_trefs.append(btref)
            case .trait_intersection(btsp):
                var btv = dm.arenas.types.trait_ref_slice_view(btsp)
                for bi in range(len(btv)):
                    b_trefs.append(btv[bi])
            case _:
                pass
        if len(b_trefs) == 0:
            continue
        var pd_ref_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(pd, type_t)
        )
        var pi_ref_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.param_index_ref(depth, UInt16(pi), type_t)
        )
        var pd_tid = dm.arenas.types.intern(TypeKind.param_decl_type(pd))
        var pi_tid = dm.arenas.types.intern(
            TypeKind.param_index_type(depth, UInt16(pi))
        )
        var pd_type_pe = dm.arenas.param_exprs.make_type(pd_tid)
        var pi_type_pe = dm.arenas.param_exprs.make_type(pi_tid)
        var pd_tp_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.type_param(pd_tid, type_t)
        )
        var pi_tp_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.type_param(pi_tid, type_t)
        )
        var pd_sig_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(pd, b_tid)
        )
        for ti in range(len(b_trefs)):
            var tr = b_trefs[ti]
            var c_pes: List[ParamExprId] = [
                pd_ref_pe,
                pi_ref_pe,
                pd_type_pe,
                pi_type_pe,
                pd_tp_pe,
                pi_tp_pe,
                pd_sig_pe,
            ]
            for ci in range(len(c_pes)):
                var cc = dm.arenas.param_exprs.intern(
                    ParamExprNode.type_conforms_to_trait(c_pes[ci], tr)
                )
                spec.props.append(cc)


def _rewrite_where_param_refs_seal(
    prop: ParamExprId,
    d0_pds: List[DeclId],
    d1_pds: List[DeclId],
    to_decl: Bool,
    mut dm: DeclMaterializer,
    depth: Int = 0,
) -> ParamExprId:
    if (
        depth > 16
        or not prop.is_valid()
        or Int(prop.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return prop
    var pnode = dm.arenas.param_exprs.nodes[Int(prop.raw)]
    match pnode:
        case .param_index_ref(d, idx, ty):
            if to_decl:
                var pd = DeclId.INVALID
                if d == 0 and Int(idx) < len(d0_pds):
                    pd = d0_pds[Int(idx)]
                elif d == 1 and Int(idx) < len(d1_pds):
                    pd = d1_pds[Int(idx)]
                if dm.arenas.decls.is_valid_id(pd):
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(pd, ty)
                    )
            return prop
        case .param_decl_ref(pd, ty):
            if not to_decl:
                for pi in range(len(d0_pds)):
                    if d0_pds[pi] == pd:
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.param_index_ref(0, UInt16(pi), ty)
                        )
                for pi in range(len(d1_pds)):
                    if d1_pds[pi] == pd:
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.param_index_ref(1, UInt16(pi), ty)
                        )
            return prop
        case .type_conforms_to_trait(te, tr):
            var nte = _rewrite_where_param_refs_seal(
                te, d0_pds, d1_pds, to_decl, dm, depth + 1
            )
            if nte != te:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.type_conforms_to_trait(nte, tr)
                )
            return prop
        case .value(.type_val(tv)) | .type_param(tv, _):
            var tc = _canon_tid_p5(dm, tv)
            if tc.is_valid():
                if to_decl:
                    if case .param_index_type(d2, idx2) = dm.arenas.types.get(
                        tc
                    ).kind:
                        var pd2 = DeclId.INVALID
                        if d2 == 0 and Int(idx2) < len(d0_pds):
                            pd2 = d0_pds[Int(idx2)]
                        elif d2 == 1 and Int(idx2) < len(d1_pds):
                            pd2 = d1_pds[Int(idx2)]
                        if dm.arenas.decls.is_valid_id(pd2):
                            var pd_t = dm.arenas.types.intern(
                                TypeKind.param_decl_type(pd2)
                            )
                            return dm.arenas.param_exprs.make_type(pd_t)
                    elif case .type_projection(tp_b, tp_m, tp_p) = (
                        dm.arenas.types.get(tc).kind
                    ):
                        var tp_b_v = tp_b
                        var tp_m_v = tp_m
                        var tp_p_v = tp_p
                        var tp_bc = _canon_tid_p5(dm, tp_b_v)
                        if tp_bc.is_valid():
                            if case .param_index_type(d2, idx2) = (
                                dm.arenas.types.get(tp_bc).kind
                            ):
                                var pd2 = DeclId.INVALID
                                if d2 == 0 and Int(idx2) < len(d0_pds):
                                    pd2 = d0_pds[Int(idx2)]
                                elif d2 == 1 and Int(idx2) < len(d1_pds):
                                    pd2 = d1_pds[Int(idx2)]
                                if dm.arenas.decls.is_valid_id(pd2):
                                    var pd_t = dm.arenas.types.intern(
                                        TypeKind.param_decl_type(pd2)
                                    )
                                    var ntp_t = dm.arenas.types.intern(
                                        TypeKind.type_projection(
                                            pd_t, tp_m_v, tp_p_v
                                        )
                                    )
                                    return dm.arenas.param_exprs.make_type(
                                        ntp_t
                                    )
                else:
                    if case .param_decl_type(pd2) = dm.arenas.types.get(
                        tc
                    ).kind:
                        for pi in range(len(d0_pds)):
                            if d0_pds[pi] == pd2:
                                var pi_t = dm.arenas.types.intern(
                                    TypeKind.param_index_type(0, UInt16(pi))
                                )
                                return dm.arenas.param_exprs.make_type(pi_t)
                        for pi in range(len(d1_pds)):
                            if d1_pds[pi] == pd2:
                                var pi_t = dm.arenas.types.intern(
                                    TypeKind.param_index_type(1, UInt16(pi))
                                )
                                return dm.arenas.param_exprs.make_type(pi_t)
                    elif case .type_projection(tp_b, tp_m, tp_p) = (
                        dm.arenas.types.get(tc).kind
                    ):
                        var tp_b_v2 = tp_b
                        var tp_m_v2 = tp_m
                        var tp_p_v2 = tp_p
                        var tp_bc = _canon_tid_p5(dm, tp_b_v2)
                        if tp_bc.is_valid():
                            if case .param_decl_type(pd2) = (
                                dm.arenas.types.get(tp_bc).kind
                            ):
                                var pd2_v = pd2
                                for pi in range(len(d0_pds)):
                                    if d0_pds[pi] == pd2_v:
                                        var pi_t = dm.arenas.types.intern(
                                            TypeKind.param_index_type(
                                                0, UInt16(pi)
                                            )
                                        )
                                        var ntp_t = dm.arenas.types.intern(
                                            TypeKind.type_projection(
                                                pi_t, tp_m_v2, tp_p_v2
                                            )
                                        )
                                        return dm.arenas.param_exprs.make_type(
                                            ntp_t
                                        )
                                for pi in range(len(d1_pds)):
                                    if d1_pds[pi] == pd2_v:
                                        var pi_t = dm.arenas.types.intern(
                                            TypeKind.param_index_type(
                                                1, UInt16(pi)
                                            )
                                        )
                                        var ntp_t = dm.arenas.types.intern(
                                            TypeKind.type_projection(
                                                pi_t, tp_m_v2, tp_p_v2
                                            )
                                        )
                                        return dm.arenas.param_exprs.make_type(
                                            ntp_t
                                        )
            return prop
        case .param_op(opc, asp, rtid):
            var args_v = dm.arenas.param_exprs.args_view(asp)
            var args = List[ParamExprId](capacity=len(args_v))
            for i in range(len(args_v)):
                args.append(args_v[i])
            var changed = False
            for i in range(len(args)):
                var na = _rewrite_where_param_refs_seal(
                    args[i], d0_pds, d1_pds, to_decl, dm, depth + 1
                )
                if na != args[i]:
                    args[i] = na
                    changed = True
            if changed:
                var nasp = dm.arenas.param_exprs.push_args(ImmSpan(args))
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.param_op(opc, nasp, rtid)
                )
            return prop
        case _:
            return prop


def _collect_where_conformance_mirrors_seal(
    prop: ParamExprId,
    d0_pds: List[DeclId],
    d1_pds: List[DeclId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut out_pes: List[ParamExprId],
    depth: Int = 0,
):
    if (
        depth > 16
        or not prop.is_valid()
        or Int(prop.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return
    var pnode = dm.arenas.param_exprs.nodes[Int(prop.raw)]
    match pnode:
        case .param_op(opc, asp, _):
            if opc == ParamOpCode.logical_and:
                var av_raw = dm.arenas.param_exprs.args_view(asp)
                var args = List[ParamExprId](capacity=len(av_raw))
                for i in range(len(av_raw)):
                    args.append(av_raw[i])
                for i in range(len(args)):
                    _collect_where_conformance_mirrors_seal(
                        args[i], d0_pds, d1_pds, dm, diag, out_pes, depth + 1
                    )
        case .type_conforms_to_trait(te, tr):
            if not te.is_valid() or Int(te.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                return
            var pd = DeclId.INVALID
            var p_dep = UInt16(0)
            var p_idx = -1
            var ten = dm.arenas.param_exprs.nodes[Int(te.raw)]
            match ten:
                case .param_decl_ref(d0, _):
                    pd = d0
                case .param_index_ref(d, idx, _):
                    p_dep = d
                    p_idx = Int(idx)
                    if d == 0 and p_idx < len(d0_pds):
                        pd = d0_pds[p_idx]
                    elif d == 1 and p_idx < len(d1_pds):
                        pd = d1_pds[p_idx]
                case .value(.type_val(tv)) | .type_param(tv, _):
                    var tc = _canon_tid_p5(dm, tv)
                    if tc.is_valid():
                        match dm.arenas.types.get(tc).kind:
                            case .param_decl_type(d0):
                                pd = d0
                            case .param_index_type(d, idx):
                                p_dep = d
                                p_idx = Int(idx)
                                if d == 0 and p_idx < len(d0_pds):
                                    pd = d0_pds[p_idx]
                                elif d == 1 and p_idx < len(d1_pds):
                                    pd = d1_pds[p_idx]
                            case _:
                                pass
                case _:
                    pass
            if p_idx < 0 and dm.arenas.decls.is_valid_id(pd):
                for pi in range(len(d0_pds)):
                    if d0_pds[pi] == pd:
                        p_dep = 0
                        p_idx = pi
                        break
                if p_idx < 0:
                    for pi in range(len(d1_pds)):
                        if d1_pds[pi] == pd:
                            p_dep = 1
                            p_idx = pi
                            break
            var tp_bt_m = TypeId.INVALID
            var tp_md_m = DeclId.INVALID
            var tp_pe_m = ParamExprId.INVALID
            if case .value(.type_val(tv_tp)) = ten:
                var tc_tp = _canon_tid_p5(dm, tv_tp)
                if tc_tp.is_valid():
                    if case .type_projection(bt_0, md_0, pe_0) = (
                        dm.arenas.types.get(tc_tp).kind
                    ):
                        tp_bt_m = bt_0
                        tp_md_m = md_0
                        tp_pe_m = pe_0
            elif case .type_param(tv_tp2, _) = ten:
                var tc_tp2 = _canon_tid_p5(dm, tv_tp2)
                if tc_tp2.is_valid():
                    if case .type_projection(bt_0, md_0, pe_0) = (
                        dm.arenas.types.get(tc_tp2).kind
                    ):
                        tp_bt_m = bt_0
                        tp_md_m = md_0
                        tp_pe_m = pe_0
            elif case .param_decl_ref(md_pdr, _) = ten:
                if (
                    dm.arenas.decls.is_valid_id(md_pdr)
                    and dm.arenas.decls.get_entry(md_pdr).kind
                    == DeclKind.alias_decl
                ):
                    tp_md_m = md_pdr
            if dm.arenas.decls.is_valid_id(tp_md_m):
                var tp_mdu = unwrap_import_decl(
                    dm, diag, tp_md_m, FileSpan.INVALID, emit_diag=False
                )
                var bt_cands = List[TypeId]()
                var btc_m = _canon_tid_p5(dm, tp_bt_m)
                if btc_m.is_valid():
                    bt_cands.append(btc_m)
                    var bt_pd = DeclId.INVALID
                    var bt_dep = UInt16(0)
                    var bt_idx = -1
                    var btk_m = dm.arenas.types.get(btc_m).kind
                    if case .param_decl_type(bpd0) = btk_m:
                        bt_pd = bpd0
                    elif case .param_index_type(bd0, bi0) = btk_m:
                        bt_dep = bd0
                        bt_idx = Int(bi0)
                        if bd0 == 0 and bt_idx < len(d0_pds):
                            bt_pd = d0_pds[bt_idx]
                        elif bd0 == 1 and bt_idx < len(d1_pds):
                            bt_pd = d1_pds[bt_idx]
                    if bt_idx < 0 and dm.arenas.decls.is_valid_id(bt_pd):
                        for pi in range(len(d0_pds)):
                            if d0_pds[pi] == bt_pd:
                                bt_dep = 0
                                bt_idx = pi
                                break
                        if bt_idx < 0:
                            for pi in range(len(d1_pds)):
                                if d1_pds[pi] == bt_pd:
                                    bt_dep = 1
                                    bt_idx = pi
                                    break
                    if dm.arenas.decls.is_valid_id(bt_pd):
                        var bpd_t = dm.arenas.types.intern(
                            TypeKind.param_decl_type(bt_pd)
                        )
                        if bpd_t not in bt_cands:
                            bt_cands.append(bpd_t)
                    if bt_idx >= 0:
                        var bpi_t = dm.arenas.types.intern(
                            TypeKind.param_index_type(bt_dep, UInt16(bt_idx))
                        )
                        if bpi_t not in bt_cands:
                            bt_cands.append(bpi_t)
                else:
                    bt_cands.append(TypeId.INVALID)
                var tp_mds = List[DeclId]()
                tp_mds.append(tp_md_m)
                if dm.arenas.decls.is_valid_id(tp_mdu) and tp_mdu != tp_md_m:
                    tp_mds.append(tp_mdu)
                for bci in range(len(bt_cands)):
                    for mdi in range(len(tp_mds)):
                        var pt1 = dm.arenas.types.intern(
                            TypeKind.type_projection(
                                bt_cands[bci], tp_mds[mdi], ParamExprId.INVALID
                            )
                        )
                        out_pes.append(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.type_conforms_to_trait(
                                    dm.arenas.param_exprs.make_type(pt1), tr
                                )
                            )
                        )
                        if tp_pe_m.is_valid():
                            var pt2 = dm.arenas.types.intern(
                                TypeKind.type_projection(
                                    bt_cands[bci], tp_mds[mdi], tp_pe_m
                                )
                            )
                            out_pes.append(
                                dm.arenas.param_exprs.intern(
                                    ParamExprNode.type_conforms_to_trait(
                                        dm.arenas.param_exprs.make_type(pt2), tr
                                    )
                                )
                            )
                if dm.arenas.decls.is_valid_id(tp_mdu):
                    if not dm.arenas.decls.has_body(
                        tp_mdu
                    ) and not dm.active_decls.contains(tp_mdu):
                        try:
                            _ = dm.materialize_decl_body(
                                diag, tp_mdu, FileSpan.INVALID
                            )
                        except:
                            pass
                    if dm.arenas.decls.has_body(tp_mdu):
                        if case .some(acv_m) = dm.arenas.decls.get_body(
                            tp_mdu
                        ).comptime_value:
                            var exp_t = TypeId.INVALID
                            if case .type_val(et0) = acv_m:
                                exp_t = et0
                            elif case .singleton_val(et1) = acv_m:
                                exp_t = et1
                            if exp_t.is_valid():
                                var sub_exp = subst_mojoc_base_type_params(
                                    exp_t, tp_bt_m, dm
                                ) if tp_bt_m.is_valid() else exp_t
                                var exp_c = dm.arenas.param_exprs.intern(
                                    ParamExprNode.type_conforms_to_trait(
                                        dm.arenas.param_exprs.make_type(
                                            sub_exp
                                        ),
                                        tr,
                                    )
                                )
                                _collect_where_conformance_mirrors_seal(
                                    exp_c,
                                    d0_pds,
                                    d1_pds,
                                    dm,
                                    diag,
                                    out_pes,
                                    depth + 1,
                                )
            var type_t = dm.arenas.types.type_type()
            var mirrors = List[ParamExprId]()
            if dm.arenas.decls.is_valid_id(pd):
                mirrors.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(pd, type_t)
                    )
                )
                if dm.arenas.decls.has_signature(pd):
                    var sig_t = dm.arenas.decls.get_signature(pd).type_id
                    if sig_t.is_valid():
                        mirrors.append(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(pd, sig_t)
                            )
                        )
                var pd_tid = dm.arenas.types.intern(
                    TypeKind.param_decl_type(pd)
                )
                mirrors.append(dm.arenas.param_exprs.make_type(pd_tid))
                mirrors.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.type_param(pd_tid, type_t)
                    )
                )
            if p_idx >= 0:
                mirrors.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_index_ref(
                            p_dep, UInt16(p_idx), type_t
                        )
                    )
                )
                var pi_tid = dm.arenas.types.intern(
                    TypeKind.param_index_type(p_dep, UInt16(p_idx))
                )
                mirrors.append(dm.arenas.param_exprs.make_type(pi_tid))
                mirrors.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.type_param(pi_tid, type_t)
                    )
                )
            for mi in range(len(mirrors)):
                out_pes.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.type_conforms_to_trait(mirrors[mi], tr)
                    )
                )
        case _:
            pass


def _expand_prop_mirrors_seal(
    prop: ParamExprId,
    fn_pds: List[DeclId],
    par_pds: List[DeclId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> List[ParamExprId]:
    var out = List[ParamExprId]()
    if not prop.is_valid():
        return out^
    var empty_pds = List[DeclId]()
    var d0_pds = fn_pds.copy() if len(fn_pds) > 0 else par_pds.copy()
    out.append(prop)
    var p_decl = _rewrite_where_param_refs_seal(prop, d0_pds, par_pds, True, dm)
    if p_decl != prop:
        out.append(p_decl)
    if len(par_pds) > 0:
        var p_par_decl = _rewrite_where_param_refs_seal(
            prop, par_pds, empty_pds, True, dm
        )
        if p_par_decl != prop and p_par_decl != p_decl:
            out.append(p_par_decl)
            _collect_where_conformance_mirrors_seal(
                p_par_decl, fn_pds, par_pds, dm, diag, out
            )
    var p_idx = _rewrite_where_param_refs_seal(
        p_decl, fn_pds, par_pds, False, dm
    )
    if p_idx != p_decl and p_idx != prop:
        out.append(p_idx)
    _collect_where_conformance_mirrors_seal(
        p_decl, d0_pds, par_pds, dm, diag, out
    )
    if len(fn_pds) == 0 and len(par_pds) > 0:
        _collect_where_conformance_mirrors_seal(
            p_decl, par_pds, empty_pds, dm, diag, out
        )
    return out^


def _build_fn_assumption_spec_seal(
    fn_decl: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> SealedAssumptionSpec:
    var spec = SealedAssumptionSpec()
    if not dm.arenas.decls.is_valid_id(fn_decl):
        return spec^
    var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var pdecl = dm.arenas.decls.get_entry(fn_decl).parent_decl
    var fn_pds = List[DeclId]()
    var par_pds = List[DeclId]()
    var par_props = List[ParamExprId]()
    var fn_props = List[ParamExprId]()
    var decls_to_scan = List[DeclId]()

    if dm.arenas.decls.is_valid_id(pdecl) and dm.arenas.decls.has_signature(
        pdecl
    ):
        decls_to_scan.append(pdecl)
        var pp_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(pdecl).param_decls
        )
        for i in range(len(pp_v)):
            par_pds.append(pp_v[i])
        var pwcs = dm.arenas.decls.constraints_view(
            dm.arenas.decls.get_signature(pdecl).where_constraints
        )
        for i in range(len(pwcs)):
            if dm.arenas.constraints.is_valid_id(pwcs[i]):
                par_props.append(dm.arenas.constraints.get(pwcs[i]).proposition)

    if dm.arenas.decls.has_signature(fn_decl):
        decls_to_scan.append(fn_decl)
        var fp_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(fn_decl).param_decls
        )
        for i in range(len(fp_v)):
            fn_pds.append(fp_v[i])
        var fwcs = dm.arenas.decls.constraints_view(
            dm.arenas.decls.get_signature(fn_decl).where_constraints
        )
        for i in range(len(fwcs)):
            if dm.arenas.constraints.is_valid_id(fwcs[i]):
                fn_props.append(dm.arenas.constraints.get(fwcs[i]).proposition)

    # Bridge `param_decl_ref` / `param_index_ref` spellings (for `install_fn_where_assumptions_phase5`)
    for di in range(len(decls_to_scan)):
        var d = decls_to_scan[di]
        var pds_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(d).param_decls
        )
        var pd_list = List[DeclId](capacity=len(pds_v))
        for pi in range(len(pds_v)):
            pd_list.append(pds_v[pi])
        for pi in range(len(pd_list)):
            var pd = pd_list[pi]
            if not dm.arenas.decls.is_valid_id(pd):
                continue
            var sig_t = dm.arenas.decls.get_signature(
                pd
            ).type_id if dm.arenas.decls.has_signature(pd) else TypeId.INVALID
            var is_non_int_param = False
            if sig_t.is_valid():
                var stc = _canon_tid_p5(dm, sig_t)
                if stc.is_valid():
                    match dm.arenas.types.get(stc).kind:
                        case (
                            .type_type()
                            | .trait_type(_)
                            | .trait_intersection(_)
                            | .some_trait(_)
                            | .param_list_type(_)
                            | .origin_type(_)
                            | .origin_set_type()
                            | .meta_type(_)
                        ):
                            is_non_int_param = True
                        case _:
                            pass
            if is_non_int_param:
                continue
            var pe_idx = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(pd, idx_tid)
            )
            var pe_inv = dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(pd, TypeId.INVALID)
            )
            if sig_t.is_valid() and sig_t != idx_tid:
                var pe_sig = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(pd, sig_t)
                )
                spec.eq_pairs.append((pe_sig, pe_idx))
                spec.eq_pairs.append((pe_sig, pe_inv))
            else:
                spec.eq_pairs.append((pe_idx, pe_inv))
            if d == fn_decl:
                var pir_idx = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_index_ref(0, UInt16(pi), idx_tid)
                )
                spec.eq_pairs.append((pe_idx, pir_idx))
                if sig_t.is_valid() and sig_t != idx_tid:
                    var pir_sig = dm.arenas.param_exprs.intern(
                        ParamExprNode.param_index_ref(0, UInt16(pi), sig_t)
                    )
                    spec.eq_pairs.append((pe_idx, pir_sig))

    if len(fn_pds) > 0:
        _push_param_decl_trait_bounds_seal(fn_pds, 0, dm, spec)
    if len(par_pds) > 0:
        _push_param_decl_trait_bounds_seal(par_pds, 1, dm, spec)
        if len(fn_pds) == 0:
            _push_param_decl_trait_bounds_seal(par_pds, 0, dm, spec)

    var empty_pds = List[DeclId]()
    for i in range(len(par_props)):
        var p0 = par_props[i]
        var p_decl = _rewrite_where_param_refs_seal(
            p0, par_pds, empty_pds, True, dm
        )
        spec.props.append(p_decl)
        if len(fn_pds) == 0 and p0 != p_decl:
            spec.props.append(p0)
        var p_idx1 = _rewrite_where_param_refs_seal(
            p_decl, fn_pds, par_pds, False, dm
        )
        if p_idx1 != p_decl:
            spec.props.append(p_idx1)
        if len(fn_pds) == 0 and len(par_pds) > 0:
            var p_idx0 = _rewrite_where_param_refs_seal(
                p_decl, par_pds, empty_pds, False, dm
            )
            if p_idx0 != p_decl and p_idx0 != p_idx1 and p_idx0 != p0:
                spec.props.append(p_idx0)
        var mirrors = List[ParamExprId]()
        _collect_where_conformance_mirrors_seal(
            p_decl, fn_pds, par_pds, dm, diag, mirrors
        )
        if len(fn_pds) == 0 and len(par_pds) > 0:
            _collect_where_conformance_mirrors_seal(
                p_decl, par_pds, empty_pds, dm, diag, mirrors
            )
        for mi in range(len(mirrors)):
            spec.props.append(mirrors[mi])

    var d0_pds = fn_pds.copy() if len(fn_pds) > 0 else par_pds.copy()
    var d1_pds = par_pds.copy()
    for i in range(len(fn_props)):
        var p0 = fn_props[i]
        spec.props.append(p0)
        var p_decl = _rewrite_where_param_refs_seal(
            p0, d0_pds, d1_pds, True, dm
        )
        if p_decl != p0:
            spec.props.append(p_decl)
        var p_idx = _rewrite_where_param_refs_seal(
            p_decl, fn_pds, par_pds, False, dm
        )
        if p_idx != p0 and p_idx != p_decl:
            spec.props.append(p_idx)
        if len(fn_pds) == 0 and len(par_pds) > 0:
            var p_idx0 = _rewrite_where_param_refs_seal(
                p_decl, par_pds, empty_pds, False, dm
            )
            if p_idx0 != p0 and p_idx0 != p_decl and p_idx0 != p_idx:
                spec.props.append(p_idx0)
        var mirrors = List[ParamExprId]()
        _collect_where_conformance_mirrors_seal(
            p_decl, fn_pds, par_pds, dm, diag, mirrors
        )
        if p0 != p_decl:
            _collect_where_conformance_mirrors_seal(
                p0, d0_pds, d1_pds, dm, diag, mirrors
            )
        if len(fn_pds) == 0 and len(par_pds) > 0:
            _collect_where_conformance_mirrors_seal(
                p_decl, par_pds, empty_pds, dm, diag, mirrors
            )
        for mi in range(len(mirrors)):
            spec.props.append(mirrors[mi])

    return spec^


def _seal_fn_ast_stmts(
    fn_decl: DeclId,
    fid: FileId,
    ast_idx: UInt32,
    body_span: SliceSpan,
    fn_scope: ScopeId,
    fn_pds: List[DeclId],
    par_pds: List[DeclId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    mut sealed: Phase5SealedData,
):
    """Pre-lowers `comptime assert` / `comptime if` condition PEs, their
    `WhereAssumptionSet` mirrors, and explicit call parameter `OriginId`s for a
    function body so Phase 5 never calls `dm._lower_ast_to_*`.
    """
    var stmt_work = List[StmtId]()
    var bsv = dm.files.asts[Int(ast_idx)].view_stmt_ids(body_span)
    for i in range(len(bsv) - 1, -1, -1):
        stmt_work.append(bsv[i])

    var expr_to_scan_calls = List[ExprId]()

    var steps = 0
    while len(stmt_work) > 0 and steps < 16384:
        steps += 1
        var sid = stmt_work.pop()
        if not sid.is_valid():
            continue
        var snode = dm.files.asts[Int(ast_idx)].get_stmt(sid)
        match snode.kind:
            case .assert_stmt(cond_e, msg_e, is_ct):
                if is_ct and cond_e.is_valid():
                    var ekey = p3_expr_key(fid, cond_e)
                    var pe_ca = ParamExprId.INVALID
                    if case .some(cv_ca) = phase3.typed_info.expr_cvalues.find(
                        ekey
                    ):
                        if case .some(.symbolic_param_expr(spe)) = cv_ca.pval:
                            pe_ca = spe
                    if not pe_ca.is_valid() and fn_scope.is_valid():
                        var sp_s = diag.begin_spec_scope()
                        try:
                            pe_ca = dm._lower_ast_to_param_expr(
                                diag, fid, ast_idx, cond_e, fn_scope, snode.span
                            )[0]
                        except:
                            pe_ca = ParamExprId.INVALID
                        diag.end_spec_scope_rollback(sp_s)
                    if pe_ca.is_valid():
                        sealed.ast_param_exprs[ekey] = pe_ca
                        var mkey = (UInt64(fn_decl.raw) << 32) | UInt64(
                            pe_ca.raw
                        )
                        if mkey not in sealed.prop_mirrors:
                            var sp_m = diag.begin_spec_scope()
                            sealed.prop_mirrors[
                                mkey
                            ] = _expand_prop_mirrors_seal(
                                pe_ca, fn_pds, par_pds, dm, diag
                            )
                            diag.end_spec_scope_rollback(sp_m)
                else:
                    if cond_e.is_valid():
                        expr_to_scan_calls.append(cond_e)
                    if msg_e.is_valid():
                        expr_to_scan_calls.append(msg_e)
            case .if_stmt(arms_span, else_span, is_ct):
                var esv = dm.files.asts[Int(ast_idx)].view_stmt_ids(else_span)
                for i in range(len(esv) - 1, -1, -1):
                    stmt_work.append(esv[i])
                var av = dm.files.asts[Int(ast_idx)].view_if_arms(arms_span)
                var arms = List[AstIfArm](capacity=len(av))
                for i in range(len(av)):
                    arms.append(av[i])
                for i in range(len(arms) - 1, -1, -1):
                    var abv = dm.files.asts[Int(ast_idx)].view_stmt_ids(
                        arms[i].body
                    )
                    for j in range(len(abv) - 1, -1, -1):
                        stmt_work.append(abv[j])
                for i in range(len(arms)):
                    var cv = dm.files.asts[Int(ast_idx)].view_cond_clauses(
                        arms[i].clauses
                    )
                    var cls = List[AstCondClause](capacity=len(cv))
                    for j in range(len(cv)):
                        cls.append(cv[j])
                    for j in range(len(cls)):
                        if cls[j].expr.is_valid():
                            expr_to_scan_calls.append(cls[j].expr)
                            if is_ct and j == 0 and not cls[j].is_pattern:
                                var ekey = p3_expr_key(fid, cls[j].expr)
                                var pe_arm = ParamExprId.INVALID
                                if case .some(cv_a) = (
                                    phase3.typed_info.expr_cvalues.find(ekey)
                                ):
                                    if case .some(.symbolic_param_expr(spe)) = (
                                        cv_a.pval
                                    ):
                                        pe_arm = spe
                                if (
                                    not pe_arm.is_valid()
                                    and fn_scope.is_valid()
                                ):
                                    var sp_s = diag.begin_spec_scope()
                                    try:
                                        pe_arm = dm._lower_ast_to_param_expr(
                                            diag,
                                            fid,
                                            ast_idx,
                                            cls[j].expr,
                                            fn_scope,
                                            snode.span,
                                        )[0]
                                    except:
                                        pe_arm = ParamExprId.INVALID
                                    diag.end_spec_scope_rollback(sp_s)
                                if pe_arm.is_valid():
                                    sealed.ast_param_exprs[ekey] = pe_arm
                                    var mkey = (
                                        UInt64(fn_decl.raw) << 32
                                    ) | UInt64(pe_arm.raw)
                                    if mkey not in sealed.prop_mirrors:
                                        var sp_m = diag.begin_spec_scope()
                                        sealed.prop_mirrors[
                                            mkey
                                        ] = _expand_prop_mirrors_seal(
                                            pe_arm, fn_pds, par_pds, dm, diag
                                        )
                                        diag.end_spec_scope_rollback(sp_m)
            case .guard_stmt(clauses_span, else_span, _):
                var esv = dm.files.asts[Int(ast_idx)].view_stmt_ids(else_span)
                for i in range(len(esv) - 1, -1, -1):
                    stmt_work.append(esv[i])
                var cv = dm.files.asts[Int(ast_idx)].view_cond_clauses(
                    clauses_span
                )
                for j in range(len(cv)):
                    if cv[j].expr.is_valid():
                        expr_to_scan_calls.append(cv[j].expr)
            case .match_stmt(scrut, cases_span, _):
                if scrut.is_valid():
                    expr_to_scan_calls.append(scrut)
                var mcv = dm.files.asts[Int(ast_idx)].view_match_cases(
                    cases_span
                )
                var cases = List[AstMatchCase](capacity=len(mcv))
                for i in range(len(mcv)):
                    cases.append(mcv[i])
                for i in range(len(cases) - 1, -1, -1):
                    if cases[i].guard_expr.is_valid():
                        expr_to_scan_calls.append(cases[i].guard_expr)
                    var cbv = dm.files.asts[Int(ast_idx)].view_stmt_ids(
                        cases[i].body
                    )
                    for j in range(len(cbv) - 1, -1, -1):
                        stmt_work.append(cbv[j])
            case .while_stmt(clauses_span, body_s, else_s):
                var esv = dm.files.asts[Int(ast_idx)].view_stmt_ids(else_s)
                for i in range(len(esv) - 1, -1, -1):
                    stmt_work.append(esv[i])
                var wbv = dm.files.asts[Int(ast_idx)].view_stmt_ids(body_s)
                for i in range(len(wbv) - 1, -1, -1):
                    stmt_work.append(wbv[i])
                var cv = dm.files.asts[Int(ast_idx)].view_cond_clauses(
                    clauses_span
                )
                for j in range(len(cv)):
                    if cv[j].expr.is_valid():
                        expr_to_scan_calls.append(cv[j].expr)
            case .for_stmt(_, it_e, body_s, else_s, _):
                if it_e.is_valid():
                    expr_to_scan_calls.append(it_e)
                var esv = dm.files.asts[Int(ast_idx)].view_stmt_ids(else_s)
                for i in range(len(esv) - 1, -1, -1):
                    stmt_work.append(esv[i])
                var fbv = dm.files.asts[Int(ast_idx)].view_stmt_ids(body_s)
                for i in range(len(fbv) - 1, -1, -1):
                    stmt_work.append(fbv[i])
            case .try_stmt(body_s, exc_s, else_s, fin_s):
                var fsv = dm.files.asts[Int(ast_idx)].view_stmt_ids(fin_s)
                for i in range(len(fsv) - 1, -1, -1):
                    stmt_work.append(fsv[i])
                var esv = dm.files.asts[Int(ast_idx)].view_stmt_ids(else_s)
                for i in range(len(esv) - 1, -1, -1):
                    stmt_work.append(esv[i])
                var exv = dm.files.asts[Int(ast_idx)].view_excepts(exc_s)
                var exs = List[AstExceptClause](capacity=len(exv))
                for i in range(len(exv)):
                    exs.append(exv[i])
                for i in range(len(exs) - 1, -1, -1):
                    var xbv = dm.files.asts[Int(ast_idx)].view_stmt_ids(
                        exs[i].body
                    )
                    for j in range(len(xbv) - 1, -1, -1):
                        stmt_work.append(xbv[j])
                var tbv = dm.files.asts[Int(ast_idx)].view_stmt_ids(body_s)
                for i in range(len(tbv) - 1, -1, -1):
                    stmt_work.append(tbv[i])
            case .with_stmt(items_s, body_s):
                var wiv = dm.files.asts[Int(ast_idx)].view_with_items(items_s)
                for i in range(len(wiv)):
                    if wiv[i].context_expr.is_valid():
                        expr_to_scan_calls.append(wiv[i].context_expr)
                var wbv = dm.files.asts[Int(ast_idx)].view_stmt_ids(body_s)
                for i in range(len(wbv) - 1, -1, -1):
                    stmt_work.append(wbv[i])
            case .var_decl(_, _, _, init_e, _):
                if init_e.is_valid():
                    expr_to_scan_calls.append(init_e)
            case .expr_stmt(e):
                if e.is_valid():
                    expr_to_scan_calls.append(e)
            case .return_stmt(e) | .raise_stmt(e) | .yield_stmt(e):
                if e.is_valid():
                    expr_to_scan_calls.append(e)
            case _:
                pass

    # Pre-lower explicit call parameter origin arguments `callee[o_arg](...)`
    if fn_scope.is_valid():
        var e_steps = 0
        while len(expr_to_scan_calls) > 0 and e_steps < 32768:
            e_steps += 1
            var e = dm.files.asts[Int(ast_idx)].unwrap_parens(
                expr_to_scan_calls.pop()
            )
            if not e.is_valid():
                continue
            var enode = dm.files.asts[Int(ast_idx)].get_expr(e)
            match enode.kind:
                case .call(callee, args_sp):
                    var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
                    if cu.is_valid():
                        if case .subscript(sb, psp) = (
                            dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                        ):
                            var sb_copy = sb
                            var enode_span = enode.span
                            var pav = dm.files.asts[
                                Int(ast_idx)
                            ].view_call_args(psp)
                            var p_es = List[ExprId](capacity=len(pav))
                            for pi in range(len(pav)):
                                p_es.append(pav[pi].value)
                            for pi in range(len(p_es)):
                                var pk = p3_expr_key(fid, p_es[pi])
                                if pk not in sealed.ast_origins:
                                    var sp_o = diag.begin_spec_scope()
                                    var p_oid = dm._lower_ast_to_origin_id(
                                        diag,
                                        fid,
                                        ast_idx,
                                        p_es[pi],
                                        fn_scope,
                                        enode_span,
                                    )
                                    diag.end_spec_scope_rollback(sp_o)
                                    if p_oid.is_valid():
                                        sealed.ast_origins[pk] = p_oid
                            expr_to_scan_calls.append(sb_copy)
                        else:
                            expr_to_scan_calls.append(callee)
                    var av = dm.files.asts[Int(ast_idx)].view_call_args(args_sp)
                    for i in range(len(av)):
                        if av[i].value.is_valid():
                            expr_to_scan_calls.append(av[i].value)
                case .binary_op(_, l, r):
                    if l.is_valid():
                        expr_to_scan_calls.append(l)
                    if r.is_valid():
                        expr_to_scan_calls.append(r)
                case .unary_op(_, inner) | .attr_ref(inner, _, _):
                    if inner.is_valid():
                        expr_to_scan_calls.append(inner)
                case .subscript(sb, asp):
                    if sb.is_valid():
                        expr_to_scan_calls.append(sb)
                    var av = dm.files.asts[Int(ast_idx)].view_call_args(asp)
                    for i in range(len(av)):
                        if av[i].value.is_valid():
                            expr_to_scan_calls.append(av[i].value)
                case .if_else(t_e, c_e, f_e):
                    if t_e.is_valid():
                        expr_to_scan_calls.append(t_e)
                    if c_e.is_valid():
                        expr_to_scan_calls.append(c_e)
                    if f_e.is_valid():
                        expr_to_scan_calls.append(f_e)
                case .tuple_lit(esp) | .list_lit(esp) | .chained_cmp(esp, _):
                    var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(esp)
                    for i in range(len(ev)):
                        if ev[i].is_valid():
                            expr_to_scan_calls.append(ev[i])
                case .lambda_expr(_, body_e):
                    if body_e.is_valid():
                        expr_to_scan_calls.append(body_e)
                case _:
                    pass


def _seal_well_known_std(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut sealed: Phase5SealedData,
):
    var sp = diag.begin_spec_scope()
    sealed.type_type_tid = dm.arenas.types.type_type()
    sealed.mlir_index_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    sealed.bool_true_pe = dm.arenas.param_exprs.make_bool(True)

    var trait_kinds: List[StdSymbolKind] = [
        StdSymbolKind.deinitable,
        StdSymbolKind.trivial_register_passable,
        StdSymbolKind.register_passable,
        StdSymbolKind.implicitly_copyable,
        StdSymbolKind.copyable,
        StdSymbolKind.movable,
        StdSymbolKind.writable,
        StdSymbolKind.equatable,
        StdSymbolKind.hashable,
        StdSymbolKind.any_type,
    ]
    var inl = ApplyInlinerMemo()
    var empty_ctx = EvalContext()
    for ti in range(len(trait_kinds)):
        var kind = trait_kinds[ti]
        var found_hd = DeclId.INVALID
        var pd = dm.arenas.std_symbols.primary_decl_for_kind(kind)
        if (
            dm.arenas.decls.is_valid_id(pd)
            and dm.is_std_package_decl(pd)
            and dm.arenas.decls.get_entry(pd).kind == DeclKind.trait_decl
        ):
            found_hd = pd
        else:
            var sym = dm.arenas.interner.intern(StdSymbols.canonical_name(kind))
            var hits = dm.lookup_prelude_symbol(diag, sym)
            for hi in range(len(hits)):
                var hd = unwrap_import_decl(
                    dm, diag, hits[hi], FileSpan.INVALID, emit_diag=False
                )
                if (
                    dm.arenas.decls.is_valid_id(hd)
                    and dm.is_std_package_decl(hd)
                    and dm.arenas.decls.get_entry(hd).kind
                    == DeclKind.trait_decl
                ):
                    found_hd = hd
                    break
        if dm.arenas.decls.is_valid_id(found_hd):
            if not dm.arenas.decls.has_signature(
                found_hd
            ) and not dm.active_decls.contains(found_hd):
                try:
                    _ = dm.resolve_decl_signature(
                        diag, found_hd, FileSpan.INVALID
                    )
                except:
                    pass
            var tref = dm.arenas.traits.intern_simple(found_hd)
            var ttid = dm.arenas.types.intern(TypeKind.trait_type(tref))
            sealed.std_trait_types[kind] = ttid

    var struct_kinds: List[StdSymbolKind] = [
        StdSymbolKind.tuple,
        StdSymbolKind.optional,
        StdSymbolKind.optional_reg,
        StdSymbolKind.maybe_uninit,
        StdSymbolKind.variant,
        StdSymbolKind.error,
        StdSymbolKind.mlir_type_struct,
        StdSymbolKind.string,
        StdSymbolKind.string_span,
        StdSymbolKind.int_type,
        StdSymbolKind.bool_type,
    ]
    for si in range(len(struct_kinds)):
        var kind = struct_kinds[si]
        var found_hd = DeclId.INVALID
        var pd = dm.arenas.std_symbols.primary_decl_for_kind(kind)
        if (
            dm.arenas.decls.is_valid_id(pd)
            and dm.is_std_package_decl(pd)
            and dm.arenas.decls.get_entry(pd).kind == DeclKind.struct_decl
        ):
            found_hd = pd
        else:
            var sym = dm.arenas.interner.intern(StdSymbols.canonical_name(kind))
            var hits = dm.lookup_prelude_symbol(diag, sym)
            for hi in range(len(hits)):
                var hd = unwrap_import_decl(
                    dm, diag, hits[hi], FileSpan.INVALID, emit_diag=False
                )
                if (
                    dm.arenas.decls.is_valid_id(hd)
                    and dm.is_std_package_decl(hd)
                    and dm.arenas.decls.get_entry(hd).kind
                    == DeclKind.struct_decl
                ):
                    found_hd = hd
                    break
        if dm.arenas.decls.is_valid_id(found_hd):
            if not dm.arenas.decls.has_signature(
                found_hd
            ) and not dm.active_decls.contains(found_hd):
                try:
                    _ = dm.resolve_decl_signature(
                        diag, found_hd, FileSpan.INVALID
                    )
                except:
                    pass
            _ = register_struct_and_injected_conformances(
                dm, diag, empty_ctx, inl, found_hd, FileSpan.INVALID
            )
            sealed.std_struct_decls[kind] = found_hd
            if kind == StdSymbolKind.error:
                sealed.std_error_tid = dm.arenas.types.intern(
                    TypeKind.struct_type(found_hd, SliceSpan.EMPTY)
                )
            elif kind == StdSymbolKind.mlir_type_struct:
                sealed.std_mlir_type_tid = dm.arenas.types.intern(
                    TypeKind.struct_type(found_hd, SliceSpan.EMPTY)
                )
    diag.end_spec_scope_rollback(sp)


def _seal_type_closure(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut work_tids: List[TypeId],
    mut sealed: Phase5SealedData,
):
    """Materializes all reachable nominal structs/enums/unions, pre-computes
    substituted generic field & union payload types, SIMD canonicalizations,
    and warms context-free conformance caches.
    """
    var sp = diag.begin_spec_scope()
    var seen_tids = Set[TypeId]()
    var seen_decls = Set[DeclId]()
    var inl = ApplyInlinerMemo()
    var empty_ctx = EvalContext()

    var warm_traits = List[TypeId]()
    var warm_kinds: List[StdSymbolKind] = [
        StdSymbolKind.deinitable,
        StdSymbolKind.trivial_register_passable,
        StdSymbolKind.implicitly_copyable,
        StdSymbolKind.copyable,
        StdSymbolKind.movable,
        StdSymbolKind.writable,
    ]
    for wi in range(len(warm_kinds)):
        if case .some(wt) = sealed.std_trait_types.find(warm_kinds[wi]):
            warm_traits.append(wt)
    var deinit_tid = sealed.std_trait_types.find(
        StdSymbolKind.deinitable
    ).or_else(TypeId.INVALID)

    var steps = 0
    while len(work_tids) > 0 and steps < 32768:
        steps += 1
        var raw_tid = work_tids.pop()
        if not raw_tid.is_valid():
            continue
        var ct = _canon_tid_p5(dm, raw_tid)
        if not ct.is_valid() or ct in seen_tids:
            continue
        seen_tids.add(ct)
        if dm.arenas.types.is_error_type(ct):
            continue

        var simdc = canonicalize_simd_type_for_unify(dm, ct)
        if simdc.is_valid() and simdc != ct:
            sealed.canon_simd_types[ct] = simdc
            work_tids.append(simdc)

        var tk = dm.arenas.types.get(ct).kind
        match tk:
            case .ref_type(it, _, _) | .meta_type(it) | .some_trait(
                it
            ) | .generator_type(_, it, _) | .param_list_type(it):
                if it.is_valid():
                    work_tids.append(it)
            case .fn_type(_, args_sp, ret_t, midx):
                if ret_t.is_valid():
                    work_tids.append(ret_t)
                var av = dm.arenas.types.fn_param_slice_view(args_sp)
                for ai in range(len(av)):
                    if av[ai].type_id.is_valid():
                        work_tids.append(av[ai].type_id)
                if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
                    var err_t = dm.arenas.types.fn_metadata(midx).error_type
                    if err_t.is_valid():
                        work_tids.append(err_t)
            case .tuple_type(esp):
                var ev = dm.arenas.types.type_slice_view(esp)
                for i in range(len(ev)):
                    if ev[i].is_valid():
                        work_tids.append(ev[i])
            case .type_projection(bt, md, _):
                if bt.is_valid():
                    work_tids.append(bt)
                var mdu = unwrap_import_decl(
                    dm, diag, md, FileSpan.INVALID, emit_diag=False
                )
                if dm.arenas.decls.is_valid_id(mdu):
                    if not dm.arenas.decls.has_signature(
                        mdu
                    ) and not dm.active_decls.contains(mdu):
                        try:
                            _ = dm.resolve_decl_signature(
                                diag, mdu, FileSpan.INVALID
                            )
                        except:
                            pass
                    if not dm.arenas.decls.has_body(
                        mdu
                    ) and not dm.active_decls.contains(mdu):
                        try:
                            _ = dm.materialize_decl_body(
                                diag, mdu, FileSpan.INVALID
                            )
                        except:
                            pass
            case .struct_type(sd_raw, pspan):
                var sd = unwrap_import_decl(
                    dm, diag, sd_raw, FileSpan.INVALID, emit_diag=False
                )
                if not dm.arenas.decls.is_valid_id(sd):
                    continue
                if sd not in seen_decls:
                    seen_decls.add(sd)
                    if not dm.arenas.decls.has_signature(
                        sd
                    ) and not dm.active_decls.contains(sd):
                        try:
                            _ = dm.resolve_decl_signature(
                                diag, sd, FileSpan.INVALID
                            )
                        except:
                            pass
                    if not dm.arenas.decls.has_body(
                        sd
                    ) and not dm.active_decls.contains(sd):
                        try:
                            _ = dm.materialize_decl_body(
                                diag, sd, FileSpan.INVALID
                            )
                        except:
                            pass
                    if not dm.arenas.decls.get_entry(sd).is_erroneous:
                        _ = register_struct_and_injected_conformances(
                            dm, diag, empty_ctx, inl, sd, FileSpan.INVALID
                        )
                    _preintern_enum_like_case_names(dm, sd)
                    if dm.arenas.decls.has_body(sd):
                        var chv = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_body(sd).child_decls
                        )
                        var chs = List[DeclId](capacity=len(chv))
                        for ci in range(len(chv)):
                            chs.append(chv[ci])
                        for ci in range(len(chs)):
                            var cd = chs[ci]
                            if not dm.arenas.decls.is_valid_id(cd):
                                continue
                            var ck = dm.arenas.decls.get_entry(cd).kind
                            if (
                                ck == DeclKind.field_decl
                                or ck == DeclKind.enum_case_decl
                                or ck == DeclKind.alias_decl
                                or ck == DeclKind.fn_decl
                            ):
                                if not dm.arenas.decls.has_signature(
                                    cd
                                ) and not dm.active_decls.contains(cd):
                                    try:
                                        _ = dm.resolve_decl_signature(
                                            diag, cd, FileSpan.INVALID
                                        )
                                    except:
                                        pass
                                if (
                                    ck == DeclKind.alias_decl
                                    and not dm.arenas.decls.has_body(cd)
                                    and not dm.active_decls.contains(cd)
                                ):
                                    try:
                                        _ = dm.materialize_decl_body(
                                            diag, cd, FileSpan.INVALID
                                        )
                                    except:
                                        pass

                # Pre-substitute fields & union payloads for this instantiated `struct_type(sd, pspan)`
                if not pspan.is_empty():
                    var pv_v = dm.arenas.types.param_slice_view(pspan)
                    var pv_c = List[ParamExprId](capacity=len(pv_v))
                    for pi in range(len(pv_v)):
                        pv_c.append(pv_v[pi])
                    for pi in range(len(pv_c)):
                        _collect_pe_types_into(dm, pv_c[pi], work_tids, 0)
                if dm.arenas.decls.has_body(sd):
                    var chv = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_body(sd).child_decls
                    )
                    var chs = List[DeclId](capacity=len(chv))
                    for ci in range(len(chv)):
                        chs.append(chv[ci])
                    for ci in range(len(chs)):
                        var cd = chs[ci]
                        if not dm.arenas.decls.is_valid_id(
                            cd
                        ) or not dm.arenas.decls.has_signature(cd):
                            continue
                        var ck = dm.arenas.decls.get_entry(cd).kind
                        if ck == DeclKind.field_decl:
                            var ftid = dm.arenas.decls.get_signature(cd).type_id
                            if ftid.is_valid():
                                if not pspan.is_empty():
                                    var sub_ft = subst_struct_field_type_mut(
                                        ftid, sd, pspan, dm, 0
                                    )
                                    if sub_ft.is_valid():
                                        var cft = _canon_tid_p5(dm, ftid)
                                        if cft.is_valid():
                                            sealed.subst_field_types[
                                                (UInt64(ct.raw) << 32)
                                                | UInt64(cft.raw)
                                            ] = sub_ft
                                        sealed.subst_field_types[
                                            (UInt64(ct.raw) << 32)
                                            | UInt64(ftid.raw)
                                        ] = sub_ft
                                        work_tids.append(sub_ft)
                                else:
                                    work_tids.append(ftid)
                        elif ck == DeclKind.enum_case_decl:
                            var ctid = _canon_tid_p5(
                                dm, dm.arenas.decls.get_signature(cd).type_id
                            )
                            if ctid.is_valid():
                                if case .tuple_type(ptsp) = (
                                    dm.arenas.types.get(ctid).kind
                                ):
                                    var ptv = dm.arenas.types.type_slice_view(
                                        ptsp
                                    )
                                    var pts = List[TypeId](capacity=len(ptv))
                                    for pi in range(len(ptv)):
                                        pts.append(ptv[pi])
                                    for pi in range(len(pts)):
                                        if not pspan.is_empty():
                                            var sub_pt = (
                                                subst_struct_field_type_mut(
                                                    pts[pi], sd, pspan, dm, 0
                                                )
                                            )
                                            if sub_pt.is_valid():
                                                var cpt = _canon_tid_p5(
                                                    dm, pts[pi]
                                                )
                                                if cpt.is_valid():
                                                    sealed.subst_field_types[
                                                        (UInt64(ct.raw) << 32)
                                                        | UInt64(cpt.raw)
                                                    ] = sub_pt
                                                work_tids.append(sub_pt)
                                        else:
                                            work_tids.append(pts[pi])

                # Warm context-free conformance cache & Deinitable failing constraints
                if not dm.arenas.decls.get_entry(sd).is_erroneous:
                    for wi in range(len(warm_traits)):
                        var wt = warm_traits[wi]
                        var is_deinit = wt == deinit_tid
                        empty_ctx.budget.steps_used = 0
                        var qres = check_trait_conformance_sema(
                            dm,
                            diag,
                            empty_ctx,
                            ct,
                            wt,
                            FileSpan.INVALID,
                            collect_details=is_deinit,
                        )
                        if (
                            is_deinit
                            and qres.verdict != TriBool.yes
                            and not qres.failing_constraints.is_empty()
                        ):
                            sealed.deinit_failing_constraints[
                                ct
                            ] = qres.failing_constraints
            case _:
                pass

    diag.end_spec_scope_rollback(sp)


def _unquote_case_name_p5(raw: String) -> String:
    var n = raw.byte_length()
    if n >= 2:
        var b = raw.as_bytes()
        if (b[0] == 34 and b[n - 1] == 34) or (b[0] == 39 and b[n - 1] == 39):
            return String(raw[byte = 1 : n - 1])
    return raw.copy()


def _preintern_enum_like_case_names(mut dm: DeclMaterializer, sd: DeclId):
    """Pre-interns unquoted case names from `comptime _enum_case_names` so
    `match_space.mojo` can resolve them with read-only `interner.lookup`.
    """
    if not dm.arenas.decls.is_valid_id(sd) or not dm.arenas.decls.has_body(sd):
        return
    var chv = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_body(sd).child_decls
    )
    var cn_decl = DeclId.INVALID
    for i in range(len(chv)):
        var cd = chv[i]
        if not dm.arenas.decls.is_valid_id(cd):
            continue
        var nm = dm.arenas.interner.resolve_ref(
            dm.arenas.decls.get_entry(cd).name_sym
        )
        if nm == "_enum_case_names":
            cn_decl = cd
            break
    if not cn_decl.is_valid():
        return
    var raw_syms = List[UInt32]()
    if case .some(aref) = dm.decl_ast_ref.find(cn_decl):
        if dm.files.has_file(aref[0]):
            var ai = dm.files.entries[Int(aref[0].raw)].ast_idx
            if ai != 0xFFFF_FFFF and Int(ai) < len(dm.files.asts):
                ref ast = dm.files.asts[Int(ai)]
                if case .comptime_decl(cdi) = ast.get_stmt(aref[1]).kind:
                    var init_e = ast.get_comptime_decl(cdi).init_expr
                    var ew: List[ExprId] = [init_e]
                    var steps = 0
                    while len(ew) > 0 and steps < 128:
                        steps += 1
                        var cur = ast.unwrap_parens(ew.pop())
                        if not cur.is_valid():
                            continue
                        var ek = ast.get_expr(cur).kind
                        match ek:
                            case .string_lit(sspan, _):
                                var sv = ast.view_syms(sspan)
                                if len(sv) > 0 and sv[0] != 0:
                                    raw_syms.append(sv[0])
                            case .attr_ref(ab, _, _):
                                ew.append(ab)
                            case .call(cb, cas):
                                var av = ast.view_call_args(cas)
                                for k in range(len(av) - 1, -1, -1):
                                    ew.append(av[k].value)
                                ew.append(cb)
                            case .subscript(sb, sas):
                                var av = ast.view_call_args(sas)
                                for k in range(len(av) - 1, -1, -1):
                                    ew.append(av[k].value)
                                ew.append(sb)
                            case .tuple_lit(sp) | .list_lit(sp):
                                var ev = ast.view_expr_ids(sp)
                                for k in range(len(ev) - 1, -1, -1):
                                    ew.append(ev[k])
                            case _:
                                pass
    for i in range(len(raw_syms)):
        var unq = _unquote_case_name_p5(
            String(dm.arenas.interner.resolve_ref(raw_syms[i]))
        )
        if unq.byte_length() > 0:
            _ = dm.arenas.interner.intern(unq)


def seal_for_phase5(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    source_file_decls: List[DeclId],
    phase3: Phase3Summary,
    phase4: Phase4Summary,
) -> Phase5SealedData:
    """Seals `dm` ahead of Phase 5 so `run_phase5_lifetimes` and all modules in
    `src/mo_check/lifetimes/*.mojo` take `dm` strictly by **`imm`**.
    """
    _ = phase4
    var sealed = Phase5SealedData()
    _seal_well_known_std(dm, diag, sealed)

    var sp_all = diag.begin_spec_scope()
    var work_decls = List[DeclId]()
    for i in range(len(source_file_decls) - 1, -1, -1):
        work_decls.append(source_file_decls[i])
    var seen_decls = Set[DeclId]()
    var source_fns = List[DeclId]()
    var source_nominals = List[DeclId]()
    var work_tids = List[TypeId]()
    if sealed.std_error_tid.is_valid():
        work_tids.append(sealed.std_error_tid)

    # 1. Walk all source declarations, resolve signatures/bodies, register conformances,
    #    and pre-lower AST PEs, origins, and union payload types.
    var inl = ApplyInlinerMemo()
    var empty_ctx = EvalContext()
    while len(work_decls) > 0:
        var d = work_decls.pop()
        if not dm.arenas.decls.is_valid_id(d) or d in seen_decls:
            continue
        seen_decls.add(d)
        var ent = dm.arenas.decls.get_entry(d).copy()
        if ent.source_kind != DeclOriginSource.mojo_source:
            continue
        if not dm.arenas.decls.has_signature(
            d
        ) and not dm.active_decls.contains(d):
            try:
                _ = dm.resolve_decl_signature(diag, d, ent.span)
            except:
                pass
        if (
            ent.kind == DeclKind.file_module_decl
            or ent.kind == DeclKind.module_decl
            or ent.kind == DeclKind.package_decl
            or ent.kind == DeclKind.struct_decl
            or ent.kind == DeclKind.enum_decl
            or ent.kind == DeclKind.union_decl
            or ent.kind == DeclKind.trait_decl
            or ent.kind == DeclKind.extension_decl
        ):
            if not dm.arenas.decls.has_body(d) and not dm.active_decls.contains(
                d
            ):
                try:
                    _ = dm.materialize_decl_body(diag, d, ent.span)
                except:
                    pass
            if (
                ent.kind == DeclKind.struct_decl
                or ent.kind == DeclKind.enum_decl
                or ent.kind == DeclKind.union_decl
            ):
                source_nominals.append(d)
                if not dm.arenas.decls.get_entry(d).is_erroneous:
                    _ = register_struct_and_injected_conformances(
                        dm, diag, empty_ctx, inl, d, ent.span
                    )
                var nom_tid = dm.arenas.types.intern(
                    TypeKind.struct_type(d, SliceSpan.EMPTY)
                )
                work_tids.append(nom_tid)
                # Pre-resolve union case payload AST exprs for `sum_types.mojo`
                if ent.kind == DeclKind.union_decl:
                    if case .some(aref) = dm.decl_ast_ref.find(d):
                        var ufid = aref[0]
                        if dm.files.has_file(ufid):
                            var uai = dm.files.entries[Int(ufid.raw)].ast_idx
                            if uai != 0xFFFF_FFFF and Int(uai) < len(
                                dm.files.asts
                            ):
                                if case .type_decl(td_i) = (
                                    dm.files.asts[Int(uai)]
                                    .get_stmt(aref[1])
                                    .kind
                                ):
                                    var msc = dm.arenas.decls.get_signature(
                                        d
                                    ).members_scope if dm.arenas.decls.has_signature(
                                        d
                                    ) else ent.scope
                                    var ubv = dm.files.asts[
                                        Int(uai)
                                    ].view_stmt_ids(
                                        dm.files.asts[Int(uai)]
                                        .get_type_decl(td_i)
                                        .body
                                    )
                                    var ub_list = List[StmtId](
                                        capacity=len(ubv)
                                    )
                                    for ubi in range(len(ubv)):
                                        ub_list.append(ubv[ubi])
                                    for ubi in range(len(ub_list)):
                                        var cnode = dm.files.asts[
                                            Int(uai)
                                        ].get_stmt(ub_list[ubi])
                                        if case .enum_case_decl(
                                            _, psp, _, _
                                        ) = cnode.kind:
                                            var pev = dm.files.asts[
                                                Int(uai)
                                            ].view_expr_ids(psp)
                                            var pes_u = List[ExprId](
                                                capacity=len(pev)
                                            )
                                            for pei in range(len(pev)):
                                                pes_u.append(pev[pei])
                                            for pei in range(len(pes_u)):
                                                var pk_u = p3_expr_key(
                                                    ufid, pes_u[pei]
                                                )
                                                if (
                                                    pk_u
                                                    not in sealed.ast_resolved_types
                                                ):
                                                    try:
                                                        var r_u = dm._resolve_expr_for_cycles_and_type(
                                                            diag,
                                                            ufid,
                                                            uai,
                                                            pes_u[pei],
                                                            msc,
                                                            cnode.span,
                                                        )
                                                        if r_u[0]:
                                                            var rtid = r_u[
                                                                0
                                                            ].value()
                                                            sealed.ast_resolved_types[
                                                                pk_u
                                                            ] = rtid
                                                            work_tids.append(
                                                                rtid
                                                            )
                                                    except:
                                                        pass
            if dm.arenas.decls.has_body(d):
                var chv = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_body(d).child_decls
                )
                for ci in range(len(chv) - 1, -1, -1):
                    work_decls.append(chv[ci])
        elif ent.kind == DeclKind.fn_decl:
            source_fns.append(d)
            if dm.arenas.decls.has_signature(d):
                var fsig_t = dm.arenas.decls.get_signature(d).type_id
                if fsig_t.is_valid():
                    work_tids.append(fsig_t)
            if dm.arenas.decls.has_body(d):
                var chv = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_body(d).child_decls
                )
                for ci in range(len(chv) - 1, -1, -1):
                    work_decls.append(chv[ci])
        elif ent.kind == DeclKind.field_decl or ent.kind == DeclKind.var_decl:
            if dm.arenas.decls.has_signature(d):
                var ft = dm.arenas.decls.get_signature(d).type_id
                if ft.is_valid():
                    work_tids.append(ft)
        elif ent.kind == DeclKind.alias_decl:
            if not dm.arenas.decls.has_body(d) and not dm.active_decls.contains(
                d
            ):
                try:
                    _ = dm.materialize_decl_body(diag, d, ent.span)
                except:
                    pass

    # 2. Collect all Phase 3 typed_info TypeIds & callee decls
    for kv in phase3.typed_info.expr_cvalues.items():
        if kv.value.type_id.is_valid():
            work_tids.append(kv.value.type_id)
    for kv in phase3.typed_info.call_info.items():
        if kv.value.result_type.is_valid():
            work_tids.append(kv.value.result_type)
        if kv.value.error_type.is_valid():
            work_tids.append(kv.value.error_type)
        if kv.value.callee_fn_type.is_valid():
            work_tids.append(kv.value.callee_fn_type)
        if (
            dm.arenas.decls.is_valid_id(kv.value.callee_decl)
            and not dm.arenas.decls.has_signature(kv.value.callee_decl)
            and not dm.active_decls.contains(kv.value.callee_decl)
        ):
            try:
                _ = dm.resolve_decl_signature(
                    diag, kv.value.callee_decl, FileSpan.INVALID
                )
            except:
                pass
    for kv in phase3.typed_info.resolved_try_info.items():
        for i in range(len(kv.value.handler_bound_types)):
            if kv.value.handler_bound_types[i].is_valid():
                work_tids.append(kv.value.handler_bound_types[i])
        for i in range(len(kv.value.unhandled_types)):
            if kv.value.unhandled_types[i].is_valid():
                work_tids.append(kv.value.unhandled_types[i])
    for kv in phase3.typed_info.fn_local_bindings.items():
        for bi in range(len(kv.value)):
            if kv.value[bi].type_id.is_valid():
                work_tids.append(kv.value[bi].type_id)
    for kv in phase3.typed_info.closure_captures.items():
        for ci in range(len(kv.value)):
            if kv.value[ci].type_id.is_valid():
                work_tids.append(kv.value[ci].type_id)

    # 3. Build per-nominal & per-function EvalContexts and pre-lower fn AST PEs/origins
    var common_syms: List[String] = [
        String("False"),
        String("True"),
        String("none"),
        String("some"),
        String("None"),
        String("Some"),
        String("_value"),
        String("__wildcard_origin"),
        String("__del__"),
        String("__deinit__"),
        String("__init__"),
        String("__error__"),
        String("__result__"),
        String("forget_deinit"),
        String("unsafe_forget"),
        String("MaybeUninit"),
        String("mark_destroyed"),
    ]
    for ci_s in range(len(common_syms)):
        _ = dm.arenas.interner.intern(common_syms[ci_s])

    for ni in range(len(source_nominals)):
        var nd = source_nominals[ni]
        sealed.nominal_assumption_specs[nd] = _build_fn_assumption_spec_seal(
            nd, dm, diag
        )
        _preintern_enum_like_case_names(dm, nd)
        if dm.arenas.decls.is_valid_id(nd) and dm.arenas.decls.has_signature(
            nd
        ):
            var npv = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(nd).param_decls
            )
            var n_pds = List[DeclId](capacity=len(npv))
            for npi in range(len(npv)):
                n_pds.append(npv[npi])
            for npi in range(len(n_pds)):
                if dm.arenas.decls.is_valid_id(n_pds[npi]):
                    var pt = dm.arenas.types.intern(
                        TypeKind.param_decl_type(n_pds[npi])
                    )
                    work_tids.append(pt)
        if (
            dm.arenas.decls.is_valid_id(nd)
            and dm.arenas.decls.get_entry(nd).kind == DeclKind.enum_decl
            and dm.arenas.decls.has_body(nd)
        ):
            var ech = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_body(nd).child_decls
            )
            var e_syms = List[UInt32](capacity=len(ech))
            for eci in range(len(ech)):
                if dm.arenas.decls.is_valid_id(ech[eci]):
                    e_syms.append(dm.arenas.decls.get_entry(ech[eci]).name_sym)
            for eci in range(len(e_syms)):
                var enm = String(dm.arenas.interner.resolve_ref(e_syms[eci]))
                if case .some(dot_i) = enm.rfind("."):
                    if dot_i + 1 < enm.byte_length():
                        _ = dm.arenas.interner.intern(
                            String(enm[byte = dot_i + 1 :])
                        )

    for fi in range(len(source_fns)):
        var fd = source_fns[fi]
        var fspec = _build_fn_assumption_spec_seal(fd, dm, diag)
        var tmp_fctx = EvalContext()
        fspec.apply_to(tmp_fctx, dm)
        sealed.fn_eval_ctx_versions[fd] = _eval_ctx_fact_sig(tmp_fctx)
        sealed.fn_assumption_specs[fd] = fspec^

        var fn_pds = List[DeclId]()
        var par_pds = List[DeclId]()
        var fn_sc = ScopeId.INVALID
        if dm.arenas.decls.has_signature(fd):
            var fsig = dm.arenas.decls.get_signature(fd).copy()
            fn_sc = fsig.members_scope
            var fpv = dm.arenas.decls.decl_ids_view(fsig.param_decls)
            for pi in range(len(fpv)):
                fn_pds.append(fpv[pi])
            for pi in range(len(fn_pds)):
                if dm.arenas.decls.is_valid_id(fn_pds[pi]):
                    var fpt = dm.arenas.types.intern(
                        TypeKind.param_decl_type(fn_pds[pi])
                    )
                    work_tids.append(fpt)
            var f_tid = _canon_tid_p5(dm, fsig.type_id)
            if f_tid.is_valid():
                var ft_inner = f_tid
                if case .generator_type(_, gb, _) = dm.arenas.types.get(
                    ft_inner
                ).kind:
                    ft_inner = _canon_tid_p5(dm, gb)
                if ft_inner.is_valid():
                    if case .fn_type(_, args_sp, ret_t, midx) = (
                        dm.arenas.types.get(ft_inner).kind
                    ):
                        if ret_t.is_valid():
                            work_tids.append(ret_t)
                        var av = dm.arenas.types.fn_param_slice_view(args_sp)
                        for ai in range(len(av)):
                            if av[ai].type_id.is_valid():
                                work_tids.append(av[ai].type_id)
                        if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
                            var err_t = dm.arenas.types.fn_metadata(
                                midx
                            ).error_type
                            if err_t.is_valid():
                                work_tids.append(err_t)
        if not fn_sc.is_valid():
            fn_sc = dm.arenas.decls.get_entry(fd).scope
        var pdecl = dm.arenas.decls.get_entry(fd).parent_decl
        if dm.arenas.decls.is_valid_id(pdecl) and dm.arenas.decls.has_signature(
            pdecl
        ):
            var ppv = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(pdecl).param_decls
            )
            for pi in range(len(ppv)):
                par_pds.append(ppv[pi])
        if case .some(fref) = dm.decl_ast_ref.find(fd):
            var ffid = fref[0]
            if dm.files.has_file(ffid):
                var fai = dm.files.entries[Int(ffid.raw)].ast_idx
                if fai != 0xFFFF_FFFF and Int(fai) < len(dm.files.asts):
                    if case .def_decl(ddi) = (
                        dm.files.asts[Int(fai)].get_stmt(fref[1]).kind
                    ):
                        var bsp = dm.files.asts[Int(fai)].get_def_decl(ddi).body
                        _seal_fn_ast_stmts(
                            fd,
                            ffid,
                            fai,
                            bsp,
                            fn_sc,
                            fn_pds,
                            par_pds,
                            dm,
                            diag,
                            phase3,
                            sealed,
                        )

    # 4. Pre-materialize & pre-substitute full reachable type closure + warm caches
    _seal_type_closure(dm, diag, work_tids, sealed)

    # 5. Pre-evaluate context-dependent conformances for generic fns with assumptions
    var warm_traits = List[TypeId]()
    var warm_kinds: List[StdSymbolKind] = [
        StdSymbolKind.deinitable,
        StdSymbolKind.trivial_register_passable,
        StdSymbolKind.implicitly_copyable,
        StdSymbolKind.copyable,
        StdSymbolKind.movable,
        StdSymbolKind.writable,
    ]
    for wi in range(len(warm_kinds)):
        if case .some(wt) = sealed.std_trait_types.find(warm_kinds[wi]):
            warm_traits.append(wt)
    var deinit_tid = sealed.std_trait_types.find(
        StdSymbolKind.deinitable
    ).or_else(TypeId.INVALID)

    # Gather types appearing per file to warm generic fns with assumptions
    var tids_by_file = Dict[FileId, Set[TypeId]]()
    for kv in phase3.typed_info.expr_cvalues.items():
        if kv.value.type_id.is_valid():
            var fid_k = FileId(UInt32(kv.key >> 32))
            var ct_k = _canon_tid_p5(dm, kv.value.type_id)
            if ct_k.is_valid():
                ref s_f = tids_by_file.setdefault(fid_k, Set[TypeId]())
                s_f.add(ct_k)

    for fi in range(len(source_fns)):
        var fd = source_fns[fi]
        var fspec_opt = sealed.fn_assumption_specs.find(fd)
        if not fspec_opt:
            continue
        var fctx = EvalContext()
        fspec_opt.value().apply_to(fctx, dm)
        var has_gen_params = False
        if dm.arenas.decls.has_signature(fd):
            if not dm.arenas.decls.get_signature(fd).param_decls.is_empty():
                has_gen_params = True
        if not has_gen_params:
            var pdecl_w = dm.arenas.decls.get_entry(fd).parent_decl
            if (
                dm.arenas.decls.is_valid_id(pdecl_w)
                and dm.arenas.decls.has_signature(pdecl_w)
                and not dm.arenas.decls.get_signature(
                    pdecl_w
                ).param_decls.is_empty()
            ):
                has_gen_params = True
        if not fctx.assumptions.has_assumptions() and not has_gen_params:
            continue
        var fn_tids = Set[TypeId]()
        if case .some(blist) = phase3.typed_info.fn_local_bindings.find(fd):
            for bi in range(len(blist)):
                if blist[bi].type_id.is_valid():
                    fn_tids.add(_canon_tid_p5(dm, blist[bi].type_id))
        if case .some(clist) = phase3.typed_info.closure_captures.find(fd):
            for ci in range(len(clist)):
                if clist[ci].type_id.is_valid():
                    fn_tids.add(_canon_tid_p5(dm, clist[ci].type_id))
        if case .some(fref) = dm.decl_ast_ref.find(fd):
            if case .some(ft_set) = tids_by_file.find(fref[0]):
                for t in ft_set:
                    fn_tids.add(t)
        if dm.arenas.decls.has_signature(fd):
            var fsig = dm.arenas.decls.get_signature(fd).copy()
            var ft_c = _canon_tid_p5(dm, fsig.type_id)
            if ft_c.is_valid():
                if case .generator_type(_, gb, _) = dm.arenas.types.get(
                    ft_c
                ).kind:
                    ft_c = _canon_tid_p5(dm, gb)
                if ft_c.is_valid():
                    if case .fn_type(_, args_sp, ret_t, _) = (
                        dm.arenas.types.get(ft_c).kind
                    ):
                        if ret_t.is_valid():
                            fn_tids.add(_canon_tid_p5(dm, ret_t))
                        var av = dm.arenas.types.fn_param_slice_view(args_sp)
                        for ai in range(len(av)):
                            if av[ai].type_id.is_valid():
                                fn_tids.add(_canon_tid_p5(dm, av[ai].type_id))
        # Also include direct substituted field types of struct types in `fn_tids`
        var fn_tids_snap = List[TypeId]()
        for t in fn_tids:
            fn_tids_snap.append(t)
        for ti_s in range(len(fn_tids_snap)):
            var ts = fn_tids_snap[ti_s]
            if not ts.is_valid():
                continue
            if case .struct_type(sd_f, psp_f) = dm.arenas.types.get(ts).kind:
                var sdu_f = unwrap_import_decl_cached(
                    dm.arenas.decls, dm.import_resolved_target, sd_f
                )
                if dm.arenas.decls.is_valid_id(
                    sdu_f
                ) and dm.arenas.decls.has_body(sdu_f):
                    var chv_f = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_body(sdu_f).child_decls
                    )
                    for ci_f in range(len(chv_f)):
                        var cd_f = chv_f[ci_f]
                        if (
                            dm.arenas.decls.is_valid_id(cd_f)
                            and dm.arenas.decls.get_entry(cd_f).kind
                            == DeclKind.field_decl
                            and dm.arenas.decls.has_signature(cd_f)
                        ):
                            var f_raw = dm.arenas.decls.get_signature(
                                cd_f
                            ).type_id
                            var f_sub = subst_struct_field_type(
                                f_raw, sdu_f, psp_f, dm, sealed, ts
                            )
                            var fc = _canon_tid_p5(dm, f_sub)
                            if fc.is_valid():
                                fn_tids.add(fc)
        for t in fn_tids:
            if not t.is_valid() or dm.arenas.types.is_error_type(t):
                continue
            for wi in range(len(warm_traits)):
                var wt = warm_traits[wi]
                var is_deinit = wt == deinit_tid
                fctx.budget.steps_used = 0
                var qres = check_trait_conformance_sema(
                    dm,
                    diag,
                    fctx,
                    t,
                    wt,
                    FileSpan.INVALID,
                    collect_details=is_deinit,
                    enc_decl=fd,
                )
                sealed.ctx_conformance_verdicts[
                    _ctx_conf_key(fd, t, wt)
                ] = qres.verdict
                if (
                    is_deinit
                    and qres.verdict != TriBool.yes
                    and not qres.failing_constraints.is_empty()
                    and t not in sealed.deinit_failing_constraints
                ):
                    sealed.deinit_failing_constraints[
                        t
                    ] = qres.failing_constraints

    diag.end_spec_scope_rollback(sp_all)
    sealed.sealed = True
    return sealed^
