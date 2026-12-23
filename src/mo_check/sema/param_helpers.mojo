"""Phase 3 Parameter Inference core data types, predicates, origin/type extractors, and base-type substitution helpers."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from std.memory import Pointer
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import (
    EvalResult,
    compute_expr_interval,
    unify_origins,
)
from mo_check.eval.comptime_cf import resolve_mojo_source_alias_refs_in_pe
from mo_check.eval.comptime_source_alias import (
    flatten_variadic_struct_pes,
    pe_is_variadic_pack_node,
    split_variadic_struct_pes_for_decl,
)
from mo_check.eval.sig_finalize import infer_struct_leading_origin_mut_pe_eval
from mo_check.eval.stage1_fold import (
    IndexParameterReplacer,
    M3FnParamSpec,
    ParamBindingMode,
    ParamPassingMode,
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)
from mo_check.eval.variadics import classify_variadic_param
from mo_check.ir.decls import (
    DeclArena,
    DeclKind,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    OriginId,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
    mutability_subtypes_to,
)
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import (
    ConstraintArena,
    TraitRefArena,
)
from mo_check.ir.transform import (
    DAG_KIND_ORIGIN,
    DAG_KIND_PE,
    DAG_KIND_TRAIT_REF,
    DAG_KIND_TYPE,
    DagWorkItem,
    IrPredicateHook,
    IrRewriteHook,
    dag_push_origin_children,
    dag_push_pe_children,
    dag_push_trait_ref_children,
    dag_push_type_children,
    dag_visit_key,
    extract_origin_from_param_expr_with_types,
    extract_type_from_param_expr,
    TraitSelfSubstHook,
    run_ir_predicate,
    subst_decl_refs_in_type,
    run_ir_transform_type,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.bridge_types import unwrap_import_decl_cached
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.solver_ctx import (
    CValue,
    SolverContext,
    ValueCategory,
    are_fn_access_contracts_compatible,
    is_effectively_raising,
)
from mo_check.sema.traits import (
    DmTraitSelfMatcher,
    check_trait_conformance_sema,
)


trait ParamImplicitConvertHook:
    """Decouples ParamMatcher from OverloadResolver to preserve acyclic imports.

    `overload.mojo` supplies `OverloadImplicitConvertHook` for single-step
    `@implicit` conversion; standalone `param_inf.mojo` callers use
    `NoOpImplicitConvertHook`.
    """

    def can_implicitly_convert(
        mut self,
        src_type: TypeId,
        dst_type: TypeId,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        use_site: FileSpan,
    ) -> Tuple[Bool, UInt32]:
        ...

    def last_converted_type(self) -> TypeId:
        ...


struct NoOpImplicitConvertHook(Copyable, Deinitable, ParamImplicitConvertHook):
    """Default hook returning (False, 0) when overload resolution is inactive.
    """

    def __init__(out self):
        pass

    def can_implicitly_convert(
        mut self,
        src_type: TypeId,
        dst_type: TypeId,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        use_site: FileSpan,
    ) -> Tuple[Bool, UInt32]:
        return (False, UInt32(0))

    def last_converted_type(self) -> TypeId:
        return TypeId.INVALID


@fieldwise_init
struct FnTypeMatchResult(Copyable, Deinitable):
    """Result of matching an actual function/generator type against an expected one.
    """

    var matched: Bool
    var num_implicit_conversions: UInt32
    var num_mismatched_conventions: UInt32
    var num_param_bindings: UInt32
    var error_diag: DiagId
    var is_inconclusive: Bool


def _fn_metadata_or_default(
    type_arena: TypeArena, meta_idx: UInt32
) -> FnMetadata:
    if type_arena.has_fn_metadata(meta_idx):
        return type_arena.fn_metadata(meta_idx)
    return FnMetadata(
        False,
        TypeId.INVALID,
        False,
        False,
        False,
        False,
        True,
        False,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
    )


def _snapshot_fn_params(
    type_arena: TypeArena, span: SliceSpan
) -> List[FnParamSpec]:
    var v = type_arena.fn_param_slice_view(span)
    var out = List[FnParamSpec](capacity=len(v))
    for i in range(len(v)):
        out.append(v[i])
    return out^


def _unpack_fn_or_generator_sig(
    type_arena: TypeArena, tid: TypeId
) -> Optional[Tuple[SliceSpan, SliceSpan, TypeId, UInt32, SliceSpan, Bool]]:
    """Extracts `(params, args, ret, meta_idx, gen_constraints, is_generator)`.
    """
    var c = pre_align_param(tid, type_arena)
    if not c.is_valid() or Int(c.raw) >= Int(type_arena.count()):
        return None
    match type_arena.get(c).kind:
        case .fn_type(pspan, aspan, rtid, meta_idx):
            return (pspan, aspan, rtid, meta_idx, SliceSpan.EMPTY, False)
        case .generator_type(pspan, body_tid, cspan):
            var bc = pre_align_param(body_tid, type_arena)
            if bc.is_valid() and Int(bc.raw) < Int(type_arena.count()):
                if case .fn_type(_, aspan, rtid, meta_idx) = type_arena.get(
                    bc
                ).kind:
                    return (pspan, aspan, rtid, meta_idx, cspan, True)
        case _:
            pass
    return None


def _conventions_match_exact(a: ArgConvention, b: ArgConvention) -> Bool:
    if a == b:
        return True
    match (a, b):
        case (.owned_var, .deinit_arg) | (.deinit_arg, .owned_var):
            return True
        case _:
            return False


def is_partial_lambda_fn_sig(
    types: TypeArena,
    pspan: SliceSpan,
    aspan: SliceSpan,
    ret_tid: TypeId,
    meta: FnMetadata,
) -> Bool:
    """True when a provisional lambda `fn_type` carries any unresolved piece
    (omitted param/arg/return type, `ArgConvention.unresolved`, or
    `effects_unresolved`)."""
    if meta.effects_unresolved or not ret_tid.is_valid():
        return True
    var pv = types.fn_param_slice_view(pspan)
    for i in range(len(pv)):
        if not pv[i].type_id.is_valid():
            return True
    var av = types.fn_param_slice_view(aspan)
    for i in range(len(av)):
        if (
            not av[i].type_id.is_valid()
            or av[i].convention == ArgConvention.unresolved
        ):
            return True
    return False


def _conventions_convertible_contravariant(
    actual_conv: ArgConvention, expected_conv: ArgConvention
) -> Tuple[Bool, UInt32]:
    """Checks contravariant ArgConvention compatibility (`05` §5.4).

    An `imm` parameter in the actual callee accepts `owned_var`/`deinit_arg`,
    `mut`, `ref_arg`, or `imm` callers via a zero-cost conversion thunk (+0 in
    `match_function_types`, mismatch cost only when conventions differ).
    `ArgConvention.unresolved` (omitted lambda arg convention) matches any
    expected convention at zero cost (`ParamMatcher.cpp:427`).
    """
    if actual_conv == ArgConvention.unresolved:
        return (True, UInt32(0))
    if _conventions_match_exact(actual_conv, expected_conv):
        return (True, UInt32(0))
    if actual_conv == ArgConvention.imm and (
        expected_conv == ArgConvention.owned_var
        or expected_conv == ArgConvention.deinit_arg
        or expected_conv == ArgConvention.mut
        or expected_conv == ArgConvention.ref_arg
    ):
        return (True, UInt32(0))
    if (
        actual_conv == ArgConvention.ref_arg
        and expected_conv == ArgConvention.imm
    ):
        return (True, UInt32(1))
    return (False, UInt32(0))


def _make_and_origin_noop(a: ParamExprId, b: ParamExprId) -> ParamExprId:
    return a if a == b else ParamExprId.INVALID


def _unwrap_import_decl_for_param_inf(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    d_in: DeclId,
    use_site: FileSpan,
) -> DeclId:
    var cur = d_in
    var steps = 0
    while (
        steps < 8
        and dm.arenas.decls.is_valid_id(cur)
        and dm.arenas.decls.get_entry(cur).kind == DeclKind.import_decl
    ):
        if (
            cur not in dm.import_resolved_target
            and not dm.arenas.decls.has_signature(cur)
            and not dm.active_decls.contains(cur)
        ):
            try:
                _ = solver.materialize_decl_sig(dm, diag, cur, use_site)
            except:
                pass
        if case .some(nxt) = dm.import_resolved_target.get(cur):
            cur = nxt
            steps += 1
        else:
            break
    return cur


def _check_copyable_for_ref_decay(
    tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> Bool:
    """Verifies `Copyable` conformance when decaying `ref[o] T` return to value `T`.
    """
    var copy_sym = dm.arenas.interner.intern(
        StdSymbols.canonical_name(StdSymbolKind.copyable)
    )
    var hits = dm.lookup_prelude_symbol(diag, copy_sym)
    if len(hits) == 0:
        return True
    for i in range(len(hits)):
        var td = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, hits[i], use_site
        )
        if (
            dm.arenas.decls.is_valid_id(td)
            and dm.arenas.decls.get_entry(td).kind == DeclKind.trait_decl
        ):
            if not dm.arenas.decls.has_signature(td):
                try:
                    _ = solver.materialize_decl_sig(dm, diag, td, use_site)
                except:
                    pass
            if dm.arenas.decls.has_signature(td):
                var tsig_tid = dm.arenas.decls.get_signature(td).type_id
                var qres = check_trait_conformance_sema(
                    dm, diag, solver.eval_ctx, tid, tsig_tid, use_site
                )
                return qres.verdict != TriBool.no
    return True


def normalize_default_error_type(
    tid: TypeId, mut dm: DeclMaterializer, mut diag: DiagnosticEngine
) -> TypeId:
    """Resolves `mojo_source` default `raises` sentinel `mlir_deferred_type("Error")`
    to the canonical `std` `Error` struct type (strictly gated by `dm.is_std_package_decl`)
    so bare `raises` matches `.mojoc`'s explicit `std.Error` and `raises Error` identically.
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return tid
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid
    if case .mlir_deferred_type(esym) = dm.arenas.types.get(ct).kind:
        if (
            StdSymbols.classify_sym(esym, dm.arenas.interner)[0]
            == StdSymbolKind.error
        ):
            if dm.arenas.std_symbols.meta.error_tid.is_valid():
                return dm.arenas.std_symbols.meta.error_tid
            var hits = dm.lookup_prelude_symbol(diag, esym)
            for i in range(len(hits)):
                var hd = unwrap_import_decl_fast(dm, hits[i])
                if (
                    dm.arenas.decls.is_valid_id(hd)
                    and dm.is_std_package_decl(hd)
                    and dm.arenas.decls.get_entry(hd).kind
                    == DeclKind.struct_decl
                ):
                    return dm.arenas.types.intern(
                        TypeKind.struct_type(hd, SliceSpan.EMPTY)
                    )
    return tid


def can_zero_cost_convert_fn_types(
    actual_tid: TypeId,
    expected_tid: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Bool:
    """Returns True iff `actual_tid` converts to `expected_tid` at +0 cost (05 §5.4).

    Normalizes `raises Never` to non-raising (MOCO-4470), checks `is_thin`,
    `FnAsyncSideTable` `is_async`, `is_c_abi`, `MOCO-4022` `arg_attrs_span`,
    `kw_only` names, exact `ArgConvention`s, and canonical arg/return equality.
    """
    var a_opt = _unpack_fn_or_generator_sig(dm.arenas.types, actual_tid)
    var e_opt = _unpack_fn_or_generator_sig(dm.arenas.types, expected_tid)
    if not a_opt or not e_opt:
        return False
    var a_tup = a_opt.value()
    var e_tup = e_opt.value()
    if a_tup[5] or e_tup[5]:
        return False

    var a_params = _snapshot_fn_params(dm.arenas.types, a_tup[0])
    var e_params = _snapshot_fn_params(dm.arenas.types, e_tup[0])
    if len(a_params) != len(e_params):
        return False
    var a_args = _snapshot_fn_params(dm.arenas.types, a_tup[1])
    var e_args = _snapshot_fn_params(dm.arenas.types, e_tup[1])
    if len(a_args) != len(e_args):
        return False

    var a_meta = _fn_metadata_or_default(dm.arenas.types, a_tup[3])
    var e_meta = _fn_metadata_or_default(dm.arenas.types, e_tup[3])
    if a_meta.is_thin != e_meta.is_thin or a_meta.is_c_abi != e_meta.is_c_abi:
        return False
    if a_meta.is_comptime_only != e_meta.is_comptime_only:
        return False
    var a_async = a_meta.is_async or solver.m4.async_side_table.is_type_async(
        pre_align_param(actual_tid, dm.arenas.types)
    )
    var e_async = e_meta.is_async or solver.m4.async_side_table.is_type_async(
        pre_align_param(expected_tid, dm.arenas.types)
    )
    if a_async != e_async:
        return False

    # MOCO-4470: `raises Never` normalizes to non-raising
    var a_raises = is_effectively_raising(a_meta, solver, dm)
    var e_raises = is_effectively_raising(e_meta, solver, dm)
    if a_raises != e_raises:
        return False
    if a_raises and e_raises:
        var a_err_n = normalize_default_error_type(a_meta.error_type, dm, diag)
        var e_err_n = normalize_default_error_type(e_meta.error_type, dm, diag)
        if not solver.unify(dm, a_err_n, e_err_n):
            return False

    # MOCO-4022: arg_attrs_span & capture_origins parity
    if a_meta.arg_attrs_span.count != e_meta.arg_attrs_span.count:
        return False
    if a_meta.capture_origins.count != e_meta.capture_origins.count:
        return False
    if not are_fn_access_contracts_compatible(
        a_args,
        a_meta,
        e_args,
        e_meta,
        False,
        dm.arenas.types,
        dm.arenas.origins,
    ):
        return False

    for i in range(len(a_params)):
        if a_params[i].passing != e_params[i].passing:
            return False
        if not _conventions_match_exact(
            a_params[i].convention, e_params[i].convention
        ):
            return False
        if not solver.unify(dm, a_params[i].type_id, e_params[i].type_id):
            return False

    for i in range(len(a_args)):
        if a_args[i].passing != e_args[i].passing:
            return False
        if (
            a_args[i].passing == PassingKind.kw_only
            and a_args[i].name_sym != e_args[i].name_sym
        ):
            return False
        if not _conventions_match_exact(
            a_args[i].convention, e_args[i].convention
        ):
            return False
        if not solver.unify(dm, a_args[i].type_id, e_args[i].type_id):
            return False

    return solver.unify(dm, a_tup[2], e_tup[2])


def _unwrap_closure_trait_fn_type(
    dm: DeclMaterializer, e_can: TypeId
) -> Optional[TypeId]:
    var tr_tid = e_can
    if case .some_trait(inner_t) = dm.arenas.types.get(e_can).kind:
        tr_tid = pre_align_param(inner_t, dm.arenas.types)
    if not tr_tid.is_valid() or Int(tr_tid.raw) >= Int(dm.arenas.types.count()):
        return None
    if case .fn_type(_, _, _, _) = dm.arenas.types.get(tr_tid).kind:
        return tr_tid
    if case .trait_type(tref) = dm.arenas.types.get(tr_tid).kind:
        if tref.is_valid() and Int(tref.raw) < Int(dm.arenas.traits.count()):
            ref tnode = dm.arenas.traits.get(tref)
            if tnode.is_closure_trait and not tnode.params.is_empty():
                var pview = dm.arenas.types.param_slice_view(tnode.params)
                if len(pview) > 0:
                    var pe = pview[0]
                    if pe.is_valid() and Int(pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                            case .value(.type_val(fn_t)) | .type_param(fn_t, _):
                                return fn_t
                            case _:
                                pass
    elif case .trait_intersection(tspan) = dm.arenas.types.get(tr_tid).kind:
        var tv = dm.arenas.types.trait_ref_slice_view(tspan)
        for ti in range(len(tv)):
            var tref = tv[ti]
            if tref.is_valid() and Int(tref.raw) < Int(
                dm.arenas.traits.count()
            ):
                ref tnode = dm.arenas.traits.get(tref)
                if tnode.is_closure_trait and not tnode.params.is_empty():
                    var pview = dm.arenas.types.param_slice_view(tnode.params)
                    if len(pview) > 0:
                        var pe = pview[0]
                        if pe.is_valid() and Int(pe.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                                case .value(.type_val(fn_t)) | .type_param(
                                    fn_t, _
                                ):
                                    return fn_t
                                case _:
                                    pass
    return None


def _synth_fn_type_from_mojo_1_3_closure_trait(
    mut dm: DeclMaterializer, tref: TraitRefId
) -> Optional[TypeId]:
    """Synthesizes a `fn_type` from a Mojo 1.3.0 6-param closure trait
    (`##__mojo_closure_*##[P, A, R, M, POG_P, POG_A]`)."""
    if not tref.is_valid() or Int(tref.raw) >= Int(dm.arenas.traits.count()):
        return None
    var tnode = dm.arenas.traits.get(tref).copy()
    if not tnode.is_closure_trait or tnode.params.is_empty():
        return None
    var pview_raw = dm.arenas.types.param_slice_view(tnode.params)
    if len(pview_raw) < 3:
        return None
    var p0 = pview_raw[0]
    var p1 = pview_raw[1]
    var p2 = pview_raw[2]
    var p4 = pview_raw[4] if len(pview_raw) >= 5 else ParamExprId.INVALID
    var p5 = pview_raw[5] if len(pview_raw) >= 6 else ParamExprId.INVALID
    var param_pes = List[ParamExprId]()
    if p0.is_valid() and Int(p0.raw) < len(dm.arenas.param_exprs.nodes):
        var p0_u = p0
        if case .quote_node(q0) = dm.arenas.param_exprs.nodes[Int(p0_u.raw)]:
            p0_u = q0
        if p0_u.is_valid() and Int(p0_u.raw) < len(dm.arenas.param_exprs.nodes):
            if case .value(.param_list_val(_, p_sp)) = (
                dm.arenas.param_exprs.nodes[Int(p0_u.raw)]
            ):
                param_pes = dm.arenas.param_exprs._snapshot_args(p_sp)
    var p_name_syms = List[UInt32]()
    if p4.is_valid() and Int(p4.raw) < len(dm.arenas.param_exprs.nodes):
        var p4_u = p4
        if case .quote_node(q4) = dm.arenas.param_exprs.nodes[Int(p4_u.raw)]:
            p4_u = q4
        if p4_u.is_valid() and Int(p4_u.raw) < len(dm.arenas.param_exprs.nodes):
            if case .value(.param_list_val(_, pn_sp)) = (
                dm.arenas.param_exprs.nodes[Int(p4_u.raw)]
            ):
                var pn_pes = dm.arenas.param_exprs._snapshot_args(pn_sp)
                for pni in range(len(pn_pes)):
                    var pnpe = pn_pes[pni]
                    var pnsym: UInt32 = 0
                    if pnpe.is_valid() and Int(pnpe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.string_val(psv)) = (
                            dm.arenas.param_exprs.nodes[Int(pnpe.raw)]
                        ):
                            pnsym = psv
                    p_name_syms.append(pnsym)
    var fn_param_specs = List[FnParamSpec](capacity=len(param_pes))
    for pi in range(len(param_pes)):
        var ppe = param_pes[pi]
        if ppe.is_valid() and Int(ppe.raw) < len(dm.arenas.param_exprs.nodes):
            if case .quote_node(qp) = dm.arenas.param_exprs.nodes[Int(ppe.raw)]:
                ppe = qp
        var ptid = TypeId.INVALID
        if ppe.is_valid() and Int(ppe.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(ppe.raw)]:
                case .value(.type_val(ptv)) | .type_param(ptv, _):
                    ptid = ptv
                case _:
                    pass
        if not ptid.is_valid():
            continue
        var psym: UInt32 = p_name_syms[pi] if pi < len(p_name_syms) else 0
        fn_param_specs.append(
            FnParamSpec(
                psym,
                ptid,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        )
    var arg_pes = List[ParamExprId]()
    if p1.is_valid() and Int(p1.raw) < len(dm.arenas.param_exprs.nodes):
        var p1_u = p1
        if case .quote_node(q1) = dm.arenas.param_exprs.nodes[Int(p1_u.raw)]:
            p1_u = q1
        if p1_u.is_valid() and Int(p1_u.raw) < len(dm.arenas.param_exprs.nodes):
            if case .value(.param_list_val(_, a_sp)) = (
                dm.arenas.param_exprs.nodes[Int(p1_u.raw)]
            ):
                arg_pes = dm.arenas.param_exprs._snapshot_args(a_sp)
    var name_syms = List[UInt32]()
    if p5.is_valid() and Int(p5.raw) < len(dm.arenas.param_exprs.nodes):
        var p5_u = p5
        if case .quote_node(q5) = dm.arenas.param_exprs.nodes[Int(p5_u.raw)]:
            p5_u = q5
        if p5_u.is_valid() and Int(p5_u.raw) < len(dm.arenas.param_exprs.nodes):
            if case .value(.param_list_val(_, n_sp)) = (
                dm.arenas.param_exprs.nodes[Int(p5_u.raw)]
            ):
                var n_pes = dm.arenas.param_exprs._snapshot_args(n_sp)
                for ni in range(len(n_pes)):
                    var npe = n_pes[ni]
                    var nsym: UInt32 = 0
                    if npe.is_valid() and Int(npe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.string_val(sv)) = (
                            dm.arenas.param_exprs.nodes[Int(npe.raw)]
                        ):
                            nsym = sv
                    name_syms.append(nsym)
    var name_off = 1 if len(name_syms) == len(arg_pes) + 1 else 0
    var res_sym = dm.arenas.interner.intern("__result__")
    var arg_specs = List[FnParamSpec](capacity=len(arg_pes))
    for ai in range(len(arg_pes)):
        var ape = arg_pes[ai]
        if ape.is_valid() and Int(ape.raw) < len(dm.arenas.param_exprs.nodes):
            if case .quote_node(qa) = dm.arenas.param_exprs.nodes[Int(ape.raw)]:
                ape = qa
        var atid = TypeId.INVALID
        if ape.is_valid() and Int(ape.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(ape.raw)]:
                case .value(.type_val(tv)) | .type_param(tv, _):
                    atid = tv
                case _:
                    pass
        if not atid.is_valid():
            continue
        var asym: UInt32 = 0
        if ai + name_off < len(name_syms):
            asym = name_syms[ai + name_off]
        var conv = ArgConvention.out if (
            asym != 0 and asym == res_sym
        ) else ArgConvention.imm
        arg_specs.append(
            FnParamSpec(
                asym,
                atid,
                conv,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        )
    var ret_t = dm.arenas.types.none_type()
    if p2.is_valid() and Int(p2.raw) < len(dm.arenas.param_exprs.nodes):
        var p2_u = p2
        if case .quote_node(q2) = dm.arenas.param_exprs.nodes[Int(p2_u.raw)]:
            p2_u = q2
        if p2_u.is_valid() and Int(p2_u.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(p2_u.raw)]:
                case .value(.type_val(rt)) | .type_param(rt, _):
                    ret_t = rt
                case _:
                    pass
    var fn_p_span = (
        dm.arenas.types.intern_fn_param_slice(ImmSpan(fn_param_specs)) if len(
            fn_param_specs
        )
        > 0 else SliceSpan.EMPTY
    )
    var a_span = dm.arenas.types.intern_fn_param_slice(ImmSpan(arg_specs))
    return dm.arenas.types.intern(
        TypeKind.fn_type(fn_p_span, a_span, ret_t, 0xFFFF_FFFF)
    )


def _unwrap_closure_trait_fn_type_or_synth(
    mut dm: DeclMaterializer, e_can: TypeId
) -> Optional[TypeId]:
    """Like `_unwrap_closure_trait_fn_type`, plus supports Mojo 1.3.0 6-param
    `##__mojo_closure_*##` traits by synthesizing their `fn_type`."""
    var direct = _unwrap_closure_trait_fn_type(dm, e_can)
    if direct:
        return direct
    var tr_tid = e_can
    if case .some_trait(inner_t) = dm.arenas.types.get(e_can).kind:
        tr_tid = pre_align_param(inner_t, dm.arenas.types)
    if not tr_tid.is_valid() or Int(tr_tid.raw) >= Int(dm.arenas.types.count()):
        return None
    if case .trait_type(tref) = dm.arenas.types.get(tr_tid).kind:
        return _synth_fn_type_from_mojo_1_3_closure_trait(dm, tref)
    if case .trait_intersection(tspan) = dm.arenas.types.get(tr_tid).kind:
        var tv = dm.arenas.types.trait_ref_slice_view(tspan)
        var trefs = List[TraitRefId](capacity=len(tv))
        for ti in range(len(tv)):
            trefs.append(tv[ti])
        for ti in range(len(trefs)):
            var syn = _synth_fn_type_from_mojo_1_3_closure_trait(dm, trefs[ti])
            if syn:
                return syn
    return None


enum ParamSlotState(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case unbound
    case deferred_explicit
    case bound_explicit
    case bound_inferred
    case bound_default


@fieldwise_init
struct ParamInfSlot(Copyable, Deinitable):
    var spec: M3FnParamSpec
    var state: ParamSlotState
    var value: Optional[PValue]
    var deferred_expr: ExprId
    var deferred_type: TypeId
    var explicitly_unbound: Bool
    var has_symbolic_quote: Bool

    @staticmethod
    def empty(spec: M3FnParamSpec) -> Self:
        return Self(
            spec,
            ParamSlotState.unbound,
            None,
            ExprId.INVALID,
            TypeId.INVALID,
            False,
            False,
        )


@fieldwise_init
struct BodyEqualityEdge(Equatable, Hashable, TrivialRegisterPassable):
    """Represents a `where` / body equality constraint `slots[lhs_slot] == slots[rhs_slot]`.
    """

    var lhs_slot: UInt32
    var rhs_slot: UInt32


@fieldwise_init
struct WherePartitionResult(Copyable, Deinitable):
    var unprovable: List[ConstraintId]
    var deferred: List[ConstraintId]


@fieldwise_init
struct GeneratorDefaultSpec(Copyable, Deinitable):
    var gen_slot_idx: UInt32
    var expr: ParamExprId
    var deps: List[UInt32]


@fieldwise_init
struct ParamInfResult(Copyable, Deinitable):
    var success: Bool
    var resolved_params: List[ParamExprId]
    var unprovable_constraints: List[ConstraintId]
    var deferred_constraints: List[ConstraintId]
    var generator_params: List[M3FnParamSpec]
    var generator_slot_exprs: List[ParamExprId]
    var generator_fixed_values: List[Tuple[ParamExprId, PValue]]
    var generator_quoted_slots: List[Tuple[UInt32, ParamExprId]]
    var generator_symbolic_defaults: List[GeneratorDefaultSpec]
    var generator_type: TypeId
    var generator_val: Optional[PValue]
    var primary_diag: DiagId
    var num_implicit_conversions: UInt32
    var num_mismatched_conventions: UInt32
    var num_param_bindings: UInt32
    var passes_var_arg: Bool
    var is_inconclusive: Bool

    def __init__(
        out self,
        success: Bool,
        var resolved_params: List[ParamExprId],
        var unprovable_constraints: List[ConstraintId],
        var deferred_constraints: List[ConstraintId],
        var generator_params: List[M3FnParamSpec],
        var generator_slot_exprs: List[ParamExprId],
        generator_type: TypeId,
        generator_val: Optional[PValue],
        primary_diag: DiagId,
        var generator_fixed_values: List[Tuple[ParamExprId, PValue]] = List[
            Tuple[ParamExprId, PValue]
        ](),
        var generator_quoted_slots: List[Tuple[UInt32, ParamExprId]] = List[
            Tuple[UInt32, ParamExprId]
        ](),
        var generator_symbolic_defaults: List[GeneratorDefaultSpec] = List[
            GeneratorDefaultSpec
        ](),
        num_implicit_conversions: UInt32 = 0,
        num_mismatched_conventions: UInt32 = 0,
        num_param_bindings: UInt32 = 0,
        passes_var_arg: Bool = False,
        is_inconclusive: Bool = False,
    ):
        self.success = success
        self.resolved_params = resolved_params^
        self.unprovable_constraints = unprovable_constraints^
        self.deferred_constraints = deferred_constraints^
        self.generator_params = generator_params^
        self.generator_slot_exprs = generator_slot_exprs^
        self.generator_fixed_values = generator_fixed_values^
        self.generator_quoted_slots = generator_quoted_slots^
        self.generator_symbolic_defaults = generator_symbolic_defaults^
        self.generator_type = generator_type
        self.generator_val = generator_val
        self.primary_diag = primary_diag
        self.num_implicit_conversions = num_implicit_conversions
        self.num_mismatched_conventions = num_mismatched_conventions
        self.num_param_bindings = num_param_bindings
        self.passes_var_arg = passes_var_arg
        self.is_inconclusive = is_inconclusive


union UnifyOutcome(Equatable, Hashable, ImplicitlyCopyable):
    case unified()
    case failed()
    case poisoned(DiagId)
    case deferred()


@fieldwise_init
struct ParamMatcherResult(Copyable, Deinitable):
    var outcome: UnifyOutcome
    var num_implicit_conversions: UInt32
    var num_mismatched_conventions: UInt32
    var num_param_bindings: UInt32
    var is_inconclusive: Bool


def _extract_tuple_pl_elems(
    dm: DeclMaterializer, pspan: SliceSpan
) -> List[ParamExprId]:
    var pv = dm.arenas.types.param_slice_view(pspan)
    var raw_pes = List[ParamExprId](capacity=len(pv))
    for i in range(len(pv)):
        raw_pes.append(pv[i])
    for i in range(len(raw_pes)):
        var pe = raw_pes[i]
        if pe.is_valid() and Int(pe.raw) < len(dm.arenas.param_exprs.nodes):
            if case .upcast(iu, _) = dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                pe = iu
            elif case .downcast(id_u, _) = dm.arenas.param_exprs.nodes[
                Int(pe.raw)
            ]:
                pe = id_u
            if pe.is_valid() and Int(pe.raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(.param_list_val(_, el_sp)) = (
                    dm.arenas.param_exprs.nodes[Int(pe.raw)]
                ):
                    return dm.arenas.param_exprs._snapshot_args(el_sp)
                elif case .param_list_concat(el_sp, _) = (
                    dm.arenas.param_exprs.nodes[Int(pe.raw)]
                ):
                    return dm.arenas.param_exprs._snapshot_args(el_sp)
    return raw_pes^


def _is_tuple_decl_for_match(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    d: DeclId,
    use_site: FileSpan,
) -> Bool:
    var du = _unwrap_import_decl_for_param_inf(dm, diag, solver, d, use_site)
    return dm.arenas.std_symbols.is_kind_or_unmounted_mock(
        du, dm.arenas.decls, dm.arenas.interner, StdSymbolKind.tuple
    )


def pre_align_param(tid: TypeId, type_arena: TypeArena) -> TypeId:
    """Strips outer canonical_id sugar while callers retain original TypeId for diags.
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(type_arena.count()):
        return tid
    return type_arena.resolve_canonical(tid)


def is_singleton_origin_struct(
    tid: TypeId,
    type_arena: TypeArena,
    decl_arena: DeclArena,
    interner: StringInterner,
) -> Bool:
    """True if `tid` is the singleton `Origin[mut, _mlir_origin]` zero-sized struct.
    """
    var c = pre_align_param(tid, type_arena)
    if not c.is_valid() or Int(c.raw) >= Int(type_arena.count()):
        return False
    if case .origin_type(_) = type_arena.get(c).kind:
        return True
    if case .struct_type(sd, _) = type_arena.get(c).kind:
        if decl_arena.is_valid_id(sd):
            var sk = StdSymbols.classify_sym(
                decl_arena.get_entry(sd).name_sym, interner
            )[0]
            if (
                sk == StdSymbolKind.origin
                or sk == StdSymbolKind.imm_origin
                or sk == StdSymbolKind.mut_origin
            ):
                return True
    return False


def normalize_singleton_origin_pval(
    pv: PValue,
    type_arena: TypeArena,
    decl_arena: DeclArena,
    interner: StringInterner,
) -> PValue:
    """SingletonOriginNormalizer (`T2-E7`, `07` §1.5): canonicalizes singleton
    `Origin[mut, _mlir_origin]` `PValue.struct_val`s to `SliceSpan.EMPTY` so
    `origin` and `origin_of(origin)` unify in O(1).
    """
    if case .struct_val(stid, fields) = pv:
        if not fields.is_empty() and is_singleton_origin_struct(
            stid, type_arena, decl_arena, interner
        ):
            return PValue.struct_val(stid, SliceSpan.EMPTY)
    return pv


def normalize_singleton_origin_expr(
    eid: ParamExprId,
    mut expr_store: ParamExprStore,
    type_arena: TypeArena,
    decl_arena: DeclArena,
    interner: StringInterner,
) -> ParamExprId:
    if not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
        return eid
    if case .value(pv) = expr_store.nodes[Int(eid.raw)]:
        var norm = normalize_singleton_origin_pval(
            pv, type_arena, decl_arena, interner
        )
        if norm != pv:
            return expr_store.intern(ParamExprNode.value(norm))
    return eid


def resolve_self_member_or_origin_param(
    receiver_tid: TypeId,
    member_sym: UInt32,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    use_site: FileSpan = FileSpan.INVALID,
) -> Optional[Tuple[DeclId, DeclKind, ParamExprId, TypeId]]:
    """Resolves `self.<param>` (especially `self.origin`, `T2-E6`) as `DeclKind.param_decl`
    BEFORE `field_decl` lookup, returning `(decl_id, decl_kind, param_expr_id, type_id)`.
    """
    var c = pre_align_param(receiver_tid, dm.arenas.types)
    if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
        return None
    var sd = DeclId.INVALID
    var pspan = SliceSpan.EMPTY
    var c_kind = dm.arenas.types.get(c).kind
    match c_kind:
        case .struct_type(d, ps):
            sd = d
            pspan = ps
        case .ref_type(inner, _, _):
            var ic = pre_align_param(inner, dm.arenas.types)
            if ic.is_valid() and Int(ic.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(d, ps) = dm.arenas.types.get(ic).kind:
                    sd = d
                    pspan = ps
        case _:
            return None

    if not dm.arenas.decls.is_valid_id(sd):
        return None
    if not dm.arenas.decls.has_signature(sd):
        try:
            _ = solver.materialize_decl_sig(dm, diag, sd, use_site)
        except:
            pass
    if not dm.arenas.decls.has_signature(sd):
        return None

    var ssig = dm.arenas.decls.get_signature(sd).copy()
    var pdecls = dm.arenas.decls.decl_ids_view(ssig.param_decls)
    var pargs = dm.arenas.types.param_slice_view(pspan)
    for i in range(len(pdecls)):
        var pd = pdecls[i]
        if (
            dm.arenas.decls.is_valid_id(pd)
            and dm.arenas.decls.get_entry(pd).name_sym == member_sym
        ):
            var ptid = dm.arenas.decls.get_signature(
                pd
            ).type_id if dm.arenas.decls.has_signature(pd) else TypeId.INVALID
            var pe = pargs[i] if i < len(
                pargs
            ) else dm.arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(pd, ptid)
            )
            return (pd, DeclKind.param_decl, pe, ptid)
    return None


@fieldwise_init
struct OriginAliasResolution(Copyable, Deinitable):
    """Result of `resolve_origin_param_and_alias` (`MyAliasSpan[O]`, `Span[Int, _]`, `make_span_2[A, o]`).
    """

    var success: Bool
    var resolved_type: TypeId
    var bound_mut: Optional[OriginMutability]
    var bound_origin: Optional[OriginId]
    var param_result: ParamInfResult


def _collect_slot_deps_in_type(
    tid: TypeId,
    slot_by_decl: Dict[DeclId, Int],
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
) -> List[UInt32]:
    var out = List[UInt32]()
    var seen_slots = Set[UInt32]()
    var work: List[Tuple[UInt8, UInt32]] = [(UInt8(0), tid.raw)]
    var seen = Set[Tuple[UInt8, UInt32]]()
    while len(work) > 0:
        var item = work.pop()
        if item in seen:
            continue
        seen.add(item)
        if item[0] == 0:
            var ct = pre_align_param(TypeId(item[1]), type_arena)
            if not ct.is_valid() or Int(ct.raw) >= Int(type_arena.count()):
                continue
            match type_arena.get(ct).kind:
                case .param_index_type(_, idx):
                    var u = UInt32(idx)
                    if u not in seen_slots:
                        seen_slots.add(u)
                        out.append(u)
                case .param_decl_type(pd):
                    if case .some(si) = slot_by_decl.find(pd):
                        var u = UInt32(si)
                        if u not in seen_slots:
                            seen_slots.add(u)
                            out.append(u)
                case .struct_type(_, pspan) | .fn_literal(_, pspan):
                    var pv = type_arena.param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(1), pv[i].raw))
                case .simd_type(de, se):
                    work.append((UInt8(1), de.raw))
                    work.append((UInt8(1), se.raw))
                case .pointer_type(inner, _, _) | .meta_type(
                    inner
                ) | .some_trait(inner) | .param_list_type(inner):
                    work.append((UInt8(0), inner.raw))
                case .ref_type(inner, oid, _):
                    work.append((UInt8(0), inner.raw))
                    work.append((UInt8(2), oid.raw))
                case .tuple_type(tspan):
                    var tv = type_arena.type_slice_view(tspan)
                    for i in range(len(tv)):
                        work.append((UInt8(0), tv[i].raw))
                case .origin_type(m):
                    if case .parametric(pe) = m:
                        work.append((UInt8(1), pe.raw))
                case .fn_type(fn_pspan, fn_aspan, fn_ret, fn_midx):
                    if fn_pspan.is_empty():
                        var fav = type_arena.fn_param_slice_view(fn_aspan)
                        for i in range(len(fav)):
                            if fav[i].type_id.is_valid():
                                work.append((UInt8(0), fav[i].type_id.raw))
                        if fn_ret.is_valid():
                            work.append((UInt8(0), fn_ret.raw))
                        if type_arena.has_fn_metadata(fn_midx):
                            var fm_dep = type_arena.fn_metadata(fn_midx)
                            if fm_dep.error_type.is_valid():
                                work.append((UInt8(0), fm_dep.error_type.raw))
                case .type_projection(tb_p, _, tp_pe):
                    if tb_p.is_valid():
                        work.append((UInt8(0), tb_p.raw))
                    if tp_pe.is_valid():
                        work.append((UInt8(1), tp_pe.raw))
                case _:
                    pass
        elif item[0] == 1:
            var pe = ParamExprId(item[1])
            if not pe.is_valid() or Int(pe.raw) >= len(expr_store.nodes):
                continue
            match expr_store.nodes[Int(pe.raw)]:
                case .param_index_ref(_, idx, _):
                    var u = UInt32(idx)
                    if u not in seen_slots:
                        seen_slots.add(u)
                        out.append(u)
                case .param_decl_ref(pd, _):
                    if case .some(si) = slot_by_decl.find(pd):
                        var u = UInt32(si)
                        if u not in seen_slots:
                            seen_slots.add(u)
                            out.append(u)
                case .value(.type_val(t)) | .type_param(t, _):
                    work.append((UInt8(0), t.raw))
                case .value(.origin_val(o)):
                    work.append((UInt8(2), o.raw))
                case .value(.symbolic_param_expr(se)):
                    work.append((UInt8(1), se.raw))
                case .upcast(in_p, _) | .downcast(
                    in_p, _
                ) | .struct_extract_named(in_p, _, _):
                    work.append((UInt8(1), in_p.raw))
                case .param_list_get(pl_p, idx_p, _):
                    work.append((UInt8(1), pl_p.raw))
                    work.append((UInt8(1), idx_p.raw))
                case .param_op(_, args_span, _):
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), av[i].raw))
                case .apply(fe, args_span, _):
                    work.append((UInt8(1), fe.raw))
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), av[i].raw))
                case _:
                    pass
        else:
            var oid = OriginId(item[1])
            if not oid.is_valid() or Int(oid.raw) >= Int(origin_arena.count()):
                continue
            if case .parametric(pe) = origin_arena.mutability_of(oid):
                work.append((UInt8(1), pe.raw))
            match origin_arena.get(oid):
                case .param_index_ref(_, idx, _):
                    var u = UInt32(idx)
                    if u not in seen_slots:
                        seen_slots.add(u)
                        out.append(u)
                case .param_decl_ref(pd, _):
                    if case .some(si) = slot_by_decl.find(pd):
                        var u = UInt32(si)
                        if u not in seen_slots:
                            seen_slots.add(u)
                            out.append(u)
                case .origin_mut_cast(_, inner):
                    work.append((UInt8(2), inner.raw))
                case .origin_subtree(b, _) | .origin_field(
                    b, _, _, _
                ) | .interior_origin(b, _, _):
                    work.append((UInt8(2), b.raw))
                case .origin_element(b, idx_pe, _):
                    work.append((UInt8(2), b.raw))
                    if idx_pe.is_valid():
                        work.append((UInt8(1), idx_pe.raw))
                case .witness_origin(bt, _, _, _):
                    if bt.is_valid():
                        work.append((UInt8(0), bt.raw))
                case .origin_union(span, _):
                    var members = origin_arena.snapshot_union_ids(span)
                    for i in range(len(members)):
                        work.append((UInt8(2), members[i].raw))
                case _:
                    pass
    return out^


@fieldwise_init
struct PogAssignmentResult(Copyable, Deinitable):
    """Result of binding CallOperands onto parameter/argument PassingKind zones.
    """

    var success: Bool
    var slot_operand_indices: List[List[Int]]
    var explicit_vals: List[Optional[PValue]]
    var explicit_exprs: List[ExprId]
    var explicit_types: List[TypeId]
    var explicitly_unbound: List[Bool]
    var binding_mode: ParamBindingMode
    var passes_var_arg: Bool
    var num_param_bindings: UInt32
    var error_diag: DiagId
    var failure_reason: String


def classify_param_spec_passing_mode(
    param_tid: TypeId,
    is_variadic: Bool,
    base_mode: ParamPassingMode,
    type_arena: TypeArena,
) -> ParamPassingMode:
    """Classifies `*Ts: MyTraitAlias` via canonical evaluated TypeKind (`T2-E8`/`T2-E12`).
    """
    if not is_variadic:
        return base_mode
    var pk = classify_variadic_param(param_tid, type_arena)
    return ParamPassingMode.from_passing_kind(pk)


def check_concrete_type_not_bare_struct(
    struct_decl: DeclId,
    has_explicit_brackets: Bool,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[DiagId]:
    """Rejects bare `StructName` in concrete type position (`04` §2.2)."""
    if has_explicit_brackets or not dm.arenas.decls.is_valid_id(struct_decl):
        return None
    if not dm.arenas.decls.has_signature(struct_decl):
        return None
    var ssig = dm.arenas.decls.get_signature(struct_decl).copy()
    if ssig.param_decls.is_empty():
        return None
    var sname = String(
        dm.arenas.interner.resolve_ref(
            dm.arenas.decls.get_entry(struct_decl).name_sym
        )
    )
    var did = diag.emit(
        "missing-type-params",
        span,
        String(
            "'",
            sname,
            "' is not concrete, use '[]' to bind missing parameters",
        ),
    )
    var pdecls = dm.arenas.decls.decl_ids_view(ssig.param_decls)
    for i in range(len(pdecls)):
        var pd = pdecls[i]
        if dm.arenas.decls.is_valid_id(pd):
            var pe = dm.arenas.decls.get_entry(pd).copy()
            var pname = String(dm.arenas.interner.resolve_ref(pe.name_sym))
            diag.add_note(
                did,
                pe.span if pe.span.file.is_valid() else span,
                String("missing parameter '", pname, "'"),
            )
    return did


def unwrap_import_decl_fast(dm: DeclMaterializer, d_in: DeclId) -> DeclId:
    return unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, d_in
    )


def is_std_none_or_none_struct_type(dm: DeclMaterializer, tid: TypeId) -> Bool:
    """Returns `True` iff `tid` is `TypeKind.none_type()` or `std`'s `NoneType` struct.
    """
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .none_type():
            return True
        case .struct_type(sd, _):
            var sdu = unwrap_import_decl_fast(dm, sd)
            return dm.arenas.std_symbols.is_kind(sdu, StdSymbolKind.none_type)
        case _:
            pass
    return False


def extract_struct_type_and_params(
    type_arena: TypeArena, tid: TypeId
) -> Optional[Tuple[DeclId, SliceSpan]]:
    var c = pre_align_param(tid, type_arena)
    if not c.is_valid() or Int(c.raw) >= Int(type_arena.count()):
        return None
    match type_arena.get(c).kind:
        case .struct_type(sd, pspan):
            return (sd, pspan)
        case .meta_type(inner):
            var ic = pre_align_param(inner, type_arena)
            if ic.is_valid() and Int(ic.raw) < Int(type_arena.count()):
                if case .struct_type(sd, pspan) = type_arena.get(ic).kind:
                    return (sd, pspan)
        case .ref_type(inner, _, _):
            var ic = pre_align_param(inner, type_arena)
            if ic.is_valid() and Int(ic.raw) < Int(type_arena.count()):
                if case .struct_type(sd, pspan) = type_arena.get(ic).kind:
                    return (sd, pspan)
        case _:
            pass
    return None


def unwrap_upcast_downcast_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> ParamExprId:
    var cur = pe
    for _ in range(8):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            break
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(inner_pe, _) | .downcast(inner_pe, _):
                cur = inner_pe
            case .value(.symbolic_param_expr(inner_pe)):
                cur = inner_pe
            case .param_op(opc, args_span, _):
                if opc == ParamOpCode.rebind and args_span.count == 1:
                    var a = dm.arenas.param_exprs._snapshot_args(args_span)
                    if len(a) == 1 and a[0].is_valid():
                        cur = a[0]
                    else:
                        break
                else:
                    break
            case _:
                break
    return cur


def unwrap_struct_generator_type(dm: DeclMaterializer, tid: TypeId) -> TypeId:
    """Unwraps `TypeKind.generator_type(_, body, _)` when `body` is a `struct_type`
    or `meta_type(struct_type)`."""
    var cur = pre_align_param(tid, dm.arenas.types)
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= Int(dm.arenas.types.count()):
            break
        if case .generator_type(_, body, _) = dm.arenas.types.get(cur).kind:
            var bc = pre_align_param(body, dm.arenas.types)
            if bc.is_valid() and Int(bc.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(bc).kind:
                    case .struct_type(_, _):
                        cur = bc
                        continue
                    case .meta_type(m_in):
                        var mc = pre_align_param(m_in, dm.arenas.types)
                        if mc.is_valid() and Int(mc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(_, _) = dm.arenas.types.get(
                                mc
                            ).kind:
                                cur = mc
                                continue
                    case _:
                        pass
        break
    return cur


def extract_bool_from_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> Optional[Bool]:
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.bool_val(bv)):
            return bv
        case .value(.int_val(iv, ity)):
            var itc = pre_align_param(ity, dm.arenas.types)
            if itc.is_valid() and Int(itc.raw) < Int(dm.arenas.types.count()):
                if case .mlir_int_type(bw, _) = dm.arenas.types.get(itc).kind:
                    if bw == 1:
                        return iv != 0
        case .value(.struct_val(stid, fields)):
            var stc = pre_align_param(stid, dm.arenas.types)
            if stc.is_valid() and Int(stc.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(sd_r, _) = dm.arenas.types.get(stc).kind:
                    var sd = unwrap_import_decl_fast(dm, sd_r)
                    if dm.arenas.std_symbols.is_kind(
                        sd, StdSymbolKind.bool_type
                    ):
                        var fargs = dm.arenas.param_exprs._snapshot_args(fields)
                        if len(fargs) > 0:
                            return extract_bool_from_pe(dm, fargs[0])
        case _:
            pass
    return None


def extract_dtype_from_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> Optional[UInt16]:
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    if case .value(pv) = dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        if case .dtype_val(dt) = pv:
            return dt
        if case .struct_val(_, fspan) = pv:
            if fspan.count == 1:
                var flds = dm.arenas.param_exprs._snapshot_args(fspan)
                if len(flds) == 1:
                    return extract_dtype_from_pe(dm, flds[0])
    return None


def _pe_is_unevaluated_comptime_apply(
    dm: DeclMaterializer, pe: ParamExprId, depth: Int = 0
) -> Bool:
    """Returns True when `pe` is (or folds over) an unevaluated comptime `.apply`
    (such as `simd_width_of[DType.float32]()`) rather than a rigid generic param
    or conflicting concrete integer."""
    if (
        depth > 8
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return False
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .apply(_, _, _):
            return True
        case .param_op(_, args, _):
            var av = dm.arenas.param_exprs._snapshot_args(args)
            for i in range(len(av)):
                if _pe_is_unevaluated_comptime_apply(dm, av[i], depth + 1):
                    return True
        case .upcast(inn, _) | .downcast(inn, _):
            return _pe_is_unevaluated_comptime_apply(dm, inn, depth + 1)
        case .value(.struct_val(_, fspan)):
            if fspan.count == 1:
                var flds = dm.arenas.param_exprs._snapshot_args(fspan)
                if len(flds) == 1:
                    return _pe_is_unevaluated_comptime_apply(
                        dm, flds[0], depth + 1
                    )
        case _:
            pass
    return False


def _unwrap_simd_length_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> ParamExprId:
    """Peels `upcast`/`downcast`, single-field `struct_val` wrappers (`SIMDLength`/
    `Int`), single-arg `ParamOpCode.rebind`, and `_mlir_value`/`_value` field extracts
    to expose the underlying scalar/symbolic integer width expression."""
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    for _ in range(12):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            break
        var nxt = cur
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .value(.struct_val(_, fspan)):
                if fspan.count == 1:
                    var flds = dm.arenas.param_exprs._snapshot_args(fspan)
                    if len(flds) == 1:
                        nxt = unwrap_upcast_downcast_pe(dm, flds[0])
            case .param_op(op, args, _):
                if op == ParamOpCode.rebind and args.count == 1:
                    var av = dm.arenas.param_exprs._snapshot_args(args)
                    if len(av) == 1:
                        nxt = unwrap_upcast_downcast_pe(dm, av[0])
            case .struct_extract(base, fidx, _):
                if fidx == 0 and base.is_valid():
                    nxt = unwrap_upcast_downcast_pe(dm, base)
            case .struct_extract_named(base, sym, _):
                var nm = dm.arenas.interner.resolve_ref(sym)
                if (nm == "_mlir_value" or nm == "_value") and base.is_valid():
                    nxt = unwrap_upcast_downcast_pe(dm, base)
            case _:
                pass
        if nxt == cur:
            break
        cur = nxt
    return cur


def extract_int_from_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> Optional[Int64]:
    var cur = _unwrap_simd_length_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    if case .value(.int_val(iv, _)) = dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        return iv
    return None


def extract_type_from_pe(dm: DeclMaterializer, pe: ParamExprId) -> TypeId:
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return TypeId.INVALID
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.type_val(tv)) | .value(.singleton_val(tv)) | .type_param(
            tv, _
        ):
            return tv
        case _:
            return TypeId.INVALID


def extract_origin_mut_from_type(
    dm: DeclMaterializer, tid: TypeId
) -> Optional[Bool]:
    var stc = pre_align_param(tid, dm.arenas.types)
    for _ in range(6):
        if not stc.is_valid() or Int(stc.raw) >= Int(dm.arenas.types.count()):
            return None
        match dm.arenas.types.get(stc).kind:
            case .generator_type(_, body_t, _):
                stc = pre_align_param(body_t, dm.arenas.types)
            case .meta_type(m_in):
                stc = pre_align_param(m_in, dm.arenas.types)
            case .ref_type(r_in, _, _):
                stc = pre_align_param(r_in, dm.arenas.types)
            case _:
                break
    if not stc.is_valid() or Int(stc.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(stc).kind:
        case .origin_type(m):
            if m == OriginMutability.mut():
                return True
            if m == OriginMutability.imm():
                return False
        case .struct_type(sd_r, pspan):
            var sd = unwrap_import_decl_fast(dm, sd_r)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if (
                sk != StdSymbolKind.origin
                and sk != StdSymbolKind.mut_origin
                and sk != StdSymbolKind.imm_origin
                and sk != StdSymbolKind.origin_set
            ):
                return None
            if sk == StdSymbolKind.mut_origin:
                return True
            if sk == StdSymbolKind.imm_origin:
                return False
            var pv = dm.arenas.types.param_slice_view(pspan)
            for k in range(len(pv)):
                if case .some(b) = extract_bool_from_pe(dm, pv[k]):
                    return b
                var p_cur = unwrap_upcast_downcast_pe(dm, pv[k])
                if p_cur.is_valid() and Int(p_cur.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.origin_val(oid2)) = (
                        dm.arenas.param_exprs.nodes[Int(p_cur.raw)]
                    ):
                        if oid2.is_valid() and Int(oid2.raw) < Int(
                            dm.arenas.origins.count()
                        ):
                            var m2 = dm.arenas.origins.mutability_of(oid2)
                            if m2 == OriginMutability.mut():
                                return True
                            if m2 == OriginMutability.imm():
                                return False
        case _:
            pass
    return None


def extract_origin_mut_from_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> Optional[Bool]:
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.origin_val(oid)):
            if oid.is_valid() and Int(oid.raw) < Int(dm.arenas.origins.count()):
                var m = dm.arenas.origins.mutability_of(oid)
                if m == OriginMutability.mut():
                    return True
                if m == OriginMutability.imm():
                    return False
        case .value(.struct_val(stid, fspan)):
            if case .some(b) = extract_origin_mut_from_type(dm, stid):
                return b
            var flds = dm.arenas.param_exprs._snapshot_args(fspan)
            for fi in range(len(flds)):
                var f_cur = unwrap_upcast_downcast_pe(dm, flds[fi])
                if f_cur.is_valid() and Int(f_cur.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.origin_val(oid_f)) = (
                        dm.arenas.param_exprs.nodes[Int(f_cur.raw)]
                    ):
                        if oid_f.is_valid() and Int(oid_f.raw) < Int(
                            dm.arenas.origins.count()
                        ):
                            var mf = dm.arenas.origins.mutability_of(oid_f)
                            if mf == OriginMutability.mut():
                                return True
                            if mf == OriginMutability.imm():
                                return False
        case .value(.type_val(stid)) | .value(
            .singleton_val(stid)
        ) | .type_param(stid, _):
            if case .some(b) = extract_origin_mut_from_type(dm, stid):
                return b
        case .param_decl_ref(d_ref, ptid):
            if case .some(b) = extract_origin_mut_from_type(dm, ptid):
                return b
            var du = unwrap_import_decl_fast(dm, d_ref)
            if dm.arenas.decls.is_valid_id(du):
                if dm.arenas.decls.has_signature(du):
                    if case .some(b2) = extract_origin_mut_from_type(
                        dm, dm.arenas.decls.get_signature(du).type_id
                    ):
                        return b2
                if dm.arenas.decls.has_body(du):
                    if case .some(cv_d) = dm.arenas.decls.get_body(
                        du
                    ).comptime_value:
                        match cv_d:
                            case .origin_val(oid_d):
                                if oid_d.is_valid() and Int(oid_d.raw) < Int(
                                    dm.arenas.origins.count()
                                ):
                                    var md = dm.arenas.origins.mutability_of(
                                        oid_d
                                    )
                                    if md == OriginMutability.mut():
                                        return True
                                    if md == OriginMutability.imm():
                                        return False
                            case .struct_val(sv_t, _):
                                if case .some(b3) = (
                                    extract_origin_mut_from_type(dm, sv_t)
                                ):
                                    return b3
                            case .symbolic_param_expr(spe_d):
                                if spe_d != cur:
                                    if case .some(b4) = (
                                        extract_origin_mut_from_pe(dm, spe_d)
                                    ):
                                        return b4
                            case _:
                                pass
        case .param_index_ref(_, _, ptid):
            if case .some(b) = extract_origin_mut_from_type(dm, ptid):
                return b
        case _:
            pass
    return None


def is_parametric_origin_type(
    dm: DeclMaterializer, tid: TypeId
) -> Tuple[Bool, ParamExprId]:
    """Returns `(True, mut_pe)` when `tid` represents a parametric `Origin`
    whose mutability is not concretely `True`/`False` (e.g. `Origin[mut=m]`
    from `ref[_]`)."""
    var stc = pre_align_param(tid, dm.arenas.types)
    var hops = 0
    while hops < 6:
        hops += 1
        if not stc.is_valid() or Int(stc.raw) >= Int(dm.arenas.types.count()):
            return (False, ParamExprId.INVALID)
        var stk = dm.arenas.types.get(stc).kind
        if case .generator_type(_, body_t, _) = stk:
            stc = pre_align_param(body_t, dm.arenas.types)
        elif case .meta_type(m_in) = stk:
            stc = pre_align_param(m_in, dm.arenas.types)
        elif case .ref_type(r_in, _, _) = stk:
            stc = pre_align_param(r_in, dm.arenas.types)
        else:
            break
    if not stc.is_valid() or Int(stc.raw) >= Int(dm.arenas.types.count()):
        return (False, ParamExprId.INVALID)
    match dm.arenas.types.get(stc).kind:
        case .origin_type(m):
            if case .parametric(mpe) = m:
                return (True, mpe)
        case .struct_type(sd_r, pspan):
            var sd = unwrap_import_decl_fast(dm, sd_r)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if sk != StdSymbolKind.origin and sk != StdSymbolKind.origin_set:
                return (False, ParamExprId.INVALID)
            var pv = dm.arenas.types.param_slice_view(pspan)
            if len(pv) == 0:
                return (True, ParamExprId.INVALID)
            if not extract_bool_from_pe(dm, pv[0]):
                var p0 = unwrap_upcast_downcast_pe(dm, pv[0])
                if p0.is_valid() and Int(p0.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.origin_val(oid0)) = (
                        dm.arenas.param_exprs.nodes[Int(p0.raw)]
                    ):
                        if oid0.is_valid() and Int(oid0.raw) < Int(
                            dm.arenas.origins.count()
                        ):
                            var m0 = dm.arenas.origins.mutability_of(oid0)
                            if (
                                m0 == OriginMutability.mut()
                                or m0 == OriginMutability.imm()
                            ):
                                return (False, ParamExprId.INVALID)
                            if case .parametric(mpe0) = m0:
                                return (True, mpe0)
                return (True, pv[0])
        case _:
            pass
    return (False, ParamExprId.INVALID)


def is_parametric_origin_pe(
    dm: DeclMaterializer, pe: ParamExprId, raw_et: TypeId
) -> Tuple[Bool, ParamExprId]:
    """Returns `(True, mut_pe)` when `pe` (or `raw_et`) is a parametric `Origin`
    whose mutability is not concretely known (`OriginMutability.parametric`),
    such as `origin_of(buf)` for `ref[_] buf` (B19e)."""
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if cur.is_valid() and Int(cur.raw) < len(dm.arenas.param_exprs.nodes):
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .value(.origin_val(oid)):
                if oid.is_valid() and Int(oid.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    if case .parametric(mpe) = dm.arenas.origins.mutability_of(
                        oid
                    ):
                        return (True, mpe)
            case .value(.struct_val(stid, fspan)):
                var st_r = is_parametric_origin_type(dm, stid)
                if st_r[0]:
                    return st_r
                var flds = dm.arenas.param_exprs._snapshot_args(fspan)
                for fi in range(len(flds)):
                    var f_cur = unwrap_upcast_downcast_pe(dm, flds[fi])
                    if f_cur.is_valid() and Int(f_cur.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.origin_val(oid_f)) = (
                            dm.arenas.param_exprs.nodes[Int(f_cur.raw)]
                        ):
                            if oid_f.is_valid() and Int(oid_f.raw) < Int(
                                dm.arenas.origins.count()
                            ):
                                if case .parametric(mpe_f) = (
                                    dm.arenas.origins.mutability_of(oid_f)
                                ):
                                    return (True, mpe_f)
            case .value(.type_val(stid)) | .value(
                .singleton_val(stid)
            ) | .type_param(stid, _):
                var st_r = is_parametric_origin_type(dm, stid)
                if st_r[0]:
                    return st_r
            case .param_decl_ref(d_ref, ptid):
                var pt_r = is_parametric_origin_type(dm, ptid)
                if pt_r[0]:
                    return pt_r
                var du = unwrap_import_decl_fast(dm, d_ref)
                if dm.arenas.decls.is_valid_id(
                    du
                ) and dm.arenas.decls.has_signature(du):
                    var sig_r = is_parametric_origin_type(
                        dm, dm.arenas.decls.get_signature(du).type_id
                    )
                    if sig_r[0]:
                        return sig_r
            case .param_index_ref(_, _, ptid):
                var pt_r = is_parametric_origin_type(dm, ptid)
                if pt_r[0]:
                    return pt_r
            case _:
                pass
    if raw_et.is_valid():
        return is_parametric_origin_type(dm, raw_et)
    return (False, ParamExprId.INVALID)


def unpack_type_proj_app_args(
    dm: DeclMaterializer, pe: ParamExprId
) -> List[ParamExprId]:
    """Unpacks subscript arguments stored in a `TypeKind.type_projection`'s
    `pe` payload (`param_list_val` or single `ParamExprId`)."""
    var out = List[ParamExprId]()
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return out^
    if case .value(.param_list_val(_, sp)) = dm.arenas.param_exprs.nodes[
        Int(pe.raw)
    ]:
        return dm.arenas.param_exprs._snapshot_args(sp)
    out.append(pe)
    return out^


def member_alias_has_own_params(dm: DeclMaterializer, m_decl: DeclId) -> Bool:
    if not dm.arenas.decls.get_param_specs(m_decl).is_empty():
        return True
    return (
        dm.arenas.decls.has_signature(m_decl)
        and not dm.arenas.decls.get_signature(m_decl).param_decls.is_empty()
    )


def align_member_alias_app_args(
    dm: DeclMaterializer, m_decl: DeclId, app_args: List[ParamExprId]
) -> List[ParamExprId]:
    """Pads `app_args` with leading `ParamExprId.INVALID` slots when a member
    alias has leading `//` (`infer_only`) parameters (e.g.
    `DefaultEngine.StorageType[mut: Bool, //, dtype, origin, address_space]`).
    """
    var ps = dm.arenas.decls.get_param_specs(m_decl)
    var n_total = 0
    var lead_infer = 0
    if not ps.is_empty():
        var pv = dm.arenas.types.fn_param_slice_view(ps)
        n_total = len(pv)
        for i in range(len(pv)):
            if pv[i].passing == PassingKind.infer_only:
                lead_infer += 1
            else:
                break
    elif dm.arenas.decls.has_signature(m_decl):
        n_total = Int(dm.arenas.decls.get_signature(m_decl).param_decls.count)
        if n_total > len(app_args):
            lead_infer = n_total - len(app_args)
    if lead_infer <= 0 or n_total <= len(app_args):
        return app_args.copy()
    var out = List[ParamExprId](capacity=lead_infer + len(app_args))
    for _ in range(lead_infer):
        out.append(ParamExprId.INVALID)
    for i in range(len(app_args)):
        out.append(app_args[i])
    return out^


def is_origin_struct_type(
    dm: DeclMaterializer, tid: TypeId, depth: Int = 0
) -> Bool:
    if depth > 4:
        return False
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .struct_type(sd_r, _):
            var sd = unwrap_import_decl_fast(dm, sd_r)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            return (
                sk == StdSymbolKind.origin
                or sk == StdSymbolKind.imm_origin
                or sk == StdSymbolKind.mut_origin
            )
        case .generator_type(_, body_tid, _):
            return is_origin_struct_type(dm, body_tid, depth + 1)
        case .meta_type(m_inner):
            return is_origin_struct_type(dm, m_inner, depth + 1)
        case _:
            pass
    return False


def extract_origin_id_from_pval(
    pv: PValue, dm: DeclMaterializer
) -> Optional[OriginId]:
    if case .origin_val(oid) = pv:
        if oid.is_valid():
            return oid
    elif case .symbolic_param_expr(se) = pv:
        var cur_se = unwrap_upcast_downcast_pe(dm, se)
        if cur_se.is_valid() and Int(cur_se.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .value(inner_pv) = dm.arenas.param_exprs.nodes[
                Int(cur_se.raw)
            ]:
                if case .origin_val(oid_s) = inner_pv:
                    if oid_s.is_valid():
                        return oid_s
                elif case .struct_val(stid_s, _) = inner_pv:
                    var stc_s = pre_align_param(stid_s, dm.arenas.types)
                    if stc_s.is_valid() and Int(stc_s.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(_, pspan_s) = dm.arenas.types.get(
                            stc_s
                        ).kind:
                            var pv_ss = dm.arenas.types.param_slice_view(
                                pspan_s
                            )
                            for ks in range(len(pv_ss)):
                                var pes = pv_ss[ks]
                                if pes.is_valid() and Int(pes.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .value(.origin_val(oid_ss)) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(pes.raw)
                                        ]
                                    ):
                                        if oid_ss.is_valid():
                                            return oid_ss
    elif case .struct_val(stid, _) = pv:
        var stc = pre_align_param(stid, dm.arenas.types)
        if stc.is_valid() and Int(stc.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(_, pspan) = dm.arenas.types.get(stc).kind:
                var pv_s = dm.arenas.types.param_slice_view(pspan)
                for k in range(len(pv_s)):
                    var pe = pv_s[k]
                    if pe.is_valid() and Int(pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(
                            .origin_val(oid)
                        ) = dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                            if oid.is_valid():
                                return oid
    return None


def is_typelist_type(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var ct = pre_align_param(
        unwrap_struct_generator_type(dm, tid), dm.arenas.types
    )
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .struct_type(sd_r, _) = dm.arenas.types.get(ct).kind:
        var sd = unwrap_import_decl_fast(dm, sd_r)
        return dm.arenas.std_symbols.is_kind_or_unmounted_mock(
            sd, dm.arenas.decls, dm.arenas.interner, StdSymbolKind.type_list
        )
    return False


def is_mutable_lvalue_cvalue(dm: DeclMaterializer, cv: CValue) -> Bool:
    if (
        cv.category == ValueCategory.rvalue
        or cv.category == ValueCategory.pvalue
    ):
        return False
    if cv.origin.is_valid() and Int(cv.origin.raw) < Int(
        dm.arenas.origins.count()
    ):
        var m = dm.arenas.origins.mutability_of(cv.origin)
        if m == OriginMutability.imm():
            return False
    return cv.category == ValueCategory.lvalue


def is_nonmaterializable_literal_type(
    dm: DeclMaterializer, tid: TypeId
) -> Bool:
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .pop_int_literal_type() | .pop_float_literal_type():
            return True
        case .struct_type(sd_raw, _):
            if sd_raw in dm.nonmaterializable_decls:
                return True
            var sd_nl = unwrap_import_decl_fast(dm, sd_raw)
            var nl_k = dm.arenas.std_symbols.kind_of_decl(sd_nl)
            if (
                nl_k == StdSymbolKind.int_literal
                or nl_k == StdSymbolKind.float_literal
                or nl_k == StdSymbolKind.string_literal
            ):
                return True
        case _:
            pass
    return False


struct _ParamRefPredHook(IrPredicateHook):
    """Unified O(|V|) DAG predicate for free param refs and symbolic/deferred IR.
    """

    var check_symbolic: Bool

    def __init__(out self, check_symbolic: Bool):
        self.check_symbolic = check_symbolic

    def ignore_meta_type_slots(self) -> Bool:
        return True

    def ignore_struct_val_type_slot(self) -> Bool:
        return True

    def check_type(
        self,
        tid: TypeId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        match types.get(tid).kind:
            case .param_decl_type(_) | .param_index_type(_, _):
                return True
            case (
                .type_projection(_, _, _)
                | .param_list_type(_)
                | .mlir_deferred_type(_)
            ):
                if self.check_symbolic:
                    return True
                if case .type_projection(_, _, _) = types.get(tid).kind:
                    return None
                return False
            case .ref_type(_, _, _) | .struct_type(_, _) | .tuple_type(_):
                return None
            case .simd_type(_, _) | .pointer_type(_, _, _) | .variant_type(_):
                return None if self.check_symbolic else Optional[Bool](False)
            case _:
                return False

    def check_pe(
        self,
        pid: ParamExprId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        match exprs.nodes[Int(pid.raw)]:
            case .param_decl_ref(_, _) | .param_index_ref(_, _, _):
                return True
            case (
                .unpacked(_)
                | .apply(_, _, _)
                | .bind_params(_, _, _)
                | .quote_node(_)
                | .param_list_size(_)
                | .param_list_get(_, _, _)
                | .get_witness(_, _, _, _)
            ):
                return self.check_symbolic
            case (
                .param_op(_, _, _)
                | .struct_extract(_, _, _)
                | .struct_extract_named(_, _, _)
                | .type_param(_, _)
            ):
                return Optional[Bool](True) if self.check_symbolic else None
            case (
                .upcast(_, _)
                | .downcast(_, _)
                | .value(.symbolic_param_expr(_))
                | .value(.type_val(_))
                | .value(.singleton_val(_))
                | .value(.param_list_val(_, _))
                | .value(.struct_val(_, _))
            ):
                return None
            case .value(.origin_val(_)) | .param_identical(_):
                return Optional[Bool](False) if self.check_symbolic else None
            case _:
                return False

    def check_origin(
        self,
        oid: OriginId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        if self.check_symbolic:
            return False
        match origins.get(oid):
            case .param_decl_ref(_, _) | .param_index_ref(
                _, _, _
            ) | .implicit_origin_ref(_, _, _):
                return True
            case _:
                return False

    def check_trait_ref(
        self,
        tref: TraitRefId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        return False


def has_free_param_ref_in_type(
    dm: DeclMaterializer, tid: TypeId, depth: Int = 0
) -> Bool:
    _ = depth
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    return run_ir_predicate(
        DAG_KIND_TYPE,
        tid.raw,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        _ParamRefPredHook(check_symbolic=False),
    )


def is_symbolic_or_deferred_type_arenas(
    tid: TypeId,
    types: TypeArena,
    exprs: ParamExprStore,
    origins: OriginArena,
    traits: TraitRefArena,
    constraints: ConstraintArena,
) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(types.count()):
        return False
    return run_ir_predicate(
        DAG_KIND_TYPE,
        tid.raw,
        types,
        exprs,
        origins,
        traits,
        constraints,
        _ParamRefPredHook(check_symbolic=True),
    )


def is_symbolic_param_expr(
    dm: DeclMaterializer, pe: ParamExprId, depth: Int = 0
) -> Bool:
    _ = depth
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    return run_ir_predicate(
        DAG_KIND_PE,
        pe.raw,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        _ParamRefPredHook(check_symbolic=True),
    )


def is_symbolic_or_deferred_type(
    dm: DeclMaterializer, tid: TypeId, depth: Int = 0
) -> Bool:
    _ = depth
    return is_symbolic_or_deferred_type_arenas(
        tid,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
    )


def is_symbolic_or_hole_pe_for_struct(
    dm: DeclMaterializer, pe: ParamExprId
) -> Bool:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return True
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(pv):
            match pv:
                case .ellipsis_val():
                    return True
                case .type_val(tv):
                    return is_symbolic_or_deferred_type(dm, tv)
                case .struct_val(st, _):
                    return is_symbolic_or_deferred_type(dm, st)
                case .origin_val(oid):
                    if oid.is_valid() and Int(oid.raw) < Int(
                        dm.arenas.origins.count()
                    ):
                        match dm.arenas.origins.get(oid):
                            case .param_index_ref(_, _, _) | .param_decl_ref(
                                _, _
                            ) | .implicit_origin_ref(_, _, _):
                                return True
                            case _:
                                pass
                    return False
                case _:
                    return False
        case .type_param(tv, _):
            return is_symbolic_or_deferred_type(dm, tv)
        case .param_index_ref(_, _, _) | .param_decl_ref(_, _):
            return True
        case _:
            return True


def has_symbolic_or_hole_in_pspan(
    dm: DeclMaterializer, pspan: SliceSpan
) -> Bool:
    var pv = dm.arenas.types.param_slice_view(pspan)
    for i in range(len(pv)):
        if is_symbolic_or_hole_pe_for_struct(dm, pv[i]):
            return True
    return False


def safe_intern_pvalue(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    pv: PValue,
    span: FileSpan,
) -> ParamExprId:
    """Interns `pv` into `ParamExprStore`, ensuring any `.error_pval` carries a valid `DiagId` (Rule E1).
    """
    if case .error_pval(d) = pv:
        var ed = d if d.is_valid() else diag.emit(
            "comptime-eval-error", span, "invalid comptime value"
        )
        return dm.arenas.param_exprs.make_error_pval(ed)
    return _pvalue_to_param_expr(dm.arenas.param_exprs, pv)


def struct_param_specs_snap(
    dm: DeclMaterializer, sd: DeclId
) -> List[FnParamSpec]:
    var out = List[FnParamSpec]()
    if not dm.arenas.decls.is_valid_id(sd):
        return out^
    var s_psp = dm.arenas.decls.get_param_specs(sd)
    if s_psp.is_empty() and dm.arenas.decls.has_signature(sd):
        var s_tid = pre_align_param(
            dm.arenas.decls.get_signature(sd).type_id, dm.arenas.types
        )
        if s_tid.is_valid() and Int(s_tid.raw) < Int(dm.arenas.types.count()):
            if case .type_signature(ps) = dm.arenas.types.get(s_tid).kind:
                s_psp = ps
    var pv = dm.arenas.types.fn_param_slice_view(s_psp)
    for i in range(len(pv)):
        out.append(pv[i])
    return out^


def lookup_std_or_prelude_struct(
    name: String,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> DeclId:
    var sym = dm.arenas.interner.intern(name)
    var hits = dm.lookup_prelude_symbol(diag, sym)
    if len(hits) == 0 and dm.pg.top_level_scope.is_valid():
        hits = dm.arenas.scopes.lookup_local(dm.pg.top_level_scope, sym)
    if len(hits) == 0:
        for di in range(Int(dm.arenas.decls.count())):
            var d = DeclId(UInt32(di))
            var e = dm.arenas.decls.get_entry(d).copy()
            if e.name_sym == sym and (
                e.kind == DeclKind.struct_decl or e.kind == DeclKind.alias_decl
            ):
                hits.append(d)
                break
    for i in range(len(hits)):
        var d = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, hits[i], use_site
        )
        if dm.arenas.decls.is_valid_id(d):
            var k = dm.arenas.decls.get_entry(d).kind
            if k == DeclKind.struct_decl or k == DeclKind.alias_decl:
                return d
    return DeclId.INVALID


struct _MojocBaseTypeSubstHook[
    decls_o: ImmOrigin,
    map_o: ImmOrigin,
    bargs_o: ImmOrigin,
](IrRewriteHook):
    """Hook for `subst_mojoc_base_type_params` delegating traversal to `ir/transform.mojo`.
    """

    var bt: TypeId
    var sd: DeclId
    var self_sym: UInt32
    var uself_sym: UInt32
    var decls: Pointer[DeclArena, Self.decls_o]
    var d_map: Pointer[Dict[DeclId, ParamExprId], Self.map_o]
    var bargs: ImmSpan[ParamExprId, Self.bargs_o]

    def __init__(
        out self,
        bt: TypeId,
        sd: DeclId,
        self_sym: UInt32,
        uself_sym: UInt32,
        decls: Pointer[DeclArena, Self.decls_o],
        d_map: Pointer[Dict[DeclId, ParamExprId], Self.map_o],
        bargs: ImmSpan[ParamExprId, Self.bargs_o],
    ):
        self.bt = bt
        self.sd = sd
        self.self_sym = self_sym
        self.uself_sym = uself_sym
        self.decls = decls
        self.d_map = d_map
        self.bargs = bargs

    def pre_type(
        mut self,
        tid: TypeId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[TypeId]:
        if case .param_decl_type(pd) = types.get(tid).kind:
            if self.decls[].is_valid_id(pd):
                var pd_sym = self.decls[].get_entry(pd).name_sym
                if pd_sym == self.self_sym or pd_sym == self.uself_sym:
                    return self.bt
            if case .some(pe) = self.d_map[].find(pd):
                if case .some(tv) = extract_type_from_param_expr(
                    pe, exprs, types, unwrap_upcast=True
                ):
                    return tv
            return tid
        return None

    def pre_pe(
        mut self,
        pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[ParamExprId]:
        if case .param_decl_ref(pd, _) = exprs.nodes[Int(pid.raw)]:
            if case .some(rep) = self.d_map[].find(pd):
                var out_pe = rep
                if out_pe.is_valid() and Int(out_pe.raw) < len(exprs.nodes):
                    if case .type_param(tv_c, _) = exprs.nodes[Int(out_pe.raw)]:
                        if (
                            tv_c.is_valid()
                            and not is_symbolic_or_deferred_type_arenas(
                                tv_c,
                                types,
                                exprs,
                                origins,
                                traits,
                                constraints,
                            )
                        ):
                            out_pe = exprs.intern(
                                ParamExprNode.value(PValue.type_val(tv_c))
                            )
                return out_pe
        return None

    def post_origin(
        mut self,
        orig_oid: OriginId,
        rebuilt_oid: OriginId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> OriginId:
        if case .param_decl_ref(pd, new_mut) = origins.get(rebuilt_oid):
            if case .some(rep) = self.d_map[].find(pd):
                if case .some(ro) = extract_origin_from_param_expr_with_types(
                    rep, exprs, types, origins, new_mut
                ):
                    return ro
        return rebuilt_oid

    def post_pe(
        mut self,
        orig_pid: ParamExprId,
        rebuilt_pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> ParamExprId:
        var cur = rebuilt_pid
        while cur.is_valid() and Int(cur.raw) < len(exprs.nodes):
            if case .upcast(iu, _) = exprs.nodes[Int(cur.raw)]:
                cur = iu
            elif case .downcast(id_u, _) = exprs.nodes[Int(cur.raw)]:
                cur = id_u
            else:
                break
        if cur.is_valid() and Int(cur.raw) < len(exprs.nodes):
            if case .type_param(tv_c, _) = exprs.nodes[Int(cur.raw)]:
                if tv_c.is_valid() and not is_symbolic_or_deferred_type_arenas(
                    tv_c, types, exprs, origins, traits, constraints
                ):
                    return exprs.intern(
                        ParamExprNode.value(PValue.type_val(tv_c))
                    )
        return cur

    def post_type(
        mut self,
        orig_tid: TypeId,
        rebuilt_tid: TypeId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> TypeId:
        if not rebuilt_tid.is_valid() or Int(rebuilt_tid.raw) >= Int(
            types.count()
        ):
            return rebuilt_tid
        if case .struct_type(st_dc, st_ps) = types.get(rebuilt_tid).kind:
            var st_dc_c = st_dc
            if st_dc_c == self.sd and not st_ps.is_empty():
                var pv_view = types.param_slice_view(st_ps)
                var has_invalid_pdr = False
                for i in range(len(pv_view)):
                    if i >= len(self.bargs):
                        break
                    var p_i = pv_view[i]
                    if p_i.is_valid() and Int(p_i.raw) < len(exprs.nodes):
                        if case .param_decl_ref(pd, _) = exprs.nodes[
                            Int(p_i.raw)
                        ]:
                            if not self.decls[].is_valid_id(pd):
                                has_invalid_pdr = True
                                break
                if has_invalid_pdr:
                    var pv = List[ParamExprId](capacity=len(pv_view))
                    for i in range(len(pv_view)):
                        pv.append(pv_view[i])
                    for i in range(len(pv)):
                        if i >= len(self.bargs):
                            break
                        var p_i = pv[i]
                        if p_i.is_valid() and Int(p_i.raw) < len(exprs.nodes):
                            if case .param_decl_ref(pd, _) = exprs.nodes[
                                Int(p_i.raw)
                            ]:
                                if not self.decls[].is_valid_id(pd):
                                    var rep = self.bargs[i]
                                    if rep.is_valid() and Int(rep.raw) < len(
                                        exprs.nodes
                                    ):
                                        if case .type_param(
                                            tv_c, _
                                        ) = exprs.nodes[Int(rep.raw)]:
                                            if tv_c.is_valid() and not is_symbolic_or_deferred_type_arenas(
                                                tv_c,
                                                types,
                                                exprs,
                                                origins,
                                                traits,
                                                constraints,
                                            ):
                                                rep = exprs.intern(
                                                    ParamExprNode.value(
                                                        PValue.type_val(tv_c)
                                                    )
                                                )
                                    pv[i] = rep
                    var ns = types.intern_param_slice(ImmSpan(pv))
                    return types.intern(TypeKind.struct_type(st_dc_c, ns))
        return rebuilt_tid


def subst_mojoc_base_type_params(
    tid: TypeId,
    base_tid: TypeId,
    mut dm: DeclMaterializer,
    depth: Int = 0,
) -> TypeId:
    """Replaces remaining `.param_decl_type(pd)` references inside `tid` using
    `base_tid`'s struct parameter arguments, unwrapping `ParamExprNode.type_param`.
    """
    _ = depth
    if not tid.is_valid() or not base_tid.is_valid():
        return tid
    var bt = pre_align_param(base_tid, dm.arenas.types)
    var bt_hops = 0
    while bt_hops < 16:
        bt_hops += 1
        if not bt.is_valid() or Int(bt.raw) >= Int(dm.arenas.types.count()):
            return tid
        var btk = dm.arenas.types.get(bt).kind
        if case .ref_type(bi, _, _) = btk:
            bt = pre_align_param(bi, dm.arenas.types)
        elif case .meta_type(bi) = btk:
            bt = pre_align_param(bi, dm.arenas.types)
        elif case .generator_type(_, bi, _) = btk:
            bt = pre_align_param(bi, dm.arenas.types)
        else:
            break
    if not bt.is_valid() or Int(bt.raw) >= Int(dm.arenas.types.count()):
        return tid
    var sd: DeclId
    var bpspan: SliceSpan
    if case .struct_type(d, ps) = dm.arenas.types.get(bt).kind:
        sd = d
        bpspan = ps
    else:
        return tid
    if not dm.arenas.decls.is_valid_id(sd) or not dm.arenas.decls.has_signature(
        sd
    ):
        return tid
    var uself_sym = dm.arenas.interner.intern("_Self")
    var ct_pre = pre_align_param(tid, dm.arenas.types)
    if ct_pre.is_valid() and Int(ct_pre.raw) < Int(dm.arenas.types.count()):
        if case .param_decl_type(pd_self) = dm.arenas.types.get(ct_pre).kind:
            if dm.arenas.decls.is_valid_id(pd_self):
                var pd_sym = dm.arenas.decls.get_entry(pd_self).name_sym
                if (
                    pd_sym == StringInterner.SYM_SELF_TYPE
                    or pd_sym == uself_sym
                ):
                    return bt
    var pdecl_v = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(sd).param_decls
    )
    var barg_v = dm.arenas.types.param_slice_view(bpspan)
    if len(pdecl_v) == 0 or len(barg_v) == 0:
        return tid
    var pdecls = List[DeclId](capacity=len(pdecl_v))
    for i in range(len(pdecl_v)):
        pdecls.append(pdecl_v[i])
    var bargs = List[ParamExprId](capacity=len(barg_v))
    for i in range(len(barg_v)):
        bargs.append(unwrap_upcast_downcast_pe(dm, barg_v[i]))
    var eff_pdecls = pdecls.copy()
    if len(bargs) < len(pdecls):
        var spv = struct_param_specs_snap(dm, sd)
        if len(spv) == len(pdecls):
            var exp_pds = List[DeclId](capacity=len(pdecls))
            var no_mlir_pds = List[DeclId](capacity=len(pdecls))
            for i in range(len(spv)):
                var spnm = dm.arenas.interner.resolve_ref(spv[i].name_sym)
                if "._mlir_origin" not in spnm:
                    no_mlir_pds.append(pdecls[i])
                if spv[i].passing != PassingKind.infer_only:
                    exp_pds.append(pdecls[i])
            var b0_is_mut = False
            if len(bargs) > 0:
                if extract_bool_from_pe(dm, bargs[0]):
                    b0_is_mut = True
                elif bargs[0].is_valid() and Int(bargs[0].raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(bargs[0].raw)]:
                        case .param_decl_ref(b0_pd, b0_pdt):
                            if dm.arenas.decls.is_valid_id(b0_pd):
                                var b0n = dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(b0_pd).name_sym
                                )
                                if b0n == "mut" or ".mut" in b0n:
                                    b0_is_mut = True
                            if not b0_is_mut:
                                var b0_t = b0_pdt
                                if (
                                    not b0_t.is_valid()
                                    and dm.arenas.decls.is_valid_id(b0_pd)
                                    and dm.arenas.decls.has_signature(b0_pd)
                                ):
                                    b0_t = dm.arenas.decls.get_signature(
                                        b0_pd
                                    ).type_id
                                var b0_tc = pre_align_param(
                                    b0_t, dm.arenas.types
                                )
                                if b0_tc.is_valid() and Int(b0_tc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(b0_tc).kind:
                                        case .mlir_int_type(bw0, _):
                                            if bw0 == 1:
                                                b0_is_mut = True
                                        case .struct_type(b0_sd2, _):
                                            var b0_sdu2 = (
                                                unwrap_import_decl_fast(
                                                    dm, b0_sd2
                                                )
                                            )
                                            if dm.arenas.std_symbols.is_kind(
                                                b0_sdu2, StdSymbolKind.bool_type
                                            ):
                                                b0_is_mut = True
                                        case _:
                                            pass
                        case .param_index_ref(_, _, b0_pt):
                            var b0c = pre_align_param(b0_pt, dm.arenas.types)
                            if b0c.is_valid() and Int(b0c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(b0_sd, _) = (
                                    dm.arenas.types.get(b0c).kind
                                ):
                                    var b0_sdu = unwrap_import_decl_fast(
                                        dm, b0_sd
                                    )
                                    if dm.arenas.std_symbols.is_kind(
                                        b0_sdu, StdSymbolKind.bool_type
                                    ):
                                        b0_is_mut = True
                        case .value(.ellipsis_val()):
                            if (
                                len(bargs) >= 2
                                and bargs[1].is_valid()
                                and Int(bargs[1].raw)
                                < len(dm.arenas.param_exprs.nodes)
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(bargs[1].raw)
                                ]:
                                    case (
                                        .value(.type_val(_))
                                        | .value(.singleton_val(_))
                                        | .type_param(_, _)
                                        | .param_list_get(_, _, _)
                                    ):
                                        b0_is_mut = True
                                    case .param_decl_ref(b1_pd, b1_pt):
                                        var b1_t = b1_pt
                                        if (
                                            not b1_t.is_valid()
                                            and dm.arenas.decls.is_valid_id(
                                                b1_pd
                                            )
                                            and dm.arenas.decls.has_signature(
                                                b1_pd
                                            )
                                        ):
                                            b1_t = (
                                                dm.arenas.decls.get_signature(
                                                    b1_pd
                                                ).type_id
                                            )
                                        var b1_tc = pre_align_param(
                                            b1_t, dm.arenas.types
                                        )
                                        if b1_tc.is_valid() and Int(
                                            b1_tc.raw
                                        ) < Int(dm.arenas.types.count()):
                                            match dm.arenas.types.get(
                                                b1_tc
                                            ).kind:
                                                case (
                                                    .type_type()
                                                    | .trait_type(_)
                                                    | .trait_intersection(_)
                                                    | .some_trait(_)
                                                    | .meta_type(_)
                                                ):
                                                    b0_is_mut = True
                                                case _:
                                                    pass
                                    case .param_index_ref(_, _, b1_pt):
                                        var b1_tc = pre_align_param(
                                            b1_pt, dm.arenas.types
                                        )
                                        if b1_tc.is_valid() and Int(
                                            b1_tc.raw
                                        ) < Int(dm.arenas.types.count()):
                                            match dm.arenas.types.get(
                                                b1_tc
                                            ).kind:
                                                case (
                                                    .type_type()
                                                    | .trait_type(_)
                                                    | .trait_intersection(_)
                                                    | .some_trait(_)
                                                    | .meta_type(_)
                                                ):
                                                    b0_is_mut = True
                                                case _:
                                                    pass
                                    case _:
                                        pass
                        case .param_op(_, _, b0_opt):
                            var b0_oc = pre_align_param(b0_opt, dm.arenas.types)
                            if b0_oc.is_valid() and Int(b0_oc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(b0_oc).kind:
                                    case .mlir_int_type(bw0o, _):
                                        if bw0o == 1:
                                            b0_is_mut = True
                                    case .struct_type(b0_sd3, _):
                                        var b0_sdu3 = unwrap_import_decl_fast(
                                            dm, b0_sd3
                                        )
                                        if dm.arenas.std_symbols.is_kind(
                                            b0_sdu3, StdSymbolKind.bool_type
                                        ):
                                            b0_is_mut = True
                                    case _:
                                        pass
                        case _:
                            pass
            var sp0_is_mut_infer = (
                len(spv) > 0
                and spv[0].passing == PassingKind.infer_only
                and dm.arenas.interner.resolve_ref(spv[0].name_sym) == "mut"
            )
            if sp0_is_mut_infer and b0_is_mut:
                if len(bargs) <= len(no_mlir_pds) and len(no_mlir_pds) < len(
                    pdecls
                ):
                    eff_pdecls = no_mlir_pds^
            elif len(exp_pds) > 0 and len(bargs) <= len(exp_pds):
                eff_pdecls = exp_pds^

    var d_map = Dict[DeclId, ParamExprId]()
    var n = min(len(eff_pdecls), len(bargs))
    for i in range(n):
        if eff_pdecls[i].is_valid():
            var is_ell_ba = False
            if bargs[i].is_valid() and Int(bargs[i].raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                    Int(bargs[i].raw)
                ]:
                    is_ell_ba = True
            if not is_ell_ba:
                d_map[eff_pdecls[i]] = bargs[i]

    # Derive omitted or wildcard `infer_only` Bool mutability parameters
    # (e.g. `Pointer[mut: Bool, //, T, origin: Origin[mut=mut]]`) from bound
    # origin parameter arguments so member aliases like `Self.mut` resolve.
    var spv_m = struct_param_specs_snap(dm, sd)
    if len(spv_m) == len(pdecls):
        for mi in range(len(pdecls)):
            var mpd = pdecls[mi]
            if (
                not mpd.is_valid()
                or spv_m[mi].passing != PassingKind.infer_only
            ):
                continue
            var needs_mut_fill = mpd not in d_map
            if not needs_mut_fill:
                if case .some(existing_mpe) = d_map.find(mpd):
                    var em_u = unwrap_upcast_downcast_pe(dm, existing_mpe)
                    if em_u.is_valid() and Int(em_u.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(em_u.raw)]
                        ):
                            needs_mut_fill = True
            if not needs_mut_fill:
                continue
            var mp_tc = pre_align_param(spv_m[mi].type_id, dm.arenas.types)
            var mp_is_bool = False
            if mp_tc.is_valid() and Int(mp_tc.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(mp_tc).kind:
                    case .mlir_int_type(bw_m, _):
                        if bw_m == 1:
                            mp_is_bool = True
                    case .struct_type(bsd_m, _):
                        var bsd_mu = unwrap_import_decl_fast(dm, bsd_m)
                        if dm.arenas.std_symbols.is_kind(
                            bsd_mu, StdSymbolKind.bool_type
                        ):
                            mp_is_bool = True
                    case _:
                        pass
            if not mp_is_bool:
                continue
            for oi in range(len(pdecls)):
                if oi == mi or not pdecls[oi].is_valid():
                    continue
                var bound_ope: ParamExprId
                if case .some(bope) = d_map.find(pdecls[oi]):
                    bound_ope = bope
                else:
                    continue
                var op_tc = pre_align_param(spv_m[oi].type_id, dm.arenas.types)
                if not op_tc.is_valid() or Int(op_tc.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                var refs_mp = False
                match dm.arenas.types.get(op_tc).kind:
                    case .origin_type(om_sp):
                        if case .parametric(om_pe) = om_sp:
                            var om_u = unwrap_upcast_downcast_pe(dm, om_pe)
                            if om_u.is_valid() and Int(om_u.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(om_u.raw)
                                ]:
                                    case .param_decl_ref(r_pd, _):
                                        if r_pd == mpd:
                                            refs_mp = True
                                    case .param_index_ref(r_d, r_idx, _):
                                        if r_d == 0 and Int(r_idx) == mi:
                                            refs_mp = True
                                    case _:
                                        pass
                    case .struct_type(_, osp_r):
                        if (
                            is_origin_struct_type(dm, op_tc)
                            and not osp_r.is_empty()
                        ):
                            var opv = dm.arenas.types.param_slice_view(osp_r)
                            if len(opv) >= 1:
                                var om_u = unwrap_upcast_downcast_pe(dm, opv[0])
                                if om_u.is_valid() and Int(om_u.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    match dm.arenas.param_exprs.nodes[
                                        Int(om_u.raw)
                                    ]:
                                        case .param_decl_ref(r_pd, _):
                                            if r_pd == mpd:
                                                refs_mp = True
                                        case .param_index_ref(r_d, r_idx, _):
                                            if r_d == 0 and Int(r_idx) == mi:
                                                refs_mp = True
                                        case _:
                                            pass
                    case _:
                        pass
                if not refs_mp:
                    continue
                var bope_u = unwrap_upcast_downcast_pe(dm, bound_ope)
                if bope_u.is_valid() and Int(bope_u.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(ov_b) = dm.arenas.param_exprs.nodes[
                        Int(bope_u.raw)
                    ]:
                        if case .some(oid_b) = extract_origin_id_from_pval(
                            ov_b, dm
                        ):
                            if oid_b.is_valid() and Int(oid_b.raw) < Int(
                                dm.arenas.origins.count()
                            ):
                                var om_b = dm.arenas.origins.mutability_of(
                                    oid_b
                                )
                                if om_b == OriginMutability.mut():
                                    d_map[
                                        mpd
                                    ] = dm.arenas.param_exprs.make_bool(True)
                                    break
                                elif om_b == OriginMutability.imm():
                                    d_map[
                                        mpd
                                    ] = dm.arenas.param_exprs.make_bool(False)
                                    break
                                elif case .parametric(mp_b) = om_b:
                                    if mp_b.is_valid():
                                        d_map[mpd] = mp_b
                                        break
        # Fill omitted struct parameters that carry explicit defaults (e.g.
        # `Pointer[..., address_space: AddressSpace = .GENERIC]`).
        for di in range(len(pdecls)):
            var dpd = pdecls[di]
            if (
                dpd.is_valid()
                and dpd not in d_map
                and spv_m[di].has_default
                and spv_m[di].default_expr.is_valid()
            ):
                d_map[dpd] = spv_m[di].default_expr

    var hook = _MojocBaseTypeSubstHook(
        bt,
        sd,
        StringInterner.SYM_SELF_TYPE,
        uself_sym,
        Pointer(to=dm.arenas.decls),
        Pointer(to=d_map),
        ImmSpan(bargs),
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


def _eval_pe_preserving_budget(
    pe: ParamExprId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> EvalResult:
    var sv_steps = solver.eval_ctx.budget.steps_used
    var _sp_tmp_ev_diag = diag.begin_spec_scope()
    var ev = eval_param_expr_with_inliner(
        pe,
        solver.eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        solver.inliner,
        diag,
        use_site,
        emit_div_zero_error=False,
    )
    diag.end_spec_scope_rollback(_sp_tmp_ev_diag)
    solver.eval_ctx.budget.steps_used = sv_steps
    return ev^


def extract_tuple_elem_types_from_pe(
    dm: DeclMaterializer,
    pe: ParamExprId,
    mut out: List[TypeId],
    mut seen_plv: Bool,
    depth: Int = 0,
) -> Bool:
    if depth > 8:
        return False
    var pe_u = unwrap_upcast_downcast_pe(dm, pe)
    if not pe_u.is_valid() or Int(pe_u.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(pe_u.raw)]:
        case .unpacked(unp_in):
            var unp_u = unwrap_upcast_downcast_pe(dm, unp_in)
            if not unp_u.is_valid() or Int(unp_u.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                return False
            var unp_expandable = False
            match dm.arenas.param_exprs.nodes[Int(unp_u.raw)]:
                case .unpacked(_) | .param_list_concat(_, _):
                    unp_expandable = True
                case .value(uv):
                    if case .param_list_val(_, _) = uv:
                        unp_expandable = True
                    elif case .struct_val(_, _) = uv:
                        unp_expandable = True
                case _:
                    pass
            if not unp_expandable:
                return False
            return extract_tuple_elem_types_from_pe(
                dm, unp_u, out, seen_plv, depth + 1
            )
        case .type_param(et, _):
            out.append(et)
            return True
        case .value(v):
            if case .type_val(et) = v:
                out.append(et)
                return True
            elif case .param_list_val(_, lspan) = v:
                if seen_plv and depth == 0:
                    return True
                seen_plv = True
                var lvs = dm.arenas.param_exprs._snapshot_args(lspan)
                for li in range(len(lvs)):
                    if not extract_tuple_elem_types_from_pe(
                        dm, lvs[li], out, seen_plv, depth + 1
                    ):
                        return False
                return True
            elif case .struct_val(sv_tid, _) = v:
                var svc = pre_align_param(sv_tid, dm.arenas.types)
                if svc.is_valid() and Int(svc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(sv_sd_r, sv_ps) = dm.arenas.types.get(
                        svc
                    ).kind:
                        var sv_sd = unwrap_import_decl_fast(dm, sv_sd_r)
                        if dm.arenas.std_symbols.is_kind(
                            sv_sd, StdSymbolKind.type_list
                        ):
                            if seen_plv and depth == 0:
                                return True
                            var sv_pv = dm.arenas.types.param_slice_view(sv_ps)
                            var found_list = False
                            for svi in range(len(sv_pv)):
                                var spe2 = unwrap_upcast_downcast_pe(
                                    dm, sv_pv[svi]
                                )
                                if not spe2.is_valid() or Int(spe2.raw) >= len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    continue
                                match dm.arenas.param_exprs.nodes[
                                    Int(spe2.raw)
                                ]:
                                    case (
                                        .value(.param_list_val(_, _))
                                        | .param_list_concat(_, _)
                                    ):
                                        found_list = True
                                        if not extract_tuple_elem_types_from_pe(
                                            dm,
                                            spe2,
                                            out,
                                            seen_plv,
                                            depth + 1,
                                        ):
                                            return False
                                    case _:
                                        pass
                            return found_list
                return False
            else:
                return False
        case .param_list_concat(cspan, _):
            seen_plv = True
            var cvs = dm.arenas.param_exprs._snapshot_args(cspan)
            for ci in range(len(cvs)):
                if not extract_tuple_elem_types_from_pe(
                    dm, cvs[ci], out, seen_plv, depth + 1
                ):
                    return False
            return True
        case .param_decl_ref(pdr_d, pdr_t):
            if dm.arenas.decls.is_valid_id(pdr_d):
                var is_var_pdr = dm.variadic_param_decls.get(pdr_d, False)
                var pdr_tc = pre_align_param(pdr_t, dm.arenas.types)
                if (
                    not is_var_pdr
                    and pdr_tc.is_valid()
                    and Int(pdr_tc.raw) < Int(dm.arenas.types.count())
                ):
                    match dm.arenas.types.get(pdr_tc).kind:
                        case .param_list_type(_):
                            is_var_pdr = True
                        case .struct_type(pdr_sd, _):
                            var pdr_sdu = unwrap_import_decl_fast(dm, pdr_sd)
                            if dm.arenas.std_symbols.is_kind(
                                pdr_sdu, StdSymbolKind.type_list
                            ):
                                is_var_pdr = True
                        case _:
                            pass
                if not is_var_pdr:
                    var found_pdt = dm.arenas.types.find_interned(
                        TypeKind.param_decl_type(pdr_d)
                    )
                    if found_pdt.is_valid():
                        out.append(found_pdt)
                        return True
                    if (
                        pdr_tc.is_valid()
                        and Int(pdr_tc.raw) < Int(dm.arenas.types.count())
                        and dm.arenas.types.get(pdr_tc).kind
                        != TypeKind.type_type()
                    ):
                        out.append(pdr_tc)
                        return True
            return False
        case .param_index_ref(pir_d, pir_i, pir_t):
            var is_var_pir = False
            var pir_tc = pre_align_param(pir_t, dm.arenas.types)
            if pir_tc.is_valid() and Int(pir_tc.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(pir_tc).kind:
                    case .param_list_type(_):
                        is_var_pir = True
                    case .struct_type(pir_sd, _):
                        var pir_sdu = unwrap_import_decl_fast(dm, pir_sd)
                        if dm.arenas.std_symbols.is_kind(
                            pir_sdu, StdSymbolKind.type_list
                        ):
                            is_var_pir = True
                    case _:
                        pass
            if not is_var_pir:
                var found_pit = dm.arenas.types.find_interned(
                    TypeKind.param_index_type(pir_d, pir_i)
                )
                if found_pit.is_valid():
                    out.append(found_pit)
                    return True
                if (
                    pir_tc.is_valid()
                    and Int(pir_tc.raw) < Int(dm.arenas.types.count())
                    and dm.arenas.types.get(pir_tc).kind != TypeKind.type_type()
                ):
                    out.append(pir_tc)
                    return True
            return False
        case _:
            if depth > 0:
                out.append(TypeId.INVALID)
                return True
            return False


def is_tuple_struct_type(
    dm: DeclMaterializer, tid: TypeId
) -> Optional[List[TypeId]]:
    """Extracts element `TypeId`s if `tid` is `tuple_type` or `Tuple[T0, ...]`.
    Returns `None` if not a tuple or if `Tuple[*Ts]` is parametric/variadic."""
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(ct).kind:
        case .tuple_type(tspan):
            var tv = dm.arenas.types.type_slice_view(tspan)
            var out = List[TypeId](capacity=len(tv))
            for i in range(len(tv)):
                out.append(tv[i])
            return out^
        case .struct_type(sd_raw, pspan):
            var sd = sd_raw
            var uw_steps = 0
            while (
                uw_steps < 8
                and dm.arenas.decls.is_valid_id(sd)
                and dm.arenas.decls.get_entry(sd).kind == DeclKind.import_decl
            ):
                if case .some(nxt) = dm.import_resolved_target.get(sd):
                    sd = nxt
                    uw_steps += 1
                else:
                    break
            if dm.arenas.std_symbols.is_kind(sd, StdSymbolKind.tuple):
                var pv = dm.arenas.types.param_slice_view(pspan)
                if len(pv) == 0:
                    return List[TypeId]()
                var out = List[TypeId](capacity=len(pv))
                var seen_plv = False
                for i in range(len(pv)):
                    var pe = unwrap_upcast_downcast_pe(dm, pv[i])
                    if pe.is_valid() and Int(pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(pe.raw)]
                        ):
                            if len(pv) == 2 and i == 0:
                                continue
                            return None
                    if not extract_tuple_elem_types_from_pe(
                        dm, pv[i], out, seen_plv
                    ):
                        return None
                return out^
        case _:
            pass
    return None


def _pe_is_parametric_tuple_pack(
    dm: DeclMaterializer,
    pe: ParamExprId,
    depth: Int = 0,
    in_list_elem: Bool = False,
) -> Bool:
    if depth > 6:
        return False
    var pe_u = unwrap_upcast_downcast_pe(dm, pe)
    if not pe_u.is_valid() or Int(pe_u.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(pe_u.raw)]:
        case .unpacked(unp_in):
            return _pe_is_parametric_tuple_pack(dm, unp_in, depth + 1, False)
        case .param_decl_ref(pd_p, pt_p):
            if unwrap_import_decl_fast(dm, pd_p) in dm.variadic_param_decls:
                return True
            var ptc = pre_align_param(pt_p, dm.arenas.types)
            if ptc.is_valid() and Int(ptc.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(ptc).kind:
                    case .param_list_type(_):
                        return True
                    case .struct_type(pt_sd_r, _):
                        var pt_sdu = unwrap_import_decl_fast(dm, pt_sd_r)
                        if dm.arenas.std_symbols.is_kind(
                            pt_sdu, StdSymbolKind.type_list
                        ):
                            return True
                    case _:
                        pass
            return False
        case .param_index_ref(_, _, pt_i):
            var ptic = pre_align_param(pt_i, dm.arenas.types)
            if ptic.is_valid() and Int(ptic.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(ptic).kind:
                    case .param_list_type(_):
                        return True
                    case .struct_type(pti_sd_r, _):
                        var pti_sdu = unwrap_import_decl_fast(dm, pti_sd_r)
                        if dm.arenas.std_symbols.is_kind(
                            pti_sdu, StdSymbolKind.type_list
                        ):
                            return True
                    case _:
                        pass
            return False
        case (
            .param_op(_, _, _)
            | .apply(_, _, _)
            | .param_list_tabulate(_, _, _)
            | .param_list_reduce(_, _, _, _)
        ):
            return True
        case .value(.param_list_val(_, lspan)):
            var lvs = dm.arenas.param_exprs._snapshot_args(lspan)
            for li in range(len(lvs)):
                if _pe_is_parametric_tuple_pack(dm, lvs[li], depth + 1, True):
                    return True
            return False
        case .param_list_concat(cspan, _):
            var cvs = dm.arenas.param_exprs._snapshot_args(cspan)
            for ci in range(len(cvs)):
                var cv_u = unwrap_upcast_downcast_pe(dm, cvs[ci])
                if not cv_u.is_valid() or Int(cv_u.raw) >= len(
                    dm.arenas.param_exprs.nodes
                ):
                    return True
                if _pe_is_parametric_tuple_pack(dm, cv_u, depth + 1):
                    return True
                match dm.arenas.param_exprs.nodes[Int(cv_u.raw)]:
                    case (
                        .value(.param_list_val(_, _))
                        | .value(.type_val(_))
                        | .value(.singleton_val(_))
                        | .type_param(_, _)
                        | .unpacked(_)
                    ):
                        pass
                    case _:
                        return True
            return False
        case .value(.symbolic_param_expr(inner_s)):
            return _pe_is_parametric_tuple_pack(dm, inner_s, depth + 1)
        case .value(.struct_val(sv_tid, _)):
            var svc = pre_align_param(sv_tid, dm.arenas.types)
            if svc.is_valid() and Int(svc.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(sv_sd_r, sv_ps) = dm.arenas.types.get(
                    svc
                ).kind:
                    var sv_sd = unwrap_import_decl_fast(dm, sv_sd_r)
                    if dm.arenas.std_symbols.is_kind(
                        sv_sd, StdSymbolKind.type_list
                    ):
                        var sv_pv = dm.arenas.types.param_slice_view(sv_ps)
                        var has_concrete_pl = False
                        for svi in range(len(sv_pv)):
                            if _pe_is_parametric_tuple_pack(
                                dm, sv_pv[svi], depth + 1
                            ):
                                return True
                            var su = unwrap_upcast_downcast_pe(dm, sv_pv[svi])
                            if su.is_valid() and Int(su.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[Int(su.raw)]:
                                    case (
                                        .value(.param_list_val(_, _))
                                        | .param_list_concat(_, _)
                                    ):
                                        has_concrete_pl = True
                                    case _:
                                        pass
                        if not has_concrete_pl:
                            return True
            return False
        case _:
            return False


def is_parametric_tuple_type(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .struct_type(sd_r, pspan) = dm.arenas.types.get(ct).kind:
        var sd = unwrap_import_decl_fast(dm, sd_r)
        if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
            sd, dm.arenas.decls, dm.arenas.interner, StdSymbolKind.tuple
        ):
            var pv = dm.arenas.types.param_slice_view(pspan)
            for i in range(len(pv)):
                if _pe_is_parametric_tuple_pack(dm, pv[i]):
                    return True
            if len(pv) == 1:
                var pe0_u = unwrap_upcast_downcast_pe(dm, pv[0])
                if pe0_u.is_valid() and Int(pe0_u.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.ellipsis_val()) = (
                        dm.arenas.param_exprs.nodes[Int(pe0_u.raw)]
                    ):
                        return True
    return False


def _find_slot_idx_from_pe(
    pe: ParamExprId,
    slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    dm: DeclMaterializer,
) -> Int:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return -1
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .param_index_ref(_, pi_k, _):
            if Int(pi_k) < len(slots):
                return Int(pi_k)
        case .param_decl_ref(pd_k, _):
            if case .some(si) = slot_by_decl.find(pd_k):
                return si
        case _:
            pass
    return -1


def _is_mojoc_mlir_origin_param(
    pe: ParamExprId, slots: List[ParamInfSlot], dm: DeclMaterializer
) -> Bool:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .param_index_ref(_, pi_idx, _):
            if Int(pi_idx) < len(slots):
                return "._mlir_origin" in dm.arenas.interner.resolve_ref(
                    slots[Int(pi_idx)].spec.base.name_sym
                )
        case .param_decl_ref(pd_r, _):
            if dm.arenas.decls.is_valid_id(pd_r):
                return "._mlir_origin" in dm.arenas.interner.resolve_ref(
                    dm.arenas.decls.get_entry(pd_r).name_sym
                )
        case _:
            pass
    return False


def _tid_is_bool_or_addr_space_ph(
    tid: TypeId, kind: StdSymbolKind, dm: DeclMaterializer
) -> Bool:
    var tc = pre_align_param(tid, dm.arenas.types)
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(tc).kind:
        case .struct_type(sd_r, _):
            var sd = unwrap_import_decl_fast(dm, sd_r)
            return dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner, kind
            )
        case .mlir_int_type(1, _):
            return kind == StdSymbolKind.bool_type
        case _:
            return False


def _is_mojoc_mut_bool_param(
    pe: ParamExprId, slots: List[ParamInfSlot], dm: DeclMaterializer
) -> Bool:
    var u = unwrap_upcast_downcast_pe(dm, pe)
    if not u.is_valid() or Int(u.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(u.raw)]:
        case .value(.bool_val(_)):
            return True
        case .value(.struct_val(stid, _)):
            return _tid_is_bool_or_addr_space_ph(
                stid, StdSymbolKind.bool_type, dm
            )
        case .struct_extract_named(_, msym0, rt0):
            if msym0 == StringInterner.SYM_MUT:
                return True
            return _tid_is_bool_or_addr_space_ph(
                rt0, StdSymbolKind.bool_type, dm
            )
        case .param_index_ref(_, pi0, pt0):
            if _tid_is_bool_or_addr_space_ph(pt0, StdSymbolKind.bool_type, dm):
                return True
            if Int(pi0) < len(slots):
                if _tid_is_bool_or_addr_space_ph(
                    slots[Int(pi0)].spec.base.type_id,
                    StdSymbolKind.bool_type,
                    dm,
                ):
                    return True
                return "mut" in dm.arenas.interner.resolve_ref(
                    slots[Int(pi0)].spec.base.name_sym
                )
        case .param_decl_ref(pd0, pt0):
            if _tid_is_bool_or_addr_space_ph(pt0, StdSymbolKind.bool_type, dm):
                return True
            var pd0_u = unwrap_import_decl_fast(dm, pd0)
            if dm.arenas.decls.is_valid_id(pd0_u):
                if dm.arenas.decls.has_signature(
                    pd0_u
                ) and _tid_is_bool_or_addr_space_ph(
                    dm.arenas.decls.get_signature(pd0_u).type_id,
                    StdSymbolKind.bool_type,
                    dm,
                ):
                    return True
                var p0n = dm.arenas.interner.resolve_ref(
                    dm.arenas.decls.get_entry(pd0_u).name_sym
                )
                return p0n == "mut" or ".mut" in p0n or p0n.endswith("_mut")
        case .param_op(_, _, pt0) | .apply(_, _, pt0):
            return _tid_is_bool_or_addr_space_ph(
                pt0, StdSymbolKind.bool_type, dm
            )
        case _:
            pass
    return False


def _is_mojoc_addr_space_param(
    pe: ParamExprId, slots: List[ParamInfSlot], dm: DeclMaterializer
) -> Bool:
    var u = unwrap_upcast_downcast_pe(dm, pe)
    if not u.is_valid() or Int(u.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(u.raw)]:
        case .value(.struct_val(stid, _)):
            return _tid_is_bool_or_addr_space_ph(
                stid, StdSymbolKind.address_space, dm
            )
        case .struct_extract_named(_, _, rt0):
            return _tid_is_bool_or_addr_space_ph(
                rt0, StdSymbolKind.address_space, dm
            )
        case .param_index_ref(_, pi0, pt0):
            if _tid_is_bool_or_addr_space_ph(
                pt0, StdSymbolKind.address_space, dm
            ):
                return True
            if Int(pi0) < len(slots):
                if _tid_is_bool_or_addr_space_ph(
                    slots[Int(pi0)].spec.base.type_id,
                    StdSymbolKind.address_space,
                    dm,
                ):
                    return True
                return "address_space" in dm.arenas.interner.resolve_ref(
                    slots[Int(pi0)].spec.base.name_sym
                )
        case .param_decl_ref(pd0, pt0):
            if _tid_is_bool_or_addr_space_ph(
                pt0, StdSymbolKind.address_space, dm
            ):
                return True
            var pd0_u = unwrap_import_decl_fast(dm, pd0)
            if dm.arenas.decls.is_valid_id(pd0_u):
                if dm.arenas.decls.has_signature(
                    pd0_u
                ) and _tid_is_bool_or_addr_space_ph(
                    dm.arenas.decls.get_signature(pd0_u).type_id,
                    StdSymbolKind.address_space,
                    dm,
                ):
                    return True
                return "address_space" in dm.arenas.interner.resolve_ref(
                    dm.arenas.decls.get_entry(pd0_u).name_sym
                )
        case .param_op(_, _, pt0) | .apply(_, _, pt0):
            return _tid_is_bool_or_addr_space_ph(
                pt0, StdSymbolKind.address_space, dm
            )
        case _:
            pass
    return False


def _list_has_only_imm_origin(
    dm: DeclMaterializer, e_list: List[ParamExprId], check_bool: Bool
) -> Bool:
    var found_imm = False
    var found_mut = False
    for i in range(len(e_list)):
        if case .some(m) = extract_origin_mut_from_pe(dm, e_list[i]):
            if m:
                found_mut = True
            else:
                found_imm = True
        elif check_bool:
            if case .some(b) = extract_bool_from_pe(dm, e_list[i]):
                if b:
                    found_mut = True
                else:
                    found_imm = True
    return found_imm and not found_mut


def _unwrap_mlir_type_or_none(
    dm: DeclMaterializer, raw_c: TypeId
) -> Tuple[TypeId, Bool]:
    var is_none = False
    var unw = raw_c
    if raw_c.is_valid() and Int(raw_c.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(raw_c).kind:
            case .none_type() | .mlir_opaque_type(_) | .type_projection(
                _, _, _
            ):
                is_none = True
            case .struct_type(msd_r, mps):
                var msd = unwrap_import_decl_fast(dm, msd_r)
                if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                    msd,
                    dm.arenas.decls,
                    dm.arenas.interner,
                    StdSymbolKind.mlir_type_struct,
                ):
                    var mpv = dm.arenas.types.param_slice_view(mps)
                    if len(mpv) == 1:
                        var mt = extract_type_from_pe(dm, mpv[0])
                        if mt.is_valid():
                            unw = pre_align_param(mt, dm.arenas.types)
            case _:
                pass
    if (
        not is_none
        and unw.is_valid()
        and Int(unw.raw) < Int(dm.arenas.types.count())
    ):
        if case .none_type() = dm.arenas.types.get(unw).kind:
            is_none = True
    return (unw, is_none)


def _compare_scalar_pes(
    dm: DeclMaterializer,
    ae: ParamExprId,
    se: ParamExprId,
    skip_bool: Bool = False,
) -> Optional[Bool]:
    """Compares two concrete scalar `ParamExprId`s (`int`, `dtype`, `string`,
    `float`, `bool`). Returns `None` if either is not a matching scalar pair."""
    if case .some(ia) = extract_int_from_pe(dm, ae):
        if case .some(is_v) = extract_int_from_pe(dm, se):
            return ia == is_v
    if case .some(da) = extract_dtype_from_pe(dm, ae):
        if case .some(ds_v) = extract_dtype_from_pe(dm, se):
            return da == ds_v
    if (
        not ae.is_valid()
        or not se.is_valid()
        or Int(ae.raw) >= len(dm.arenas.param_exprs.nodes)
        or Int(se.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return None
    var an = dm.arenas.param_exprs.nodes[Int(ae.raw)]
    var sn = dm.arenas.param_exprs.nodes[Int(se.raw)]
    match an:
        case .value(.string_val(sa)):
            if case .value(.string_val(ss)) = sn:
                return sa == ss
        case .value(.float_val(fa, _)):
            if case .value(.float_val(fs, _)) = sn:
                return fa == fs
        case .value(.bool_val(ba)):
            if not skip_bool:
                if case .value(.bool_val(bs)) = sn:
                    return ba == bs
        case _:
            pass
    return None


def _pe_is_symbolic_pack_node(node: ParamExprNode) -> Bool:
    match node:
        case (
            .param_index_ref(_, _, _)
            | .param_decl_ref(_, _)
            | .unpacked(_)
            | .param_list_concat(_, _)
            | .param_list_tabulate(_, _, _)
            | .param_list_get(_, _, _)
            | .param_list_reduce(_, _, _, _)
        ):
            return True
        case _:
            return False


def _strip_mlir_infer_pes(
    pes: List[ParamExprId],
    sm_pv: List[FnParamSpec],
    dm: DeclMaterializer,
) -> List[ParamExprId]:
    var out = List[ParamExprId](capacity=len(pes))
    for i in range(len(pes)):
        if sm_pv[i].passing == PassingKind.infer_only and (
            "._mlir_" in dm.arenas.interner.resolve_ref(sm_pv[i].name_sym)
        ):
            continue
        out.append(pes[i])
    return out^


def _pe_list_has_unpack(dm: DeclMaterializer, els: List[ParamExprId]) -> Bool:
    for i in range(len(els)):
        var u = unwrap_upcast_downcast_pe(dm, els[i])
        if u.is_valid() and Int(u.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(u.raw)]:
                case .unpacked(_) | .value(.ellipsis_val()):
                    return True
                case _:
                    pass
    return False


def _scan_fn_type_param_index_state(
    tid: TypeId, dm: DeclMaterializer
) -> Tuple[Bool, Bool]:
    """Iterative O(|V|) DAG-memoized scan returning `(has_depth0, has_depth_ge1)`
    for De Bruijn parameter references across `TypeId`, `ParamExprId`, `OriginId`,
    and `TraitRefId`, respecting binder depth increments (`fn_type`, `generator_type`,
    `quote_node`, etc.)."""
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return (False, False)
    var visited = Set[UInt64]()
    var work: List[DagWorkItem] = [
        DagWorkItem(DAG_KIND_TYPE, UInt16(0), tid.raw, False)
    ]
    var has_ge1 = False

    while len(work) > 0:
        var item = work.pop()
        if item.kind == DAG_KIND_TYPE:
            var t_in = TypeId(item.raw_id)
            if not t_in.is_valid() or Int(t_in.raw) >= Int(
                dm.arenas.types.count()
            ):
                continue
            var ct = pre_align_param(t_in, dm.arenas.types)
            if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
                continue
            var vkey = dag_visit_key(DAG_KIND_TYPE, item.depth, ct.raw, True)
            if vkey in visited:
                continue
            visited.add(vkey)
            var tkind = dm.arenas.types.get(ct).kind
            if case .param_index_type(d, _) = tkind:
                if d == item.depth:
                    return (True, has_ge1)
                if d > item.depth:
                    has_ge1 = True
                continue
            if case .fn_type(_, _, _, meta_idx) = tkind:
                if dm.arenas.types.has_fn_metadata(meta_idx):
                    var cap_sp = dm.arenas.types.fn_metadata(
                        meta_idx
                    ).capture_origins
                    var c_base = Int(cap_sp.start)
                    var c_end = c_base + Int(cap_sp.count)
                    if not cap_sp.is_empty() and c_end <= len(
                        dm.arenas.origins._origin_set_pool
                    ):
                        for ci in range(c_end - 1, c_base - 1, -1):
                            var co = dm.arenas.origins._origin_set_pool[
                                ci
                            ].origin
                            if co.is_valid():
                                work.append(
                                    DagWorkItem(
                                        DAG_KIND_ORIGIN,
                                        item.depth + 1,
                                        co.raw,
                                        False,
                                    )
                                )
            dag_push_type_children(
                ct, item.depth, dm.arenas.types, dm.arenas.constraints, work
            )
        elif item.kind == DAG_KIND_PE:
            var pid = ParamExprId(item.raw_id)
            if not pid.is_valid() or Int(pid.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            var vkey = dag_visit_key(DAG_KIND_PE, item.depth, pid.raw, True)
            if vkey in visited:
                continue
            visited.add(vkey)
            if case .param_index_ref(d, _, _) = dm.arenas.param_exprs.nodes[
                Int(pid.raw)
            ]:
                if d == item.depth:
                    return (True, has_ge1)
                if d > item.depth:
                    has_ge1 = True
            dag_push_pe_children(
                pid,
                item.depth,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                work,
            )
        elif item.kind == DAG_KIND_ORIGIN:
            var oid = OriginId(item.raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(
                dm.arenas.origins.count()
            ):
                continue
            var vkey = dag_visit_key(DAG_KIND_ORIGIN, item.depth, oid.raw, True)
            if vkey in visited:
                continue
            visited.add(vkey)
            if case .param_index_ref(d, _, _) = dm.arenas.origins.get(oid):
                if d == item.depth:
                    return (True, has_ge1)
                if d > item.depth:
                    has_ge1 = True
            dag_push_origin_children(oid, item.depth, dm.arenas.origins, work)
        elif item.kind == DAG_KIND_TRAIT_REF:
            var tref = TraitRefId(item.raw_id)
            if not tref.is_valid() or Int(tref.raw) >= Int(
                dm.arenas.traits.count()
            ):
                continue
            var vkey = dag_visit_key(
                DAG_KIND_TRAIT_REF, item.depth, tref.raw, True
            )
            if vkey in visited:
                continue
            visited.add(vkey)
            dag_push_trait_ref_children(
                tref, item.depth, dm.arenas.types, dm.arenas.traits, work
            )

    return (False, has_ge1)


def classify_unsafe_ref_origin_conv(
    origins: OriginArena, from_oid: OriginId, to_oid: OriginId
) -> UInt8:
    """Returns 1 for AnyOrigin->ConcreteOrigin, 2 for ComptimeOrigin->ImmStaticOrigin, else 0.
    """
    var n_o = Int(origins.count())
    if (
        not from_oid.is_valid()
        or not to_oid.is_valid()
        or Int(from_oid.raw) >= n_o
        or Int(to_oid.raw) >= n_o
    ):
        return 0
    var fm = origins.mutability_of(from_oid)
    var tm = origins.mutability_of(to_oid)
    if not mutability_subtypes_to(fm, tm, _make_and_origin_noop):
        return 0
    var sf = origins.strip_mut_cast(from_oid)
    var st = origins.strip_mut_cast(to_oid)
    if (
        not sf.is_valid()
        or not st.is_valid()
        or Int(sf.raw) >= n_o
        or Int(st.raw) >= n_o
    ):
        return 0
    var fn_node = origins.get(sf)
    var tn_node = origins.get(st)
    if case .any_origin(_) = fn_node:
        match tn_node:
            case .any_origin(_) | .untracked_origin(_):
                return 0
            case _:
                return 1
    if case .comptime_origin(_) = fn_node:
        if tm != OriginMutability.imm():
            return 0
        if (
            to_oid == origins.imm_static_origin()
            or st == origins.imm_static_origin()
        ):
            return 2
        if case .static_origin(_) = tn_node:
            return 2
        if case .origin_field(fb, fsym, _, _) = tn_node:
            if (
                fsym == origins.constants_field_sym()
                and fb.is_valid()
                and Int(fb.raw) < n_o
            ):
                if case .static_origin(_) = origins.get(
                    origins.strip_mut_cast(fb)
                ):
                    return 2
    return 0


def _is_pos_passing_m5(pk: PassingKind) -> Bool:
    return pk == PassingKind.pos_only or pk == PassingKind.pos_or_kw


def _unwrap_variadic_elem_type(dm: DeclMaterializer, tid: TypeId) -> TypeId:
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid
    if case .struct_type(sd_raw, pspan) = dm.arenas.types.get(ct).kind:
        var sd = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, sd_raw
        )
        var sk = dm.arenas.std_symbols.kind_of_decl(sd)
        if (
            sk == StdSymbolKind.variadic_list
            or sk == StdSymbolKind.variadic_list_mem
            or sk == StdSymbolKind.variadic_pack
        ):
            var pv = dm.arenas.types.param_slice_view(pspan)
            for pi in range(len(pv)):
                var et = extract_type_from_pe(dm, pv[pi])
                if et.is_valid():
                    var ect = pre_align_param(et, dm.arenas.types)
                    if ect.is_valid() and Int(ect.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(ect).kind:
                            case .origin_type(_) | .type_type():
                                continue
                            case _:
                                return ect
    return tid


def unshift_fn_type_inner_type(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    """Shifts De Bruijn depth down by 1 for a type inside an unparameterized
    `TypeKind.fn_type(EMPTY, ...)` binder (`d >= 1 -> d - 1`), while preserving
    any hand-constructed `d == 0` type or depth-free DAG unchanged in O(|V|)."""
    if not tid.is_valid():
        return tid
    var scan = _scan_fn_type_param_index_state(tid, dm)
    if scan[0] or not scan[1]:
        return tid
    var empty_bindings = List[ParamExprId]()
    var repl = IndexParameterReplacer.full(ImmSpan(empty_bindings))
    return repl.replace_type(
        tid,
        dm.arenas.param_exprs,
        dm.arenas.types,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        diag,
        use_site,
    )


def _fn_meta_compat_for_struct_compat(
    a_tid: TypeId,
    e_tid: TypeId,
    a_midx: UInt32,
    e_midx: UInt32,
    invariant: Bool,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Tuple[Bool, TypeId, TypeId]:
    """Checks `fn_type` metadata (`is_thin`, `is_c_abi`, `is_async`, `raises` +
    `MOCO-4470` `raises Never`). Enforces exact equality when `invariant=True`.
    Returns `(ok, unresolved_a_err, unresolved_e_err)`."""
    var a_meta = _fn_metadata_or_default(dm.arenas.types, a_midx)
    var e_meta = _fn_metadata_or_default(dm.arenas.types, e_midx)
    if invariant:
        if (
            a_meta.is_thin != e_meta.is_thin
            or a_meta.is_c_abi != e_meta.is_c_abi
        ):
            return (False, TypeId.INVALID, TypeId.INVALID)
    else:
        if e_meta.is_thin and not a_meta.is_thin:
            return (False, TypeId.INVALID, TypeId.INVALID)
        if e_meta.is_c_abi and not a_meta.is_c_abi:
            return (False, TypeId.INVALID, TypeId.INVALID)
    var a_async_sc = (
        a_meta.is_async
        or solver.m4.async_side_table.is_type_async(
            pre_align_param(a_tid, dm.arenas.types)
        )
    )
    var e_async_sc = (
        e_meta.is_async
        or solver.m4.async_side_table.is_type_async(
            pre_align_param(e_tid, dm.arenas.types)
        )
    )
    if not a_meta.effects_unresolved and a_async_sc != e_async_sc:
        return (False, TypeId.INVALID, TypeId.INVALID)
    var a_raises = is_effectively_raising(a_meta, solver, dm)
    var e_raises = is_effectively_raising(e_meta, solver, dm)
    if not a_meta.effects_unresolved:
        if invariant:
            if a_raises != e_raises:
                return (False, TypeId.INVALID, TypeId.INVALID)
        elif a_raises and not e_raises:
            return (False, TypeId.INVALID, TypeId.INVALID)
    if a_raises and e_raises:
        if a_meta.error_type.is_valid():
            var a_err_sc = normalize_default_error_type(
                a_meta.error_type, dm, diag
            )
            var e_err_sc = normalize_default_error_type(
                e_meta.error_type, dm, diag
            )
            if not solver.unify(dm, a_err_sc, e_err_sc):
                return (True, a_err_sc, e_err_sc)
    return (True, TypeId.INVALID, TypeId.INVALID)


def _expand_variadic_fn_args_pair(
    dm: DeclMaterializer,
    mut a_eff: List[TypeId],
    mut a_convs: List[ArgConvention],
    mut a_pass: List[PassingKind],
    mut a_names: List[UInt32],
    mut e_eff: List[TypeId],
    mut e_convs: List[ArgConvention],
    mut e_pass: List[PassingKind],
    mut e_names: List[UInt32],
):
    if len(e_eff) > 0 and e_pass[len(e_eff) - 1] == PassingKind.variadic_vals:
        var nv = len(e_eff) - 1
        var all_pos = len(a_eff) >= nv
        if all_pos:
            for j in range(nv, len(a_eff)):
                if not _is_pos_passing_m5(a_pass[j]):
                    all_pos = False
                    break
        if all_pos and (
            len(a_eff) != len(e_eff)
            or (len(a_eff) == len(e_eff) and _is_pos_passing_m5(a_pass[nv]))
        ):
            var ve_t = _unwrap_variadic_elem_type(dm, e_eff[nv])
            var ve_c = e_convs[nv]
            var new_e = List[TypeId](capacity=len(a_eff))
            var new_ec = List[ArgConvention](capacity=len(a_eff))
            var new_ep = List[PassingKind](capacity=len(a_eff))
            var new_en = List[UInt32](capacity=len(a_eff))
            for j in range(nv):
                new_e.append(e_eff[j])
                new_ec.append(e_convs[j])
                new_ep.append(e_pass[j])
                new_en.append(e_names[j])
            for _ in range(nv, len(a_eff)):
                new_e.append(ve_t)
                new_ec.append(ve_c)
                new_ep.append(PassingKind.pos_or_kw)
                new_en.append(UInt32(0))
            e_eff = new_e^
            e_convs = new_ec^
            e_pass = new_ep^
            e_names = new_en^
    elif len(a_eff) > 0 and a_pass[len(a_eff) - 1] == PassingKind.variadic_vals:
        var nv = len(a_eff) - 1
        var all_pos = len(e_eff) >= nv
        if all_pos:
            for j in range(nv, len(e_eff)):
                if not _is_pos_passing_m5(e_pass[j]):
                    all_pos = False
                    break
        if all_pos and (
            len(a_eff) != len(e_eff)
            or (len(a_eff) == len(e_eff) and _is_pos_passing_m5(e_pass[nv]))
        ):
            var va_t = _unwrap_variadic_elem_type(dm, a_eff[nv])
            var va_c = a_convs[nv]
            var new_a = List[TypeId](capacity=len(e_eff))
            var new_ac = List[ArgConvention](capacity=len(e_eff))
            var new_ap = List[PassingKind](capacity=len(e_eff))
            var new_an = List[UInt32](capacity=len(e_eff))
            for j in range(nv):
                new_a.append(a_eff[j])
                new_ac.append(a_convs[j])
                new_ap.append(a_pass[j])
                new_an.append(a_names[j])
            for _ in range(nv, len(e_eff)):
                new_a.append(va_t)
                new_ac.append(va_c)
                new_ap.append(PassingKind.pos_or_kw)
                new_an.append(UInt32(0))
            a_eff = new_a^
            a_convs = new_ac^
            a_pass = new_ap^
            a_names = new_an^


def _fn_convs_compatible_for_struct_compat(
    dm: DeclMaterializer,
    a_eff: List[TypeId],
    e_eff: List[TypeId],
    a_convs: List[ArgConvention],
    e_convs: List[ArgConvention],
    allow_conv_widen: Bool,
) -> Bool:
    for i in range(len(a_convs)):
        var ac = a_convs[i]
        var ec = e_convs[i]
        if ac == ArgConvention.unresolved:
            continue
        if ac != ec:
            var conv_ok = allow_conv_widen and (
                (
                    ac == ArgConvention.imm
                    and (
                        ec == ArgConvention.mut or ec == ArgConvention.owned_var
                    )
                )
                or (
                    ac == ArgConvention.deinit_arg
                    and ec == ArgConvention.owned_var
                )
                or (
                    ac == ArgConvention.owned_var
                    and ec == ArgConvention.deinit_arg
                )
            )
            if ac == ArgConvention.ref_arg and (
                ec == ArgConvention.imm or ec == ArgConvention.mut
            ):
                var at_r = pre_align_param(a_eff[i], dm.arenas.types)
                if at_r.is_valid() and Int(at_r.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(_, ro_a, _) = dm.arenas.types.get(
                        at_r
                    ).kind:
                        if ro_a.is_valid() and Int(ro_a.raw) < Int(
                            dm.arenas.origins.count()
                        ):
                            var am = dm.arenas.origins.mutability_of(ro_a)
                            if (
                                ec == ArgConvention.mut
                                and am == OriginMutability.mut()
                            ) or (
                                ec == ArgConvention.imm
                                and am == OriginMutability.imm()
                            ):
                                conv_ok = True
            elif ec == ArgConvention.ref_arg and (
                ac == ArgConvention.imm or ac == ArgConvention.mut
            ):
                var et_r = pre_align_param(e_eff[i], dm.arenas.types)
                if et_r.is_valid() and Int(et_r.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(_, ro_e, _) = dm.arenas.types.get(
                        et_r
                    ).kind:
                        if ro_e.is_valid() and Int(ro_e.raw) < Int(
                            dm.arenas.origins.count()
                        ):
                            var em = dm.arenas.origins.mutability_of(ro_e)
                            if (
                                ac == ArgConvention.mut
                                and em == OriginMutability.mut()
                            ) or (
                                ac == ArgConvention.imm
                                and (
                                    em == OriginMutability.imm()
                                    or allow_conv_widen
                                )
                            ):
                                conv_ok = True
            if not conv_ok:
                return False
        elif ac == ArgConvention.ref_arg and ec == ArgConvention.ref_arg:
            var at_r2 = pre_align_param(a_eff[i], dm.arenas.types)
            var et_r2 = pre_align_param(e_eff[i], dm.arenas.types)
            if (
                at_r2.is_valid()
                and Int(at_r2.raw) < Int(dm.arenas.types.count())
                and et_r2.is_valid()
                and Int(et_r2.raw) < Int(dm.arenas.types.count())
            ):
                if case .ref_type(_, ro_a2, _) = dm.arenas.types.get(
                    at_r2
                ).kind:
                    if case .ref_type(_, ro_e2, _) = dm.arenas.types.get(
                        et_r2
                    ).kind:
                        if (
                            ro_a2.is_valid()
                            and Int(ro_a2.raw) < Int(dm.arenas.origins.count())
                            and ro_e2.is_valid()
                            and Int(ro_e2.raw) < Int(dm.arenas.origins.count())
                        ):
                            var am2 = dm.arenas.origins.mutability_of(ro_a2)
                            var em2 = dm.arenas.origins.mutability_of(ro_e2)
                            if (
                                am2 == OriginMutability.mut()
                                and em2 != OriginMutability.mut()
                            ):
                                return False
    return True


def origin_contains_unbound_or_inferred_decl(
    origin_arena: OriginArena,
    expr_store: ParamExprStore,
    type_arena: TypeArena,
    start_oid: OriginId,
    slot_state: ParamSlotState,
) -> Bool:
    if not start_oid.is_valid() or Int(start_oid.raw) >= Int(
        origin_arena.count()
    ):
        return False
    var o_stack = List[OriginId]()
    var o_seen = Set[OriginId]()
    var include_decl = slot_state == ParamSlotState.bound_inferred
    o_stack.append(start_oid)
    while len(o_stack) > 0:
        var oid = o_stack.pop()
        if (
            not oid.is_valid()
            or Int(oid.raw) >= Int(origin_arena.count())
            or oid in o_seen
        ):
            continue
        o_seen.add(oid)
        if case .parametric(e) = origin_arena.mutability_of(oid):
            if graph_has_unbound_or_inferred_decl(
                type_arena, expr_store, origin_arena, False, e.raw, include_decl
            ):
                return True
        match origin_arena.get(oid):
            case .param_index_ref(_, _, _) | .implicit_origin_ref(_, _, _):
                return True
            case .param_decl_ref(_, _):
                if include_decl:
                    return True
            case .origin_mut_cast(_, inner):
                o_stack.append(inner)
            case .origin_subtree(base, _) | .origin_field(
                base, _, _, _
            ) | .interior_origin(base, _, _):
                o_stack.append(base)
            case .origin_element(base, idx_pe, _):
                o_stack.append(base)
                if idx_pe.is_valid() and graph_has_unbound_or_inferred_decl(
                    type_arena,
                    expr_store,
                    origin_arena,
                    False,
                    idx_pe.raw,
                    include_decl,
                ):
                    return True
            case .witness_origin(bt, _, _, _):
                if bt.is_valid() and graph_has_unbound_or_inferred_decl(
                    type_arena,
                    expr_store,
                    origin_arena,
                    True,
                    bt.raw,
                    include_decl,
                ):
                    return True
            case .origin_union(span, _):
                var members = origin_arena.snapshot_union_ids(span)
                for i in range(len(members)):
                    o_stack.append(members[i])
            case _:
                pass
    return False


def graph_has_unbound_or_inferred_decl(
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    start_is_type: Bool,
    start_raw: UInt32,
    include_decl: Bool,
) -> Bool:
    var stack = List[Tuple[Bool, UInt32]]()
    var seen_t = Set[TypeId]()
    var seen_e = Set[ParamExprId]()
    var seen_o = Set[OriginId]()
    var o_stack = List[OriginId]()
    stack.append((start_is_type, start_raw))
    var slot_state_for_orig = (
        ParamSlotState.bound_inferred if include_decl else ParamSlotState.bound_explicit
    )
    while len(stack) > 0 or len(o_stack) > 0:
        while len(o_stack) > 0:
            var oid = o_stack.pop()
            if (
                not oid.is_valid()
                or Int(oid.raw) >= Int(origin_arena.count())
                or oid in seen_o
            ):
                continue
            seen_o.add(oid)
            if case .parametric(e) = origin_arena.mutability_of(oid):
                if e.is_valid():
                    stack.append((False, e.raw))
            match origin_arena.get(oid):
                case .param_index_ref(_, _, _) | .implicit_origin_ref(_, _, _):
                    return True
                case .param_decl_ref(_, _):
                    if include_decl:
                        return True
                case .origin_mut_cast(_, inner):
                    o_stack.append(inner)
                case .origin_subtree(base, _) | .origin_field(
                    base, _, _, _
                ) | .interior_origin(base, _, _):
                    o_stack.append(base)
                case .origin_element(base, idx_pe, _):
                    o_stack.append(base)
                    if idx_pe.is_valid():
                        stack.append((False, idx_pe.raw))
                case .witness_origin(bt, _, _, _):
                    if bt.is_valid():
                        stack.append((True, bt.raw))
                case .origin_union(span, _):
                    var members = origin_arena.snapshot_union_ids(span)
                    for i in range(len(members)):
                        o_stack.append(members[i])
                case _:
                    pass
        if len(stack) == 0:
            break
        var item = stack.pop()
        if item[0]:
            var tid = pre_align_param(TypeId(item[1]), type_arena)
            if (
                not tid.is_valid()
                or Int(tid.raw) >= Int(type_arena.count())
                or tid in seen_t
            ):
                continue
            seen_t.add(tid)
            match type_arena.get(tid).kind:
                case .param_index_type(_, _):
                    return True
                case .param_decl_type(_):
                    if include_decl:
                        return True
                case .ref_type(elt, orig, _):
                    stack.append((True, elt.raw))
                    o_stack.append(orig)
                case .ref_pack(eid, orig, _):
                    stack.append((False, eid.raw))
                    o_stack.append(orig)
                case .origin_type(mutability):
                    if case .parametric(e) = mutability:
                        stack.append((False, e.raw))
                case .struct_type(_, pspan) | .fn_literal(_, pspan):
                    var pv = type_arena.param_slice_view(pspan)
                    for i in range(len(pv)):
                        stack.append((False, pv[i].raw))
                case .tuple_type(espan):
                    var tv = type_arena.type_slice_view(espan)
                    for i in range(len(tv)):
                        stack.append((True, tv[i].raw))
                case .fn_type(pspan, aspan, ret_tid, meta_idx):
                    stack.append((True, ret_tid.raw))
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        stack.append((True, pv[i].type_id.raw))
                        if pv[i].has_default:
                            stack.append((False, pv[i].default_expr.raw))
                    var av = type_arena.fn_param_slice_view(aspan)
                    for i in range(len(av)):
                        stack.append((True, av[i].type_id.raw))
                        if av[i].has_default:
                            stack.append((False, av[i].default_expr.raw))
                    if type_arena.has_fn_metadata(meta_idx):
                        var meta = type_arena.fn_metadata(meta_idx)
                        if meta.error_type.is_valid():
                            stack.append((True, meta.error_type.raw))
                        var caps = origin_arena.snapshot_origin_set(
                            meta.capture_origins
                        )
                        for i in range(len(caps)):
                            if case .parametric(e) = caps[i].mutability:
                                stack.append((False, e.raw))
                            o_stack.append(caps[i].origin)
                        var aav = type_arena.param_slice_view(
                            meta.arg_attrs_span
                        )
                        for i in range(len(aav)):
                            stack.append((False, aav[i].raw))
                case .generator_type(pspan, body_tid, _):
                    stack.append((True, body_tid.raw))
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        stack.append((True, pv[i].type_id.raw))
                        if pv[i].has_default:
                            stack.append((False, pv[i].default_expr.raw))
                case .type_signature(pspan):
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        stack.append((True, pv[i].type_id.raw))
                        if pv[i].has_default:
                            stack.append((False, pv[i].default_expr.raw))
                case .some_trait(inner_t) | .meta_type(inner_t) | .pointer_type(
                    inner_t, _, _
                ) | .param_list_type(inner_t):
                    stack.append((True, inner_t.raw))
                case .type_projection(base_t, _, mem_args):
                    stack.append((True, base_t.raw))
                    stack.append((False, mem_args.raw))
                case .pop_array_type(sz_e, elt_t):
                    stack.append((False, sz_e.raw))
                    stack.append((True, elt_t.raw))
                case .simd_type(w_e, dt_e):
                    stack.append((False, w_e.raw))
                    stack.append((False, dt_e.raw))
                case .kgen_struct_type(e0, e1, e2, _):
                    stack.append((False, e0.raw))
                    stack.append((False, e1.raw))
                    stack.append((False, e2.raw))
                case .variant_type(e0) | .untagged_union_type(
                    e0
                ) | .pop_union_type(e0):
                    stack.append((False, e0.raw))
                case .func_gen_type_builder(p0, p1, p2, p3, p4, p5):
                    stack.append((False, p0.raw))
                    stack.append((False, p1.raw))
                    stack.append((False, p2.raw))
                    stack.append((False, p3.raw))
                    stack.append((False, p4.raw))
                    stack.append((False, p5.raw))
                case _:
                    pass
        else:
            var eid = ParamExprId(item[1])
            if (
                not eid.is_valid()
                or Int(eid.raw) >= len(expr_store.nodes)
                or eid in seen_e
            ):
                continue
            seen_e.add(eid)
            match expr_store.nodes[Int(eid.raw)]:
                case .quote_node(_) | .param_index_ref(_, _, _):
                    return True
                case .param_decl_ref(_, _):
                    if include_decl:
                        return True
                case .origin_eq(la, ra):
                    if origin_contains_unbound_or_inferred_decl(
                        origin_arena,
                        expr_store,
                        type_arena,
                        la,
                        slot_state_for_orig,
                    ) or origin_contains_unbound_or_inferred_decl(
                        origin_arena,
                        expr_store,
                        type_arena,
                        ra,
                        slot_state_for_orig,
                    ):
                        return True
                case .origin_set_union(se) | .type_conforms_to_trait(
                    se, _
                ) | .upcast(se, _) | .downcast(se, _):
                    stack.append((False, se.raw))
                case .value(pv):
                    match pv:
                        case .symbolic_param_expr(inner_e):
                            stack.append((False, inner_e.raw))
                        case .type_val(tid):
                            stack.append((True, tid.raw))
                        case .origin_val(oid):
                            o_stack.append(oid)
                        case .origin_set_val(set_span):
                            var elems = origin_arena.snapshot_origin_set(
                                set_span
                            )
                            for i in range(len(elems)):
                                if case .parametric(e) = elems[i].mutability:
                                    stack.append((False, e.raw))
                                o_stack.append(elems[i].origin)
                        case .ref_pack_val(elems_span, orig):
                            o_stack.append(orig)
                            var args = expr_store._snapshot_args(elems_span)
                            for i in range(len(args)):
                                stack.append((False, args[i].raw))
                        case .param_list_val(etid, espan) | .struct_val(
                            etid, espan
                        ) | .enum_val(etid, _, espan) | .simd_val(espan, etid):
                            stack.append((True, etid.raw))
                            var args = expr_store._snapshot_args(espan)
                            for i in range(len(args)):
                                stack.append((False, args[i].raw))
                        case _:
                            pass
                case .param_op(_, args_span, res_tid):
                    stack.append((True, res_tid.raw))
                    var args = expr_store._snapshot_args(args_span)
                    for i in range(len(args)):
                        stack.append((False, args[i].raw))
                case .param_identical(args_span):
                    var args = expr_store._snapshot_args(args_span)
                    for i in range(len(args)):
                        stack.append((False, args[i].raw))
                case .type_param(t0, t1):
                    stack.append((True, t0.raw))
                    stack.append((True, t1.raw))
                case .apply(callee, args_span, tid):
                    stack.append((False, callee.raw))
                    stack.append((True, tid.raw))
                    var args = expr_store._snapshot_args(args_span)
                    for i in range(len(args)):
                        stack.append((False, args[i].raw))
                case _:
                    pass
    return False


def canonical_param_list_val_elem_tid(
    etid: TypeId,
    is_variadic_types: Bool,
    mut dm: DeclMaterializer,
) -> TypeId:
    """Returns a concrete element `TypeId` for `PValue.param_list_val` so
    `param_identical` can prove type inequality for packed variadic type lists.
    """
    if is_variadic_types or not etid.is_valid():
        return dm.arenas.types.type_type()
    var ct = pre_align_param(etid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return dm.arenas.types.type_type()
    match dm.arenas.types.get(ct).kind:
        case (
            .trait_type(_)
            | .trait_intersection(_)
            | .param_decl_type(_)
            | .param_index_type(_, _)
            | .mlir_deferred_type(_)
            | .some_trait(_)
            | .type_projection(_, _, _)
        ):
            return dm.arenas.types.type_type()
        case .struct_type(_, _):
            if graph_has_unbound_or_inferred_decl(
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                True,
                ct.raw,
                True,
            ):
                return dm.arenas.types.type_type()
            return etid
        case _:
            return etid


def unwrap_concrete_type_param(
    pe: ParamExprId, mut dm: DeclMaterializer
) -> ParamExprId:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return pe
    if case .type_param(tv, _) = dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        if tv.is_valid() and not graph_has_unbound_or_inferred_decl(
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            True,
            tv.raw,
            True,
        ):
            return dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.type_val(tv))
            )
    return pe


def _normalize_nested_variadic_type_pe(
    pe: ParamExprId,
    mut dm: DeclMaterializer,
    depth: Int,
) -> ParamExprId:
    var un = unwrap_concrete_type_param(pe, dm)
    if (
        depth >= 8
        or not un.is_valid()
        or Int(un.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return un
    if case .value(.type_val(st)) = dm.arenas.param_exprs.nodes[Int(un.raw)]:
        var stc = pre_align_param(st, dm.arenas.types)
        if stc.is_valid() and Int(stc.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(isd, ipsp) = dm.arenas.types.get(stc).kind:
                var isd_c = isd
                var ipsp_c = ipsp
                var npsp = normalize_variadic_struct_pspan_for_decl(
                    isd_c, ipsp_c, dm, depth + 1
                )
                if npsp != ipsp_c:
                    return dm.arenas.param_exprs.make_type(
                        dm.arenas.types.intern(
                            TypeKind.struct_type(isd_c, npsp)
                        )
                    )
    return un


def normalize_variadic_struct_pspan_for_decl(
    sd: DeclId,
    struct_pspan: SliceSpan,
    mut dm: DeclMaterializer,
    depth: Int = 0,
) -> SliceSpan:
    """Packs unpacked trailing variadic struct parameters (`Variant[String, Int]`)
    and fills companion `.values` / `.values` `infer_only` slots so
    `struct_pspan` matches `sd`'s canonical parameter slot layout."""
    if (
        depth > 8
        or struct_pspan.is_empty()
        or not dm.arenas.decls.is_valid_id(sd)
    ):
        return struct_pspan
    var vgv = struct_param_specs_snap(dm, sd)
    if len(vgv) == 0:
        return struct_pspan
    var v_idx = -1
    var n_pos_before = 0
    for vpi in range(len(vgv)):
        var vpk = vgv[vpi].passing
        if (
            vpk == PassingKind.variadic_types
            or vpk == PassingKind.variadic_vals
        ):
            if v_idx >= 0 or vpi != len(vgv) - 1:
                return struct_pspan
            v_idx = vpi
        elif vpk == PassingKind.infer_only:
            pass
        elif vpk == PassingKind.pos_or_kw or vpk == PassingKind.pos_only:
            n_pos_before += 1
        else:
            return struct_pspan
    if v_idx < 0:
        return struct_pspan
    var pv = dm.arenas.types.param_slice_view(struct_pspan)
    var np = List[ParamExprId](capacity=len(pv))
    for i in range(len(pv)):
        np.append(pv[i])
    if len(np) < n_pos_before:
        return struct_pspan
    var already_packed = False
    for npi in range(len(np)):
        var pv_chk = unwrap_upcast_downcast_pe(dm, np[npi])
        if not pv_chk.is_valid() or Int(pv_chk.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            continue
        match dm.arenas.param_exprs.nodes[Int(pv_chk.raw)]:
            case (
                .value(.param_list_val(_, _))
                | .value(.ellipsis_val())
                | .unpacked(_)
                | .param_list_concat(_, _)
                | .param_list_tabulate(_, _, _)
                | .param_list_get(_, _, _)
                | .param_list_reduce(_, _, _, _)
            ):
                already_packed = True
                break
            case .value(.type_val(v_tv)) | .type_param(v_tv, _):
                if len(np) == len(vgv) and npi == v_idx and v_tv.is_valid():
                    var v_tvc = pre_align_param(v_tv, dm.arenas.types)
                    if v_tvc.is_valid() and Int(v_tvc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .param_decl_type(v_pdt) = dm.arenas.types.get(
                            v_tvc
                        ).kind:
                            var v_pdt_u = unwrap_import_decl_fast(dm, v_pdt)
                            if v_pdt_u in dm.variadic_param_decls:
                                already_packed = True
                                break
            case .param_decl_ref(v_pd, v_ptid):
                if len(np) == len(vgv) and npi == v_idx:
                    if v_pd in dm.variadic_param_decls:
                        already_packed = True
                        break
                    if dm.arenas.decls.has_signature(sd):
                        var sd_pds = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_signature(sd).param_decls
                        )
                        if v_idx < len(sd_pds) and sd_pds[v_idx] == v_pd:
                            already_packed = True
                            break
                    if dm.arenas.decls.is_valid_id(v_pd):
                        var v_par = dm.arenas.decls.get_entry(v_pd).parent_decl
                        if dm.arenas.decls.is_valid_id(
                            v_par
                        ) and dm.arenas.decls.has_signature(v_par):
                            var vp_pds = dm.arenas.decls.decl_ids_view(
                                dm.arenas.decls.get_signature(v_par).param_decls
                            )
                            var vp_sp = dm.arenas.types.fn_param_slice_view(
                                dm.arenas.decls.get_param_specs(v_par)
                            )
                            for vki in range(min(len(vp_pds), len(vp_sp))):
                                if vp_pds[vki] == v_pd and (
                                    vp_sp[vki].passing
                                    == PassingKind.variadic_types
                                    or vp_sp[vki].passing
                                    == PassingKind.variadic_vals
                                ):
                                    already_packed = True
                                    break
                            if already_packed:
                                break
                    if v_ptid.is_valid() and Int(v_ptid.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        var vptc = pre_align_param(v_ptid, dm.arenas.types)
                        if vptc.is_valid() and Int(vptc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(vptc).kind:
                                case .param_list_type(_):
                                    already_packed = True
                                    break
                                case .struct_type(v_tl_sd_r, _):
                                    var v_tl_sd = unwrap_import_decl_fast(
                                        dm, v_tl_sd_r
                                    )
                                    var v_tl_k = (
                                        dm.arenas.std_symbols.kind_of_decl(
                                            v_tl_sd
                                        )
                                    )
                                    if (
                                        v_tl_k == StdSymbolKind.type_list
                                        or v_tl_k
                                        == StdSymbolKind.parameter_list
                                    ):
                                        already_packed = True
                                        break
                                case _:
                                    pass
            case .param_index_ref(v_dep, v_slot, v_ptid):
                if len(np) == len(vgv) and npi == v_idx:
                    if v_dep == 0 and Int(v_slot) == v_idx:
                        already_packed = True
                        break
                    if v_ptid.is_valid() and Int(v_ptid.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        var vptc = pre_align_param(v_ptid, dm.arenas.types)
                        if vptc.is_valid() and Int(vptc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(vptc).kind:
                                case .param_list_type(_):
                                    already_packed = True
                                    break
                                case .struct_type(v_tl_sd_r, _):
                                    var v_tl_sd = unwrap_import_decl_fast(
                                        dm, v_tl_sd_r
                                    )
                                    var v_tl_k = (
                                        dm.arenas.std_symbols.kind_of_decl(
                                            v_tl_sd
                                        )
                                    )
                                    if (
                                        v_tl_k == StdSymbolKind.type_list
                                        or v_tl_k
                                        == StdSymbolKind.parameter_list
                                    ):
                                        already_packed = True
                                        break
                                case _:
                                    pass
            case _:
                pass
    var is_vtypes = vgv[v_idx].passing == PassingKind.variadic_types
    var v_name = String(dm.arenas.interner.resolve_ref(vgv[v_idx].name_sym))
    var v_values_bt = String(v_name, ".values`")
    var v_values_pl = String(v_name, ".values")
    if not already_packed:
        var ell_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.value(PValue.ellipsis_val())
        )
        var v_tail = List[ParamExprId](capacity=max(0, len(np) - n_pos_before))
        for k in range(n_pos_before, len(np)):
            v_tail.append(_normalize_nested_variadic_type_pe(np[k], dm, depth))
        var v_pl_args = dm.arenas.param_exprs.push_args(ImmSpan(v_tail))
        var v_elem_tid = canonical_param_list_val_elem_tid(
            vgv[v_idx].type_id, is_vtypes, dm
        )
        var new_np = List[ParamExprId](capacity=len(vgv))
        var pos_cur = 0
        for vpi in range(len(vgv)):
            var vpk = vgv[vpi].passing
            if vpk == PassingKind.infer_only:
                var vp_nm = dm.arenas.interner.resolve_ref(vgv[vpi].name_sym)
                if v_name != "" and (
                    vp_nm == v_values_bt or vp_nm == v_values_pl
                ):
                    var val_tid = canonical_param_list_val_elem_tid(
                        vgv[vpi].type_id, is_vtypes, dm
                    )
                    new_np.append(
                        dm.arenas.param_exprs.intern(
                            ParamExprNode.value(
                                PValue.param_list_val(val_tid, v_pl_args)
                            )
                        )
                    )
                else:
                    new_np.append(ell_pe)
            elif vpi == v_idx:
                new_np.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.value(
                            PValue.param_list_val(v_elem_tid, v_pl_args)
                        )
                    )
                )
            else:
                new_np.append(np[pos_cur])
                pos_cur += 1
        return dm.arenas.types.intern_param_slice(ImmSpan(new_np))
    elif len(np) == len(vgv):
        var changed = False
        for i in range(len(np)):
            var cur_pe = np[i]
            if cur_pe.is_valid() and Int(cur_pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.param_list_val(et_p, sp_p)) = (
                    dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]
                ):
                    var et_p_c = et_p
                    var sp_p_c = sp_p
                    var et_c = canonical_param_list_val_elem_tid(
                        et_p_c, is_vtypes, dm
                    )
                    var ev_p = dm.arenas.param_exprs._snapshot_args(sp_p_c)
                    var ne_p = List[ParamExprId](capacity=len(ev_p))
                    var pl_ch = et_c != et_p_c
                    for ei in range(len(ev_p)):
                        var un = _normalize_nested_variadic_type_pe(
                            ev_p[ei], dm, depth
                        )
                        if un != ev_p[ei]:
                            pl_ch = True
                        ne_p.append(un)
                    if pl_ch:
                        np[i] = dm.arenas.param_exprs.intern(
                            ParamExprNode.value(
                                PValue.param_list_val(
                                    et_c,
                                    dm.arenas.param_exprs.push_args(
                                        ImmSpan(ne_p)
                                    ),
                                )
                            )
                        )
                        changed = True
        var v_pe = np[v_idx]
        if v_pe.is_valid() and Int(v_pe.raw) < len(dm.arenas.param_exprs.nodes):
            if case .value(.param_list_val(_, v_pl_args)) = (
                dm.arenas.param_exprs.nodes[Int(v_pe.raw)]
            ):
                var v_pl_args_c = v_pl_args
                for vpi in range(len(vgv)):
                    if vgv[vpi].passing != PassingKind.infer_only:
                        continue
                    var vp_nm = dm.arenas.interner.resolve_ref(
                        vgv[vpi].name_sym
                    )
                    if v_name != "" and (
                        vp_nm == v_values_bt or vp_nm == v_values_pl
                    ):
                        var cur_vp = np[vpi]
                        var needs_fill = not cur_vp.is_valid() or Int(
                            cur_vp.raw
                        ) >= len(dm.arenas.param_exprs.nodes)
                        if not needs_fill:
                            match dm.arenas.param_exprs.nodes[Int(cur_vp.raw)]:
                                case (
                                    .value(.ellipsis_val())
                                    | .value(.symbolic_param_expr(_))
                                    | .param_decl_ref(_, _)
                                    | .param_index_ref(_, _, _)
                                ):
                                    needs_fill = True
                                case _:
                                    pass
                        if needs_fill:
                            var val_tid_f = canonical_param_list_val_elem_tid(
                                vgv[vpi].type_id, is_vtypes, dm
                            )
                            np[vpi] = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.param_list_val(
                                        val_tid_f, v_pl_args_c
                                    )
                                )
                            )
                            changed = True
        if changed:
            return dm.arenas.types.intern_param_slice(ImmSpan(np))
    return struct_pspan


def _type_has_any_slot_ref(
    dm: DeclMaterializer,
    tid: TypeId,
    slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
) -> Bool:
    """Iterative O(|V|) DAG-memoized check for whether `tid` references any
    active `ParamInfSlot` (including inside `fn_type`, `pointer_type`,
    `meta_type`, `param_list_val`, `struct_val`, or origins)."""
    if len(slots) == 0 or not tid.is_valid():
        return False
    var visited = Set[UInt64]()
    var work: List[DagWorkItem] = [
        DagWorkItem(DAG_KIND_TYPE, UInt16(0), tid.raw, False)
    ]
    while len(work) > 0:
        var item = work.pop()
        if item.kind == DAG_KIND_TYPE:
            var t_in = TypeId(item.raw_id)
            if not t_in.is_valid() or Int(t_in.raw) >= Int(
                dm.arenas.types.count()
            ):
                continue
            var ct = pre_align_param(t_in, dm.arenas.types)
            if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
                continue
            var vk = dag_visit_key(DAG_KIND_TYPE, UInt16(0), ct.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.types.get(ct).kind:
                case .param_index_type(_, _):
                    return True
                case .param_decl_type(pd):
                    if pd in slot_by_decl:
                        return True
                case _:
                    dag_push_type_children(
                        ct,
                        UInt16(0),
                        dm.arenas.types,
                        dm.arenas.constraints,
                        work,
                    )
        elif item.kind == DAG_KIND_PE:
            var pid = ParamExprId(item.raw_id)
            if not pid.is_valid() or Int(pid.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            var vk = dag_visit_key(DAG_KIND_PE, UInt16(0), pid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
                case .param_index_ref(_, _, _):
                    return True
                case .param_decl_ref(pd, _):
                    if pd in slot_by_decl:
                        return True
                case _:
                    dag_push_pe_children(
                        pid,
                        UInt16(0),
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        work,
                    )
        elif item.kind == DAG_KIND_ORIGIN:
            var oid = OriginId(item.raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(
                dm.arenas.origins.count()
            ):
                continue
            var vk = dag_visit_key(DAG_KIND_ORIGIN, UInt16(0), oid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.origins.get(oid):
                case .param_index_ref(_, _, _) | .implicit_origin_ref(_, _, _):
                    return True
                case .param_decl_ref(pd, _):
                    if pd in slot_by_decl:
                        return True
                case _:
                    dag_push_origin_children(
                        oid, UInt16(0), dm.arenas.origins, work
                    )
        elif item.kind == DAG_KIND_TRAIT_REF:
            var tref = TraitRefId(item.raw_id)
            if not tref.is_valid() or Int(tref.raw) >= Int(
                dm.arenas.traits.count()
            ):
                continue
            var vk = dag_visit_key(
                DAG_KIND_TRAIT_REF, UInt16(0), tref.raw, True
            )
            if vk in visited:
                continue
            visited.add(vk)
            dag_push_trait_ref_children(
                tref, UInt16(0), dm.arenas.types, dm.arenas.traits, work
            )
    return False


def _type_has_unbound_slot_ref(
    dm: DeclMaterializer,
    tid: TypeId,
    slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
) -> Bool:
    """Iterative O(|V|) DAG-memoized check for whether `tid` references any
    currently-unbound `ParamInfSlot` in `slots` (ignoring caller params and
    already-bound callee slots)."""
    if len(slots) == 0 or not tid.is_valid():
        return False
    var visited = Set[UInt64]()
    var work: List[DagWorkItem] = [
        DagWorkItem(DAG_KIND_TYPE, UInt16(0), tid.raw, False)
    ]
    while len(work) > 0:
        var item = work.pop()
        if item.kind == DAG_KIND_TYPE:
            var t_in = TypeId(item.raw_id)
            if not t_in.is_valid() or Int(t_in.raw) >= Int(
                dm.arenas.types.count()
            ):
                continue
            var ct = pre_align_param(t_in, dm.arenas.types)
            if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
                continue
            var vk = dag_visit_key(DAG_KIND_TYPE, UInt16(0), ct.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.types.get(ct).kind:
                case .param_index_type(dep_i, idx_i):
                    if dep_i == 0 and Int(idx_i) < len(slots):
                        if slots[Int(idx_i)].state == ParamSlotState.unbound:
                            return True
                    else:
                        return True
                case .param_decl_type(pd):
                    if case .some(si_u) = slot_by_decl.find(pd):
                        if (
                            si_u >= 0
                            and si_u < len(slots)
                            and slots[si_u].state == ParamSlotState.unbound
                        ):
                            return True
                case _:
                    dag_push_type_children(
                        ct,
                        UInt16(0),
                        dm.arenas.types,
                        dm.arenas.constraints,
                        work,
                    )
        elif item.kind == DAG_KIND_PE:
            var pid = ParamExprId(item.raw_id)
            if not pid.is_valid() or Int(pid.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            var vk = dag_visit_key(DAG_KIND_PE, UInt16(0), pid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
                case .param_index_ref(dep_i, idx_i, _):
                    if dep_i == 0 and Int(idx_i) < len(slots):
                        if slots[Int(idx_i)].state == ParamSlotState.unbound:
                            return True
                    else:
                        return True
                case .param_decl_ref(pd, _):
                    if case .some(si_u) = slot_by_decl.find(pd):
                        if (
                            si_u >= 0
                            and si_u < len(slots)
                            and slots[si_u].state == ParamSlotState.unbound
                        ):
                            return True
                case _:
                    dag_push_pe_children(
                        pid,
                        UInt16(0),
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        work,
                    )
        elif item.kind == DAG_KIND_ORIGIN:
            var oid = OriginId(item.raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(
                dm.arenas.origins.count()
            ):
                continue
            var vk = dag_visit_key(DAG_KIND_ORIGIN, UInt16(0), oid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.origins.get(oid):
                case .param_index_ref(dep_i, idx_i, _) | .implicit_origin_ref(
                    dep_i, idx_i, _
                ):
                    if dep_i == 0 and Int(idx_i) < len(slots):
                        if slots[Int(idx_i)].state == ParamSlotState.unbound:
                            return True
                    else:
                        return True
                case .param_decl_ref(pd, _):
                    if case .some(si_u) = slot_by_decl.find(pd):
                        if (
                            si_u >= 0
                            and si_u < len(slots)
                            and slots[si_u].state == ParamSlotState.unbound
                        ):
                            return True
                case _:
                    dag_push_origin_children(
                        oid, UInt16(0), dm.arenas.origins, work
                    )
        elif item.kind == DAG_KIND_TRAIT_REF:
            var tref = TraitRefId(item.raw_id)
            if not tref.is_valid() or Int(tref.raw) >= Int(
                dm.arenas.traits.count()
            ):
                continue
            var vk = dag_visit_key(
                DAG_KIND_TRAIT_REF, UInt16(0), tref.raw, True
            )
            if vk in visited:
                continue
            visited.add(vk)
            dag_push_trait_ref_children(
                tref, UInt16(0), dm.arenas.types, dm.arenas.traits, work
            )
    return False


def _unwrap_typelist_struct_val_pack(
    dm: DeclMaterializer, pe: ParamExprId
) -> Tuple[Bool, DeclId, ParamExprId, Bool]:
    """If `pe` unwraps to a `std.TypeList` or `std.ParameterList` `struct_val`,
    returns `(True, decl_id, pack_pe, is_symbolic)`. Otherwise returns `(False, ...)`.
    """
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return (False, DeclId.INVALID, ParamExprId.INVALID, False)
    if case .value(.struct_val(sv_tid, _)) = dm.arenas.param_exprs.nodes[
        Int(cur.raw)
    ]:
        var svc = pre_align_param(sv_tid, dm.arenas.types)
        if svc.is_valid() and Int(svc.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(sv_sd_r, sv_ps) = dm.arenas.types.get(
                svc
            ).kind:
                var sv_sd = unwrap_import_decl_fast(dm, sv_sd_r)
                var sv_k = dm.arenas.std_symbols.kind_of_decl(sv_sd)
                if (
                    sv_k == StdSymbolKind.type_list
                    or sv_k == StdSymbolKind.parameter_list
                ):
                    var sv_pv = dm.arenas.types.param_slice_view(sv_ps)
                    for svi in range(len(sv_pv) - 1, -1, -1):
                        var cu = unwrap_upcast_downcast_pe(dm, sv_pv[svi])
                        if cu.is_valid() and Int(cu.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(cu.raw)]:
                                case (
                                    .value(.param_list_val(_, _))
                                    | .param_list_concat(_, _)
                                    | .unpacked(_)
                                ):
                                    return (True, sv_sd, cu, False)
                                case _:
                                    pass
                    if len(sv_pv) > 0:
                        var tail_u = unwrap_upcast_downcast_pe(
                            dm, sv_pv[len(sv_pv) - 1]
                        )
                        if tail_u.is_valid() and Int(tail_u.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(tail_u.raw)]:
                                case (
                                    .value(.ellipsis_val())
                                    | .param_decl_ref(_, _)
                                    | .param_index_ref(_, _, _)
                                    | .param_op(_, _, _)
                                    | .apply(_, _, _)
                                    | .param_list_tabulate(_, _, _)
                                    | .param_list_reduce(_, _, _, _)
                                ):
                                    return (True, sv_sd, tail_u, True)
                                case _:
                                    pass
                    return (True, sv_sd, ParamExprId.INVALID, False)
    return (False, DeclId.INVALID, ParamExprId.INVALID, False)


def _align_mojoc_struct_param_lists(
    mut e_list: List[ParamExprId],
    spv_raw: List[ParamExprId],
    sm_pv: List[FnParamSpec],
    slots: List[ParamInfSlot],
    dm: DeclMaterializer,
) -> Tuple[Bool, List[ParamExprId]]:
    """Aligns `.mojoc` vs `.mojo` struct parameter lists when arities differ
    due to `._mlir_origin`, leading `mut: Bool, //`, or trailing `address_space`.
    """
    var s_list = List[ParamExprId](capacity=len(spv_raw))
    for spi in range(len(spv_raw)):
        if not _is_mojoc_mlir_origin_param(spv_raw[spi], slots, dm):
            s_list.append(spv_raw[spi])
    if len(e_list) > len(s_list):
        var e_dedup = List[ParamExprId](capacity=len(e_list))
        for ei in range(len(e_list)):
            if (
                ei > 0
                and len(e_dedup) > 0
                and e_list[ei] == e_list[ei - 1]
                and e_list[ei].is_valid()
                and Int(e_list[ei].raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .value(.origin_val(_)) = (
                    dm.arenas.param_exprs.nodes[Int(e_list[ei].raw)]
                ):
                    continue
            e_dedup.append(e_list[ei])
        e_list = e_dedup^
    var sd_has_leading_infer_mut = (
        len(sm_pv) > 0
        and sm_pv[0].passing == PassingKind.infer_only
        and ("mut" in dm.arenas.interner.resolve_ref(sm_pv[0].name_sym))
    )
    if len(sm_pv) > 0:
        if len(e_list) == len(sm_pv) and len(s_list) < len(e_list):
            e_list = _strip_mlir_infer_pes(e_list, sm_pv, dm)
        if len(s_list) == len(sm_pv) and len(e_list) < len(s_list):
            s_list = _strip_mlir_infer_pes(s_list, sm_pv, dm)
    if len(e_list) < len(s_list) and len(s_list) > 0:
        var e0_is_mut = len(e_list) > 0 and _is_mojoc_mut_bool_param(
            e_list[0], slots, dm
        )
        if not e0_is_mut and (
            _is_mojoc_mut_bool_param(s_list[0], slots, dm)
            or sd_has_leading_infer_mut
        ):
            if case .some(sb0) = extract_bool_from_pe(dm, s_list[0]):
                if sb0:
                    if _list_has_only_imm_origin(dm, e_list, False):
                        return (False, List[ParamExprId]())
                    var has_ell_orig = False
                    var has_mut_orig = False
                    for ei_c in range(len(e_list)):
                        if case .some(om_c) = extract_origin_mut_from_pe(
                            dm, e_list[ei_c]
                        ):
                            if om_c:
                                has_mut_orig = True
                        else:
                            var eu_c = unwrap_upcast_downcast_pe(
                                dm, e_list[ei_c]
                            )
                            if eu_c.is_valid() and Int(eu_c.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .value(.ellipsis_val()) = (
                                    dm.arenas.param_exprs.nodes[Int(eu_c.raw)]
                                ):
                                    has_ell_orig = True
                    if has_ell_orig and not has_mut_orig:
                        return (False, List[ParamExprId]())
            var trimmed = List[ParamExprId](capacity=len(s_list) - 1)
            for si in range(1, len(s_list)):
                trimmed.append(s_list[si])
            s_list = trimmed^
    elif len(s_list) < len(e_list) and len(e_list) > 0:
        var s0_is_mut = len(s_list) > 0 and _is_mojoc_mut_bool_param(
            s_list[0], slots, dm
        )
        if not s0_is_mut and (
            _is_mojoc_mut_bool_param(e_list[0], slots, dm)
            or sd_has_leading_infer_mut
        ):
            if case .some(eb0) = extract_bool_from_pe(dm, e_list[0]):
                if not eb0:
                    for oi_t in range(len(s_list)):
                        if case .some(sm_t) = extract_origin_mut_from_pe(
                            dm, s_list[oi_t]
                        ):
                            if sm_t:
                                return (False, List[ParamExprId]())
            var trimmed_e = List[ParamExprId](capacity=len(e_list) - 1)
            for ei in range(1, len(e_list)):
                trimmed_e.append(e_list[ei])
            e_list = trimmed_e^
    if len(e_list) < len(s_list) and len(s_list) > 0:
        if _is_mojoc_addr_space_param(s_list[len(s_list) - 1], slots, dm):
            _ = s_list.pop()
    elif len(s_list) < len(e_list) and len(e_list) > 0:
        if _is_mojoc_addr_space_param(e_list[len(e_list) - 1], slots, dm):
            _ = e_list.pop()
    return (True, s_list^)


def _extract_origin_id_from_origin_struct_type(
    dm: DeclMaterializer, stid: TypeId
) -> OriginId:
    """Extracts a concrete `OriginId` from a stdlib `Origin[...]` struct type's
    parameter slice without mutating any arena."""
    if not is_origin_struct_type(dm, stid):
        return OriginId.INVALID
    var stc = pre_align_param(stid, dm.arenas.types)
    if not stc.is_valid() or Int(stc.raw) >= Int(dm.arenas.types.count()):
        return OriginId.INVALID
    if case .struct_type(_, pspan) = dm.arenas.types.get(stc).kind:
        var pv = dm.arenas.types.param_slice_view(pspan)
        for pi in range(len(pv)):
            var pu = unwrap_upcast_downcast_pe(dm, pv[pi])
            if pu.is_valid() and Int(pu.raw) < len(dm.arenas.param_exprs.nodes):
                if case .value(.origin_val(oid_p)) = (
                    dm.arenas.param_exprs.nodes[Int(pu.raw)]
                ):
                    return oid_p
    return OriginId.INVALID


def _is_empty_untracked_origin(origins: OriginArena, oid: OriginId) -> Bool:
    """True when `oid` is `untracked_origin(_)` or empty `origin_union([], _)`
    (`#lit.origin.union<>` in `std.mojoc`)."""
    if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return False
    var oc = origins.strip_mut_cast(oid)
    if not oc.is_valid() or Int(oc.raw) >= Int(origins.count()):
        return False
    match origins.get(oc):
        case .untracked_origin(_):
            return True
        case .origin_union(u_sp, _):
            return u_sp.is_empty()
        case _:
            return False


def _is_static_or_comptime_origin(origins: OriginArena, oid: OriginId) -> Bool:
    """True when `oid` (or its base through `origin_field`/`origin_subtree`/
    `interior_origin`, e.g. `ImmStaticOrigin = origin_field(static, "__constants__")`)
    is `static_origin(_)` or `comptime_origin(_)`."""
    var cur = oid
    var hops = 0
    while hops < 6 and cur.is_valid() and Int(cur.raw) < Int(origins.count()):
        hops += 1
        cur = origins.strip_mut_cast(cur)
        if not cur.is_valid() or Int(cur.raw) >= Int(origins.count()):
            return False
        match origins.get(cur):
            case .static_origin(_) | .comptime_origin(_):
                return True
            case .origin_field(base_o, _, _, _):
                cur = base_o
            case .origin_element(base_o, _, _):
                cur = base_o
            case .origin_subtree(base_o, _):
                cur = base_o
            case .interior_origin(base_o, _, _):
                cur = base_o
            case _:
                return False
    return False


def _extract_concrete_origin_id(
    dm: DeclMaterializer, pe: ParamExprId
) -> OriginId:
    """Extracts a concrete `OriginId` from `.value(.origin_val(oid))`, a
    stdlib `Origin` `struct_val`/`singleton_val`, or a stdlib origin alias ref
    while preserving its exact mutability."""
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return OriginId.INVALID
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .value(.origin_val(oid)):
            return oid
        case .value(.singleton_val(stid)) | .value(.type_val(stid)):
            return _extract_origin_id_from_origin_struct_type(dm, stid)
        case .value(.struct_val(stid, fspan)):
            if is_origin_struct_type(dm, stid):
                var flds = dm.arenas.param_exprs._snapshot_args(fspan)
                for fi in range(len(flds)):
                    var fu = unwrap_upcast_downcast_pe(dm, flds[fi])
                    if fu.is_valid() and Int(fu.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.origin_val(oid_f)) = (
                            dm.arenas.param_exprs.nodes[Int(fu.raw)]
                        ):
                            return oid_f
                return _extract_origin_id_from_origin_struct_type(dm, stid)
        case .param_decl_ref(pd_o, _):
            var pdu_o = unwrap_import_decl_fast(dm, pd_o)
            if (
                dm.arenas.decls.is_valid_id(pdu_o)
                and dm.arenas.decls.get_entry(pdu_o).kind == DeclKind.alias_decl
                and dm.arenas.decls.has_body(pdu_o)
            ):
                if case .some(cv_al) = dm.arenas.decls.get_body(
                    pdu_o
                ).comptime_value:
                    match cv_al:
                        case .origin_val(oid_al):
                            return oid_al
                        case .singleton_val(st_al) | .type_val(st_al):
                            return _extract_origin_id_from_origin_struct_type(
                                dm, st_al
                            )
                        case .struct_val(st_al, fsp_al):
                            if is_origin_struct_type(dm, st_al):
                                var flds_al = (
                                    dm.arenas.param_exprs._snapshot_args(fsp_al)
                                )
                                for fi_al in range(len(flds_al)):
                                    var fu_al = unwrap_upcast_downcast_pe(
                                        dm, flds_al[fi_al]
                                    )
                                    if fu_al.is_valid() and Int(
                                        fu_al.raw
                                    ) < len(dm.arenas.param_exprs.nodes):
                                        if case .value(.origin_val(oid_fa)) = (
                                            dm.arenas.param_exprs.nodes[
                                                Int(fu_al.raw)
                                            ]
                                        ):
                                            return oid_fa
                                return (
                                    _extract_origin_id_from_origin_struct_type(
                                        dm, st_al
                                    )
                                )
                        case _:
                            pass
        case _:
            pass
    return OriginId.INVALID


def _extract_origin_mutability_from_type(
    dm: DeclMaterializer, tid: TypeId
) -> Optional[OriginMutability]:
    """Extracts full `OriginMutability` (concrete or `.parametric`) from an
    `origin_type` or stdlib `Origin`/`MutOrigin`/`ImmOrigin`/`OriginSet` type
    (peeling `generator_type` / `meta_type` / `ref_type` wrappers)."""
    var ct = pre_align_param(tid, dm.arenas.types)
    for _ in range(4):
        if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
            return None
        match dm.arenas.types.get(ct).kind:
            case .generator_type(_, body_t, _):
                ct = pre_align_param(body_t, dm.arenas.types)
            case .meta_type(m_in):
                ct = pre_align_param(m_in, dm.arenas.types)
            case .ref_type(r_in, _, _):
                ct = pre_align_param(r_in, dm.arenas.types)
            case _:
                break
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(ct).kind:
        case .origin_type(om):
            return om
        case .struct_type(_, pspan):
            if not is_origin_struct_type(dm, ct):
                return None
            if case .some(b) = extract_origin_mut_from_type(dm, ct):
                return OriginMutability.mut() if b else OriginMutability.imm()
            var pv = dm.arenas.types.param_slice_view(pspan)
            if len(pv) > 0:
                var p0 = unwrap_upcast_downcast_pe(dm, pv[0])
                if p0.is_valid():
                    return OriginMutability.parametric(p0)
            return None
        case _:
            return None


def _coerce_pe_to_imm_origin(
    mut dm: DeclMaterializer, pe: ParamExprId
) -> ParamExprId:
    """Normalizes a concrete/param `MutOrigin` `ParamExprId` to `ImmOrigin` when
    it occupies a struct parameter slot statically declared as `ImmOrigin`."""
    var oid = _extract_or_intern_origin_id_for_align(dm, pe)
    if not oid.is_valid() or Int(oid.raw) >= Int(dm.arenas.origins.count()):
        return pe
    if dm.arenas.origins.mutability_of(oid) == OriginMutability.mut():
        var imm_oid = dm.arenas.origins.intern_mut_cast(
            oid, OriginMutability.imm()
        )
        return dm.arenas.param_exprs.intern(
            ParamExprNode.value(PValue.origin_val(imm_oid))
        )
    return pe


def _extract_or_intern_origin_id_for_align(
    mut dm: DeclMaterializer, pe: ParamExprId
) -> OriginId:
    """Extracts a concrete `OriginId`, or lifts a `param_decl_ref` /
    `param_index_ref` of origin type into its canonical `OriginId` so
    `covers_readonly` can compare e.g. `a` against `origin_of(a, b)`."""
    var direct = _extract_concrete_origin_id(dm, pe)
    if direct.is_valid():
        return direct
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return OriginId.INVALID
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .struct_extract_named(inner_se, fsym, _):
                if dm.arenas.interner.resolve_ref(fsym) == "_mlir_origin":
                    cur = unwrap_upcast_downcast_pe(dm, inner_se)
                    continue
                break
            case .struct_extract(inner_se, fidx, _):
                if fidx == 0:
                    cur = unwrap_upcast_downcast_pe(dm, inner_se)
                    continue
                break
            case _:
                break
    var direct2 = _extract_concrete_origin_id(dm, cur)
    if direct2.is_valid():
        return direct2
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .param_decl_ref(pd, pt0):
            var pt = pt0
            if (
                not pt.is_valid()
                and dm.arenas.decls.is_valid_id(pd)
                and dm.arenas.decls.has_signature(pd)
            ):
                pt = dm.arenas.decls.get_signature(pd).type_id
            if case .some(om) = _extract_origin_mutability_from_type(dm, pt):
                return dm.arenas.origins.intern_param_decl_ref(pd, om)
        case .param_index_ref(dep, idx, pt0):
            if case .some(om) = _extract_origin_mutability_from_type(dm, pt0):
                return dm.arenas.origins.intern_param_index_ref(dep, idx, om)
        case _:
            pass
    return OriginId.INVALID


def _is_origin_param_ref_pe(dm: DeclMaterializer, pe: ParamExprId) -> Bool:
    """True when `pe` is a `param_decl_ref` or `param_index_ref` whose parameter
    type is an `Origin` / `OriginSet`."""
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    var pt: TypeId
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .param_decl_ref(pd, pt0):
            pt = pt0
            if (
                not pt.is_valid()
                and dm.arenas.decls.is_valid_id(pd)
                and dm.arenas.decls.has_signature(pd)
            ):
                pt = dm.arenas.decls.get_signature(pd).type_id
        case .param_index_ref(_, _, pt0):
            pt = pt0
        case _:
            return False
    var ptc = pre_align_param(pt, dm.arenas.types)
    if not ptc.is_valid() or Int(ptc.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ptc).kind:
        case .origin_type(_) | .origin_set_type():
            return True
        case _:
            return is_origin_struct_type(dm, ptc)


def _pe_matches_origin_param_ref(
    dm: DeclMaterializer, pe_ref: ParamExprId, oid: OriginId
) -> Bool:
    """True when `pe_ref` is a `param_decl_ref`/`param_index_ref` naming the
    exact same origin parameter as `oid` (with matching mutability)."""
    if (
        not pe_ref.is_valid()
        or Int(pe_ref.raw) >= len(dm.arenas.param_exprs.nodes)
        or not oid.is_valid()
        or Int(oid.raw) >= Int(dm.arenas.origins.count())
    ):
        return False
    var om = dm.arenas.origins.mutability_of(oid)
    var oc = dm.arenas.origins.strip_mut_cast(oid)
    if not oc.is_valid() or Int(oc.raw) >= Int(dm.arenas.origins.count()):
        return False
    var pe_m = extract_origin_mut_from_pe(dm, pe_ref)
    if pe_m:
        if pe_m.value() and om == OriginMutability.imm():
            return False
        if (not pe_m.value()) and om == OriginMutability.mut():
            return False
    match (
        dm.arenas.param_exprs.nodes[Int(pe_ref.raw)],
        dm.arenas.origins.get(oc),
    ):
        case (.param_decl_ref(d1, _), .param_decl_ref(d2, _)):
            return unwrap_import_decl_fast(dm, d1) == unwrap_import_decl_fast(
                dm, d2
            )
        case (.param_index_ref(dp1, i1, _), .param_index_ref(dp2, i2, _)):
            return dp1 == dp2 and i1 == i2
        case _:
            return False


def _pe_matches_type_param_ref(
    mut dm: DeclMaterializer,
    pe_ref: ParamExprId,
    tid: TypeId,
    mut solver: SolverContext,
) -> Bool:
    """True when `pe_ref` is a `param_decl_ref`/`param_index_ref` naming the
    same type parameter as `tid` (or proven identical under `WhereAssumptionSet`).
    """
    if not pe_ref.is_valid() or Int(pe_ref.raw) >= len(
        dm.arenas.param_exprs.nodes
    ):
        return False
    var tc = pre_align_param(tid, dm.arenas.types)
    if not tc.is_valid() or Int(tc.raw) >= Int(dm.arenas.types.count()):
        return False
    match (
        dm.arenas.param_exprs.nodes[Int(pe_ref.raw)],
        dm.arenas.types.get(tc).kind,
    ):
        case (.param_decl_ref(d1, _), .param_decl_type(d2)):
            if unwrap_import_decl_fast(dm, d1) == unwrap_import_decl_fast(
                dm, d2
            ):
                return True
        case (.param_index_ref(dp1, i1, _), .param_index_type(dp2, i2)):
            if dp1 == dp2 and i1 == i2:
                return True
        case _:
            pass
    if solver.eval_ctx.assumptions.has_assumptions():
        var t_pe: ParamExprId
        var tk = dm.arenas.types.get(tc).kind
        var tt = dm.arenas.types.type_type()
        match tk:
            case .param_decl_type(dt):
                t_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(dt, tt)
                )
            case .param_index_type(dpt, it):
                t_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_index_ref(dpt, it, tt)
                )
            case _:
                t_pe = dm.arenas.param_exprs.make_type(tc)
        if solver.eval_ctx.assumptions.are_identical_under_assumptions(
            pe_ref, t_pe
        ):
            return True
    return False


def _pe_has_any_slot_ref(
    dm: DeclMaterializer,
    pe: ParamExprId,
    slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
) -> Bool:
    """Iterative O(|V|) check for whether `pe` references any active slot."""
    if len(slots) == 0 or not pe.is_valid():
        return False
    var visited = Set[UInt64]()
    var work: List[DagWorkItem] = [
        DagWorkItem(DAG_KIND_PE, UInt16(0), pe.raw, False)
    ]
    while len(work) > 0:
        var item = work.pop()
        if item.kind == DAG_KIND_PE:
            var pid = ParamExprId(item.raw_id)
            if not pid.is_valid() or Int(pid.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            var vk = dag_visit_key(DAG_KIND_PE, UInt16(0), pid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
                case .param_index_ref(_, _, _):
                    return True
                case .param_decl_ref(pd, _):
                    if pd in slot_by_decl:
                        return True
                case _:
                    dag_push_pe_children(
                        pid,
                        UInt16(0),
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        work,
                    )
        elif item.kind == DAG_KIND_TYPE:
            var t_in = TypeId(item.raw_id)
            if not t_in.is_valid() or Int(t_in.raw) >= Int(
                dm.arenas.types.count()
            ):
                continue
            var ct = pre_align_param(t_in, dm.arenas.types)
            if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
                continue
            var vk = dag_visit_key(DAG_KIND_TYPE, UInt16(0), ct.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.types.get(ct).kind:
                case .param_index_type(_, _):
                    return True
                case .param_decl_type(pd):
                    if pd in slot_by_decl:
                        return True
                case _:
                    dag_push_type_children(
                        ct,
                        UInt16(0),
                        dm.arenas.types,
                        dm.arenas.constraints,
                        work,
                    )
        elif item.kind == DAG_KIND_ORIGIN:
            var oid = OriginId(item.raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(
                dm.arenas.origins.count()
            ):
                continue
            var vk = dag_visit_key(DAG_KIND_ORIGIN, UInt16(0), oid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.origins.get(oid):
                case .param_index_ref(_, _, _) | .implicit_origin_ref(_, _, _):
                    return True
                case .param_decl_ref(pd, _):
                    if pd in slot_by_decl:
                        return True
                case _:
                    dag_push_origin_children(
                        oid, UInt16(0), dm.arenas.origins, work
                    )
    return False


def _check_struct_param_mut_compat(
    ae_k: ParamExprId,
    se_k: ParamExprId,
    e_list: List[ParamExprId],
    allow_mut_widen: Bool,
    dm: DeclMaterializer,
) -> Bool:
    """Checks origin/bool mutability compatibility on one aligned struct param
    slot. Allows `mut=True -> mut=False` widening ONLY when `allow_mut_widen`
    is True (top-level non-invariant stdlib `Origin`/`Span`/`Pointer`)."""
    if case .some(s_omut) = extract_origin_mut_from_pe(dm, se_k):
        if case .some(a_omut) = extract_origin_mut_from_pe(dm, ae_k):
            if (s_omut and not a_omut) or (
                a_omut != s_omut and not allow_mut_widen
            ):
                return False
        elif case .some(a_bmut) = extract_bool_from_pe(dm, ae_k):
            if (s_omut and not a_bmut) or (
                a_bmut != s_omut and not allow_mut_widen
            ):
                return False
        elif s_omut and _list_has_only_imm_origin(dm, e_list, True):
            return False
    elif case .some(sb_k) = extract_bool_from_pe(dm, se_k):
        if case .some(ab_k) = extract_bool_from_pe(dm, ae_k):
            if (sb_k and not ab_k) or (ab_k != sb_k and not allow_mut_widen):
                return False
        elif sb_k and _list_has_only_imm_origin(dm, e_list, True):
            return False
    return True


def _extract_std_addr_space_val(
    dm: DeclMaterializer, pe: ParamExprId
) -> Optional[Int64]:
    """Extracts the integer address space ID from `std.AddressSpace` `struct_val`
    (treating synthetic empty `.mojoc` default `struct_val(AddressSpace, EMPTY)`
    as `0` = `AddressSpace.GENERIC`, gated by `dm.is_std_package_decl`)."""
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    if case .value(.struct_val(stid, fspan)) = dm.arenas.param_exprs.nodes[
        Int(cur.raw)
    ]:
        var stc = pre_align_param(stid, dm.arenas.types)
        if stc.is_valid() and Int(stc.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(sd_r, _) = dm.arenas.types.get(stc).kind:
                var sd = unwrap_import_decl_fast(dm, sd_r)
                if dm.arenas.std_symbols.is_kind(
                    sd, StdSymbolKind.address_space
                ):
                    if fspan.is_empty():
                        return Int64(0)
                    var flds = dm.arenas.param_exprs._snapshot_args(fspan)
                    if len(flds) == 1:
                        return extract_int_from_pe(dm, flds[0])
    return None


def _bound_slot_pe_matches(
    ae_u: ParamExprId,
    ex_pe: ParamExprId,
    ex_pv: PValue,
    depth: Int,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
) -> Optional[Bool]:
    """Checks already-bound slot equality for rigid `param_decl_ref` and
    `origin_val` pairs in `_bind_slot_from_pe`."""
    if ex_pe == ae_u:
        return True
    if solver.eval_ctx.assumptions.are_identical_under_assumptions(ae_u, ex_pe):
        return True
    if case .some(ex_oid) = extract_origin_id_from_pval(ex_pv, dm):
        var ae_oid = _extract_concrete_origin_id(dm, ae_u)
        if (
            not ae_oid.is_valid()
            and ex_oid.is_valid()
            and Int(ex_oid.raw) < Int(dm.arenas.origins.count())
            and ae_u.is_valid()
            and Int(ae_u.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            if case .param_decl_ref(pd_a, _) = dm.arenas.param_exprs.nodes[
                Int(ae_u.raw)
            ]:
                var pd_au = unwrap_import_decl_fast(dm, pd_a)
                var ex_c = dm.arenas.origins.strip_mut_cast(ex_oid)
                match dm.arenas.origins.get(ex_c):
                    case .untracked_origin(_):
                        return False
                    case .param_decl_ref(pd_e, _):
                        return unwrap_import_decl_fast(dm, pd_e) == pd_au
                    case _:
                        pass
        if ae_oid.is_valid() and ex_oid.is_valid():
            if ex_oid == ae_oid:
                return True
            if (
                unify_origins(
                    solver.eval_ctx,
                    dm.arenas.origins,
                    dm.arenas.param_exprs,
                    ae_oid,
                    ex_oid,
                )
                == TriBool.yes
            ):
                return True
            var ae_om_chk = dm.arenas.origins.mutability_of(ae_oid)
            var ae_can_narrow_imm = ae_om_chk == OriginMutability.mut()
            if case .parametric(_) = ae_om_chk:
                ae_can_narrow_imm = True
            if (
                depth <= 1
                and Int(ex_oid.raw) < Int(dm.arenas.origins.count())
                and Int(ae_oid.raw) < Int(dm.arenas.origins.count())
                and ae_can_narrow_imm
                and dm.arenas.origins.mutability_of(ex_oid)
                == OriginMutability.imm()
            ):
                var ae_imm = dm.arenas.origins.intern_mut_cast(
                    ae_oid, OriginMutability.imm()
                )
                if (
                    unify_origins(
                        solver.eval_ctx,
                        dm.arenas.origins,
                        dm.arenas.param_exprs,
                        ae_imm,
                        ex_oid,
                    )
                    == TriBool.yes
                ):
                    return True
            return False
    var ex_ty = extract_type_from_pe(dm, ex_pe)
    var ae_ty = extract_type_from_pe(dm, ae_u)
    if ex_ty.is_valid() and not ae_ty.is_valid():
        if ae_u.is_valid() and Int(ae_u.raw) < len(dm.arenas.param_exprs.nodes):
            if case .param_decl_ref(_, _) = dm.arenas.param_exprs.nodes[
                Int(ae_u.raw)
            ]:
                return _pe_matches_type_param_ref(dm, ae_u, ex_ty, solver)
    if ae_ty.is_valid() and not ex_ty.is_valid():
        if ex_pe.is_valid() and Int(ex_pe.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .param_decl_ref(_, _) = dm.arenas.param_exprs.nodes[
                Int(ex_pe.raw)
            ]:
                return _pe_matches_type_param_ref(dm, ex_pe, ae_ty, solver)
    if (
        not ex_ty.is_valid()
        and not ae_ty.is_valid()
        and ae_u.is_valid()
        and ex_pe.is_valid()
        and Int(ae_u.raw) < len(dm.arenas.param_exprs.nodes)
        and Int(ex_pe.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        if case .param_decl_ref(da, _) = dm.arenas.param_exprs.nodes[
            Int(ae_u.raw)
        ]:
            if case .param_decl_ref(de, _) = dm.arenas.param_exprs.nodes[
                Int(ex_pe.raw)
            ]:
                var dau = unwrap_import_decl_fast(dm, da)
                var deu = unwrap_import_decl_fast(dm, de)
                if dau == deu:
                    return True
                if (
                    dm.arenas.decls.is_valid_id(dau)
                    and dm.arenas.decls.is_valid_id(deu)
                    and dm.arenas.decls.get_entry(dau).kind
                    == DeclKind.param_decl
                    and dm.arenas.decls.get_entry(deu).kind
                    == DeclKind.param_decl
                ):
                    return False
    return None


def _rigid_slot_types_mismatch(
    mut dm: DeclMaterializer,
    ae_r: TypeId,
    ex_r: TypeId,
    mut solver: SolverContext,
) -> Bool:
    """True when `ae_r` and `ex_r` (which already failed `solver.unify`) are
    definitely mismatched rigid types (e.g. `param_decl_type(T)` vs `U`/`Int`).
    """
    var ac = pre_align_param(ae_r, dm.arenas.types)
    var ec = pre_align_param(ex_r, dm.arenas.types)
    if (
        not ac.is_valid()
        or not ec.is_valid()
        or Int(ac.raw) >= Int(dm.arenas.types.count())
        or Int(ec.raw) >= Int(dm.arenas.types.count())
    ):
        return False
    var ak = dm.arenas.types.get(ac).kind
    var ek = dm.arenas.types.get(ec).kind
    var a_is_rigid = False
    if case .param_decl_type(_) = ak:
        a_is_rigid = True
    var e_is_rigid = False
    if case .param_decl_type(_) = ek:
        e_is_rigid = True
    if a_is_rigid and e_is_rigid:
        return True
    if a_is_rigid and not is_symbolic_or_deferred_type(dm, ec):
        return True
    if e_is_rigid and not is_symbolic_or_deferred_type(dm, ac):
        return True
    return False


def _type_has_only_rigid_symbolic_nodes(
    dm: DeclMaterializer, tid: TypeId
) -> Bool:
    """Iterative O(|V|) check: True iff `tid` contains NO unresolvable deferred
    constructs (`type_projection`, `mlir_deferred_type`, `mlir_opaque_type`,
    `param_index_*`, `apply`, `ellipsis_val`, `unpacked`, trait/metatype
    wildcards, etc.), so any symbolic nodes present are purely rigid enclosing
    `param_decl_*` / arithmetic `param_op` expressions."""
    if not tid.is_valid():
        return False
    var visited = Set[UInt64]()
    var work: List[DagWorkItem] = [
        DagWorkItem(DAG_KIND_TYPE, UInt16(0), tid.raw, False)
    ]
    while len(work) > 0:
        var item = work.pop()
        if item.kind == DAG_KIND_TYPE:
            var t_in = TypeId(item.raw_id)
            if not t_in.is_valid() or Int(t_in.raw) >= Int(
                dm.arenas.types.count()
            ):
                return False
            var ct = pre_align_param(t_in, dm.arenas.types)
            if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
                return False
            var vk = dag_visit_key(DAG_KIND_TYPE, UInt16(0), ct.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.types.get(ct).kind:
                case (
                    .param_index_type(_, _)
                    | .type_projection(_, _, _)
                    | .mlir_deferred_type(_)
                    | .mlir_opaque_type(_)
                    | .trait_type(_)
                    | .trait_intersection(_)
                    | .some_trait(_)
                    | .type_type()
                    | .error_type(_)
                    | .generator_type(_, _, _)
                ):
                    return False
                case .struct_type(sd_r, psp):
                    var sdu = unwrap_import_decl_fast(dm, sd_r)
                    if psp.is_empty() and dm.arenas.decls.is_valid_id(sdu):
                        var sm_pv = struct_param_specs_snap(dm, sdu)
                        for sdi in range(len(sm_pv)):
                            var spd = sm_pv[sdi]
                            if not (
                                spd.has_default
                                or spd.passing == PassingKind.implicit
                                or spd.passing == PassingKind.infer_only
                                or spd.passing == PassingKind.variadic_types
                                or spd.passing == PassingKind.variadic_vals
                            ):
                                return False
                    dag_push_type_children(
                        ct,
                        UInt16(0),
                        dm.arenas.types,
                        dm.arenas.constraints,
                        work,
                    )
                case _:
                    dag_push_type_children(
                        ct,
                        UInt16(0),
                        dm.arenas.types,
                        dm.arenas.constraints,
                        work,
                    )
        elif item.kind == DAG_KIND_PE:
            var pid = ParamExprId(item.raw_id)
            if not pid.is_valid() or Int(pid.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                return False
            var vk = dag_visit_key(DAG_KIND_PE, UInt16(0), pid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
                case (
                    .param_index_ref(_, _, _)
                    | .apply(_, _, _)
                    | .unpacked(_)
                    | .param_list_concat(_, _)
                    | .param_list_tabulate(_, _, _)
                    | .param_list_reduce(_, _, _, _)
                    | .get_witness(_, _, _, _)
                    | .reflect_query(_, _, _, _, _)
                    | .struct_extract(_, _, _)
                    | .struct_extract_named(_, _, _)
                    | .value(.ellipsis_val())
                    | .value(.error_pval(_))
                ):
                    return False
                case .param_op(opc, _, _):
                    if not (
                        opc == ParamOpCode.add
                        or opc == ParamOpCode.add_no_wrap
                        or opc == ParamOpCode.sub
                        or opc == ParamOpCode.sub_no_wrap
                        or opc == ParamOpCode.mul
                        or opc == ParamOpCode.mul_no_wrap
                        or opc == ParamOpCode.div
                        or opc == ParamOpCode.floordiv
                        or opc == ParamOpCode.ceildiv
                        or opc == ParamOpCode.mod
                        or opc == ParamOpCode.neg
                    ):
                        return False
                    dag_push_pe_children(
                        pid,
                        UInt16(0),
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        work,
                    )
                case .param_decl_ref(pd, pt_p):
                    var pdu = unwrap_import_decl_fast(dm, pd)
                    if not dm.arenas.decls.is_valid_id(pdu):
                        return False
                    var pe_ent = dm.arenas.decls.get_entry(pdu).copy()
                    if pe_ent.kind != DeclKind.param_decl:
                        return False
                    if pdu in dm.variadic_param_decls or is_typelist_type(
                        dm, pt_p
                    ):
                        return False
                    if (
                        dm.arenas.decls.is_valid_id(pe_ent.parent_decl)
                        and dm.arenas.decls.get_entry(pe_ent.parent_decl).kind
                        == DeclKind.struct_decl
                    ):
                        return False
                case _:
                    dag_push_pe_children(
                        pid,
                        UInt16(0),
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        work,
                    )
        elif item.kind == DAG_KIND_ORIGIN:
            var oid = OriginId(item.raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(
                dm.arenas.origins.count()
            ):
                return False
            var vk = dag_visit_key(DAG_KIND_ORIGIN, UInt16(0), oid.raw, True)
            if vk in visited:
                continue
            visited.add(vk)
            match dm.arenas.origins.get(oid):
                case .param_index_ref(_, _, _) | .implicit_origin_ref(_, _, _):
                    return False
                case _:
                    dag_push_origin_children(
                        oid, UInt16(0), dm.arenas.origins, work
                    )
    return True


def _is_rigid_param_ref_pe(dm: DeclMaterializer, pe: ParamExprId) -> Bool:
    """True when `pe` unwraps to a rigid `param_decl_ref` (of a `param_decl`)
    or `param_index_ref`, distinguishing enclosing generic type params from
    symbolic associated-type projections (`struct_extract_named`)."""
    var cur = unwrap_upcast_downcast_pe(dm, pe)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case .param_decl_ref(pd, _):
            var pdu = unwrap_import_decl_fast(dm, pd)
            return (
                dm.arenas.decls.is_valid_id(pdu)
                and dm.arenas.decls.get_entry(pdu).kind == DeclKind.param_decl
            )
        case .param_index_ref(_, _, _):
            return True
        case _:
            return False


def _check_slotless_nontype_pe_in_align(
    ae: ParamExprId,
    se: ParamExprId,
    allow_mut_widen: Bool,
    slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    allow_origin_widen: Bool = False,
) -> Bool:
    """Sound concrete PE check for slotful `_align_struct_param_slots_impl`
    when `se` has no active slot references and neither side is a type."""
    if ae == se:
        return True
    if _pe_has_any_slot_ref(dm, se, slots, slot_by_decl):
        return True
    var t_work = List[Tuple[TypeId, TypeId, Bool, Bool, Bool]]()
    var pe_flags: UInt8 = 0
    if allow_origin_widen or allow_mut_widen:
        pe_flags |= 1
    if allow_mut_widen:
        pe_flags |= 2
    var pe_work: List[Tuple[ParamExprId, ParamExprId, UInt8]] = [
        (ae, se, pe_flags)
    ]
    var seen_pe = Set[UInt64]()
    while len(pe_work) > 0:
        var o = _align_concrete_pe_step(
            pe_work.pop(), t_work, pe_work, seen_pe, solver, dm, diag
        )
        if case .unified() = o:
            continue
        return False
    for ti in range(len(t_work)):
        if not solver.unify(dm, t_work[ti][0], t_work[ti][1]):
            return False
    return True


def _is_origin_mut_struct_decl(
    dm: DeclMaterializer, sd_u: DeclId, sm_pv: List[FnParamSpec]
) -> Bool:
    """True when `sd_u` is stdlib `Origin` or declares a `mut` origin param."""
    if dm.arenas.std_symbols.is_kind(sd_u, StdSymbolKind.origin):
        return True
    for omi in range(len(sm_pv)):
        var om_nm = dm.arenas.interner.resolve_ref(sm_pv[omi].name_sym)
        if om_nm == "mut" or (
            sm_pv[omi].passing == PassingKind.infer_only and "mut" in om_nm
        ):
            return True
    return False


def _empty_struct_align_allowed(
    dm: DeclMaterializer,
    e_list: List[ParamExprId],
    s_list: List[ParamExprId],
    sm_pv: List[FnParamSpec],
) -> Bool:
    """Allows empty-vs-nonempty concrete struct alignment when either the
    expected pattern is all-wildcard `[..., ...]` (expanded from an
    unparameterized Mojo-source struct arg) or all struct params have defaults/
    implicit/infer_only passing."""
    if len(e_list) == 0 and len(s_list) > 0:
        var all_s_ell = True
        for si in range(len(s_list)):
            var spe = unwrap_upcast_downcast_pe(dm, s_list[si])
            if not spe.is_valid() or Int(spe.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                all_s_ell = False
                break
            var snd = dm.arenas.param_exprs.nodes[Int(spe.raw)]
            if case .value(.ellipsis_val()) = snd:
                continue
            all_s_ell = False
            break
        if all_s_ell:
            return True
    var sd_all_def = len(sm_pv) > 0
    for sdi in range(len(sm_pv)):
        var sp_d = sm_pv[sdi]
        if not (
            sp_d.has_default
            or sp_d.passing == PassingKind.implicit
            or sp_d.passing == PassingKind.infer_only
            or "._mlir_" in dm.arenas.interner.resolve_ref(sp_d.name_sym)
        ):
            sd_all_def = False
            break
    return sd_all_def


def _align_concrete_struct_params_step(
    ac_u: TypeId,
    ec_u: TypeId,
    sd_a: DeclId,
    psp_a: SliceSpan,
    sd_e: DeclId,
    psp_e: SliceSpan,
    is_root: Bool,
    cur_inv: Bool,
    empty_slots: List[ParamInfSlot],
    mut pe_work: List[Tuple[ParamExprId, ParamExprId, UInt8]],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
) -> Bool:
    """Aligns two concrete `struct_type` nodes and pushes mismatched param
    pairs onto `pe_work` without C-stack recursion."""
    var sd_au = unwrap_import_decl_fast(dm, sd_a)
    var sd_eu = unwrap_import_decl_fast(dm, sd_e)
    if sd_au != sd_eu:
        if not is_root:
            var au = _unwrap_mlir_type_or_none(dm, ac_u)
            var eu = _unwrap_mlir_type_or_none(dm, ec_u)
            if (
                (au[0] != ac_u or eu[0] != ec_u)
                and solver.unify(dm, au[0], eu[0])
            ) or (au[1] and eu[1]):
                return True
        return False
    var sm_pv = struct_param_specs_snap(dm, sd_au)
    var epv = dm.arenas.types.param_slice_view(psp_a)
    var e_list = List[ParamExprId](capacity=len(epv))
    for epi in range(len(epv)):
        e_list.append(epv[epi])
    var spv = dm.arenas.types.param_slice_view(psp_e)
    var s_raw = List[ParamExprId](capacity=len(spv))
    for spi in range(len(spv)):
        s_raw.append(spv[spi])
    var s_list: List[ParamExprId]
    var spl = split_variadic_struct_pes_for_decl(
        dm,
        sd_au,
        e_list,
        s_raw,
        keep_fixed_if_symbolic_tail=False,
    )
    if spl[0]:
        if spl[3]:
            return False
        e_list = spl[1].copy()
        s_list = spl[2].copy()
    elif len(e_list) == len(s_raw):
        s_list = s_raw^
    else:
        var al = _align_mojoc_struct_param_lists(
            e_list, s_raw, sm_pv, empty_slots, dm
        )
        if not al[0]:
            return False
        s_list = al[1].copy()
    var n_align = min(len(e_list), len(s_list))
    if n_align == 0 and len(e_list) != len(s_list):
        if not _empty_struct_align_allowed(dm, e_list, s_list, sm_pv):
            return False
    var is_std_sd = dm.arenas.decls.is_valid_id(
        sd_au
    ) and dm.is_std_package_decl(sd_au)
    var allow_mut_widen = (
        (not cur_inv)
        and is_std_sd
        and _is_origin_mut_struct_decl(dm, sd_au, sm_pv)
    )
    var pe_flags: UInt8 = 0
    if not cur_inv:
        pe_flags |= 1
    if allow_mut_widen:
        pe_flags |= 2
    for ki in range(n_align):
        var ae_k = unwrap_upcast_downcast_pe(dm, e_list[ki])
        var se_k = unwrap_upcast_downcast_pe(dm, s_list[ki])
        if (
            len(sm_pv) == len(e_list)
            and ki < len(sm_pv)
            and extract_origin_mut_from_type(dm, sm_pv[ki].type_id)
            == Optional[Bool](False)
        ):
            ae_k = _coerce_pe_to_imm_origin(dm, ae_k)
            se_k = _coerce_pe_to_imm_origin(dm, se_k)
        if not _check_struct_param_mut_compat(
            ae_k, se_k, e_list, allow_mut_widen, dm
        ):
            return False
        if ae_k != se_k:
            pe_work.append((ae_k, se_k, pe_flags))
    return True


def _align_concrete_pe_step(
    pep: Tuple[ParamExprId, ParamExprId, UInt8],
    mut t_work: List[Tuple[TypeId, TypeId, Bool, Bool, Bool]],
    mut pe_work: List[Tuple[ParamExprId, ParamExprId, UInt8]],
    mut seen_pe: Set[UInt64],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> UnifyOutcome:
    """Processes one `(ae, se, allow_mut_widen)` item from the concrete
    iterative alignment worklist, pushing child types/param-exprs onto
    `t_work`/`pe_work` with sound rejection on every concrete/rigid mismatch."""
    var ae = unwrap_upcast_downcast_pe(
        dm,
        normalize_singleton_origin_expr(
            pep[0],
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.decls,
            dm.arenas.interner,
        ),
    )
    var se = unwrap_upcast_downcast_pe(
        dm,
        normalize_singleton_origin_expr(
            pep[1],
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.decls,
            dm.arenas.interner,
        ),
    )
    var pe_flags = pep[2]
    var allow_origin_widen = (pe_flags & 1) != 0
    var allow_mut_widen = (pe_flags & 2) != 0
    if (
        not ae.is_valid()
        or not se.is_valid()
        or Int(ae.raw) >= len(dm.arenas.param_exprs.nodes)
        or Int(se.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return UnifyOutcome.failed()
    var a_node = dm.arenas.param_exprs.nodes[Int(ae.raw)]
    var s_node = dm.arenas.param_exprs.nodes[Int(se.raw)]
    if case .value(.error_pval(d)) = a_node:
        return UnifyOutcome.poisoned(d)
    if case .value(.error_pval(d)) = s_node:
        return UnifyOutcome.poisoned(d)
    if ae == se:
        return UnifyOutcome.unified()
    if pe_flags == 0:
        var pk = (UInt64(ae.raw) << 32) | UInt64(se.raw)
        if pk in seen_pe:
            return UnifyOutcome.unified()
        seen_pe.add(pk)
    if solver.eval_ctx.assumptions.are_identical_under_assumptions(ae, se):
        return UnifyOutcome.unified()
    var ae_sl = _unwrap_simd_length_pe(dm, ae)
    var se_sl = _unwrap_simd_length_pe(dm, se)
    if (ae_sl != ae or se_sl != se) and (
        ae_sl == se_sl
        or solver.eval_ctx.assumptions.are_identical_under_assumptions(
            ae_sl, se_sl
        )
    ):
        return UnifyOutcome.unified()
    if solver.eval_ctx.assumptions.has_assumptions():
        var iv_a = compute_expr_interval(
            ae_sl, solver.eval_ctx, dm.arenas.param_exprs
        )
        var iv_s = compute_expr_interval(
            se_sl, solver.eval_ctx, dm.arenas.param_exprs
        )
        if (
            iv_a.has_lo
            and iv_a.has_hi
            and iv_a.lo == iv_a.hi
            and iv_s.has_lo
            and iv_s.has_hi
            and iv_s.lo == iv_s.hi
        ):
            return (
                UnifyOutcome.unified() if iv_a.lo
                == iv_s.lo else UnifyOutcome.failed()
            )
    if case .value(.ellipsis_val()) = a_node:
        if case .value(.ellipsis_val()) = s_node:
            return UnifyOutcome.unified()
        var s_oid_e = _extract_concrete_origin_id(dm, se)
        if s_oid_e.is_valid() and Int(s_oid_e.raw) < Int(
            dm.arenas.origins.count()
        ):
            var s_oc_e = dm.arenas.origins.strip_mut_cast(s_oid_e)
            if case .untracked_origin(_) = dm.arenas.origins.get(s_oc_e):
                return UnifyOutcome.unified()
            return UnifyOutcome.failed()
        if _is_origin_param_ref_pe(dm, se):
            return UnifyOutcome.failed()
        return UnifyOutcome.unified()
    if case .value(.ellipsis_val()) = s_node:
        return UnifyOutcome.unified()
    var s_ell_u = se
    var s_ell_hops = 0
    while (
        s_ell_hops < 4
        and s_ell_u.is_valid()
        and Int(s_ell_u.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        s_ell_hops += 1
        var s_ek = dm.arenas.param_exprs.nodes[Int(s_ell_u.raw)]
        if case .struct_extract_named(in_se, _, _) = s_ek:
            s_ell_u = unwrap_upcast_downcast_pe(dm, in_se)
        elif case .struct_extract(in_se, _, _) = s_ek:
            s_ell_u = unwrap_upcast_downcast_pe(dm, in_se)
        else:
            break
    if (
        s_ell_u != se
        and s_ell_u.is_valid()
        and Int(s_ell_u.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
            Int(s_ell_u.raw)
        ]:
            return UnifyOutcome.unified()
    if case .some(sc_eq) = _compare_scalar_pes(
        dm, ae, se, skip_bool=allow_mut_widen
    ):
        if not sc_eq:
            return UnifyOutcome.failed()
        return UnifyOutcome.unified()
    if case .some(asa_v) = _extract_std_addr_space_val(dm, ae):
        if case .some(ass_v) = _extract_std_addr_space_val(dm, se):
            return (
                UnifyOutcome.unified() if asa_v
                == ass_v else UnifyOutcome.failed()
            )
        if case .some(iss_v) = extract_int_from_pe(dm, se):
            return (
                UnifyOutcome.unified() if asa_v
                == iss_v else UnifyOutcome.failed()
            )
    elif case .some(ass_v) = _extract_std_addr_space_val(dm, se):
        if case .some(isa_v) = extract_int_from_pe(dm, ae):
            return (
                UnifyOutcome.unified() if isa_v
                == ass_v else UnifyOutcome.failed()
            )
    if case .some(sb) = extract_bool_from_pe(dm, se):
        if case .some(ab) = extract_bool_from_pe(dm, ae):
            if allow_mut_widen:
                if sb and not ab:
                    return UnifyOutcome.failed()
                return UnifyOutcome.unified()
            return UnifyOutcome.unified() if ab == sb else UnifyOutcome.failed()
    if pe_is_variadic_pack_node(dm, ae) or pe_is_variadic_pack_node(dm, se):
        var tl_a = _unwrap_typelist_struct_val_pack(dm, ae)
        var tl_s = _unwrap_typelist_struct_val_pack(dm, se)
        if tl_a[0] and tl_s[0] and tl_a[1] != tl_s[1]:
            return UnifyOutcome.failed()
        if tl_a[3] or tl_s[3]:
            return UnifyOutcome.unified()
        if (
            not pe_is_variadic_pack_node(dm, se)
            and _pe_is_symbolic_pack_node(s_node)
        ) or (
            not pe_is_variadic_pack_node(dm, ae)
            and _pe_is_symbolic_pack_node(a_node)
        ):
            return UnifyOutcome.unified()
        var fl_a = flatten_variadic_struct_pes(dm, [ae])
        var fl_s = flatten_variadic_struct_pes(dm, [se])
        if not fl_a[1] and not fl_s[1]:
            if len(fl_a[0]) != len(fl_s[0]):
                return UnifyOutcome.failed()
            for k in range(len(fl_a[0])):
                var ak_f = fl_a[0][k]
                var sk_f = fl_s[0][k]
                if ak_f != sk_f:
                    pe_work.append((ak_f, sk_f, UInt8(0)))
        return UnifyOutcome.unified()
    var a_oid = _extract_or_intern_origin_id_for_align(dm, ae)
    var s_oid = _extract_or_intern_origin_id_for_align(dm, se)
    if a_oid.is_valid() and s_oid.is_valid():
        if a_oid == s_oid:
            return UnifyOutcome.unified()
        if (
            unify_origins(
                solver.eval_ctx,
                dm.arenas.origins,
                dm.arenas.param_exprs,
                a_oid,
                s_oid,
            )
            == TriBool.yes
        ):
            return UnifyOutcome.unified()
        if allow_origin_widen or allow_mut_widen:
            if Int(a_oid.raw) < Int(dm.arenas.origins.count()) and Int(
                s_oid.raw
            ) < Int(dm.arenas.origins.count()):
                var a_om = dm.arenas.origins.mutability_of(a_oid)
                var s_om = dm.arenas.origins.mutability_of(s_oid)
                if case .parametric(a_mpe) = a_om:
                    if case .some(ab_m) = extract_bool_from_pe(dm, a_mpe):
                        a_om = (
                            OriginMutability.mut() if ab_m else OriginMutability.imm()
                        )
                if case .parametric(s_mpe) = s_om:
                    if case .some(sb_m) = extract_bool_from_pe(dm, s_mpe):
                        s_om = (
                            OriginMutability.mut() if sb_m else OriginMutability.imm()
                        )
                var a_oc = dm.arenas.origins.strip_mut_cast(a_oid)
                var s_oc = dm.arenas.origins.strip_mut_cast(s_oid)
                if case .any_origin(_) = dm.arenas.origins.get(s_oc):
                    if (
                        s_om == OriginMutability.mut()
                        and a_om == OriginMutability.mut()
                    ) or (
                        s_om == OriginMutability.imm()
                        and a_om == OriginMutability.imm()
                    ):
                        return UnifyOutcome.unified()
                    if (
                        allow_mut_widen
                        and s_om == OriginMutability.imm()
                        and a_om == OriginMutability.mut()
                    ):
                        if case .any_origin(_) = dm.arenas.origins.get(a_oc):
                            return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
                # #7918 / ExprConversions.cpp:1348 covariant origin widening:
                # `from -> to` succeeds iff `to` (`s_oid`) covers `from` (`a_oid`)
                # with compatible mutability (never allowing narrower destination).
                var same_or_equiv_mut = a_om == s_om
                if not same_or_equiv_mut:
                    if case .parametric(a_mpe2) = a_om:
                        if case .parametric(s_mpe2) = s_om:
                            if solver.eval_ctx.assumptions.are_identical_under_assumptions(
                                a_mpe2, s_mpe2
                            ):
                                same_or_equiv_mut = True
                if same_or_equiv_mut and dm.arenas.origins.covers_readonly(
                    s_oid, a_oid
                ):
                    return UnifyOutcome.unified()
                if (
                    allow_mut_widen
                    and a_om == OriginMutability.imm()
                    and s_om == OriginMutability.imm()
                    and _is_empty_untracked_origin(dm.arenas.origins, a_oid)
                    and _is_static_or_comptime_origin(dm.arenas.origins, s_oid)
                ):
                    return UnifyOutcome.unified()
                var a_can_narrow_imm = a_om == OriginMutability.mut()
                if case .parametric(_) = a_om:
                    a_can_narrow_imm = True
                if (
                    allow_mut_widen
                    and a_can_narrow_imm
                    and s_om == OriginMutability.imm()
                ):
                    var a_imm = dm.arenas.origins.intern_mut_cast(
                        a_oid, OriginMutability.imm()
                    )
                    if (
                        unify_origins(
                            solver.eval_ctx,
                            dm.arenas.origins,
                            dm.arenas.param_exprs,
                            a_imm,
                            s_oid,
                        )
                        == TriBool.yes
                    ):
                        return UnifyOutcome.unified()
        return UnifyOutcome.failed()
    if a_oid.is_valid() and not s_oid.is_valid():
        return UnifyOutcome.unified() if _pe_matches_origin_param_ref(
            dm, se, a_oid
        ) else UnifyOutcome.failed()
    if s_oid.is_valid() and not a_oid.is_valid():
        if allow_mut_widen and Int(s_oid.raw) < Int(dm.arenas.origins.count()):
            var s_oc2 = dm.arenas.origins.strip_mut_cast(s_oid)
            if case .any_origin(_) = dm.arenas.origins.get(s_oc2):
                var s_om2 = dm.arenas.origins.mutability_of(s_oid)
                if case .parametric(s_mpe2) = s_om2:
                    if case .some(sb_m2) = extract_bool_from_pe(dm, s_mpe2):
                        s_om2 = (
                            OriginMutability.mut() if sb_m2 else OriginMutability.imm()
                        )
                if case .some(a_mb2) = extract_origin_mut_from_pe(dm, ae):
                    if (s_om2 == OriginMutability.mut() and a_mb2) or (
                        s_om2 == OriginMutability.imm() and not a_mb2
                    ):
                        return UnifyOutcome.unified()
                return UnifyOutcome.failed()
        return UnifyOutcome.unified() if _pe_matches_origin_param_ref(
            dm, ae, s_oid
        ) else UnifyOutcome.failed()
    var a_ty = extract_type_from_pe(dm, ae)
    var s_ty = extract_type_from_pe(dm, se)
    if a_ty.is_valid() and dm.arenas.types.is_error_type(a_ty):
        if case .error_type(d) = dm.arenas.types.get(a_ty).kind:
            return UnifyOutcome.poisoned(d)
    if s_ty.is_valid() and dm.arenas.types.is_error_type(s_ty):
        if case .error_type(d) = dm.arenas.types.get(s_ty).kind:
            return UnifyOutcome.poisoned(d)
    if a_ty.is_valid() and s_ty.is_valid():
        t_work.append((a_ty, s_ty, False, True, False))
        return UnifyOutcome.unified()
    if a_ty.is_valid() and not s_ty.is_valid():
        return UnifyOutcome.unified() if _pe_matches_type_param_ref(
            dm, se, a_ty, solver
        ) else UnifyOutcome.failed()
    if s_ty.is_valid() and not a_ty.is_valid():
        return UnifyOutcome.unified() if _pe_matches_type_param_ref(
            dm, ae, s_ty, solver
        ) else UnifyOutcome.failed()
    if case .value(va) = a_node:
        if case .value(vs) = s_node:
            match va:
                case .generator_val(da, psa):
                    if case .generator_val(ds, pss) = vs:
                        if unwrap_import_decl_fast(dm, da) != (
                            unwrap_import_decl_fast(dm, ds)
                        ):
                            return UnifyOutcome.failed()
                        if psa.count != pss.count:
                            return UnifyOutcome.failed()
                        var las = dm.arenas.param_exprs._snapshot_args(psa)
                        var lss = dm.arenas.param_exprs._snapshot_args(pss)
                        for gi in range(len(las)):
                            if las[gi] != lss[gi]:
                                pe_work.append((las[gi], lss[gi], UInt8(0)))
                        return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
                case .struct_val(sta, fsa):
                    if case .struct_val(sts, fss) = vs:
                        if fsa.count != fss.count:
                            return UnifyOutcome.failed()
                        t_work.append((sta, sts, False, True, False))
                        var fas = dm.arenas.param_exprs._snapshot_args(fsa)
                        var fss_l = dm.arenas.param_exprs._snapshot_args(fss)
                        for fi in range(len(fas)):
                            if fas[fi] != fss_l[fi]:
                                pe_work.append((fas[fi], fss_l[fi], UInt8(0)))
                        return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
                case .enum_val(ta, tag_a, psa):
                    if case .enum_val(ts, tag_s, pss) = vs:
                        if tag_a != tag_s or psa.count != pss.count:
                            return UnifyOutcome.failed()
                        t_work.append((ta, ts, False, True, False))
                        var eas = dm.arenas.param_exprs._snapshot_args(psa)
                        var ess = dm.arenas.param_exprs._snapshot_args(pss)
                        for ei in range(len(eas)):
                            if eas[ei] != ess[ei]:
                                pe_work.append((eas[ei], ess[ei], UInt8(0)))
                        return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
                case .ref_pack_val(sa, oa):
                    if case .ref_pack_val(ss, os) = vs:
                        if sa.count != ss.count:
                            return UnifyOutcome.failed()
                        if oa != os and (
                            unify_origins(
                                solver.eval_ctx,
                                dm.arenas.origins,
                                dm.arenas.param_exprs,
                                oa,
                                os,
                            )
                            != TriBool.yes
                        ):
                            return UnifyOutcome.failed()
                        var ras = dm.arenas.param_exprs._snapshot_args(sa)
                        var rss = dm.arenas.param_exprs._snapshot_args(ss)
                        for ri in range(len(ras)):
                            if ras[ri] != rss[ri]:
                                pe_work.append((ras[ri], rss[ri], UInt8(0)))
                        return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
                case .simd_val(sa, ta):
                    if case .simd_val(ss, ts) = vs:
                        if sa.count != ss.count:
                            return UnifyOutcome.failed()
                        t_work.append((ta, ts, False, True, False))
                        var vas = dm.arenas.param_exprs._snapshot_args(sa)
                        var vss = dm.arenas.param_exprs._snapshot_args(ss)
                        for vi in range(len(vas)):
                            if vas[vi] != vss[vi]:
                                pe_work.append((vas[vi], vss[vi], UInt8(0)))
                        return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
                case .origin_set_val(sa):
                    if case .origin_set_val(ss) = vs:
                        if sa == ss:
                            return UnifyOutcome.unified()
                        if sa.count != ss.count:
                            return UnifyOutcome.failed()
                        for oi in range(Int(sa.count)):
                            var oa_e = sa.view(
                                ImmSpan(dm.arenas.origins._origin_set_pool)
                            )[oi]
                            var os_e = ss.view(
                                ImmSpan(dm.arenas.origins._origin_set_pool)
                            )[oi]
                            if oa_e.mutability != os_e.mutability:
                                return UnifyOutcome.failed()
                            if oa_e.origin != os_e.origin and (
                                unify_origins(
                                    solver.eval_ctx,
                                    dm.arenas.origins,
                                    dm.arenas.param_exprs,
                                    oa_e.origin,
                                    os_e.origin,
                                )
                                != TriBool.yes
                            ):
                                return UnifyOutcome.failed()
                        return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
                case .bigint_val(sa, na, _):
                    if case .bigint_val(ss, ns, _) = vs:
                        if na != ns or sa.count != ss.count:
                            return UnifyOutcome.failed()
                        if sa == ss:
                            return UnifyOutcome.unified()
                        var la = dm.arenas.param_exprs.bigint_limbs_view(sa)
                        var ls = dm.arenas.param_exprs.bigint_limbs_view(ss)
                        for bi in range(len(la)):
                            if la[bi] != ls[bi]:
                                return UnifyOutcome.failed()
                        return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
                case .mem_ref_val(a1, t1):
                    if case .mem_ref_val(a2, t2) = vs:
                        if a1 != a2:
                            return UnifyOutcome.failed()
                        t_work.append((t1, t2, False, True, False))
                        return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
                case .none_val():
                    if case .none_val() = vs:
                        return UnifyOutcome.unified()
                    return UnifyOutcome.failed()
                case .target_val(a1):
                    if case .target_val(a2) = vs:
                        return (
                            UnifyOutcome.unified() if a1
                            == a2 else UnifyOutcome.failed()
                        )
                    return UnifyOutcome.failed()
                case .build_info_val(a1):
                    if case .build_info_val(a2) = vs:
                        return (
                            UnifyOutcome.unified() if a1
                            == a2 else UnifyOutcome.failed()
                        )
                    return UnifyOutcome.failed()
                case _:
                    return (
                        UnifyOutcome.unified() if va
                        == vs else UnifyOutcome.failed()
                    )
    var ae_u = _unwrap_simd_length_pe(
        dm, resolve_mojo_source_alias_refs_in_pe(dm, diag, ae_sl)
    )
    var se_u = _unwrap_simd_length_pe(
        dm, resolve_mojo_source_alias_refs_in_pe(dm, diag, se_sl)
    )
    if ae_u != ae or se_u != se:
        pe_work.append((ae_u, se_u, pe_flags))
        return UnifyOutcome.unified()
    match a_node:
        case .param_decl_ref(da, _):
            if case .param_decl_ref(ds, _) = s_node:
                return (
                    UnifyOutcome.unified() if unwrap_import_decl_fast(dm, da)
                    == unwrap_import_decl_fast(
                        dm, ds
                    ) else UnifyOutcome.failed()
                )
        case .param_index_ref(d1, i1, _):
            if case .param_index_ref(d2, i2, _) = s_node:
                return UnifyOutcome.unified() if (
                    d1 == d2 and i1 == i2
                ) else UnifyOutcome.failed()
        case .quote_node(ia):
            if case .quote_node(is_) = s_node:
                pe_work.append((ia, is_, UInt8(0)))
                return UnifyOutcome.unified()
        case .param_op(oa, aa, _):
            if case .param_op(os, as_, _) = s_node:
                if oa != os or aa.count != as_.count:
                    return UnifyOutcome.failed()
                var las = dm.arenas.param_exprs._snapshot_args(aa)
                var lss = dm.arenas.param_exprs._snapshot_args(as_)
                for pi in range(len(las)):
                    if las[pi] != lss[pi]:
                        pe_work.append((las[pi], lss[pi], UInt8(0)))
                return UnifyOutcome.unified()
        case .struct_extract(ba, fa, _):
            if case .struct_extract(bs, fs, _) = s_node:
                if fa != fs:
                    return UnifyOutcome.failed()
                pe_work.append((ba, bs, UInt8(0)))
                return UnifyOutcome.unified()
        case .struct_extract_named(ba, sa, _):
            if case .struct_extract_named(bs, ss, _) = s_node:
                if sa != ss:
                    return UnifyOutcome.failed()
                pe_work.append((ba, bs, UInt8(0)))
                return UnifyOutcome.unified()
        case .param_list_size(la):
            if case .param_list_size(ls) = s_node:
                pe_work.append((la, ls, UInt8(0)))
                return UnifyOutcome.unified()
        case .param_list_get(la, ia, _):
            if case .param_list_get(ls, is_, _) = s_node:
                pe_work.append((la, ls, UInt8(0)))
                pe_work.append((ia, is_, UInt8(0)))
                return UnifyOutcome.unified()
        case .reflect_query(ka, pa, ia, axa, _):
            if case .reflect_query(ks, ps, is_, axs, _) = s_node:
                if (
                    ka != ks
                    or axa.is_valid() != axs.is_valid()
                    or (not axa.is_valid() and ia != is_)
                ):
                    return UnifyOutcome.failed()
                pe_work.append((pa, ps, UInt8(0)))
                if axa.is_valid():
                    pe_work.append((axa, axs, UInt8(0)))
                return UnifyOutcome.unified()
        case .apply(fa, aa, _):
            if case .apply(fs, as_, _) = s_node:
                if aa.count != as_.count:
                    return UnifyOutcome.failed()
                if fa != fs:
                    pe_work.append((fa, fs, UInt8(0)))
                var las = dm.arenas.param_exprs._snapshot_args(aa)
                var lss = dm.arenas.param_exprs._snapshot_args(as_)
                for pi in range(len(las)):
                    if las[pi] != lss[pi]:
                        pe_work.append((las[pi], lss[pi], UInt8(0)))
                return UnifyOutcome.unified()
        case _:
            pass
    return UnifyOutcome.failed()


def extract_member_alias_sig_fallback(
    dm: DeclMaterializer, m_decl: DeclId
) -> Tuple[Bool, TypeId]:
    """Unwraps `meta_type` and `generator_type` on a member alias signature,
    returning `(is_gen_alias, sig_fallback_t)` (never treating non-meta value
    aliases as type aliases)."""
    if not dm.arenas.decls.has_signature(m_decl):
        return (False, TypeId.INVALID)
    var msig_t = pre_align_param(
        dm.arenas.decls.get_signature(m_decl).type_id, dm.arenas.types
    )
    var was_meta = False
    if msig_t.is_valid() and Int(msig_t.raw) < Int(dm.arenas.types.count()):
        if case .meta_type(m_in) = dm.arenas.types.get(msig_t).kind:
            was_meta = True
            msig_t = pre_align_param(m_in, dm.arenas.types)
    if msig_t.is_valid() and Int(msig_t.raw) < Int(dm.arenas.types.count()):
        if case .generator_type(_, g_body, _) = dm.arenas.types.get(
            msig_t
        ).kind:
            var gb = pre_align_param(g_body, dm.arenas.types)
            if gb.is_valid() and Int(gb.raw) < Int(dm.arenas.types.count()):
                if case .meta_type(gm_in) = dm.arenas.types.get(gb).kind:
                    gb = gm_in
            return (True, gb)
        if was_meta:
            return (False, msig_t)
    return (False, TypeId.INVALID)


def resolve_alias_param_decl_pe_if_needed(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    pe: ParamExprId,
    pdr_d: DeclId,
) -> ParamExprId:
    var pdr_u = unwrap_import_decl_fast(dm, pdr_d)
    if (
        dm.arenas.decls.is_valid_id(pdr_u)
        and dm.arenas.decls.get_entry(pdr_u).kind == DeclKind.alias_decl
    ):
        return resolve_mojo_source_alias_refs_in_pe(dm, diag, pe)
    return pe


def subst_struct_member_alias_refs_in_type(
    res_t: TypeId,
    sd: DeclId,
    bt: TypeId,
    skip_member: DeclId,
    mut dm: DeclMaterializer,
) -> TypeId:
    """Rewrites sibling member `alias_decl` references inside a struct member
    alias body (e.g. `TileTensor.ElementType = SIMD[Self.dtype, Self.element_size]`)
    into `struct_extract_named(bt, member_name)` so concrete struct params on
    `bt` remain attached when folding `Self.element_size` -> `1`."""
    if (
        not res_t.is_valid()
        or not bt.is_valid()
        or not dm.arenas.decls.is_valid_id(sd)
        or not dm.arenas.decls.has_signature(sd)
    ):
        return res_t
    var ms = dm.arenas.decls.get_signature(sd).members_scope
    if not ms.is_valid():
        return res_t
    var mdecls = List[DeclId]()
    if Int(ms.raw) < len(dm.arenas.scopes._scopes):
        for bucket in dm.arenas.scopes._scopes[Int(ms.raw)].bindings.values():
            for bi in range(len(bucket)):
                mdecls.append(bucket[bi])
    var mdmap = Dict[DeclId, ParamExprId]()
    var bpe = dm.arenas.param_exprs.make_type(bt)
    for mi in range(len(mdecls)):
        var md = unwrap_import_decl_fast(dm, mdecls[mi])
        if (
            not dm.arenas.decls.is_valid_id(md)
            or md == skip_member
            or dm.arenas.decls.get_entry(md).kind != DeclKind.alias_decl
        ):
            continue
        var m_name_sym = dm.arenas.decls.get_entry(md).name_sym
        if m_name_sym == 0:
            continue
        if not dm.arenas.decls.has_signature(md):
            continue
        var msig_t = pre_align_param(
            dm.arenas.decls.get_signature(md).type_id, dm.arenas.types
        )
        if not msig_t.is_valid() or Int(msig_t.raw) >= Int(
            dm.arenas.types.count()
        ):
            continue
        var is_scalar_val_alias = False
        match dm.arenas.types.get(msig_t).kind:
            case (
                .mlir_index_type()
                | .mlir_int_type(_, _)
                | .pop_int_literal_type()
                | .dtype_type()
                | .origin_type(_)
                | .simd_type(_, _)
            ):
                is_scalar_val_alias = True
            case .struct_type(ms_sd_r, _):
                var ms_sd = unwrap_import_decl_fast(dm, ms_sd_r)
                var msk = dm.arenas.std_symbols.kind_of_decl(ms_sd)
                if (
                    msk == StdSymbolKind.int_type
                    or msk == StdSymbolKind.bool_type
                    or msk == StdSymbolKind.dtype
                    or msk == StdSymbolKind.address_space
                    or msk == StdSymbolKind.simd
                    or msk == StdSymbolKind.origin
                ):
                    is_scalar_val_alias = True
                elif dm.arenas.decls.has_body(md):
                    if case .some(mcv_h) = dm.arenas.decls.get_body(
                        md
                    ).comptime_value:
                        match mcv_h:
                            case (
                                .int_val(_, _)
                                | .bool_val(_)
                                | .dtype_val(_)
                                | .float_val(_, _)
                                | .string_val(_)
                                | .struct_val(_, _)
                                | .simd_val(_, _)
                                | .origin_val(_)
                                | .symbolic_param_expr(_)
                            ):
                                is_scalar_val_alias = True
                            case _:
                                pass
            case _:
                pass
        if not is_scalar_val_alias:
            continue
        mdmap[md] = dm.arenas.param_exprs.intern(
            ParamExprNode.struct_extract_named(bpe, m_name_sym, msig_t)
        )
    if len(mdmap) == 0:
        return res_t
    return subst_decl_refs_in_type(
        res_t,
        mdmap,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        fold_ops=False,
        unwrap_upcast=False,
    )


def infer_struct_leading_origin_mut_pe(
    tid: TypeId, mut dm: DeclMaterializer
) -> TypeId:
    """Infers any unresolved leading `infer_only` `mut: Bool` slot on a
    parameterized struct (e.g. `TileTensor`, `Pointer`, `Span`) from its bound
    `Origin[mut=mut]` slot, handling both full and leading-omitted param lists.
    """
    return infer_struct_leading_origin_mut_pe_eval(tid, dm)


def _is_shadow_mlir_slot_of_ellipsis(
    dm: DeclMaterializer,
    sm_pv: List[FnParamSpec],
    s_list: List[ParamExprId],
    ki: Int,
) -> Bool:
    """True when `ki` is a `.mojoc` compiler-injected `infer_only` `._mlir_*`
    shadow slot (e.g. `origin._mlir_origin`) whose visible base slot (`origin`)
    in `s_list` is an explicit wildcard `ellipsis_val()` (`_`)."""
    if (
        ki < 0
        or ki >= len(sm_pv)
        or len(s_list) != len(sm_pv)
        or sm_pv[ki].passing != PassingKind.infer_only
    ):
        return False
    var k_nm = String(dm.arenas.interner.resolve_ref(sm_pv[ki].name_sym))
    if case .some(mlir_pos) = k_nm.find("._mlir_"):
        if mlir_pos > 0:
            var base_nm = String(k_nm[byte=:mlir_pos])
            for bi in range(len(sm_pv)):
                if bi == ki:
                    continue
                if (
                    dm.arenas.interner.resolve_ref(sm_pv[bi].name_sym)
                    == base_nm
                ):
                    var b_pe = unwrap_upcast_downcast_pe(dm, s_list[bi])
                    if b_pe.is_valid() and Int(b_pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(b_pe.raw)]
                        ):
                            return True
                    break
    return False


def _try_bind_ellipsis_origin_slot_for_align(
    ki: Int,
    se: ParamExprId,
    e_list: List[ParamExprId],
    sm_pv: List[FnParamSpec],
    sd_u: DeclId,
    mut slots: List[ParamInfSlot],
    slot_by_decl: Dict[DeclId, Int],
    mut dm: DeclMaterializer,
) -> Bool:
    """When an actual argument struct carries a wildcard origin hole (`_`, e.g.
    `StringSpan[_]`, `Span[UInt8, _]`, `MutSpan[UInt8, _]`), checks mutability
    against any expected leading `mut=True` or unbound `Origin` slot and binds
    an implicit untracked origin with exact mutability (`REV-BLOCK-1`)."""
    var is_std_om = (
        dm.arenas.decls.is_valid_id(sd_u)
        and dm.is_std_package_decl(sd_u)
        and _is_origin_mut_struct_decl(dm, sd_u, sm_pv)
    )
    if is_std_om:
        if case .some(sb_t) = extract_bool_from_pe(dm, se):
            if sb_t:
                var has_proven_mut = False
                for ej in range(len(e_list)):
                    if case .some(om_j) = extract_origin_mut_from_pe(
                        dm, e_list[ej]
                    ):
                        if om_j:
                            has_proven_mut = True
                            break
                if not has_proven_mut:
                    return False
                return True
    var se_valid = se.is_valid() and Int(se.raw) < len(
        dm.arenas.param_exprs.nodes
    )
    if not se_valid:
        return True
    var target_si = _find_slot_idx_from_pe(se, slots, slot_by_decl, dm)
    if target_si < 0:
        if case .value(.origin_val(s_oid)) = dm.arenas.param_exprs.nodes[
            Int(se.raw)
        ]:
            if s_oid.is_valid() and Int(s_oid.raw) < Int(
                dm.arenas.origins.count()
            ):
                var s_oc = dm.arenas.origins.strip_mut_cast(s_oid)
                match dm.arenas.origins.get(s_oc):
                    case .param_decl_ref(pd_o, _):
                        if case .some(si) = slot_by_decl.find(pd_o):
                            target_si = si
                    case .param_index_ref(_, pi_o, _):
                        if Int(pi_o) < len(slots):
                            target_si = Int(pi_o)
                    case _:
                        pass
    if target_si < 0:
        var se_oid = _extract_concrete_origin_id(dm, se)
        if se_oid.is_valid() and Int(se_oid.raw) < Int(
            dm.arenas.origins.count()
        ):
            var se_oc = dm.arenas.origins.strip_mut_cast(se_oid)
            if case .untracked_origin(_) = dm.arenas.origins.get(se_oc):
                return True
            if is_std_om:
                if case .any_origin(_) = dm.arenas.origins.get(se_oc):
                    var se_om = dm.arenas.origins.mutability_of(se_oid)
                    var explicit_mut = Optional[Bool](None)
                    if (
                        len(e_list) > 0
                        and len(sm_pv) > 0
                        and sm_pv[0].passing == PassingKind.infer_only
                        and "mut"
                        in dm.arenas.interner.resolve_ref(sm_pv[0].name_sym)
                    ):
                        explicit_mut = extract_bool_from_pe(dm, e_list[0])
                    elif len(sm_pv) > 0:
                        var spec_idx_a = ki
                        if len(e_list) < len(sm_pv):
                            spec_idx_a = ki + (len(sm_pv) - len(e_list))
                        if spec_idx_a >= 0 and spec_idx_a < len(sm_pv):
                            explicit_mut = extract_origin_mut_from_type(
                                dm, sm_pv[spec_idx_a].type_id
                            )
                    if (
                        se_om == OriginMutability.mut()
                        and Bool(explicit_mut)
                        and explicit_mut.value()
                    ):
                        return True
                    if (
                        se_om == OriginMutability.imm()
                        and Bool(explicit_mut)
                        and not explicit_mut.value()
                    ):
                        return True
            return False
        if _is_origin_param_ref_pe(dm, se):
            return False
        return True
    var st_pt = pre_align_param(
        slots[target_si].spec.base.type_id, dm.arenas.types
    )
    if not st_pt.is_valid() or Int(st_pt.raw) >= Int(dm.arenas.types.count()):
        return True
    var is_orig_slot: Bool
    match dm.arenas.types.get(st_pt).kind:
        case .origin_type(_) | .origin_set_type():
            is_orig_slot = True
        case _:
            is_orig_slot = is_origin_struct_type(dm, st_pt)
    if not is_orig_slot:
        return True
    var act_om = OriginMutability.parametric(ParamExprId.INVALID)
    var deduced_om = False
    if (
        len(e_list) > 0
        and len(sm_pv) > 0
        and sm_pv[0].passing == PassingKind.infer_only
        and "mut" in dm.arenas.interner.resolve_ref(sm_pv[0].name_sym)
    ):
        if case .some(eb0) = extract_bool_from_pe(dm, e_list[0]):
            act_om = OriginMutability.mut() if eb0 else OriginMutability.imm()
            deduced_om = True
    if not deduced_om and len(sm_pv) > 0:
        var spec_idx = ki
        if len(e_list) < len(sm_pv):
            spec_idx = ki + (len(sm_pv) - len(e_list))
        if spec_idx >= 0 and spec_idx < len(sm_pv):
            if case .some(sp_m) = extract_origin_mut_from_type(
                dm, sm_pv[spec_idx].type_id
            ):
                act_om = (
                    OriginMutability.mut() if sp_m else OriginMutability.imm()
                )
    if slots[target_si].state != ParamSlotState.unbound:
        if case .some(ex_pv) = slots[target_si].value:
            if case .some(ex_oid) = extract_origin_id_from_pval(ex_pv, dm):
                if ex_oid.is_valid() and Int(ex_oid.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    var ex_c = dm.arenas.origins.strip_mut_cast(ex_oid)
                    if case .untracked_origin(_) = dm.arenas.origins.get(ex_c):
                        var ex_om = dm.arenas.origins.mutability_of(ex_oid)
                        if (
                            ex_om == OriginMutability.mut()
                            and act_om != OriginMutability.mut()
                        ):
                            return False
                        return True
                    return False
            if case .symbolic_param_expr(_) = ex_pv:
                return False
        return True
    if case .some(req_mut) = extract_origin_mut_from_type(dm, st_pt):
        if req_mut:
            if act_om != OriginMutability.mut():
                return False
            slots[target_si].value = PValue.origin_val(
                dm.arenas.origins.intern_untracked_origin(
                    OriginMutability.mut()
                )
            )
            slots[target_si].state = ParamSlotState.bound_inferred
            return True
        slots[target_si].value = PValue.origin_val(
            dm.arenas.origins.intern_untracked_origin(OriginMutability.imm())
        )
        slots[target_si].state = ParamSlotState.bound_inferred
        return True
    slots[target_si].value = PValue.origin_val(
        dm.arenas.origins.intern_untracked_origin(act_om)
    )
    slots[target_si].state = ParamSlotState.bound_inferred
    return True


def _resolve_member_origin_param_pval(
    d: DeclId,
    subst_base_tid: TypeId,
    p_ct: TypeId,
    mut dm: DeclMaterializer,
) -> Tuple[OriginId, Optional[PValue]]:
    """Resolves a struct origin parameter attribute (e.g. `content.origin` on
    `content: Span[Byte, _]` or `Span[Byte, o1]`) by substituting the receiver
    struct's concrete/wildcard origin argument when available (`R3-FIX-6`)."""
    var om_self = OriginMutability.imm()
    if case .some(p_mut) = extract_origin_mut_from_type(dm, p_ct):
        om_self = OriginMutability.mut() if p_mut else OriginMutability.imm()
    if subst_base_tid.is_valid():
        var bc = pre_align_param(subst_base_tid, dm.arenas.types)
        if bc.is_valid() and Int(bc.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(sd_r, pspan) = dm.arenas.types.get(bc).kind:
                var sd_u = unwrap_import_decl_fast(dm, sd_r)
                var pspan_c = pspan
                if dm.arenas.decls.is_valid_id(
                    sd_u
                ) and dm.arenas.decls.has_signature(sd_u):
                    var pds = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(sd_u).param_decls
                    )
                    var d_u = unwrap_import_decl_fast(dm, d)
                    var d_sym = dm.arenas.decls.get_entry(d_u).name_sym
                    var d_idx = -1
                    var pi = 0
                    while pi < len(pds):
                        var pd_i = unwrap_import_decl_fast(dm, pds[pi])
                        if pd_i == d_u or (
                            d_sym != 0
                            and dm.arenas.decls.is_valid_id(pd_i)
                            and dm.arenas.decls.get_entry(pd_i).name_sym
                            == d_sym
                        ):
                            d_idx = pi
                            break
                        pi += 1
                    var sm_pv = struct_param_specs_snap(dm, sd_u)
                    var pv_v = dm.arenas.types.param_slice_view(pspan_c)
                    var pv = List[ParamExprId](capacity=len(pv_v))
                    for k in range(len(pv_v)):
                        pv.append(pv_v[k])
                    if d_idx >= 0 and len(pv) > 0:
                        var eff_d_idx = d_idx
                        var lead_spec_idx = 0
                        var full_vis_len = len(sm_pv)
                        if len(pv) < len(sm_pv):
                            var vis_spec_indices = List[Int](
                                capacity=len(sm_pv)
                            )
                            for si_v in range(len(sm_pv)):
                                if sm_pv[
                                    si_v
                                ].passing == PassingKind.infer_only and "._mlir_" in dm.arenas.interner.resolve_ref(
                                    sm_pv[si_v].name_sym
                                ):
                                    continue
                                vis_spec_indices.append(si_v)
                            if len(vis_spec_indices) > 0 and len(
                                vis_spec_indices
                            ) < len(sm_pv):
                                full_vis_len = len(vis_spec_indices)
                                lead_spec_idx = vis_spec_indices[0]
                                var vis_pos = -1
                                for vi in range(len(vis_spec_indices)):
                                    if vis_spec_indices[vi] == d_idx:
                                        vis_pos = vi
                                        break
                                eff_d_idx = vis_pos
                        var has_lead_mut = (
                            lead_spec_idx < len(sm_pv)
                            and sm_pv[lead_spec_idx].passing
                            == PassingKind.infer_only
                            and "mut"
                            in dm.arenas.interner.resolve_ref(
                                sm_pv[lead_spec_idx].name_sym
                            )
                        )
                        var pv0_is_mut = False
                        var base_om = om_self
                        if has_lead_mut:
                            var pv0_u = unwrap_upcast_downcast_pe(dm, pv[0])
                            if case .some(b0) = extract_bool_from_pe(dm, pv0_u):
                                pv0_is_mut = True
                                base_om = (
                                    OriginMutability.mut() if b0 else OriginMutability.imm()
                                )
                            elif len(pv) == full_vis_len:
                                pv0_is_mut = True
                            elif pv0_u.is_valid() and Int(pv0_u.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .param_decl_ref(_, pt0) = (
                                    dm.arenas.param_exprs.nodes[Int(pv0_u.raw)]
                                ):
                                    var pt0c = pre_align_param(
                                        pt0, dm.arenas.types
                                    )
                                    if pt0c.is_valid() and Int(pt0c.raw) < Int(
                                        dm.arenas.types.count()
                                    ):
                                        if case .mlir_int_type(1, _) = (
                                            dm.arenas.types.get(pt0c).kind
                                        ):
                                            pv0_is_mut = True
                                        elif dm.arenas.types.is_std_bool_type(
                                            pt0c
                                        ):
                                            pv0_is_mut = True
                        var eff_idx = (
                            eff_d_idx if (
                                not has_lead_mut or pv0_is_mut
                            ) else eff_d_idx
                            - 1
                        )
                        if eff_idx >= 0 and eff_idx < len(pv):
                            var arg_pe = unwrap_upcast_downcast_pe(
                                dm, pv[eff_idx]
                            )
                            if arg_pe.is_valid() and Int(arg_pe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .value(.ellipsis_val()) = (
                                    dm.arenas.param_exprs.nodes[Int(arg_pe.raw)]
                                ):
                                    var uo = dm.arenas.origins.intern_untracked_origin(
                                        base_om
                                    )
                                    return (
                                        uo,
                                        Optional[PValue](PValue.origin_val(uo)),
                                    )
                                var a_oid = _extract_concrete_origin_id(
                                    dm, arg_pe
                                )
                                if a_oid.is_valid():
                                    return (
                                        a_oid,
                                        Optional[PValue](
                                            PValue.origin_val(a_oid)
                                        ),
                                    )
                                if case .param_decl_ref(
                                    pd_a, _
                                ) = dm.arenas.param_exprs.nodes[
                                    Int(arg_pe.raw)
                                ]:
                                    var om_a = base_om
                                    if case .some(
                                        pm_a
                                    ) = extract_origin_mut_from_pe(dm, arg_pe):
                                        om_a = (
                                            OriginMutability.mut() if pm_a else OriginMutability.imm()
                                        )
                                    var po_a = (
                                        dm.arenas.origins.intern_param_decl_ref(
                                            pd_a, om_a
                                        )
                                    )
                                    return (
                                        po_a,
                                        Optional[PValue](
                                            PValue.origin_val(po_a)
                                        ),
                                    )
    var o_self = dm.arenas.origins.intern_param_decl_ref(d, om_self)
    return (o_self, Optional[PValue](PValue.origin_val(o_self)))


def _subst_witness_trait_type(
    raw_t: TypeId,
    self_map: Dict[DeclId, ParamExprId],
    trait_decl: DeclId,
    tr_parent: DeclId,
    target_type: TypeId,
    mut dm: DeclMaterializer,
    self_index_depth: Optional[UInt16] = None,
) -> TypeId:
    return subst_trait_self_type(
        subst_decl_refs_in_type(
            raw_t,
            self_map,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.constraints,
            fold_ops=True,
            unwrap_upcast=False,
        ),
        trait_decl,
        tr_parent,
        target_type,
        dm,
        self_index_depth=self_index_depth,
    )


def _norm_unrepaired_self_arg(
    tid: TypeId,
    target_type: TypeId,
    allow_struct_match: Bool,
    mut dm: DeclMaterializer,
) -> TypeId:
    var pre = pre_align_param(tid, dm.arenas.types)
    if not pre.is_valid() or Int(pre.raw) >= Int(dm.arenas.types.count()):
        return tid
    match dm.arenas.types.get(pre).kind:
        case .type_type():
            return target_type
        case .ref_type(r_in, r_o, r_a):
            var r_o_c = r_o
            var r_a_c = r_a
            var r_in_c = pre_align_param(r_in, dm.arenas.types)
            if r_in_c.is_valid() and Int(r_in_c.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .type_type() = dm.arenas.types.get(r_in_c).kind:
                    return dm.arenas.types.intern(
                        TypeKind.ref_type(target_type, r_o_c, r_a_c)
                    )
        case .struct_type(ia_sd, _):
            if allow_struct_match:
                var ia_sdu = unwrap_import_decl_fast(dm, ia_sd)
                var tt_c = pre_align_param(target_type, dm.arenas.types)
                if tt_c.is_valid() and Int(tt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(tt_sd, _) = dm.arenas.types.get(
                        tt_c
                    ).kind:
                        if ia_sdu == unwrap_import_decl_fast(dm, tt_sd) or (
                            dm.arenas.decls.is_valid_id(ia_sdu)
                            and dm.arenas.decls.get_entry(ia_sdu).kind
                            == DeclKind.extension_decl
                        ):
                            return target_type
        case _:
            pass
    return tid


def _is_self_decl_type(dm: DeclMaterializer, tid: TypeId) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .param_decl_type(pd) = dm.arenas.types.get(tid).kind:
        if dm.arenas.decls.is_valid_id(pd):
            var pns = dm.arenas.decls.get_entry(pd).name_sym
            return (
                pns == StringInterner.SYM_SELF_TYPE
                or dm.arenas.interner.resolve_ref(pns) == "_Self"
            )
    return False


def subst_trait_self_type(
    tid: TypeId,
    trait_decl: DeclId,
    trait_parent_decl: DeclId,
    target_type: TypeId,
    mut dm: DeclMaterializer,
    self_index_depth: Optional[UInt16] = None,
) -> TypeId:
    """Substitutes trait `Self` (`param_decl_type(Self)` or `trait_type(tref)`
    referring to `trait_parent_decl`/`trait_decl`) with `target_type` across
    all IR variants in O(|V|) via `ir/transform.mojo:TraitSelfSubstHook`."""
    if not tid.is_valid() or not target_type.is_valid():
        return tid
    var t_decl_u = unwrap_import_decl_fast(
        dm, trait_decl
    ) if dm.arenas.decls.is_valid_id(trait_decl) else DeclId.INVALID
    var tp_decl_u = unwrap_import_decl_fast(
        dm, trait_parent_decl
    ) if dm.arenas.decls.is_valid_id(trait_parent_decl) else DeclId.INVALID
    var uself_sym = dm.arenas.interner.intern("_Self")
    var matcher = DmTraitSelfMatcher(
        Pointer(to=dm.arenas.decls),
        Pointer(to=dm.import_resolved_target),
        uself_sym,
        t_decl_u,
        tp_decl_u,
        match_uself_in_type=True,
        require_parent_for_uself=False,
        unwrap_imports=True,
    )
    var hook = TraitSelfSubstHook(
        target_type, matcher^, self_index_depth=self_index_depth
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
