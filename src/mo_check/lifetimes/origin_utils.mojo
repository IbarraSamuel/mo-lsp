"""Phase 5 Layer 0: origin formatting, predicates, register-passability, arg conventions,
and declaration-/type-level origin safety checks (`07-origins-and-interior-origins.md`).
"""

from std.collections import (
    Dict,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.eval.assumptions import (
    EvalContext,
    compute_expr_interval,
    prove_ne_const,
)
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
    TypeConvention,
)
from mo_check.ir.ids import (
    DeclId,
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
)
from mo_check.ir.param_expr import (
    ParamExprNode,
    ParamExprStore,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import (
    ConstraintArena,
    TraitRefArena,
)
from mo_check.ir.transform import (
    DAG_KIND_ORIGIN,
    DAG_KIND_TYPE,
    IrPredicateHook,
    run_ir_predicate,
)
from mo_check.ir.types import (
    ArgConvention,
    LoweredArgConvention,
    TypeArena,
    TypeKind,
)
from mo_check.loader.bridge_origins import (
    _origin_mut_opt,
    _pe_to_bool_opt,
    extract_origin_from_pvalue,
)
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    unwrap_import_decl_cached,
)
from mo_check.sema.infer_core import (
    Phase3Summary,
    UnsafeRefConvSite,
)
from mo_check.sema.phase5_seal import Phase5SealedData
from mo_check.syntax.ast import FileAstArena
from .scratch import Phase5Scratch


@fieldwise_init
struct _AnyOriginPredHook(IrPredicateHook):
    """Iterative IR DAG predicate detecting `OriginNode.any_origin(_)` anywhere in a Type/Origin.
    """

    def check_type(
        self,
        tid: TypeId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        if not tid.is_valid() or Int(tid.raw) >= Int(types.count()):
            return Optional[Bool](False)
        if case .fn_type(_, _, _, f_midx) = types.get(tid).kind:
            if (
                types.has_fn_metadata(f_midx)
                and types.fn_metadata(f_midx).is_thin
            ):
                return Optional[Bool](False)
        return None

    def check_origin(
        self,
        oid: OriginId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
            return Optional[Bool](False)
        if case .any_origin(_) = origins.get(oid):
            return Optional[Bool](True)
        return None


def _canon_type_m5(types: TypeArena, tid: TypeId) -> TypeId:
    var nt = Int(types.count())
    if not tid.is_valid() or Int(tid.raw) >= nt:
        return TypeId.INVALID
    var ct = types.resolve_canonical(tid)
    return ct if ct.is_valid() and Int(ct.raw) < nt else TypeId.INVALID


def canonical_origin_key(
    mut origins: OriginArena, oid: OriginId, depth: Int = 0
) -> OriginId:
    """Mutability-stripped, `field_decl`-normalized canonical `OriginId` key shared
    by `ExclusivityChecker` and `InteriorOriginTracker` so `.mojo` / `.mojoc` /
    `mut`-vs-`imm` origins rooted at the same place always hash to the exact same ID.
    """
    if depth > 16 or not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return OriginId.INVALID
    match origins.get(oid):
        case .origin_mut_cast(_, inner):
            return canonical_origin_key(origins, inner, depth + 1)
        case .origin_union(span, _):
            var ops = origins.snapshot_union_ids(span)
            var elts = List[OriginId](capacity=len(ops))
            for i in range(len(ops)):
                var nk = canonical_origin_key(origins, ops[i], depth + 1)
                if nk.is_valid():
                    elts.append(nk)
            return origins.intern_union_typed(elts, OriginMutability.imm())
        case .origin_subtree(base, _):
            var nb = canonical_origin_key(origins, base, depth + 1)
            if not nb.is_valid():
                return OriginId.INVALID
            return origins.intern_subtree(nb)
        case .origin_field(base, fsym, _, _):
            var nb = canonical_origin_key(origins, base, depth + 1)
            if not nb.is_valid():
                return OriginId.INVALID
            try:
                var nf = origins.intern_field(nb, fsym, DeclId.INVALID)
                return origins._strip_mutability_for_covers(nf)
            except:
                return nb
        case .origin_element(base, idx, _):
            var nb = canonical_origin_key(origins, base, depth + 1)
            if not nb.is_valid():
                return OriginId.INVALID
            try:
                var ne = origins.intern_element(nb, idx)
                return origins._strip_mutability_for_covers(ne)
            except:
                return nb
        case .interior_origin(base, tsym, _):
            var nb = canonical_origin_key(origins, base, depth + 1)
            if not nb.is_valid():
                return OriginId.INVALID
            try:
                var ni = origins.intern_interior(nb, tsym)
                return origins._strip_mutability_for_covers(ni)
            except:
                return nb
        case _:
            return origins._strip_mutability_for_covers(oid)


def is_never_type_id(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """True for IR `never_type()` or stdlib `Never` struct."""
    var ct = _canon_type_m5(dm.arenas.types, tid)
    if not ct.is_valid():
        return False
    match dm.arenas.types.get(ct).kind:
        case .never_type():
            return True
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_raw
            )
            if dm.arenas.decls.is_valid_id(sd) and dm.is_std_package_decl(sd):
                return dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                    sd,
                    dm.arenas.decls,
                    dm.arenas.interner,
                    StdSymbolKind.never,
                )
        case _:
            pass
    return False


def is_none_type_id(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """True for IR `none_type()` or stdlib `NoneType` struct."""
    var ct = _canon_type_m5(dm.arenas.types, tid)
    if not ct.is_valid():
        return False
    match dm.arenas.types.get(ct).kind:
        case .none_type():
            return True
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_raw
            )
            if dm.arenas.decls.is_valid_id(sd) and dm.is_std_package_decl(sd):
                if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                    sd,
                    dm.arenas.decls,
                    dm.arenas.interner,
                    StdSymbolKind.none_type,
                ):
                    return True
                return (
                    dm.arenas.interner.resolve_ref(
                        dm.arenas.decls.get_entry(sd).name_sym
                    )
                    == "None"
                )
        case _:
            pass
    return False


def format_origin_in(
    oid: OriginId,
    origins: OriginArena,
    dm: DeclMaterializer,
    depth: Int = 0,
) -> String:
    """Formats any canonical `OriginId` from `origins` for human-readable diagnostics.
    """
    if depth > 16 or not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return "<untracked>"
    if oid == origins.imm_static_origin():
        return "ImmStaticOrigin"
    match origins.get(oid):
        case .static_origin(m):
            return (
                "MutStaticOrigin" if m
                == OriginMutability.mut() else "ImmStaticOrigin"
            )
        case .comptime_origin(_):
            return "ComptimeOrigin"
        case .any_origin(m):
            if m == OriginMutability.mut():
                return "MutAnyOrigin"
            if m == OriginMutability.imm():
                return "ImmutAnyOrigin"
            return "AnyOrigin"
        case .untracked_origin(m):
            return (
                "MutUntrackedOrigin" if m
                == OriginMutability.mut() else "ImmutUntrackedOrigin"
            )
        case .param_decl_ref(d, _):
            if dm.arenas.decls.is_valid_id(d):
                var sym = dm.arenas.decls.get_entry(d).name_sym
                if sym != 0:
                    return String(dm.arenas.interner.resolve_ref(sym))
            return "origin#" + String(d.raw)
        case .param_index_ref(_, idx, _):
            return "origin_param#" + String(idx)
        case .implicit_origin_ref(_, idx, _):
            return "implicit_origin#" + String(idx)
        case .witness_origin(bt, ad, _, _):
            var bt_s = format_type_short(bt, dm)
            var anm = String("origin")
            if dm.arenas.decls.is_valid_id(ad):
                var asym = dm.arenas.decls.get_entry(ad).name_sym
                if asym != 0:
                    anm = String(dm.arenas.interner.resolve_ref(asym))
            return bt_s + "." + anm
        case .origin_field(base, fsym, _, _):
            if fsym == origins.constants_field_sym():
                if case .static_origin(_) = origins.get(
                    origins.strip_mut_cast(base)
                ):
                    return "ImmStaticOrigin"
            var b_s = format_origin_in(base, origins, dm, depth + 1)
            var fnm = String(dm.arenas.interner.resolve_ref(fsym))
            return b_s + "." + fnm
        case .origin_element(base, idx_pe, _):
            var b_s = format_origin_in(base, origins, dm, depth + 1)
            var idx_s = String("?")
            if idx_pe.is_valid() and Int(idx_pe.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(idx_pe.raw)]:
                    case .value(.int_val(iv, _)):
                        idx_s = String(iv)
                    case .param_decl_ref(pd, _):
                        if dm.arenas.decls.is_valid_id(pd):
                            var psym = dm.arenas.decls.get_entry(pd).name_sym
                            if psym != 0:
                                idx_s = String(
                                    dm.arenas.interner.resolve_ref(psym)
                                )
                    case .param_index_ref(_, pi, _):
                        idx_s = "param#" + String(pi)
                    case _:
                        idx_s = "expr#" + String(idx_pe.raw)
            return b_s + "[" + idx_s + "]"
        case .interior_origin(base, tsym, _):
            var b_s = format_origin_in(base, origins, dm, depth + 1)
            if tsym == origins.subtree_magic_sym():
                return b_s + ".subtree"
            var tnm = String(dm.arenas.interner.resolve_ref(tsym))
            return b_s + '["' + tnm + '"]'
        case .origin_subtree(base, _):
            return format_origin_in(base, origins, dm, depth + 1) + ".subtree"
        case .origin_mut_cast(m, inner):
            var in_s = format_origin_in(inner, origins, dm, depth + 1)
            if m == OriginMutability.imm():
                return "ImmutOrigin(" + in_s + ")"
            if m == OriginMutability.mut():
                return "MutOrigin(" + in_s + ")"
            return in_s
        case .origin_union(span, _):
            var ops = origins.snapshot_union_ids(span)
            if len(ops) == 0:
                return "ImmutUntrackedOrigin"
            var out = String("origin_of(")
            for i in range(len(ops)):
                if i > 0:
                    out += ", "
                out += format_origin_in(ops[i], origins, dm, depth + 1)
            out += ")"
            return out


def format_origin(
    oid: OriginId, dm: DeclMaterializer, depth: Int = 0
) -> String:
    """Formats any canonical `OriginId` for human-readable diagnostics."""
    return format_origin_in(oid, dm.arenas.origins, dm, depth)


def format_type_short(tid: TypeId, dm: DeclMaterializer) -> String:
    """Compact type name formatter for Phase 5 origin diagnostics."""
    var ct = _canon_type_m5(dm.arenas.types, tid)
    if not ct.is_valid():
        return "<type>"
    match dm.arenas.types.get(ct).kind:
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_raw
            )
            if dm.arenas.decls.is_valid_id(sd):
                var sym = dm.arenas.decls.get_entry(sd).name_sym
                if sym != 0:
                    return String(dm.arenas.interner.resolve_ref(sym))
            return "<struct>"
        case .ref_type(inner, oid, _):
            return (
                "ref["
                + format_origin(oid, dm)
                + "] "
                + format_type_short(inner, dm)
            )
        case .origin_type(m):
            if m == OriginMutability.mut():
                return "MutOrigin"
            if m == OriginMutability.imm():
                return "ImmutOrigin"
            return "Origin"
        case .param_decl_type(pd):
            if dm.arenas.decls.is_valid_id(pd):
                var sym = dm.arenas.decls.get_entry(pd).name_sym
                if sym != 0:
                    return String(dm.arenas.interner.resolve_ref(sym))
            return "T"
        case .none_type():
            return "None"
        case .never_type():
            return "Never"
        case .mlir_int_type(bits, _):
            return "i" + String(bits)
        case .mlir_index_type():
            return "index"
        case .fn_type(_, _, _, _):
            return "def(...) -> ..."
        case _:
            return "<type>"


def origin_has_any_origin_in(
    oid: OriginId, origins: OriginArena, dm: DeclMaterializer
) -> Bool:
    """Iterative cycle-safe check for `.any_origin(_)` inside `oid` in `origins`.
    """
    if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return False
    return run_ir_predicate(
        DAG_KIND_ORIGIN,
        oid.raw,
        dm.arenas.types,
        dm.arenas.param_exprs,
        origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        _AnyOriginPredHook(),
    )


def origin_has_any_origin(oid: OriginId, dm: DeclMaterializer) -> Bool:
    """Iterative cycle-safe check for `.any_origin(_)` inside `oid`."""
    return origin_has_any_origin_in(oid, dm.arenas.origins, dm)


def _struct_decl_name_is_any_origin(
    sd_raw: DeclId, dm: DeclMaterializer
) -> Bool:
    var sd = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, sd_raw
    )
    if not dm.arenas.decls.is_valid_id(sd) or not dm.is_std_package_decl(sd):
        return False
    return StdSymbols.is_any_origin_kind(
        dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
            sd, dm.arenas.decls, dm.arenas.interner
        )
    )


def type_has_any_origin(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """Iterative cycle-safe check for `AnyOrigin` exposed in `tid` (`07` §3.1).
    """
    var ct = _canon_type_m5(dm.arenas.types, tid)
    if not ct.is_valid():
        return False
    if run_ir_predicate(
        DAG_KIND_TYPE,
        ct.raw,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        _AnyOriginPredHook(),
    ):
        return True
    # Also detect direct `AnyOrigin` / `MutAnyOrigin` / `ImmutAnyOrigin` struct/alias refs
    # in type arguments without recursing into unrelated `.mojoc` struct field bodies.
    var work: List[TypeId] = [ct]
    var seen = Set[TypeId]()
    while len(work) > 0:
        var cur = _canon_type_m5(dm.arenas.types, work.pop())
        if not cur.is_valid() or cur in seen:
            continue
        seen.add(cur)
        match dm.arenas.types.get(cur).kind:
            case .struct_type(sd_raw, pspan):
                if _struct_decl_name_is_any_origin(sd_raw, dm):
                    return True
                var pv = dm.arenas.types.param_slice_view(pspan)
                for i in range(len(pv)):
                    var pi = Int(pv[i].raw)
                    if pv[i].is_valid() and pi < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[pi]:
                            case .value(.type_val(it)):
                                work.append(it)
                            case .type_param(it, _):
                                work.append(it)
                            case .param_decl_ref(pd, _):
                                if _struct_decl_name_is_any_origin(pd, dm):
                                    return True
                            case _:
                                pass
            case .ref_type(inner, oid, _):
                if origin_has_any_origin(oid, dm):
                    return True
                work.append(inner)
            case .tuple_type(espan):
                var ev = dm.arenas.types.type_slice_view(espan)
                for i in range(len(ev)):
                    work.append(ev[i])
            case _:
                pass
    return False


def collect_embedded_origins(
    tid: TypeId, dm: DeclMaterializer, mut origins: OriginArena
) -> List[OriginId]:
    """Iterative cycle-safe extraction of all `OriginId`s embedded in `tid`."""
    var out = List[OriginId]()
    var seen_o = Set[OriginId]()
    var seen_t = Set[TypeId]()
    var seen_pe = Set[ParamExprId]()
    var work_t: List[TypeId] = [tid]
    var work_pe = List[ParamExprId]()
    while len(work_t) > 0 or len(work_pe) > 0:
        while len(work_pe) > 0:
            var pe = work_pe.pop()
            if (
                not pe.is_valid()
                or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
                or pe in seen_pe
            ):
                continue
            seen_pe.add(pe)
            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                case .value(.origin_val(ov)):
                    if ov.is_valid() and ov not in seen_o:
                        seen_o.add(ov)
                        out.append(ov)
                case .value(.origin_set_val(ss)):
                    var els = origins.snapshot_origin_set(ss)
                    for ei in range(len(els)):
                        var eo = els[ei].origin
                        if eo.is_valid() and Int(eo.raw) < Int(origins.count()):
                            eo = origins.intern_mut_cast(eo, els[ei].mutability)
                            if eo not in seen_o:
                                seen_o.add(eo)
                                out.append(eo)
                case (
                    .value(.type_val(it))
                    | .value(.singleton_val(it))
                    | .type_param(it, _)
                ):
                    work_t.append(it)
                case .value(.struct_val(st, fspan)):
                    work_t.append(st)
                    var fv = dm.arenas.param_exprs.args_view(fspan)
                    for fi in range(len(fv)):
                        work_pe.append(fv[fi])
                case (
                    .value(.symbolic_param_expr(inner_pe))
                    | .upcast(inner_pe, _)
                    | .downcast(inner_pe, _)
                    | .quote_node(inner_pe)
                    | .unpacked(inner_pe)
                ):
                    work_pe.append(inner_pe)
                case .value(.generator_val(gd, gspan)):
                    if dm.arenas.decls.is_valid_id(
                        gd
                    ) and dm.arenas.decls.has_signature(gd):
                        work_t.append(dm.arenas.decls.get_signature(gd).type_id)
                    var gv = dm.arenas.param_exprs.args_view(gspan)
                    for gi in range(len(gv)):
                        work_pe.append(gv[gi])
                case .param_decl_ref(pd_r, _):
                    if (
                        dm.arenas.decls.is_valid_id(pd_r)
                        and dm.arenas.decls.get_entry(pd_r).kind
                        == DeclKind.fn_decl
                        and dm.arenas.decls.has_signature(pd_r)
                    ):
                        work_t.append(
                            dm.arenas.decls.get_signature(pd_r).type_id
                        )
                case .value(.param_list_val(_, vspan)):
                    var vv = dm.arenas.param_exprs.args_view(vspan)
                    for vi in range(len(vv)):
                        work_pe.append(vv[vi])
                case .param_op(_, aspan, _) | .apply(_, aspan, _):
                    var av = dm.arenas.param_exprs.args_view(aspan)
                    for ai in range(len(av)):
                        work_pe.append(av[ai])
                case _:
                    pass
        if len(work_t) == 0:
            break
        var cur = _canon_type_m5(dm.arenas.types, work_t.pop())
        if not cur.is_valid() or cur in seen_t:
            continue
        seen_t.add(cur)
        match dm.arenas.types.get(cur).kind:
            case .ref_type(inner, oid, _):
                if oid.is_valid() and oid not in seen_o:
                    seen_o.add(oid)
                    out.append(oid)
                work_t.append(inner)
            case .ref_pack(_, oid, _):
                if oid.is_valid() and oid not in seen_o:
                    seen_o.add(oid)
                    out.append(oid)
            case .struct_type(sd_raw, pspan):
                var sd = unwrap_import_decl_cached(
                    dm.arenas.decls, dm.import_resolved_target, sd_raw
                )
                var has_pds = dm.arenas.decls.is_valid_id(
                    sd
                ) and dm.arenas.decls.has_signature(sd)
                var pds_span = dm.arenas.decls.get_signature(
                    sd
                ).param_decls if has_pds else SliceSpan.EMPTY
                var pds = dm.arenas.decls.decl_ids_view(pds_span)
                var pv = dm.arenas.types.param_slice_view(pspan)
                for i in range(len(pv)):
                    var slot_imm_narrowed = False
                    if i < len(pds):
                        if case .some(slot_m) = _param_decl_origin_mutability(
                            sd, pds[i], dm
                        ):
                            if slot_m == OriginMutability.imm():
                                var pe_s = pv[i]
                                if pe_s.is_valid() and Int(pe_s.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .value(pv_s) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(pe_s.raw)
                                        ]
                                    ):
                                        if case .some(
                                            ov_s
                                        ) = extract_origin_from_pvalue(
                                            dm.arenas,
                                            dm.pg,
                                            dm.import_resolved_target,
                                            pv_s,
                                        ):
                                            var o_imm = origins.intern_mut_cast(
                                                ov_s, OriginMutability.imm()
                                            )
                                            if o_imm not in seen_o:
                                                seen_o.add(o_imm)
                                                out.append(o_imm)
                                            slot_imm_narrowed = True
                    if not slot_imm_narrowed:
                        work_pe.append(pv[i])
            case .tuple_type(espan):
                var ev = dm.arenas.types.type_slice_view(espan)
                for i in range(len(ev)):
                    work_t.append(ev[i])
            case .generator_type(_, body, _):
                work_t.append(body)
            case .meta_type(inner_m):
                work_t.append(inner_m)
            case .fn_literal(fd_l, pspan_l):
                if dm.arenas.decls.is_valid_id(
                    fd_l
                ) and dm.arenas.decls.has_signature(fd_l):
                    work_t.append(dm.arenas.decls.get_signature(fd_l).type_id)
                var pv_l = dm.arenas.types.param_slice_view(pspan_l)
                for li in range(len(pv_l)):
                    work_pe.append(pv_l[li])
            case .fn_type(_, _, _, midx):
                if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
                    var fm = dm.arenas.types.fn_metadata(midx)
                    if not fm.capture_origins.is_empty():
                        var els = origins.snapshot_origin_set(
                            fm.capture_origins
                        )
                        for ei in range(len(els)):
                            var eo = els[ei].origin
                            if eo.is_valid() and Int(eo.raw) < Int(
                                origins.count()
                            ):
                                var st_eo = origins.strip_mut_cast(eo)
                                if st_eo.is_valid() and Int(st_eo.raw) < Int(
                                    origins.count()
                                ):
                                    if case .param_decl_ref(cap_d, _) = (
                                        origins.get(st_eo)
                                    ):
                                        if (
                                            dm.arenas.decls.is_valid_id(cap_d)
                                            and dm.arenas.decls.get_entry(
                                                cap_d
                                            ).kind
                                            == DeclKind.fn_decl
                                            and dm.arenas.decls.has_signature(
                                                cap_d
                                            )
                                        ):
                                            work_t.append(
                                                dm.arenas.decls.get_signature(
                                                    cap_d
                                                ).type_id
                                            )
                                eo = origins.intern_mut_cast(
                                    eo, els[ei].mutability
                                )
                                if eo not in seen_o:
                                    seen_o.add(eo)
                                    out.append(eo)
            case _:
                pass
    return out^


def _trait_ref_is_register_passable(
    tref: TraitRefId, dm: DeclMaterializer
) -> Bool:
    if not tref.is_valid() or Int(tref.raw) >= Int(dm.arenas.traits.count()):
        return False
    var tn = dm.arenas.traits.get(tref).copy()
    var td = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, tn.decl
    )
    comptime RP_MASK: UInt64 = (
        StdSymbols.TRAIT_BIT_REGISTER_PASSABLE
        | StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
    )
    if dm.arenas.decls.is_valid_id(td) and dm.is_std_package_decl(td):
        if (
            dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
                td, dm.arenas.decls, dm.arenas.interner
            )
            & RP_MASK
        ) != 0:
            return True
    var anc = dm.arenas.traits.snapshot_canonical_ancestors(tref)
    for i in range(len(anc)):
        var atid = anc[i]
        if not atid.is_valid() or Int(atid.raw) >= Int(
            dm.arenas.traits.count()
        ):
            continue
        var ad = unwrap_import_decl_cached(
            dm.arenas.decls,
            dm.import_resolved_target,
            dm.arenas.traits.get(atid).decl,
        )
        if dm.arenas.decls.is_valid_id(ad) and dm.is_std_package_decl(ad):
            if (
                dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
                    ad, dm.arenas.decls, dm.arenas.interner
                )
                & RP_MASK
            ) != 0:
                return True
    return False


def is_register_passable(
    tid: TypeId,
    dm: DeclMaterializer,
    depth: Int = 0,
) -> TriBool:
    """Pure read-only tri-state register-passability query (`07` §3.1, §4.4 #5).

    Queries pre-materialized `.mojoc`/`.mojo` `DeclSignature.type_convention`
    and `ConformanceSpec`s (honoring `is_negated` `not RegisterPassable` and
    conditional `RegisterPassable where ...`) with zero mutation.
    """
    if depth > 12:
        return TriBool.unknown
    var ct = _canon_type_m5(dm.arenas.types, tid)
    if not ct.is_valid():
        return TriBool.unknown
    match dm.arenas.types.get(ct).kind:
        case (
            .mlir_int_type(_, _)
            | .mlir_index_type()
            | .simd_type(_, _)
            | .pointer_type(_, _, _)
            | .dtype_type()
            | .none_type()
            | .never_type()
            | .origin_type(_)
            | .meta_type(_)
            | .type_type()
        ):
            return TriBool.yes
        case .fn_type(_, _, _, midx):
            if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
                var fm = dm.arenas.types.fn_metadata(midx)
                return TriBool.yes if fm.is_thin else TriBool.no
            return TriBool.yes
        case .ref_type(_, _, _):
            return TriBool.no
        case .ref_pack(_, _, _):
            return TriBool.yes
        case .mlir_opaque_type(osym):
            var oname = dm.arenas.interner.resolve_ref(osym)
            if (
                oname == "!co.routine"
                or oname == "!kgen.string"
                or oname.startswith("!lit.ref.pack<")
                or oname.startswith("!kgen.pointer<")
                or oname.startswith("!kgen.simd<")
                or oname.startswith("!kgen.scalar<")
                or oname.startswith("!pop.simd<")
                or oname.startswith("!pop.scalar<")
            ):
                return TriBool.yes
            return TriBool.no
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_raw
            )
            if not dm.arenas.decls.is_valid_id(sd):
                return TriBool.unknown
            var se = dm.arenas.decls.get_entry(sd).copy()
            if se.kind == DeclKind.alias_decl:
                if dm.arenas.decls.has_body(sd):
                    if case .some(acv) = dm.arenas.decls.get_body(
                        sd
                    ).comptime_value:
                        if case .type_val(it) = acv:
                            return is_register_passable(it, dm, depth + 1)
                        if case .singleton_val(it) = acv:
                            return is_register_passable(it, dm, depth + 1)
                if dm.arenas.decls.has_signature(sd):
                    var atid = _canon_type_m5(
                        dm.arenas.types,
                        dm.arenas.decls.get_signature(sd).type_id,
                    )
                    if atid.is_valid():
                        if case .meta_type(it) = dm.arenas.types.get(atid).kind:
                            return is_register_passable(it, dm, depth + 1)
                        if case .generator_type(_, gb, _) = dm.arenas.types.get(
                            atid
                        ).kind:
                            var gbc = _canon_type_m5(dm.arenas.types, gb)
                            if gbc.is_valid():
                                if case .meta_type(it) = dm.arenas.types.get(
                                    gbc
                                ).kind:
                                    return is_register_passable(
                                        it, dm, depth + 1
                                    )
                return TriBool.unknown
            # Inspect conformances FIRST for BOTH `struct_decl` and `enum_decl`
            # (`not RegisterPassable` -> `.no`, conditional `where` -> `.unknown`).
            var has_neg_rp = False
            var has_cond_rp = False
            var has_uncond_rp = False
            var sig_conv = TypeConvention.memory_only
            if dm.arenas.decls.has_signature(sd):
                var sig = dm.arenas.decls.get_signature(sd).copy()
                sig_conv = sig.type_convention
                var confs = dm.arenas.decls.conformance_specs_view(
                    sig.conformances
                )
                for ci in range(len(confs)):
                    var cs = confs[ci]
                    if _trait_ref_is_register_passable(cs.trait_ref, dm):
                        if cs.is_negated:
                            has_neg_rp = True
                        elif cs.condition.is_valid():
                            has_cond_rp = True
                        else:
                            has_uncond_rp = True
            var crec_ids = dm.arenas.conformances.conformances_for_target(sd)
            for cri in range(len(crec_ids)):
                var crec = dm.arenas.conformances.get(crec_ids[cri]).copy()
                if not crec.is_erroneous and _trait_ref_is_register_passable(
                    crec.spec.trait_ref, dm
                ):
                    if crec.spec.is_negated:
                        has_neg_rp = True
                    elif crec.spec.condition.is_valid():
                        has_cond_rp = True
                    else:
                        has_uncond_rp = True
            if has_neg_rp:
                return TriBool.no
            if has_cond_rp and not has_uncond_rp:
                return TriBool.unknown
            if (
                has_uncond_rp
                or sig_conv == TypeConvention.register_passable
                or sig_conv == TypeConvention.register_passable_trivial
            ):
                return TriBool.yes
            if se.kind == DeclKind.enum_decl:
                return TriBool.yes
            if (
                se.kind == DeclKind.struct_decl
                or se.kind == DeclKind.union_decl
                or se.kind == DeclKind.extension_decl
            ):
                return TriBool.no
            return TriBool.unknown
        case .tuple_type(espan):
            var ev_raw = dm.arenas.types.type_slice_view(espan)
            var ev = List[TypeId](capacity=len(ev_raw))
            for i in range(len(ev_raw)):
                ev.append(ev_raw[i])
            var all_yes = True
            for i in range(len(ev)):
                var sub = is_register_passable(ev[i], dm, depth + 1)
                if sub == TriBool.no:
                    return TriBool.no
                if sub == TriBool.unknown:
                    all_yes = False
            return TriBool.yes if all_yes else TriBool.unknown
        case .param_decl_type(pd):
            if dm.arenas.decls.is_valid_id(
                pd
            ) and dm.arenas.decls.has_signature(pd):
                var pt = _canon_type_m5(
                    dm.arenas.types, dm.arenas.decls.get_signature(pd).type_id
                )
                if pt.is_valid():
                    if case .trait_type(tref) = dm.arenas.types.get(pt).kind:
                        if _trait_ref_is_register_passable(tref, dm):
                            return TriBool.yes
            return TriBool.unknown
        case .param_index_type(_, _) | .type_projection(_, _, _) | .some_trait(
            _
        ):
            return TriBool.unknown
        case _:
            return TriBool.no


def might_be_register_passable(tid: TypeId, dm: DeclMaterializer) -> Bool:
    return is_register_passable(tid, dm) != TriBool.no


def lower_arg_convention(
    conv: ArgConvention,
    tid: TypeId,
    is_pack: Bool,
    dm: DeclMaterializer,
) -> LoweredArgConvention:
    """Maps Phase 2/3 `ArgConvention` + type to Phase 5 `LoweredArgConvention`.
    """
    if is_pack:
        if conv == ArgConvention.mut:
            return LoweredArgConvention.pack_mut
        if conv == ArgConvention.owned_var:
            return LoweredArgConvention.pack_owned_mem
        return LoweredArgConvention.pack_imm_mem
    if conv == ArgConvention.mut:
        return LoweredArgConvention.mut_mem
    if conv == ArgConvention.out:
        return LoweredArgConvention.by_ref_result
    if conv == ArgConvention.deinit_arg:
        return LoweredArgConvention.deinit_mem
    if conv == ArgConvention.owned_var:
        return LoweredArgConvention.owned_mem
    if conv == ArgConvention.ref_arg:
        var ct = _canon_type_m5(dm.arenas.types, tid)
        if ct.is_valid():
            if case .ref_type(_, oid, _) = dm.arenas.types.get(ct).kind:
                if oid.is_valid() and Int(oid.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    if (
                        dm.arenas.origins.mutability_of(oid)
                        == OriginMutability.mut()
                    ):
                        return LoweredArgConvention.mut_ref
        return LoweredArgConvention.ref_param
    # `imm` / `read`: register-passable values pass by `imm_reg` (`07` §3.1)
    if is_register_passable(tid, dm) == TriBool.yes:
        return LoweredArgConvention.imm_reg
    return LoweredArgConvention.imm_mem


# ============================================================================
# Declaration- & Type-Level Origin Safety Checks (`07` §2.2, §3, §4.4, §5.1)
# ============================================================================


def _field_has_legacy_any_origin_attr(
    field_decl: DeclId, parent_decl: DeclId, dm: DeclMaterializer
) -> Bool:
    if dm.arenas.decls.has_signature(field_decl):
        if dm.arenas.decls.get_signature(
            field_decl
        ).allow_legacy_any_origin_fields:
            return True
    if dm.arenas.decls.is_valid_id(
        parent_decl
    ) and dm.arenas.decls.has_signature(parent_decl):
        if dm.arenas.decls.get_signature(
            parent_decl
        ).allow_legacy_any_origin_fields:
            return True
    # Check AST decorators directly attached to `var` field stmt if present
    if case .some(aref) = dm.decl_ast_ref.find(field_decl):
        if dm.files.has_file(aref[0]):
            var ai = dm.files.entries[Int(aref[0].raw)].ast_idx
            if ai != 0xFFFF_FFFF and Int(ai) < len(dm.files.asts):
                var sk = dm.files.asts[Int(ai)].get_stmt(aref[1]).kind
                if case .var_decl(decs, _, _, _, _) = sk:
                    var dv = dm.files.asts[Int(ai)].view_expr_ids(decs)
                    for i in range(len(dv)):
                        var du = dm.files.asts[Int(ai)].unwrap_parens(dv[i])
                        if du.is_valid():
                            if case .decl_ref(dsym, _) = (
                                dm.files.asts[Int(ai)].get_expr(du).kind
                            ):
                                if (
                                    dm.arenas.interner.resolve_ref(dsym)
                                    == "__allow_legacy_any_origin_fields"
                                ):
                                    return True
    return False


def check_any_origin_fields(
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    source_file_decls: List[DeclId],
    phase3: Phase3Summary,
):
    """Emits `E-ANY-ORIGIN-FIELD` on `.mojo_source` struct/enum/union `field_decl`s ONLY (R5).
    """
    var work = List[DeclId]()
    for fi in range(len(source_file_decls)):
        work.append(source_file_decls[fi])
    var seen = Set[DeclId]()
    while len(work) > 0:
        var d = work.pop()
        if not dm.arenas.decls.is_valid_id(d) or d in seen:
            continue
        seen.add(d)
        var e = dm.arenas.decls.get_entry(d).copy()
        if (
            e.source_kind != DeclOriginSource.mojo_source
            or e.is_erroneous
            or d in phase3.typed_info.poisoned_decls
        ):
            continue
        if (
            e.kind == DeclKind.struct_decl
            or e.kind == DeclKind.enum_decl
            or e.kind == DeclKind.union_decl
        ):
            if dm.arenas.decls.has_body(d):
                var ch = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_body(d).child_decls
                )
                var children = List[DeclId](capacity=len(ch))
                for ci in range(len(ch)):
                    children.append(ch[ci])
                for ci in range(len(children)):
                    var cd = children[ci]
                    if not dm.arenas.decls.is_valid_id(cd):
                        continue
                    var ce = dm.arenas.decls.get_entry(cd).copy()
                    if (
                        ce.source_kind != DeclOriginSource.mojo_source
                        or ce.is_erroneous
                        or cd in phase3.typed_info.poisoned_decls
                    ):
                        continue
                    if ce.kind == DeclKind.field_decl:
                        if _field_has_legacy_any_origin_attr(cd, d, dm):
                            continue
                        if dm.arenas.decls.has_signature(cd):
                            var ftid = dm.arenas.decls.get_signature(cd).type_id
                            var ft_is_thin_fn = False
                            var ft_c = _canon_type_m5(dm.arenas.types, ftid)
                            if ft_c.is_valid() and Int(ft_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .fn_type(_, _, _, f_midx) = (
                                    dm.arenas.types.get(ft_c).kind
                                ):
                                    if dm.arenas.types.has_fn_metadata(f_midx):
                                        ft_is_thin_fn = (
                                            dm.arenas.types.fn_metadata(
                                                f_midx
                                            ).is_thin
                                        )
                            if not ft_is_thin_fn and type_has_any_origin(
                                ftid, dm
                            ):
                                _ = diag.emit(
                                    "E-ANY-ORIGIN-FIELD",
                                    ce.span,
                                    (
                                        "struct fields cannot expose AnyOrigin"
                                        " in their type"
                                    ),
                                )
                    elif (
                        ce.kind == DeclKind.struct_decl
                        or ce.kind == DeclKind.enum_decl
                        or ce.kind == DeclKind.union_decl
                    ):
                        work.append(cd)
        elif (
            e.kind == DeclKind.file_module_decl
            or e.kind == DeclKind.module_decl
            or e.kind == DeclKind.package_decl
        ):
            if dm.arenas.decls.has_body(d):
                var ch = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_body(d).child_decls
                )
                for ci in range(len(ch)):
                    work.append(ch[ci])


def _find_hidden_interior_origin(
    oid: OriginId, origins: OriginArena
) -> Optional[OriginId]:
    """Returns the first non-static `OriginNode.interior_origin` inside `oid`.
    """
    if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return None
    var work: List[OriginId] = [oid]
    var seen = Set[OriginId]()
    while len(work) > 0:
        var cur = work.pop()
        if (
            not cur.is_valid()
            or Int(cur.raw) >= Int(origins.count())
            or cur in seen
        ):
            continue
        seen.add(cur)
        match origins.get(cur):
            case .interior_origin(base_o, _, _):
                # Allow interior origins rooted strictly on a static origin.
                var b = base_o
                var is_static = False
                for _ in range(16):
                    if not b.is_valid() or Int(b.raw) >= Int(origins.count()):
                        break
                    match origins.get(b):
                        case .static_origin(_):
                            is_static = True
                            break
                        case .origin_mut_cast(_, inner_b):
                            b = inner_b
                        case .origin_field(fb, _, _, _):
                            b = fb
                        case .origin_element(eb, _, _):
                            b = eb
                        case .interior_origin(ib, _, _):
                            b = ib
                        case _:
                            break
                if not is_static:
                    return cur
            case .origin_mut_cast(_, inner):
                work.append(inner)
            case .origin_field(base, _, _, _):
                work.append(base)
            case .origin_element(base, _, _):
                work.append(base)
            case .origin_subtree(base, _):
                work.append(base)
            case .origin_union(span, _):
                var ops = origins.snapshot_union_ids(span)
                for i in range(len(ops)):
                    work.append(ops[i])
            case _:
                pass
    return None


def _expr_mentions_interior_origin_syntax(
    ast: FileAstArena, expr: ExprId, interner: StringInterner
) -> Bool:
    """Fallback AST scan for `_get_owned_interior` / `_InteriorOrigin` inside a struct field type.
    """
    if not expr.is_valid():
        return False
    var work: List[ExprId] = [expr]
    var steps = 0
    while len(work) > 0 and steps < 256:
        steps += 1
        var cur = ast.unwrap_parens(work.pop())
        if not cur.is_valid():
            continue
        match ast.get_expr(cur).kind:
            case .attr_ref(base, msym, _):
                var mn = interner.resolve_ref(msym)
                if mn == "_get_owned_interior" or mn == "_InteriorOrigin":
                    return True
                work.append(base)
            case .subscript(base, asp):
                work.append(base)
                var av = ast.view_call_args(asp)
                for i in range(len(av)):
                    work.append(av[i].value)
            case .call(callee, asp):
                work.append(callee)
                var av = ast.view_call_args(asp)
                for i in range(len(av)):
                    work.append(av[i].value)
            case .tuple_lit(esp) | .list_lit(esp):
                var ev = ast.view_expr_ids(esp)
                for i in range(len(ev)):
                    work.append(ev[i])
            case .binary_op(_, l, r):
                work.append(l)
                work.append(r)
            case .unary_op(_, inner):
                work.append(inner)
            case .if_else(t, c, e):
                work.append(t)
                work.append(c)
                work.append(e)
            case _:
                pass
    return False


def check_interior_origin_fields(
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    source_file_decls: List[DeclId],
    phase3: Phase3Summary,
    mut scratch: Phase5Scratch,
):
    """Forbids a `.mojo_source` struct field from naming an interior origin not named
    by the struct's own type (Mojo 1.3.0 / `CheckLifetimes.cpp:2568`).
    """
    var work = List[DeclId]()
    for fi in range(len(source_file_decls)):
        work.append(source_file_decls[fi])
    var seen = Set[DeclId]()
    while len(work) > 0:
        var d = work.pop()
        if not dm.arenas.decls.is_valid_id(d) or d in seen:
            continue
        seen.add(d)
        var e = dm.arenas.decls.get_entry(d).copy()
        if (
            e.source_kind != DeclOriginSource.mojo_source
            or e.is_erroneous
            or d in phase3.typed_info.poisoned_decls
        ):
            continue
        if (
            e.kind == DeclKind.struct_decl
            or e.kind == DeclKind.enum_decl
            or e.kind == DeclKind.union_decl
        ):
            if dm.arenas.decls.has_body(d):
                var ch = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_body(d).child_decls
                )
                var children = List[DeclId](capacity=len(ch))
                for ci in range(len(ch)):
                    children.append(ch[ci])
                for ci in range(len(children)):
                    var cd = children[ci]
                    if not dm.arenas.decls.is_valid_id(cd):
                        continue
                    var ce = dm.arenas.decls.get_entry(cd).copy()
                    if (
                        ce.source_kind != DeclOriginSource.mojo_source
                        or ce.is_erroneous
                        or cd in phase3.typed_info.poisoned_decls
                    ):
                        continue
                    if ce.kind == DeclKind.field_decl:
                        var emitted_field = False
                        if dm.arenas.decls.has_signature(cd):
                            var ftid = dm.arenas.decls.get_signature(cd).type_id
                            var embs = collect_embedded_origins(
                                ftid, dm, scratch.origins
                            )
                            for ei in range(len(embs)):
                                if case .some(bad_io) = (
                                    _find_hidden_interior_origin(
                                        embs[ei], scratch.origins
                                    )
                                ):
                                    _ = diag.emit(
                                        "E-HIDDEN-INTERIOR-ORIGIN-FIELD",
                                        ce.span,
                                        "interior origin '"
                                        + format_origin_in(
                                            bad_io, scratch.origins, dm
                                        )
                                        + "' in a field type must also be in"
                                        " the type of its struct",
                                    )
                                    emitted_field = True
                                    break
                        if not emitted_field:
                            if case .some(aref) = dm.decl_ast_ref.find(cd):
                                if dm.files.has_file(aref[0]):
                                    var ai = dm.files.entries[
                                        Int(aref[0].raw)
                                    ].ast_idx
                                    if ai != 0xFFFF_FFFF and Int(ai) < len(
                                        dm.files.asts
                                    ):
                                        var sk = (
                                            dm.files.asts[Int(ai)]
                                            .get_stmt(aref[1])
                                            .kind
                                        )
                                        if case .var_decl(
                                            _, _, type_ann, _, _
                                        ) = sk:
                                            if _expr_mentions_interior_origin_syntax(
                                                dm.files.asts[Int(ai)],
                                                type_ann,
                                                dm.arenas.interner,
                                            ):
                                                _ = diag.emit(
                                                    "E-HIDDEN-INTERIOR-ORIGIN-FIELD",
                                                    ce.span,
                                                    (
                                                        "interior origin in a"
                                                        " field type must also"
                                                        " be in the type of its"
                                                        " struct"
                                                    ),
                                                )
                    elif (
                        ce.kind == DeclKind.struct_decl
                        or ce.kind == DeclKind.enum_decl
                        or ce.kind == DeclKind.union_decl
                    ):
                        work.append(cd)
        elif (
            e.kind == DeclKind.file_module_decl
            or e.kind == DeclKind.module_decl
            or e.kind == DeclKind.package_decl
        ):
            if dm.arenas.decls.has_body(d):
                var ch = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_body(d).child_decls
                )
                for ci in range(len(ch)):
                    work.append(ch[ci])


def _fn_or_ancestor_allows_legacy_any_origin(
    fn_decl: DeclId, dm: DeclMaterializer
) -> Bool:
    var cur = fn_decl
    for _ in range(16):
        if not dm.arenas.decls.is_valid_id(cur):
            break
        if dm.arenas.decls.has_signature(cur):
            var sig = dm.arenas.decls.get_signature(cur).copy()
            if sig.allow_legacy_any_origin_fields:
                return True
            var ft = _canon_type_m5(dm.arenas.types, sig.type_id)
            if ft.is_valid():
                if case .fn_type(_, _, _, midx) = dm.arenas.types.get(ft).kind:
                    if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
                        if dm.arenas.types.fn_metadata(
                            midx
                        ).allow_legacy_any_origin_fields:
                            return True
        cur = dm.arenas.decls.get_entry(cur).parent_decl
    return False


def check_any_origin_captures(
    dm: DeclMaterializer, mut diag: DiagnosticEngine, phase3: Phase3Summary
):
    """Emits `W-ANY-ORIGIN-CAPTURE` (+ note) on closure captures exposing `AnyOrigin`.
    """
    for kv in phase3.typed_info.closure_captures.items():
        var fn_d = kv.key
        if not dm.arenas.decls.is_valid_id(fn_d):
            continue
        var fe = dm.arenas.decls.get_entry(fn_d).copy()
        if fe.source_kind != DeclOriginSource.mojo_source or fe.is_erroneous:
            continue
        if _fn_or_ancestor_allows_legacy_any_origin(fn_d, dm):
            continue
        for ci in range(len(kv.value)):
            var cap = kv.value[ci].copy()
            var type_has_any = cap.type_id.is_valid() and type_has_any_origin(
                cap.type_id, dm
            )
            var orig_has_any = cap.origin.is_valid() and origin_has_any_origin(
                cap.origin, dm
            )
            if type_has_any or orig_has_any:
                var cname = String(
                    dm.arenas.interner.resolve_ref(cap.name_sym)
                ) if cap.name_sym != 0 else String("<capture>")
                var tname = format_type_short(
                    cap.type_id, dm
                ) if type_has_any else (
                    "ref["
                    + format_origin(cap.origin, dm)
                    + "] "
                    + format_type_short(cap.type_id, dm)
                )
                var did = diag.emit(
                    "W-ANY-ORIGIN-CAPTURE",
                    cap.span if cap.span.file.is_valid() else fe.span,
                    "capture '"
                    + cname
                    + "' of type "
                    + tname
                    + " has AnyOrigin, which the closure does not track; the"
                    + " value it refers to can be destroyed before the closure"
                    + " runs",
                    DiagnosticSeverity.warning,
                )
                diag.add_note(
                    did,
                    fe.span,
                    (
                        "use a concrete origin parameter instead of AnyOrigin,"
                        " or annotate with '@__allow_legacy_any_origin_fields'"
                        " to suppress"
                    ),
                )
    for kv in phase3.typed_info.lambda_captures.items():
        var enc_fn = phase3.typed_info.lambda_enclosing_fn.find(kv.key).or_else(
            DeclId.INVALID
        )
        if dm.arenas.decls.is_valid_id(enc_fn):
            if dm.arenas.decls.get_entry(enc_fn).is_erroneous:
                continue
            if _fn_or_ancestor_allows_legacy_any_origin(enc_fn, dm):
                continue
        for ci in range(len(kv.value)):
            var cap = kv.value[ci].copy()
            var type_has_any = cap.type_id.is_valid() and type_has_any_origin(
                cap.type_id, dm
            )
            var orig_has_any = cap.origin.is_valid() and origin_has_any_origin(
                cap.origin, dm
            )
            if type_has_any or orig_has_any:
                var cname = String(
                    dm.arenas.interner.resolve_ref(cap.name_sym)
                ) if cap.name_sym != 0 else String("<capture>")
                var tname = format_type_short(
                    cap.type_id, dm
                ) if type_has_any else (
                    "ref["
                    + format_origin(cap.origin, dm)
                    + "] "
                    + format_type_short(cap.type_id, dm)
                )
                var did = diag.emit(
                    "W-ANY-ORIGIN-CAPTURE",
                    cap.span,
                    "capture '"
                    + cname
                    + "' of type "
                    + tname
                    + " has AnyOrigin, which the closure does not track; the"
                    + " value it refers to can be destroyed before the closure"
                    + " runs",
                    DiagnosticSeverity.warning,
                )
                diag.add_note(
                    did,
                    cap.span,
                    "use a concrete origin parameter instead of AnyOrigin",
                )


def check_unsafe_ref_conversions(
    dm: DeclMaterializer,
    origins: OriginArena,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    strict_origins: Bool,
    extra_sites: List[UnsafeRefConvSite] = List[UnsafeRefConvSite](),
):
    """Emits `W-UNSAFE-ORIGIN-ERASURE` & `W-COMPTIME-STATIC-COERCION` (elevated under `--strict-origins`).
    """
    var sev = (
        DiagnosticSeverity.error if strict_origins else DiagnosticSeverity.warning
    )
    var seen = Set[Tuple[UInt32, UInt32, UInt32, UInt8]]()
    var all_sites = List[UnsafeRefConvSite](
        capacity=len(phase3.typed_info.unsafe_ref_conversions)
        + len(extra_sites)
    )
    for i in range(len(phase3.typed_info.unsafe_ref_conversions)):
        all_sites.append(phase3.typed_info.unsafe_ref_conversions[i].copy())
    for i in range(len(extra_sites)):
        all_sites.append(extra_sites[i].copy())
    for i in range(len(all_sites)):
        var site = all_sites[i].copy()
        var key = (
            site.span.file.raw,
            site.span.start_byte,
            site.span.end_byte,
            site.kind,
        )
        if key in seen:
            continue
        seen.add(key)
        if site.kind == 1:
            _ = diag.emit(
                "W-UNSAFE-ORIGIN-ERASURE",
                site.span,
                "implicit conversion from 'AnyOrigin' to concrete origin '"
                + format_origin_in(site.to_origin, origins, dm)
                + "' disables lifetime extension",
                sev,
            )
        elif site.kind == 2:
            _ = diag.emit(
                "W-COMPTIME-STATIC-COERCION",
                site.span,
                (
                    "implicit conversion from 'ComptimeOrigin' to"
                    " 'ImmStaticOrigin' requires materialization"
                ),
                sev,
            )


def _collect_origin_param_decl_refs(
    oid: OriginId, origins: OriginArena, mut out: List[DeclId]
):
    """Iteratively collects all `OriginNode.param_decl_ref(d, _)` decls inside `oid`.
    """
    var n_o = Int(origins.count())
    var stack: List[OriginId] = [oid]
    var seen = Set[OriginId]()
    while len(stack) > 0:
        var cur = stack.pop()
        if not cur.is_valid() or Int(cur.raw) >= n_o or cur in seen:
            continue
        seen.add(cur)
        match origins.get(cur):
            case .param_decl_ref(d, _):
                out.append(d)
            case .origin_mut_cast(_, inner):
                stack.append(inner)
            case .origin_subtree(b, _):
                stack.append(b)
            case .origin_field(b, _, _, _):
                stack.append(b)
            case .origin_element(b, _, _):
                stack.append(b)
            case .interior_origin(b, _, _):
                stack.append(b)
            case .origin_union(span, _):
                var ops = origins.snapshot_union_ids(span)
                for i in range(len(ops)):
                    stack.append(ops[i])
            case _:
                pass


def origin_has_element(origins: OriginArena, oid_in: OriginId) -> Bool:
    """True if `oid_in` contains an `OriginNode.origin_element` projection."""
    var cur = oid_in
    var steps = 0
    while steps < 64 and cur.is_valid() and Int(cur.raw) < Int(origins.count()):
        steps += 1
        cur = origins.strip_mut_cast(cur)
        if not cur.is_valid() or Int(cur.raw) >= Int(origins.count()):
            return False
        match origins.get(cur):
            case .origin_element(_, _, _):
                return True
            case .origin_field(b, _, _, _) | .interior_origin(
                b, _, _
            ) | .origin_subtree(b, _):
                cur = b
            case _:
                return False
    return False


def _extract_element_int_const(
    pe: ParamExprId,
    expr_store: ParamExprStore,
    eval_ctx: EvalContext,
) -> Optional[Int64]:
    """Extracts a concrete integer index from `pe` (direct literal, `Int`
    struct wrapper, `WhereAssumptionSet` eq witness, or singleton interval)."""
    var cur = pe
    for _ in range(6):
        if not cur.is_valid() or Int(cur.raw) >= len(expr_store.nodes):
            return None
        match expr_store.nodes[Int(cur.raw)]:
            case .value(.int_val(iv, _)):
                return iv
            case .value(.symbolic_param_expr(inner)):
                cur = inner
                continue
            case .value(.struct_val(_, fsp)):
                if fsp.count == 1:
                    var flds = expr_store._snapshot_args(fsp)
                    if len(flds) == 1:
                        cur = flds[0]
                        continue
                break
            case _:
                break
    if eval_ctx.assumptions.has_assumptions():
        if case .some(cw) = eval_ctx.assumptions.get_eq_const_witness(cur):
            if case .int_val(iv, _) = cw:
                return iv
        var iv_b = compute_expr_interval(cur, eval_ctx, expr_store)
        if iv_b.has_lo and iv_b.has_hi and iv_b.lo == iv_b.hi:
            return iv_b.lo
    return None


def element_indices_proven_disjoint(
    idx_l: ParamExprId,
    idx_r: ParamExprId,
    expr_store: ParamExprStore,
    type_arena: TypeArena,
    origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut eval_ctx: EvalContext,
) -> Bool:
    """True strictly when `idx_l` and `idx_r` are proven distinct (`!=`),
    either as distinct concrete integers or via `WhereAssumptionSet` (`i != j`,
    `i < j`, `i > 0`, affine `i` vs `i + 1`, etc.). Conservative `False` otherwise.
    """
    if not idx_l.is_valid() or not idx_r.is_valid() or idx_l == idx_r:
        return False
    var lv_opt = _extract_element_int_const(idx_l, expr_store, eval_ctx)
    var rv_opt = _extract_element_int_const(idx_r, expr_store, eval_ctx)
    if lv_opt and rv_opt:
        return lv_opt.value() != rv_opt.value()
    if eval_ctx.assumptions.has_assumptions():
        if eval_ctx.assumptions.is_negated_identical(idx_l, idx_r):
            return True
        if eval_ctx.assumptions.are_identical_under_assumptions(idx_l, idx_r):
            return False
    var verdict = prove_ne_const(
        eval_ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        idx_l,
        idx_r,
    )
    return verdict == TriBool.yes


def element_origins_may_overlap(
    origins: OriginArena,
    expr_store: ParamExprStore,
    type_arena: TypeArena,
    trait_arena: TraitRefArena,
    mut eval_ctx: EvalContext,
    lhs_in: OriginId,
    rhs_in: OriginId,
) -> Bool:
    """Returns `True` if two single-path origins with `origin_element`
    projections may alias overlapping memory (`OriginTrackable.cpp:131`,
    extended with `WhereAssumptionSet` symbolic inequality proofs).
    """
    var lhs_rev = List[Tuple[UInt8, UInt32]]()
    var rhs_rev = List[Tuple[UInt8, UInt32]]()
    var rl = origins.strip_mut_cast(lhs_in)
    var steps_l = 0
    while steps_l < 64 and rl.is_valid() and Int(rl.raw) < Int(origins.count()):
        steps_l += 1
        match origins.get(rl):
            case .origin_field(b, fsym, _, _):
                lhs_rev.append((UInt8(0), fsym))
                rl = origins.strip_mut_cast(b)
            case .origin_element(b, idx_pe, _):
                lhs_rev.append((UInt8(1), idx_pe.raw))
                rl = origins.strip_mut_cast(b)
            case .interior_origin(b, tsym, _):
                lhs_rev.append((UInt8(2), tsym))
                rl = origins.strip_mut_cast(b)
            case .origin_subtree(b, _):
                lhs_rev.append((UInt8(3), UInt32(0)))
                rl = origins.strip_mut_cast(b)
            case _:
                break
    var rr = origins.strip_mut_cast(rhs_in)
    var steps_r = 0
    while steps_r < 64 and rr.is_valid() and Int(rr.raw) < Int(origins.count()):
        steps_r += 1
        match origins.get(rr):
            case .origin_field(b, fsym, _, _):
                rhs_rev.append((UInt8(0), fsym))
                rr = origins.strip_mut_cast(b)
            case .origin_element(b, idx_pe, _):
                rhs_rev.append((UInt8(1), idx_pe.raw))
                rr = origins.strip_mut_cast(b)
            case .interior_origin(b, tsym, _):
                rhs_rev.append((UInt8(2), tsym))
                rr = origins.strip_mut_cast(b)
            case .origin_subtree(b, _):
                rhs_rev.append((UInt8(3), UInt32(0)))
                rr = origins.strip_mut_cast(b)
            case _:
                break
    if not origins._same_origin_modulo_mutability(rl, rr):
        return False
    var nl = len(lhs_rev)
    var nr = len(rhs_rev)
    var n_cmp = min(nl, nr)
    for k in range(n_cmp):
        var lp = lhs_rev[nl - 1 - k]
        var rp = rhs_rev[nr - 1 - k]
        if lp[0] == 3 or rp[0] == 3:
            return True
        if lp[0] != rp[0]:
            return True
        if lp[0] == 0 or lp[0] == 2:
            if lp[1] != rp[1]:
                return False
        elif lp[0] == 1:
            if element_indices_proven_disjoint(
                ParamExprId(lp[1]),
                ParamExprId(rp[1]),
                expr_store,
                type_arena,
                origins,
                trait_arena,
                eval_ctx,
            ):
                return False
    return True


def element_origin_may_invalidate_base(
    origins: OriginArena,
    expr_store: ParamExprStore,
    type_arena: TypeArena,
    trait_arena: TraitRefArena,
    mut eval_ctx: EvalContext,
    mut_origin: OriginId,
    target_base: OriginId,
) -> Bool:
    """Returns `True` iff mutating `mut_origin` may invalidate an interior
    rooted at `target_base` (i.e. `mut_origin` may overlap `target_base` or an
    ancestor of `target_base`, NEVER when `mut_origin` is a strict descendant
    like `target_base["__interior__"]` or `target_base.field`)."""
    var mut_rev = List[Tuple[UInt8, UInt32]]()
    var tgt_rev = List[Tuple[UInt8, UInt32]]()
    var rl = origins.strip_mut_cast(mut_origin)
    var steps_l = 0
    while steps_l < 64 and rl.is_valid() and Int(rl.raw) < Int(origins.count()):
        steps_l += 1
        match origins.get(rl):
            case .origin_field(b, fsym, _, _):
                mut_rev.append((UInt8(0), fsym))
                rl = origins.strip_mut_cast(b)
            case .origin_element(b, idx_pe, _):
                mut_rev.append((UInt8(1), idx_pe.raw))
                rl = origins.strip_mut_cast(b)
            case .interior_origin(b, tsym, _):
                mut_rev.append((UInt8(2), tsym))
                rl = origins.strip_mut_cast(b)
            case .origin_subtree(b, _):
                mut_rev.append((UInt8(3), UInt32(0)))
                rl = origins.strip_mut_cast(b)
            case _:
                break
    var rr = origins.strip_mut_cast(target_base)
    var steps_r = 0
    while steps_r < 64 and rr.is_valid() and Int(rr.raw) < Int(origins.count()):
        steps_r += 1
        match origins.get(rr):
            case .origin_field(b, fsym, _, _):
                tgt_rev.append((UInt8(0), fsym))
                rr = origins.strip_mut_cast(b)
            case .origin_element(b, idx_pe, _):
                tgt_rev.append((UInt8(1), idx_pe.raw))
                rr = origins.strip_mut_cast(b)
            case .interior_origin(b, tsym, _):
                tgt_rev.append((UInt8(2), tsym))
                rr = origins.strip_mut_cast(b)
            case .origin_subtree(b, _):
                tgt_rev.append((UInt8(3), UInt32(0)))
                rr = origins.strip_mut_cast(b)
            case _:
                break
    if not origins._same_origin_modulo_mutability(rl, rr):
        return False
    var nl = len(mut_rev)
    var nr = len(tgt_rev)
    var n_cmp = min(nl, nr)
    for k in range(n_cmp):
        var lp = mut_rev[nl - 1 - k]
        var rp = tgt_rev[nr - 1 - k]
        if lp[0] == 3 or rp[0] == 3:
            return True
        if lp[0] != rp[0]:
            return True
        if lp[0] == 0 or lp[0] == 2:
            if lp[1] != rp[1]:
                return False
        elif lp[0] == 1:
            if element_indices_proven_disjoint(
                ParamExprId(lp[1]),
                ParamExprId(rp[1]),
                expr_store,
                type_arena,
                origins,
                trait_arena,
                eval_ctx,
            ):
                return False
    if nl > nr:
        return False
    return True


def install_fn_where_assumptions_phase5(
    fn_decl: DeclId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
):
    """Pure read-only installation of `fn_decl` + enclosing nominal `where`
    constraints into `eval_ctx.assumptions`, backed by `sealed.fn_assumption_specs`
    with a read-only `find_interned` fallback when called unsealed.
    """
    if not dm.arenas.decls.is_valid_id(fn_decl):
        return
    if sealed.apply_fn_assumptions(fn_decl, dm, eval_ctx):
        return
    var idx_tid = sealed.mlir_index_tid if sealed.mlir_index_tid.is_valid() else dm.arenas.types.find_interned(
        TypeKind.mlir_index_type()
    )
    var decls_to_scan = List[DeclId]()
    var pdecl = dm.arenas.decls.get_entry(fn_decl).parent_decl
    if dm.arenas.decls.is_valid_id(pdecl) and dm.arenas.decls.has_signature(
        pdecl
    ):
        decls_to_scan.append(pdecl)
    if dm.arenas.decls.has_signature(fn_decl):
        decls_to_scan.append(fn_decl)

    for di in range(len(decls_to_scan)):
        var d = decls_to_scan[di]
        var pds = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(d).param_decls
        )
        var pd_list = List[DeclId](capacity=len(pds))
        for pi in range(len(pds)):
            pd_list.append(pds[pi])
        for pi in range(len(pd_list)):
            var pd = pd_list[pi]
            if not dm.arenas.decls.is_valid_id(pd):
                continue
            var sig_t = dm.arenas.decls.get_signature(
                pd
            ).type_id if dm.arenas.decls.has_signature(pd) else TypeId.INVALID
            var pe_idx = dm.arenas.param_exprs.find_interned(
                ParamExprNode.param_decl_ref(pd, idx_tid)
            ) if idx_tid.is_valid() else ParamExprId.INVALID
            var pe_inv = dm.arenas.param_exprs.find_interned(
                ParamExprNode.param_decl_ref(pd, TypeId.INVALID)
            )
            var pe_sig = (
                dm.arenas.param_exprs.find_interned(
                    ParamExprNode.param_decl_ref(pd, sig_t)
                ) if sig_t.is_valid()
                and sig_t != idx_tid else ParamExprId.INVALID
            )
            if pe_sig.is_valid() and pe_idx.is_valid():
                eval_ctx.assumptions.union_eq_in(
                    dm.arenas.param_exprs, pe_sig, pe_idx
                )
            if pe_sig.is_valid() and pe_inv.is_valid():
                eval_ctx.assumptions.union_eq_in(
                    dm.arenas.param_exprs, pe_sig, pe_inv
                )
            elif pe_idx.is_valid() and pe_inv.is_valid():
                eval_ctx.assumptions.union_eq_in(
                    dm.arenas.param_exprs, pe_idx, pe_inv
                )
            if d == fn_decl:
                var anchor = pe_idx if pe_idx.is_valid() else (
                    pe_sig if pe_sig.is_valid() else pe_inv
                )
                if anchor.is_valid():
                    if idx_tid.is_valid():
                        var pir_idx = dm.arenas.param_exprs.find_interned(
                            ParamExprNode.param_index_ref(
                                0, UInt16(pi), idx_tid
                            )
                        )
                        if pir_idx.is_valid():
                            eval_ctx.assumptions.union_eq_in(
                                dm.arenas.param_exprs, anchor, pir_idx
                            )
                    if sig_t.is_valid() and sig_t != idx_tid:
                        var pir_sig = dm.arenas.param_exprs.find_interned(
                            ParamExprNode.param_index_ref(0, UInt16(pi), sig_t)
                        )
                        if pir_sig.is_valid():
                            eval_ctx.assumptions.union_eq_in(
                                dm.arenas.param_exprs, anchor, pir_sig
                            )
        var wcs = dm.arenas.decls.constraints_view(
            dm.arenas.decls.get_signature(d).where_constraints
        )
        var props = List[ParamExprId](capacity=len(wcs))
        for wi in range(len(wcs)):
            if dm.arenas.constraints.is_valid_id(wcs[wi]):
                props.append(dm.arenas.constraints.get(wcs[wi]).proposition)
        for wi in range(len(props)):
            eval_ctx.assumptions.push_cond_assumptions(
                props[wi], dm.arenas.param_exprs, dm.arenas.traits, False
            )


def check_reg_passable_origin_returns(
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    source_file_decls: List[DeclId],
    phase3: Phase3Summary,
    mut scratch: Phase5Scratch,
):
    """Emits `E-REG-PASSABLE-ORIGIN-RET` on `.mojo_source` `fn_decl`s returning `origin_of(arg)`
    for a non-`ref` runtime argument whose type has or might expand to a `RegisterPassable` type (R6).
    """
    var work = List[DeclId]()
    for fi in range(len(source_file_decls)):
        work.append(source_file_decls[fi])
    var seen = Set[DeclId]()
    while len(work) > 0:
        var d = work.pop()
        if not dm.arenas.decls.is_valid_id(d) or d in seen:
            continue
        seen.add(d)
        var e = dm.arenas.decls.get_entry(d).copy()
        if (
            e.source_kind != DeclOriginSource.mojo_source
            or e.is_erroneous
            or d in phase3.typed_info.poisoned_decls
        ):
            continue
        if dm.arenas.decls.has_body(d):
            var ch = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_body(d).child_decls
            )
            for ci in range(len(ch)):
                work.append(ch[ci])
        if e.kind != DeclKind.fn_decl or not dm.arenas.decls.has_signature(d):
            continue
        var fn_tid = _canon_type_m5(
            dm.arenas.types, dm.arenas.decls.get_signature(d).type_id
        )
        if not fn_tid.is_valid():
            continue
        if case .generator_type(_, gb, _) = dm.arenas.types.get(fn_tid).kind:
            fn_tid = _canon_type_m5(dm.arenas.types, gb)
        if not fn_tid.is_valid():
            continue
        if case .fn_type(_, _, ret_tid, _) = dm.arenas.types.get(fn_tid).kind:
            var ret_origins = collect_embedded_origins(
                ret_tid, dm, scratch.origins
            )
            if len(ret_origins) == 0:
                continue
            var referenced_decls = List[DeclId]()
            for ri in range(len(ret_origins)):
                _collect_origin_param_decl_refs(
                    ret_origins[ri], scratch.origins, referenced_decls
                )
            var reported_args = Set[DeclId]()
            for rdi in range(len(referenced_decls)):
                var arg_d = referenced_decls[rdi]
                if arg_d in reported_args or not dm.arenas.decls.is_valid_id(
                    arg_d
                ):
                    continue
                var ae = dm.arenas.decls.get_entry(arg_d).copy()
                # R6: MUST be a runtime argument (`var_decl` with `parent_decl == d`),
                # NEVER a struct/fn `param_decl` like `self.origin` on `View`!
                if ae.kind != DeclKind.var_decl or ae.parent_decl != d:
                    continue
                if case .some(conv) = dm.fn_arg_convs.find(arg_d):
                    # R6: NEVER fire on `ref` args or `out` (`out self`) args!
                    if (
                        conv == ArgConvention.ref_arg
                        or conv == ArgConvention.out
                    ):
                        continue
                    var arg_tid = TypeId.INVALID
                    if case .some(
                        blist
                    ) = phase3.typed_info.fn_local_bindings.find(d):
                        for bi in range(len(blist)):
                            if (
                                blist[bi].decl_id == arg_d
                                and blist[bi].type_id.is_valid()
                            ):
                                arg_tid = blist[bi].type_id
                                break
                    if not arg_tid.is_valid() and dm.arenas.decls.has_signature(
                        arg_d
                    ):
                        arg_tid = dm.arenas.decls.get_signature(arg_d).type_id
                    if (
                        not arg_tid.is_valid()
                        or arg_tid == dm.arenas.types.find_type_type()
                    ):
                        continue
                    var rp = is_register_passable(arg_tid, dm)
                    if rp != TriBool.no:
                        reported_args.add(arg_d)
                        var aname = String(
                            dm.arenas.interner.resolve_ref(ae.name_sym)
                        ) if ae.name_sym != 0 else String("arg")
                        var tname = format_type_short(arg_tid, dm)
                        var verb = (
                            "has" if rp == TriBool.yes else "might expand to a"
                        )
                        var hint = String("")
                        if conv == ArgConvention.mut:
                            hint = (
                                "; use a 'ref' argument with a MutOrigin"
                                " instead"
                            )
                        elif conv == ArgConvention.imm:
                            hint = (
                                "; use a 'ref' argument with an ImmOrigin"
                                " instead"
                            )
                        _ = diag.emit(
                            "E-REG-PASSABLE-ORIGIN-RET",
                            ae.span if ae.span.file.is_valid() else e.span,
                            "cannot return '"
                            + aname
                            + "'s origin, because it "
                            + verb
                            + " RegisterPassable type '"
                            + tname
                            + "'"
                            + hint,
                        )


def _param_decl_origin_mutability(
    sd: DeclId,
    pd: DeclId,
    dm: DeclMaterializer,
) -> Optional[OriginMutability]:
    """Determines whether struct parameter `pd` of `sd` is an origin parameter
    and returns its declared `OriginMutability` (`imm`, `mut`, or `parametric`),
    or `None` if `pd` is not an origin parameter.
    """
    if not dm.arenas.decls.is_valid_id(pd):
        return None
    if dm.arenas.decls.has_signature(pd):
        var pd_tid = dm.arenas.decls.get_signature(pd).type_id
        if case .some(om) = _origin_mut_opt(
            dm.arenas, dm.pg, dm.import_resolved_target, pd_tid
        ):
            if case .parametric(mpe) = om:
                if case .some(bv) = _pe_to_bool_opt(
                    dm.arenas, dm.pg, dm.import_resolved_target, mpe
                ):
                    return (
                        OriginMutability.mut() if bv else OriginMutability.imm()
                    )
            return om
    # Source-decl fallback when a stdlib origin alias (e.g. `o: ImmOrigin`) had
    # its Phase-2 meta-type signature collapsed to `type_type()`.
    if not dm.arenas.decls.is_valid_id(sd):
        return None
    var pd_sym = dm.arenas.decls.get_entry(pd).name_sym
    if pd_sym == 0:
        return None
    if case .some(aref) = dm.decl_ast_ref.find(sd):
        if dm.files.has_file(aref[0]):
            var ai = dm.files.entries[Int(aref[0].raw)].ast_idx
            if ai != 0xFFFF_FFFF and Int(ai) < len(dm.files.asts):
                ref tast = dm.files.asts[Int(ai)]
                if case .type_decl(td_i) = tast.get_stmt(aref[1]).kind:
                    var ast_ps = tast.view_params(
                        tast.get_type_decl(td_i).params
                    )
                    var te = ExprId.INVALID
                    for api in range(len(ast_ps)):
                        if ast_ps[api].name_sym == pd_sym:
                            te = ast_ps[api].type_expr
                            break
                    if te.is_valid():
                        var teu = tast.unwrap_parens(te)
                        if teu.is_valid():
                            if case .decl_ref(tsym, _) = (
                                tast.get_expr(teu).kind
                            ):
                                var sd_sc = dm.arenas.decls.get_entry(sd).scope
                                var hits = dm.arenas.scopes.lookup_lexical(
                                    sd_sc, tsym
                                ) if sd_sc.is_valid() else List[DeclId]()
                                if (
                                    len(hits) == 0
                                    and dm._prelude_scope.is_valid()
                                ):
                                    hits = dm.arenas.scopes.lookup_local(
                                        dm._prelude_scope, tsym
                                    )
                                for hi in range(len(hits)):
                                    var td_r = unwrap_import_decl_cached(
                                        dm.arenas.decls,
                                        dm.import_resolved_target,
                                        hits[hi],
                                    )
                                    if not dm.arenas.decls.is_valid_id(td_r):
                                        continue
                                    if dm.arenas.decls.has_body(td_r):
                                        if case .some(cv) = (
                                            dm.arenas.decls.get_body(
                                                td_r
                                            ).comptime_value
                                        ):
                                            if case .type_val(cv_tid) = cv:
                                                if case .some(
                                                    om_c
                                                ) = _origin_mut_opt(
                                                    dm.arenas,
                                                    dm.pg,
                                                    dm.import_resolved_target,
                                                    cv_tid,
                                                ):
                                                    return om_c
                                    if dm.is_std_package_decl(td_r):
                                        var tk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                                            td_r,
                                            dm.arenas.decls,
                                            dm.arenas.interner,
                                        )
                                        if tk == StdSymbolKind.imm_origin:
                                            return OriginMutability.imm()
                                        if tk == StdSymbolKind.mut_origin:
                                            return OriginMutability.mut()
                                        if tk == StdSymbolKind.origin:
                                            return OriginMutability.parametric(
                                                ParamExprId.INVALID
                                            )
    return None


def is_statically_immut_view_type(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """True when `tid` (a `struct_type` or `ref` to one) statically marks its
    embedded origin(s) read-only (`ImmSpan`, `ImmPointer`, `Span[mut=False, ...]`,
    `Pointer[mut=False, ...]`, `StaticMatrixView[mut=False, ...]`, or any struct
    with explicit `mut=False` or strictly immutable origin parameters).
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    var ct = _canon_type_m5(dm.arenas.types, tid)
    if not ct.is_valid():
        return False
    if case .ref_type(inner, _, _) = dm.arenas.types.get(ct).kind:
        ct = _canon_type_m5(dm.arenas.types, inner)
        if not ct.is_valid():
            return False
    if case .generator_type(_, gbody, _) = dm.arenas.types.get(ct).kind:
        ct = _canon_type_m5(dm.arenas.types, gbody)
        if not ct.is_valid():
            return False
    if case .struct_type(sd_raw, pspan) = dm.arenas.types.get(ct).kind:
        var sd = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, sd_raw
        )
        if dm.arenas.decls.is_valid_id(sd) and dm.is_std_package_decl(sd):
            var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            if sk == StdSymbolKind.imm_span or sk == StdSymbolKind.imm_pointer:
                return True
        var has_pds = dm.arenas.decls.is_valid_id(
            sd
        ) and dm.arenas.decls.has_signature(sd)
        var pds_span = dm.arenas.decls.get_signature(
            sd
        ).param_decls if has_pds else SliceSpan.EMPTY
        var pds = dm.arenas.decls.decl_ids_view(pds_span)
        var sd_origin_param_count = 0
        var sd_imm_origin_param_count = 0
        for pi_d in range(len(pds)):
            if case .some(om_pd) = _param_decl_origin_mutability(
                sd, pds[pi_d], dm
            ):
                sd_origin_param_count += 1
                if om_pd == OriginMutability.imm():
                    sd_imm_origin_param_count += 1
        # If the struct declares >= 1 origin parameter(s) and ALL are statically `ImmOrigin`
        # (e.g. `struct LenView[o: ImmOrigin]`), the view is statically read-only!
        if (
            sd_origin_param_count > 0
            and sd_origin_param_count == sd_imm_origin_param_count
        ):
            return True
        var sd_gp_sp = dm.arenas.decls.get_param_specs(
            sd
        ) if dm.arenas.decls.is_valid_id(sd) else SliceSpan.EMPTY
        if sd_gp_sp.is_empty() and has_pds:
            var sd_st = _canon_type_m5(
                dm.arenas.types, dm.arenas.decls.get_signature(sd).type_id
            )
            if sd_st.is_valid():
                match dm.arenas.types.get(sd_st).kind:
                    case .type_signature(sps) | .generator_type(sps, _, _):
                        sd_gp_sp = sps
                    case _:
                        pass
        var sd_gps = dm.arenas.types.fn_param_slice_view(sd_gp_sp)
        if not pspan.is_empty():
            var pv = dm.arenas.types.param_slice_view(pspan)
            var has_imm_origin = False
            var has_mut_origin = False
            var has_parametric_origin = False
            for i in range(len(pv)):
                var pe = pv[i]
                if not pe.is_valid() or Int(pe.raw) >= len(
                    dm.arenas.param_exprs.nodes
                ):
                    continue
                var pnode = dm.arenas.param_exprs.nodes[Int(pe.raw)]
                var is_named_mut_param = False
                var p_sym: UInt32 = 0
                if i < len(pds) and dm.arenas.decls.is_valid_id(pds[i]):
                    p_sym = dm.arenas.decls.get_entry(pds[i]).name_sym
                elif i < len(sd_gps):
                    p_sym = sd_gps[i].name_sym
                if p_sym != 0:
                    var pnm = dm.arenas.interner.resolve_ref(p_sym)
                    if (
                        pnm == "mut"
                        or pnm == "elt_is_mutable"
                        or pnm == "is_mutable"
                        or pnm == "origin_mut"
                    ):
                        is_named_mut_param = True
                elif (
                    i == 0
                    and dm.arenas.decls.is_valid_id(sd)
                    and dm.is_std_package_decl(sd)
                ):
                    var sdk = (
                        dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                            sd, dm.arenas.decls, dm.arenas.interner
                        )
                    )
                    if (
                        sdk == StdSymbolKind.pointer
                        or sdk == StdSymbolKind.unsafe_pointer
                        or sdk == StdSymbolKind.span
                        or sdk == StdSymbolKind.variadic_list
                        or sdk == StdSymbolKind.variadic_list_mem
                        or sdk == StdSymbolKind.variadic_pack
                    ):
                        is_named_mut_param = True
                if case .some(bv) = _pe_to_bool_opt(
                    dm.arenas, dm.pg, dm.import_resolved_target, pe
                ):
                    if is_named_mut_param:
                        return not bv
                    continue
                match pnode:
                    case .value(pv_v):
                        if case .some(ov) = extract_origin_from_pvalue(
                            dm.arenas, dm.pg, dm.import_resolved_target, pv_v
                        ):
                            var om = dm.arenas.origins.mutability_of(ov)
                            if om == OriginMutability.imm():
                                has_imm_origin = True
                            elif om == OriginMutability.mut():
                                has_mut_origin = True
                            else:
                                has_parametric_origin = True
                    case .param_decl_ref(pd, _):
                        if dm.arenas.decls.is_valid_id(
                            pd
                        ) and dm.arenas.decls.has_signature(pd):
                            var pt = _canon_type_m5(
                                dm.arenas.types,
                                dm.arenas.decls.get_signature(pd).type_id,
                            )
                            if pt.is_valid():
                                match dm.arenas.types.get(pt).kind:
                                    case .origin_type(om2):
                                        if om2 == OriginMutability.imm():
                                            has_imm_origin = True
                                        elif om2 == OriginMutability.mut():
                                            has_mut_origin = True
                                        else:
                                            has_parametric_origin = True
                                    case .struct_type(osd_raw, _):
                                        var osd = unwrap_import_decl_cached(
                                            dm.arenas.decls,
                                            dm.import_resolved_target,
                                            osd_raw,
                                        )
                                        if dm.arenas.decls.is_valid_id(
                                            osd
                                        ) and dm.is_std_package_decl(osd):
                                            var ok = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                                                osd,
                                                dm.arenas.decls,
                                                dm.arenas.interner,
                                            )
                                            if ok == StdSymbolKind.imm_origin:
                                                has_imm_origin = True
                                            elif ok == StdSymbolKind.mut_origin:
                                                has_mut_origin = True
                                            elif ok == StdSymbolKind.origin:
                                                has_parametric_origin = True
                                    case _:
                                        pass
                    case _:
                        pass
            if (
                has_imm_origin
                and not has_mut_origin
                and not has_parametric_origin
            ):
                return True
    return False


# ============================================================================
# Forward-Compat Generic Exclusivity Helpers (`exclusivity-trait-abstraction.md`)
# ============================================================================


@fieldwise_init
struct EmbeddedOriginSet(Copyable, Movable):
    """Concrete embedded origins plus opaque generic type parameters that may
    hide arbitrary embedded origins upon instantiation (`--strict-generic-exclusivity`).
    """

    var concrete: List[OriginId]
    var opaque_types: List[TypeId]

    def __init__(out self):
        self.concrete = List[OriginId]()
        self.opaque_types = List[TypeId]()

    def __init__(out self, *, copy: Self):
        self.concrete = copy.concrete.copy()
        self.opaque_types = copy.opaque_types.copy()

    def has_opaque(self) -> Bool:
        return len(self.opaque_types) > 0


def collect_embedded_origin_set(
    tid: TypeId, dm: DeclMaterializer, mut origins: OriginArena
) -> EmbeddedOriginSet:
    """Extracts both concrete embedded origins and opaque generic type params
    (`param_decl_type`, `param_index_type`, `some_trait`, `trait_type`,
    `type_projection`) reachable through `tid`.
    """
    var res = EmbeddedOriginSet()
    res.concrete = collect_embedded_origins(tid, dm, origins)
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return res^
    var seen_t = Set[TypeId]()
    var seen_pe = Set[ParamExprId]()
    var seen_opaque = Set[TypeId]()
    var work_t: List[TypeId] = [tid]
    var work_pe = List[ParamExprId]()
    while len(work_t) > 0 or len(work_pe) > 0:
        while len(work_pe) > 0:
            var pe = work_pe.pop()
            if (
                not pe.is_valid()
                or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
                or pe in seen_pe
            ):
                continue
            seen_pe.add(pe)
            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                case (
                    .value(.type_val(it))
                    | .value(.singleton_val(it))
                    | .type_param(it, _)
                ):
                    work_t.append(it)
                case .value(.struct_val(st, fspan)):
                    work_t.append(st)
                    var fv = dm.arenas.param_exprs.args_view(fspan)
                    for fi in range(len(fv)):
                        work_pe.append(fv[fi])
                case (
                    .value(.symbolic_param_expr(inner_pe))
                    | .upcast(inner_pe, _)
                    | .downcast(inner_pe, _)
                    | .quote_node(inner_pe)
                    | .unpacked(inner_pe)
                ):
                    work_pe.append(inner_pe)
                case .value(.param_list_val(_, vspan)):
                    var vv = dm.arenas.param_exprs.args_view(vspan)
                    for vi in range(len(vv)):
                        work_pe.append(vv[vi])
                case _:
                    pass
        if len(work_t) == 0:
            break
        var cur = _canon_type_m5(dm.arenas.types, work_t.pop())
        if not cur.is_valid() or cur in seen_t:
            continue
        seen_t.add(cur)
        match dm.arenas.types.get(cur).kind:
            case (
                .param_decl_type(_)
                | .param_index_type(_, _)
                | .some_trait(_)
                | .trait_type(_)
                | .type_projection(_, _, _)
            ):
                if cur not in seen_opaque:
                    seen_opaque.add(cur)
                    res.opaque_types.append(cur)
            case .ref_type(inner, _, _):
                work_t.append(inner)
            case .struct_type(_, pspan):
                var pv = dm.arenas.types.param_slice_view(pspan)
                for i in range(len(pv)):
                    work_pe.append(pv[i])
            case .tuple_type(espan):
                var ev = dm.arenas.types.type_slice_view(espan)
                for i in range(len(ev)):
                    work_t.append(ev[i])
            case .generator_type(_, body, _):
                work_t.append(body)
            case .meta_type(inner_m):
                work_t.append(inner_m)
            case _:
                pass
    return res^


def _peel_origin_to_root(origins: OriginArena, oid: OriginId) -> OriginId:
    var cur = oid
    for _ in range(32):
        if not cur.is_valid() or Int(cur.raw) >= Int(origins.count()):
            return OriginId.INVALID
        match origins.get(cur):
            case .origin_mut_cast(_, inner):
                cur = inner
            case .origin_field(base, _, _, _):
                cur = base
            case .origin_element(base, _, _):
                cur = base
            case .interior_origin(base, _, _):
                cur = base
            case .origin_subtree(base, _):
                cur = base
            case _:
                return cur
    return cur


def witness_origins_may_overlap(
    origins: OriginArena,
    a: OriginId,
    b: OriginId,
    local_var_decls: Set[DeclId],
) -> Bool:
    """Checks aliasing overlap when either `a` or `b` is rooted at a Layer 5
    `OriginNode.witness_origin` (`exclusivity-trait-abstraction.md:295-300`).

    Rules:
    - Same witness or two witnesses -> may overlap (`True`)
    - Witness vs incoming arg/origin param / static / any_origin -> may overlap (`True`)
    - Incoming witness (`is_incoming == True`) vs fresh local `var_decl` -> disjoint (`False`)
    - Either untracked -> disjoint (`False`)
    """
    var ra = _peel_origin_to_root(origins, a)
    var rb = _peel_origin_to_root(origins, b)
    if not ra.is_valid() or not rb.is_valid():
        return False
    var a_is_wit = False
    var a_inc = False
    if case .witness_origin(_, _, inc_a, _) = origins.get(ra):
        a_is_wit = True
        a_inc = inc_a
    var b_is_wit = False
    var b_inc = False
    if case .witness_origin(_, _, inc_b, _) = origins.get(rb):
        b_is_wit = True
        b_inc = inc_b
    if not a_is_wit and not b_is_wit:
        return False
    if a_is_wit and b_is_wit:
        return True
    var other = rb if a_is_wit else ra
    var wit_inc = a_inc if a_is_wit else b_inc
    match origins.get(other):
        case .untracked_origin(_):
            return False
        case .param_decl_ref(d, _):
            if wit_inc and d in local_var_decls:
                return False
            return True
        case _:
            return True
