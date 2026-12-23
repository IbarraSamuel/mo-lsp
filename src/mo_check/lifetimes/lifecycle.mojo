"""Phase 5 Layer 0.5: Lifecycle trait queries, unified `.mojo`/`.mojoc`
`evaluate_is_deinitable`, `is_trivially_deinitable`, `is_trivial_register_passable`,
`deinit self` note attachment, `@explicit_destroy` checks, `RP`/`TRP` field &
special-method checks, and `mut` default-argument validation
(`08-value-semantics-and-lifetimes.md` §1–§2).
"""

from std.collections import (
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.eval.assumptions import EvalContext
from mo_check.eval.propositions import prove_bool_expr
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
    TypeConvention,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.param_expr import PValue, ParamOpCode
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import ConformanceSourceKind
from mo_check.ir.types import (
    ArgConvention,
    TypeKind,
)
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    unwrap_import_decl_cached,
)
from mo_check.sema.infer_core import Phase3Summary
from mo_check.sema.phase5_seal import (
    Phase5SealedData,
    lookup_std_struct_decl_const,
    lookup_std_trait_type_const,
    query_trait_conformance_const,
    subst_struct_field_type,
    subst_type_with_base_const,
)
from mo_check.syntax.ast import (
    AstArgConvention,
    AstPassingKind,
    AstTypeDecl,
    FileAstArena,
)
from .origin_utils import (
    format_type_short,
    is_register_passable,
)


struct DeinitabilityResult(Copyable, Deinitable, Equatable):
    """Unified `.mojo` / `.mojoc` `Deinitable` conformance & custom-message result.
    """

    var verdict: TriBool
    var else_message_sym: UInt32
    var type_name: String
    var owner_decl: DeclId
    var is_conditional: Bool
    var is_direct_else_msg: Bool
    var is_poisoned: Bool

    def __init__(
        out self,
        verdict: TriBool,
        else_message_sym: UInt32,
        type_name: String,
        owner_decl: DeclId,
        is_conditional: Bool,
        is_direct_else_msg: Bool,
        is_poisoned: Bool = False,
    ):
        self.verdict = verdict
        self.else_message_sym = else_message_sym
        self.type_name = type_name
        self.owner_decl = owner_decl
        self.is_conditional = is_conditional
        self.is_direct_else_msg = is_direct_else_msg
        self.is_poisoned = is_poisoned

    def __init__(out self, *, copy: Self):
        self.verdict = copy.verdict
        self.else_message_sym = copy.else_message_sym
        self.type_name = copy.type_name
        self.owner_decl = copy.owner_decl
        self.is_conditional = copy.is_conditional
        self.is_direct_else_msg = copy.is_direct_else_msg
        self.is_poisoned = copy.is_poisoned

    def __eq__(self, other: Self) -> Bool:
        return (
            self.verdict == other.verdict
            and self.else_message_sym == other.else_message_sym
            and self.type_name == other.type_name
            and self.owner_decl == other.owner_decl
            and self.is_conditional == other.is_conditional
            and self.is_direct_else_msg == other.is_direct_else_msg
            and self.is_poisoned == other.is_poisoned
        )


def _canon_tid(dm: DeclMaterializer, tid: TypeId) -> TypeId:
    var nt = Int(dm.arenas.types.count())
    if not tid.is_valid() or Int(tid.raw) >= nt:
        return TypeId.INVALID
    var ct = dm.arenas.types.resolve_canonical(tid)
    return ct if ct.is_valid() and Int(ct.raw) < nt else TypeId.INVALID


def std_decl_kind(dm: DeclMaterializer, decl: DeclId) -> StdSymbolKind:
    """Strictly stdlib-gated `StdSymbolKind` lookup (`dm.is_std_package_decl`).
    """
    var sd = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, decl
    )
    if not dm.arenas.decls.is_valid_id(sd) or not dm.is_std_package_decl(sd):
        return StdSymbolKind.none
    return dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
        sd, dm.arenas.decls, dm.arenas.interner
    )


def is_std_decl_kind(
    dm: DeclMaterializer, decl: DeclId, kind: StdSymbolKind
) -> Bool:
    """Strictly stdlib-gated `StdSymbolKind` predicate."""
    return std_decl_kind(dm, decl) == kind


def std_type_kind(dm: DeclMaterializer, tid: TypeId) -> StdSymbolKind:
    """Returns `StdSymbolKind` when canonical `tid` is a stdlib `struct_type`.
    """
    var ct = _canon_tid(dm, tid)
    if not ct.is_valid():
        return StdSymbolKind.none
    if case .struct_type(sd_raw, _) = dm.arenas.types.get(ct).kind:
        return std_decl_kind(dm, sd_raw)
    return StdSymbolKind.none


def is_std_type_kind(
    dm: DeclMaterializer, tid: TypeId, kind: StdSymbolKind
) -> Bool:
    """True when canonical `tid` is a `struct_type` for stdlib `kind`."""
    return std_type_kind(dm, tid) == kind


def is_std_fn_named(
    dm: DeclMaterializer, decl: DeclId, name: StaticString
) -> Bool:
    """Strictly stdlib-gated free-function name check (e.g. `forget_deinit`)."""
    var sd = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, decl
    )
    if not dm.arenas.decls.is_valid_id(sd) or not dm.is_std_package_decl(sd):
        return False
    return (
        dm.arenas.interner.resolve_ref(dm.arenas.decls.get_entry(sd).name_sym)
        == name
    )


def _trait_ref_has_std_bit(
    dm: DeclMaterializer, tref: TraitRefId, bit: UInt64
) -> Bool:
    if not tref.is_valid() or Int(tref.raw) >= Int(dm.arenas.traits.count()):
        return False
    var td = unwrap_import_decl_cached(
        dm.arenas.decls,
        dm.import_resolved_target,
        dm.arenas.traits.get(tref).decl,
    )
    if not dm.arenas.decls.is_valid_id(td) or not dm.is_std_package_decl(td):
        return False
    return dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
        td, dm.arenas.decls, dm.arenas.interner, bit
    )


def _trait_ref_is_deinitable(dm: DeclMaterializer, tref: TraitRefId) -> Bool:
    if _trait_ref_has_std_bit(dm, tref, StdSymbols.TRAIT_BIT_DEINITABLE):
        return True
    if not tref.is_valid() or Int(tref.raw) >= Int(dm.arenas.traits.count()):
        return False
    if dm.arenas.traits.get(tref).is_closure_trait:
        return True
    var ancs = dm.arenas.traits.snapshot_canonical_ancestors(tref)
    for ai in range(len(ancs)):
        if (
            ancs[ai].is_valid()
            and Int(ancs[ai].raw) < Int(dm.arenas.traits.count())
            and dm.arenas.traits.get(ancs[ai]).is_closure_trait
        ):
            return True
        if _trait_ref_has_std_bit(
            dm, ancs[ai], StdSymbols.TRAIT_BIT_DEINITABLE
        ):
            return True
    return False


def _trait_ref_is_trp(dm: DeclMaterializer, tref: TraitRefId) -> Bool:
    if _trait_ref_has_std_bit(
        dm, tref, StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
    ):
        return True
    if not tref.is_valid() or Int(tref.raw) >= Int(dm.arenas.traits.count()):
        return False
    var ancs = dm.arenas.traits.snapshot_canonical_ancestors(tref)
    for ai in range(len(ancs)):
        if _trait_ref_has_std_bit(
            dm, ancs[ai], StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
        ):
            return True
    return False


def _extract_deinit_else_msg_from_decl(
    dm: DeclMaterializer, sd: DeclId
) -> Tuple[UInt32, Bool]:
    """Returns `(else_message_sym, is_conditional)` from `sd`'s Deinitable conformances.
    """
    var msg_sym = UInt32(0)
    var is_cond = False
    if not dm.arenas.decls.is_valid_id(sd):
        return (0, False)
    if dm.arenas.decls.has_signature(sd):
        var sig = dm.arenas.decls.get_signature(sd).copy()
        var cspecs = dm.arenas.decls.conformance_specs_view(sig.conformances)
        for ci in range(len(cspecs)):
            var sp = cspecs[ci]
            if _trait_ref_is_deinitable(dm, sp.trait_ref):
                if sp.condition.is_valid() and not sp.is_negated:
                    is_cond = True
                if sp.else_message_sym != 0 and msg_sym == 0:
                    msg_sym = sp.else_message_sym
                if (
                    msg_sym == 0
                    and sp.condition.is_valid()
                    and dm.arenas.constraints.is_valid_id(sp.condition)
                ):
                    var cn = dm.arenas.constraints.get(sp.condition)
                    if cn.else_message_sym != 0:
                        msg_sym = cn.else_message_sym
        if msg_sym == 0 and sig.linear_error_msg_sym != 0:
            msg_sym = sig.linear_error_msg_sym
    var cids = dm.arenas.conformances.conformances_for_target(sd)
    for ci in range(len(cids)):
        var rec = dm.arenas.conformances.get(cids[ci]).copy()
        if rec.is_erroneous:
            continue
        if _trait_ref_is_deinitable(dm, rec.spec.trait_ref):
            if rec.spec.condition.is_valid() and not rec.spec.is_negated:
                is_cond = True
            if rec.spec.else_message_sym != 0 and msg_sym == 0:
                msg_sym = rec.spec.else_message_sym
            if (
                msg_sym == 0
                and rec.spec.condition.is_valid()
                and dm.arenas.constraints.is_valid_id(rec.spec.condition)
            ):
                var cn = dm.arenas.constraints.get(rec.spec.condition)
                if cn.else_message_sym != 0:
                    msg_sym = cn.else_message_sym
    return (msg_sym, is_cond)


def _trait_bound_is_deinitable(dm: DeclMaterializer, b_tid: TypeId) -> TriBool:
    """Tri-state check whether a trait/intersection/type bound refines `Deinitable`.
    """
    var ct = _canon_tid(dm, b_tid)
    if not ct.is_valid():
        return TriBool.unknown
    match dm.arenas.types.get(ct).kind:
        case .trait_type(etref):
            return TriBool.yes if _trait_ref_is_deinitable(
                dm, etref
            ) else TriBool.no
        case .trait_intersection(etsp):
            var etv = dm.arenas.types.trait_ref_slice_view(etsp)
            for ei in range(len(etv)):
                if _trait_ref_is_deinitable(dm, etv[ei]):
                    return TriBool.yes
            return TriBool.no
        case .type_type():
            return TriBool.no
        case _:
            return TriBool.unknown


def _pack_type_bound_is_deinitable(
    dm: DeclMaterializer, pack_tid: TypeId, is_variadic_decl: Bool = False
) -> TriBool:
    """Tri-state check whether a variadic type pack (`param_list_type` or stdlib
    `TypeList[Trait, ...]`) has an element trait bound refining `Deinitable`.
    """
    var ct = _canon_tid(dm, pack_tid)
    if not ct.is_valid():
        return TriBool.unknown
    match dm.arenas.types.get(ct).kind:
        case .param_list_type(elem_t):
            return _trait_bound_is_deinitable(dm, elem_t)
        case .struct_type(sd_raw, tl_pspan):
            if is_std_decl_kind(dm, sd_raw, StdSymbolKind.type_list):
                var tlv = dm.arenas.types.param_slice_view(tl_pspan)
                if len(tlv) >= 1:
                    var t0 = tlv[0]
                    if t0.is_valid() and Int(t0.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(t0.raw)]:
                            case .value(.type_val(tr_t)) | .type_param(tr_t, _):
                                return _trait_bound_is_deinitable(dm, tr_t)
                            case _:
                                pass
                return TriBool.no
        case _:
            pass
    if is_variadic_decl:
        return _trait_bound_is_deinitable(dm, ct)
    return TriBool.unknown


def _is_single_type_param_bound(dm: DeclMaterializer, b_tid: TypeId) -> Bool:
    var ct = _canon_tid(dm, b_tid)
    if not ct.is_valid():
        return False
    match dm.arenas.types.get(ct).kind:
        case .type_type() | .trait_type(_) | .trait_intersection(_):
            return True
        case _:
            return False


def _is_variadic_type_pack_bound(dm: DeclMaterializer, b_tid: TypeId) -> Bool:
    var ct = _canon_tid(dm, b_tid)
    if not ct.is_valid():
        return False
    match dm.arenas.types.get(ct).kind:
        case .param_list_type(elem_t):
            return _is_single_type_param_bound(dm, elem_t)
        case .struct_type(sd_raw, _):
            return is_std_decl_kind(dm, sd_raw, StdSymbolKind.type_list)
        case _:
            return False


def _tuple_pack_is_unexpanded_or_deinitable(
    dm: DeclMaterializer, pspan: SliceSpan
) -> Bool:
    """True when a stdlib `Tuple` has empty params (`Tuple[]`) or an unexpanded
    computed variadic pack (`reflect[T].annotations()`, `fns.map[...]`, etc.)
    with no bare non-`Deinitable` `TypeList[AnyType]` / `*Ts: Movable` pack
    parameter.
    """
    if pspan.is_empty():
        return True
    var pv = dm.arenas.types.param_slice_view(pspan)
    var work = List[ParamExprId](capacity=len(pv))
    for i in range(len(pv)):
        work.append(pv[i])
    var seen = Set[ParamExprId]()
    var saw_computed_pack = False
    while len(work) > 0:
        var pe = work.pop()
        if (
            not pe.is_valid()
            or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
            or pe in seen
        ):
            continue
        seen.add(pe)
        match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
            case .upcast(inner, _) | .downcast(inner, _) | .unpacked(
                inner
            ) | .value(.symbolic_param_expr(inner)):
                work.append(inner)
            case .param_decl_ref(pd, pt):
                # Reject a bare `*Ts: AnyType` / `*Ts: Movable` variadic pack
                # `param_decl` whose element trait bound does NOT refine
                # `Deinitable`; computed `alias_decl` packs (`comptime ResElems
                # = elements.map[...]`) are unexpanded computed packs.
                if dm.arenas.decls.is_valid_id(pd):
                    var ek = dm.arenas.decls.get_entry(pd).kind
                    if ek == DeclKind.alias_decl:
                        saw_computed_pack = True
                    elif ek == DeclKind.param_decl:
                        var b_tid = pt
                        if dm.arenas.decls.has_signature(pd):
                            var st = dm.arenas.decls.get_signature(pd).type_id
                            if st.is_valid():
                                b_tid = st
                        var is_v = pd in dm.variadic_param_decls
                        var pb = _pack_type_bound_is_deinitable(dm, b_tid, is_v)
                        if pb == TriBool.no:
                            return False
                        if pb == TriBool.yes:
                            saw_computed_pack = True
                        else:
                            var sb = _trait_bound_is_deinitable(dm, b_tid)
                            if sb == TriBool.no:
                                return False
                            saw_computed_pack = True
                    else:
                        saw_computed_pack = True
            case .param_index_ref(_, _, pt):
                var pb = _pack_type_bound_is_deinitable(dm, pt, False)
                if pb == TriBool.yes:
                    saw_computed_pack = True
                elif pb == TriBool.no:
                    return False
                else:
                    var sb = _trait_bound_is_deinitable(dm, pt)
                    if sb == TriBool.yes:
                        saw_computed_pack = True
                    else:
                        return False
            case .value(.struct_val(st, fspan)):
                if is_std_type_kind(dm, st, StdSymbolKind.type_list):
                    var unwrapped = False
                    var cst = _canon_tid(dm, st)
                    if cst.is_valid():
                        if case .struct_type(_, tl_pspan) = (
                            dm.arenas.types.get(cst).kind
                        ):
                            var tlv = dm.arenas.types.param_slice_view(tl_pspan)
                            if len(tlv) >= 2:
                                work.append(tlv[1])
                                unwrapped = True
                    if not unwrapped and not fspan.is_empty():
                        var fv = dm.arenas.param_exprs.args_view(fspan)
                        if len(fv) >= 1:
                            work.append(fv[0])
                            unwrapped = True
                    if not unwrapped:
                        var pb = _pack_type_bound_is_deinitable(dm, st, False)
                        if pb == TriBool.no:
                            return False
                        saw_computed_pack = True
            case .value(.type_val(it)) | .type_param(it, _):
                if is_std_type_kind(dm, it, StdSymbolKind.type_list):
                    var unwrapped = False
                    var cit = _canon_tid(dm, it)
                    if cit.is_valid():
                        if case .struct_type(_, tl_pspan) = (
                            dm.arenas.types.get(cit).kind
                        ):
                            var tlv = dm.arenas.types.param_slice_view(tl_pspan)
                            if len(tlv) >= 2:
                                work.append(tlv[1])
                                unwrapped = True
                    if not unwrapped:
                        var pb = _pack_type_bound_is_deinitable(dm, it, False)
                        if pb == TriBool.no:
                            return False
                        saw_computed_pack = True
            case (
                .reflect_query(_, _, _, _, _)
                | .apply(_, _, _)
                | .param_list_concat(_, _)
                | .param_list_tabulate(_, _, _)
                | .param_list_reduce(_, _, _, _)
                | .param_list_get(_, _, _)
                | .param_op(_, _, _)
                | .bind_params(_, _, _)
                | .quote_node(_)
                | .struct_extract(_, _, _)
                | .struct_extract_named(_, _, _)
            ):
                saw_computed_pack = True
            case .value(.param_list_val(_, vspan)):
                if vspan.is_empty():
                    saw_computed_pack = True
                else:
                    var vv = dm.arenas.param_exprs.args_view(vspan)
                    for vi in range(len(vv)):
                        work.append(vv[vi])
            case _:
                pass
    return saw_computed_pack


@inline(.never)
def _collect_type_args_struct_extract_named(
    dm: DeclMaterializer,
    base_pe_c: ParamExprId,
    f_sym_c: UInt32,
    mut work: List[ParamExprId],
    mut out: List[TypeId],
):
    var base_tid_se = TypeId.INVALID
    if base_pe_c.is_valid() and Int(base_pe_c.raw) < len(
        dm.arenas.param_exprs.nodes
    ):
        match dm.arenas.param_exprs.nodes[Int(base_pe_c.raw)]:
            case .value(.type_val(bt_v)) | .type_param(bt_v, _):
                base_tid_se = _canon_tid(dm, bt_v)
            case .param_decl_ref(bpd, bpt):
                base_tid_se = _canon_tid(dm, bpt)
                if (
                    dm.arenas.decls.is_valid_id(bpd)
                    and dm.arenas.decls.get_entry(bpd).kind
                    == DeclKind.struct_decl
                ):
                    var found_bs = dm.arenas.types.find_interned(
                        TypeKind.struct_type(bpd, SliceSpan.EMPTY)
                    )
                    if found_bs.is_valid():
                        base_tid_se = found_bs
            case _:
                pass
    if not base_tid_se.is_valid() or Int(base_tid_se.raw) >= Int(
        dm.arenas.types.count()
    ):
        return
    if case .struct_type(bsd_r, bsd_pspan) = dm.arenas.types.get(
        base_tid_se
    ).kind:
        var bsd = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, bsd_r
        )
        if not dm.arenas.decls.is_valid_id(
            bsd
        ) or not dm.arenas.decls.has_signature(bsd):
            return
        var matched_member = False
        var bms = dm.arenas.decls.get_signature(bsd).members_scope
        if bms.is_valid():
            var fhits = dm.arenas.scopes.lookup_local(bms, f_sym_c)
            if len(fhits) > 0:
                matched_member = True
                var fmd = unwrap_import_decl_cached(
                    dm.arenas.decls, dm.import_resolved_target, fhits[0]
                )
                if dm.arenas.decls.is_valid_id(fmd):
                    var found_tp = dm.arenas.types.find_interned(
                        TypeKind.type_projection(
                            base_tid_se, fmd, ParamExprId.INVALID
                        )
                    )
                    if found_tp.is_valid():
                        out.append(found_tp)
                    else:
                        var got_fmd = False
                        if dm.arenas.decls.has_body(fmd):
                            if case .some(fcv) = dm.arenas.decls.get_body(
                                fmd
                            ).comptime_value:
                                if case .type_val(ft_v) = fcv:
                                    out.append(ft_v)
                                    got_fmd = True
                        if not got_fmd:
                            var found_tp_unb = dm.arenas.types.find_interned(
                                TypeKind.type_projection(
                                    TypeId.INVALID, fmd, ParamExprId.INVALID
                                )
                            )
                            if found_tp_unb.is_valid():
                                out.append(found_tp_unb)
                                got_fmd = True
                        if not got_fmd and dm.arenas.decls.has_body(fmd):
                            if case .some(fcv2) = dm.arenas.decls.get_body(
                                fmd
                            ).comptime_value:
                                if case .symbolic_param_expr(fspe) = fcv2:
                                    work.append(fspe)
                                    got_fmd = True
                        if not got_fmd and dm.arenas.decls.has_signature(fmd):
                            var fsig_t = _canon_tid(
                                dm, dm.arenas.decls.get_signature(fmd).type_id
                            )
                            if fsig_t.is_valid():
                                if case .meta_type(fmt_in) = (
                                    dm.arenas.types.get(fsig_t).kind
                                ):
                                    fsig_t = _canon_tid(dm, fmt_in)
                                if (
                                    fsig_t.is_valid()
                                    and fsig_t
                                    != dm.arenas.types.find_type_type()
                                ):
                                    out.append(fsig_t)
        if not matched_member:
            var bpds = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(bsd).param_decls
            )
            var bpv = dm.arenas.types.param_slice_view(bsd_pspan)
            for bpi in range(len(bpds)):
                if (
                    dm.arenas.decls.is_valid_id(bpds[bpi])
                    and dm.arenas.decls.get_entry(bpds[bpi]).name_sym == f_sym_c
                ):
                    if bpi < len(bpv) and bpv[bpi].is_valid():
                        work.append(bpv[bpi])
                    else:
                        var found_bpd = dm.arenas.types.find_interned(
                            TypeKind.param_decl_type(bpds[bpi])
                        )
                        if found_bpd.is_valid():
                            out.append(found_bpd)
                    break


@inline(.never)
def _collect_type_args_param_decl_ref(
    dm: DeclMaterializer,
    pd_c: DeclId,
    pt_c: TypeId,
    mut work: List[ParamExprId],
    mut out: List[TypeId],
    mut has_unresolved_pack: Bool,
):
    if not dm.arenas.decls.is_valid_id(pd_c):
        return
    var ek = dm.arenas.decls.get_entry(pd_c).kind
    if ek == DeclKind.alias_decl:
        var got_al_t = False
        if dm.arenas.decls.has_body(pd_c):
            if case .some(acv) = dm.arenas.decls.get_body(pd_c).comptime_value:
                if case .type_val(ait) = acv:
                    if is_std_type_kind(dm, ait, StdSymbolKind.type_list):
                        has_unresolved_pack = True
                    else:
                        out.append(ait)
                    got_al_t = True
                elif case .symbolic_param_expr(aspe) = acv:
                    work.append(aspe)
                    got_al_t = True
        if not got_al_t and dm.arenas.decls.has_signature(pd_c):
            var asig_t = _canon_tid(
                dm, dm.arenas.decls.get_signature(pd_c).type_id
            )
            if asig_t.is_valid():
                if case .meta_type(mt_in) = dm.arenas.types.get(asig_t).kind:
                    if is_std_type_kind(dm, mt_in, StdSymbolKind.type_list):
                        has_unresolved_pack = True
                    else:
                        out.append(mt_in)
    elif ek == DeclKind.param_decl:
        var b_tid = pt_c
        if dm.arenas.decls.has_signature(pd_c):
            var st = dm.arenas.decls.get_signature(pd_c).type_id
            if st.is_valid():
                b_tid = st
        if pd_c in dm.variadic_param_decls or _is_variadic_type_pack_bound(
            dm, b_tid
        ):
            has_unresolved_pack = True
        elif _is_single_type_param_bound(dm, b_tid):
            var found_pdt = dm.arenas.types.find_interned(
                TypeKind.param_decl_type(pd_c)
            )
            if found_pdt.is_valid():
                out.append(found_pdt)
            elif b_tid.is_valid():
                out.append(b_tid)


@inline(.never)
def _collect_type_args_value_or_misc(
    dm: DeclMaterializer,
    pe: ParamExprId,
    mut work: List[ParamExprId],
    mut out: List[TypeId],
    mut has_unresolved_pack: Bool,
):
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.type_val(it)) | .type_param(it, _):
            if is_std_type_kind(dm, it, StdSymbolKind.type_list):
                var unwrapped = False
                var cit = _canon_tid(dm, it)
                if cit.is_valid():
                    if case .struct_type(_, tl_pspan) = dm.arenas.types.get(
                        cit
                    ).kind:
                        var tlv = dm.arenas.types.param_slice_view(tl_pspan)
                        if len(tlv) >= 2:
                            work.append(tlv[1])
                            unwrapped = True
                if not unwrapped:
                    has_unresolved_pack = True
            else:
                out.append(it)
        case .value(.struct_val(st, fspan)):
            if is_std_type_kind(dm, st, StdSymbolKind.type_list):
                var unwrapped = False
                var cst = _canon_tid(dm, st)
                if cst.is_valid():
                    if case .struct_type(_, tl_pspan) = dm.arenas.types.get(
                        cst
                    ).kind:
                        var tlv = dm.arenas.types.param_slice_view(tl_pspan)
                        if len(tlv) >= 2:
                            work.append(tlv[1])
                            unwrapped = True
                if not unwrapped and not fspan.is_empty():
                    var fv = dm.arenas.param_exprs.args_view(fspan)
                    if len(fv) >= 1:
                        work.append(fv[0])
                        unwrapped = True
                if not unwrapped:
                    has_unresolved_pack = True
        case .value(.param_list_val(_, vspan)):
            var vv = dm.arenas.param_exprs.args_view(vspan)
            for vi in range(len(vv) - 1, -1, -1):
                work.append(vv[vi])
        case .downcast(inner, dc_tr):
            if dc_tr.is_valid():
                var found_tr = dm.arenas.types.find_interned(
                    TypeKind.trait_type(dc_tr)
                )
                if found_tr.is_valid():
                    out.append(found_tr)
                else:
                    work.append(inner)
            else:
                work.append(inner)
        case .upcast(inner, _) | .unpacked(inner) | .value(
            .symbolic_param_expr(inner)
        ):
            work.append(inner)
        case .param_op(pop_op, pop_asp, _):
            if pop_op == ParamOpCode.select:
                var pav = dm.arenas.param_exprs._snapshot_args(pop_asp)
                if len(pav) >= 3:
                    work.append(pav[2])
                    work.append(pav[1])
        case .param_index_ref(d, idx, pt):
            if _is_variadic_type_pack_bound(dm, pt):
                has_unresolved_pack = True
            elif _is_single_type_param_bound(dm, pt):
                var found_pit = dm.arenas.types.find_interned(
                    TypeKind.param_index_type(d, idx)
                )
                if found_pit.is_valid():
                    out.append(found_pit)
                elif pt.is_valid():
                    out.append(pt)
        case _:
            pass


def _collect_type_args_from_pe_list(
    dm: DeclMaterializer, init_pes: List[ParamExprId]
) -> Tuple[List[TypeId], Bool]:
    """Pure read-only extraction of concrete & parametric element `TypeId`s from
    `init_pes`, returning `(targs, has_unresolved_pack)`.
    """
    var out = List[TypeId]()
    var has_unresolved_pack = False
    var work = List[ParamExprId](capacity=len(init_pes))
    for i in range(len(init_pes) - 1, -1, -1):
        work.append(init_pes[i])
    var seen = Set[ParamExprId]()
    while len(work) > 0:
        var pe = work.pop()
        if (
            not pe.is_valid()
            or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
            or pe in seen
        ):
            continue
        seen.add(pe)
        match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
            case .struct_extract_named(base_pe, f_sym, _):
                _collect_type_args_struct_extract_named(
                    dm, base_pe, f_sym, work, out
                )
            case .param_decl_ref(pd, pt):
                _collect_type_args_param_decl_ref(
                    dm, pd, pt, work, out, has_unresolved_pack
                )
            case _:
                _collect_type_args_value_or_misc(
                    dm, pe, work, out, has_unresolved_pack
                )
    return (out^, has_unresolved_pack)


def _collect_type_args_from_param_span(
    dm: DeclMaterializer, pspan: SliceSpan
) -> Tuple[List[TypeId], Bool]:
    """Pure read-only extraction of concrete & parametric element `TypeId`s from
    a struct's param args, returning `(targs, has_unresolved_pack)`.
    """
    var pv = dm.arenas.types.param_slice_view(pspan)
    var init_pes = List[ParamExprId](capacity=len(pv))
    for i in range(len(pv)):
        init_pes.append(pv[i])
    return _collect_type_args_from_pe_list(dm, init_pes)


def _is_raw_trivial_type_kind(tk: TypeKind) -> Bool:
    match tk:
        case (
            .none_type()
            | .never_type()
            | .mlir_index_type()
            | .mlir_int_type(_, _)
            | .pop_int_literal_type()
            | .pop_float_literal_type()
            | .dtype_type()
            | .origin_type(_)
            | .origin_set_type()
            | .simd_type(_, _)
            | .pointer_type(_, _, _)
            | .kgen_struct_type(_, _, _, _)
            | .meta_type(_)
            | .type_type()
            | .non_struct_type()
            | .module_type(_)
            | .mlir_opaque_type(_)
            | .mlir_deferred_type(_)
            | .param_list_type(_)
            | .fn_literal(_, _)
        ):
            return True
        case _:
            return False


def _decl_has_custom_member_fn(
    dm: DeclMaterializer, sd: DeclId, fn_name: StaticString
) -> Bool:
    if not dm.arenas.decls.is_valid_id(sd) or not dm.arenas.decls.has_signature(
        sd
    ):
        return False
    var mscope = dm.arenas.decls.get_signature(sd).members_scope
    if not mscope.is_valid():
        return False
    var sym_opt = dm.arenas.interner.lookup(fn_name)
    if not sym_opt:
        return False
    var hits = dm.arenas.scopes.lookup_local(mscope, sym_opt.value())
    for i in range(len(hits)):
        if (
            dm.arenas.decls.is_valid_id(hits[i])
            and dm.arenas.decls.get_entry(hits[i]).kind == DeclKind.fn_decl
        ):
            return True
    return False


def _type_expr_matches_self_or_owner(
    ast: FileAstArena,
    type_expr: ExprId,
    owner_decl: DeclId,
    dm: DeclMaterializer,
) -> Bool:
    """True if AST `type_expr` denotes `Self` or the enclosing nominal `owner_decl`.
    """
    var tu = ast.unwrap_parens(type_expr)
    if not tu.is_valid():
        return False
    var owner_sym = dm.arenas.decls.get_entry(
        owner_decl
    ).name_sym if dm.arenas.decls.is_valid_id(owner_decl) else UInt32(0)
    match ast.get_expr(tu).kind:
        case .self_type_lit():
            return True
        case .decl_ref(sym, _):
            if dm.arenas.interner.resolve_ref(sym) == "Self":
                return True
            if owner_sym != 0 and sym == owner_sym:
                return True
        case .subscript(base_e, _):
            var bu = ast.unwrap_parens(base_e)
            if bu.is_valid():
                match ast.get_expr(bu).kind:
                    case .self_type_lit():
                        return True
                    case .decl_ref(sym, _):
                        if dm.arenas.interner.resolve_ref(sym) == "Self":
                            return True
                        if owner_sym != 0 and sym == owner_sym:
                            return True
                    case _:
                        pass
        case _:
            pass
    return False


def fn_decl_is_move_or_copy_ctor(
    dm: DeclMaterializer,
    owner_decl: DeclId,
    fd: DeclId,
    is_copy: Bool,
) -> Bool:
    """True iff `fd` is a Mojo 1.3 copy constructor (`__copyinit__` or
    `__init__(out self, *, copy: Self)`) or move constructor (`__moveinit__` or
    `__init__(out self, *, [deinit] move: Self)`). Note: `"take"` is NOT a move
    constructor in Mojo 1.3.
    """
    if not dm.arenas.decls.is_valid_id(fd):
        return False
    var ent = dm.arenas.decls.get_entry(fd).copy()
    if ent.kind != DeclKind.fn_decl:
        return False
    var nm = dm.arenas.interner.resolve_ref(ent.name_sym)
    if is_copy and nm == "__copyinit__":
        return True
    if not is_copy and nm == "__moveinit__":
        return True
    if nm != "__init__":
        return False
    if case .some(aref) = dm.decl_ast_ref.find(fd):
        if dm.files.has_file(aref[0]):
            var ai = dm.files.entries[Int(aref[0].raw)].ast_idx
            if ai != 0xFFFF_FFFF and Int(ai) < len(dm.files.asts):
                ref ast = dm.files.asts[Int(ai)]
                if case .def_decl(dd_i) = ast.get_stmt(aref[1]).kind:
                    var dd = ast.get_def_decl(dd_i)
                    var av = ast.view_params(dd.sig.args)
                    if (
                        len(av) == 2
                        and av[0].convention == AstArgConvention.out
                        and av[1].passing == AstPassingKind.kw_only
                    ):
                        var a1_nm = dm.arenas.interner.resolve_ref(
                            av[1].name_sym
                        )
                        var kw_ok = (
                            a1_nm == "copy" if is_copy else a1_nm == "move"
                        )
                        if kw_ok:
                            var eff_owner = (
                                owner_decl if dm.arenas.decls.is_valid_id(
                                    owner_decl
                                ) else ent.parent_decl
                            )
                            if _type_expr_matches_self_or_owner(
                                ast, av[1].type_expr, eff_owner, dm
                            ):
                                return True
    return False


def _alias_decl_has_std_trp_annotation(
    dm: DeclMaterializer, mdu: DeclId
) -> Bool:
    """Returns True when `mdu` is a `mojo_source` `comptime` alias explicitly
    annotated with `std`'s `TrivialRegisterPassable` trait bound.
    """
    if not dm.arenas.decls.is_valid_id(mdu):
        return False
    var mdu_e = dm.arenas.decls.get_entry(mdu).copy()
    if (
        mdu_e.kind != DeclKind.alias_decl
        or mdu_e.source_kind != DeclOriginSource.mojo_source
    ):
        return False
    if case .some(aref_m) = dm.decl_ast_ref.find(mdu):
        if dm.files.has_file(aref_m[0]):
            var a_idx_m = dm.files.entries[Int(aref_m[0].raw)].ast_idx
            if a_idx_m != 0xFFFF_FFFF and Int(a_idx_m) < len(dm.files.asts):
                if case .comptime_decl(cd_im) = (
                    dm.files.asts[Int(a_idx_m)].get_stmt(aref_m[1]).kind
                ):
                    var cd_m = dm.files.asts[Int(a_idx_m)].get_comptime_decl(
                        cd_im
                    )
                    if cd_m.type_ann.is_valid():
                        var tau_m = dm.files.asts[Int(a_idx_m)].unwrap_parens(
                            cd_m.type_ann
                        )
                        if tau_m.is_valid():
                            if case .decl_ref(ta_sym_m, _) = (
                                dm.files.asts[Int(a_idx_m)].get_expr(tau_m).kind
                            ):
                                if (
                                    StdSymbols.classify_sym(
                                        ta_sym_m, dm.arenas.interner
                                    )[0]
                                    == StdSymbolKind.trivial_register_passable
                                ):
                                    var th_m = dm.arenas.scopes.lookup_lexical(
                                        mdu_e.scope,
                                        ta_sym_m,
                                    )
                                    if (
                                        len(th_m) == 0
                                        and dm._prelude_scope.is_valid()
                                    ):
                                        th_m = dm.arenas.scopes.lookup_lexical(
                                            dm._prelude_scope,
                                            ta_sym_m,
                                        )
                                    if len(th_m) > 0:
                                        var trd_m = unwrap_import_decl_cached(
                                            dm.arenas.decls,
                                            dm.import_resolved_target,
                                            th_m[0],
                                        )
                                        if dm.arenas.decls.is_valid_id(
                                            trd_m
                                        ) and dm.is_std_package_decl(trd_m):
                                            return True
    return False


def _pe_arm_is_trivially_deinitable(
    arm_pe: ParamExprId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> TriBool:
    """Pure read-only helper checking whether a `select` branch `ParamExprId`
    denotes a trivially-deinitable type without interning synthetic types.
    """
    if (
        depth > 12
        or not arm_pe.is_valid()
        or Int(arm_pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return TriBool.unknown
    var type_t_id = (
        sealed.type_type_tid if sealed.type_type_tid.is_valid() else dm.arenas.types.find_type_type()
    )
    match dm.arenas.param_exprs.nodes[Int(arm_pe.raw)]:
        case .downcast(_, atr):
            if _trait_ref_is_trp(dm, atr):
                return TriBool.yes
            var found_tr = dm.arenas.types.find_interned(
                TypeKind.trait_type(atr)
            )
            if found_tr.is_valid():
                return is_trivially_deinitable(
                    found_tr, dm, sealed, eval_ctx, enc_decl, depth + 1
                )
            return TriBool.unknown
        case .value(.type_val(atv)) | .type_param(atv, _):
            return is_trivially_deinitable(
                atv, dm, sealed, eval_ctx, enc_decl, depth + 1
            )
        case .param_decl_ref(apd, apt):
            var found_pd = dm.arenas.types.find_interned(
                TypeKind.param_decl_type(apd)
            )
            if found_pd.is_valid():
                return is_trivially_deinitable(
                    found_pd, dm, sealed, eval_ctx, enc_decl, depth + 1
                )
            if apt.is_valid() and apt != type_t_id:
                return is_trivially_deinitable(
                    apt, dm, sealed, eval_ctx, enc_decl, depth + 1
                )
            return TriBool.unknown
        case .param_index_ref(ad, ai, pt):
            if pt.is_valid() and pt != type_t_id:
                return is_trivially_deinitable(
                    pt, dm, sealed, eval_ctx, enc_decl, depth + 1
                )
            var found_pi = dm.arenas.types.find_interned(
                TypeKind.param_index_type(ad, ai)
            )
            if found_pi.is_valid():
                return is_trivially_deinitable(
                    found_pi, dm, sealed, eval_ctx, enc_decl, depth + 1
                )
            return TriBool.unknown
        case .struct_extract_named(base_pe_se, f_sym_se, pt_se):
            if pt_se.is_valid() and pt_se != type_t_id:
                var pt_v = is_trivially_deinitable(
                    pt_se, dm, sealed, eval_ctx, enc_decl, depth + 1
                )
                if pt_v == TriBool.yes:
                    return TriBool.yes
            var base_tid_se = TypeId.INVALID
            if base_pe_se.is_valid() and Int(base_pe_se.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(base_pe_se.raw)]:
                    case .value(.type_val(bt_v)) | .type_param(bt_v, _):
                        base_tid_se = _canon_tid(dm, bt_v)
                    case .param_decl_ref(bpd, bpt):
                        base_tid_se = _canon_tid(dm, bpt)
                        if (
                            dm.arenas.decls.is_valid_id(bpd)
                            and dm.arenas.decls.get_entry(bpd).kind
                            == DeclKind.struct_decl
                        ):
                            var found_bs = dm.arenas.types.find_interned(
                                TypeKind.struct_type(bpd, SliceSpan.EMPTY)
                            )
                            if found_bs.is_valid():
                                base_tid_se = found_bs
                    case _:
                        pass
            if base_tid_se.is_valid() and Int(base_tid_se.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .struct_type(bsd_r, _) = dm.arenas.types.get(
                    base_tid_se
                ).kind:
                    var bsd = unwrap_import_decl_cached(
                        dm.arenas.decls, dm.import_resolved_target, bsd_r
                    )
                    if dm.arenas.decls.is_valid_id(
                        bsd
                    ) and dm.arenas.decls.has_signature(bsd):
                        var bms = dm.arenas.decls.get_signature(
                            bsd
                        ).members_scope
                        if bms.is_valid():
                            var fhits = dm.arenas.scopes.lookup_local(
                                bms, f_sym_se
                            )
                            if len(fhits) > 0:
                                var fmd = unwrap_import_decl_cached(
                                    dm.arenas.decls,
                                    dm.import_resolved_target,
                                    fhits[0],
                                )
                                if _alias_decl_has_std_trp_annotation(dm, fmd):
                                    return TriBool.yes
                                if dm.arenas.decls.is_valid_id(
                                    fmd
                                ) and dm.arenas.decls.has_signature(fmd):
                                    var fm_st = _canon_tid(
                                        dm,
                                        dm.arenas.decls.get_signature(
                                            fmd
                                        ).type_id,
                                    )
                                    if fm_st.is_valid() and Int(
                                        fm_st.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .meta_type(
                                            fm_mt
                                        ) = dm.arenas.types.get(fm_st).kind:
                                            fm_st = _canon_tid(dm, fm_mt)
                                    if fm_st.is_valid() and fm_st != type_t_id:
                                        if (
                                            is_trivially_deinitable(
                                                fm_st,
                                                dm,
                                                sealed,
                                                eval_ctx,
                                                enc_decl,
                                                depth + 1,
                                            )
                                            == TriBool.yes
                                        ):
                                            return TriBool.yes
            return TriBool.unknown
        case .value(.symbolic_param_expr(inner_spe)):
            return _pe_arm_is_trivially_deinitable(
                inner_spe, dm, sealed, eval_ctx, enc_decl, depth + 1
            )
        case _:
            return TriBool.unknown


@inline(.never)
def _is_triv_deinit_tuple_or_trait(
    ct: TypeId,
    tk: TypeKind,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> TriBool:
    match tk:
        case .tuple_type(espan):
            var ev_raw = dm.arenas.types.type_slice_view(espan)
            var ev = List[TypeId](capacity=len(ev_raw))
            for i in range(len(ev_raw)):
                ev.append(ev_raw[i])
            var acc = TriBool.yes
            for i in range(len(ev)):
                var sub = is_trivially_deinitable(
                    ev[i], dm, sealed, eval_ctx, enc_decl, depth + 1
                )
                acc = acc.logical_and(sub)
                if acc == TriBool.no:
                    return TriBool.no
            return acc
        case .trait_type(tref_tr):
            if _trait_ref_is_trp(dm, tref_tr):
                return TriBool.yes
            if case .some(trp_tid_tr) = lookup_std_trait_type_const(
                dm, sealed, StdSymbolKind.trivial_register_passable
            ):
                if (
                    query_trait_conformance_const(
                        dm, eval_ctx, ct, trp_tid_tr, sealed, enc_decl
                    ).verdict
                    == TriBool.yes
                ):
                    return TriBool.yes
            return TriBool.unknown
        case .trait_intersection(tsp_tr):
            var tv_tr = dm.arenas.types.trait_ref_slice_view(tsp_tr)
            for ti_tr in range(len(tv_tr)):
                if _trait_ref_is_trp(dm, tv_tr[ti_tr]):
                    return TriBool.yes
            if case .some(trp_tid_tr) = lookup_std_trait_type_const(
                dm, sealed, StdSymbolKind.trivial_register_passable
            ):
                if (
                    query_trait_conformance_const(
                        dm, eval_ctx, ct, trp_tid_tr, sealed, enc_decl
                    ).verdict
                    == TriBool.yes
                ):
                    return TriBool.yes
            return TriBool.unknown
        case _:
            return TriBool.unknown


@inline(.never)
def _is_triv_deinit_param_decl(
    ct: TypeId,
    pd: DeclId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> TriBool:
    if dm.arenas.decls.is_valid_id(pd):
        var pd_e = dm.arenas.decls.get_entry(pd).copy()
        if pd_e.kind == DeclKind.alias_decl:
            if dm.arenas.decls.has_signature(pd):
                var pd_st = _canon_tid(
                    dm, dm.arenas.decls.get_signature(pd).type_id
                )
                if pd_st.is_valid() and Int(pd_st.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(pd_mt) = dm.arenas.types.get(pd_st).kind:
                        pd_st = _canon_tid(dm, pd_mt)
                if pd_st.is_valid():
                    if case .some(trp_tid_a) = lookup_std_trait_type_const(
                        dm, sealed, StdSymbolKind.trivial_register_passable
                    ):
                        if (
                            query_trait_conformance_const(
                                dm,
                                eval_ctx,
                                pd_st,
                                trp_tid_a,
                                sealed,
                                enc_decl,
                            ).verdict
                            == TriBool.yes
                        ):
                            return TriBool.yes
            if dm.arenas.decls.has_body(pd):
                if case .some(acv_p) = dm.arenas.decls.get_body(
                    pd
                ).comptime_value:
                    if case .type_val(it_p) = acv_p:
                        return is_trivially_deinitable(
                            it_p, dm, sealed, eval_ctx, enc_decl, depth + 1
                        )
                    elif case .symbolic_param_expr(spe_p) = acv_p:
                        var sp_list_p: List[ParamExprId] = [spe_p]
                        var sp_targs = _collect_type_args_from_pe_list(
                            dm, sp_list_p
                        )[0].copy()
                        if len(sp_targs) > 0:
                            var sp_acc = TriBool.yes
                            for spti in range(len(sp_targs)):
                                sp_acc = sp_acc.logical_and(
                                    is_trivially_deinitable(
                                        sp_targs[spti],
                                        dm,
                                        sealed,
                                        eval_ctx,
                                        enc_decl,
                                        depth + 1,
                                    )
                                )
                                if sp_acc != TriBool.yes:
                                    break
                            if sp_acc == TriBool.yes:
                                return TriBool.yes
    if case .some(trp_tid) = lookup_std_trait_type_const(
        dm, sealed, StdSymbolKind.trivial_register_passable
    ):
        var trp_q = query_trait_conformance_const(
            dm, eval_ctx, ct, trp_tid, sealed, enc_decl
        )
        if trp_q.verdict == TriBool.yes:
            return TriBool.yes
    return TriBool.unknown


@inline(.never)
def _is_triv_deinit_type_projection(
    ct: TypeId,
    bt_tp: TypeId,
    md_tp: DeclId,
    idx_tp: ParamExprId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> TriBool:
    if dm.arenas.decls.is_valid_id(md_tp):
        var mdu = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, md_tp
        )
        if dm.arenas.decls.is_valid_id(mdu):
            var mnm = dm.arenas.interner.resolve_ref(
                dm.arenas.decls.get_entry(mdu).name_sym
            )
            if mnm == "_mlir_type" and dm.is_std_package_decl(mdu):
                return TriBool.yes
            if dm.arenas.decls.has_signature(mdu):
                var mst = _canon_tid(
                    dm, dm.arenas.decls.get_signature(mdu).type_id
                )
                if mst.is_valid() and Int(mst.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .meta_type(mst_mt) = dm.arenas.types.get(mst).kind:
                        mst = _canon_tid(dm, mst_mt)
                if mst.is_valid():
                    if (
                        mst != ct
                        and is_trivially_deinitable(
                            mst, dm, sealed, eval_ctx, enc_decl, depth + 1
                        )
                        == TriBool.yes
                    ):
                        return TriBool.yes
                    if case .some(trp_tid_m) = lookup_std_trait_type_const(
                        dm, sealed, StdSymbolKind.trivial_register_passable
                    ):
                        if (
                            query_trait_conformance_const(
                                dm, eval_ctx, mst, trp_tid_m, sealed, enc_decl
                            ).verdict
                            == TriBool.yes
                        ):
                            return TriBool.yes
            if _alias_decl_has_std_trp_annotation(dm, mdu):
                return TriBool.yes
            if dm.arenas.decls.has_body(mdu):
                if case .some(acv_m) = dm.arenas.decls.get_body(
                    mdu
                ).comptime_value:
                    if case .type_val(it_m) = acv_m:
                        var sub_m = subst_type_with_base_const(
                            it_m, bt_tp, dm, sealed
                        )
                        return is_trivially_deinitable(
                            sub_m, dm, sealed, eval_ctx, enc_decl, depth + 1
                        )
                    elif case .symbolic_param_expr(spe_m) = acv_m:
                        if spe_m.is_valid() and Int(spe_m.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            var sub_pes_m = List[ParamExprId]()
                            var dc_tr_m_v = TraitRefId.INVALID
                            match dm.arenas.param_exprs.nodes[Int(spe_m.raw)]:
                                case .downcast(_, dc_tr_m):
                                    dc_tr_m_v = dc_tr_m
                                case .param_op(ParamOpCode.select, sel_sp_m, _):
                                    var sel_v_m = (
                                        dm.arenas.param_exprs.args_view(
                                            sel_sp_m
                                        )
                                    )
                                    if len(sel_v_m) == 3:
                                        sub_pes_m.append(sel_v_m[1])
                                        sub_pes_m.append(sel_v_m[2])
                                case _:
                                    pass
                            if dc_tr_m_v.is_valid():
                                if _trait_ref_is_trp(dm, dc_tr_m_v):
                                    return TriBool.yes
                                var found_dc = dm.arenas.types.find_interned(
                                    TypeKind.trait_type(dc_tr_m_v)
                                )
                                if found_dc.is_valid():
                                    return is_trivially_deinitable(
                                        found_dc,
                                        dm,
                                        sealed,
                                        eval_ctx,
                                        enc_decl,
                                        depth + 1,
                                    )
                                return TriBool.unknown
                            if len(sub_pes_m) == 2:
                                var all_arms_triv = True
                                for sai in range(2):
                                    if (
                                        _pe_arm_is_trivially_deinitable(
                                            sub_pes_m[sai],
                                            dm,
                                            sealed,
                                            eval_ctx,
                                            enc_decl,
                                            depth + 1,
                                        )
                                        != TriBool.yes
                                    ):
                                        all_arms_triv = False
                                        break
                                if all_arms_triv:
                                    return TriBool.yes
    if idx_tp.is_valid() and Int(idx_tp.raw) < len(dm.arenas.param_exprs.nodes):
        var idx_dc_tr = TraitRefId.INVALID
        var idx_sel_pes = List[ParamExprId]()
        match dm.arenas.param_exprs.nodes[Int(idx_tp.raw)]:
            case .downcast(_, dc_tr_i):
                idx_dc_tr = dc_tr_i
            case .param_op(ParamOpCode.select, sel_sp_i, _):
                var sel_v_i = dm.arenas.param_exprs.args_view(sel_sp_i)
                if len(sel_v_i) == 3:
                    idx_sel_pes.append(sel_v_i[1])
                    idx_sel_pes.append(sel_v_i[2])
            case _:
                pass
        if idx_dc_tr.is_valid():
            if _trait_ref_is_trp(dm, idx_dc_tr):
                return TriBool.yes
            var found_idc = dm.arenas.types.find_interned(
                TypeKind.trait_type(idx_dc_tr)
            )
            if (
                found_idc.is_valid()
                and is_trivially_deinitable(
                    found_idc, dm, sealed, eval_ctx, enc_decl, depth + 1
                )
                == TriBool.yes
            ):
                return TriBool.yes
        if len(idx_sel_pes) == 2:
            var all_idx_triv = True
            for isi in range(2):
                if (
                    _pe_arm_is_trivially_deinitable(
                        idx_sel_pes[isi],
                        dm,
                        sealed,
                        eval_ctx,
                        enc_decl,
                        depth + 1,
                    )
                    != TriBool.yes
                ):
                    all_idx_triv = False
                    break
            if all_idx_triv:
                return TriBool.yes
    if case .some(trp_tid_tp) = lookup_std_trait_type_const(
        dm, sealed, StdSymbolKind.trivial_register_passable
    ):
        if (
            query_trait_conformance_const(
                dm, eval_ctx, ct, trp_tid_tp, sealed, enc_decl
            ).verdict
            == TriBool.yes
        ):
            return TriBool.yes
    return TriBool.unknown


@inline(.never)
def _is_triv_deinit_struct(
    ct: TypeId,
    sd_raw: DeclId,
    pspan: SliceSpan,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> TriBool:
    var sd = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, sd_raw
    )
    if not dm.arenas.decls.is_valid_id(sd):
        return TriBool.unknown
    var ent = dm.arenas.decls.get_entry(sd).copy()
    if ent.is_erroneous:
        return TriBool.unknown
    if ent.kind == DeclKind.alias_decl:
        if dm.arenas.decls.has_body(sd):
            if case .some(acv) = dm.arenas.decls.get_body(sd).comptime_value:
                if case .type_val(it) = acv:
                    return is_trivially_deinitable(
                        it, dm, sealed, eval_ctx, enc_decl, depth + 1
                    )
        return TriBool.unknown
    if dm.arenas.decls.has_signature(sd):
        var sig = dm.arenas.decls.get_signature(sd).copy()
        if sig.type_convention == TypeConvention.register_passable_trivial:
            return TriBool.yes
    if ent.kind == DeclKind.enum_decl:
        if _decl_has_custom_member_fn(dm, sd, "__deinit__"):
            return TriBool.no
        var dres = evaluate_is_deinitable(
            ct, dm, sealed, eval_ctx, enc_decl, depth + 1
        )
        return TriBool.yes if dres.verdict == TriBool.yes else (
            TriBool.no if dres.verdict == TriBool.no else TriBool.unknown
        )
    # Stdlib wrappers whose trivial-deinit depends directly on type args
    if dm.is_std_package_decl(sd):
        var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
            sd, dm.arenas.decls, dm.arenas.interner
        )
        if (
            StdSymbols.is_optional_kind(sk)
            or sk == StdSymbolKind.maybe_uninit
            or sk == StdSymbolKind.tuple
            or sk == StdSymbolKind.variant
        ):
            var targ_res = _collect_type_args_from_param_span(dm, pspan)
            var targs = targ_res[0].copy()
            var has_pack = targ_res[1]
            if len(targs) == 0:
                return TriBool.yes if (
                    sk == StdSymbolKind.tuple and not has_pack
                ) else TriBool.unknown
            var acc = TriBool.yes
            for ti in range(len(targs)):
                var sub = is_trivially_deinitable(
                    targs[ti], dm, sealed, eval_ctx, enc_decl, depth + 1
                )
                acc = acc.logical_and(sub)
                if acc == TriBool.no:
                    return TriBool.no
            if has_pack and acc == TriBool.yes:
                return TriBool.unknown
            return acc
    # Explicit linear (`not Deinitable`) structs are NEVER trivially deinitable (`T4B-GAP-3`).
    var dres_lin = evaluate_is_deinitable(
        ct, dm, sealed, eval_ctx, enc_decl, depth + 1
    )
    if dres_lin.verdict == TriBool.no:
        return TriBool.no
    # Explicit `__unsafe_is_trivially_deinitable` comptime flag if present.
    # Mojo 1.3.0 ignores legacy `__del__is_trivial` on `.mojo_source` structs;
    # keep `.mojoc` fallback only for historical pre-1.3 artifacts.
    if dm.arenas.decls.has_signature(sd):
        var ms = dm.arenas.decls.get_signature(sd).members_scope
        if ms.is_valid():
            var is_source_struct = (
                dm.arenas.decls.get_entry(sd).source_kind
                == DeclOriginSource.mojo_source
            )
            var flag_names = List[String]()
            flag_names.append(String("__unsafe_is_trivially_deinitable"))
            if not is_source_struct:
                flag_names.append(String("__del__is_trivial"))
                flag_names.append(String("is_trivially_deinitable"))
            for fi in range(len(flag_names)):
                var dsym_opt = dm.arenas.interner.lookup(flag_names[fi])
                if not dsym_opt:
                    continue
                var dhits = dm.arenas.scopes.lookup_local(ms, dsym_opt.value())
                for hi in range(len(dhits)):
                    var hd = dhits[hi]
                    if dm.arenas.decls.is_valid_id(
                        hd
                    ) and dm.arenas.decls.has_body(hd):
                        var hbody = dm.arenas.decls.get_body(hd).copy()
                        if case .some(bv) = hbody.comptime_value:
                            if case .bool_val(is_triv) = bv:
                                return TriBool.yes if is_triv else TriBool.no
                        if hbody.init_expr.is_valid():
                            if case .some(rl) = dm.decl_ast_ref.find(hd):
                                if rl[0].is_valid() and Int(rl[0].raw) < len(
                                    dm.files.entries
                                ):
                                    var aidx_u = dm.files.entries[
                                        Int(rl[0].raw)
                                    ].ast_idx
                                    if aidx_u != 0xFFFF_FFFF and Int(
                                        aidx_u
                                    ) < len(dm.files.asts):
                                        ref hast = dm.files.asts[Int(aidx_u)]
                                        var hu = hast.unwrap_parens(
                                            hbody.init_expr
                                        )
                                        if hu.is_valid():
                                            if case .bool_lit(is_triv) = (
                                                hast.get_expr(hu).kind
                                            ):
                                                return (
                                                    TriBool.yes if is_triv else TriBool.no
                                                )
    # Check custom `__deinit__` or `__del__`
    if _decl_has_custom_member_fn(
        dm, sd, "__deinit__"
    ) or _decl_has_custom_member_fn(dm, sd, "__del__"):
        return TriBool.no
    # Check `TrivialRegisterPassable` conformance
    if case .some(trp_tid) = lookup_std_trait_type_const(
        dm, sealed, StdSymbolKind.trivial_register_passable
    ):
        var trp_q = query_trait_conformance_const(
            dm, eval_ctx, ct, trp_tid, sealed, enc_decl
        )
        if trp_q.verdict == TriBool.yes:
            return TriBool.yes
    # Check concrete/substituted fields recursively (Deliverable 4A: `subst_struct_field_type`)
    if dm.arenas.decls.has_body(sd):
        var chv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(sd).child_decls
        )
        var fds = List[DeclId]()
        for ci in range(len(chv)):
            if (
                dm.arenas.decls.is_valid_id(chv[ci])
                and dm.arenas.decls.get_entry(chv[ci]).kind
                == DeclKind.field_decl
            ):
                fds.append(chv[ci])
        var acc = TriBool.yes
        for fi in range(len(fds)):
            var fd = fds[fi]
            if dm.arenas.decls.has_signature(fd):
                var ft_raw = dm.arenas.decls.get_signature(fd).type_id
                var ft = subst_struct_field_type(
                    ft_raw, sd, pspan, dm, sealed, ct
                )
                var sub = is_trivially_deinitable(
                    ft, dm, sealed, eval_ctx, enc_decl, depth + 1
                )
                acc = acc.logical_and(sub)
                if acc == TriBool.no:
                    return TriBool.no
        return acc
    return TriBool.unknown


def is_trivially_deinitable(
    tid: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId = DeclId.INVALID,
    depth: Int = 0,
) -> TriBool:
    """Tri-state `IsTriviallyDeinitable[T]` query for partial-move & `MaybeUninit` checks.
    """
    if depth > 12:
        return TriBool.unknown
    var ct = _canon_tid(dm, tid)
    if not ct.is_valid() or dm.arenas.types.is_error_type(ct):
        return TriBool.unknown
    var tk = dm.arenas.types.get(ct).kind
    if _is_raw_trivial_type_kind(tk):
        return TriBool.yes
    match tk:
        case (
            .ref_type(_, _, _)
            | .ref_pack(_, _, _)
            | .fn_type(_, _, _, _)
            | .string_type()
        ):
            return TriBool.yes
        case .tuple_type(_) | .trait_type(_) | .trait_intersection(_):
            return _is_triv_deinit_tuple_or_trait(
                ct, tk, dm, sealed, eval_ctx, enc_decl, depth
            )
        case .param_decl_type(pd):
            return _is_triv_deinit_param_decl(
                ct, pd, dm, sealed, eval_ctx, enc_decl, depth
            )
        case .param_index_type(_, _):
            if case .some(trp_tid) = lookup_std_trait_type_const(
                dm, sealed, StdSymbolKind.trivial_register_passable
            ):
                if (
                    query_trait_conformance_const(
                        dm, eval_ctx, ct, trp_tid, sealed, enc_decl
                    ).verdict
                    == TriBool.yes
                ):
                    return TriBool.yes
            return TriBool.unknown
        case .type_projection(bt_tp, md_tp, idx_tp):
            return _is_triv_deinit_type_projection(
                ct, bt_tp, md_tp, idx_tp, dm, sealed, eval_ctx, enc_decl, depth
            )
        case .struct_type(sd_raw, pspan):
            return _is_triv_deinit_struct(
                ct, sd_raw, pspan, dm, sealed, eval_ctx, enc_decl, depth
            )
        case _:
            return TriBool.unknown


def is_trivial_register_passable(
    tid: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId = DeclId.INVALID,
    depth: Int = 0,
) -> TriBool:
    """Tri-state `TrivialRegisterPassable` check (treats raw MLIR/SIMD/origin/pointer
    primitives as TRP and returns `unknown` on symbolic/generic types to avoid FPs).
    """
    if depth > 12:
        return TriBool.unknown
    var ct = _canon_tid(dm, tid)
    if not ct.is_valid() or dm.arenas.types.is_error_type(ct):
        return TriBool.unknown
    var tk = dm.arenas.types.get(ct).kind
    if _is_raw_trivial_type_kind(tk):
        return TriBool.yes
    match tk:
        case .fn_type(_, _, _, midx):
            if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
                var fm = dm.arenas.types.fn_metadata(midx)
                return TriBool.yes if fm.is_thin else TriBool.no
            return TriBool.yes
        case .ref_type(_, _, _):
            return TriBool.yes
        case .ref_pack(_, _, _):
            return TriBool.no
        case .param_decl_type(_) | .param_index_type(_, _) | .type_projection(
            _, _, _
        ) | .some_trait(_) | .trait_type(_) | .trait_intersection(_):
            return TriBool.unknown
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_raw
            )
            if not dm.arenas.decls.is_valid_id(sd):
                return TriBool.unknown
            var ent = dm.arenas.decls.get_entry(sd).copy()
            if ent.is_erroneous:
                return TriBool.unknown
            if ent.kind == DeclKind.alias_decl:
                if dm.arenas.decls.has_body(sd):
                    if case .some(acv) = dm.arenas.decls.get_body(
                        sd
                    ).comptime_value:
                        if case .type_val(it) = acv:
                            return is_trivial_register_passable(
                                it, dm, sealed, eval_ctx, enc_decl, depth + 1
                            )
                return TriBool.unknown
            if dm.arenas.decls.has_signature(sd):
                var sig = dm.arenas.decls.get_signature(sd).copy()
                if (
                    sig.type_convention
                    == TypeConvention.register_passable_trivial
                ):
                    return TriBool.yes
            if case .some(trp_tid) = lookup_std_trait_type_const(
                dm, sealed, StdSymbolKind.trivial_register_passable
            ):
                var q = query_trait_conformance_const(
                    dm, eval_ctx, ct, trp_tid, sealed, enc_decl
                )
                return q.verdict
            return TriBool.unknown
        case .tuple_type(espan):
            var ev_raw = dm.arenas.types.type_slice_view(espan)
            var ev = List[TypeId](capacity=len(ev_raw))
            for i in range(len(ev_raw)):
                ev.append(ev_raw[i])
            var acc = TriBool.yes
            for i in range(len(ev)):
                var sub = is_trivial_register_passable(
                    ev[i], dm, sealed, eval_ctx, enc_decl, depth + 1
                )
                acc = acc.logical_and(sub)
                if acc == TriBool.no:
                    return TriBool.no
            return acc
        case _:
            return TriBool.unknown


def _unwrap_pe_for_deinit(
    pe_in: ParamExprId, dm: DeclMaterializer
) -> ParamExprId:
    var cur = pe_in
    var hops = 0
    while (
        hops < 8
        and cur.is_valid()
        and Int(cur.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        hops += 1
        var nk = dm.arenas.param_exprs.nodes[Int(cur.raw)]
        if case .value(.symbolic_param_expr(inn)) = nk:
            if inn == cur:
                break
            cur = inn
        elif case .upcast(inn, _) = nk:
            if inn == cur:
                break
            cur = inn
        elif case .downcast(inn, _) = nk:
            if inn == cur:
                break
            cur = inn
        else:
            break
    return cur


@inline(.never)
def _eval_pe_deinit_param_op(
    opc_s: ParamOpCode,
    asp_s: SliceSpan,
    bt_d: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> Optional[DeinitabilityResult]:
    if opc_s != ParamOpCode.select:
        return None
    var sav_s = dm.arenas.param_exprs._snapshot_args(asp_s)
    if len(sav_s) != 3:
        return None
    var cond_pe = sav_s[0]
    var t_pe = sav_s[1]
    var f_pe = sav_s[2]
    var cv_s = prove_bool_expr(
        eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        PValue.symbolic_param_expr(cond_pe),
    )
    if cv_s == TriBool.yes:
        return _evaluate_pe_is_deinitable(
            t_pe, bt_d, dm, sealed, eval_ctx, enc_decl, depth + 1
        )
    if cv_s == TriBool.no:
        return _evaluate_pe_is_deinitable(
            f_pe, bt_d, dm, sealed, eval_ctx, enc_decl, depth + 1
        )
    var t_opt = _evaluate_pe_is_deinitable(
        t_pe, bt_d, dm, sealed, eval_ctx, enc_decl, depth + 1
    )
    var f_opt = _evaluate_pe_is_deinitable(
        f_pe, bt_d, dm, sealed, eval_ctx, enc_decl, depth + 1
    )
    if case .some(tv_s) = t_opt:
        if tv_s.verdict == TriBool.no:
            return Optional[DeinitabilityResult](tv_s.copy())
    if case .some(fv_s) = f_opt:
        if fv_s.verdict == TriBool.no:
            return Optional[DeinitabilityResult](fv_s.copy())
    if case .some(tv_s2) = t_opt:
        if case .some(fv_s2) = f_opt:
            if tv_s2.verdict == TriBool.yes and fv_s2.verdict == TriBool.yes:
                return Optional[DeinitabilityResult](tv_s2.copy())
            return Optional[DeinitabilityResult](
                DeinitabilityResult(
                    TriBool.unknown,
                    0,
                    tv_s2.type_name,
                    DeclId.INVALID,
                    True,
                    False,
                )
            )
    return None


@inline(.never)
def _eval_pe_deinit_param_list_get(
    cur: ParamExprId,
    list_pe: ParamExprId,
    type_t_id: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> Optional[DeinitabilityResult]:
    # T4B-R3 #2a: check `where conforms_to(Ts[0], Deinitable)` first,
    # then unwrap `std.TypeList[Trait=Tr, ...]` / `param_list_type(Tr)`.
    if eval_ctx.assumptions.has_assumptions():
        if case .some(deinit_tid_pl) = lookup_std_trait_type_const(
            dm, sealed, StdSymbolKind.deinitable
        ):
            if case .trait_type(deinit_tr_pl) = dm.arenas.types.get(
                deinit_tid_pl
            ).kind:
                if (
                    eval_ctx.assumptions.conforms_under_assumptions(
                        cur, deinit_tr_pl, dm.arenas.traits
                    )
                    == TriBool.yes
                ):
                    return Optional[DeinitabilityResult](
                        DeinitabilityResult(
                            TriBool.yes,
                            0,
                            "<param_list_elem>",
                            DeclId.INVALID,
                            False,
                            False,
                        )
                    )
            var found_tp_pl = dm.arenas.types.find_interned(
                TypeKind.type_projection(TypeId.INVALID, DeclId.INVALID, cur)
            )
            if found_tp_pl.is_valid():
                var q_pl = query_trait_conformance_const(
                    dm, eval_ctx, found_tp_pl, deinit_tid_pl, sealed, enc_decl
                )
                if q_pl.verdict == TriBool.yes:
                    return Optional[DeinitabilityResult](
                        DeinitabilityResult(
                            TriBool.yes,
                            0,
                            format_type_short(found_tp_pl, dm),
                            DeclId.INVALID,
                            False,
                            False,
                        )
                    )
    var lp_cur = list_pe
    var lp_hops = 0
    while (
        lp_hops < 8
        and lp_cur.is_valid()
        and Int(lp_cur.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        lp_hops += 1
        var ln = dm.arenas.param_exprs.nodes[Int(lp_cur.raw)]
        if case .struct_extract_named(se_in, _, _) = ln:
            lp_cur = se_in
        elif case .struct_extract(se_in, _, _) = ln:
            lp_cur = se_in
        elif case .upcast(se_in, _) = ln:
            lp_cur = se_in
        elif case .downcast(se_in, _) = ln:
            lp_cur = se_in
        elif case .unpacked(se_in) = ln:
            lp_cur = se_in
        elif case .value(.symbolic_param_expr(se_in)) = ln:
            lp_cur = se_in
        elif case .value(.param_list_val(_, pl_vsp)) = ln:
            var pl_vv = dm.arenas.param_exprs.args_view(pl_vsp)
            if len(pl_vv) == 1:
                lp_cur = pl_vv[0]
            else:
                break
        elif case .param_list_concat(pl_csp, _) = ln:
            var pl_cv = dm.arenas.param_exprs.args_view(pl_csp)
            if len(pl_cv) == 1:
                lp_cur = pl_cv[0]
            else:
                break
        else:
            break
    var lp_el_t = TypeId.INVALID
    if lp_cur.is_valid() and Int(lp_cur.raw) < len(dm.arenas.param_exprs.nodes):
        var lp_tid = TypeId.INVALID
        var lp_pd = DeclId.INVALID
        match dm.arenas.param_exprs.nodes[Int(lp_cur.raw)]:
            case .param_decl_ref(pd_lp, pt_lp):
                var pd_lp_c = pd_lp
                var pt_lp_c = pt_lp
                lp_pd = unwrap_import_decl_cached(
                    dm.arenas.decls, dm.import_resolved_target, pd_lp_c
                )
                lp_tid = pt_lp_c
            case .param_index_ref(_, _, pt_lp):
                lp_tid = pt_lp
            case .value(.param_list_val(el_lp, _)):
                if el_lp.is_valid() and el_lp != type_t_id:
                    lp_el_t = el_lp
            case _:
                pass
        if (
            not lp_el_t.is_valid()
            and (not lp_tid.is_valid() or lp_tid == type_t_id)
            and dm.arenas.decls.is_valid_id(lp_pd)
            and dm.arenas.decls.has_signature(lp_pd)
        ):
            lp_tid = dm.arenas.decls.get_signature(lp_pd).type_id
        if not lp_el_t.is_valid() and lp_tid.is_valid():
            var lp_tc = _canon_tid(dm, lp_tid)
            if lp_tc.is_valid() and Int(lp_tc.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .meta_type(mt_lp) = dm.arenas.types.get(lp_tc).kind:
                    lp_tc = _canon_tid(dm, mt_lp)
            if lp_tc.is_valid() and Int(lp_tc.raw) < Int(
                dm.arenas.types.count()
            ):
                match dm.arenas.types.get(lp_tc).kind:
                    case .param_list_type(el_lp2):
                        lp_el_t = el_lp2
                    case .trait_type(_) | .trait_intersection(_):
                        lp_el_t = lp_tc
                    case .struct_type(tl_sd_r, tl_psp):
                        var tl_psp_c = tl_psp
                        var tl_sd = unwrap_import_decl_cached(
                            dm.arenas.decls, dm.import_resolved_target, tl_sd_r
                        )
                        if (
                            is_std_decl_kind(dm, tl_sd, StdSymbolKind.type_list)
                            and not tl_psp_c.is_empty()
                        ):
                            var tl_pv = dm.arenas.types.param_slice_view(
                                tl_psp_c
                            )
                            if len(tl_pv) > 0:
                                var tl0 = tl_pv[0]
                                var tl0_h = 0
                                while (
                                    tl0_h < 4
                                    and tl0.is_valid()
                                    and Int(tl0.raw)
                                    < len(dm.arenas.param_exprs.nodes)
                                ):
                                    tl0_h += 1
                                    var tn0 = dm.arenas.param_exprs.nodes[
                                        Int(tl0.raw)
                                    ]
                                    if case .upcast(in0, _) = tn0:
                                        tl0 = in0
                                    elif case .downcast(in0, _) = tn0:
                                        tl0 = in0
                                    elif case .value(
                                        .symbolic_param_expr(in0)
                                    ) = tn0:
                                        tl0 = in0
                                    else:
                                        break
                                if tl0.is_valid() and Int(tl0.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    match dm.arenas.param_exprs.nodes[
                                        Int(tl0.raw)
                                    ]:
                                        case (
                                            .value(.type_val(tr_el))
                                            | .value(.singleton_val(tr_el))
                                            | .type_param(tr_el, _)
                                        ):
                                            lp_el_t = tr_el
                                        case _:
                                            pass
                    case _:
                        pass
    if lp_el_t.is_valid():
        var el_res = evaluate_is_deinitable(
            lp_el_t, dm, sealed, eval_ctx, enc_decl, depth + 1
        )
        return Optional[DeinitabilityResult](el_res^)
    return None


@inline(.never)
def _eval_pe_deinit_apply(
    cal_pe: ParamExprId,
    bt_d: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> Optional[DeinitabilityResult]:
    var cal_d = DeclId.INVALID
    if cal_pe.is_valid() and Int(cal_pe.raw) < len(dm.arenas.param_exprs.nodes):
        var cnk = dm.arenas.param_exprs.nodes[Int(cal_pe.raw)]
        if case .param_decl_ref(cd0, _) = cnk:
            cal_d = cd0
        elif case .value(.generator_val(cd1, _)) = cnk:
            cal_d = cd1
    if dm.arenas.decls.is_valid_id(cal_d):
        var cal_u = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, cal_d
        )
        if dm.arenas.decls.is_valid_id(cal_u) and dm.arenas.decls.has_body(
            cal_u
        ):
            if case .some(acv_a) = dm.arenas.decls.get_body(
                cal_u
            ).comptime_value:
                match acv_a:
                    case .type_val(it_a) | .singleton_val(it_a):
                        return evaluate_is_deinitable(
                            it_a, dm, sealed, eval_ctx, enc_decl, depth + 1
                        )
                    case .symbolic_param_expr(spe_a):
                        return _evaluate_pe_is_deinitable(
                            spe_a,
                            bt_d,
                            dm,
                            sealed,
                            eval_ctx,
                            enc_decl,
                            depth + 1,
                        )
                    case _:
                        pass
    return None


def _evaluate_pe_is_deinitable(
    pe_in: ParamExprId,
    bt_d: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> Optional[DeinitabilityResult]:
    if depth > 12 or not pe_in.is_valid():
        return None
    var cur = _unwrap_pe_for_deinit(pe_in, dm)
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    var type_t_id = (
        sealed.type_type_tid if sealed.type_type_tid.is_valid() else dm.arenas.types.find_type_type()
    )
    match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
        case (
            .value(.type_val(it_p))
            | .value(.singleton_val(it_p))
            | .type_param(it_p, _)
        ):
            var sub_p = subst_type_with_base_const(
                it_p, bt_d, dm, sealed
            ) if bt_d.is_valid() else it_p
            return evaluate_is_deinitable(
                sub_p, dm, sealed, eval_ctx, enc_decl, depth + 1
            )
        case .param_op(opc_s, asp_s, _):
            return _eval_pe_deinit_param_op(
                opc_s, asp_s, bt_d, dm, sealed, eval_ctx, enc_decl, depth
            )
        case .param_list_get(list_pe, _, _):
            return _eval_pe_deinit_param_list_get(
                cur, list_pe, type_t_id, dm, sealed, eval_ctx, enc_decl, depth
            )
        case .param_decl_ref(pd_p, pt_p):
            var found_pd = dm.arenas.types.find_interned(
                TypeKind.param_decl_type(pd_p)
            )
            var t_use = found_pd if found_pd.is_valid() else (
                pt_p if (
                    pt_p.is_valid() and pt_p != type_t_id
                ) else TypeId.INVALID
            )
            if t_use.is_valid():
                return evaluate_is_deinitable(
                    t_use, dm, sealed, eval_ctx, enc_decl, depth + 1
                )
            return None
        case .param_index_ref(dep_p, idx_p, pt_p):
            var found_pi = dm.arenas.types.find_interned(
                TypeKind.param_index_type(dep_p, idx_p)
            )
            var t_use = found_pi if found_pi.is_valid() else (
                pt_p if (
                    pt_p.is_valid() and pt_p != type_t_id
                ) else TypeId.INVALID
            )
            if t_use.is_valid():
                return evaluate_is_deinitable(
                    t_use, dm, sealed, eval_ctx, enc_decl, depth + 1
                )
            return None
        case .apply(cal_pe, _, _):
            return _eval_pe_deinit_apply(
                cal_pe, bt_d, dm, sealed, eval_ctx, enc_decl, depth
            )
        case _:
            return None


def _deinit_simple(
    verdict: TriBool, name: String, is_poisoned: Bool = False
) -> DeinitabilityResult:
    return DeinitabilityResult(
        verdict, 0, name, DeclId.INVALID, False, False, is_poisoned=is_poisoned
    )


@inline(.never)
def _eval_deinit_tuple(
    espan: SliceSpan,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> DeinitabilityResult:
    var ev_raw = dm.arenas.types.type_slice_view(espan)
    var ev = List[TypeId](capacity=len(ev_raw))
    for i in range(len(ev_raw)):
        ev.append(ev_raw[i])
    var acc = TriBool.yes
    var first_msg = UInt32(0)
    var any_poison = False
    for i in range(len(ev)):
        var sub = evaluate_is_deinitable(
            ev[i], dm, sealed, eval_ctx, enc_decl, depth + 1
        )
        if sub.is_poisoned:
            any_poison = True
        acc = acc.logical_and(sub.verdict)
        if sub.verdict != TriBool.yes and first_msg == 0:
            first_msg = sub.else_message_sym
    if acc != TriBool.yes:
        # Prefer stdlib `Tuple`'s custom `else` message if available in `std.mojoc`
        var tup_msg = UInt32(0)
        var tup_decl = DeclId.INVALID
        var is_direct = False
        if case .some(td) = lookup_std_struct_decl_const(
            dm, sealed, StdSymbolKind.tuple
        ):
            tup_decl = td
            var tup_info = _extract_deinit_else_msg_from_decl(dm, td)
            if tup_info[0] != 0:
                tup_msg = tup_info[0]
                is_direct = True
        var chosen_msg = tup_msg if tup_msg != 0 else first_msg
        return DeinitabilityResult(
            acc,
            chosen_msg,
            "Tuple",
            tup_decl,
            True,
            is_direct,
            is_poisoned=any_poison,
        )
    return DeinitabilityResult(
        TriBool.yes, 0, "Tuple", DeclId.INVALID, False, False
    )


@inline(.never)
def _eval_deinit_trait(
    ct: TypeId, tref: TraitRefId, dm: DeclMaterializer
) -> DeinitabilityResult:
    if _trait_ref_is_deinitable(dm, tref) or (
        tref.is_valid()
        and Int(tref.raw) < Int(dm.arenas.traits.count())
        and dm.arenas.traits.get(tref).is_closure_trait
    ):
        return _deinit_simple(TriBool.yes, format_type_short(ct, dm))
    var tr_msg = UInt32(0)
    var tr_d = DeclId.INVALID
    if tref.is_valid() and Int(tref.raw) < Int(dm.arenas.traits.count()):
        tr_d = unwrap_import_decl_cached(
            dm.arenas.decls,
            dm.import_resolved_target,
            dm.arenas.traits.get(tref).decl,
        )
        if dm.arenas.decls.is_valid_id(tr_d) and dm.arenas.decls.has_signature(
            tr_d
        ):
            tr_msg = dm.arenas.decls.get_signature(tr_d).linear_error_msg_sym
    return DeinitabilityResult(
        TriBool.no, tr_msg, format_type_short(ct, dm), tr_d, False, tr_msg != 0
    )


@inline(.never)
def _eval_deinit_trait_intersection(
    ct: TypeId, tspan: SliceSpan, dm: DeclMaterializer
) -> DeinitabilityResult:
    # `A & B` is Deinitable if ANY member refines `Deinitable` (`08` §1.2 #2)
    var tv = dm.arenas.types.trait_ref_slice_view(tspan)
    var tlist = List[TraitRefId](capacity=len(tv))
    for i in range(len(tv)):
        tlist.append(tv[i])
    var first_msg = UInt32(0)
    for i in range(len(tlist)):
        if _trait_ref_is_deinitable(dm, tlist[i]):
            return _deinit_simple(TriBool.yes, format_type_short(ct, dm))
        if (
            first_msg == 0
            and tlist[i].is_valid()
            and Int(tlist[i].raw) < Int(dm.arenas.traits.count())
        ):
            var td = unwrap_import_decl_cached(
                dm.arenas.decls,
                dm.import_resolved_target,
                dm.arenas.traits.get(tlist[i]).decl,
            )
            if dm.arenas.decls.is_valid_id(
                td
            ) and dm.arenas.decls.has_signature(td):
                first_msg = dm.arenas.decls.get_signature(
                    td
                ).linear_error_msg_sym
    return DeinitabilityResult(
        TriBool.no,
        first_msg,
        format_type_short(ct, dm),
        DeclId.INVALID,
        False,
        first_msg != 0,
    )


@inline(.never)
def _eval_deinit_param_decl(
    ct: TypeId,
    pd: DeclId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> DeinitabilityResult:
    var pnm = format_type_short(ct, dm)
    if (
        dm.arenas.decls.is_valid_id(pd)
        and dm.arenas.decls.get_entry(pd).kind == DeclKind.alias_decl
    ):
        if dm.arenas.decls.has_body(pd):
            if case .some(acv) = dm.arenas.decls.get_body(pd).comptime_value:
                if case .type_val(it) = acv:
                    return evaluate_is_deinitable(
                        it, dm, sealed, eval_ctx, enc_decl, depth + 1
                    )
        # T4B-R3 #2b: an abstract associated `comptime Elem: Movable`
        # inside a trait without `Deinitable` is NOT implicitly Deinitable!
        var pd_par = dm.arenas.decls.get_entry(pd).parent_decl
        if (
            dm.arenas.decls.is_valid_id(pd_par)
            and dm.arenas.decls.get_entry(pd_par).kind == DeclKind.trait_decl
            and dm.arenas.decls.has_signature(pd)
        ):
            var abt = _canon_tid(dm, dm.arenas.decls.get_signature(pd).type_id)
            if abt.is_valid() and Int(abt.raw) < Int(dm.arenas.types.count()):
                if case .meta_type(abt_in) = dm.arenas.types.get(abt).kind:
                    abt = _canon_tid(dm, abt_in)
            if abt.is_valid() and Int(abt.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(abt).kind:
                    case .trait_type(abt_tr):
                        if not _trait_ref_is_deinitable(dm, abt_tr):
                            return DeinitabilityResult(
                                TriBool.no, 0, pnm, pd, False, False
                            )
                    case .trait_intersection(abt_sp):
                        var abt_tv = dm.arenas.types.trait_ref_slice_view(
                            abt_sp
                        )
                        var any_ab_d = False
                        for abi in range(len(abt_tv)):
                            if _trait_ref_is_deinitable(dm, abt_tv[abi]):
                                any_ab_d = True
                                break
                        if not any_ab_d:
                            return DeinitabilityResult(
                                TriBool.no, 0, pnm, pd, False, False
                            )
                    case _:
                        pass
        return DeinitabilityResult(TriBool.unknown, 0, pnm, pd, False, False)
    if case .some(deinit_tid) = lookup_std_trait_type_const(
        dm, sealed, StdSymbolKind.deinitable
    ):
        var q = query_trait_conformance_const(
            dm, eval_ctx, ct, deinit_tid, sealed, enc_decl
        )
        if q.verdict == TriBool.yes:
            return _deinit_simple(TriBool.yes, pnm)
        if q.verdict == TriBool.no:
            return _deinit_simple(TriBool.no, pnm)
        # Inside a generic body, a type param `T: AnyType` whose declared bound
        # does NOT refine `Deinitable` (and has no `where conforms_to(T, Deinitable)`)
        # is non-`Deinitable` (`08` §1.2).
        if dm.arenas.decls.is_valid_id(pd) and dm.arenas.decls.has_signature(
            pd
        ):
            var b_tid = _canon_tid(
                dm, dm.arenas.decls.get_signature(pd).type_id
            )
            if b_tid.is_valid():
                match dm.arenas.types.get(b_tid).kind:
                    case .trait_type(btref):
                        if not _trait_ref_is_deinitable(dm, btref):
                            return _deinit_simple(TriBool.no, pnm)
                    case .trait_intersection(btsp):
                        var btv = dm.arenas.types.trait_ref_slice_view(btsp)
                        var any_d = False
                        for bi in range(len(btv)):
                            if _trait_ref_is_deinitable(dm, btv[bi]):
                                any_d = True
                                break
                        if not any_d:
                            return _deinit_simple(TriBool.no, pnm)
                    case .fn_type(_, _, _, _):
                        return _deinit_simple(TriBool.yes, pnm)
                    case _:
                        pass
        return _deinit_simple(q.verdict, pnm)
    return _deinit_simple(TriBool.unknown, pnm)


@inline(.never)
def _eval_deinit_param_index(
    ct: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
) -> DeinitabilityResult:
    var pnm = format_type_short(ct, dm)
    if case .some(deinit_tid) = lookup_std_trait_type_const(
        dm, sealed, StdSymbolKind.deinitable
    ):
        var q = query_trait_conformance_const(
            dm, eval_ctx, ct, deinit_tid, sealed, enc_decl
        )
        if q.verdict == TriBool.yes:
            return _deinit_simple(TriBool.yes, pnm)
        return _deinit_simple(TriBool.no, pnm)
    return _deinit_simple(TriBool.unknown, pnm)


@inline(.never)
def _eval_deinit_struct_std_container(
    sd: DeclId,
    pspan: SliceSpan,
    tname: String,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
    mut verdict: TriBool,
    mut is_cond: Bool,
    mut is_unexpanded_tuple_pack: Bool,
    mut std_arg_unk: Bool,
) -> Optional[DeinitabilityResult]:
    var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
        sd, dm.arenas.decls, dm.arenas.interner
    )
    if (
        StdSymbols.is_optional_kind(sk)
        or sk == StdSymbolKind.tuple
        or sk == StdSymbolKind.variant
        or sk == StdSymbolKind.list
        or sk == StdSymbolKind.set
        or sk == StdSymbolKind.dict
        or sk == StdSymbolKind.array
    ):
        var targ_res = _collect_type_args_from_param_span(dm, pspan)
        var targs = targ_res[0].copy()
        var has_pack = targ_res[1]
        var any_arg_no = False
        var any_arg_unk = False
        var any_arg_poison = False
        for ti in range(len(targs)):
            var ares = evaluate_is_deinitable(
                targs[ti], dm, sealed, eval_ctx, enc_decl, depth + 1
            )
            if ares.is_poisoned:
                any_arg_poison = True
            if ares.verdict == TriBool.no:
                any_arg_no = True
            elif ares.verdict == TriBool.unknown:
                any_arg_unk = True
        if any_arg_no:
            verdict = TriBool.no
            is_cond = True
        elif any_arg_poison:
            return Optional[DeinitabilityResult](
                DeinitabilityResult(
                    TriBool.unknown,
                    0,
                    tname,
                    sd,
                    is_cond,
                    False,
                    is_poisoned=True,
                )
            )
        elif any_arg_unk:
            verdict = TriBool.unknown
            is_cond = True
            std_arg_unk = True
        elif (
            len(targs) > 0
            and not any_arg_no
            and not any_arg_unk
            and not has_pack
        ):
            verdict = TriBool.yes
        elif (sk == StdSymbolKind.tuple or sk == StdSymbolKind.variant) and len(
            targs
        ) == 0:
            if pspan.is_empty():
                verdict = TriBool.yes
            elif verdict == TriBool.unknown or (
                sk == StdSymbolKind.variant and verdict == TriBool.no
            ):
                if _tuple_pack_is_unexpanded_or_deinitable(dm, pspan):
                    if sk == StdSymbolKind.variant and verdict == TriBool.no:
                        verdict = TriBool.yes
                    else:
                        is_unexpanded_tuple_pack = True
                else:
                    verdict = TriBool.no
                    is_cond = True
    elif sk == StdSymbolKind.maybe_uninit:
        var pv_mu = dm.arenas.types.param_slice_view(pspan)
        var direct_mu_triv = TriBool.unknown
        if len(pv_mu) == 1:
            direct_mu_triv = _pe_arm_is_trivially_deinitable(
                pv_mu[0], dm, sealed, eval_ctx, enc_decl, depth + 1
            )
        if direct_mu_triv == TriBool.yes:
            verdict = TriBool.yes
            is_cond = True
        else:
            var targ_res = _collect_type_args_from_param_span(dm, pspan)
            if len(targ_res[0]) > 0:
                var all_triv = TriBool.yes
                for mti in range(len(targ_res[0])):
                    var mt = _canon_tid(dm, targ_res[0][mti])
                    if not mt.is_valid() or dm.arenas.types.is_error_type(mt):
                        return Optional[DeinitabilityResult](
                            DeinitabilityResult(
                                TriBool.unknown,
                                0,
                                tname,
                                sd,
                                True,
                                False,
                                is_poisoned=True,
                            )
                        )
                    var m_triv = is_trivially_deinitable(
                        mt, dm, sealed, eval_ctx, enc_decl, depth + 1
                    )
                    all_triv = all_triv.logical_and(m_triv)
                    if all_triv == TriBool.no:
                        break
                verdict = TriBool.yes if all_triv == TriBool.yes else TriBool.no
                is_cond = True
    return None


@inline(.never)
def _eval_deinit_struct(
    ct: TypeId,
    sd_raw: DeclId,
    pspan: SliceSpan,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> DeinitabilityResult:
    var sd = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, sd_raw
    )
    if not dm.arenas.decls.is_valid_id(sd):
        return _deinit_simple(
            TriBool.unknown, format_type_short(ct, dm), is_poisoned=True
        )
    var ent = dm.arenas.decls.get_entry(sd).copy()
    if ent.is_erroneous:
        return DeinitabilityResult(
            TriBool.unknown, 0, "<error>", sd, False, False, is_poisoned=True
        )
    if ent.kind == DeclKind.alias_decl:
        if dm.arenas.decls.has_body(sd):
            if case .some(acv) = dm.arenas.decls.get_body(sd).comptime_value:
                if case .type_val(it) = acv:
                    return evaluate_is_deinitable(
                        it, dm, sealed, eval_ctx, enc_decl, depth + 1
                    )
        return DeinitabilityResult(
            TriBool.unknown, 0, format_type_short(ct, dm), sd, False, False
        )
    var tname = String(dm.arenas.interner.resolve_ref(ent.name_sym))
    if dm.arenas.decls.has_signature(sd):
        if (
            dm.arenas.decls.get_signature(sd).type_convention
            == TypeConvention.register_passable_trivial
        ):
            return DeinitabilityResult(TriBool.yes, 0, tname, sd, False, False)

    var verdict = TriBool.unknown
    var msg_sym = UInt32(0)
    var is_direct = False
    var decl_info = _extract_deinit_else_msg_from_decl(dm, sd)
    var is_cond = decl_info[1]
    var is_unexpanded_tuple_pack = False
    var std_arg_unk = False
    var has_deinit_trait = False

    if case .some(deinit_tid) = lookup_std_trait_type_const(
        dm, sealed, StdSymbolKind.deinitable
    ):
        has_deinit_trait = True
        var qres = query_trait_conformance_const(
            dm,
            eval_ctx,
            ct,
            deinit_tid,
            sealed,
            enc_decl,
            collect_details=True,
        )
        verdict = qres.verdict
        if verdict != TriBool.yes:
            # Priority 1: `failing_constraints` `else_message_sym`
            if not qres.failing_constraints.is_empty():
                var fc_v = qres.failing_constraints.view(
                    ImmSpan(dm.arenas.conformances.constraint_pool)
                )
                for fi in range(len(fc_v)):
                    var cid = fc_v[fi]
                    if dm.arenas.constraints.is_valid_id(cid):
                        var cnode = dm.arenas.constraints.get(cid)
                        if cnode.else_message_sym != 0:
                            msg_sym = cnode.else_message_sym
                            is_direct = True
                            break

    # Sound verification for stdlib conditional containers (`Optional`, `Tuple`, `Variant`, `List`, `Set`, `Dict`, `Array`, `InlineArray`, `MaybeUninit`)
    if dm.is_std_package_decl(sd):
        if case .some(std_early) = _eval_deinit_struct_std_container(
            sd,
            pspan,
            tname,
            dm,
            sealed,
            eval_ctx,
            enc_decl,
            depth,
            verdict,
            is_cond,
            is_unexpanded_tuple_pack,
            std_arg_unk,
        ):
            return std_early.copy()

    # Generic user structs (`Box[Linear]`): substitute `pspan` into fields when
    # there is no custom `__del__`/`__deinit__` so compiler-injected `Deinitable`
    # reflects non-`Deinitable` substituted fields.
    if (
        verdict == TriBool.yes
        and not pspan.is_empty()
        and ent.kind == DeclKind.struct_decl
        and not dm.is_std_package_decl(sd)
        and not _decl_has_custom_member_fn(dm, sd, "__deinit__")
        and not _decl_has_custom_member_fn(dm, sd, "__del__")
        and dm.arenas.decls.has_body(sd)
    ):
        var chv_f = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(sd).child_decls
        )
        for ci_f in range(len(chv_f)):
            var fd_f = chv_f[ci_f]
            if (
                not dm.arenas.decls.is_valid_id(fd_f)
                or dm.arenas.decls.get_entry(fd_f).kind != DeclKind.field_decl
                or not dm.arenas.decls.has_signature(fd_f)
            ):
                continue
            var ft_raw = dm.arenas.decls.get_signature(fd_f).type_id
            if not ft_raw.is_valid():
                continue
            var ft_sub = subst_struct_field_type(
                ft_raw, sd, pspan, dm, sealed, ct
            )
            if ft_sub.is_valid() and ft_sub != ft_raw:
                var fres = evaluate_is_deinitable(
                    ft_sub, dm, sealed, eval_ctx, enc_decl, depth + 1
                )
                if fres.verdict == TriBool.no:
                    verdict = TriBool.no
                    is_cond = True
                    if msg_sym == 0 and fres.else_message_sym != 0:
                        msg_sym = fres.else_message_sym
                        is_direct = False
                    break

    # An explicit conditional `Deinitable where cond` whose condition failed
    # to prove `TriBool.yes` (`CondBox[N]`, `CondLin[T]`, etc.) is conservatively
    # non-`Deinitable` (`08` §1.2 #2) unless a type arg is poisoned/unknown or
    # an unexpanded variadic `Tuple` pack is present.
    if (
        has_deinit_trait
        and is_cond
        and verdict == TriBool.unknown
        and not is_unexpanded_tuple_pack
        and not std_arg_unk
    ):
        var has_poison_arg = False
        if not pspan.is_empty():
            var pargs = _collect_type_args_from_param_span(dm, pspan)[0].copy()
            for pi_a in range(len(pargs)):
                var pt_c = _canon_tid(dm, pargs[pi_a])
                if not pt_c.is_valid() or dm.arenas.types.is_error_type(pt_c):
                    has_poison_arg = True
                    break
        if has_poison_arg:
            return DeinitabilityResult(
                TriBool.unknown, 0, tname, sd, is_cond, False, is_poisoned=True
            )
        verdict = TriBool.no

    if verdict == TriBool.yes:
        return DeinitabilityResult(TriBool.yes, 0, tname, sd, False, False)

    # Priority 2 & 3: `DeclSignature` / `ConformanceArena` `Deinitable` `else_message_sym` or `linear_error_msg_sym`
    if msg_sym == 0 and decl_info[0] != 0:
        msg_sym = decl_info[0]
        is_direct = True

    # Priority 4: General generic propagation from failing concrete type arg(s)
    # while preserving the outer wrapper's `type_name` (e.g., `"Optional"`).
    if msg_sym == 0 and not pspan.is_empty():
        var targ_res = _collect_type_args_from_param_span(dm, pspan)
        var targs = targ_res[0].copy()
        for ti in range(len(targs)):
            var ares = evaluate_is_deinitable(
                targs[ti], dm, sealed, eval_ctx, enc_decl, depth + 1
            )
            if ares.verdict != TriBool.yes and ares.else_message_sym != 0:
                msg_sym = ares.else_message_sym
                is_direct = False
                break

    return DeinitabilityResult(verdict, msg_sym, tname, sd, is_cond, is_direct)


@inline(.never)
def _eval_deinit_type_proj_assumptions(
    dm: DeclMaterializer, eval_ctx: EvalContext, bt_d: TypeId, mdu_d: DeclId
) -> Bool:
    # Match `where conforms_to(X.Element, ... & Deinitable)`
    # even across `type_of(iterable).IteratorOwnedType.Element`
    # or unnormalized `bt_d` representations (`_stubs`, `bool`).
    var mdu_sym = dm.arenas.decls.get_entry(mdu_d).name_sym
    var bt_pd_opt = DeclId.INVALID
    var btc_a = _canon_tid(dm, bt_d)
    if btc_a.is_valid() and Int(btc_a.raw) < Int(dm.arenas.types.count()):
        if case .param_decl_type(bpd_a) = dm.arenas.types.get(btc_a).kind:
            bt_pd_opt = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, bpd_a
            )
    for tb_ent in eval_ctx.assumptions.trait_bounds.items():
        var kpe = tb_ent.key
        var kcur = kpe
        var kh = 0
        while (
            kh < 6
            and kcur.is_valid()
            and Int(kcur.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            kh += 1
            var knw = dm.arenas.param_exprs.nodes[Int(kcur.raw)]
            if case .upcast(ki_u, _) = knw:
                kcur = ki_u
            elif case .downcast(ki_u, _) = knw:
                kcur = ki_u
            elif case .value(.symbolic_param_expr(ki_u)) = knw:
                kcur = ki_u
            else:
                break
        if not kcur.is_valid() or Int(kcur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            continue
        var key_matches = False
        var k_bt_pd = DeclId.INVALID
        var kn = dm.arenas.param_exprs.nodes[Int(kcur.raw)]
        match kn:
            case .value(.type_val(ktv)) | .type_param(ktv, _):
                var ktc = _canon_tid(dm, ktv)
                if ktc.is_valid() and Int(ktc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .type_projection(kbt, kmd, kpe_in) = (
                        dm.arenas.types.get(ktc).kind
                    ):
                        var kbt_c = kbt
                        var kmd_c = kmd
                        var kpe_in_c = kpe_in
                        if dm.arenas.decls.is_valid_id(kmd_c):
                            var kmdu = unwrap_import_decl_cached(
                                dm.arenas.decls,
                                dm.import_resolved_target,
                                kmd_c,
                            )
                            if kmdu == mdu_d or (
                                dm.arenas.decls.is_valid_id(kmdu)
                                and dm.arenas.decls.get_entry(kmdu).name_sym
                                == mdu_sym
                            ):
                                key_matches = True
                                var kbtc = _canon_tid(dm, kbt_c)
                                if kbtc.is_valid() and Int(kbtc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .param_decl_type(kbpd) = (
                                        dm.arenas.types.get(kbtc).kind
                                    ):
                                        k_bt_pd = unwrap_import_decl_cached(
                                            dm.arenas.decls,
                                            dm.import_resolved_target,
                                            kbpd,
                                        )
                        elif kpe_in_c.is_valid() and Int(kpe_in_c.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .struct_extract_named(_, ksym_in, _) = (
                                dm.arenas.param_exprs.nodes[Int(kpe_in_c.raw)]
                            ):
                                if ksym_in == mdu_sym:
                                    key_matches = True
            case .struct_extract_named(_, ksym, _):
                if ksym == mdu_sym:
                    key_matches = True
            case .param_decl_ref(kpd_r, _):
                var kpd_c = kpd_r
                var kpdu = unwrap_import_decl_cached(
                    dm.arenas.decls, dm.import_resolved_target, kpd_c
                )
                if kpdu == mdu_d or (
                    dm.arenas.decls.is_valid_id(kpdu)
                    and dm.arenas.decls.get_entry(kpdu).name_sym == mdu_sym
                ):
                    key_matches = True
            case _:
                pass
        if (
            key_matches
            and bt_pd_opt.is_valid()
            and k_bt_pd.is_valid()
            and bt_pd_opt != k_bt_pd
        ):
            key_matches = False
        if key_matches:
            var eff_trs = eval_ctx.assumptions.effective_trait_bounds(
                kpe, dm.arenas.traits
            )
            for etr in eff_trs:
                if _trait_ref_is_deinitable(dm, etr):
                    return True
    return False


@inline(.never)
def _eval_deinit_type_proj_known_non_deinit(
    bt_d: TypeId,
    tp_nm: String,
    mst_owner_d: DeclId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> Optional[DeinitabilityResult]:
    # If `bt_d` is a concrete struct overriding this trait associated
    # type, evaluate the concrete struct's associated alias first.
    var btc_d = _canon_tid(dm, bt_d)
    if btc_d.is_valid() and Int(btc_d.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(bsd_d, _) = dm.arenas.types.get(btc_d).kind:
            var bsd_u = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, bsd_d
            )
            if (
                dm.arenas.decls.is_valid_id(bsd_u)
                and dm.arenas.decls.has_signature(bsd_u)
                and dm.arenas.decls.is_valid_id(mst_owner_d)
            ):
                var bms_d = dm.arenas.decls.get_signature(bsd_u).members_scope
                if bms_d.is_valid():
                    var b_hits = dm.arenas.scopes.lookup_local(
                        bms_d, dm.arenas.decls.get_entry(mst_owner_d).name_sym
                    )
                    if len(b_hits) > 0:
                        var ov_d = unwrap_import_decl_cached(
                            dm.arenas.decls,
                            dm.import_resolved_target,
                            b_hits[0],
                        )
                        if (
                            dm.arenas.decls.is_valid_id(ov_d)
                            and ov_d != mst_owner_d
                        ):
                            var found_ov = dm.arenas.types.find_interned(
                                TypeKind.type_projection(
                                    btc_d, ov_d, ParamExprId.INVALID
                                )
                            )
                            if found_ov.is_valid():
                                return evaluate_is_deinitable(
                                    found_ov,
                                    dm,
                                    sealed,
                                    eval_ctx,
                                    enc_decl,
                                    depth + 1,
                                )
                            if dm.arenas.decls.has_body(ov_d):
                                if case .some(ov_cv) = dm.arenas.decls.get_body(
                                    ov_d
                                ).comptime_value:
                                    if case .type_val(ov_it) = ov_cv:
                                        var ov_sub = subst_type_with_base_const(
                                            ov_it, btc_d, dm, sealed
                                        )
                                        return evaluate_is_deinitable(
                                            ov_sub,
                                            dm,
                                            sealed,
                                            eval_ctx,
                                            enc_decl,
                                            depth + 1,
                                        )
                                    elif case .symbolic_param_expr(ov_spe) = (
                                        ov_cv
                                    ):
                                        if case .some(ov_res) = (
                                            _evaluate_pe_is_deinitable(
                                                ov_spe,
                                                btc_d,
                                                dm,
                                                sealed,
                                                eval_ctx,
                                                enc_decl,
                                                depth + 1,
                                            )
                                        ):
                                            return ov_res.copy()
    # Only treat an abstract trait associated type as proven linear
    # when its base type is a type parameter (`T.Elem`, `Self.Elem`)
    # or a trait type (`Iterator.Element`), not an unresolved concrete
    # struct projection whose override comes from an imported module.
    var bt_is_concrete_struct = False
    if btc_d.is_valid() and Int(btc_d.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(_, _) = dm.arenas.types.get(btc_d).kind:
            bt_is_concrete_struct = True
    if not bt_is_concrete_struct:
        return DeinitabilityResult(
            TriBool.no, 0, tp_nm, mst_owner_d, False, False
        )
    return None


@inline(.never)
def _eval_deinit_type_projection(
    ct: TypeId,
    bt_d: TypeId,
    md_d: DeclId,
    pe_d: ParamExprId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId,
    depth: Int,
) -> DeinitabilityResult:
    var tp_nm = format_type_short(ct, dm)
    var mst_known_non_deinit = False
    var mst_owner_d = DeclId.INVALID
    if dm.arenas.decls.is_valid_id(md_d):
        var mdu_d = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, md_d
        )
        if dm.arenas.decls.is_valid_id(mdu_d):
            var mnm_d = dm.arenas.interner.resolve_ref(
                dm.arenas.decls.get_entry(mdu_d).name_sym
            )
            if mnm_d == "_mlir_type" and dm.is_std_package_decl(mdu_d):
                return DeinitabilityResult(
                    TriBool.yes, 0, tp_nm, mdu_d, False, False
                )
            if case .some(deinit_tid_tp) = lookup_std_trait_type_const(
                dm, sealed, StdSymbolKind.deinitable
            ):
                if (
                    query_trait_conformance_const(
                        dm, eval_ctx, ct, deinit_tid_tp, sealed, enc_decl
                    ).verdict
                    == TriBool.yes
                ):
                    return DeinitabilityResult(
                        TriBool.yes, 0, tp_nm, mdu_d, False, False
                    )
                var canon_tp_d = dm.arenas.types.find_interned(
                    TypeKind.type_projection(bt_d, mdu_d, ParamExprId.INVALID)
                )
                if (
                    canon_tp_d.is_valid()
                    and canon_tp_d != ct
                    and query_trait_conformance_const(
                        dm,
                        eval_ctx,
                        canon_tp_d,
                        deinit_tid_tp,
                        sealed,
                        enc_decl,
                    ).verdict
                    == TriBool.yes
                ):
                    return DeinitabilityResult(
                        TriBool.yes, 0, tp_nm, mdu_d, False, False
                    )
                if eval_ctx.assumptions.has_assumptions():
                    if _eval_deinit_type_proj_assumptions(
                        dm, eval_ctx, bt_d, mdu_d
                    ):
                        return DeinitabilityResult(
                            TriBool.yes, 0, tp_nm, mdu_d, False, False
                        )
                if dm.arenas.decls.has_signature(mdu_d):
                    var mst_d = _canon_tid(
                        dm, dm.arenas.decls.get_signature(mdu_d).type_id
                    )
                    if mst_d.is_valid() and Int(mst_d.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .meta_type(mst_d_in) = dm.arenas.types.get(
                            mst_d
                        ).kind:
                            mst_d = _canon_tid(dm, mst_d_in)
                    if mst_d.is_valid():
                        var mst_q = query_trait_conformance_const(
                            dm, eval_ctx, mst_d, deinit_tid_tp, sealed, enc_decl
                        )
                        if mst_q.verdict == TriBool.yes:
                            return DeinitabilityResult(
                                TriBool.yes, 0, tp_nm, mdu_d, False, False
                            )
                        if mst_q.verdict == TriBool.no:
                            var mst_is_trait_bound = False
                            if Int(mst_d.raw) < Int(dm.arenas.types.count()):
                                var mstk = dm.arenas.types.get(mst_d).kind
                                if case .trait_type(_) = mstk:
                                    mst_is_trait_bound = True
                                elif case .trait_intersection(_) = mstk:
                                    mst_is_trait_bound = True
                            var m_parent = dm.arenas.decls.get_entry(
                                mdu_d
                            ).parent_decl
                            if (
                                mst_is_trait_bound
                                and dm.arenas.decls.is_valid_id(m_parent)
                                and dm.arenas.decls.get_entry(m_parent).kind
                                == DeclKind.trait_decl
                            ):
                                mst_known_non_deinit = True
                                mst_owner_d = mdu_d
            if dm.arenas.decls.has_body(mdu_d):
                if case .some(acv_d) = dm.arenas.decls.get_body(
                    mdu_d
                ).comptime_value:
                    if case .type_val(it_d) = acv_d:
                        var sub_d = subst_type_with_base_const(
                            it_d, bt_d, dm, sealed
                        )
                        return evaluate_is_deinitable(
                            sub_d, dm, sealed, eval_ctx, enc_decl, depth + 1
                        )
                    elif case .singleton_val(it_d2) = acv_d:
                        var sub_d2 = subst_type_with_base_const(
                            it_d2, bt_d, dm, sealed
                        )
                        return evaluate_is_deinitable(
                            sub_d2, dm, sealed, eval_ctx, enc_decl, depth + 1
                        )
                    elif case .symbolic_param_expr(spe_d) = acv_d:
                        if case .some(sres_d) = _evaluate_pe_is_deinitable(
                            spe_d,
                            bt_d,
                            dm,
                            sealed,
                            eval_ctx,
                            enc_decl,
                            depth + 1,
                        ):
                            return sres_d.copy()
    var skip_self_alias_pe = False
    if (
        mst_known_non_deinit
        and pe_d.is_valid()
        and Int(pe_d.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        if case .param_decl_ref(pe_pd, _) = dm.arenas.param_exprs.nodes[
            Int(pe_d.raw)
        ]:
            if (
                unwrap_import_decl_cached(
                    dm.arenas.decls, dm.import_resolved_target, pe_pd
                )
                == mst_owner_d
            ):
                skip_self_alias_pe = True
    if pe_d.is_valid() and not skip_self_alias_pe:
        if case .some(pres_d) = _evaluate_pe_is_deinitable(
            pe_d, bt_d, dm, sealed, eval_ctx, enc_decl, depth + 1
        ):
            return pres_d.copy()
    if mst_known_non_deinit:
        if case .some(knd_res) = _eval_deinit_type_proj_known_non_deinit(
            bt_d, tp_nm, mst_owner_d, dm, sealed, eval_ctx, enc_decl, depth
        ):
            return knd_res.copy()
    return _deinit_simple(TriBool.unknown, tp_nm)


def evaluate_is_deinitable(
    tid: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId = DeclId.INVALID,
    depth: Int = 0,
) -> DeinitabilityResult:
    """Unified `.mojo` & `.mojoc` `Deinitable` check (`08` §1.2).

    Sound tri-state contract (M9 Wave 4):
    - Depth caps, missing `Deinitable` trait, unresolved aliases/projections,
      unexpanded variadic packs, and unknown `TypeKind`s return `TriBool.unknown`.
    - Error types and erroneous/invalid decls return `TriBool.unknown` with
      `is_poisoned = True` (Rule E3: suppresses cascade diagnostics).
    - Abandonment diagnostics fire strictly on `verdict == TriBool.no`.

    Extracts custom `else "..."` messages in strict priority order:
    1. First non-zero `cnode.else_message_sym` from `failing_constraints`
       (e.g. `Tuple`'s conditional `Deinitable else "..."` decoded from `std.mojoc`).
    2. Matching `Deinitable` `ConformanceSpec` on `DeclSignature` / `ConformanceArena`.
    3. `DeclSignature.linear_error_msg_sym`.
    4. General generic propagation from failing concrete type arguments while
       preserving the outer wrapper's `type_name` (e.g. `"Optional"`).
    """
    if depth > 12:
        return _deinit_simple(TriBool.unknown, format_type_short(tid, dm))
    var ct = _canon_tid(dm, tid)
    if not ct.is_valid() or dm.arenas.types.is_error_type(ct):
        return _deinit_simple(TriBool.unknown, "<error>", is_poisoned=True)
    var tk = dm.arenas.types.get(ct).kind
    if _is_raw_trivial_type_kind(tk):
        return _deinit_simple(TriBool.yes, format_type_short(ct, dm))
    match tk:
        case (
            .ref_type(_, _, _)
            | .ref_pack(_, _, _)
            | .fn_type(_, _, _, _)
            | .string_type()
            | .generator_type(_, _, _)
        ):
            return _deinit_simple(TriBool.yes, format_type_short(ct, dm))
        case .tuple_type(espan):
            return _eval_deinit_tuple(
                espan, dm, sealed, eval_ctx, enc_decl, depth
            )
        case .trait_type(tref):
            return _eval_deinit_trait(ct, tref, dm)
        case .some_trait(inner_t):
            return evaluate_is_deinitable(
                inner_t, dm, sealed, eval_ctx, enc_decl, depth + 1
            )
        case .trait_intersection(tspan):
            return _eval_deinit_trait_intersection(ct, tspan, dm)
        case .param_decl_type(pd):
            return _eval_deinit_param_decl(
                ct, pd, dm, sealed, eval_ctx, enc_decl, depth
            )
        case .param_index_type(_, _):
            return _eval_deinit_param_index(ct, dm, sealed, eval_ctx, enc_decl)
        case .struct_type(sd_raw, pspan):
            return _eval_deinit_struct(
                ct, sd_raw, pspan, dm, sealed, eval_ctx, enc_decl, depth
            )
        case .type_projection(bt_d, md_d, pe_d):
            return _eval_deinit_type_projection(
                ct, bt_d, md_d, pe_d, dm, sealed, eval_ctx, enc_decl, depth
            )
        case _:
            return _deinit_simple(TriBool.unknown, format_type_short(ct, dm))


def attach_deinit_method_notes(
    did: DiagId,
    owner_decl: DeclId,
    type_name: String,
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    """Attaches `"call '<method>(...)' to explicitly destroy '<Struct>'"` notes
    for every non-static, non-`__deinit__` method taking `deinit self` (`08` §1.2 #4).
    """
    if not did.is_valid() or not dm.arenas.decls.is_valid_id(owner_decl):
        return
    if not dm.arenas.decls.has_body(owner_decl):
        return
    var chv = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_body(owner_decl).child_decls
    )
    var children = List[DeclId](capacity=len(chv))
    for i in range(len(chv)):
        children.append(chv[i])
    var seen_names = Set[UInt32]()
    var emitted = 0
    for i in range(len(children)):
        if emitted >= 8:
            break
        var cd = children[i]
        if not dm.arenas.decls.is_valid_id(cd):
            continue
        var ce = dm.arenas.decls.get_entry(cd).copy()
        if ce.kind != DeclKind.fn_decl or ce.name_sym == 0:
            continue
        if ce.name_sym in seen_names:
            continue
        var fnm = String(dm.arenas.interner.resolve_ref(ce.name_sym))
        if fnm == "__deinit__" or fnm == "__del__" or fnm.startswith("__"):
            continue
        if not dm.arenas.decls.has_signature(cd):
            continue
        var ft = _canon_tid(dm, dm.arenas.decls.get_signature(cd).type_id)
        if not ft.is_valid():
            continue
        if case .generator_type(_, gb, _) = dm.arenas.types.get(ft).kind:
            ft = _canon_tid(dm, gb)
        if not ft.is_valid():
            continue
        if case .fn_type(_, args_span, _, _) = dm.arenas.types.get(ft).kind:
            var specs = dm.arenas.types.fn_param_slice_view(args_span)
            if len(specs) > 0:
                if (
                    specs[0].name_sym == StringInterner.SYM_SELF
                    and specs[0].convention == ArgConvention.deinit_arg
                ):
                    seen_names.add(ce.name_sym)
                    diag.add_note(
                        did,
                        ce.span,
                        "call '"
                        + fnm
                        + "(...)' to explicitly destroy '"
                        + type_name
                        + "'",
                    )
                    emitted += 1


def _find_explicit_destroy_decorator(
    dm: DeclMaterializer, ast_idx: UInt32, decs_span: SliceSpan
) -> Tuple[Bool, Bool, FileSpan]:
    """Scans decorators for `@explicit_destroy` or `@explicit_destroy("...")`.
    Returns `(found, has_msg, dec_span)`.
    """
    var dv = dm.files.asts[Int(ast_idx)].view_expr_ids(decs_span)
    var dec_es = List[ExprId](capacity=len(dv))
    for i in range(len(dv)):
        dec_es.append(dv[i])
    for i in range(len(dec_es)):
        var de = dm.files.asts[Int(ast_idx)].unwrap_parens(dec_es[i])
        if not de.is_valid():
            continue
        var dn = dm.files.asts[Int(ast_idx)].get_expr(de)
        match dn.kind:
            case .decl_ref(sym, _):
                if dm.arenas.interner.resolve_ref(sym) == "explicit_destroy":
                    return (True, False, dn.span)
            case .call(callee, args_sp):
                var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
                if cu.is_valid():
                    if case .decl_ref(sym, _) = (
                        dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                    ):
                        if (
                            dm.arenas.interner.resolve_ref(sym)
                            == "explicit_destroy"
                        ):
                            var av = dm.files.asts[Int(ast_idx)].view_call_args(
                                args_sp
                            )
                            if len(av) > 0:
                                var a0 = dm.files.asts[
                                    Int(ast_idx)
                                ].unwrap_parens(av[0].value)
                                if a0.is_valid():
                                    if case .string_lit(_, _) = (
                                        dm.files.asts[Int(ast_idx)]
                                        .get_expr(a0)
                                        .kind
                                    ):
                                        return (True, True, dn.span)
                            return (True, False, dn.span)
            case _:
                pass
    return (False, False, FileSpan.INVALID)


def _check_explicit_destroy_on_type(
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    d: DeclId,
    td: AstTypeDecl,
    ast_idx: UInt32,
    is_trait: Bool,
):
    var dec_info = _find_explicit_destroy_decorator(dm, ast_idx, td.decorators)
    if not dec_info[0]:
        return
    var dec_has_msg = dec_info[1]
    var dec_span = dec_info[2]
    if not dec_has_msg:
        var did_req = diag.emit(
            "explicit-destroy-missing-arg",
            dec_span,
            (
                "@explicit_destroy requires an argument:"
                ' `@explicit_destroy("...")`'
            ),
        )
        if is_trait:
            var tspan = dm.arenas.decls.get_entry(
                d
            ).span if dm.arenas.decls.is_valid_id(d) else dec_span
            diag.add_note(
                did_req,
                tspan if tspan.file.is_valid() else dec_span,
                (
                    "Use a `not Deinitable` conformance on struct declarations"
                    " instead. `@explicit_destroy` on traits is deprecated."
                ),
            )
        return
    if is_trait:
        _ = diag.emit(
            "W-EXPLICIT-DESTROY-DEPRECATED",
            dec_span,
            (
                "'@explicit_destroy' on a trait is deprecated; only structs"
                " support custom destruction messages right now"
            ),
            DiagnosticSeverity.warning,
        )
        return

    # Inspect explicit Deinitable conformances on the nominal type
    var has_not_deinit = False
    var has_cond_deinit = False
    var has_conf_else_msg = False
    if dm.arenas.decls.has_signature(d):
        var sig = dm.arenas.decls.get_signature(d).copy()
        var cspecs = dm.arenas.decls.conformance_specs_view(sig.conformances)
        for ci in range(len(cspecs)):
            var sp = cspecs[ci]
            if _trait_ref_is_deinitable(dm, sp.trait_ref):
                if sp.is_negated:
                    has_not_deinit = True
                    if sp.else_message_sym != 0:
                        has_conf_else_msg = True
                elif sp.condition.is_valid():
                    has_cond_deinit = True
                    if sp.else_message_sym != 0:
                        has_conf_else_msg = True
                    elif dm.arenas.constraints.is_valid_id(sp.condition):
                        if (
                            dm.arenas.constraints.get(
                                sp.condition
                            ).else_message_sym
                            != 0
                        ):
                            has_conf_else_msg = True
    var cids = dm.arenas.conformances.conformances_for_target(d)
    for ci in range(len(cids)):
        var rec = dm.arenas.conformances.get(cids[ci]).copy()
        if rec.is_erroneous:
            continue
        if _trait_ref_is_deinitable(dm, rec.spec.trait_ref):
            if rec.spec.is_negated:
                has_not_deinit = True
                if rec.spec.else_message_sym != 0:
                    has_conf_else_msg = True
            elif rec.spec.condition.is_valid():
                has_cond_deinit = True
                if rec.spec.else_message_sym != 0:
                    has_conf_else_msg = True

    if not has_not_deinit and not has_cond_deinit:
        _ = diag.emit(
            "explicit-destroy-conflict",
            dec_span,
            (
                "@explicit_destroy is not valid on 'struct' with unconditional"
                " conformance to 'Deinitable'"
            ),
        )
        return
    if dec_has_msg and has_conf_else_msg:
        _ = diag.emit(
            "explicit-destroy-conflict",
            dec_span,
            (
                "@explicit_destroy and the 'Deinitable' opt-out both give a"
                " message; remove '@explicit_destroy'"
            ),
        )
        return

    _ = diag.emit(
        "W-EXPLICIT-DESTROY-DEPRECATED",
        dec_span,
        (
            "'@explicit_destroy' is deprecated; use 'not Deinitable else"
            ' "..."\' on structs'
        ),
        DiagnosticSeverity.warning,
    )


def _check_deinitable_struct_fields_m5(
    d: DeclId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
):
    """T4B-R1 #7 + Fuzz Addendum: verifies that unconditionally-`Deinitable`
    `mojo_source` structs without a custom `__del__`/`__deinit__` do not hold
    non-`Deinitable` concrete fields (`Lin`, `Optional[Lin]`) or non-`Deinitable`
    generic parameter fields (`struct Box[T: ImplicitlyCopyable]: var v: Self.T`).
    """
    if (
        not dm.arenas.decls.is_valid_id(d)
        or not dm.arenas.decls.has_signature(d)
        or not dm.arenas.decls.has_body(d)
    ):
        return
    var ent = dm.arenas.decls.get_entry(d).copy()
    if (
        ent.is_erroneous
        or ent.source_kind != DeclOriginSource.mojo_source
        or ent.kind != DeclKind.struct_decl
    ):
        return
    var sig = dm.arenas.decls.get_signature(d).copy()
    var mscope = (
        sig.members_scope if sig.members_scope.is_valid() else ent.scope
    )
    # Skip if custom `__del__` or `__deinit__` exists
    if mscope.is_valid():
        var del_sym_opt = dm.arenas.interner.lookup("__del__")
        var deinit_sym_opt = dm.arenas.interner.lookup("__deinit__")
        if (
            del_sym_opt
            and len(dm.arenas.scopes.lookup_local(mscope, del_sym_opt.value()))
            > 0
        ) or (
            deinit_sym_opt
            and len(
                dm.arenas.scopes.lookup_local(mscope, deinit_sym_opt.value())
            )
            > 0
        ):
            return
    # Inspect resolved, std-gated conformances for `not Deinitable`, conditional
    # `Deinitable where ...`, and explicit `Deinitable` / `ImplicitlyDestructible`
    # (via `dm.decl_explicit_deinitable` or `__extension` conformances; AUD-T5-V3).
    var has_explicit_deinit = False
    var cids = dm.arenas.conformances.conformances_for_target(d)
    for ci in range(len(cids)):
        var rec = dm.arenas.conformances.get(cids[ci]).copy()
        if rec.is_erroneous:
            continue
        var tr_id = rec.spec.trait_ref
        if _trait_ref_has_std_bit(dm, tr_id, StdSymbols.TRAIT_BIT_DEINITABLE):
            if rec.spec.is_negated:
                return
            if rec.spec.condition.is_valid():
                return
            if (
                d in dm.decl_explicit_deinitable
                or rec.source_kind == ConformanceSourceKind.extension_decl
            ):
                has_explicit_deinit = True

    var chv = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_body(d).child_decls
    )
    var fds = List[DeclId]()
    for ci in range(len(chv)):
        if (
            dm.arenas.decls.is_valid_id(chv[ci])
            and dm.arenas.decls.get_entry(chv[ci]).kind == DeclKind.field_decl
        ):
            fds.append(chv[ci])
    if len(fds) == 0:
        return

    var scope_guard = eval_ctx.push_assumption_scope()
    if sealed.sealed:
        _ = sealed.apply_fn_assumptions(d, dm, eval_ctx)
    elif not sig.where_constraints.is_empty():
        var wcv = dm.arenas.decls.constraints_view(sig.where_constraints)
        var wcs = List[ConstraintId](capacity=len(wcv))
        for wi in range(len(wcv)):
            wcs.append(wcv[wi])
        for wi in range(len(wcs)):
            if dm.arenas.constraints.is_valid_id(wcs[wi]):
                eval_ctx.assumptions.push_cond_assumptions(
                    dm.arenas.constraints.get(wcs[wi]).proposition,
                    dm.arenas.param_exprs,
                    dm.arenas.traits,
                    False,
                )

    var allow_param_field_check = has_explicit_deinit
    for fi in range(len(fds)):
        var fd = fds[fi]
        var fe = dm.arenas.decls.get_entry(fd).copy()
        if fe.is_erroneous or not dm.arenas.decls.has_signature(fd):
            continue
        var ft = _canon_tid(dm, dm.arenas.decls.get_signature(fd).type_id)
        if not ft.is_valid() or dm.arenas.types.is_error_type(ft):
            continue
        var is_bare_param = False
        match dm.arenas.types.get(ft).kind:
            case .param_decl_type(_) | .param_index_type(_, _):
                is_bare_param = True
            case .type_projection(_, tp_md_f, _):
                var tp_md_fu = unwrap_import_decl_cached(
                    dm.arenas.decls, dm.import_resolved_target, tp_md_f
                )
                if (
                    dm.arenas.decls.is_valid_id(tp_md_fu)
                    and dm.arenas.decls.get_entry(tp_md_fu).kind
                    == DeclKind.param_decl
                ):
                    is_bare_param = True
            case _:
                pass
        if is_bare_param and not allow_param_field_check:
            continue
        var fspan = fe.span if fe.span.file.is_valid() else ent.span
        var dres = evaluate_is_deinitable(ft, dm, sealed, eval_ctx, d, 0)
        if dres.verdict == TriBool.no:
            var fname = String(dm.arenas.interner.resolve_ref(fe.name_sym))
            _ = diag.emit(
                "missing-trait-requirement",
                fspan,
                "field '"
                + fname
                + "' has non-'Deinitable' type '"
                + dres.type_name
                + "'",
            )
    eval_ctx.pop_assumption_scope(scope_guard)


def check_lifecycle_decls(
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    source_file_decls: List[DeclId],
    phase3: Phase3Summary,
):
    """Runs Phase 5 declaration-level lifecycle checks (`08` §1–§2) under `imm dm`.

    - Legacy `@explicit_destroy` warnings & conflict errors
    - Unconditionally-`Deinitable` struct field checks
    - Unconditional `RegisterPassable` / `TrivialRegisterPassable` field & special-method checks
    - Default argument value forbidden on `mut` parameter
    """
    var work = List[DeclId]()
    for i in range(len(source_file_decls) - 1, -1, -1):
        work.append(source_file_decls[i])
    var seen = Set[DeclId]()
    var eval_ctx = EvalContext()

    while len(work) > 0:
        var d = work.pop()
        if not dm.arenas.decls.is_valid_id(d) or d in seen:
            continue
        seen.add(d)
        var ent = dm.arenas.decls.get_entry(d).copy()
        if ent.source_kind != DeclOriginSource.mojo_source:
            continue

        # Queue child declarations for iterative traversal
        if dm.arenas.decls.has_body(d):
            var chv = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_body(d).child_decls
            )
            for ci in range(len(chv) - 1, -1, -1):
                work.append(chv[ci])

        # 1. `fn_decl`: forbid default argument value on `mut` parameters (`08` §2)
        if ent.kind == DeclKind.fn_decl:
            if ent.is_erroneous:
                continue
            if case .some(aref) = dm.decl_ast_ref.find(d):
                if dm.files.has_file(aref[0]):
                    var ai = dm.files.entries[Int(aref[0].raw)].ast_idx
                    if ai != 0xFFFF_FFFF and Int(ai) < len(dm.files.asts):
                        var sk = dm.files.asts[Int(ai)].get_stmt(aref[1]).kind
                        if case .def_decl(dd_i) = sk:
                            var dd = dm.files.asts[Int(ai)].get_def_decl(dd_i)
                            var av = dm.files.asts[Int(ai)].view_params(
                                dd.sig.args
                            )
                            var bad_spans = List[FileSpan]()
                            for pi in range(len(av)):
                                if (
                                    av[pi].convention == AstArgConvention.mut
                                    and av[pi].default_expr.is_valid()
                                ):
                                    bad_spans.append(av[pi].span)
                            for bi in range(len(bad_spans)):
                                _ = diag.emit(
                                    "mut-param-default",
                                    bad_spans[bi],
                                    (
                                        "cannot specify default value for 'mut'"
                                        " argument"
                                    ),
                                )
            continue

        # 2. `trait_decl`: `@explicit_destroy` deprecation warning
        if ent.kind == DeclKind.trait_decl:
            if case .some(aref) = dm.decl_ast_ref.find(d):
                if dm.files.has_file(aref[0]):
                    var ai = dm.files.entries[Int(aref[0].raw)].ast_idx
                    if ai != 0xFFFF_FFFF and Int(ai) < len(dm.files.asts):
                        var sk = dm.files.asts[Int(ai)].get_stmt(aref[1]).kind
                        if case .type_decl(td_i) = sk:
                            var td = dm.files.asts[Int(ai)].get_type_decl(td_i)
                            _check_explicit_destroy_on_type(
                                dm, diag, d, td, ai, True
                            )
            continue

        if (
            ent.kind != DeclKind.struct_decl
            and ent.kind != DeclKind.enum_decl
            and ent.kind != DeclKind.union_decl
        ):
            continue

        if ent.is_erroneous or d in phase3.typed_info.poisoned_decls:
            continue

        # 3. `@explicit_destroy` decorator rules (`08` §1.2 #1)
        if case .some(aref) = dm.decl_ast_ref.find(d):
            if dm.files.has_file(aref[0]):
                var ai = dm.files.entries[Int(aref[0].raw)].ast_idx
                if ai != 0xFFFF_FFFF and Int(ai) < len(dm.files.asts):
                    var sk = dm.files.asts[Int(ai)].get_stmt(aref[1]).kind
                    if case .type_decl(td_i) = sk:
                        var td = dm.files.asts[Int(ai)].get_type_decl(td_i)
                        _check_explicit_destroy_on_type(
                            dm, diag, d, td, ai, False
                        )

        # 4. Unconditionally-`Deinitable` struct field check (`T4B-R1 #7` + generic field addendum)
        if ent.kind == DeclKind.struct_decl:
            _check_deinitable_struct_fields_m5(d, dm, sealed, diag, eval_ctx)

        # 5. Unconditional `RegisterPassable` / `TrivialRegisterPassable` field & special-method checks
        # Applies to `struct`, `__union`, and `__enum` declarations (`08` §1.1 #3).
        if (
            ent.kind != DeclKind.struct_decl
            and ent.kind != DeclKind.union_decl
            and ent.kind != DeclKind.enum_decl
        ) or not dm.arenas.decls.has_signature(d):
            continue
        var kind_lbl = "struct" if ent.kind == DeclKind.struct_decl else (
            "__union" if ent.kind == DeclKind.union_decl else "__enum"
        )
        var sig = dm.arenas.decls.get_signature(d).copy()
        var conv = sig.type_convention
        if (
            conv != TypeConvention.register_passable
            and conv != TypeConvention.register_passable_trivial
        ):
            continue
        if not dm.arenas.decls.has_body(d):
            continue
        var sname = String(dm.arenas.interner.resolve_ref(ent.name_sym))
        var chv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(d).child_decls
        )
        var chs = List[DeclId](capacity=len(chv))
        for ci in range(len(chv)):
            chs.append(chv[ci])
        for ci in range(len(chs)):
            var cd = chs[ci]
            if not dm.arenas.decls.is_valid_id(cd):
                continue
            var ce = dm.arenas.decls.get_entry(cd).copy()
            if ce.is_erroneous:
                continue
            if ce.kind == DeclKind.field_decl:
                if not dm.arenas.decls.has_signature(cd):
                    continue
                var ft = _canon_tid(
                    dm, dm.arenas.decls.get_signature(cd).type_id
                )
                if not ft.is_valid() or dm.arenas.types.is_error_type(ft):
                    continue
                var fname = String(dm.arenas.interner.resolve_ref(ce.name_sym))
                if conv == TypeConvention.register_passable_trivial:
                    var tv = is_trivial_register_passable(
                        ft, dm, sealed, eval_ctx, d
                    )
                    if tv == TriBool.no:
                        _ = diag.emit(
                            "invalid-trp-field",
                            ce.span,
                            "field '"
                            + fname
                            + "' of 'TrivialRegisterPassable' struct '"
                            + sname
                            + "' must be 'TrivialRegisterPassable'",
                        )
                elif conv == TypeConvention.register_passable:
                    var rv = is_register_passable(ft, dm)
                    if rv == TriBool.no:
                        _ = diag.emit(
                            "invalid-rp-field",
                            ce.span,
                            "field '"
                            + fname
                            + "' of 'RegisterPassable' struct '"
                            + sname
                            + "' must be 'RegisterPassable'",
                        )
            elif ce.kind == DeclKind.fn_decl:
                var fnm = String(dm.arenas.interner.resolve_ref(ce.name_sym))
                if fn_decl_is_move_or_copy_ctor(dm, d, cd, is_copy=False):
                    var tr_lbl = (
                        "TrivialRegisterPassable" if conv
                        == TypeConvention.register_passable_trivial else (
                            "RegisterPassable"
                        )
                    )
                    _ = diag.emit(
                        "invalid-rp-special-method",
                        ce.span,
                        "'"
                        + tr_lbl
                        + "' "
                        + kind_lbl
                        + " '"
                        + sname
                        + "' cannot define a custom move constructor",
                    )
                if conv == TypeConvention.register_passable_trivial:
                    if fnm == "__deinit__" or fnm == "__del__":
                        _ = diag.emit(
                            "invalid-trp-special-method",
                            ce.span,
                            "'TrivialRegisterPassable' "
                            + kind_lbl
                            + " '"
                            + sname
                            + "' cannot define a custom '__deinit__'",
                        )
                    elif fn_decl_is_move_or_copy_ctor(dm, d, cd, is_copy=True):
                        _ = diag.emit(
                            "invalid-trp-special-method",
                            ce.span,
                            "'TrivialRegisterPassable' "
                            + kind_lbl
                            + " '"
                            + sname
                            + "' cannot define a custom copy constructor",
                        )
