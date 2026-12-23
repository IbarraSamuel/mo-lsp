"""Pure non-SCC AST, MLIR-type, signature-assembly, and where-scan leaf helpers for DeclMaterializer."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.collections.string import atof
from std.memory import bitcast
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.ir.decls import (
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
    ScopeKind,
    TypeConvention,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena, OriginMutability, OriginNode
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import ConformanceSpec
from mo_check.ir.transform import run_ir_transform_type
from mo_check.ir.types import (
    AccessPerm,
    ArgConvention,
    DynamicMlirArgInfo,
    FnMetadata,
    FnParamSpec,
    OriginAccessRoot,
    OriginAccessSetEntry,
    PassingKind,
    TypeArena,
    TypeKind,
    parse_kgen_dtype_constant_code,
    validate_dynamic_mlir_type_fragments,
)
from mo_check.mojoc.materializer import MojocArenas
from mo_check.syntax.ast import (
    AstAccessSpec,
    AstBinaryOp,
    AstCallArg,
    AstComptimeDecl,
    AstFnSignature,
    AstMagicKind,
    AstUnaryOp,
    FileAstArena,
)
from .bridge_origins import (
    _OLCtx,
    _decl_to_origin_impl,
    _lookup_scope_chain_then_prelude,
    _low_o_opt_impl,
    _lower_element_index_pe_bridge,
    _named_origin_const_impl,
    _origin_mut_opt,
    _resolve_origin_attr_member,
)
from .bridge_types import (
    ParameterScopeEntry,
    ParameterScopeKind,
    _StructDefaultSubstHook,
    _classify_param_expr_float_or_simd_fn,
    _extract_call_return_type_fn,
    _extract_string_lit,
    _is_origin_type_id_fn,
    _is_scalar_int_or_bool_type_id_fn,
    _is_type_or_meta_type_id_fn,
    _set_simple_decl_sig,
    _subst_generator_body_type_fn,
    _subst_struct_default_expr_fn,
    _unpack_decorator_info,
    _unwrap_dtype_param_expr_fn,
    _unwrap_meta_type_id_fn,
    is_std_package_decl_fn,
    strip_string_lit_quotes,
    unwrap_import_decl_cached,
)
from .import_helpers import ImportedSubmodKey
from .module_loader import PackageGraphArena, SourceFileTable


# ==============================================================================
# Pure helpers for `_resolve_expr_for_cycles_and_type`
# ==============================================================================


def _try_build_self_trait_assoc_projection(
    mut arenas: MojocArenas,
    files: SourceFileTable,
    decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    md: DeclId,
    me: DeclEntry,
    msig_type_id: TypeId,
) -> Optional[TypeId]:
    """Builds `TypeKind.type_projection(param_decl_type(Self), md, param_decl_ref(md))`
    for an abstract associated `comptime` alias on a trait."""
    var has_conc_tr_alias = False
    if arenas.decls.has_body(md):
        if arenas.decls.get_body(md).comptime_value:
            has_conc_tr_alias = True
    var has_explicit_type_ann = False
    if case .some(md_ast_ref) = decl_ast_ref.find(md):
        if files.has_file(md_ast_ref[0]):
            var md_ai = files.entries[Int(md_ast_ref[0].raw)].ast_idx
            if md_ai != 0xFFFF_FFFF and Int(md_ai) < len(files.asts):
                if case .comptime_decl(md_cd_idx) = (
                    files.asts[Int(md_ai)].get_stmt(md_ast_ref[1]).kind
                ):
                    var md_cd = files.asts[Int(md_ai)].get_comptime_decl(
                        md_cd_idx
                    )
                    if md_cd.type_ann.is_valid():
                        has_explicit_type_ann = True
                    elif md_cd.init_expr.is_valid():
                        has_conc_tr_alias = True
    if has_explicit_type_ann:
        has_conc_tr_alias = False
    if has_conc_tr_alias and msig_type_id.is_valid():
        var msc_tr = arenas.types.resolve_canonical(msig_type_id)
        if msc_tr.is_valid() and Int(msc_tr.raw) < Int(arenas.types.count()):
            if case .meta_type(msm_tr) = arenas.types.get(msc_tr).kind:
                msc_tr = arenas.types.resolve_canonical(msm_tr)
        if msc_tr.is_valid() and Int(msc_tr.raw) < Int(arenas.types.count()):
            match arenas.types.get(msc_tr).kind:
                case (
                    .trait_type(_)
                    | .trait_intersection(_)
                    | .some_trait(_)
                    | .type_type()
                ):
                    has_conc_tr_alias = False
                case _:
                    pass
    if not has_conc_tr_alias:
        var tr_sc = arenas.decls.get_signature(
            me.parent_decl
        ).members_scope if arenas.decls.has_signature(
            me.parent_decl
        ) else me.scope
        var self_hits = arenas.scopes.lookup_local(
            tr_sc, StringInterner.SYM_SELF_TYPE
        ) if tr_sc.is_valid() else List[DeclId]()
        var self_pdt = TypeId.INVALID
        if (
            len(self_hits) > 0
            and arenas.decls.is_valid_id(self_hits[0])
            and arenas.decls.get_entry(self_hits[0]).kind == DeclKind.param_decl
        ):
            self_pdt = arenas.types.intern(
                TypeKind.param_decl_type(self_hits[0])
            )
        elif (
            arenas.decls.is_valid_id(me.parent_decl)
            and arenas.decls.get_entry(me.parent_decl).kind
            == DeclKind.trait_decl
        ):
            if arenas.decls.has_signature(me.parent_decl):
                var ptid = arenas.types.resolve_canonical(
                    arenas.decls.get_signature(me.parent_decl).type_id
                )
                if ptid.is_valid() and Int(ptid.raw) < Int(
                    arenas.types.count()
                ):
                    if case .meta_type(pm_in) = arenas.types.get(ptid).kind:
                        ptid = arenas.types.resolve_canonical(pm_in)
                    if ptid.is_valid() and Int(ptid.raw) < Int(
                        arenas.types.count()
                    ):
                        if case .trait_type(_) = arenas.types.get(ptid).kind:
                            self_pdt = ptid
            if not self_pdt.is_valid():
                var empty_tr_s = List[TraitRefId]()
                var tr_ref_s = arenas.traits.intern_trait_ref(
                    me.parent_decl,
                    SliceSpan.EMPTY,
                    ImmSpan(empty_tr_s),
                    ImmSpan(empty_tr_s),
                    is_closure_trait=False,
                )
                self_pdt = arenas.types.intern(TypeKind.trait_type(tr_ref_s))
        if self_pdt.is_valid():
            var ctid = (
                msig_type_id if msig_type_id.is_valid() else arenas.types.type_type()
            )
            var pdr = arenas.param_exprs.intern(
                ParamExprNode.param_decl_ref(md, ctid)
            )
            return arenas.types.intern(
                TypeKind.type_projection(self_pdt, md, pdr)
            )
    return None


def _bind_and_subst_generator_subscript(
    mut arenas: MojocArenas,
    gp_span: SliceSpan,
    eff_body_tid: TypeId,
    args: List[AstCallArg],
    arg_pids: List[ParamExprId],
) -> Optional[TypeId]:
    """Binds positional/keyword subscript arguments onto a generator's parameters and substitutes.
    """
    var gp_view = arenas.types.fn_param_slice_view(gp_span)
    var n_gp = len(gp_view)
    if n_gp <= 0:
        return None
    var ell_pe = arenas.param_exprs.intern(
        ParamExprNode.value(PValue.ellipsis_val())
    )
    var gen_args = List[ParamExprId](capacity=n_gp)
    for _ in range(n_gp):
        gen_args.append(ell_pe)
    var pos_idx = 0
    for ai in range(len(args)):
        var kw = args[ai].keyword_sym
        if kw == 0:
            if pos_idx < n_gp:
                gen_args[pos_idx] = arg_pids[ai]
                pos_idx += 1
        else:
            for gj in range(n_gp):
                if gp_view[gj].name_sym == kw:
                    gen_args[gj] = arg_pids[ai]
                    break
    var sub_tid = _subst_generator_body_type_fn(
        arenas, eff_body_tid, gen_args, 0, 0
    )
    return _unwrap_meta_type_id_fn(arenas, sub_tid)


def _combine_trait_bit_and_type(
    mut arenas: MojocArenas,
    lhs_tid: TypeId,
    rhs_tid: TypeId,
) -> Optional[TypeId]:
    """Combines two trait / closure-trait / trait-intersection types with `&`
    into a canonical trait intersection (allowing at most one closure trait).
    """
    var t_members = List[TraitRefId]()
    var seen_closures = Set[TraitRefId]()
    var l_tid = arenas.types.resolve_canonical(
        _unwrap_meta_type_id_fn(arenas, lhs_tid)
    )
    var r_tid = arenas.types.resolve_canonical(
        _unwrap_meta_type_id_fn(arenas, rhs_tid)
    )
    var ops: List[TypeId] = [l_tid, r_tid]
    for oi in range(2):
        var ot = ops[oi]
        if not ot.is_valid() or Int(ot.raw) >= Int(arenas.types.count()):
            return None
        var ok = False
        match arenas.types.get(ot).kind:
            case .trait_type(tref):
                if tref.is_valid() and Int(tref.raw) < Int(
                    arenas.traits.count()
                ):
                    if arenas.traits.get(tref).is_closure_trait:
                        seen_closures.add(tref)
                    var ancs_t = arenas.traits.snapshot_canonical_ancestors(
                        tref
                    )
                    for ai in range(len(ancs_t)):
                        if (
                            ancs_t[ai].is_valid()
                            and Int(ancs_t[ai].raw) < Int(arenas.traits.count())
                            and arenas.traits.get(ancs_t[ai]).is_closure_trait
                        ):
                            seen_closures.add(ancs_t[ai])
                t_members.append(tref)
                ok = True
            case .trait_intersection(tspan):
                var tv = arenas.types.trait_ref_slice_view(tspan)
                for ti in range(len(tv)):
                    var tr_i = tv[ti]
                    if tr_i.is_valid() and Int(tr_i.raw) < Int(
                        arenas.traits.count()
                    ):
                        if arenas.traits.get(tr_i).is_closure_trait:
                            seen_closures.add(tr_i)
                        var ancs_i = arenas.traits.snapshot_canonical_ancestors(
                            tr_i
                        )
                        for ai in range(len(ancs_i)):
                            if (
                                ancs_i[ai].is_valid()
                                and Int(ancs_i[ai].raw)
                                < Int(arenas.traits.count())
                                and arenas.traits.get(
                                    ancs_i[ai]
                                ).is_closure_trait
                            ):
                                seen_closures.add(ancs_i[ai])
                    t_members.append(tr_i)
                ok = True
            case .fn_type(_, _, _, f_midx):
                var is_thin_fn = False
                if arenas.types.has_fn_metadata(f_midx):
                    is_thin_fn = arenas.types.fn_metadata(f_midx).is_thin
                if not is_thin_fn:
                    var p_list: List[ParamExprId] = [
                        arenas.param_exprs.make_type(ot)
                    ]
                    var pspan = arenas.types.intern_param_slice(ImmSpan(p_list))
                    var empty_tr = List[TraitRefId]()
                    var ctref = arenas.traits.intern_trait_ref(
                        DeclId.INVALID,
                        pspan,
                        ImmSpan(empty_tr),
                        ImmSpan(empty_tr),
                        is_closure_trait=True,
                    )
                    seen_closures.add(ctref)
                    t_members.append(ctref)
                    ok = True
            case _:
                pass
        if not ok:
            return None
    if len(t_members) > 0 and len(seen_closures) <= 1:
        return arenas.types.make_trait_intersection(ImmSpan(t_members))
    return None


@inline(.never)
def _append_conformance_specs_from_type(
    mut arenas: MojocArenas,
    tid: TypeId,
    conf_cond_id: ConstraintId,
    is_negated: Bool,
    emsg_sym: UInt32,
    mut imm_trait_parents: List[TraitRefId],
    mut cspecs: List[ConformanceSpec],
):
    """Appends conformance specs for both single traits and `&`-composed trait intersections.
    """
    var ct = arenas.types.resolve_canonical(
        _unwrap_meta_type_id_fn(arenas, tid)
    )
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return
    match arenas.types.get(ct).kind:
        case .trait_type(tref):
            imm_trait_parents.append(tref)
            cspecs.append(
                ConformanceSpec(tref, conf_cond_id, is_negated, emsg_sym)
            )
        case .trait_intersection(tspan):
            var tv = arenas.types.trait_ref_slice_view(tspan)
            var ti = 0
            while ti < len(tv):
                imm_trait_parents.append(tv[ti])
                cspecs.append(
                    ConformanceSpec(tv[ti], conf_cond_id, is_negated, emsg_sym)
                )
                ti += 1
        case .fn_type(_, _, _, f_midx):
            var is_thin_fn = False
            if arenas.types.has_fn_metadata(f_midx):
                is_thin_fn = arenas.types.fn_metadata(f_midx).is_thin
            if not is_thin_fn:
                var p_list: List[ParamExprId] = [
                    arenas.param_exprs.make_type(ct)
                ]
                var pspan = arenas.types.intern_param_slice(ImmSpan(p_list))
                var empty_tr = List[TraitRefId]()
                var ctref = arenas.traits.intern_trait_ref(
                    DeclId.INVALID,
                    pspan,
                    ImmSpan(empty_tr),
                    ImmSpan(empty_tr),
                    is_closure_trait=True,
                )
                imm_trait_parents.append(ctref)
                cspecs.append(
                    ConformanceSpec(ctref, conf_cond_id, is_negated, emsg_sym)
                )
        case _:
            pass


def _access_expr_has_valid_shape(ast: FileAstArena, expr_id: ExprId) -> Bool:
    """Signatures.cpp:2948-2953: access operand must be a name, field, or element
    path (`decl_ref`, `self_type_lit`, `attr_ref`, `subscript`), plus `origin_of`
    so `OriginUnion` produces the dedicated forbidden-origin diagnostic.
    """
    var cur = ast.unwrap_parens(expr_id)
    var steps = 0
    while cur.is_valid() and steps < 64:
        steps += 1
        match ast.get_expr(cur).kind:
            case .decl_ref(_, _) | .self_type_lit():
                return True
            case .magic_call(mk, _):
                return mk == AstMagicKind.magic_origin_of
            case .attr_ref(base, _, _):
                cur = ast.unwrap_parens(base)
            case .subscript(base, _):
                cur = ast.unwrap_parens(base)
            case _:
                return False
    return False


def _collect_reachable_origins_in_type(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    root_tid: TypeId,
    mut out_oids: List[OriginId],
    mut out_keys: Set[OriginId],
):
    """Iteratively collects all `OriginId`s embedded/referenced inside `root_tid`
    (for `Signatures.cpp:2988-3014` reachability in `fullArgTypes`).
    """
    if not root_tid.is_valid():
        return
    var tq = List[TypeId]()
    var pq = List[ParamExprId]()
    var oq = List[OriginId]()
    var seen_t = Set[UInt32]()
    var seen_p = Set[UInt32]()
    var seen_o = Set[UInt32]()
    tq.append(root_tid)
    var steps = 0
    while (len(tq) > 0 or len(pq) > 0 or len(oq) > 0) and steps < 512:
        steps += 1
        if len(oq) > 0:
            var oid = oq.pop()
            if (
                not oid.is_valid()
                or Int(oid.raw) >= Int(arenas.origins.count())
                or oid.raw in seen_o
            ):
                continue
            seen_o.add(oid.raw)
            var st = arenas.origins.strip_mut_cast(oid)
            var key = arenas.origins._strip_mutability_for_covers(st)
            if key.is_valid() and key not in out_keys:
                out_keys.add(key)
                out_oids.append(st)
            match arenas.origins.get(st):
                case .origin_union(span, _):
                    var ops = arenas.origins.snapshot_union_ids(span)
                    for i in range(len(ops)):
                        oq.append(ops[i])
                case .origin_subtree(b, _) | .origin_field(
                    b, _, _, _
                ) | .origin_element(b, _, _) | .interior_origin(b, _, _):
                    oq.append(b)
                case .witness_origin(bt, _, _, _):
                    if bt.is_valid():
                        tq.append(bt)
                case _:
                    pass
            continue
        if len(pq) > 0:
            var pe = pq.pop()
            if (
                not pe.is_valid()
                or Int(pe.raw) >= len(arenas.param_exprs.nodes)
                or pe.raw in seen_p
            ):
                continue
            seen_p.add(pe.raw)
            match arenas.param_exprs.nodes[Int(pe.raw)]:
                case .value(pv):
                    match pv:
                        case .origin_val(ov):
                            oq.append(ov)
                        case .origin_set_val(ss):
                            var elems = arenas.origins.snapshot_origin_set(ss)
                            for i in range(len(elems)):
                                oq.append(elems[i].origin)
                        case .ref_pack_val(ss, ov):
                            oq.append(ov)
                            var elems = arenas.origins.snapshot_origin_set(ss)
                            for i in range(len(elems)):
                                oq.append(elems[i].origin)
                        case .type_val(tv) | .singleton_val(tv):
                            tq.append(tv)
                        case .struct_val(tv, sp) | .param_list_val(
                            tv, sp
                        ) | .simd_val(sp, tv) | .enum_val(tv, _, sp):
                            tq.append(tv)
                            var av = arenas.param_exprs.args_view(sp)
                            for i in range(len(av)):
                                pq.append(av[i])
                        case .symbolic_param_expr(se):
                            pq.append(se)
                        case _:
                            pass
                case .param_decl_ref(pd, pt):
                    if arenas.decls.is_valid_id(pd):
                        var pd_t = pt
                        if not pd_t.is_valid() and arenas.decls.has_signature(
                            pd
                        ):
                            pd_t = arenas.decls.get_signature(pd).type_id
                        if case .some(om) = _origin_mut_opt(
                            arenas, pg, import_resolved_target, pd_t
                        ):
                            oq.append(
                                arenas.origins.intern_param_decl_ref(pd, om)
                            )
                case .param_index_ref(d, ix, pt):
                    if case .some(om) = _origin_mut_opt(
                        arenas, pg, import_resolved_target, pt
                    ):
                        oq.append(
                            arenas.origins.intern_param_index_ref(d, ix, om)
                        )
                case .type_param(tv, _):
                    tq.append(tv)
                case .upcast(inner, _) | .downcast(inner, _):
                    pq.append(inner)
                case .param_op(_, sp, _) | .apply(_, sp, _) | .value(
                    .param_list_val(_, sp)
                ):
                    var av = arenas.param_exprs.args_view(sp)
                    for i in range(len(av)):
                        pq.append(av[i])
                case _:
                    pass
            continue
        var tid = tq.pop()
        if (
            not tid.is_valid()
            or Int(tid.raw) >= Int(arenas.types.count())
            or tid.raw in seen_t
        ):
            continue
        var ct = arenas.types.resolve_canonical(tid)
        if (
            not ct.is_valid()
            or Int(ct.raw) >= Int(arenas.types.count())
            or ct.raw in seen_t
        ):
            continue
        seen_t.add(tid.raw)
        seen_t.add(ct.raw)
        match arenas.types.get(ct).kind:
            case .struct_type(sd_raw, pspan):
                var pv = arenas.types.param_slice_view(pspan)
                for i in range(len(pv)):
                    pq.append(pv[i])
                var sd = unwrap_import_decl_cached(
                    arenas.decls, import_resolved_target, sd_raw
                )
                if arenas.decls.is_valid_id(sd) and arenas.decls.has_signature(
                    sd
                ):
                    if pspan.is_empty():
                        var pds = arenas.decls.decl_ids_view(
                            arenas.decls.get_signature(sd).param_decls
                        )
                        for i in range(len(pds)):
                            if arenas.decls.has_signature(pds[i]):
                                var pdt = arenas.decls.get_signature(
                                    pds[i]
                                ).type_id
                                if case .some(om) = _origin_mut_opt(
                                    arenas, pg, import_resolved_target, pdt
                                ):
                                    oq.append(
                                        arenas.origins.intern_param_decl_ref(
                                            pds[i], om
                                        )
                                    )
            case .ref_type(inner, oid, _):
                oq.append(oid)
                tq.append(inner)
            case .ref_pack(pe, oid, _):
                oq.append(oid)
                pq.append(pe)
            case .tuple_type(tspan):
                var tv = arenas.types.type_slice_view(tspan)
                for i in range(len(tv)):
                    tq.append(tv[i])
            case .meta_type(inner) | .some_trait(inner) | .param_list_type(
                inner
            ) | .pointer_type(inner, _, _):
                tq.append(inner)
            case .fn_type(_, _, rtid, midx):
                tq.append(rtid)
                if arenas.types.has_fn_metadata(midx):
                    var fm = arenas.types.fn_metadata(midx)
                    if not fm.capture_origins.is_empty():
                        var caps = arenas.origins.snapshot_origin_set(
                            fm.capture_origins
                        )
                        for i in range(len(caps)):
                            oq.append(caps[i].origin)
            case .pop_array_type(_, elt):
                tq.append(elt)
            case .kgen_struct_type(e0, e1, e2, _):
                pq.append(e0)
                pq.append(e1)
                pq.append(e2)
            case .variant_type(e) | .untagged_union_type(e) | .pop_union_type(
                e
            ):
                pq.append(e)
            case _:
                pass


def _check_arg_wildcard_origin_attr(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    arg_tid: TypeId,
    arg_idx: Int,
    num_args: Int,
    msym: UInt32,
) -> Optional[OriginId]:
    """If `arg_tid` is a struct like `Pointer[T, _]` or `Span[T, _]` whose
    origin parameter `msym` is bound to `ellipsis_val()`, returns a distinct
    per-argument wildcard origin `implicit_origin_ref(0, num_args + arg_idx)`
    so `none Self.origin, none rhs.origin` (`pointer.mojo:875`) stay disjoint!
    """
    if not arg_tid.is_valid() or Int(arg_tid.raw) >= Int(arenas.types.count()):
        return None
    var ct = arenas.types.resolve_canonical(arg_tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return None
    if case .ref_type(ri, _, _) = arenas.types.get(ct).kind:
        ct = arenas.types.resolve_canonical(ri)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return None
    if case .struct_type(sd_raw, pspan) = arenas.types.get(ct).kind:
        var sd = unwrap_import_decl_cached(
            arenas.decls, import_resolved_target, sd_raw
        )
        if not arenas.decls.is_valid_id(sd) or not arenas.decls.has_signature(
            sd
        ):
            return None
        var pds = arenas.decls.decl_ids_view(
            arenas.decls.get_signature(sd).param_decls
        )
        var pv = arenas.types.param_slice_view(pspan)
        var ps_span = arenas.decls.get_param_specs(sd)
        if ps_span.is_empty():
            var st_t = arenas.types.resolve_canonical(
                arenas.decls.get_signature(sd).type_id
            )
            if st_t.is_valid() and Int(st_t.raw) < Int(arenas.types.count()):
                if case .type_signature(ts_sp) = arenas.types.get(st_t).kind:
                    ps_span = ts_sp
        var pspecs = arenas.types.fn_param_slice_view(ps_span)
        var is_origin_param = False
        var ell_mut = OriginMutability.parametric(ParamExprId.INVALID)
        var matched_ellipsis = False
        for i in range(len(pds)):
            if (
                arenas.decls.is_valid_id(pds[i])
                and arenas.decls.get_entry(pds[i]).name_sym == msym
            ):
                if arenas.decls.has_signature(pds[i]):
                    if case .some(om) = _origin_mut_opt(
                        arenas,
                        pg,
                        import_resolved_target,
                        arenas.decls.get_signature(pds[i]).type_id,
                    ):
                        is_origin_param = True
                        ell_mut = om
                if i < len(pv):
                    var pe = pv[i]
                    if pe.is_valid() and Int(pe.raw) < len(
                        arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            arenas.param_exprs.nodes[Int(pe.raw)]
                        ):
                            matched_ellipsis = True
                break
        if not matched_ellipsis and len(pv) > 0 and len(pv) < len(pds):
            # Handle leading infer-only param skipped in `pv` (e.g. `Pointer[T, _]` where `mut` is infer-only)
            var pv_idx = 0
            for i in range(len(pds)):
                if (
                    i < len(pspecs)
                    and pspecs[i].passing == PassingKind.infer_only
                ):
                    continue
                if pv_idx >= len(pv):
                    break
                if (
                    arenas.decls.is_valid_id(pds[i])
                    and arenas.decls.get_entry(pds[i]).name_sym == msym
                ):
                    var pe = pv[pv_idx]
                    if pe.is_valid() and Int(pe.raw) < len(
                        arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            arenas.param_exprs.nodes[Int(pe.raw)]
                        ):
                            matched_ellipsis = True
                    break
                pv_idx += 1
        if is_origin_param and matched_ellipsis:
            return arenas.origins.intern_implicit_origin_ref(
                UInt16(0), UInt16(num_args + arg_idx), ell_mut
            )
    return None


def _resolve_access_origin_expr(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    files: SourceFileTable,
    import_resolved_target: Dict[DeclId, DeclId],
    fn_arg_decls: Dict[Tuple[DeclId, UInt32], DeclId],
    fn_arg_convs: Dict[DeclId, ArgConvention],
    decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    mut parametric_interior_origins: Set[OriginId],
    prelude_scope: ScopeId,
    c: _OLCtx,
    expr_id: ExprId,
    parent_type_decl: DeclId,
    tp_specs: List[FnParamSpec],
    ap_specs: List[FnParamSpec],
    arg_decls: List[DeclId],
    arg_by_sym: Dict[UInt32, Int],
    mut wildcard_origins: List[OriginId],
    depth: Int = 0,
) -> Optional[OriginId]:
    """Resolves an `__accesses(...)` operand unevaluated via the `ref[...]`
    origin resolver, strictly rejecting non-origin expressions/params.
    """
    if (
        depth > 24
        or not expr_id.is_valid()
        or c.ai < 0
        or c.ai >= len(files.asts)
    ):
        return None
    var u = files.asts[c.ai].unwrap_parens(expr_id)
    if not u.is_valid():
        return None
    var ek = files.asts[c.ai].get_expr(u).kind
    match ek:
        case .decl_ref(sym, _):
            # 1. Runtime argument in current signature (`def` decl or `def(...)` fn type)
            if case .some(ai) = arg_by_sym.find(sym):
                var ap = ap_specs[ai]
                if (
                    ap.convention == ArgConvention.ref_arg
                    and ap.type_id.is_valid()
                ):
                    var ct = arenas.types.resolve_canonical(ap.type_id)
                    if ct.is_valid() and Int(ct.raw) < Int(
                        arenas.types.count()
                    ):
                        if case .ref_type(_, ro, _) = arenas.types.get(ct).kind:
                            if ro.is_valid() and Int(ro.raw) < Int(
                                arenas.origins.count()
                            ):
                                var rst = arenas.origins.strip_mut_cast(ro)
                                if case .untracked_origin(_) = (
                                    arenas.origins.get(rst)
                                ):
                                    pass
                                else:
                                    return ro
                var conv_m = OriginMutability.imm()
                if ap.convention == ArgConvention.ref_arg:
                    conv_m = OriginMutability.parametric(ParamExprId.INVALID)
                elif ap.convention != ArgConvention.imm:
                    conv_m = OriginMutability.mut()
                if ai < len(arg_decls) and arg_decls[ai].is_valid():
                    return arenas.origins.intern_param_decl_ref(
                        arg_decls[ai], conv_m
                    )
                return arenas.origins.intern_implicit_origin_ref(
                    UInt16(0), UInt16(ai), conv_m
                )
            # 2. Comptime origin parameter on anonymous fn type (`def[o: Origin](...)`)
            for ti in range(len(tp_specs)):
                if tp_specs[ti].name_sym == sym:
                    if case .some(om) = _origin_mut_opt(
                        arenas, pg, import_resolved_target, tp_specs[ti].type_id
                    ):
                        var hits_tp = arenas.scopes.lookup_lexical(c.sc, sym)
                        if len(hits_tp) > 0:
                            var td = unwrap_import_decl_cached(
                                arenas.decls,
                                import_resolved_target,
                                hits_tp[0],
                            )
                            if (
                                arenas.decls.is_valid_id(td)
                                and arenas.decls.get_entry(td).kind
                                == DeclKind.param_decl
                            ):
                                return arenas.origins.intern_param_decl_ref(
                                    td, om
                                )
                        return arenas.origins.intern_param_index_ref(
                            UInt16(0), UInt16(ti), om
                        )
                    # Non-origin comptime parameter (e.g. `T: AnyType`, `N: Int`)!
                    return None
            # 3. Lexical scope / prelude lookup (rejecting non-origin decls!)
            var hits = _lookup_scope_chain_then_prelude(
                arenas, c.sc, prelude_scope, sym
            )
            if len(hits) > 0:
                var td = unwrap_import_decl_cached(
                    arenas.decls, import_resolved_target, hits[0]
                )
                if not arenas.decls.is_valid_id(td):
                    return None
                var tk = arenas.decls.get_entry(td).kind
                if tk == DeclKind.param_decl:
                    if not arenas.decls.has_signature(td):
                        return None
                    var pt = arenas.decls.get_signature(td).type_id
                    if case .some(om) = _origin_mut_opt(
                        arenas, pg, import_resolved_target, pt
                    ):
                        return arenas.origins.intern_param_decl_ref(td, om)
                    return None
                if (
                    tk == DeclKind.alias_decl
                    or tk == DeclKind.import_decl
                    or tk == DeclKind.var_decl
                ):
                    return _decl_to_origin_impl(
                        arenas,
                        pg,
                        files,
                        import_resolved_target,
                        fn_arg_decls,
                        fn_arg_convs,
                        decl_ast_ref,
                        parametric_interior_origins,
                        prelude_scope,
                        td,
                        depth + 1,
                    )
                if tk == DeclKind.struct_decl:
                    if is_std_package_decl_fn(arenas, pg, td):
                        return _named_origin_const_impl(
                            arenas, arenas.decls.get_entry(td).name_sym
                        )
                return None
            return _named_origin_const_impl(arenas, sym)
        case .attr_ref(base, msym, _):
            var bu = files.asts[c.ai].unwrap_parens(base)
            if not bu.is_valid():
                return None
            var bk = files.asts[c.ai].get_expr(bu).kind
            # `Self.<origin_param>`
            var is_self_type = False
            match bk:
                case .self_type_lit():
                    is_self_type = True
                case .decl_ref(bsym_st, _):
                    if bsym_st == StringInterner.SYM_SELF_TYPE:
                        is_self_type = True
                case _:
                    pass
            if is_self_type:
                if parent_type_decl.is_valid() and arenas.decls.has_signature(
                    parent_type_decl
                ):
                    var pds = arenas.decls.decl_ids_view(
                        arenas.decls.get_signature(parent_type_decl).param_decls
                    )
                    for i in range(len(pds)):
                        if (
                            arenas.decls.is_valid_id(pds[i])
                            and arenas.decls.get_entry(pds[i]).name_sym == msym
                        ):
                            if arenas.decls.has_signature(pds[i]):
                                if case .some(om) = _origin_mut_opt(
                                    arenas,
                                    pg,
                                    import_resolved_target,
                                    arenas.decls.get_signature(pds[i]).type_id,
                                ):
                                    return arenas.origins.intern_param_decl_ref(
                                        pds[i], om
                                    )
                            return None
                var sh = arenas.scopes.lookup_lexical(c.sc, msym)
                if len(sh) > 0:
                    var sd = unwrap_import_decl_cached(
                        arenas.decls, import_resolved_target, sh[0]
                    )
                    if arenas.decls.is_valid_id(sd):
                        var sk = arenas.decls.get_entry(sd).kind
                        if sk == DeclKind.param_decl:
                            if arenas.decls.has_signature(sd):
                                if case .some(om) = _origin_mut_opt(
                                    arenas,
                                    pg,
                                    import_resolved_target,
                                    arenas.decls.get_signature(sd).type_id,
                                ):
                                    return arenas.origins.intern_param_decl_ref(
                                        sd, om
                                    )
                            return None
                        if sk == DeclKind.alias_decl:
                            return _decl_to_origin_impl(
                                arenas,
                                pg,
                                files,
                                import_resolved_target,
                                fn_arg_decls,
                                fn_arg_convs,
                                decl_ast_ref,
                                parametric_interior_origins,
                                prelude_scope,
                                sd,
                                depth + 1,
                            )
                return None
            # `arg.<origin_param>` wildcard check (`rhs: Pointer[T, _]` -> `rhs.origin`)
            if case .decl_ref(bsym_a, _) = bk:
                if case .some(ai_a) = arg_by_sym.find(bsym_a):
                    if case .some(wc_oid) = _check_arg_wildcard_origin_attr(
                        arenas,
                        pg,
                        import_resolved_target,
                        ap_specs[ai_a].type_id,
                        ai_a,
                        len(ap_specs),
                        msym,
                    ):
                        wildcard_origins.append(wc_oid)
                        return wc_oid
            if arenas.interner.resolve_ref(msym) == "_subtree":
                if case .some(bo_s) = _resolve_access_origin_expr(
                    arenas,
                    pg,
                    files,
                    import_resolved_target,
                    fn_arg_decls,
                    fn_arg_convs,
                    decl_ast_ref,
                    parametric_interior_origins,
                    prelude_scope,
                    c,
                    bu,
                    parent_type_decl,
                    tp_specs,
                    ap_specs,
                    arg_decls,
                    arg_by_sym,
                    wildcard_origins,
                    depth + 1,
                ):
                    return arenas.origins.intern_subtree(bo_s)
                return None
            # Check struct/trait origin parameter or member alias (`self.origin`, `rhs.origin`, `T.pointee_origin`)
            var mres = _resolve_origin_attr_member(
                arenas,
                pg,
                files,
                import_resolved_target,
                fn_arg_decls,
                fn_arg_convs,
                decl_ast_ref,
                parametric_interior_origins,
                prelude_scope,
                c,
                bu,
                msym,
                depth + 1,
            )
            if case .some(m_oid) = mres[0]:
                # Ensure `m_oid` wasn't a non-origin param_decl_ref
                var m_st = arenas.origins.strip_mut_cast(m_oid)
                if case .param_decl_ref(mpd, _) = arenas.origins.get(m_st):
                    if (
                        arenas.decls.is_valid_id(mpd)
                        and arenas.decls.get_entry(mpd).kind
                        == DeclKind.param_decl
                        and arenas.decls.has_signature(mpd)
                    ):
                        if not _origin_mut_opt(
                            arenas,
                            pg,
                            import_resolved_target,
                            arenas.decls.get_signature(mpd).type_id,
                        ):
                            return None
                return m_oid
            # Field projection on a valid base origin (`p.x`, `self.arena.exprs`)
            var base_opt = _resolve_access_origin_expr(
                arenas,
                pg,
                files,
                import_resolved_target,
                fn_arg_decls,
                fn_arg_convs,
                decl_ast_ref,
                parametric_interior_origins,
                prelude_scope,
                c,
                bu,
                parent_type_decl,
                tp_specs,
                ap_specs,
                arg_decls,
                arg_by_sym,
                wildcard_origins,
                depth + 1,
            )
            if not base_opt:
                return None
            var bo = base_opt.value()
            if arenas.origins._origin_is_subtree_for_field(bo):
                return bo
            try:
                return arenas.origins.intern_field(bo, msym, mres[1])
            except:
                return bo
        case .subscript(base, args_span):
            var av = files.asts[c.ai].view_call_args(args_span)
            var bu = files.asts[c.ai].unwrap_parens(base)
            if not bu.is_valid():
                return None
            # Check `_InteriorOrigin[...]` / `_get_owned_interior[...]` / `AnyOrigin[...]`
            # via `_low_o_opt_impl` so forbidden origins get exact diagnostics!
            match files.asts[c.ai].get_expr(bu).kind:
                case .attr_ref(_, msym_s, _):
                    var mn = arenas.interner.resolve_ref(msym_s)
                    if (
                        mn == "_InteriorOrigin"
                        or mn == "_get_owned_interior"
                        or mn == "_get_element"
                    ):
                        return _low_o_opt_impl(
                            arenas,
                            pg,
                            files,
                            import_resolved_target,
                            fn_arg_decls,
                            fn_arg_convs,
                            decl_ast_ref,
                            parametric_interior_origins,
                            prelude_scope,
                            c,
                            u,
                            depth + 1,
                        )
                case .decl_ref(dsym_s, _):
                    var dk_s = StdSymbols.classify_sym(dsym_s, arenas.interner)[
                        0
                    ]
                    if (
                        dk_s == StdSymbolKind.any_origin
                        or dk_s == StdSymbolKind.untracked_origin
                        or dk_s == StdSymbolKind.origin
                    ):
                        return _low_o_opt_impl(
                            arenas,
                            pg,
                            files,
                            import_resolved_target,
                            fn_arg_decls,
                            fn_arg_convs,
                            decl_ast_ref,
                            parametric_interior_origins,
                            prelude_scope,
                            c,
                            u,
                            depth + 1,
                        )
                case _:
                    pass
            if len(av) == 0:
                return None
            var base_opt = _resolve_access_origin_expr(
                arenas,
                pg,
                files,
                import_resolved_target,
                fn_arg_decls,
                fn_arg_convs,
                decl_ast_ref,
                parametric_interior_origins,
                prelude_scope,
                c,
                bu,
                parent_type_decl,
                tp_specs,
                ap_specs,
                arg_decls,
                arg_by_sym,
                wildcard_origins,
                depth + 1,
            )
            if not base_opt:
                return None
            var idx_pe = _lower_element_index_pe_bridge(
                arenas,
                pg,
                files,
                import_resolved_target,
                prelude_scope,
                c,
                av[0].value,
            )
            if not idx_pe.is_valid():
                return None
            try:
                return arenas.origins.intern_element(base_opt.value(), idx_pe)
            except:
                return None
        case .magic_call(mk, _):
            if mk == AstMagicKind.magic_origin_of:
                return _low_o_opt_impl(
                    arenas,
                    pg,
                    files,
                    import_resolved_target,
                    fn_arg_decls,
                    fn_arg_convs,
                    decl_ast_ref,
                    parametric_interior_origins,
                    prelude_scope,
                    c,
                    u,
                    depth + 1,
                )
            return None
        case _:
            return None


def _check_forbidden_access_origin(
    origins: OriginArena, oid_in: OriginId
) -> Optional[String]:
    """Signatures.cpp:2980-2986, LITAttrs.cpp:72-76: reject AnyOrigin,
    OriginUnion, OriginSubtree, and InteriorOrigin anywhere in an access path.
    """
    var cur = oid_in
    var steps = 0
    while steps < 64 and cur.is_valid() and Int(cur.raw) < Int(origins.count()):
        steps += 1
        cur = origins.strip_mut_cast(cur)
        if not cur.is_valid() or Int(cur.raw) >= Int(origins.count()):
            break
        match origins.get(cur):
            case .any_origin(_):
                return String("access specification cannot use 'AnyOrigin'")
            case .origin_union(_, _):
                return String("access specification cannot use an origin union")
            case .origin_subtree(_, _):
                return String(
                    "access specification cannot use an origin subtree"
                )
            case .interior_origin(_, _, _):
                return String(
                    "access specification cannot use an interior origin"
                )
            case .origin_field(b, _, _, _) | .origin_element(b, _, _):
                cur = b
            case _:
                break
    return None


def _extract_access_root_leaf(
    origins: OriginArena, oid_in: OriginId
) -> Tuple[OriginId, Bool]:
    """Peels `origin_mut_cast`, `origin_field`, and `origin_element` to extract
    `(canonical_root_leaf, has_projection)`.
    """
    var cur = oid_in
    var has_proj = False
    var steps = 0
    while steps < 64 and cur.is_valid() and Int(cur.raw) < Int(origins.count()):
        steps += 1
        cur = origins.strip_mut_cast(cur)
        if not cur.is_valid() or Int(cur.raw) >= Int(origins.count()):
            break
        match origins.get(cur):
            case .origin_field(b, _, _, _):
                has_proj = True
                cur = b
            case .origin_element(b, _, _):
                has_proj = True
                cur = b
            case _:
                break
    return (cur, has_proj)


def _rewrite_access_origin_leaf(
    mut origins: OriginArena,
    oid: OriginId,
    old_root: OriginId,
    new_root: OriginId,
    target_mut: OriginMutability,
    depth: Int = 0,
) -> OriginId:
    """Rewrites `old_root` -> `new_root` (normalizing `field_decl = INVALID`)
    and applies `target_mut` for alpha-invariant `OriginAccessSetEntry.allowed`.
    """
    if depth > 32 or not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return oid
    var st = origins.strip_mut_cast(oid)
    if st == old_root or origins._same_origin_modulo_mutability(st, old_root):
        return origins.intern_mut_cast(new_root, target_mut)
    match origins.get(st):
        case .origin_field(b, fsym, _, _):
            var nb = _rewrite_access_origin_leaf(
                origins, b, old_root, new_root, target_mut, depth + 1
            )
            try:
                var nf = origins.intern_field(nb, fsym, DeclId.INVALID)
                return origins.intern_mut_cast(nf, target_mut)
            except:
                return origins.intern_mut_cast(nb, target_mut)
        case .origin_element(b, idx_pe, _):
            var nb = _rewrite_access_origin_leaf(
                origins, b, old_root, new_root, target_mut, depth + 1
            )
            try:
                var ne = origins.intern_element(nb, idx_pe)
                return origins.intern_mut_cast(ne, target_mut)
            except:
                return origins.intern_mut_cast(nb, target_mut)
        case _:
            return origins.intern_mut_cast(st, target_mut)


def _access_paths_overlap(
    origins: OriginArena,
    exprs: ParamExprStore,
    a_in: OriginId,
    b_in: OriginId,
) -> Bool:
    """True if two paths under the same root overlap (`Signatures.cpp:3070-3082`).
    """
    if origins.covers_readonly(a_in, b_in) or origins.covers_readonly(
        b_in, a_in
    ):
        return True
    # Also check symbolic element indices on the same base (conservative unless concrete distinct ints)
    var a = origins.strip_mut_cast(a_in)
    var b = origins.strip_mut_cast(b_in)
    if (
        a.is_valid()
        and b.is_valid()
        and Int(a.raw) < Int(origins.count())
        and Int(b.raw) < Int(origins.count())
    ):
        if case .origin_element(ab, ai, _) = origins.get(a):
            if case .origin_element(bb, bi, _) = origins.get(b):
                if _access_paths_overlap(origins, exprs, ab, bb):
                    # Disjoint ONLY if both indices are distinct concrete ints!
                    if (
                        ai.is_valid()
                        and bi.is_valid()
                        and Int(ai.raw) < len(exprs.nodes)
                        and Int(bi.raw) < len(exprs.nodes)
                    ):
                        if case .value(.int_val(va, _)) = exprs.nodes[
                            Int(ai.raw)
                        ]:
                            if case .value(.int_val(vb, _)) = exprs.nodes[
                                Int(bi.raw)
                            ]:
                                return va == vb
                    return True
    return False


def _compare_access_root_loader(
    origins: OriginArena, a: OriginAccessRoot, b: OriginAccessRoot
) -> Int:
    match (a, b):
        case (.arg_storage(sa), .arg_storage(sb)):
            return -1 if sa < sb else (1 if sa > sb else 0)
        case (.arg_storage(_), _):
            return -1
        case (_, .arg_storage(_)):
            return 1
        case (.origin_param(oa), .origin_param(ob)):
            return origins._compare_canonical(oa, ob)
        case (.origin_param(_), .nested_all()):
            return -1
        case (.nested_all(), .origin_param(_)):
            return 1
        case (.nested_all(), .nested_all()):
            return 0


def lower_and_validate_ast_access_sets(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    files: SourceFileTable,
    import_resolved_target: Dict[DeclId, DeclId],
    fn_arg_decls: Dict[Tuple[DeclId, UInt32], DeclId],
    fn_arg_convs: Dict[DeclId, ArgConvention],
    decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    mut parametric_interior_origins: Set[OriginId],
    prelude_scope: ScopeId,
    mut diag: DiagnosticEngine,
    file_id: FileId,
    ast_idx: Int,
    fn_scope: ScopeId,
    fn_decl: DeclId,
    parent_type_decl: DeclId,
    tp_specs: List[FnParamSpec],
    ap_specs: List[FnParamSpec],
    arg_decls: List[DeclId],
    arg_ref_origins: Dict[Tuple[DeclId, UInt32], OriginId],
    access_specs: SliceSpan,
    emit_diags: Bool = True,
    strict_generic_exclusivity: Bool = False,
) -> Tuple[SliceSpan, Optional[FileSpan]]:
    """Validates and lowers AST `__accesses(...)` specifiers into alpha-invariant
    `SliceSpan[OriginAccessSetEntry]` (`Signatures.cpp:2931-3109`, `56ba757423`,
    `514f99ac31`), returning `(access_sets_span, clause_span)`.
    """
    if access_specs.is_empty() or ast_idx < 0 or ast_idx >= len(files.asts):
        return (SliceSpan.EMPTY, None)
    var specs = List[AstAccessSpec]()
    var sv = files.asts[ast_idx].view_access_specs(access_specs)
    for i in range(len(sv)):
        specs.append(sv[i])
    if len(specs) == 0:
        return (SliceSpan.EMPTY, None)

    var clause_span = FileSpan(
        specs[0].span.file,
        specs[0].span.start_byte,
        specs[len(specs) - 1].span.end_byte,
    )

    # Precompute arg lookup tables & reachable origins across `fullArgTypes`
    # (INCLUDING `out self`'s `Self` type so `def __init__(out self) __accesses(none Self.origin)` passes!).
    var arg_by_sym = Dict[UInt32, Int]()
    var arg_by_decl = Dict[DeclId, Int]()
    var reachable_oids = List[OriginId]()
    var reachable_keys = Set[OriginId]()
    var has_self_arg = False
    for i in range(len(ap_specs)):
        if ap_specs[i].name_sym != 0:
            arg_by_sym[ap_specs[i].name_sym] = i
            if ap_specs[i].name_sym == StringInterner.SYM_SELF:
                has_self_arg = True
        if i < len(arg_decls) and arg_decls[i].is_valid():
            arg_by_decl[arg_decls[i]] = i
        _collect_reachable_origins_in_type(
            arenas,
            pg,
            import_resolved_target,
            ap_specs[i].type_id,
            reachable_oids,
            reachable_keys,
        )
        if fn_decl.is_valid():
            if case .some(aro) = arg_ref_origins.find((fn_decl, UInt32(i))):
                if aro.is_valid() and Int(aro.raw) < Int(
                    arenas.origins.count()
                ):
                    var st_a = arenas.origins.strip_mut_cast(aro)
                    var ka = arenas.origins._strip_mutability_for_covers(st_a)
                    if ka.is_valid() and ka not in reachable_keys:
                        reachable_keys.add(ka)
                        reachable_oids.append(st_a)
    if (
        has_self_arg
        and parent_type_decl.is_valid()
        and arenas.decls.has_signature(parent_type_decl)
    ):
        var pds = arenas.decls.decl_ids_view(
            arenas.decls.get_signature(parent_type_decl).param_decls
        )
        for i in range(len(pds)):
            if arenas.decls.has_signature(pds[i]):
                if case .some(om) = _origin_mut_opt(
                    arenas,
                    pg,
                    import_resolved_target,
                    arenas.decls.get_signature(pds[i]).type_id,
                ):
                    var po = arenas.origins.intern_param_decl_ref(pds[i], om)
                    var pk = arenas.origins._strip_mutability_for_covers(po)
                    if pk.is_valid() and pk not in reachable_keys:
                        reachable_keys.add(pk)
                        reachable_oids.append(po)

    var olctx = _OLCtx(file_id, ast_idx, fn_scope, clause_span)
    var group_roots = List[OriginAccessRoot]()
    var group_items = List[List[Tuple[OriginId, AccessPerm, FileSpan]]]()
    var wildcard_origins = List[OriginId]()
    var has_nested_all = False
    var nested_all_span = FileSpan.INVALID

    for si in range(len(specs)):
        var sp = specs[si]
        var spec_perm = AccessPerm.from_code(sp.kind)
        var eu = files.asts[ast_idx].unwrap_parens(sp.origin_expr)

        # Forward-compat `nested` selector (`exclusivity-trait-abstraction.md`)
        if eu.is_valid():
            if case .decl_ref(nsym, _) = files.asts[ast_idx].get_expr(eu).kind:
                if (
                    arenas.interner.resolve_ref(nsym) == "nested"
                    and nsym not in arg_by_sym
                    and len(arenas.scopes.lookup_lexical(fn_scope, nsym)) == 0
                ):
                    if strict_generic_exclusivity:
                        if has_nested_all:
                            if emit_diags:
                                var did = diag.emit(
                                    "E-ACCESSES-OVERLAP",
                                    sp.span,
                                    "overlapping access specification",
                                )
                                diag.add_note(
                                    did,
                                    nested_all_span,
                                    "previous access specification was here",
                                )
                            continue
                        has_nested_all = True
                        nested_all_span = sp.span
                        var n_items = List[
                            Tuple[OriginId, AccessPerm, FileSpan]
                        ]()
                        if spec_perm != AccessPerm.none:
                            var n_mut = (
                                OriginMutability.imm() if spec_perm
                                == AccessPerm.imm else OriginMutability.mut()
                            )
                            var n_oid = arenas.origins.intern_untracked_origin(
                                n_mut
                            )
                            n_items.append((n_oid, spec_perm, sp.span))
                        group_roots.append(OriginAccessRoot.nested_all())
                        group_items.append(n_items^)
                        continue

        # Rule 1: Path shape + unevaluated origin resolution
        if not _access_expr_has_valid_shape(
            files.asts[ast_idx], sp.origin_expr
        ):
            if emit_diags:
                _ = diag.emit(
                    "E-ACCESSES-INVALID-PATH",
                    sp.span,
                    "access path does not resolve to an origin",
                )
            continue

        var prev_wc_len = len(wildcard_origins)
        var resolved_opt = _resolve_access_origin_expr(
            arenas,
            pg,
            files,
            import_resolved_target,
            fn_arg_decls,
            fn_arg_convs,
            decl_ast_ref,
            parametric_interior_origins,
            prelude_scope,
            olctx,
            sp.origin_expr,
            parent_type_decl,
            tp_specs,
            ap_specs,
            arg_decls,
            arg_by_sym,
            wildcard_origins,
        )
        for wi in range(prev_wc_len, len(wildcard_origins)):
            var w_o = wildcard_origins[wi]
            var w_k = arenas.origins._strip_mutability_for_covers(w_o)
            if w_k.is_valid() and w_k not in reachable_keys:
                reachable_keys.add(w_k)
                reachable_oids.append(w_o)

        if not resolved_opt:
            if emit_diags:
                _ = diag.emit(
                    "E-ACCESSES-INVALID-PATH",
                    sp.span,
                    "access path does not resolve to an origin",
                )
            continue
        var resolved_oid = resolved_opt.value()

        # Rule 2: Forbidden origins (`AnyOrigin`, `OriginUnion`, `OriginSubtree`, `InteriorOrigin`)
        if case .some(forb_msg) = _check_forbidden_access_origin(
            arenas.origins, resolved_oid
        ):
            if emit_diags:
                _ = diag.emit("E-ACCESSES-FORBIDDEN-ORIGIN", sp.span, forb_msg)
            continue

        # Rule 3 & 4: Canonical root extraction & storage vs embedded origin distinction
        var root_res = _extract_access_root_leaf(arenas.origins, resolved_oid)
        var raw_root = root_res[0]
        var has_proj = root_res[1]
        var storage_arg_idx = Optional[UInt16](None)
        if raw_root.is_valid() and Int(raw_root.raw) < Int(
            arenas.origins.count()
        ):
            match arenas.origins.get(raw_root):
                case .param_decl_ref(rd, _):
                    if case .some(ai) = arg_by_decl.find(rd):
                        storage_arg_idx = UInt16(ai)
                case .implicit_origin_ref(d, ix, _):
                    if d == 0 and Int(ix) < len(ap_specs):
                        storage_arg_idx = ix
                case _:
                    pass
            # Also match explicit `ref[o]` argument's outer RefType origin (`56ba757423`)
            if not storage_arg_idx:
                for ai in range(len(ap_specs)):
                    if ap_specs[ai].convention != ArgConvention.ref_arg:
                        continue
                    var ref_o = OriginId.INVALID
                    if fn_decl.is_valid():
                        ref_o = arg_ref_origins.find(
                            (fn_decl, UInt32(ai))
                        ).or_else(OriginId.INVALID)
                    if not ref_o.is_valid() and ap_specs[ai].type_id.is_valid():
                        var rct = arenas.types.resolve_canonical(
                            ap_specs[ai].type_id
                        )
                        if rct.is_valid() and Int(rct.raw) < Int(
                            arenas.types.count()
                        ):
                            if case .ref_type(_, ro_t, _) = arenas.types.get(
                                rct
                            ).kind:
                                ref_o = ro_t
                    if (
                        ref_o.is_valid()
                        and arenas.origins._same_origin_modulo_mutability(
                            ref_o, raw_root
                        )
                    ):
                        storage_arg_idx = UInt16(ai)
                        break

        var canon_root: OriginAccessRoot
        var norm_oid: OriginId
        var target_mut = (
            OriginMutability.imm() if spec_perm
            == AccessPerm.imm else OriginMutability.mut()
        )

        if case .some(slot) = storage_arg_idx:
            var ap = ap_specs[Int(slot)]
            # Reject `out`, `var`, and variadic/pack storage arguments
            if ap.convention == ArgConvention.out:
                if emit_diags:
                    _ = diag.emit(
                        "E-ACCESSES-INVALID-ARG",
                        sp.span,
                        (
                            "'out' arguments cannot have refined access"
                            " specifications"
                        ),
                    )
                continue
            if ap.convention == ArgConvention.owned_var:
                if emit_diags:
                    _ = diag.emit(
                        "E-ACCESSES-INVALID-ARG",
                        sp.span,
                        (
                            "'var' arguments are always mutable and cannot have"
                            " refined access specifications"
                        ),
                    )
                continue
            if (
                ap.passing == PassingKind.variadic_vals
                or ap.passing == PassingKind.variadic_types
                or ap.passing == PassingKind.variadic_kw
            ):
                if emit_diags:
                    _ = diag.emit(
                        "E-ACCESSES-INVALID-ARG",
                        sp.span,
                        (
                            "variadic arguments cannot have refined access"
                            " specifications"
                        ),
                    )
                continue

            # Rule 5: No widening (parametric `ref` defaults to `imm` per 514f99ac31!)
            var default_perm = AccessPerm.imm
            if (
                ap.convention == ArgConvention.mut
                or ap.convention == ArgConvention.deinit_arg
            ):
                default_perm = AccessPerm.mut
            elif ap.convention == ArgConvention.ref_arg:
                var ref_o = OriginId.INVALID
                if fn_decl.is_valid():
                    ref_o = arg_ref_origins.find(
                        (fn_decl, UInt32(slot))
                    ).or_else(OriginId.INVALID)
                if not ref_o.is_valid() and ap.type_id.is_valid():
                    var rct = arenas.types.resolve_canonical(ap.type_id)
                    if rct.is_valid() and Int(rct.raw) < Int(
                        arenas.types.count()
                    ):
                        if case .ref_type(_, ro_t, _) = arenas.types.get(
                            rct
                        ).kind:
                            ref_o = ro_t
                if (
                    ref_o.is_valid()
                    and Int(ref_o.raw) < Int(arenas.origins.count())
                    and arenas.origins.mutability_of(ref_o)
                    == OriginMutability.mut()
                ):
                    default_perm = AccessPerm.mut
            if not spec_perm.le(default_perm):
                if emit_diags:
                    _ = diag.emit(
                        "E-ACCESSES-WIDENING",
                        sp.span,
                        (
                            "access specification may not expand the argument's"
                            " default access"
                        ),
                    )
                continue

            # Rule 7: Redundancy warning (storage args only, root == origin, perm != none)
            if (
                emit_diags
                and not has_proj
                and spec_perm != AccessPerm.none
                and spec_perm == default_perm
            ):
                _ = diag.emit(
                    "W-ACCESSES-REDUNDANT",
                    sp.span,
                    (
                        "redundant access specification matches argument's"
                        " default access"
                    ),
                    DiagnosticSeverity.warning,
                )

            canon_root = OriginAccessRoot.arg_storage(slot)
            var slot_leaf = arenas.origins.intern_implicit_origin_ref(
                UInt16(0), slot, target_mut
            )
            norm_oid = _rewrite_access_origin_leaf(
                arenas.origins, resolved_oid, raw_root, slot_leaf, target_mut
            )
        else:
            # Embedded origin parameter: verify reachability in `fullArgTypes`
            var root_key = arenas.origins._strip_mutability_for_covers(raw_root)
            var is_reachable = root_key in reachable_keys
            if not is_reachable:
                for ri in range(len(reachable_oids)):
                    if arenas.origins.covers_readonly(
                        reachable_oids[ri], resolved_oid
                    ):
                        is_reachable = True
                        break
            if not is_reachable:
                if emit_diags:
                    _ = diag.emit(
                        "E-ACCESSES-UNREACHABLE",
                        sp.span,
                        (
                            "access origin is not reachable from any function"
                            " argument"
                        ),
                    )
                continue

            # Rule 5: No widening on embedded `ImmOrigin` param
            var emb_default_perm = AccessPerm.mut
            if (
                raw_root.is_valid()
                and Int(raw_root.raw) < Int(arenas.origins.count())
                and arenas.origins.mutability_of(raw_root)
                == OriginMutability.imm()
            ):
                emb_default_perm = AccessPerm.imm
            if not spec_perm.le(emb_default_perm):
                if emit_diags:
                    _ = diag.emit(
                        "E-ACCESSES-WIDENING",
                        sp.span,
                        (
                            "access specification may not expand the argument's"
                            " default access"
                        ),
                    )
                continue

            canon_root = OriginAccessRoot.origin_param(
                arenas.origins.strip_mut_cast(raw_root)
            )
            norm_oid = _rewrite_access_origin_leaf(
                arenas.origins, resolved_oid, raw_root, raw_root, target_mut
            )

        # Rule 6: No overlap within the same root group (even with same perm)
        var g_idx = -1
        for gi in range(len(group_roots)):
            var same_root: Bool
            match (group_roots[gi], canon_root):
                case (.arg_storage(sa), .arg_storage(sb)):
                    same_root = sa == sb
                case (.origin_param(oa), .origin_param(ob)):
                    same_root = arenas.origins._same_origin_modulo_mutability(
                        oa, ob
                    )
                case (.nested_all(), .nested_all()):
                    same_root = True
                case _:
                    same_root = False
            if same_root:
                g_idx = gi
                break
        if g_idx < 0:
            g_idx = len(group_roots)
            group_roots.append(canon_root)
            group_items.append(List[Tuple[OriginId, AccessPerm, FileSpan]]())

        var overlapped = False
        for pi in range(len(group_items[g_idx])):
            var prev = group_items[g_idx][pi]
            if _access_paths_overlap(
                arenas.origins, arenas.param_exprs, norm_oid, prev[0]
            ):
                if emit_diags:
                    var did = diag.emit(
                        "E-ACCESSES-OVERLAP",
                        sp.span,
                        "overlapping access specification",
                    )
                    diag.add_note(
                        did, prev[2], "previous access specification was here"
                    )
                overlapped = True
                break
        if overlapped:
            continue
        group_items[g_idx].append((norm_oid, spec_perm, sp.span))

    if len(group_roots) == 0:
        return (SliceSpan.EMPTY, Optional[FileSpan](clause_span))

    var entries = List[OriginAccessSetEntry](capacity=len(group_roots))
    for gi in range(len(group_roots)):
        var allowed = List[OriginId]()
        for ii in range(len(group_items[gi])):
            if group_items[gi][ii][1] != AccessPerm.none:
                allowed.append(group_items[gi][ii][0])
        for si in range(1, len(allowed)):
            var sk = allowed[si]
            var sj = si
            while (
                sj > 0
                and arenas.origins._compare_canonical(allowed[sj - 1], sk) > 0
            ):
                allowed[sj] = allowed[sj - 1]
                sj -= 1
            allowed[sj] = sk
        var allowed_span = arenas.types.intern_access_origins(ImmSpan(allowed))
        entries.append(OriginAccessSetEntry(group_roots[gi], allowed_span))

    for ei in range(1, len(entries)):
        var ek = entries[ei]
        var ej = ei
        while (
            ej > 0
            and _compare_access_root_loader(
                arenas.origins, entries[ej - 1].root, ek.root
            )
            > 0
        ):
            entries[ej] = entries[ej - 1]
            ej -= 1
        entries[ej] = ek

    return (
        arenas.types.intern_access_sets(ImmSpan(entries)),
        Optional[FileSpan](clause_span),
    )


def _shift_storage_origin_slot(
    mut origins: OriginArena,
    oid: OriginId,
    removed_slot: UInt16,
    depth: Int = 0,
) -> OriginId:
    if depth > 24 or not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return oid
    match origins.get(oid):
        case .implicit_origin_ref(d, ix, m):
            if d == 0 and ix > removed_slot:
                return origins.intern_implicit_origin_ref(0, ix - 1, m)
            return oid
        case .origin_mut_cast(m, inner):
            var ni = _shift_storage_origin_slot(
                origins, inner, removed_slot, depth + 1
            )
            if ni == inner:
                return oid
            return origins.intern_mut_cast(ni, m)
        case .origin_field(b, fsym, fdecl, m):
            var nb = _shift_storage_origin_slot(
                origins, b, removed_slot, depth + 1
            )
            if nb == b:
                return oid
            try:
                var nf = origins.intern_field(nb, fsym, fdecl)
                return origins.intern_mut_cast(nf, m)
            except:
                return oid
        case .origin_element(b, idx_pe, m):
            var nb = _shift_storage_origin_slot(
                origins, b, removed_slot, depth + 1
            )
            if nb == b:
                return oid
            try:
                var ne = origins.intern_element(nb, idx_pe)
                return origins.intern_mut_cast(ne, m)
            except:
                return oid
        case _:
            return oid


def _shift_access_sets_after_out_promotion(
    mut types: TypeArena,
    mut origins: OriginArena,
    access_sets: SliceSpan,
    removed_slot: UInt16,
) -> SliceSpan:
    if access_sets.is_empty():
        return access_sets
    var view = types.access_set_view(access_sets)
    var entries = List[OriginAccessSetEntry](capacity=len(view))
    for i in range(len(view)):
        entries.append(view[i])
    var changed = False
    for i in range(len(entries)):
        var e = entries[i]
        var new_root = e.root
        if case .arg_storage(s) = e.root:
            if s > removed_slot:
                new_root = OriginAccessRoot.arg_storage(s - 1)
                changed = True
        elif case .origin_param(ro) = e.root:
            var nro = _shift_storage_origin_slot(origins, ro, removed_slot)
            if nro != ro:
                new_root = OriginAccessRoot.origin_param(nro)
                changed = True
        var av = types.access_origin_view(e.allowed)
        var ao_list = List[OriginId](capacity=len(av))
        var ao_ch = False
        for j in range(len(av)):
            var na = _shift_storage_origin_slot(origins, av[j], removed_slot)
            if na != av[j]:
                ao_ch = True
            ao_list.append(na)
        if ao_ch:
            changed = True
            entries[i] = OriginAccessSetEntry(
                new_root, types.intern_access_origins(ImmSpan(ao_list))
            )
        elif new_root != e.root:
            entries[i] = OriginAccessSetEntry(new_root, e.allowed)
    if not changed:
        return access_sets
    return types.intern_access_sets(ImmSpan(entries))


def _finalize_fn_type_expr(
    mut arenas: MojocArenas,
    fsig: AstFnSignature,
    ft_tp_specs: List[FnParamSpec],
    ft_ap_specs: List[FnParamSpec],
    ft_ret_tid: TypeId,
    ft_err_tid: TypeId,
    access_sets_span: SliceSpan = SliceSpan.EMPTY,
) -> TypeId:
    """Interns `FnMetadata` and `TypeKind.fn_type` for a function type AST expression.
    """
    var ft_is_c_abi = (
        fsig.abi_sym != 0 and arenas.interner.resolve_ref(fsig.abi_sym) == "C"
    )
    var ft_meta = FnMetadata(
        fsig.is_raising,
        ft_err_tid,
        False,
        False,
        False,
        ft_is_c_abi,
        fsig.is_thin,
        fsig.is_async,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
        fsig.nested_origin_access,
        access_sets_span,
    )
    var ft_midx = arenas.types.intern_fn_metadata(ft_meta)
    return arenas.types.intern(
        TypeKind.fn_type(
            arenas.types.intern_fn_param_slice(ImmSpan(ft_tp_specs)),
            arenas.types.intern_fn_param_slice(ImmSpan(ft_ap_specs)),
            ft_ret_tid,
            ft_midx,
        )
    )


# ==============================================================================
# Pure helpers for `_resolve_mlir_type_subscript_in_type_pos`
# ==============================================================================


def _extract_mlir_static_fragments(
    ast: FileAstArena,
    interner: StringInterner,
    args_span: SliceSpan,
) -> Tuple[List[ExprId], List[Optional[String]], Bool]:
    """Extracts call-arg ExprIds and any static string/escaped-ident fragments from `__mlir_type[...]`.
    """
    var aview = ast.view_call_args(args_span)
    var n_args = len(aview)
    var args = List[ExprId](capacity=n_args)
    for i in range(n_args):
        args.append(aview[i].value)
    var frags = List[Optional[String]](capacity=n_args)
    var all_static = True
    for i in range(n_args):
        var u = ast.unwrap_parens(args[i])
        var frag: Optional[String] = None
        if u.is_valid():
            var k = ast.get_expr(u).kind
            if case .decl_ref(sym, is_esc) = k:
                if is_esc:
                    frag = String(interner.resolve_ref(sym))
            elif case .string_lit(_, _) = k:
                frag = _extract_string_lit(ast, u, interner)
        if not frag:
            all_static = False
        frags.append(frag^)
    return (args^, frags^, all_static)


def _classify_mlir_comptime_value(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    cv: PValue,
    mut iv_opt: Optional[Int64],
    mut is_non_t: Bool,
    mut is_dt: Bool,
    mut is_orig: Bool,
    mut reject_origin_type_alias: Bool,
):
    """Classifies a materialized alias `comptime_value` for dynamic `__mlir_type` fragment validation.
    """
    match cv:
        case .int_val(iv, _):
            iv_opt = iv
            is_non_t = True
        case (
            .bool_val(_)
            | .string_val(_)
            | .float_val(_, _)
            | .bigint_val(_, _, _)
        ):
            is_non_t = True
        case .dtype_val(_):
            is_dt = True
            is_non_t = True
        case .origin_val(_):
            is_orig = True
            is_non_t = True
        case .struct_val(sv_t, _):
            if _is_origin_type_id_fn(arenas, pg, import_resolved_target, sv_t):
                is_orig = True
            is_non_t = True
        case .type_val(tv) | .singleton_val(tv):
            if _is_origin_type_id_fn(
                arenas, pg, import_resolved_target, tv, unwrap_meta=True
            ):
                is_non_t = True
                is_orig = False
                reject_origin_type_alias = True
        case _:
            pass


def _classify_mlir_decl_type_ann(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    act: TypeId,
    mut is_dt: Bool,
    mut is_orig: Bool,
    mut is_non_t: Bool,
    mut res_t_override: Optional[TypeId],
):
    """Classifies an annotated alias/param/var declaration type for dynamic `__mlir_type` validation.
    """
    match arenas.types.get(act).kind:
        case (
            .type_type()
            | .meta_type(_)
            | .trait_type(_)
            | .trait_intersection(_)
            | .param_decl_type(_)
            | .param_index_type(_, _)
        ):
            pass
        case .dtype_type():
            is_dt = True
            is_non_t = True
        case _:
            if _is_origin_type_id_fn(
                arenas, pg, import_resolved_target, act, unwrap_meta=True
            ):
                is_orig = True
                is_non_t = True
            else:
                is_non_t = True
                if _is_scalar_int_or_bool_type_id_fn(
                    arenas, pg, import_resolved_target, act
                ):
                    res_t_override = arenas.types.intern(
                        TypeKind.mlir_index_type()
                    )


def _classify_mlir_non_type_alias_act(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    act: TypeId,
    mut is_dt: Bool,
    mut is_orig: Bool,
    mut is_non_t: Bool,
):
    """Classifies an unannotated non-type alias signature type for dynamic `__mlir_type` validation.
    """
    match arenas.types.get(act).kind:
        case (
            .type_type()
            | .meta_type(_)
            | .trait_type(_)
            | .trait_intersection(_)
            | .param_decl_type(_)
            | .param_index_type(_, _)
        ):
            pass
        case .dtype_type():
            is_dt = True
            is_non_t = True
        case (
            .pop_int_literal_type()
            | .pop_float_literal_type()
            | .mlir_int_type(_, _)
            | .mlir_index_type()
            | .string_type()
            | .none_type()
        ):
            is_non_t = True
        case _:
            if not _is_type_or_meta_type_id_fn(
                arenas, act
            ) and _is_origin_type_id_fn(
                arenas, pg, import_resolved_target, act
            ):
                is_orig = True
                is_non_t = True


def _classify_mlir_init_expr_literal(
    mut arenas: MojocArenas,
    ast: FileAstArena,
    init_expr: ExprId,
    mut iv_opt: Optional[Int64],
    mut is_non_t: Bool,
    mut res_t_override: Optional[TypeId],
):
    """Classifies literal/operator initializer expressions for dynamic `__mlir_type` validation.
    """
    var u_init = ast.unwrap_parens(init_expr)
    if u_init.is_valid():
        var ik = ast.get_expr(u_init).kind
        if case .int_lit(iv, _, _) = ik:
            iv_opt = Int64(iv)
            is_non_t = True
            res_t_override = arenas.types.intern(
                TypeKind.pop_int_literal_type()
            )
        elif case (
            .bool_lit(_)
            | .float_lit(_)
            | .string_lit(_, _)
            | .list_lit(_)
            | .unary_op(_, _)
        ) = ik:
            is_non_t = True
        elif case .binary_op(bop, _, _) = ik:
            if bop != AstBinaryOp.bit_and:
                is_non_t = True


def _refine_mlir_dyn_arg_type_override(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    res_t_override: Optional[TypeId],
    iv_opt: Optional[Int64],
    reject_origin_type_alias: Bool,
    mut is_non_t: Bool,
    mut is_dt: Bool,
    mut is_orig: Bool,
    mut has_unresolved_dyn: Bool,
) -> DynamicMlirArgInfo:
    """Refines dynamic `__mlir_type` arg flags from its resolved type and builds `DynamicMlirArgInfo`.
    """
    var is_plist = False
    if res_t_override:
        var act = arenas.types.resolve_canonical(res_t_override.value())
        if act.is_valid() and Int(act.raw) < Int(arenas.types.count()):
            match arenas.types.get(act).kind:
                case .dtype_type():
                    is_dt = True
                case .origin_type(_):
                    is_orig = True
                case .param_list_type(_):
                    is_plist = True
                case .mlir_opaque_type(osym_pl):
                    if arenas.interner.resolve_ref(osym_pl).startswith(
                        "!kgen.param_list<"
                    ):
                        is_plist = True
                case .struct_type(sd_pl_r, _):
                    _ = sd_pl_r
                    if (
                        is_non_t
                        and not reject_origin_type_alias
                        and _is_origin_type_id_fn(
                            arenas, pg, import_resolved_target, act
                        )
                    ):
                        is_orig = True
                case .meta_type(inner_mt):
                    if _is_origin_type_id_fn(
                        arenas,
                        pg,
                        import_resolved_target,
                        inner_mt,
                        unwrap_meta=True,
                    ):
                        is_non_t = True
                        is_orig = False
                case _:
                    if (
                        is_non_t
                        and not reject_origin_type_alias
                        and _is_origin_type_id_fn(
                            arenas, pg, import_resolved_target, act
                        )
                    ):
                        is_orig = True
    if not is_non_t and not is_dt and not is_orig and not res_t_override:
        has_unresolved_dyn = True
    return DynamicMlirArgInfo(
        False,
        String(""),
        res_t_override,
        is_non_t,
        iv_opt,
        is_dt,
        is_orig,
        is_plist,
    )


def _finalize_dynamic_mlir_type(
    mut arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    mut deferred_mlir_type_checks: List[
        Tuple[FileId, UInt32, ExprId, ScopeId, FileSpan]
    ],
    dargs: List[DynamicMlirArgInfo],
    label: String,
    has_unresolved_dyn: Bool,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    eff_site: FileSpan,
) -> Tuple[Optional[TypeId], Optional[DiagId]]:
    """Validates dynamic `__mlir_type` fragments, records deferred checks, and interns opaque type.
    """
    if case .some(v_err) = validate_dynamic_mlir_type_fragments(
        dargs, arenas.types, arenas.interner
    ):
        var did = diag.emit(
            "invalid-mlir-type",
            eff_site,
            v_err,
        )
        return (None, did)
    if has_unresolved_dyn and expr_id.is_valid():
        deferred_mlir_type_checks.append(
            (file_id, ast_idx, expr_id, scope, eff_site)
        )
    if (
        len(dargs) >= 3
        and dargs[0].is_static
        and dargs[0].static_frag == "!kgen.pointer<"
        and dargs[len(dargs) - 1].is_static
        and dargs[len(dargs) - 1].static_frag == ">"
        and not dargs[1].is_static
        and dargs[1].resolved_type.__bool__()
    ):
        var addr_sp: UInt32 = 0
        if len(dargs) >= 5 and dargs[3].int_val:
            addr_sp = UInt32(dargs[3].int_val.value())
        return (
            arenas.types.intern(
                TypeKind.pointer_type(
                    dargs[1].resolved_type.value(), addr_sp, False
                )
            ),
            None,
        )
    if (
        len(dargs) >= 5
        and dargs[0].is_static
        and dargs[0].static_frag == "!lit.ref<"
        and dargs[len(dargs) - 1].is_static
        and dargs[len(dargs) - 1].static_frag == ">"
        and not dargs[1].is_static
        and dargs[1].resolved_type.__bool__()
    ):
        var ref_addr: UInt32 = 0
        if len(dargs) >= 7 and dargs[5].int_val:
            ref_addr = UInt32(dargs[5].int_val.value())
        return (
            arenas.types.intern(
                TypeKind.ref_type(
                    dargs[1].resolved_type.value(),
                    arenas.origins.intern_untracked_origin(
                        OriginMutability.parametric(ParamExprId.INVALID)
                    ),
                    ref_addr,
                )
            ),
            None,
        )
    if (
        len(dargs) >= 3
        and dargs[0].is_static
        and dargs[0].static_frag.startswith("!pop.array<")
        and dargs[len(dargs) - 1].is_static
        and dargs[len(dargs) - 1].static_frag == ">"
    ):
        var arr_elem_t = TypeId.INVALID
        var arr_sz_pe = arenas.param_exprs.intern(
            ParamExprNode.value(PValue.ellipsis_val())
        )
        if (
            len(dargs) >= 5
            and not dargs[3].is_static
            and dargs[3].resolved_type.__bool__()
        ):
            arr_elem_t = dargs[3].resolved_type.value()
            if dargs[1].int_val:
                arr_sz_pe = arenas.param_exprs.make_int(
                    dargs[1].int_val.value(),
                    arenas.types.intern(TypeKind.mlir_index_type()),
                )
        elif (
            len(dargs) == 3
            and not dargs[1].is_static
            and dargs[1].resolved_type.__bool__()
            and "," in dargs[0].static_frag
        ):
            arr_elem_t = dargs[1].resolved_type.value()
            var fb = dargs[0].static_frag.as_bytes()
            var num_v: Int64 = 0
            var saw_d = False
            var ok_d = True
            for fi_b in range(11, len(fb)):
                var ch_b = fb[fi_b]
                if ch_b == UInt8(ord(",")):
                    break
                if ch_b >= UInt8(ord("0")) and ch_b <= UInt8(ord("9")):
                    num_v = num_v * 10 + Int64(ch_b - UInt8(ord("0")))
                    saw_d = True
                elif ch_b != UInt8(ord(" ")):
                    ok_d = False
                    break
            if saw_d and ok_d:
                arr_sz_pe = arenas.param_exprs.make_int(
                    num_v, arenas.types.intern(TypeKind.mlir_index_type())
                )
        if arr_elem_t.is_valid():
            return (
                arenas.types.intern(
                    TypeKind.pop_array_type(arr_sz_pe, arr_elem_t)
                ),
                None,
            )
    return (
        arenas.types.intern(
            TypeKind.mlir_opaque_type(arenas.interner.intern(label))
        ),
        None,
    )


# ==============================================================================
# Pure helpers for `_normalize_struct_subscript_args`
# ==============================================================================


def _pe_refers_to_slot_core(
    arenas: MojocArenas,
    pe: ParamExprId,
    si: Int,
    pdecl: DeclId,
) -> Bool:
    var cur = pe
    var steps = 0
    while (
        cur.is_valid()
        and Int(cur.raw) < len(arenas.param_exprs.nodes)
        and steps < 6
    ):
        steps += 1
        match arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(inner, _) | .downcast(inner, _):
                cur = inner
            case .param_index_ref(d, idx, _):
                return d == 0 and Int(idx) == si
            case .param_decl_ref(pd, _):
                return pdecl.is_valid() and pd == pdecl
            case _:
                return False
    return False


def _extract_origin_mut_pe_from_type_core(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
) -> ParamExprId:
    var cur = arenas.types.resolve_canonical(tid)
    var steps = 0
    while (
        cur.is_valid()
        and Int(cur.raw) < Int(arenas.types.count())
        and steps < 6
    ):
        steps += 1
        match arenas.types.get(cur).kind:
            case .meta_type(inner):
                cur = arenas.types.resolve_canonical(inner)
            case .ref_type(inner, _, _):
                cur = arenas.types.resolve_canonical(inner)
            case .generator_type(_, inner, _):
                cur = arenas.types.resolve_canonical(inner)
            case .origin_type(om):
                if om == OriginMutability.mut():
                    return arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(True))
                    )
                if om == OriginMutability.imm():
                    return arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(False))
                    )
                if case .parametric(mpe) = om:
                    return mpe
                return ParamExprId.INVALID
            case .struct_type(sd_r, psp):
                var sd_u = unwrap_import_decl_cached(
                    arenas.decls, import_resolved_target, sd_r
                )
                var ok = arenas.std_symbols.kind_of_decl(sd_u)
                if ok == StdSymbolKind.mut_origin:
                    return arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(True))
                    )
                if ok == StdSymbolKind.imm_origin:
                    return arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(False))
                    )
                if ok == StdSymbolKind.origin or ok == StdSymbolKind.origin_set:
                    var pv = arenas.types.param_slice_view(psp)
                    if len(pv) > 0 and pv[0].is_valid():
                        return pv[0]
                return ParamExprId.INVALID
            case _:
                return ParamExprId.INVALID
    return ParamExprId.INVALID


def _extract_origin_mut_pe_core(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    pe: ParamExprId,
) -> ParamExprId:
    var cur = pe
    var steps = 0
    while (
        cur.is_valid()
        and Int(cur.raw) < len(arenas.param_exprs.nodes)
        and steps < 6
    ):
        steps += 1
        match arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(inner, _) | .downcast(inner, _):
                cur = inner
            case .value(.origin_val(oid)):
                if oid.is_valid() and Int(oid.raw) < Int(
                    arenas.origins.count()
                ):
                    var om = arenas.origins.mutability_of(oid)
                    if om == OriginMutability.mut():
                        return arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.bool_val(True))
                        )
                    if om == OriginMutability.imm():
                        return arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.bool_val(False))
                        )
                    if case .parametric(mpe) = om:
                        return mpe
                return ParamExprId.INVALID
            case .value(.struct_val(stid, _)) | .value(
                .type_val(stid)
            ) | .value(.singleton_val(stid)):
                return _extract_origin_mut_pe_from_type_core(
                    arenas, pg, import_resolved_target, stid
                )
            case .param_decl_ref(pd, ptid):
                var pd_v = pd
                var r = _extract_origin_mut_pe_from_type_core(
                    arenas, pg, import_resolved_target, ptid
                )
                if r.is_valid():
                    return r
                if arenas.decls.is_valid_id(
                    pd_v
                ) and arenas.decls.has_signature(pd_v):
                    return _extract_origin_mut_pe_from_type_core(
                        arenas,
                        pg,
                        import_resolved_target,
                        arenas.decls.get_signature(pd_v).type_id,
                    )
                return ParamExprId.INVALID
            case .param_index_ref(_, _, ptid):
                return _extract_origin_mut_pe_from_type_core(
                    arenas, pg, import_resolved_target, ptid
                )
            case _:
                return ParamExprId.INVALID
    return ParamExprId.INVALID


def _infer_mut_from_origin_slots_core(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    si: Int,
    pspecs: List[FnParamSpec],
    pdecls: List[DeclId],
    slots: List[ParamExprId],
    filled: List[Bool],
) -> ParamExprId:
    """Infers a leading `//` (`infer_only`) `mut: Bool` slot from any filled
    `origin: Origin[mut=mut]` slot in the same struct parameter list."""
    var target_pdecl = pdecls[si] if si < len(pdecls) else DeclId.INVALID
    var si_is_mut_name = pspecs[si].name_sym == StringInterner.SYM_MUT
    for j in range(len(pspecs)):
        if not filled[j] or not slots[j].is_valid():
            continue
        var formal_t = pspecs[j].type_id
        if not formal_t.is_valid() or Int(formal_t.raw) >= Int(
            arenas.types.count()
        ):
            continue
        var depends_on_si = False
        var ft_cur = arenas.types.resolve_canonical(formal_t)
        match arenas.types.get(ft_cur).kind:
            case .origin_type(.parametric(f_mpe)):
                if _pe_refers_to_slot_core(arenas, f_mpe, si, target_pdecl) or (
                    si_is_mut_name and not f_mpe.is_valid()
                ):
                    depends_on_si = True
            case .struct_type(fsd, fpsp):
                var fsd_u = unwrap_import_decl_cached(
                    arenas.decls, import_resolved_target, fsd
                )
                var fk = arenas.std_symbols.kind_of_decl(fsd_u)
                if fk == StdSymbolKind.origin or fk == StdSymbolKind.origin_set:
                    var fpv = arenas.types.param_slice_view(fpsp)
                    for k in range(len(fpv)):
                        if _pe_refers_to_slot_core(
                            arenas, fpv[k], si, target_pdecl
                        ):
                            depends_on_si = True
                            break
                    if not depends_on_si and si_is_mut_name:
                        depends_on_si = True
            case _:
                pass
        if depends_on_si:
            var mpe = _extract_origin_mut_pe_core(
                arenas, pg, import_resolved_target, slots[j]
            )
            if mpe.is_valid():
                return mpe
    return ParamExprId.INVALID


def _should_skip_struct_sub_norm(
    arenas: MojocArenas,
    import_resolved_target: Dict[DeclId, DeclId],
    base_decl: DeclId,
    arg_pids: List[ParamExprId],
) -> Optional[DeclId]:
    """Returns the unwrapped nominal `DeclId` if struct subscript args should
    be normalized, or `None` if non-nominal target."""
    var eff_decl = unwrap_import_decl_cached(
        arenas.decls, import_resolved_target, base_decl
    )
    if not arenas.decls.is_valid_id(eff_decl):
        return None
    var ekind = arenas.decls.get_entry(eff_decl).kind
    if (
        ekind != DeclKind.struct_decl
        and ekind != DeclKind.enum_decl
        and ekind != DeclKind.union_decl
    ):
        return None
    return eff_decl


def _param_ref_pe_to_type_id(
    mut arenas: MojocArenas, md: DeclId, pe: ParamExprId
) -> TypeId:
    if pe.is_valid() and Int(pe.raw) < len(arenas.param_exprs.nodes):
        if case .param_index_ref(d, idx, _) = arenas.param_exprs.nodes[
            Int(pe.raw)
        ]:
            return arenas.types.intern(TypeKind.param_index_type(d, idx))
    return arenas.types.intern(TypeKind.param_decl_type(md))


def _snapshot_ast_expr_ids_fn(
    ast: FileAstArena, expr_span: SliceSpan
) -> List[ExprId]:
    var ev = ast.view_expr_ids(expr_span)
    var out = List[ExprId](capacity=len(ev))
    for i in range(len(ev)):
        out.append(ev[i])
    return out^


def _decl_needs_body_for_attr_lookup(arenas: MojocArenas, bd: DeclId) -> Bool:
    var be_cur = arenas.decls.get_entry(bd).copy()
    return not be_cur.resolvedness.at_least(DeclResolvedness.body) and (
        be_cur.kind == DeclKind.struct_decl
        or be_cur.kind == DeclKind.enum_decl
        or be_cur.kind == DeclKind.union_decl
        or be_cur.kind == DeclKind.trait_decl
    )


def _finalize_var_or_field_sig(
    mut arenas: MojocArenas,
    decl: DeclId,
    entry: DeclEntry,
    resolved_tid_in: TypeId,
):
    var resolved_tid = resolved_tid_in
    if entry.kind == DeclKind.field_decl and not resolved_tid.is_valid():
        resolved_tid = arenas.types.intern(
            TypeKind.mlir_deferred_type(entry.name_sym)
        )
    _set_simple_decl_sig(arenas, decl, resolved_tid, ScopeId.INVALID, True)


def _finalize_enum_case_sig(
    mut arenas: MojocArenas,
    decl: DeclId,
    parent_decl: DeclId,
    pt_tids: List[TypeId],
    has_parens: Bool,
):
    var case_tid = (
        arenas.decls.get_signature(
            parent_decl
        ).type_id if parent_decl.is_valid()
        and arenas.decls.has_signature(
            parent_decl
        ) else arenas.types.type_type()
    )
    if len(pt_tids) > 0:
        case_tid = arenas.types.intern(
            TypeKind.tuple_type(
                arenas.types.intern_type_slice(ImmSpan(pt_tids))
            )
        )
    elif has_parens:
        case_tid = arenas.types.intern(TypeKind.tuple_type(SliceSpan.EMPTY))
    _set_simple_decl_sig(arenas, decl, case_tid, ScopeId.INVALID, True)


def is_ellipsis_param_expr(arenas: MojocArenas, pe: ParamExprId) -> Bool:
    if not pe.is_valid() or Int(pe.raw) >= len(arenas.param_exprs.nodes):
        return True
    if case .value(.ellipsis_val()) = arenas.param_exprs.nodes[Int(pe.raw)]:
        return True
    return False


def _normalize_struct_subscript_args_core(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    eff_decl: DeclId,
    arg_pids: List[ParamExprId],
    arg_kws: List[UInt32],
    base_pspan: SliceSpan = SliceSpan.EMPTY,
    fill_trailing_ellipsis: Bool = False,
    arg_unpacked: List[Bool] = List[Bool](),
) -> List[ParamExprId]:
    """Maps positional/keyword struct subscript args to canonical parameter slots with defaults,
    preserving already-bound params in `base_pspan` for partial generic aliases (`Scalar = SIMD[_, length=1]`).
    """
    var p_span = arenas.decls.get_param_specs(eff_decl)
    if p_span.is_empty() and arenas.decls.has_signature(eff_decl):
        var sig_tid = arenas.types.resolve_canonical(
            arenas.decls.get_signature(eff_decl).type_id
        )
        if sig_tid.is_valid() and Int(sig_tid.raw) < Int(arenas.types.count()):
            if case .type_signature(ps_sig) = arenas.types.get(sig_tid).kind:
                p_span = ps_sig
    if p_span.is_empty():
        return arg_pids.copy()
    var p_view = arenas.types.fn_param_slice_view(p_span)
    var pspecs = List[FnParamSpec](capacity=len(p_view))
    var has_infer_only = False
    var has_trailing_var = False
    for i in range(len(p_view)):
        var sp = p_view[i]
        var is_var_sp = (
            sp.passing == PassingKind.variadic_types
            or sp.passing == PassingKind.variadic_vals
        )
        if (is_var_sp and i != len(p_view) - 1) or (
            sp.passing == PassingKind.infer_only
            and arenas.decls.get_entry(eff_decl).source_kind
            == DeclOriginSource.mojoc_bytecode
        ):
            return arg_pids.copy()
        if is_var_sp:
            has_trailing_var = True
        if sp.passing == PassingKind.infer_only:
            has_infer_only = True
        pspecs.append(sp)
    if has_trailing_var and (not has_infer_only or len(pspecs) < 2):
        return arg_pids.copy()
    var n_slots = len(pspecs)
    if n_slots == 0:
        return arg_pids.copy()
    var var_slot_idx = n_slots - 1 if has_trailing_var else -1
    var var_tail_pids = List[ParamExprId]()
    var var_tail_unpacked = List[Bool]()

    var pdecls = List[DeclId]()
    if arenas.decls.has_signature(eff_decl):
        var pdecl_view = arenas.decls.decl_ids_view(
            arenas.decls.get_signature(eff_decl).param_decls
        )
        for i in range(len(pdecl_view)):
            pdecls.append(pdecl_view[i])

    var slots = List[ParamExprId](capacity=n_slots)
    var filled = List[Bool](capacity=n_slots)
    for _ in range(n_slots):
        slots.append(ParamExprId.INVALID)
        filled.append(False)

    if not base_pspan.is_empty():
        var base_pv = arenas.types.param_slice_view(base_pspan)
        var base_has_holes = len(base_pv) < n_slots
        for bi in range(min(len(base_pv), n_slots)):
            if is_ellipsis_param_expr(arenas, base_pv[bi]):
                base_has_holes = True
        if base_has_holes:
            for bi in range(min(len(base_pv), n_slots)):
                if not is_ellipsis_param_expr(arenas, base_pv[bi]):
                    slots[bi] = base_pv[bi]
                    filled[bi] = True

    var pos_idx = 0
    var seen_kw = False
    for i in range(len(arg_pids)):
        var kw = arg_kws[i] if i < len(arg_kws) else UInt32(0)
        if kw == 0:
            if seen_kw:
                return arg_pids.copy()
            while pos_idx < n_slots and (
                filled[pos_idx]
                or pspecs[pos_idx].passing == PassingKind.infer_only
            ):
                pos_idx += 1
            if (
                pos_idx >= n_slots
                or pspecs[pos_idx].passing == PassingKind.kw_only
            ):
                if has_trailing_var and var_slot_idx >= 0:
                    var_tail_pids.append(arg_pids[i])
                    var_tail_unpacked.append(
                        arg_unpacked[i] if i < len(arg_unpacked) else False
                    )
                    continue
                return arg_pids.copy()
            if has_trailing_var and pos_idx == var_slot_idx:
                var_tail_pids.append(arg_pids[i])
                var_tail_unpacked.append(
                    arg_unpacked[i] if i < len(arg_unpacked) else False
                )
                continue
            slots[pos_idx] = arg_pids[i]
            filled[pos_idx] = True
            pos_idx += 1
        else:
            var target_idx = -1
            for si in range(n_slots):
                if pspecs[si].name_sym == kw:
                    target_idx = si
                    break
            if (
                target_idx < 0
                or (
                    filled[target_idx]
                    and not is_ellipsis_param_expr(arenas, slots[target_idx])
                )
                or pspecs[target_idx].passing == PassingKind.pos_only
            ):
                return arg_pids.copy()
            if pspecs[target_idx].passing != PassingKind.infer_only:
                seen_kw = True
            slots[target_idx] = arg_pids[i]
            filled[target_idx] = True

    if has_trailing_var and var_slot_idx >= 0 and not filled[var_slot_idx]:
        if len(var_tail_pids) == 1:
            var tp0 = var_tail_pids[0]
            var is_unp_or_list = (
                len(var_tail_unpacked) == 1 and var_tail_unpacked[0]
            )
            if (
                not is_unp_or_list
                and tp0.is_valid()
                and Int(tp0.raw) < len(arenas.param_exprs.nodes)
            ):
                var var_cand_pd = DeclId.INVALID
                match arenas.param_exprs.nodes[Int(tp0.raw)]:
                    case (
                        .unpacked(_)
                        | .value(.param_list_val(_, _))
                        | .value(.ellipsis_val())
                    ):
                        is_unp_or_list = True
                    case .param_decl_ref(pd_v0, pt_v0):
                        if pt_v0.is_valid() and Int(pt_v0.raw) < Int(
                            arenas.types.count()
                        ):
                            var pt_v0c = arenas.types.resolve_canonical(pt_v0)
                            if pt_v0c.is_valid() and Int(pt_v0c.raw) < Int(
                                arenas.types.count()
                            ):
                                if case .param_list_type(_) = arenas.types.get(
                                    pt_v0c
                                ).kind:
                                    is_unp_or_list = True
                        if not is_unp_or_list:
                            var_cand_pd = pd_v0
                    case .value(.type_val(tv_v0)):
                        if tv_v0.is_valid() and Int(tv_v0.raw) < Int(
                            arenas.types.count()
                        ):
                            var tv_v0c = arenas.types.resolve_canonical(tv_v0)
                            if tv_v0c.is_valid() and Int(tv_v0c.raw) < Int(
                                arenas.types.count()
                            ):
                                if case .param_decl_type(pd_v0) = (
                                    arenas.types.get(tv_v0c).kind
                                ):
                                    var_cand_pd = pd_v0
                    case _:
                        pass
                if (
                    not is_unp_or_list
                    and var_cand_pd.is_valid()
                    and arenas.decls.is_valid_id(var_cand_pd)
                ):
                    var vpar = unwrap_import_decl_cached(
                        arenas.decls,
                        import_resolved_target,
                        arenas.decls.get_entry(var_cand_pd).parent_decl,
                    )
                    if arenas.decls.is_valid_id(
                        vpar
                    ) and arenas.decls.has_signature(vpar):
                        var vp_dview = arenas.decls.decl_ids_view(
                            arenas.decls.get_signature(vpar).param_decls
                        )
                        var vp_sview = arenas.types.fn_param_slice_view(
                            arenas.decls.get_param_specs(vpar)
                        )
                        var vn = min(len(vp_dview), len(vp_sview))
                        for vpi in range(vn):
                            if vp_dview[vpi] == var_cand_pd:
                                if (
                                    vp_sview[vpi].passing
                                    == PassingKind.variadic_types
                                    or vp_sview[vpi].passing
                                    == PassingKind.variadic_vals
                                ):
                                    is_unp_or_list = True
                                break
            if is_unp_or_list:
                slots[var_slot_idx] = tp0
                filled[var_slot_idx] = True
        if not filled[var_slot_idx]:
            var pl_tid = pspecs[var_slot_idx].type_id
            if not pl_tid.is_valid():
                pl_tid = arenas.types.type_type()
            slots[var_slot_idx] = arenas.param_exprs.intern(
                ParamExprNode.value(
                    PValue.param_list_val(
                        pl_tid,
                        arenas.param_exprs.push_args(ImmSpan(var_tail_pids)),
                    )
                )
            )
            filled[var_slot_idx] = True

    if has_infer_only:
        var ell_pe = arenas.param_exprs.intern(
            ParamExprNode.value(PValue.ellipsis_val())
        )
        for si in range(n_slots):
            if filled[si] or pspecs[si].passing != PassingKind.infer_only:
                continue
            var inf_pe = _infer_mut_from_origin_slots_core(
                arenas,
                pg,
                import_resolved_target,
                si,
                pspecs,
                pdecls,
                slots,
                filled,
            )
            if inf_pe.is_valid():
                slots[si] = inf_pe
                filled[si] = True
            else:
                slots[si] = ell_pe
                filled[si] = True

    var ell_def = arenas.param_exprs.intern(
        ParamExprNode.value(PValue.ellipsis_val())
    )
    for si in range(n_slots):
        if not filled[si]:
            if fill_trailing_ellipsis:
                slots[si] = ell_def
                filled[si] = True
            elif pspecs[si].has_default:
                if pspecs[si].default_expr.is_valid():
                    slots[si] = _subst_struct_default_expr_fn(
                        arenas, pspecs[si].default_expr, pdecls, slots
                    )
                else:
                    slots[si] = ell_def
                filled[si] = True
            else:
                return arg_pids.copy()

    return slots^


def merge_partial_struct_subscript_args(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    eff_decl: DeclId,
    base_pspan: SliceSpan,
    arg_pids: List[ParamExprId],
    arg_kws: List[UInt32],
    fill_trailing_ellipsis: Bool = False,
    arg_unpacked: List[Bool] = List[Bool](),
) -> List[ParamExprId]:
    """Shared Phase 2 / Phase 3 helper that fills `ellipsis_val()` holes in
    `base_pspan` positionally and overlays keyword args while preserving all
    already-bound parameters."""
    return _normalize_struct_subscript_args_core(
        arenas,
        pg,
        import_resolved_target,
        eff_decl,
        arg_pids,
        arg_kws,
        base_pspan,
        fill_trailing_ellipsis,
        arg_unpacked,
    )


# ==============================================================================
# Pure helpers for `_lower_ast_to_param_expr`
# ==============================================================================


def _lower_ast_float_lit_pe(
    mut arenas: MojocArenas, fsym: UInt32
) -> ParamExprId:
    var fstr = String(arenas.interner.resolve_ref(fsym)).replace("_", "")
    try:
        var fv = atof(fstr)
        var ftid = arenas.types.intern(TypeKind.pop_float_literal_type())
        arenas.param_exprs.mark_float_literal_type(ftid)
        return arenas.param_exprs.intern(
            ParamExprNode.value(
                PValue.float_val(bitcast[.uint64](Float64(fv)), ftid)
            )
        )
    except err:
        _ = err
    return ParamExprId.INVALID


def _lower_ast_string_lit_pe(
    mut arenas: MojocArenas, ast: FileAstArena, sspan: SliceSpan
) -> ParamExprId:
    var syms = ast.view_syms(sspan)
    var joined = String("")
    for i in range(len(syms)):
        joined += strip_string_lit_quotes(
            String(arenas.interner.resolve_ref(syms[i]))
        )
    var s_sym = arenas.interner.intern(joined)
    return arenas.param_exprs.intern(
        ParamExprNode.value(PValue.string_val(s_sym))
    )


def _lower_conforms_to_trait_pe(
    mut arenas: MojocArenas,
    subject_pe: ParamExprId,
    trait_tid_raw: TypeId,
) -> ParamExprId:
    """Builds `type_conforms_to_trait` (or logical_and over trait intersection) for `conforms_to`/`all_conforms_to`.
    """
    var tr_tid = arenas.types.resolve_canonical(
        _unwrap_meta_type_id_fn(arenas, trait_tid_raw)
    )
    var tr_kind = arenas.types.get(tr_tid).kind
    if case .trait_type(tref) = tr_kind:
        return arenas.param_exprs.intern(
            ParamExprNode.type_conforms_to_trait(subject_pe, tref)
        )
    if case .trait_intersection(tspan) = tr_kind:
        var members = arenas.types.trait_ref_slice_view(tspan)
        var mlist = List[TraitRefId]()
        for mi in range(len(members)):
            mlist.append(members[mi])
        if len(mlist) > 0:
            var bool_tid = arenas.types.intern(TypeKind.mlir_int_type(1, False))
            var acc = arenas.param_exprs.intern(
                ParamExprNode.type_conforms_to_trait(subject_pe, mlist[0])
            )
            for mi in range(1, len(mlist)):
                var nxt = arenas.param_exprs.intern(
                    ParamExprNode.type_conforms_to_trait(subject_pe, mlist[mi])
                )
                var and_args: List[ParamExprId] = [acc, nxt]
                acc = arenas.param_exprs.fold_param_op(
                    ParamOpCode.logical_and,
                    arenas.param_exprs.push_args(ImmSpan(and_args)),
                    bool_tid,
                )
            return acc
    return ParamExprId.INVALID


def _is_alias_type_sig_generator_meta(
    arenas: MojocArenas, sig_tid: TypeId
) -> Bool:
    """Checks if an alias signature type unwraps through generator_type layers to `meta_type`.
    """
    var u_tid = sig_tid
    var u_steps = 0
    while u_steps < 4 and u_tid.is_valid():
        var u_ct = arenas.types.resolve_canonical(u_tid)
        if not u_ct.is_valid() or Int(u_ct.raw) >= Int(arenas.types.count()):
            break
        match arenas.types.get(u_ct).kind:
            case .meta_type(_):
                return True
            case .generator_type(_, body, _):
                u_tid = body
                u_steps += 1
            case _:
                break
    return False


def _lower_float_literal_isa_method_pe(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    mname: String,
    bpe: ParamExprId,
    base_tid_opt: Optional[TypeId],
    int_tid: TypeId,
) -> Optional[ParamExprId]:
    """Lowers `FloatLiteral.{is_nan, is_neg_zero}()` to `ParamOpCode.float_literal_isa`.
    """
    var is_fl_base = False
    if base_tid_opt:
        var bct = arenas.types.resolve_canonical(base_tid_opt.value())
        if bct.is_valid() and Int(bct.raw) < Int(arenas.types.count()):
            match arenas.types.get(bct).kind:
                case .pop_float_literal_type():
                    is_fl_base = True
                case .struct_type(sd_raw, _):
                    var sd = unwrap_import_decl_cached(
                        arenas.decls, import_resolved_target, sd_raw
                    )
                    if arenas.std_symbols.is_kind(
                        sd, StdSymbolKind.float_literal
                    ):
                        is_fl_base = True
                case _:
                    pass
    if not is_fl_base and bpe.is_valid():
        if _classify_param_expr_float_or_simd_fn(
            arenas, pg, import_resolved_target, bpe
        )[0]:
            var bnode = arenas.param_exprs.nodes[Int(bpe.raw)]
            var b_tid = TypeId.INVALID
            match bnode:
                case .param_decl_ref(_, bt) | .param_index_ref(_, _, bt):
                    b_tid = bt
                case .value(bpv):
                    if case .float_val(_, bt) = bpv:
                        b_tid = bt
                case _:
                    pass
            if b_tid.is_valid():
                var bct = arenas.types.resolve_canonical(b_tid)
                if bct.is_valid() and Int(bct.raw) < Int(arenas.types.count()):
                    if case .pop_float_literal_type() = arenas.types.get(
                        bct
                    ).kind:
                        is_fl_base = True
                    elif case .struct_type(sd_raw, _) = arenas.types.get(
                        bct
                    ).kind:
                        if arenas.std_symbols.is_kind(
                            sd_raw, StdSymbolKind.float_literal
                        ):
                            is_fl_base = True
    if is_fl_base and bpe.is_valid():
        var bool_tid = arenas.types.intern(TypeKind.mlir_int_type(1, False))
        var kind_val = Int64(4 if mname == "is_nan" else 1)
        var fl_args: List[ParamExprId] = [
            bpe,
            arenas.param_exprs.make_int(kind_val, int_tid),
        ]
        return arenas.param_exprs.fold_param_op(
            ParamOpCode.float_literal_isa,
            arenas.param_exprs.push_args(ImmSpan(fl_args)),
            bool_tid,
        )
    return None


# ==============================================================================
# Pure helpers for `_select_where_fn_candidate` & `_scan_where_expr_for_runtime_value`
# ==============================================================================


def _is_fn_type_static_in_arena(arenas: MojocArenas, sig_tid: TypeId) -> Bool:
    var ft = arenas.types.resolve_canonical(sig_tid)
    if ft.is_valid() and Int(ft.raw) < Int(arenas.types.count()):
        if case .fn_type(_, _, _, midx) = arenas.types.get(ft).kind:
            return arenas.types.fn_metadata(midx).is_static
        if case .generator_type(_, bt_id, _) = arenas.types.get(ft).kind:
            var bt = arenas.types.resolve_canonical(bt_id)
            if bt.is_valid() and Int(bt.raw) < Int(arenas.types.count()):
                if case .fn_type(_, _, _, midx) = arenas.types.get(bt).kind:
                    return arenas.types.fn_metadata(midx).is_static
    return False


def _match_where_fn_candidate_arity(
    arenas: MojocArenas,
    fd: DeclId,
    sarg_count: Int,
    sarg_keywords: List[UInt32],
    call_arg_count: Int,
    receiver_is_instance: Bool,
) -> Tuple[Bool, Bool]:
    """Returns `(matched, is_generic)` for a signature-resolved fn decl in a `where` clause.
    """
    var fsig = arenas.decls.get_signature(fd).copy()
    var p_span = SliceSpan.EMPTY
    var a_span = SliceSpan.EMPTY
    var is_static_fn = False
    var f_tid = arenas.types.resolve_canonical(fsig.type_id)
    if f_tid.is_valid() and Int(f_tid.raw) < Int(arenas.types.count()):
        if case .fn_type(ps, aspan, _, midx) = arenas.types.get(f_tid).kind:
            p_span = ps
            a_span = aspan
            is_static_fn = arenas.types.fn_metadata(midx).is_static
        elif case .generator_type(ps, body_tid, _) = (
            arenas.types.get(f_tid).kind
        ):
            p_span = ps
            var bt = arenas.types.resolve_canonical(body_tid)
            if bt.is_valid() and Int(bt.raw) < Int(arenas.types.count()):
                if case .fn_type(_, aspan, _, midx) = (
                    arenas.types.get(bt).kind
                ):
                    a_span = aspan
                    is_static_fn = arenas.types.fn_metadata(midx).is_static
    var p_specs = arenas.types.fn_param_slice_view(p_span)
    var pdecls = arenas.decls.decl_ids_view(fsig.param_decls)
    var is_generic = (len(pdecls) > 0) or (len(p_specs) > 0)
    if sarg_count > 0 and not is_generic:
        return (False, False)
    var has_pvar = False
    for pi in range(len(p_specs)):
        if (
            p_specs[pi].passing == PassingKind.variadic_types
            or p_specs[pi].passing == PassingKind.variadic_vals
        ):
            has_pvar = True
            break
    if sarg_count > 0 and not has_pvar and sarg_count > len(p_specs):
        return (False, False)
    for ki in range(len(sarg_keywords)):
        var kw = sarg_keywords[ki]
        if kw == 0:
            continue
        var found_kw = False
        for pi in range(len(pdecls)):
            var pk = (
                p_specs[pi].passing if pi
                < len(p_specs) else PassingKind.pos_or_kw
            )
            if pk == PassingKind.pos_only or pk == PassingKind.implicit:
                continue
            if arenas.decls.get_entry(pdecls[pi]).name_sym == kw:
                found_kw = True
                break
        if not found_kw:
            for pi in range(len(p_specs)):
                if (
                    p_specs[pi].passing == PassingKind.pos_only
                    or p_specs[pi].passing == PassingKind.implicit
                ):
                    continue
                if p_specs[pi].name_sym == kw:
                    found_kw = True
                    break
        if not found_kw:
            return (False, False)
    var a_specs = arenas.types.fn_param_slice_view(a_span)
    var min_args = 0
    var has_avar = False
    for ai in range(len(a_specs)):
        var pk = a_specs[ai].passing
        if pk == PassingKind.variadic_types or pk == PassingKind.variadic_vals:
            has_avar = True
        elif not a_specs[ai].has_default:
            min_args += 1
    var eff_call_arg_count = call_arg_count + (
        1 if (receiver_is_instance and not is_static_fn) else 0
    )
    if eff_call_arg_count >= min_args and (
        has_avar or eff_call_arg_count <= len(a_specs)
    ):
        return (True, is_generic)
    return (False, False)


def _collect_simple_where_child_exprs(
    ast: FileAstArena, expr_id: ExprId
) -> Tuple[Bool, List[ExprId]]:
    """Collects child expressions for pure structural AST nodes in `where` runtime-value scanning.
    Returns `(handled, children)`."""
    var children = List[ExprId]()
    match ast.get_expr(expr_id).kind:
        case .unary_op(_, inner):
            children.append(inner)
            return (True, children^)
        case .binary_op(_, lhs, rhs):
            children.append(lhs)
            children.append(rhs)
            return (True, children^)
        case .chained_cmp(ops_span, _):
            var ov = ast.view_expr_ids(ops_span)
            for i in range(len(ov)):
                children.append(ov[i])
            return (True, children^)
        case .if_else(then_e, cond_e, else_e):
            children.append(cond_e)
            children.append(then_e)
            children.append(else_e)
            return (True, children^)
        case .tuple_lit(espan) | .list_lit(espan):
            var ev = ast.view_expr_ids(espan)
            for i in range(len(ev)):
                children.append(ev[i])
            return (True, children^)
        case .dict_lit(espan) | .set_init_lit(espan):
            var dv = ast.view_dict_entries(espan)
            for i in range(len(dv)):
                if dv[i].key.is_valid():
                    children.append(dv[i].key)
                if dv[i].value.is_valid():
                    children.append(dv[i].value)
            return (True, children^)
        case .slice_lit(start_e, stop_e, step_e):
            if start_e.is_valid():
                children.append(start_e)
            if stop_e.is_valid():
                children.append(stop_e)
            if step_e.is_valid():
                children.append(step_e)
            return (True, children^)
        case .magic_call(mk, args_span):
            if (
                mk == AstMagicKind.magic_type_of
                or mk == AstMagicKind.magic_origin_of
            ):
                return (True, children^)
            var aview = ast.view_call_args(args_span)
            for i in range(len(aview)):
                children.append(aview[i].value)
            return (True, children^)
        case .subscript(sub_b, sub_s):
            children.append(sub_b)
            var sview = ast.view_call_args(sub_s)
            for i in range(len(sview)):
                children.append(sview[i].value)
            return (True, children^)
        case _:
            return (False, children^)


# ==============================================================================
# Pure helpers for `_resolve_mojo_source_signature`
# ==============================================================================


def _extract_type_decl_decorators(
    mut arenas: MojocArenas,
    ast: FileAstArena,
    dec_ids: List[ExprId],
) -> Tuple[TypeConvention, Bool, UInt32]:
    var conv = TypeConvention.memory_only
    var allow_legacy = False
    var lin_msg_sym = UInt32(0)
    for i in range(len(dec_ids)):
        var dinfo = _unpack_decorator_info(ast, dec_ids[i], arenas.interner)
        var dname = String(arenas.interner.resolve_ref(dinfo[0]))
        if dname == "register_passable":
            if len(dinfo[1]) > 0 and dinfo[1][0] == "trivial":
                conv = TypeConvention.register_passable_trivial
            else:
                conv = TypeConvention.register_passable
        elif dname == "__allow_legacy_any_origin_fields":
            allow_legacy = True
        elif dname == "explicit_destroy" and len(dinfo[1]) > 0:
            lin_msg_sym = arenas.interner.intern(dinfo[1][0])
    return (conv, allow_legacy, lin_msg_sym)


def _extract_trait_ref_from_sig_type(
    arenas: MojocArenas, sig_tid: TypeId
) -> Optional[TraitRefId]:
    if not sig_tid.is_valid():
        return None
    var inner_t = sig_tid
    if case .meta_type(ut) = arenas.types.get(inner_t).kind:
        inner_t = ut
    if case .trait_type(tref) = arenas.types.get(inner_t).kind:
        return tref
    return None


def _exclude_later_ancestor_decls_from_fn_scope(
    mut arenas: MojocArenas,
    entry: DeclEntry,
    fn_scope: ScopeId,
):
    if not (entry.span.file.is_valid() and entry.scope.is_valid()):
        return
    var later_vars = List[DeclId]()
    var anc_cur = entry.scope
    var anc_steps = 0
    var max_anc = len(arenas.scopes._scopes)
    while (
        anc_cur.is_valid()
        and Int(anc_cur.raw) < max_anc
        and anc_steps < max_anc
    ):
        var akind = arenas.scopes._scopes[Int(anc_cur.raw)].kind
        if akind != ScopeKind.fn_scope and akind != ScopeKind.block_scope:
            break
        for kv in arenas.scopes._scopes[Int(anc_cur.raw)].bindings.items():
            for bi in range(len(kv.value)):
                var cand_d = kv.value[bi]
                if arenas.decls.is_valid_id(cand_d):
                    var cand_e = arenas.decls.get_entry(cand_d).copy()
                    if (
                        (
                            cand_e.kind == DeclKind.var_decl
                            or cand_e.kind == DeclKind.alias_decl
                            or cand_e.kind == DeclKind.fn_decl
                        )
                        and cand_e.span.file == entry.span.file
                        and cand_e.span.start_byte > entry.span.start_byte
                    ):
                        later_vars.append(cand_d)
        anc_cur = arenas.scopes._scopes[Int(anc_cur.raw)].parent
        anc_steps += 1
    for li in range(len(later_vars)):
        arenas.scopes.exclude_ancestor_decl(fn_scope, later_vars[li])


def _extract_fn_decl_decorators(
    mut arenas: MojocArenas,
    mut builtin_inline_fns: Set[DeclId],
    mut nonmaterializable_decls: Dict[DeclId, UInt32],
    ast: FileAstArena,
    decl: DeclId,
    dec_ids: List[ExprId],
    abi_sym: UInt32,
) -> Tuple[Bool, Bool, Bool, Bool, Bool, Bool, UInt8]:
    """Returns `(is_static, is_implicit, is_comptime_only, is_nested_ro, allow_legacy, is_c_abi, nested_origin_access)`.
    """
    var is_static = False
    var is_implicit = False
    var is_comptime_only = False
    var nested_origin_access: UInt8 = FnMetadata.NESTED_UNRESTRICTED
    var allow_legacy = False
    var is_c_abi = False
    for i in range(len(dec_ids)):
        var dinfo = _unpack_decorator_info(ast, dec_ids[i], arenas.interner)
        var dname = String(arenas.interner.resolve_ref(dinfo[0]))
        if dname == "staticmethod":
            is_static = True
        elif dname == "implicit":
            is_implicit = True
        elif dname == "__comptime_only" or dname == "comptime_only":
            is_comptime_only = True
        elif dname == "__unsafe_nested_origins_read_none":
            nested_origin_access = FnMetadata.NESTED_READ_NONE
        elif dname == "__unsafe_nested_origins_read_only":
            if nested_origin_access < FnMetadata.NESTED_READ_ONLY:
                nested_origin_access = FnMetadata.NESTED_READ_ONLY
        elif dname == "__allow_legacy_any_origin_fields":
            allow_legacy = True
        elif dname == "always_inline":
            if len(dinfo[1]) > 0 and dinfo[1][0] == "builtin":
                builtin_inline_fns.add(decl)
        elif dname == "export":
            is_c_abi = True
        elif dname == "__nonmaterializable":
            var msg_s = dinfo[1][0] if len(dinfo[1]) > 0 else String("")
            nonmaterializable_decls[decl] = arenas.interner.intern(msg_s)
    if abi_sym != 0 and arenas.interner.resolve_ref(abi_sym) == "C":
        is_c_abi = True
    return (
        is_static,
        is_implicit,
        is_comptime_only,
        nested_origin_access != 0,
        allow_legacy,
        is_c_abi,
        nested_origin_access,
    )


def _alloc_and_bind_param_decl(
    mut arenas: MojocArenas,
    name_sym: UInt32,
    parent_decl: DeclId,
    owner_module: ModuleId,
    target_scope: ScopeId,
    span: FileSpan,
    ptid: TypeId,
) -> DeclId:
    var pd = arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.param_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            name_sym,
            parent_decl,
            owner_module,
            target_scope,
            span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = arenas.decls.set_signature(
        pd,
        DeclSignature(
            pd,
            ptid,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    if name_sym != 0:
        arenas.scopes.bind(target_scope, name_sym, pd)
    return pd


def _push_parent_type_param_scope(
    arenas: MojocArenas,
    mut param_scope_stack: List[ParameterScopeEntry],
    parent_decl: DeclId,
) -> Int:
    if parent_decl.is_valid() and arenas.decls.has_signature(parent_decl):
        var parent_sig = arenas.decls.get_signature(parent_decl).copy()
        if not parent_sig.param_decls.is_empty():
            var p_list = List[DeclId]()
            var pv = arenas.decls.decl_ids_view(parent_sig.param_decls)
            for pi in range(len(pv)):
                p_list.append(pv[pi])
            param_scope_stack.append(
                ParameterScopeEntry(
                    parent_sig.members_scope,
                    ParameterScopeKind.type_signature,
                    parent_decl,
                    p_list^,
                )
            )
            return 1
    return 0


def _build_fn_rt_arg_tables(
    arenas: MojocArenas,
    entry: DeclEntry,
    ap_specs: List[FnParamSpec],
) -> Tuple[Set[UInt32], Dict[UInt32, TypeId], DeclId]:
    var fn_rt_arg_syms = Set[UInt32]()
    var fn_rt_arg_types = Dict[UInt32, TypeId]()
    var fn_self_struct_decl = DeclId.INVALID
    if arenas.decls.is_valid_id(entry.parent_decl):
        var pk = arenas.decls.get_entry(entry.parent_decl).kind
        if (
            pk == DeclKind.struct_decl
            or pk == DeclKind.enum_decl
            or pk == DeclKind.union_decl
            or pk == DeclKind.trait_decl
        ):
            fn_self_struct_decl = entry.parent_decl
    for ai in range(len(ap_specs)):
        var asym = ap_specs[ai].name_sym
        if asym != 0:
            fn_rt_arg_syms.add(asym)
            if ap_specs[ai].type_id.is_valid():
                fn_rt_arg_types[asym] = ap_specs[ai].type_id
    return (fn_rt_arg_syms^, fn_rt_arg_types^, fn_self_struct_decl)


def _promote_named_out_arg_and_finalize_fn_sig(
    mut arenas: MojocArenas,
    mut arg_ref_origins: Dict[Tuple[DeclId, UInt32], OriginId],
    decl: DeclId,
    entry: DeclEntry,
    fn_scope: ScopeId,
    sig: AstFnSignature,
    pdecls: List[DeclId],
    tp_specs: List[FnParamSpec],
    mut ap_specs: List[FnParamSpec],
    n_arg_specs: Int,
    mut ret_tid: TypeId,
    err_tid: TypeId,
    mut named_out_idx: Int16,
    where_span: SliceSpan,
    is_static: Bool,
    is_implicit: Bool,
    is_comptime_only: Bool,
    is_nested_ro: Bool,
    allow_legacy: Bool,
    is_c_abi: Bool,
    nested_origin_access: UInt8 = 0,
    access_sets_in: SliceSpan = SliceSpan.EMPTY,
):
    """Promotes non-`__init__` named `out` argument to return type, computes `is_thin`, and commits fn signature.
    """
    var access_sets = access_sets_in
    if (
        named_out_idx >= 0
        and entry.name_sym != StringInterner.SYM_INIT
        and Int(named_out_idx) < len(ap_specs)
    ):
        var out_idx_i = Int(named_out_idx)
        if (
            not sig.return_type.is_valid()
            or ret_tid == arenas.types.none_type()
        ):
            ret_tid = ap_specs[out_idx_i].type_id
        var filtered_ap = List[FnParamSpec](capacity=len(ap_specs) - 1)
        for fi in range(len(ap_specs)):
            if fi != out_idx_i:
                filtered_ap.append(ap_specs[fi])
        ap_specs = filtered_ap^
        for fi in range(out_idx_i + 1, n_arg_specs):
            var aro = arg_ref_origins.pop((decl, UInt32(fi)), OriginId.INVALID)
            if aro.is_valid():
                arg_ref_origins[(decl, UInt32(fi - 1))] = aro
        access_sets = _shift_access_sets_after_out_promotion(
            arenas.types, arenas.origins, access_sets, UInt16(out_idx_i)
        )
        named_out_idx = Int16(-1)

    var is_thin_fn = sig.is_thin
    if not is_thin_fn and not sig.has_capture_list:
        if is_static or not arenas.decls.is_valid_id(entry.parent_decl):
            is_thin_fn = True
        else:
            var pk_top = arenas.decls.get_entry(entry.parent_decl).kind
            if (
                pk_top == DeclKind.module_decl
                or pk_top == DeclKind.file_module_decl
                or pk_top == DeclKind.package_decl
                or pk_top == DeclKind.struct_decl
                or pk_top == DeclKind.enum_decl
                or pk_top == DeclKind.union_decl
                or pk_top == DeclKind.trait_decl
                or pk_top == DeclKind.extension_decl
            ):
                is_thin_fn = True

    var eff_noa = nested_origin_access
    if sig.nested_origin_access > eff_noa:
        eff_noa = sig.nested_origin_access
    if eff_noa == 0 and is_nested_ro:
        eff_noa = FnMetadata.NESTED_READ_ONLY
    var fmeta = FnMetadata(
        sig.is_raising,
        err_tid,
        is_comptime_only,
        is_static,
        is_implicit,
        is_c_abi,
        is_thin_fn,
        sig.is_async,
        0,
        SliceSpan.EMPTY,
        False,
        named_out_idx,
        allow_legacy,
        SliceSpan.EMPTY,
        eff_noa,
        access_sets,
    )
    var meta_idx = arenas.types.intern_fn_metadata(fmeta)
    var tp_span = arenas.types.intern_fn_param_slice(ImmSpan(tp_specs))
    var fn_tid = arenas.types.intern(
        TypeKind.fn_type(
            tp_span,
            arenas.types.intern_fn_param_slice(ImmSpan(ap_specs)),
            ret_tid,
            meta_idx,
        )
    )
    var pdecls_span = arenas.decls.push_decl_ids(ImmSpan(pdecls))
    _ = arenas.decls.set_signature(
        decl,
        DeclSignature(
            decl,
            fn_tid,
            pdecls_span,
            where_span,
            SliceSpan.EMPTY,
            fn_scope,
            True,
            TypeConvention.memory_only,
            0,
            allow_legacy,
        ),
    )
    if not tp_span.is_empty():
        arenas.decls.set_param_specs(decl, tp_span)


def _finalize_alias_decl_signature(
    mut arenas: MojocArenas,
    decl: DeclId,
    eval_scope: ScopeId,
    pdecls: List[DeclId],
    gen_param_specs: List[FnParamSpec],
    mut resolved_tid: TypeId,
    where_span: SliceSpan,
):
    if len(gen_param_specs) > 0:
        var body_tid = (
            resolved_tid if resolved_tid.is_valid() else arenas.types.type_type()
        )
        var gp_span = arenas.types.intern_fn_param_slice(
            ImmSpan(gen_param_specs)
        )
        var gc_list = List[ConstraintId]()
        var gc_view = arenas.decls.constraints_view(where_span)
        for ci in range(len(gc_view)):
            gc_list.append(gc_view[ci])
        var gt_cspan = arenas.types.intern_constraint_slice(ImmSpan(gc_list))
        resolved_tid = arenas.types.intern(
            TypeKind.generator_type(gp_span, body_tid, gt_cspan)
        )

    var pdecls_span = arenas.decls.push_decl_ids(ImmSpan(pdecls))
    _ = arenas.decls.set_signature(
        decl,
        DeclSignature(
            decl,
            resolved_tid,
            pdecls_span,
            where_span,
            SliceSpan.EMPTY,
            eval_scope if len(gen_param_specs) > 0 else ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )


def _lookup_comptime_decl_ast(
    files: SourceFileTable,
    decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    d: DeclId,
) -> Optional[Tuple[UInt32, AstComptimeDecl]]:
    """Looks up `(ast_idx, AstComptimeDecl)` for a `mojo_source` alias decl if present.
    """
    if case .some(aref) = decl_ast_ref.find(d):
        var afid = aref[0]
        var asid = aref[1]
        if files.has_file(afid):
            var a_ast = files.entries[Int(afid.raw)].ast_idx
            if a_ast != 0xFFFF_FFFF:
                if case .comptime_decl(cd_idx) = (
                    files.asts[Int(a_ast)].get_stmt(asid).kind
                ):
                    return (
                        a_ast,
                        files.asts[Int(a_ast)].get_comptime_decl(cd_idx),
                    )
    return None


def _classify_alias_sig_for_pe(
    arenas: MojocArenas, sig_tid: TypeId
) -> Tuple[Bool, Bool, Optional[TypeId]]:
    """Classifies an alias signature type as `(is_type_alias, is_parametric, direct_meta_inner)`.
    """
    var is_type_alias = False
    var is_parametric = False
    var meta_inner: Optional[TypeId] = None
    if sig_tid.is_valid() and Int(sig_tid.raw) < Int(arenas.types.count()):
        var ct = arenas.types.resolve_canonical(sig_tid)
        if ct.is_valid() and Int(ct.raw) < Int(arenas.types.count()):
            match arenas.types.get(ct).kind:
                case .meta_type(inner_mt):
                    is_type_alias = True
                    meta_inner = inner_mt
                case .trait_type(_) | .trait_intersection(_) | .some_trait(_):
                    is_type_alias = True
                case .generator_type(_, bmt, _):
                    is_parametric = True
                    var bmct = arenas.types.resolve_canonical(bmt)
                    if bmct.is_valid() and Int(bmct.raw) < Int(
                        arenas.types.count()
                    ):
                        if case .meta_type(_) = arenas.types.get(bmct).kind:
                            is_type_alias = True
                case _:
                    pass
    return (is_type_alias, is_parametric, meta_inner)


def _make_fn_apply_pe(
    mut arenas: MojocArenas,
    td: DeclId,
    sig_tid: TypeId,
    args: List[ParamExprId],
) -> ParamExprId:
    """Interns `ParamExprNode.apply(param_decl_ref(td, sig_tid), args, ret_tid)`.
    """
    var ret_tid = _extract_call_return_type_fn(arenas, sig_tid)
    var fn_pe = arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(
            td,
            sig_tid if sig_tid.is_valid() else arenas.types.type_type(),
        )
    )
    return arenas.param_exprs.intern(
        ParamExprNode.apply(
            fn_pe,
            arenas.param_exprs.push_args(ImmSpan(args)),
            ret_tid,
        )
    )


def _classify_type_alias_comptime_value(
    cv: PValue, full_scalar_reject: Bool
) -> Tuple[Int8, Optional[TypeId]]:
    """Classifies a materialized `comptime_value` for `_is_type_alias_decl`.
    Returns `(1, tv)` for type alias, `(-1, None)` for definite non-type, `(0, None)` for unknown.
    """
    match cv:
        case .type_val(tv) | .singleton_val(tv):
            return (Int8(1), tv)
        case .origin_val(_) | .struct_val(_, _):
            return (Int8(-1), None)
        case (
            .int_val(_, _)
            | .bool_val(_)
            | .string_val(_)
            | .float_val(_, _)
            | .dtype_val(_)
        ):
            if full_scalar_reject:
                return (Int8(-1), None)
            return (Int8(0), None)
        case _:
            return (Int8(0), None)


def _finalize_type_decl_sig_core(
    mut arenas: MojocArenas,
    decl: DeclId,
    sig_tid: TypeId,
    pdecls_span: SliceSpan,
    where_span: SliceSpan,
    conf_span: SliceSpan,
    members_scope: ScopeId,
    conv: TypeConvention,
    lin_msg_sym: UInt32,
    allow_legacy: Bool,
):
    """Binds `Self` in `members_scope` and records the finalized type `DeclSignature`.
    """
    arenas.scopes.bind(members_scope, StringInterner.SYM_SELF_TYPE, decl)
    _ = arenas.decls.set_signature(
        decl,
        DeclSignature(
            decl,
            sig_tid,
            pdecls_span,
            where_span,
            conf_span,
            members_scope,
            True,
            conv,
            lin_msg_sym,
            allow_legacy,
        ),
    )


def _type_res_to_param_expr(
    mut arenas: MojocArenas, tres: Tuple[Optional[TypeId], Optional[DiagId]]
) -> Tuple[ParamExprId, Optional[DiagId]]:
    """Converts a `_resolve_expr_for_cycles_and_type` result into a `ParamExprId` result.
    """
    if tres[1]:
        return (
            arenas.param_exprs.make_error_pval(tres[1].value()),
            tres[1],
        )
    if tres[0]:
        return (
            arenas.param_exprs.make_type(tres[0].value()),
            None,
        )
    return (ParamExprId.INVALID, None)


def _try_lower_nonstruct_subscript_type(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    variadic_param_decls: Dict[DeclId, Bool],
    param_scope_stack: List[ParameterScopeEntry],
    base_tkind: TypeKind,
    arg_pids: List[ParamExprId],
) -> Optional[TypeId]:
    """Lowers `type_projection[...]` and variadic type-pack / std `TypeList`
    indexing `Args[i]` (`ParamExprNode.param_list_get`) in type position."""
    match base_tkind:
        case .type_projection(proj_base, proj_md, _):
            var p_arg = arg_pids[0] if len(
                arg_pids
            ) == 1 else arenas.param_exprs.intern(
                ParamExprNode.value(
                    PValue.param_list_val(
                        arenas.types.type_type(),
                        arenas.param_exprs.push_args(ImmSpan(arg_pids)),
                    )
                )
            )
            return arenas.types.intern(
                TypeKind.type_projection(proj_base, proj_md, p_arg)
            )
        case .param_index_type(d, idx):
            if len(arg_pids) == 1:
                var is_vpack = False
                var depth_i = Int(d)
                var stk_i = len(param_scope_stack) - 1 - depth_i
                var ptid = arenas.types.type_type()
                if stk_i >= 0 and stk_i < len(param_scope_stack):
                    if Int(idx) < len(param_scope_stack[stk_i].param_decls):
                        var pd = param_scope_stack[stk_i].param_decls[Int(idx)]
                        if pd in variadic_param_decls:
                            is_vpack = True
                        if arenas.decls.has_signature(pd):
                            var st = arenas.types.resolve_canonical(
                                arenas.decls.get_signature(pd).type_id
                            )
                            if st.is_valid() and Int(st.raw) < Int(
                                arenas.types.count()
                            ):
                                if case .meta_type(st_in) = arenas.types.get(
                                    st
                                ).kind:
                                    st = arenas.types.resolve_canonical(st_in)
                            if st.is_valid() and Int(st.raw) < Int(
                                arenas.types.count()
                            ):
                                match arenas.types.get(st).kind:
                                    case .param_list_type(_):
                                        is_vpack = True
                                        ptid = st
                                    case (
                                        .trait_type(_)
                                        | .trait_intersection(_)
                                        | .some_trait(_)
                                        | .param_decl_type(_)
                                    ):
                                        if is_vpack:
                                            ptid = arenas.types.intern(
                                                TypeKind.param_list_type(st)
                                            )
                                    case .struct_type(tl_sd_raw, _):
                                        var tl_sd = unwrap_import_decl_cached(
                                            arenas.decls,
                                            import_resolved_target,
                                            tl_sd_raw,
                                        )
                                        if arenas.std_symbols.is_kind(
                                            tl_sd, StdSymbolKind.type_list
                                        ):
                                            is_vpack = True
                                            ptid = st
                                    case _:
                                        pass
                if is_vpack:
                    var list_pe = arenas.param_exprs.intern(
                        ParamExprNode.param_index_ref(d, idx, ptid)
                    )
                    var get_rt = arenas.types.type_type()
                    if ptid.is_valid() and Int(ptid.raw) < Int(
                        arenas.types.count()
                    ):
                        if case .param_list_type(el_rt_i) = arenas.types.get(
                            ptid
                        ).kind:
                            var is_any_el = False
                            if el_rt_i.is_valid() and Int(el_rt_i.raw) < Int(
                                arenas.types.count()
                            ):
                                if case .trait_type(el_tr_i) = arenas.types.get(
                                    el_rt_i
                                ).kind:
                                    var el_td_i = unwrap_import_decl_cached(
                                        arenas.decls,
                                        import_resolved_target,
                                        arenas.traits.get(el_tr_i).decl,
                                    )
                                    if (
                                        arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                                            el_td_i,
                                            arenas.decls,
                                            arenas.interner,
                                        )
                                        == StdSymbolKind.any_type
                                    ):
                                        is_any_el = True
                            if el_rt_i.is_valid() and not is_any_el:
                                get_rt = el_rt_i
                    var get_pe = arenas.param_exprs.intern(
                        ParamExprNode.param_list_get(
                            list_pe, arg_pids[0], get_rt
                        )
                    )
                    return arenas.types.intern(
                        TypeKind.type_projection(
                            TypeId.INVALID, DeclId.INVALID, get_pe
                        )
                    )
        case .param_decl_type(pd):
            if len(arg_pids) == 1 and arenas.decls.is_valid_id(pd):
                var is_vpack = pd in variadic_param_decls
                var ptid = arenas.types.type_type()
                if arenas.decls.has_signature(pd):
                    var st = arenas.types.resolve_canonical(
                        arenas.decls.get_signature(pd).type_id
                    )
                    if st.is_valid() and Int(st.raw) < Int(
                        arenas.types.count()
                    ):
                        if case .meta_type(st_in) = arenas.types.get(st).kind:
                            st = arenas.types.resolve_canonical(st_in)
                    if st.is_valid() and Int(st.raw) < Int(
                        arenas.types.count()
                    ):
                        match arenas.types.get(st).kind:
                            case .param_list_type(_):
                                is_vpack = True
                                ptid = st
                            case (
                                .trait_type(_)
                                | .trait_intersection(_)
                                | .some_trait(_)
                                | .param_decl_type(_)
                            ):
                                if is_vpack:
                                    ptid = arenas.types.intern(
                                        TypeKind.param_list_type(st)
                                    )
                            case .struct_type(tl_sd_raw, _):
                                var tl_sd = unwrap_import_decl_cached(
                                    arenas.decls,
                                    import_resolved_target,
                                    tl_sd_raw,
                                )
                                if arenas.std_symbols.is_kind(
                                    tl_sd, StdSymbolKind.type_list
                                ):
                                    is_vpack = True
                                    ptid = st
                            case _:
                                pass
                if is_vpack:
                    var list_pe = arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(pd, ptid)
                    )
                    var get_rt = arenas.types.type_type()
                    if ptid.is_valid() and Int(ptid.raw) < Int(
                        arenas.types.count()
                    ):
                        if case .param_list_type(el_rt_p) = arenas.types.get(
                            ptid
                        ).kind:
                            var is_any_el = False
                            if el_rt_p.is_valid() and Int(el_rt_p.raw) < Int(
                                arenas.types.count()
                            ):
                                if case .trait_type(el_tr_p) = arenas.types.get(
                                    el_rt_p
                                ).kind:
                                    var el_td_p = unwrap_import_decl_cached(
                                        arenas.decls,
                                        import_resolved_target,
                                        arenas.traits.get(el_tr_p).decl,
                                    )
                                    if (
                                        arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                                            el_td_p,
                                            arenas.decls,
                                            arenas.interner,
                                        )
                                        == StdSymbolKind.any_type
                                    ):
                                        is_any_el = True
                            if el_rt_p.is_valid() and not is_any_el:
                                get_rt = el_rt_p
                    var get_pe = arenas.param_exprs.intern(
                        ParamExprNode.param_list_get(
                            list_pe, arg_pids[0], get_rt
                        )
                    )
                    return arenas.types.intern(
                        TypeKind.type_projection(
                            TypeId.INVALID, DeclId.INVALID, get_pe
                        )
                    )
        case _:
            pass
    return None


def _extract_param_bound_trait_decls(
    arenas: MojocArenas,
    import_resolved_target: Dict[DeclId, DeclId],
    param_scope_stack: List[ParameterScopeEntry],
    base_tkind: TypeKind,
) -> List[DeclId]:
    """Extracts the trait `DeclId`(s) bounding a type parameter
    (`param_index_type` or `param_decl_type`), including trait ancestors,
    so `T.AssocType[...]` / `Self.Engine.StorageType[...]` lowers to a
    `TypeKind.type_projection` in Phase 2."""
    var out = List[DeclId]()
    var tr_work = List[TraitRefId]()
    var pd = DeclId.INVALID
    match base_tkind:
        case .param_decl_type(p_decl):
            pd = p_decl
        case .param_index_type(d, idx):
            var stk_i = len(param_scope_stack) - 1 - Int(d)
            if stk_i >= 0 and stk_i < len(param_scope_stack):
                if Int(idx) < len(param_scope_stack[stk_i].param_decls):
                    pd = param_scope_stack[stk_i].param_decls[Int(idx)]
        case .some_trait(st_in):
            var st_c = arenas.types.resolve_canonical(st_in)
            if st_c.is_valid() and Int(st_c.raw) < Int(arenas.types.count()):
                match arenas.types.get(st_c).kind:
                    case .trait_type(tr):
                        tr_work.append(tr)
                    case .trait_intersection(tr_sp):
                        var tv_st = arenas.types.trait_ref_slice_view(tr_sp)
                        for ti in range(len(tv_st)):
                            tr_work.append(tv_st[ti])
                    case _:
                        return out^
        case .trait_type(tr):
            tr_work.append(tr)
        case .trait_intersection(tr_sp):
            var tv_ti = arenas.types.trait_ref_slice_view(tr_sp)
            for ti in range(len(tv_ti)):
                tr_work.append(tv_ti[ti])
        case .type_projection(_, md_tp, _):
            pd = unwrap_import_decl_cached(
                arenas.decls, import_resolved_target, md_tp
            )
        case _:
            return out^
    if len(tr_work) == 0:
        if not arenas.decls.is_valid_id(pd) or not arenas.decls.has_signature(
            pd
        ):
            return out^
        var btid = arenas.types.resolve_canonical(
            arenas.decls.get_signature(pd).type_id
        )
        var b_hops = 0
        while (
            b_hops < 4
            and btid.is_valid()
            and Int(btid.raw) < Int(arenas.types.count())
        ):
            b_hops += 1
            if case .meta_type(mi) = arenas.types.get(btid).kind:
                btid = arenas.types.resolve_canonical(mi)
            elif case .generator_type(_, gb, _) = arenas.types.get(btid).kind:
                btid = arenas.types.resolve_canonical(gb)
            else:
                break
        if not btid.is_valid() or Int(btid.raw) >= Int(arenas.types.count()):
            return out^
        match arenas.types.get(btid).kind:
            case .trait_type(tr):
                tr_work.append(tr)
            case .trait_intersection(tr_sp):
                var tv = arenas.types.trait_ref_slice_view(tr_sp)
                for ti in range(len(tv)):
                    tr_work.append(tv[ti])
            case _:
                return out^
    var seen_tr = Set[TraitRefId]()
    var seen_d = Set[DeclId]()
    var wi = 0
    while wi < len(tr_work) and len(out) < 32:
        var tr_id = tr_work[wi]
        wi += 1
        if (
            not tr_id.is_valid()
            or Int(tr_id.raw) >= len(arenas.traits._nodes)
            or tr_id in seen_tr
        ):
            continue
        seen_tr.add(tr_id)
        var tnode = arenas.traits.get(tr_id).copy()
        var td = unwrap_import_decl_cached(
            arenas.decls, import_resolved_target, tnode.decl
        )
        if arenas.decls.is_valid_id(td) and td not in seen_d:
            seen_d.add(td)
            out.append(td)
        var parents = arenas.traits.snapshot_immediate_parents(tr_id)
        for pi in range(len(parents)):
            tr_work.append(parents[pi])
    return out^


def _lookup_trait_hierarchy_member_alias(
    arenas: MojocArenas,
    import_resolved_target: Dict[DeclId, DeclId],
    trait_decls: List[DeclId],
    msym: UInt32,
) -> DeclId:
    """Looks up an associated `alias_decl` named `msym` across `trait_decls`
    and their declared parent trait conformances."""
    var work = trait_decls.copy()
    var seen = Set[DeclId]()
    var wi = 0
    while wi < len(work) and wi < 64:
        var td = unwrap_import_decl_cached(
            arenas.decls, import_resolved_target, work[wi]
        )
        wi += 1
        if not arenas.decls.is_valid_id(td) or td in seen:
            continue
        seen.add(td)
        if not arenas.decls.has_signature(td):
            continue
        var tsig = arenas.decls.get_signature(td).copy()
        if tsig.members_scope.is_valid():
            var hits = arenas.scopes.lookup_local(tsig.members_scope, msym)
            var hi = 0
            while hi < len(hits):
                var md = unwrap_import_decl_cached(
                    arenas.decls, import_resolved_target, hits[hi]
                )
                if (
                    arenas.decls.is_valid_id(md)
                    and arenas.decls.get_entry(md).kind == DeclKind.alias_decl
                ):
                    return md
                hi += 1
        var confs = arenas.decls.conformance_specs_view(tsig.conformances)
        for ci in range(len(confs)):
            var ctr = confs[ci].trait_ref
            if ctr.is_valid() and Int(ctr.raw) < len(arenas.traits._nodes):
                work.append(arenas.traits.get(ctr).decl)
    return DeclId.INVALID


def _is_trait_bound_type_id(arenas: MojocArenas, tid: TypeId) -> Bool:
    if not tid.is_valid():
        return False
    var ct = arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return False
    if case .meta_type(mi) = arenas.types.get(ct).kind:
        ct = arenas.types.resolve_canonical(mi)
        if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
            return False
    match arenas.types.get(ct).kind:
        case .trait_type(_) | .trait_intersection(_) | .some_trait(
            _
        ) | .type_type():
            return True
        case _:
            return False


def _trait_member_alias_has_own_params(
    arenas: MojocArenas,
    files: SourceFileTable,
    decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    md: DeclId,
) -> Bool:
    """Returns `True` when a trait's associated `alias_decl` declares its own
    type/value parameters (e.g. `TensorEngine.StorageType[mut, //, dtype, origin, address_space]`),
    distinguishing parametric associated types from non-parametric associated types
    like `FnTrait.I` / `FnTrait.O`."""
    if not arenas.decls.is_valid_id(md):
        return False
    if not arenas.decls.get_param_specs(md).is_empty():
        return True
    if (
        arenas.decls.has_signature(md)
        and not arenas.decls.get_signature(md).param_decls.is_empty()
    ):
        return True
    if case .some(aref) = decl_ast_ref.find(md):
        var fid = aref[0]
        var sid = aref[1]
        if files.has_file(fid):
            var aidx = files.entries[Int(fid.raw)].ast_idx
            if aidx != 0xFFFF_FFFF and Int(aidx) < len(files.asts):
                var sk = files.asts[Int(aidx)].get_stmt(sid).kind
                if case .comptime_decl(cdi) = sk:
                    return (
                        not files.asts[Int(aidx)]
                        .get_comptime_decl(cdi)
                        .params.is_empty()
                    )
    return False


def _lower_inferred_attr_default_pe(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    files: SourceFileTable,
    import_resolved_target: Dict[DeclId, DeclId],
    ast_idx: UInt32,
    def_expr: ExprId,
    ptid: TypeId,
) -> ParamExprId:
    """Lowers contextual `.MEMBER` defaults (e.g. `address_space: AddressSpace = .GENERIC`)
    during Phase 2 signature lowering."""
    if (
        not def_expr.is_valid()
        or not ptid.is_valid()
        or Int(ast_idx) >= len(files.asts)
    ):
        return ParamExprId.INVALID
    var du = files.asts[Int(ast_idx)].unwrap_parens(def_expr)
    if not du.is_valid():
        return ParamExprId.INVALID
    var msym: UInt32
    var duk = files.asts[Int(ast_idx)].get_expr(du).kind
    if case .inferred_attr_ref(ms, _) = duk:
        msym = ms
    else:
        return ParamExprId.INVALID
    var pt_c = arenas.types.resolve_canonical(ptid)
    if not pt_c.is_valid() or Int(pt_c.raw) >= Int(arenas.types.count()):
        return ParamExprId.INVALID
    if case .dtype_type() = arenas.types.get(pt_c).kind:
        if case .some(dt_code) = parse_kgen_dtype_constant_code(
            arenas.interner.resolve_ref(msym)
        ):
            return arenas.param_exprs.intern(
                ParamExprNode.value(PValue.dtype_val(dt_code))
            )
    if case .struct_type(psd_r, _) = arenas.types.get(pt_c).kind:
        var psd = unwrap_import_decl_cached(
            arenas.decls, import_resolved_target, psd_r
        )
        if arenas.decls.is_valid_id(psd) and arenas.decls.has_signature(psd):
            var pmsc = arenas.decls.get_signature(psd).members_scope
            if pmsc.is_valid():
                var mhits = arenas.scopes.lookup_local(pmsc, msym)
                if len(mhits) > 0:
                    var md = unwrap_import_decl_cached(
                        arenas.decls, import_resolved_target, mhits[0]
                    )
                    if arenas.decls.is_valid_id(md):
                        var mk = arenas.decls.get_entry(md).kind
                        if mk == DeclKind.alias_decl:
                            if arenas.std_symbols.is_kind(
                                psd, StdSymbolKind.dtype
                            ):
                                if case .some(dt_code) = (
                                    parse_kgen_dtype_constant_code(
                                        arenas.interner.resolve_ref(msym)
                                    )
                                ):
                                    return arenas.param_exprs.intern(
                                        ParamExprNode.value(
                                            PValue.dtype_val(dt_code)
                                        )
                                    )
                            if arenas.decls.has_body(md):
                                if case .some(cv) = arenas.decls.get_body(
                                    md
                                ).comptime_value:
                                    return arenas.param_exprs.intern(
                                        ParamExprNode.value(cv)
                                    )
                            return arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(md, pt_c)
                            )
                        elif mk == DeclKind.enum_case_decl:
                            return arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.enum_val(pt_c, 0, SliceSpan.EMPTY)
                                )
                            )
    return ParamExprId.INVALID


def _try_lower_std_param_list_length_pe(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    bd: DeclId,
    pspan_c: SliceSpan,
    msym: UInt32,
) -> ParamExprId:
    """Lowers `ParameterList[vals.values].length` and `TypeList[Args.values].length`
    (gated by `is_std_package_decl_fn`) to `ParamExprNode.param_list_size(values_pe)`.
    """
    if pspan_c.is_empty():
        return ParamExprId.INVALID
    if msym != StringInterner.SYM_LENGTH and msym != StringInterner.SYM_SIZE:
        return ParamExprId.INVALID
    var bk = arenas.std_symbols.kind_of_decl(bd)
    if bk != StdSymbolKind.parameter_list and bk != StdSymbolKind.type_list:
        return ParamExprId.INVALID
    var pv = arenas.types.param_slice_view(pspan_c)
    var val_pe = ParamExprId.INVALID
    for pi in range(len(pv) - 1, -1, -1):
        var p_i = pv[pi]
        if not p_i.is_valid() or Int(p_i.raw) >= len(arenas.param_exprs.nodes):
            continue
        if case .value(.ellipsis_val()) = arenas.param_exprs.nodes[
            Int(p_i.raw)
        ]:
            continue
        val_pe = p_i
        break
    if not val_pe.is_valid():
        return ParamExprId.INVALID
    return arenas.param_exprs.intern(ParamExprNode.param_list_size(val_pe))


def _record_variadic_param_decl(
    mut variadic_param_decls: Dict[DeclId, Bool],
    pd: DeclId,
    mapped_pk: PassingKind,
):
    if (
        mapped_pk == PassingKind.variadic_types
        or mapped_pk == PassingKind.variadic_vals
    ):
        variadic_param_decls[pd] = mapped_pk == PassingKind.variadic_types


def _lower_ast_if_else_select_pe(
    mut arenas: MojocArenas,
    cr: ParamExprId,
    tr: ParamExprId,
    fr: ParamExprId,
    int_tid: TypeId,
) -> ParamExprId:
    var sel_tid = int_tid
    if Int(tr.raw) < len(arenas.param_exprs.nodes):
        match arenas.param_exprs.nodes[Int(tr.raw)]:
            case (
                .value(.type_val(_))
                | .value(.singleton_val(_))
                | .downcast(_, _)
                | .upcast(_, _)
            ):
                sel_tid = arenas.types.type_type()
            case .param_decl_ref(_, pt_t) | .param_index_ref(
                _, _, pt_t
            ) | .param_op(_, _, pt_t):
                if pt_t.is_valid():
                    sel_tid = pt_t
            case _:
                pass
    var sargs: List[ParamExprId] = [cr, tr, fr]
    var span = arenas.param_exprs.push_args(ImmSpan(sargs))
    return arenas.param_exprs.fold_param_op(ParamOpCode.select, span, sel_tid)


def _snapshot_ast_call_args_fn(
    ast: FileAstArena, args_span: SliceSpan
) -> List[AstCallArg]:
    var av = ast.view_call_args(args_span)
    var out = List[AstCallArg](capacity=len(av))
    for i in range(len(av)):
        out.append(av[i])
    return out^


def _snapshot_chained_cmp_ast_fn(
    ast: FileAstArena,
    ops_span: SliceSpan,
    cmp_ops_span: SliceSpan,
) -> Tuple[List[ExprId], List[AstBinaryOp]]:
    var op_v = ast.view_expr_ids(ops_span)
    var cop_v = ast.view_cmp_ops(cmp_ops_span)
    var ops_snap = List[ExprId](capacity=len(op_v))
    for oi in range(len(op_v)):
        ops_snap.append(op_v[oi])
    var cops_snap = List[AstBinaryOp](capacity=len(cop_v))
    for ci in range(len(cop_v)):
        cops_snap.append(cop_v[ci].op)
    return (ops_snap^, cops_snap^)


def _annotation_val_pe_type_id(
    mut arenas: MojocArenas, val_pe: ParamExprId
) -> TypeId:
    var ty_id = arenas.types.type_type()
    if case .value(pv) = arenas.param_exprs.nodes[Int(val_pe.raw)]:
        match pv:
            case .int_val(_, it):
                if it.is_valid():
                    ty_id = it
            case .bool_val(_):
                ty_id = arenas.types.intern(TypeKind.mlir_int_type(1, False))
            case .string_val(_):
                ty_id = arenas.types.string_type()
            case .type_val(tt):
                ty_id = tt
            case _:
                pass
    return ty_id


def _reorder_fn_decl_subscript_pes(
    arenas: MojocArenas,
    fd: DeclId,
    args_snap: List[AstCallArg],
    raw_pes: List[ParamExprId],
) -> List[ParamExprId]:
    """Reorders keyword-specified subscript args on a `fn_decl` into parameter
    declaration order so `S.pair_k[B=2, A=1]` canonicalizes identically to
    `S.pair_k[1, 2]`."""
    var any_kw = False
    for i in range(len(args_snap)):
        if args_snap[i].keyword_sym != 0:
            any_kw = True
            break
    if (
        not any_kw
        or len(args_snap) != len(raw_pes)
        or not arenas.decls.has_signature(fd)
    ):
        return raw_pes.copy()
    var pdecls_v = arenas.decls.decl_ids_view(
        arenas.decls.get_signature(fd).param_decls
    )
    var np = len(pdecls_v)
    if np == 0 or len(raw_pes) > np:
        return raw_pes.copy()
    var ordered = List[ParamExprId](capacity=np)
    var filled = List[Bool](capacity=np)
    for _ in range(np):
        ordered.append(ParamExprId.INVALID)
        filled.append(False)
    var next_pos = 0
    for i in range(len(args_snap)):
        var kw = args_snap[i].keyword_sym
        if kw == 0:
            while next_pos < np and filled[next_pos]:
                next_pos += 1
            if next_pos >= np:
                return raw_pes.copy()
            ordered[next_pos] = raw_pes[i]
            filled[next_pos] = True
            next_pos += 1
        else:
            var matched = -1
            for pi in range(np):
                if arenas.decls.get_entry(pdecls_v[pi]).name_sym == kw:
                    matched = pi
                    break
            if matched < 0 or filled[matched]:
                return raw_pes.copy()
            ordered[matched] = raw_pes[i]
            filled[matched] = True
    var out = List[ParamExprId](capacity=len(raw_pes))
    for pi in range(np):
        if filled[pi]:
            out.append(ordered[pi])
    if len(out) != len(raw_pes):
        return raw_pes.copy()
    return out^


def _module_id_of_decl_for_pe(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_module: Dict[DeclId, ModuleId],
    d: DeclId,
) -> ModuleId:
    """Returns the target `ModuleId` of a module/package/import declaration,
    or `ModuleId.INVALID` if `d` does not denote a module/package."""
    if not arenas.decls.is_valid_id(d):
        return ModuleId.INVALID
    if case .some(im) = import_resolved_module.find(d):
        if im.is_valid():
            return im
    if case .some(dm_m) = pg.decl_to_module.find(d):
        if dm_m.is_valid():
            return dm_m
    if arenas.decls.has_signature(d):
        var st = arenas.types.resolve_canonical(
            arenas.decls.get_signature(d).type_id
        )
        if st.is_valid() and Int(st.raw) < Int(arenas.types.count()):
            if case .module_type(mt_m) = arenas.types.get(st).kind:
                if mt_m.is_valid():
                    return mt_m
    return ModuleId.INVALID


def _lookup_submod_for_pe(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    imported_submodules: Dict[ImportedSubmodKey, ModuleId],
    caller_scope: ScopeId,
    parent_mod: ModuleId,
    msym: UInt32,
) -> ModuleId:
    """Finds an explicitly imported submodule `parent_mod.msym` visible from
    `caller_scope` (walking lexical parent scopes)."""
    if not parent_mod.is_valid() or not pg.has_module(parent_mod):
        return ModuleId.INVALID
    var eff_parent = parent_mod
    var ph = pg.get_handle(parent_mod)
    if ph.alias_of.is_valid() and pg.has_module(ph.alias_of):
        eff_parent = ph.alias_of
    var cur_sc = caller_scope
    var steps = 0
    var max_steps = Int(arenas.scopes.count()) + 1
    while cur_sc.is_valid() and steps < max_steps:
        if case .some(fm) = imported_submodules.find(
            ImportedSubmodKey(cur_sc, parent_mod, msym)
        ):
            return fm
        if eff_parent != parent_mod:
            if case .some(fm2) = imported_submodules.find(
                ImportedSubmodKey(cur_sc, eff_parent, msym)
            ):
                return fm2
        cur_sc = arenas.scopes.parent_of(cur_sc)
        steps += 1
    return ModuleId.INVALID


def _make_fn_gen_pe(
    mut arenas: MojocArenas, fd: DeclId, bound_span: SliceSpan = SliceSpan.EMPTY
) -> ParamExprId:
    return arenas.param_exprs.intern(
        ParamExprNode.value(PValue.generator_val(fd, bound_span))
    )


def _make_outer_fn_gen_pe(
    mut arenas: MojocArenas, fd: DeclId, outer_tid: TypeId
) -> ParamExprId:
    var outer_pes: List[ParamExprId] = [
        arenas.param_exprs.make_enclosing_struct_ctx(outer_tid)
    ]
    return _make_fn_gen_pe(
        arenas, fd, arenas.param_exprs.push_args(ImmSpan(outer_pes))
    )


def _make_struct_member_fn_gen_pe(
    mut arenas: MojocArenas,
    fd: DeclId,
    bd: DeclId,
    pspan: SliceSpan,
) -> ParamExprId:
    if pspan.is_empty():
        return _make_fn_gen_pe(arenas, fd)
    return _make_outer_fn_gen_pe(
        arenas, fd, arenas.types.intern(TypeKind.struct_type(bd, pspan))
    )


def _extract_fn_decl_and_bound_from_gen_pe(
    arenas: MojocArenas, pe: ParamExprId
) -> Tuple[DeclId, SliceSpan]:
    if pe.is_valid() and Int(pe.raw) < len(arenas.param_exprs.nodes):
        if case .value(.generator_val(fd_c, b_sp)) = arenas.param_exprs.nodes[
            Int(pe.raw)
        ]:
            if (
                arenas.decls.is_valid_id(fd_c)
                and arenas.decls.get_entry(fd_c).kind == DeclKind.fn_decl
            ):
                return (fd_c, b_sp)
    return (DeclId.INVALID, SliceSpan.EMPTY)


def _is_bool_alias_decl_pe(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    files: SourceFileTable,
    decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    import_resolved_target: Dict[DeclId, DeclId],
    prelude_scope: ScopeId,
    d: DeclId,
) -> Bool:
    """Returns True when `d` is a parametric `: Bool` `alias_decl` whose
    subscript invocation should lower to `ParamExprNode.apply` in `where`
    clauses (e.g. `IsTriviallyCopyable[T]`, `IsTriviallyMovable[T]`)."""
    if not arenas.decls.is_valid_id(d):
        return False
    if arenas.decls.get_entry(d).kind != DeclKind.alias_decl:
        return False
    if arenas.decls.has_signature(d):
        var stid = arenas.decls.get_signature(d).type_id
        var cur = arenas.types.resolve_canonical(stid)
        if cur.is_valid() and Int(cur.raw) < Int(arenas.types.count()):
            if case .generator_type(_, bt, _) = arenas.types.get(cur).kind:
                cur = arenas.types.resolve_canonical(bt)
        if cur.is_valid() and Int(cur.raw) < Int(arenas.types.count()):
            match arenas.types.get(cur).kind:
                case .mlir_int_type(1, _):
                    return True
                case .struct_type(sd, _):
                    var sd_u = unwrap_import_decl_cached(
                        arenas.decls, import_resolved_target, sd
                    )
                    return arenas.std_symbols.is_kind(
                        sd_u, StdSymbolKind.bool_type
                    )
                case .type_type():
                    pass
                case _:
                    return False
    if case .some(aref) = decl_ast_ref.find(d):
        var fid = aref[0]
        var sid = aref[1]
        if files.has_file(fid):
            var aidx = files.entries[Int(fid.raw)].ast_idx
            if aidx != 0xFFFF_FFFF and Int(aidx) < len(files.asts):
                var sk_b = files.asts[Int(aidx)].get_stmt(sid).kind
                if case .comptime_decl(cdi) = sk_b:
                    var cd = files.asts[Int(aidx)].get_comptime_decl(cdi)
                    if not cd.params.is_empty() and cd.type_ann.is_valid():
                        var tu = files.asts[Int(aidx)].unwrap_parens(
                            cd.type_ann
                        )
                        if tu.is_valid():
                            var tuk = files.asts[Int(aidx)].get_expr(tu).kind
                            if case .decl_ref(tsym, _) = tuk:
                                var d_scope = arenas.decls.get_entry(d).scope
                                var thits = arenas.scopes.lookup_lexical(
                                    d_scope, tsym
                                )
                                if len(thits) == 0 and prelude_scope.is_valid():
                                    thits = arenas.scopes.lookup_local(
                                        prelude_scope, tsym
                                    )
                                if len(thits) > 0:
                                    var target = unwrap_import_decl_cached(
                                        arenas.decls,
                                        import_resolved_target,
                                        thits[0],
                                    )
                                    if arenas.std_symbols.is_kind(
                                        target, StdSymbolKind.bool_type
                                    ):
                                        return True
    return False


def _reorder_and_make_fn_gen_pe(
    mut arenas: MojocArenas,
    sub_fd: DeclId,
    prior_span: SliceSpan,
    args_snap: List[AstCallArg],
    fpes: List[ParamExprId],
) -> ParamExprId:
    var ord_pes = _reorder_fn_decl_subscript_pes(
        arenas, sub_fd, args_snap, fpes
    )
    if (
        arenas.decls.is_valid_id(sub_fd)
        and arenas.decls.get_entry(sub_fd).kind == DeclKind.alias_decl
    ):
        var gen_pe = arenas.param_exprs.intern(
            ParamExprNode.value(PValue.generator_val(sub_fd, prior_span))
        )
        var bool_tid = arenas.types.intern(TypeKind.mlir_int_type(1, False))
        return arenas.param_exprs.intern(
            ParamExprNode.apply(
                gen_pe,
                arenas.param_exprs.push_args(ImmSpan(ord_pes)),
                bool_tid,
            )
        )
    if prior_span.is_empty():
        return _make_fn_gen_pe(
            arenas, sub_fd, arenas.param_exprs.push_args(ImmSpan(ord_pes))
        )
    var prior = arenas.param_exprs._snapshot_args(prior_span)
    var merged = List[ParamExprId](capacity=len(prior) + len(ord_pes))
    var oi = 0
    for pi in range(len(prior)):
        var is_hole = False
        if prior[pi].is_valid() and Int(prior[pi].raw) < len(
            arenas.param_exprs.nodes
        ):
            if case .value(.ellipsis_val()) = arenas.param_exprs.nodes[
                Int(prior[pi].raw)
            ]:
                is_hole = True
        if is_hole and oi < len(ord_pes):
            merged.append(ord_pes[oi])
            oi += 1
        else:
            merged.append(prior[pi])
    while oi < len(ord_pes):
        merged.append(ord_pes[oi])
        oi += 1
    return _make_fn_gen_pe(
        arenas, sub_fd, arenas.param_exprs.push_args(ImmSpan(merged))
    )


def _mojoc_alias_sig_blocks_type_val(
    arenas: MojocArenas, tsig_tid: TypeId
) -> Bool:
    if not tsig_tid.is_valid():
        return False
    var ct = arenas.types.resolve_canonical(tsig_tid)
    if ct.is_valid() and Int(ct.raw) < Int(arenas.types.count()):
        match arenas.types.get(ct).kind:
            case .generator_type(_, _, _) | .meta_type(_) | .struct_type(
                _, _
            ) | .never_type() | .fn_type(_, _, _, _):
                return True
            case _:
                pass
    return False


def _extract_mojoc_alias_body_type_val(
    arenas: MojocArenas, target_d: DeclId
) -> Optional[TypeId]:
    if not arenas.decls.has_body(target_d):
        return None
    if case .some(cv) = arenas.decls.get_body(target_d).comptime_value:
        match cv:
            case .type_val(cv_tid) | .singleton_val(cv_tid):
                if cv_tid.is_valid():
                    return cv_tid
            case .symbolic_param_expr(cv_pe):
                if cv_pe.is_valid() and Int(cv_pe.raw) < len(
                    arenas.param_exprs.nodes
                ):
                    if case .type_param(cv_tid, _) = arenas.param_exprs.nodes[
                        Int(cv_pe.raw)
                    ]:
                        if cv_tid.is_valid():
                            return cv_tid
            case _:
                pass
    return None


def _fold_ceildiv_min_max_pe(
    mut arenas: MojocArenas,
    cname: StringSpan[_],
    a0: ParamExprId,
    a1: ParamExprId,
    int_tid: TypeId,
) -> ParamExprId:
    var poc = ParamOpCode.ceildiv if cname == "ceildiv" else (
        ParamOpCode.min if cname == "min" else ParamOpCode.max
    )
    var op_args: List[ParamExprId] = [a0, a1]
    return arenas.param_exprs.fold_param_op(
        poc, arenas.param_exprs.push_args(ImmSpan(op_args)), int_tid
    )


def _fn_scope_owner_has_arg_sym(
    arenas: MojocArenas,
    files: SourceFileTable,
    decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    owner_decl: DeclId,
    sym: UInt32,
) -> Bool:
    if (
        not arenas.decls.is_valid_id(owner_decl)
        or arenas.decls.get_entry(owner_decl).kind != DeclKind.fn_decl
    ):
        return False
    if case .some(aref) = decl_ast_ref.find(owner_decl):
        var o_fid = aref[0]
        var o_sid = aref[1]
        if files.has_file(o_fid):
            var o_ast = files.entries[Int(o_fid.raw)].ast_idx
            if o_ast != 0xFFFF_FFFF:
                if case .def_decl(o_dd_idx) = (
                    files.asts[Int(o_ast)].get_stmt(o_sid).kind
                ):
                    var o_dd = files.asts[Int(o_ast)].get_def_decl(o_dd_idx)
                    var o_av = files.asts[Int(o_ast)].view_params(o_dd.sig.args)
                    for ai in range(len(o_av)):
                        if o_av[ai].name_sym == sym:
                            return True
    return False


def _lookup_struct_param_pe_by_decl(
    mut arenas: MojocArenas,
    param_decls: SliceSpan,
    pspan: SliceSpan,
    md: DeclId,
    struct_decl: DeclId = DeclId.INVALID,
) -> ParamExprId:
    var bp_v = arenas.decls.decl_ids_view(param_decls)
    var p_sl = arenas.types.param_slice_view(pspan)
    var hit_idx = -1
    for bpi in range(min(len(bp_v), len(p_sl))):
        if bp_v[bpi] == md:
            hit_idx = bpi
            break
    if hit_idx < 0 and arenas.decls.is_valid_id(md):
        var msym = arenas.decls.get_entry(md).name_sym
        if msym != 0:
            for bpi in range(min(len(bp_v), len(p_sl))):
                if (
                    arenas.decls.is_valid_id(bp_v[bpi])
                    and arenas.decls.get_entry(bp_v[bpi]).name_sym == msym
                ):
                    hit_idx = bpi
                    break
            if hit_idx < 0 and arenas.decls.is_valid_id(struct_decl):
                var sp_sp = arenas.decls.get_param_specs(struct_decl)
                if not sp_sp.is_empty():
                    var sp_v = arenas.types.fn_param_slice_view(sp_sp)
                    for bpi2 in range(min(len(sp_v), len(p_sl))):
                        if sp_v[bpi2].name_sym == msym:
                            hit_idx = bpi2
                            break
    if hit_idx < 0 or hit_idx >= len(p_sl):
        return ParamExprId.INVALID
    var is_var_slot = False
    var elem_tid = arenas.types.type_type()
    if arenas.decls.is_valid_id(struct_decl):
        var sp_sp_v = arenas.decls.get_param_specs(struct_decl)
        if not sp_sp_v.is_empty():
            var sp_vv = arenas.types.fn_param_slice_view(sp_sp_v)
            if hit_idx < len(sp_vv):
                var pk = sp_vv[hit_idx].passing
                if (
                    pk == PassingKind.variadic_types
                    or pk == PassingKind.variadic_vals
                ):
                    is_var_slot = True
                    var pt_c = arenas.types.resolve_canonical(
                        sp_vv[hit_idx].type_id
                    )
                    if pt_c.is_valid() and Int(pt_c.raw) < Int(
                        arenas.types.count()
                    ):
                        if case .param_list_type(et_v) = arenas.types.get(
                            pt_c
                        ).kind:
                            elem_tid = et_v
                        else:
                            elem_tid = pt_c
    if (
        not is_var_slot
        and arenas.decls.is_valid_id(md)
        and arenas.decls.has_signature(md)
    ):
        var md_t = arenas.types.resolve_canonical(
            arenas.decls.get_signature(md).type_id
        )
        if md_t.is_valid() and Int(md_t.raw) < Int(arenas.types.count()):
            if case .param_list_type(et_m) = arenas.types.get(md_t).kind:
                is_var_slot = True
                elem_tid = et_m
    if not is_var_slot:
        return p_sl[hit_idx]
    var hit_pe = p_sl[hit_idx]
    var n_tail = len(p_sl) - hit_idx
    if (
        n_tail == 1
        and hit_pe.is_valid()
        and Int(hit_pe.raw) < len(arenas.param_exprs.nodes)
    ):
        match arenas.param_exprs.nodes[Int(hit_pe.raw)]:
            case .value(.param_list_val(_, _)):
                return hit_pe
            case .unpacked(unp_in):
                return unp_in
            case .param_decl_ref(_, pt_p) | .param_index_ref(_, _, pt_p):
                var pt_pc = arenas.types.resolve_canonical(
                    pt_p
                ) if pt_p.is_valid() else TypeId.INVALID
                if pt_pc.is_valid() and Int(pt_pc.raw) < Int(
                    arenas.types.count()
                ):
                    if case .param_list_type(_) = arenas.types.get(pt_pc).kind:
                        return hit_pe
            case _:
                pass
    var var_elems = List[ParamExprId](capacity=n_tail)
    for vi in range(hit_idx, len(p_sl)):
        var_elems.append(p_sl[vi])
    return arenas.param_exprs.intern(
        ParamExprNode.value(
            PValue.param_list_val(
                elem_tid, arenas.param_exprs.push_args(ImmSpan(var_elems))
            )
        )
    )


def _extract_trait_ref_from_meta_type(
    arenas: MojocArenas, sig_tid: TypeId
) -> Optional[TraitRefId]:
    if not sig_tid.is_valid():
        return None
    var inner_t = sig_tid
    if case .meta_type(ut) = arenas.types.get(inner_t).kind:
        inner_t = ut
    if case .trait_type(tref) = arenas.types.get(inner_t).kind:
        return tref
    return None


def _make_member_alias_pe(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    md: DeclId,
    btid: TypeId,
    msym: UInt32,
    sig_tid: TypeId,
    is_type_alias: Bool,
    is_empty_pspan: Bool,
    base_param_decls: SliceSpan = SliceSpan.EMPTY,
) -> ParamExprId:
    var ptid_m = arenas.types.type_type() if is_type_alias else (
        sig_tid if sig_tid.is_valid() else arenas.types.type_type()
    )
    if is_empty_pspan:
        return arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(md, ptid_m)
        )
    if is_type_alias and sig_tid.is_valid() and btid.is_valid():
        var st_c = arenas.types.resolve_canonical(sig_tid)
        if st_c.is_valid() and Int(st_c.raw) < Int(arenas.types.count()):
            var inner_ta = st_c
            if case .generator_type(_, gb_ta, _) = arenas.types.get(
                inner_ta
            ).kind:
                inner_ta = arenas.types.resolve_canonical(gb_ta)
            if inner_ta.is_valid() and Int(inner_ta.raw) < Int(
                arenas.types.count()
            ):
                if case .meta_type(mi_ta) = arenas.types.get(inner_ta).kind:
                    inner_ta = arenas.types.resolve_canonical(mi_ta)
            if inner_ta.is_valid() and Int(inner_ta.raw) < Int(
                arenas.types.count()
            ):
                var is_direct_ta = False
                match arenas.types.get(inner_ta).kind:
                    case (
                        .simd_type(_, _)
                        | .pointer_type(_, _, _)
                        | .ref_type(_, _, _)
                        | .pop_array_type(_, _)
                        | .mlir_opaque_type(_)
                        | .param_index_type(_, _)
                        | .param_decl_type(_)
                    ):
                        is_direct_ta = True
                    case .struct_type(sd_ta, _):
                        var sd_ta_u = unwrap_import_decl_cached(
                            arenas.decls, import_resolved_target, sd_ta
                        )
                        if arenas.std_symbols.is_kind(
                            sd_ta_u, StdSymbolKind.simd
                        ):
                            is_direct_ta = True
                    case _:
                        pass
                if is_direct_ta:
                    var cbt_ta = arenas.types.resolve_canonical(btid)
                    if cbt_ta.is_valid() and Int(cbt_ta.raw) < Int(
                        arenas.types.count()
                    ):
                        if case .struct_type(_, pspan_ta) = arenas.types.get(
                            cbt_ta
                        ).kind:
                            var eff_ta = inner_ta
                            if not pspan_ta.is_empty():
                                var pdecls_v_ta = arenas.decls.decl_ids_view(
                                    base_param_decls
                                )
                                var pdecls_ta = List[DeclId](
                                    capacity=len(pdecls_v_ta)
                                )
                                for pdi_ta in range(len(pdecls_v_ta)):
                                    pdecls_ta.append(pdecls_v_ta[pdi_ta])
                                var slots_v_ta = arenas.types.param_slice_view(
                                    pspan_ta
                                )
                                var slots_ta = List[ParamExprId](
                                    capacity=len(slots_v_ta)
                                )
                                for si_ta in range(len(slots_v_ta)):
                                    slots_ta.append(slots_v_ta[si_ta])
                                if len(slots_ta) > 0:
                                    var hook_ta = _StructDefaultSubstHook(
                                        pdecls_ta, slots_ta
                                    )
                                    var sub_ta = run_ir_transform_type(
                                        inner_ta,
                                        arenas.types,
                                        arenas.param_exprs,
                                        arenas.origins,
                                        arenas.traits,
                                        arenas.constraints,
                                        hook_ta,
                                    )
                                    if sub_ta.is_valid():
                                        eff_ta = sub_ta
                            return arenas.param_exprs.make_type(eff_ta)
    if not is_type_alias and sig_tid.is_valid() and btid.is_valid():
        var cbt = arenas.types.resolve_canonical(btid)
        if cbt.is_valid() and Int(cbt.raw) < Int(arenas.types.count()):
            if case .struct_type(_, pspan) = arenas.types.get(cbt).kind:
                if not pspan.is_empty():
                    var pdecls_v = arenas.decls.decl_ids_view(base_param_decls)
                    var pdecls = List[DeclId](capacity=len(pdecls_v))
                    var pdi = 0
                    while pdi < len(pdecls_v):
                        pdecls.append(pdecls_v[pdi])
                        pdi += 1
                    var slots_v = arenas.types.param_slice_view(pspan)
                    var slots = List[ParamExprId](capacity=len(slots_v))
                    var si = 0
                    while si < len(slots_v):
                        slots.append(slots_v[si])
                        si += 1
                    if len(slots) > 0:
                        var hook = _StructDefaultSubstHook(pdecls, slots)
                        var sub_tid = run_ir_transform_type(
                            sig_tid,
                            arenas.types,
                            arenas.param_exprs,
                            arenas.origins,
                            arenas.traits,
                            arenas.constraints,
                            hook,
                        )
                        if sub_tid.is_valid():
                            ptid_m = sub_tid
    var base_tpe = arenas.param_exprs.make_type(btid)
    return arenas.param_exprs.intern(
        ParamExprNode.struct_extract_named(base_tpe, msym, ptid_m)
    )


def _extract_body_comptime_val_pe(
    mut arenas: MojocArenas, decl: DeclId
) -> ParamExprId:
    if arenas.decls.has_body(decl):
        if case .some(cv) = arenas.decls.get_body(decl).comptime_value:
            return arenas.param_exprs.intern(ParamExprNode.value(cv))
    return ParamExprId.INVALID


def _extract_fn_decl_from_gen_pe(
    arenas: MojocArenas, pe: ParamExprId
) -> DeclId:
    if pe.is_valid() and Int(pe.raw) < len(arenas.param_exprs.nodes):
        if case .value(.generator_val(fd_c, _)) = arenas.param_exprs.nodes[
            Int(pe.raw)
        ]:
            if (
                arenas.decls.is_valid_id(fd_c)
                and arenas.decls.get_entry(fd_c).kind == DeclKind.fn_decl
            ):
                return fd_c
    return DeclId.INVALID


def _try_origin_const_pe_from_id(
    mut arenas: MojocArenas, ao_id: OriginId
) -> ParamExprId:
    match arenas.origins.get(ao_id):
        case (
            .comptime_origin(_)
            | .any_origin(_)
            | .static_origin(_)
            | .untracked_origin(_)
        ):
            return arenas.param_exprs.intern(
                ParamExprNode.value(PValue.origin_val(ao_id))
            )
        case _:
            return ParamExprId.INVALID


def _missing_default_struct_trait_syms(
    mut arenas: MojocArenas,
    import_resolved_target: Dict[DeclId, DeclId],
    kind: DeclKind,
    cspecs: List[ConformanceSpec],
) -> List[UInt32]:
    """Returns default implicit conformance trait symbols (`AnyType`,
    `Deinitable`, and for enums `Equatable`) not already satisfied by `cspecs`
    or their canonical ancestors."""
    var has_any = False
    var has_deinit = False
    var has_eq = False
    for si in range(len(cspecs)):
        var sp = cspecs[si]
        if sp.trait_ref.is_valid() and Int(sp.trait_ref.raw) < Int(
            arenas.traits.count()
        ):
            var td_tr = unwrap_import_decl_cached(
                arenas.decls,
                import_resolved_target,
                arenas.traits.get(sp.trait_ref).decl,
            )
            var tbit = arenas.std_symbols.trait_bit_or_unmounted_mock(
                td_tr, arenas.decls, arenas.interner
            )
            if (tbit & StdSymbols.TRAIT_BIT_ANY_TYPE) != 0:
                has_any = True
            elif (tbit & StdSymbols.TRAIT_BIT_DEINITABLE) != 0:
                has_deinit = True
            elif (tbit & StdSymbols.TRAIT_BIT_EQUATABLE) != 0:
                has_eq = True
            if (
                not sp.is_negated
                and not sp.condition.is_valid()
                and (not has_any or not has_deinit or not has_eq)
            ):
                var ancs = arenas.traits.snapshot_canonical_ancestors(
                    sp.trait_ref
                )
                for ai in range(len(ancs)):
                    var atd = unwrap_import_decl_cached(
                        arenas.decls,
                        import_resolved_target,
                        arenas.traits.get(ancs[ai]).decl,
                    )
                    var abit = arenas.std_symbols.trait_bit_or_unmounted_mock(
                        atd, arenas.decls, arenas.interner
                    )
                    if (abit & StdSymbols.TRAIT_BIT_ANY_TYPE) != 0:
                        has_any = True
                    elif (abit & StdSymbols.TRAIT_BIT_DEINITABLE) != 0:
                        has_deinit = True
                    elif (abit & StdSymbols.TRAIT_BIT_EQUATABLE) != 0:
                        has_eq = True
    var def_syms = List[UInt32]()
    if not has_any:
        def_syms.append(
            arenas.interner.intern(
                StdSymbols.canonical_name(StdSymbolKind.any_type)
            )
        )
    if not has_deinit:
        def_syms.append(
            arenas.interner.intern(
                StdSymbols.canonical_name(StdSymbolKind.deinitable)
            )
        )
    if kind == DeclKind.enum_decl and not has_eq:
        def_syms.append(
            arenas.interner.intern(
                StdSymbols.canonical_name(StdSymbolKind.equatable)
            )
        )
    return def_syms^


def make_some_trait_type(mut arenas: MojocArenas, inner_tid: TypeId) -> TypeId:
    """Interns `Some[inner_tid]` with closure-trait wrapping for non-thin `fn_type`s
    (matching `.mojoc` `Some[def(...) -> ...]` canonical representation)."""
    var ic = arenas.types.resolve_canonical(inner_tid)
    if ic.is_valid() and Int(ic.raw) < Int(arenas.types.count()):
        if case .meta_type(mi) = arenas.types.get(ic).kind:
            ic = arenas.types.resolve_canonical(mi)
    if ic.is_valid() and Int(ic.raw) < Int(arenas.types.count()):
        if case .fn_type(_, _, _, f_midx) = arenas.types.get(ic).kind:
            var is_thin_fn = False
            if arenas.types.has_fn_metadata(f_midx):
                is_thin_fn = arenas.types.fn_metadata(f_midx).is_thin
            if not is_thin_fn:
                var p_list: List[ParamExprId] = [
                    arenas.param_exprs.make_type(ic)
                ]
                var pspan = arenas.types.intern_param_slice(ImmSpan(p_list))
                var empty_tr = List[TraitRefId]()
                var ctref = arenas.traits.intern_trait_ref(
                    DeclId.INVALID,
                    pspan,
                    ImmSpan(empty_tr),
                    ImmSpan(empty_tr),
                    is_closure_trait=True,
                )
                var ctr_tid = arenas.types.intern(TypeKind.trait_type(ctref))
                return arenas.types.intern(TypeKind.some_trait(ctr_tid))
    return arenas.types.intern(TypeKind.some_trait(ic))


def _extract_concrete_float_or_simd_tid_syntactic(
    arenas: MojocArenas, pe: ParamExprId
) -> TypeId:
    if not pe.is_valid() or Int(pe.raw) >= len(arenas.param_exprs.nodes):
        return TypeId.INVALID
    var tid: TypeId
    match arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.float_val(_, ft)):
            tid = ft
        case .value(.simd_val(_, st)):
            tid = st
        case .param_decl_ref(_, pt) | .param_index_ref(_, _, pt) | .param_op(
            _, _, pt
        ) | .apply(_, _, pt) | .struct_extract(
            _, _, pt
        ) | .struct_extract_named(
            _, _, pt
        ):
            tid = pt
        case _:
            return TypeId.INVALID
    if not tid.is_valid() or Int(tid.raw) >= Int(arenas.types.count()):
        return TypeId.INVALID
    var ct = arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return TypeId.INVALID
    match arenas.types.get(ct).kind:
        case .pop_float_literal_type() | .simd_type(_, _):
            return tid
        case .mlir_opaque_type(msym):
            return tid if StringInterner.is_float_mlir_sym(
                msym
            ) else TypeId.INVALID
        case _:
            if (
                tid in arenas.param_exprs._may_be_float_tids
                or ct in arenas.param_exprs._may_be_float_tids
            ):
                return tid
            return TypeId.INVALID


def _is_unsigned_dtype_code_syntactic(dt: UInt16) -> Bool:
    return dt == 4 or ((dt & 0x80) != 0 and (dt & 0x40) == 0 and (dt & 1) == 0)


def _is_unsigned_int_tid_syntactic(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
    depth: Int = 0,
) -> Bool:
    if depth > 6 or not tid.is_valid():
        return False
    if tid in arenas.param_exprs._unsigned_int_tids:
        return True
    var ct = arenas.types.resolve_canonical(tid)
    var hops = 0
    while (
        hops < 6 and ct.is_valid() and Int(ct.raw) < Int(arenas.types.count())
    ):
        hops += 1
        var tk = arenas.types.get(ct).kind
        if case .ref_type(inner, _, _) = tk:
            ct = arenas.types.resolve_canonical(inner)
        elif case .generator_type(_, inner, _) = tk:
            ct = arenas.types.resolve_canonical(inner)
        else:
            break
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return False
    match arenas.types.get(ct).kind:
        case .mlir_int_type(bw, is_signed):
            return bw > 1 and not is_signed
        case .simd_type(dt_e, _):
            if case .some(dt) = _unwrap_dtype_param_expr_fn(arenas, dt_e):
                return _is_unsigned_dtype_code_syntactic(dt)
            return False
        case .struct_type(sd_r, psp):
            var sd = unwrap_import_decl_cached(
                arenas.decls, import_resolved_target, sd_r
            )
            var uk = arenas.std_symbols.kind_of_decl(sd)
            if StdSymbols.is_unsigned_int_scalar_kind(uk):
                return True
            if (
                uk == StdSymbolKind.simd or uk == StdSymbolKind.scalar
            ) and not psp.is_empty():
                var pv = arenas.types.param_slice_view(psp)
                if case .some(dt) = _unwrap_dtype_param_expr_fn(arenas, pv[0]):
                    return _is_unsigned_dtype_code_syntactic(dt)
            return False
        case .param_decl_type(pd):
            var pdu = unwrap_import_decl_cached(
                arenas.decls, import_resolved_target, pd
            )
            if arenas.decls.is_valid_id(pdu) and arenas.decls.has_signature(
                pdu
            ):
                var st = arenas.decls.get_signature(pdu).type_id
                if st.is_valid() and st != ct:
                    return _is_unsigned_int_tid_syntactic(
                        arenas, pg, import_resolved_target, st, depth + 1
                    )
            return False
        case _:
            return False


def _pe_is_unsigned_int_type_syntactic(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    pe: ParamExprId,
    depth: Int = 0,
) -> Bool:
    if (
        depth > 6
        or not pe.is_valid()
        or Int(pe.raw) >= len(arenas.param_exprs.nodes)
    ):
        return False
    match arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.int_val(_, tid)) | .value(.simd_val(_, tid)) | .value(
            .struct_val(tid, _)
        ) | .param_decl_ref(_, tid) | .param_index_ref(_, _, tid) | .param_op(
            _, _, tid
        ) | .apply(
            _, _, tid
        ) | .struct_extract(
            _, _, tid
        ) | .struct_extract_named(
            _, _, tid
        ):
            return _is_unsigned_int_tid_syntactic(
                arenas, pg, import_resolved_target, tid, depth + 1
            )
        case .upcast(inner, _) | .downcast(inner, _) | .value(
            .symbolic_param_expr(inner)
        ):
            return _pe_is_unsigned_int_type_syntactic(
                arenas, pg, import_resolved_target, inner, depth + 1
            )
        case _:
            return False


def _lower_ast_unary_op_pe_syntactic(
    mut arenas: MojocArenas,
    uop: AstUnaryOp,
    operand_pe: ParamExprId,
    int_tid: TypeId,
) -> ParamExprId:
    """Pure syntactic unary operator lowering for Phase 2 `loader/`."""
    var op_args: List[ParamExprId] = [operand_pe]
    var span = arenas.param_exprs.push_args(ImmSpan(op_args))
    if uop == AstUnaryOp.neg:
        var neg_tid = _extract_concrete_float_or_simd_tid_syntactic(
            arenas, operand_pe
        )
        if not neg_tid.is_valid():
            neg_tid = int_tid
        return arenas.param_exprs.fold_param_op(ParamOpCode.neg, span, neg_tid)
    if uop == AstUnaryOp.bool_not:
        return arenas.param_exprs.fold_param_op(
            ParamOpCode.logical_not,
            span,
            arenas.types.intern(TypeKind.mlir_int_type(1, False)),
        )
    if uop == AstUnaryOp.invert:
        if case .some(bv_inv) = arenas.param_exprs._as_bool_val(operand_pe):
            return arenas.param_exprs.make_bool(not bv_inv)
        var neg_one = arenas.param_exprs.make_int(-1, int_tid)
        var xor_args: List[ParamExprId] = [operand_pe, neg_one]
        var xor_span = arenas.param_exprs.push_args(ImmSpan(xor_args))
        return arenas.param_exprs.fold_param_op(
            ParamOpCode.bit_xor, xor_span, int_tid
        )
    return operand_pe


def _lower_ast_binary_op_pe_syntactic(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    bop: AstBinaryOp,
    lhs_pe: ParamExprId,
    rhs_pe: ParamExprId,
    int_tid: TypeId,
) -> ParamExprId:
    """Pure syntactic binary operator lowering for Phase 2 `loader/` (no AST
    comptime evaluator or TRP method-body inlining; those live in `eval/`)."""
    var bool_tid = arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var args: List[ParamExprId] = [lhs_pe, rhs_pe]
    var span = arenas.param_exprs.push_args(ImmSpan(args))
    var poc: ParamOpCode
    var rtid = int_tid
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
        case .pow:
            var l_iv_opt: Optional[Int64] = None
            var r_iv_opt: Optional[Int64] = None
            if lhs_pe.is_valid() and Int(lhs_pe.raw) < len(
                arenas.param_exprs.nodes
            ):
                if case .value(.int_val(lv_p, _)) = arenas.param_exprs.nodes[
                    Int(lhs_pe.raw)
                ]:
                    l_iv_opt = lv_p
            if rhs_pe.is_valid() and Int(rhs_pe.raw) < len(
                arenas.param_exprs.nodes
            ):
                if case .value(.int_val(rv_p, _)) = arenas.param_exprs.nodes[
                    Int(rhs_pe.raw)
                ]:
                    r_iv_opt = rv_p
            if l_iv_opt and r_iv_opt:
                var base_p = l_iv_opt.value()
                var exp_p = r_iv_opt.value()
                if exp_p >= 0 and exp_p <= 62:
                    var acc_p = Int128(1)
                    var b128 = Int128(base_p)
                    var pow_ok = True
                    for _ in range(Int(exp_p)):
                        acc_p *= b128
                        if acc_p > Int128(Int64.max) or acc_p < Int128(
                            Int64.min
                        ):
                            pow_ok = False
                            break
                    if pow_ok:
                        return arenas.param_exprs.intern(
                            ParamExprNode.value(
                                PValue.int_val(Int64(acc_p), int_tid)
                            )
                        )
            return arenas.param_exprs.intern(
                ParamExprNode.apply(lhs_pe, span, int_tid)
            )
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
        case .bool_and:
            poc = ParamOpCode.logical_and
            rtid = bool_tid
        case .bool_or:
            poc = ParamOpCode.logical_or
            rtid = bool_tid
        case _:
            return ParamExprId.INVALID
    var lcls = _classify_param_expr_float_or_simd_fn(
        arenas, pg, import_resolved_target, lhs_pe
    )
    var rcls = _classify_param_expr_float_or_simd_fn(
        arenas, pg, import_resolved_target, rhs_pe
    )
    if lcls[0]:
        arenas.param_exprs.mark_may_be_float(lhs_pe)
    if rcls[0]:
        arenas.param_exprs.mark_may_be_float(rhs_pe)
    if (
        bop == AstBinaryOp.cmp_lt
        or bop == AstBinaryOp.cmp_le
        or bop == AstBinaryOp.cmp_gt
        or bop == AstBinaryOp.cmp_ge
    ):
        if _pe_is_unsigned_int_type_syntactic(
            arenas, pg, import_resolved_target, lhs_pe
        ) or _pe_is_unsigned_int_type_syntactic(
            arenas, pg, import_resolved_target, rhs_pe
        ):
            if bop == AstBinaryOp.cmp_lt:
                poc = ParamOpCode.lt_u
            elif bop == AstBinaryOp.cmp_le:
                poc = ParamOpCode.le_u
            elif bop == AstBinaryOp.cmp_gt:
                poc = ParamOpCode.gt_u
            else:
                poc = ParamOpCode.ge_u
    return arenas.param_exprs.fold_param_op(poc, span, rtid)


def _lower_ast_chained_cmp_pe_syntactic(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    cops_snap: ImmSpan[AstBinaryOp, _],
    pe_ops: ImmSpan[ParamExprId, _],
    int_tid: TypeId,
) -> ParamExprId:
    """Pure syntactic chained-comparison lowering (`a <= b <= c`)."""
    var bool_tid = arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var acc_pe = ParamExprId.INVALID
    var ci = 0
    while ci < len(cops_snap):
        var cop = cops_snap[ci]
        if (
            cop != AstBinaryOp.cmp_eq
            and cop != AstBinaryOp.cmp_ne
            and cop != AstBinaryOp.cmp_lt
            and cop != AstBinaryOp.cmp_le
            and cop != AstBinaryOp.cmp_gt
            and cop != AstBinaryOp.cmp_ge
        ):
            return ParamExprId.INVALID
        var cmp_pe = _lower_ast_binary_op_pe_syntactic(
            arenas,
            pg,
            import_resolved_target,
            cop,
            pe_ops[ci],
            pe_ops[ci + 1],
            int_tid,
        )
        if not cmp_pe.is_valid():
            return ParamExprId.INVALID
        if not acc_pe.is_valid():
            acc_pe = cmp_pe
        else:
            var conj: List[ParamExprId] = [acc_pe, cmp_pe]
            var conj_sp = arenas.param_exprs.push_args(ImmSpan(conj))
            acc_pe = arenas.param_exprs.fold_param_op(
                ParamOpCode.logical_and, conj_sp, bool_tid
            )
        ci += 1
    return acc_pe
