"""Cohesive Phase 2 origin-lowering helpers extracted from `decl_bridge.mojo`.

Handles full Mojo 1.3 origin AST expressions (`origin_of`, `_subtree`,
`_get_owned_interior`, `_InteriorOrigin`, `unsafe_mut_cast`,
`#lit.comptime.origin` / `#lit.any.origin` / `#lit.static.origin` via
`__mlir_attr`, `Origin[_mlir_origin=...]()`), `OriginMutability` extraction,
`POC::And` origin unioning, and scope-first origin identifier resolution.
"""

from std.collections import Dict, ImmSpan, List, Optional, Set
from mo_check.ir.decls import (
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
)
from mo_check.ir.ids import (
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
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.transform import subst_decl_refs_in_type
from mo_check.ir.types import (
    ArgConvention,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.mojoc.materializer import MojocArenas
from mo_check.syntax.ast import (
    AstArgUnpackStyle,
    AstBinaryOp,
    AstCallArg,
    AstMagicKind,
    AstParamSpec,
    AstUnaryOp,
    ExprKind,
)
from .bridge_types import (
    _extract_string_lit,
    _set_simple_decl_sig,
    _subst_generator_body_type_fn,
    _unwrap_meta_type_id_fn,
    is_std_package_decl_fn,
    unwrap_import_decl_cached,
)
from .module_loader import PackageGraphArena, SourceFileTable


@fieldwise_init
struct _OLCtx(Copyable, Movable):
    var fid: FileId
    var ai: Int
    var sc: ScopeId
    var site: FileSpan


def intern_origin_union_poc(
    mut origins: OriginArena,
    mut exprs: ParamExprStore,
    mut types: TypeArena,
    operands: List[OriginId],
) -> OriginId:
    """Unions `operands` computing `POC::And` (`logical_and`) for >= 2 parametric mutabilities.
    """
    var bool_t = types.intern(TypeKind.mlir_int_type(1, False))

    def make_and(
        a: ParamExprId, b: ParamExprId
    ) {mut exprs, imm bool_t} -> ParamExprId:
        var pair: List[ParamExprId] = [a, b]
        return exprs.fold_param_op(
            ParamOpCode.logical_and,
            exprs.push_args(ImmSpan(pair)),
            bool_t,
        )

    return origins.intern_union_default(operands, make_and)


def _reg_fn_arg(
    mut arenas: MojocArenas,
    mut fn_arg_decls: Dict[Tuple[DeclId, UInt32], DeclId],
    mut fn_arg_convs: Dict[DeclId, ArgConvention],
    fn_d: DeclId,
    fn_e: DeclEntry,
    fn_sc: ScopeId,
    ag: AstParamSpec,
    atid: TypeId,
    conv: ArgConvention,
):
    var st = atid
    var pd = fn_e.parent_decl
    if (
        ag.name_sym == StringInterner.SYM_SELF
        and st == arenas.types.type_type()
    ):
        if arenas.decls.is_valid_id(pd):
            var pk = arenas.decls.get_entry(pd).kind
            if pk != DeclKind.module_decl and pk != DeclKind.fn_decl:
                st = arenas.types.intern(
                    TypeKind.struct_type(pd, SliceSpan.EMPTY)
                )
    var e = fn_e.copy()
    e.kind = DeclKind.var_decl
    e.resolvedness = DeclResolvedness.signature
    e.name_sym = ag.name_sym
    e.parent_decl = fn_d
    e.scope = fn_sc
    e.span = ag.span
    e.is_erroneous = False
    e.primary_diag = DiagId.INVALID
    e.signature_idx = DeclEntry.INVALID_ARENA_IDX
    e.body_idx = DeclEntry.INVALID_ARENA_IDX
    e.bytecode_handle = 0
    var ad = arenas.decls.alloc_decl(e^)
    _set_simple_decl_sig(arenas, ad, st)
    fn_arg_decls[(fn_d, ag.name_sym)] = ad
    fn_arg_convs[ad] = conv


def _uw_raw(
    arenas: MojocArenas,
    import_resolved_target: Dict[DeclId, DeclId],
    d: DeclId,
) -> DeclId:
    return unwrap_import_decl_cached(arenas.decls, import_resolved_target, d)


def _pe_orig(mut arenas: MojocArenas, oid: OriginId) -> ParamExprId:
    var pv = PValue.origin_val(oid)
    return arenas.param_exprs.intern(ParamExprNode.value(pv))


def _canon_t(arenas: MojocArenas, tid: TypeId) -> TypeId:
    var nt = Int(arenas.types.count())
    if not tid.is_valid() or Int(tid.raw) >= nt:
        return TypeId.INVALID
    var ct = arenas.types.resolve_canonical(tid)
    return ct if ct.is_valid() and Int(ct.raw) < nt else TypeId.INVALID


def _ek(files: SourceFileTable, ai: Int, e: ExprId) -> Optional[ExprKind]:
    if ai < 0 or ai >= len(files.asts):
        return None
    var u = files.asts[ai].unwrap_parens(e)
    return files.asts[ai].get_expr(u).kind if u.is_valid() else None


def _pe_to_bool_opt(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    pe: ParamExprId,
    depth: Int = 0,
) -> Optional[Bool]:
    """Extracts a concrete `Bool` from `bool_val`, 1-bit `int_val`, stdlib `Bool` `struct_val`, or symbolic wrapper.
    """
    if (
        depth > 8
        or not pe.is_valid()
        or Int(pe.raw) >= len(arenas.param_exprs.nodes)
    ):
        return None
    match arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.bool_val(b)):
            return b
        case .value(.int_val(iv, int_tid)):
            var ic = _canon_t(arenas, int_tid)
            if ic.is_valid():
                if case .mlir_int_type(bw, _) = arenas.types.get(ic).kind:
                    if bw == 1:
                        return iv != 0
        case .value(.symbolic_param_expr(inner)):
            return _pe_to_bool_opt(
                arenas, pg, import_resolved_target, inner, depth + 1
            )
        case .value(.struct_val(st_tid, fspan)):
            var ct = _canon_t(arenas, st_tid)
            if ct.is_valid():
                if case .struct_type(sd_raw, _) = arenas.types.get(ct).kind:
                    var sd = _uw_raw(arenas, import_resolved_target, sd_raw)
                    if arenas.std_symbols.is_kind(sd, StdSymbolKind.bool_type):
                        var fv = arenas.param_exprs.args_view(fspan)
                        if len(fv) == 1:
                            return _pe_to_bool_opt(
                                arenas,
                                pg,
                                import_resolved_target,
                                fv[0],
                                depth + 1,
                            )
        case _:
            pass
    return None


def extract_origin_from_pvalue(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    pv: PValue,
    depth: Int = 0,
) -> Optional[OriginId]:
    """Extracts a canonical `OriginId` from `origin_val` or stdlib `Origin` `struct_val` (params or fields).
    """
    if depth > 8:
        return None
    match pv:
        case .origin_val(ov):
            if ov.is_valid() and Int(ov.raw) < Int(arenas.origins.count()):
                return ov
        case .struct_val(st_tid, fspan):
            # Stdlib `Origin[mut, _mlir_origin]` is a zero-field struct carrying `_mlir_origin` in its type params.
            var ct = _canon_t(arenas, st_tid)
            if ct.is_valid():
                if case .struct_type(sd_raw, pspan) = arenas.types.get(ct).kind:
                    var sd = _uw_raw(arenas, import_resolved_target, sd_raw)
                    if StdSymbols.is_parametric_origin_kind(
                        arenas.std_symbols.kind_of_decl(sd)
                    ):
                        var pv_s = arenas.types.param_slice_view(pspan)
                        for pi in range(len(pv_s)):
                            var ppe = pv_s[pi]
                            if ppe.is_valid() and Int(ppe.raw) < len(
                                arenas.param_exprs.nodes
                            ):
                                if case .value(ppv) = arenas.param_exprs.nodes[
                                    Int(ppe.raw)
                                ]:
                                    if case .some(
                                        ovp
                                    ) = extract_origin_from_pvalue(
                                        arenas,
                                        pg,
                                        import_resolved_target,
                                        ppv,
                                        depth + 1,
                                    ):
                                        return ovp
            var fv = arenas.param_exprs.args_view(fspan)
            for i in range(len(fv)):
                var fpe = fv[i]
                if fpe.is_valid() and Int(fpe.raw) < len(
                    arenas.param_exprs.nodes
                ):
                    if case .value(fpv) = arenas.param_exprs.nodes[
                        Int(fpe.raw)
                    ]:
                        if case .some(ov) = extract_origin_from_pvalue(
                            arenas, pg, import_resolved_target, fpv, depth + 1
                        ):
                            return ov
        case .symbolic_param_expr(spe):
            if spe.is_valid() and Int(spe.raw) < len(arenas.param_exprs.nodes):
                if case .value(sv) = arenas.param_exprs.nodes[Int(spe.raw)]:
                    return extract_origin_from_pvalue(
                        arenas, pg, import_resolved_target, sv, depth + 1
                    )
        case _:
            pass
    return None


def _origin_mut_opt(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
    depth: Int = 0,
) -> Optional[OriginMutability]:
    """Extracts `OriginMutability` from `origin_type`, `ref_type`, or stdlib `Origin[mut=...]`.
    """
    if depth > 8:
        return None
    var ct = _canon_t(arenas, tid)
    if not ct.is_valid():
        return None
    var k = arenas.types.get(ct).kind
    if case .origin_type(m) = k:
        return m
    if case .meta_type(inner) = k:
        return _origin_mut_opt(
            arenas, pg, import_resolved_target, inner, depth + 1
        )
    if case .generator_type(_, body, _) = k:
        return _origin_mut_opt(
            arenas, pg, import_resolved_target, body, depth + 1
        )
    if case .ref_type(_, oid, _) = k:
        if oid.is_valid() and Int(oid.raw) < Int(arenas.origins.count()):
            return arenas.origins.mutability_of(oid)
        return None
    if case .struct_type(sd_raw, pspan) = k:
        var sd = _uw_raw(arenas, import_resolved_target, sd_raw)
        if not arenas.decls.is_valid_id(sd):
            return None
        var ok = arenas.std_symbols.kind_of_decl_or_unmounted_mock(
            sd, arenas.decls, arenas.interner
        )
        if (
            StdSymbols.is_imm_origin_kind(ok)
            or ok == StdSymbolKind.static_origin
        ):
            return OriginMutability.imm()
        if StdSymbols.is_mut_origin_kind(ok):
            return OriginMutability.mut()
        if StdSymbols.is_parametric_origin_kind(ok):
            var pv = arenas.types.param_slice_view(pspan)
            if (
                len(pv) > 0
                and pv[0].is_valid()
                and Int(pv[0].raw) < len(arenas.param_exprs.nodes)
            ):
                if case .some(b) = _pe_to_bool_opt(
                    arenas, pg, import_resolved_target, pv[0]
                ):
                    return (
                        OriginMutability.mut() if b else OriginMutability.imm()
                    )
                if case .value(ov_pv) = arenas.param_exprs.nodes[
                    Int(pv[0].raw)
                ]:
                    if case .some(ov) = extract_origin_from_pvalue(
                        arenas, pg, import_resolved_target, ov_pv
                    ):
                        return arenas.origins.mutability_of(ov)
                return OriginMutability.parametric(pv[0])
            # Bare polymorphic `Origin` (no explicit `mut=True`/`mut=False`) is parametric, not `mut`!
            return OriginMutability.parametric(ParamExprId.INVALID)
    return None


def _origin_id_from_type_opt(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
) -> Optional[OriginId]:
    """Resolves a stdlib origin type (e.g. `UntrackedOrigin[mut=True]`,
    `MutUntrackedOrigin`, `AnyOrigin[mut=True]`) to its canonical `OriginId`."""
    var mut_opt = _origin_mut_opt(arenas, pg, import_resolved_target, tid)
    if not mut_opt:
        return None
    var m = mut_opt.value()
    var ct = _canon_t(arenas, tid)
    if ct.is_valid():
        if case .struct_type(sd_raw, _) = arenas.types.get(ct).kind:
            var sd = _uw_raw(arenas, import_resolved_target, sd_raw)
            var ok = arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, arenas.decls, arenas.interner
            )
            if StdSymbols.is_static_origin_kind(ok):
                return arenas.origins.intern_static_origin(m)
            if StdSymbols.is_any_origin_kind(ok):
                return arenas.origins.intern_any_origin(m)
    return arenas.origins.intern_untracked_origin(m)


def _named_origin_const_impl(
    mut arenas: MojocArenas, sym: UInt32
) -> Optional[OriginId]:
    """Recognizes exact stdlib origin constant names ONLY (never arbitrary suffixes).
    """
    var ok = StdSymbols.classify_sym(sym, arenas.interner)[0]
    if (
        ok == StdSymbolKind.static_origin
        or ok == StdSymbolKind.imm_static_origin
    ):
        return arenas.origins.imm_static_origin()
    if ok == StdSymbolKind.mut_static_origin:
        return arenas.origins.intern_static_origin(OriginMutability.mut())
    if ok == StdSymbolKind.mut_any_origin:
        return arenas.origins.intern_any_origin(OriginMutability.mut())
    if ok == StdSymbolKind.imm_any_origin:
        return arenas.origins.intern_any_origin(OriginMutability.imm())
    if (
        ok == StdSymbolKind.mut_untracked_origin
        or ok == StdSymbolKind.mut_external_origin
    ):
        return arenas.origins.intern_untracked_origin(OriginMutability.mut())
    if (
        ok == StdSymbolKind.imm_untracked_origin
        or ok == StdSymbolKind.imm_external_origin
    ):
        return arenas.origins.intern_untracked_origin(OriginMutability.imm())
    return None


def _parse_mlir_origin_text(
    mut arenas: MojocArenas, txt: String
) -> Optional[OriginId]:
    """Parses `#lit.comptime.origin` / `#lit.any.origin` / `#lit.static.origin` / `#lit.origin.union<>`.
    """
    var is_mut = "<true>" in txt or "<1>" in txt
    var m = OriginMutability.mut() if is_mut else OriginMutability.imm()
    if "#lit.comptime.origin" in txt:
        return arenas.origins.intern_comptime_origin(m)
    if "#lit.any.origin" in txt:
        return arenas.origins.intern_any_origin(m)
    if "#lit.static.origin" in txt:
        return arenas.origins.intern_static_origin(
            m
        ) if is_mut else arenas.origins.imm_static_origin()
    if "#lit.origin.union<>" in txt:
        return arenas.origins.intern_untracked_origin(m)
    return None


def _lower_element_index_pe_bridge(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    files: SourceFileTable,
    import_resolved_target: Dict[DeclId, DeclId],
    prelude_scope: ScopeId,
    c: _OLCtx,
    idx_expr: ExprId,
    depth: Int = 0,
) -> ParamExprId:
    """Lowers an `origin_element` index expression (`.int_lit`, `param_decl`,
    `alias_decl`, `x.__mlir_index__()`, or simple arithmetic) to a canonical
    `ParamExprId` normalized to `mlir_index_type` for concrete integers.
    """
    if depth > 8 or not idx_expr.is_valid():
        return ParamExprId.INVALID
    var idx_tid = arenas.types.intern(TypeKind.mlir_index_type())
    var ek_opt = _ek(files, c.ai, idx_expr)
    if not ek_opt:
        return ParamExprId.INVALID
    match ek_opt.value():
        case .int_lit(iv, _, _):
            return arenas.param_exprs.make_int(Int64(iv), idx_tid)
        case .unary_op(uop, inner):
            var in_pe = _lower_element_index_pe_bridge(
                arenas,
                pg,
                files,
                import_resolved_target,
                prelude_scope,
                c,
                inner,
                depth + 1,
            )
            if not in_pe.is_valid():
                return ParamExprId.INVALID
            if uop == AstUnaryOp.pos:
                return in_pe
            if uop == AstUnaryOp.neg:
                if Int(in_pe.raw) < len(arenas.param_exprs.nodes):
                    if case .value(.int_val(iv, _)) = arenas.param_exprs.nodes[
                        Int(in_pe.raw)
                    ]:
                        return arenas.param_exprs.make_int(-iv, idx_tid)
                var args_neg: List[ParamExprId] = [in_pe]
                return arenas.param_exprs.fold_param_op(
                    ParamOpCode.neg,
                    arenas.param_exprs.push_args(ImmSpan(args_neg)),
                    idx_tid,
                )
            return ParamExprId.INVALID
        case .call(callee, _):
            # Peel `index.__mlir_index__()` used inside stdlib `Origin._get_element`.
            if case .some(.attr_ref(recv, msym, _)) = _ek(files, c.ai, callee):
                if msym == StringInterner.SYM_MLIR_INDEX:
                    return _lower_element_index_pe_bridge(
                        arenas,
                        pg,
                        files,
                        import_resolved_target,
                        prelude_scope,
                        c,
                        recv,
                        depth + 1,
                    )
            return ParamExprId.INVALID
        case .decl_ref(sym, _):
            var hits = _lookup_scope_chain_then_prelude(
                arenas, c.sc, prelude_scope, sym
            )
            if len(hits) > 0:
                var d = _uw_raw(arenas, import_resolved_target, hits[0])
                if arenas.decls.is_valid_id(d):
                    if arenas.decls.has_body(d):
                        if case .some(cv) = arenas.decls.get_body(
                            d
                        ).comptime_value:
                            if case .int_val(iv, _) = cv:
                                return arenas.param_exprs.make_int(iv, idx_tid)
                    var d_tid = idx_tid
                    if arenas.decls.has_signature(d):
                        var st = arenas.decls.get_signature(d).type_id
                        if st.is_valid():
                            d_tid = st
                    return arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(d, d_tid)
                    )
            return ParamExprId.INVALID
        case .binary_op(bop, lhs, rhs):
            var lpe = _lower_element_index_pe_bridge(
                arenas,
                pg,
                files,
                import_resolved_target,
                prelude_scope,
                c,
                lhs,
                depth + 1,
            )
            var rpe = _lower_element_index_pe_bridge(
                arenas,
                pg,
                files,
                import_resolved_target,
                prelude_scope,
                c,
                rhs,
                depth + 1,
            )
            if not lpe.is_valid() or not rpe.is_valid():
                return ParamExprId.INVALID
            var poc: Optional[ParamOpCode] = None
            if bop == AstBinaryOp.add:
                poc = ParamOpCode.add
            elif bop == AstBinaryOp.sub:
                poc = ParamOpCode.sub
            elif bop == AstBinaryOp.mul:
                poc = ParamOpCode.mul
            elif bop == AstBinaryOp.floor_div:
                poc = ParamOpCode.floordiv
            elif bop == AstBinaryOp.mod:
                poc = ParamOpCode.mod
            if case .some(op) = poc:
                var pair: List[ParamExprId] = [lpe, rpe]
                return arenas.param_exprs.fold_param_op(
                    op,
                    arenas.param_exprs.push_args(ImmSpan(pair)),
                    idx_tid,
                )
            return ParamExprId.INVALID
        case _:
            return ParamExprId.INVALID


def _extract_mlir_origin_attr(
    mut arenas: MojocArenas,
    files: SourceFileTable,
    ai: Int,
    e: ExprId,
) -> Optional[OriginId]:
    """Lowers `__mlir_attr.`#lit.comptime.origin : !lit.origin<false>`` or `__mlir_attr[...]`.
    """
    var ek_opt = _ek(files, ai, e)
    if not ek_opt:
        return None
    var ek = ek_opt.value()
    if case .attr_ref(base, msym, _) = ek:
        if case .some(.decl_ref(bsym, _)) = _ek(files, ai, base):
            if bsym == StringInterner.SYM_MLIR_ATTR:
                var txt = String(arenas.interner.resolve_ref(msym))
                return _parse_mlir_origin_text(arenas, txt)
    elif case .subscript(base, args_span) = ek:
        if case .some(.decl_ref(bsym, _)) = _ek(files, ai, base):
            if bsym == StringInterner.SYM_MLIR_ATTR:
                var av = files.asts[ai].view_call_args(args_span)
                var joined = String("")
                var has_non_static = False
                for i in range(len(av)):
                    var ae_k = _ek(files, ai, av[i].value)
                    if not ae_k:
                        has_non_static = True
                        continue
                    match ae_k.value():
                        case .decl_ref(dsym, _):
                            joined += String(arenas.interner.resolve_ref(dsym))
                        case .string_lit(sp, _):
                            var sv = files.asts[ai].view_syms(sp)
                            for si in range(len(sv)):
                                joined += String(
                                    arenas.interner.resolve_ref(sv[si])
                                )
                        case _:
                            has_non_static = True
                if has_non_static and not (
                    "<true>" in joined
                    or "<1>" in joined
                    or "<false>" in joined
                    or "<0>" in joined
                ):
                    return None
                if joined.byte_length() > 0:
                    return _parse_mlir_origin_text(arenas, joined)
    return None


def _origin_mut_from_decl_ref_opt(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    d_raw: DeclId,
    t_j: TypeId,
) -> Optional[OriginMutability]:
    if case .some(om_t) = _origin_mut_opt(
        arenas, pg, import_resolved_target, t_j
    ):
        return om_t
    var d = _uw_raw(arenas, import_resolved_target, d_raw)
    if not arenas.decls.is_valid_id(d):
        return None
    if arenas.decls.has_body(d):
        if case .some(cv) = arenas.decls.get_body(d).comptime_value:
            if case .origin_val(oid) = cv:
                if oid.is_valid() and Int(oid.raw) < Int(
                    arenas.origins.count()
                ):
                    return arenas.origins.mutability_of(oid)
            elif case .struct_val(sv_t, sv_f) = cv:
                if case .some(ov) = extract_origin_from_pvalue(
                    arenas,
                    pg,
                    import_resolved_target,
                    PValue.struct_val(sv_t, sv_f),
                ):
                    return arenas.origins.mutability_of(ov)
    if arenas.decls.has_signature(d):
        if case .some(om_s) = _origin_mut_opt(
            arenas,
            pg,
            import_resolved_target,
            arenas.decls.get_signature(d).type_id,
        ):
            return om_s
    if is_std_package_decl_fn(arenas, pg, d):
        if case .some(oid_n) = _named_origin_const_impl(
            arenas, arenas.decls.get_entry(d).name_sym
        ):
            return arenas.origins.mutability_of(oid_n)
    return None


def _override_gen_body_tid_from_decl(
    mut arenas: MojocArenas, gd: DeclId, eff_body_tid: TypeId
) -> TypeId:
    if not arenas.decls.is_valid_id(gd) or not arenas.decls.has_body(gd):
        return eff_body_tid
    if case .some(cv) = arenas.decls.get_body(gd).comptime_value:
        if case .type_val(cv_tid) = cv:
            if cv_tid.is_valid() and cv_tid != arenas.types.type_type():
                return cv_tid
        elif case .singleton_val(cv_tid) = cv:
            if cv_tid.is_valid() and cv_tid != arenas.types.type_type():
                return cv_tid
    return eff_body_tid


def _bind_gen_sub(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    gp_span: SliceSpan,
    body_tid: TypeId,
    args: List[AstCallArg],
    arg_pids: List[ParamExprId],
    gd_raw: DeclId = DeclId.INVALID,
    has_trailing_ellipsis: Bool = False,
    outer_depth_shift: UInt16 = 0,
) -> Optional[TypeId]:
    var gpv = arenas.types.fn_param_slice_view(gp_span)
    var n = len(gpv)
    if n <= 0:
        return None
    var ell = arenas.param_exprs.intern(
        ParamExprNode.value(PValue.ellipsis_val())
    )
    var ga = List[ParamExprId](capacity=n)
    for gj in range(n):
        var sp = gpv[gj]
        var dpe = ell
        if sp.has_default and not has_trailing_ellipsis:
            if sp.default_expr.is_valid() and sp.default_expr != ell:
                dpe = sp.default_expr
            else:
                var dt = _canon_t(arenas, sp.type_id)
                if dt.is_valid():
                    if case .struct_type(_, _) = arenas.types.get(dt).kind:
                        var sv = PValue.struct_val(dt, SliceSpan.EMPTY)
                        dpe = arenas.param_exprs.intern(ParamExprNode.value(sv))
        ga.append(dpe)
    var pi = 0
    var ai = 0
    var n_args = min(len(args), len(arg_pids))
    while ai < n_args:
        var kw = args[ai].keyword_sym
        if kw == 0:
            while pi < n:
                var pk = gpv[pi].passing
                var is_var_pk = (
                    pk == PassingKind.variadic_types
                    or pk == PassingKind.variadic_vals
                )
                if not is_var_pk and (
                    pk == PassingKind.pos_or_kw or pk == PassingKind.pos_only
                ):
                    var pt_c = _canon_t(arenas, gpv[pi].type_id)
                    if pt_c.is_valid():
                        if case .param_list_type(_) = arenas.types.get(
                            pt_c
                        ).kind:
                            is_var_pk = True
                if (
                    pk == PassingKind.pos_or_kw
                    or pk == PassingKind.pos_only
                    or is_var_pk
                ):
                    break
                pi += 1
            if pi < n:
                var pk_cur = gpv[pi].passing
                var is_var_cur = (
                    pk_cur == PassingKind.variadic_types
                    or pk_cur == PassingKind.variadic_vals
                )
                var has_prev_values_slot = (
                    pi > 0
                    and gpv[pi - 1].passing == PassingKind.infer_only
                    and gpv[pi - 1].name_sym != 0
                    and ".values"
                    in arenas.interner.resolve_ref(gpv[pi - 1].name_sym)
                )
                var var_el_tid = arenas.types.type_type()
                if has_prev_values_slot:
                    is_var_cur = True
                    var prev_pt_c = _canon_t(arenas, gpv[pi - 1].type_id)
                    if prev_pt_c.is_valid():
                        if case .param_list_type(et_pv) = arenas.types.get(
                            prev_pt_c
                        ).kind:
                            var_el_tid = et_pv
                var pt_cur = _canon_t(arenas, gpv[pi].type_id)
                if pt_cur.is_valid():
                    if case .param_list_type(et_c) = arenas.types.get(
                        pt_cur
                    ).kind:
                        is_var_cur = True
                        var_el_tid = et_c
                    elif is_var_cur and not has_prev_values_slot:
                        var_el_tid = pt_cur
                if is_var_cur:
                    var v_elems = List[ParamExprId]()
                    var v_start = ai
                    while ai < n_args and args[ai].keyword_sym == 0:
                        var ve = arg_pids[ai]
                        if (
                            args[ai].unpack_style == AstArgUnpackStyle.star
                            and ve.is_valid()
                            and Int(ve.raw) < len(arenas.param_exprs.nodes)
                        ):
                            if case .unpacked(_) = arenas.param_exprs.nodes[
                                Int(ve.raw)
                            ]:
                                pass
                            else:
                                ve = arenas.param_exprs.intern(
                                    ParamExprNode.unpacked(ve)
                                )
                        v_elems.append(ve)
                        ai += 1
                    var v_pack_pe: ParamExprId
                    if (
                        len(v_elems) == 1
                        and args[v_start].unpack_style == AstArgUnpackStyle.star
                    ):
                        v_pack_pe = v_elems[0]
                    else:
                        v_pack_pe = arenas.param_exprs.intern(
                            ParamExprNode.value(
                                PValue.param_list_val(
                                    var_el_tid,
                                    arenas.param_exprs.push_args(
                                        ImmSpan(v_elems)
                                    ),
                                )
                            )
                        )
                    ga[pi] = v_pack_pe
                    if has_prev_values_slot and ga[pi - 1] == ell:
                        ga[pi - 1] = v_pack_pe
                    pi += 1
                    continue
                ga[pi] = arg_pids[ai]
                pi += 1
        else:
            for gj in range(n):
                if gpv[gj].name_sym == kw:
                    ga[gj] = arg_pids[ai]
                    break
        ai += 1
    for ok in range(n):
        var op = ga[ok]
        if op == ell or not op.is_valid():
            continue
        var oi = Int(op.raw)
        if oi >= len(arenas.param_exprs.nodes):
            continue
        var nd = arenas.param_exprs.nodes[oi]
        var om: Optional[OriginMutability] = None
        if case .value(.origin_val(oid)) = nd:
            om = arenas.origins.mutability_of(oid)
        elif case .value(.struct_val(t, fspan)) = nd:
            if case .some(ov) = extract_origin_from_pvalue(
                arenas, pg, import_resolved_target, PValue.struct_val(t, fspan)
            ):
                om = arenas.origins.mutability_of(ov)
            else:
                om = _origin_mut_opt(arenas, pg, import_resolved_target, t)
        elif case .value(.singleton_val(t)) = nd:
            om = _origin_mut_opt(arenas, pg, import_resolved_target, t)
        elif case .value(.type_val(t)) = nd:
            om = _origin_mut_opt(arenas, pg, import_resolved_target, t)
        elif case .param_decl_ref(d_ok, t) = nd:
            var d_ok_v = d_ok
            var t_ok_v = t
            om = _origin_mut_from_decl_ref_opt(
                arenas, pg, import_resolved_target, d_ok_v, t_ok_v
            )
        if not om and "origin" not in arenas.interner.resolve_ref(
            arenas.types.fn_param_slice_view(gp_span)[ok].name_sym
        ):
            continue
        var bm = ParamExprId.INVALID
        if case .some(om2) = om:
            if case .mut() = om2:
                bm = arenas.param_exprs.make_bool(True)
            elif case .imm() = om2:
                bm = arenas.param_exprs.make_bool(False)
            elif case .parametric(mp) = om2:
                bm = mp
        for gj in range(n):
            if ga[gj] == ell:
                var gspec = arenas.types.fn_param_slice_view(gp_span)[gj]
                var gnm = arenas.interner.resolve_ref(gspec.name_sym)
                if "._mlir_origin" in gnm:
                    ga[gj] = op
                elif bm.is_valid() and (
                    gspec.name_sym == StringInterner.SYM_MUT
                    or (
                        gspec.passing == PassingKind.infer_only and "mut" in gnm
                    )
                ):
                    ga[gj] = bm
        break
    var sub = _unwrap_meta_type_id_fn(
        arenas,
        _subst_generator_body_type_fn(
            arenas, body_tid, ga, 0, 0, outer_depth_shift
        ),
    )
    var gd_u = _uw_raw(arenas, import_resolved_target, gd_raw)
    if arenas.decls.is_valid_id(gd_u) and arenas.decls.has_signature(gd_u):
        var gpds_v = arenas.decls.decl_ids_view(
            arenas.decls.get_signature(gd_u).param_decls
        )
        var gd_map = Dict[DeclId, ParamExprId]()
        var n_gd = min(len(gpds_v), len(ga))
        for gi in range(n_gd):
            if (
                gpds_v[gi].is_valid()
                and ga[gi].is_valid()
                and (ga[gi] != ell or has_trailing_ellipsis)
            ):
                gd_map[gpds_v[gi]] = ga[gi]
        if len(gd_map) > 0:
            sub = _unwrap_meta_type_id_fn(
                arenas,
                subst_decl_refs_in_type(
                    sub,
                    gd_map,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    fold_ops=True,
                    unwrap_upcast=False,
                ),
            )
    var sub_c = _canon_t(arenas, sub)
    if sub_c.is_valid():
        if case .struct_type(sd_s, psp_s) = arenas.types.get(sub_c).kind:
            var sd_s_v = sd_s
            var psp_s_v = psp_s
            var sd_ps = arenas.decls.get_param_specs(sd_s_v)
            if sd_ps.is_empty() and arenas.decls.has_signature(sd_s_v):
                var sd_st = _canon_t(
                    arenas, arenas.decls.get_signature(sd_s_v).type_id
                )
                if sd_st.is_valid():
                    if case .type_signature(sd_ts) = arenas.types.get(
                        sd_st
                    ).kind:
                        sd_ps = sd_ts
            if not sd_ps.is_empty():
                var spv = arenas.types.fn_param_slice_view(sd_ps)
                var pv_s = arenas.types.param_slice_view(psp_s_v)
                var n_spv = len(spv)
                var pv0_is_bool_or_ell = False
                if len(pv_s) > 0:
                    if pv_s[0] == ell or not pv_s[0].is_valid():
                        pv0_is_bool_or_ell = True
                    elif Int(pv_s[0].raw) < len(arenas.param_exprs.nodes):
                        match arenas.param_exprs.nodes[Int(pv_s[0].raw)]:
                            case .value(.bool_val(_)) | .value(.ellipsis_val()):
                                pv0_is_bool_or_ell = True
                            case .param_decl_ref(_, pt0_b) | .param_index_ref(
                                _, _, pt0_b
                            ):
                                var pt0_bc = _canon_t(arenas, pt0_b)
                                if pt0_bc.is_valid():
                                    match arenas.types.get(pt0_bc).kind:
                                        case .mlir_int_type(bw_b, _):
                                            if bw_b == 1:
                                                pv0_is_bool_or_ell = True
                                        case .struct_type(bsd_b, _):
                                            var bsd_bu = _uw_raw(
                                                arenas,
                                                import_resolved_target,
                                                bsd_b,
                                            )
                                            if arenas.std_symbols.is_kind(
                                                bsd_bu, StdSymbolKind.bool_type
                                            ):
                                                pv0_is_bool_or_ell = True
                                        case _:
                                            pass
                            case _:
                                pass
                var pad_lead_mut = (
                    n_spv > 1
                    and len(pv_s) > 0
                    and len(pv_s) < n_spv
                    and not pv0_is_bool_or_ell
                    and spv[0].passing == PassingKind.infer_only
                    and spv[0].name_sym == StringInterner.SYM_MUT
                )
                if (len(pv_s) <= n_spv or pad_lead_mut) and len(pv_s) > 0:
                    var pv_snap = List[ParamExprId](capacity=n_spv)
                    var mut_ell_flags = List[Bool](capacity=n_spv)
                    var has_ell_mut = False
                    if pad_lead_mut:
                        pv_snap.append(ell)
                        mut_ell_flags.append(True)
                        has_ell_mut = True
                        for si_m in range(len(pv_s)):
                            pv_snap.append(pv_s[si_m])
                            mut_ell_flags.append(False)
                    else:
                        var n_scan_m = min(n_spv, len(pv_s))
                        for si_m in range(n_scan_m):
                            pv_snap.append(pv_s[si_m])
                            var is_sym_mut_pe = pv_s[si_m] == ell
                            if (
                                not is_sym_mut_pe
                                and pv_s[si_m].is_valid()
                                and Int(pv_s[si_m].raw)
                                < len(arenas.param_exprs.nodes)
                            ):
                                match arenas.param_exprs.nodes[
                                    Int(pv_s[si_m].raw)
                                ]:
                                    case (
                                        .param_index_ref(_, _, _)
                                        | .param_decl_ref(_, _)
                                    ):
                                        is_sym_mut_pe = True
                                    case _:
                                        pass
                            var is_em = (
                                spv[si_m].passing == PassingKind.infer_only
                                and spv[si_m].name_sym == StringInterner.SYM_MUT
                                and is_sym_mut_pe
                            )
                            mut_ell_flags.append(is_em)
                            if is_em:
                                has_ell_mut = True
                    if has_ell_mut:
                        var conc_bm = ParamExprId.INVALID
                        var gk_m = 0
                        while gk_m < n:
                            var gk_tid = arenas.types.fn_param_slice_view(
                                gp_span
                            )[gk_m].type_id
                            if case .some(om_g) = _origin_mut_opt(
                                arenas,
                                pg,
                                import_resolved_target,
                                gk_tid,
                            ):
                                if case .mut() = om_g:
                                    conc_bm = arenas.param_exprs.make_bool(True)
                                    break
                                elif case .imm() = om_g:
                                    conc_bm = arenas.param_exprs.make_bool(
                                        False
                                    )
                                    break
                            gk_m += 1
                        var sj_m = 0
                        while not conc_bm.is_valid() and sj_m < len(pv_snap):
                            var op_j = pv_snap[sj_m]
                            sj_m += 1
                            var uw_s = 0
                            while (
                                uw_s < 6
                                and op_j.is_valid()
                                and Int(op_j.raw)
                                < len(arenas.param_exprs.nodes)
                            ):
                                uw_s += 1
                                match arenas.param_exprs.nodes[Int(op_j.raw)]:
                                    case (
                                        .upcast(inn_j, _)
                                        | .downcast(inn_j, _)
                                        | .value(.symbolic_param_expr(inn_j))
                                    ):
                                        op_j = inn_j
                                    case _:
                                        break
                            if not op_j.is_valid() or Int(op_j.raw) >= len(
                                arenas.param_exprs.nodes
                            ):
                                continue
                            var om_j: Optional[OriginMutability] = None
                            match arenas.param_exprs.nodes[Int(op_j.raw)]:
                                case .value(.origin_val(oid_j)):
                                    om_j = arenas.origins.mutability_of(oid_j)
                                case .value(.struct_val(t_j, f_j)):
                                    if case .some(ov_j) = (
                                        extract_origin_from_pvalue(
                                            arenas,
                                            pg,
                                            import_resolved_target,
                                            PValue.struct_val(t_j, f_j),
                                        )
                                    ):
                                        om_j = arenas.origins.mutability_of(
                                            ov_j
                                        )
                                    else:
                                        om_j = _origin_mut_opt(
                                            arenas,
                                            pg,
                                            import_resolved_target,
                                            t_j,
                                        )
                                case .value(.type_val(t_j)) | .value(
                                    .singleton_val(t_j)
                                ):
                                    om_j = _origin_mut_opt(
                                        arenas, pg, import_resolved_target, t_j
                                    )
                                case .param_decl_ref(d_j, t_j):
                                    var d_j_v = d_j
                                    var t_j_v = t_j
                                    om_j = _origin_mut_from_decl_ref_opt(
                                        arenas,
                                        pg,
                                        import_resolved_target,
                                        d_j_v,
                                        t_j_v,
                                    )
                                case _:
                                    pass
                            if case .some(om_jv) = om_j:
                                if case .mut() = om_jv:
                                    conc_bm = arenas.param_exprs.make_bool(True)
                                    break
                                elif case .imm() = om_jv:
                                    conc_bm = arenas.param_exprs.make_bool(
                                        False
                                    )
                                    break
                                elif case .parametric(mp_j) = om_jv:
                                    if mp_j.is_valid():
                                        conc_bm = mp_j
                                        break
                        if conc_bm.is_valid():
                            var np_m = List[ParamExprId](capacity=len(pv_snap))
                            for si_m in range(len(pv_snap)):
                                if mut_ell_flags[si_m]:
                                    np_m.append(conc_bm)
                                else:
                                    np_m.append(pv_snap[si_m])
                            sub = arenas.types.intern(
                                TypeKind.struct_type(
                                    sd_s_v,
                                    arenas.types.intern_param_slice(
                                        ImmSpan(np_m)
                                    ),
                                )
                            )
    if sub == _unwrap_meta_type_id_fn(arenas, body_tid):
        var oc = _canon_t(arenas, sub)
        if oc.is_valid():
            match arenas.types.get(oc).kind:
                case .param_decl_type(_) | .param_index_type(_, _):
                    return None
                case _:
                    pass
    return sub


def _enclosing_fn_for_scope(arenas: MojocArenas, scope: ScopeId) -> DeclId:
    var cur = scope
    for _ in range(16):
        if not cur.is_valid() or Int(cur.raw) >= len(arenas.scopes._scopes):
            break
        var sn = arenas.scopes.get_node(cur)
        if arenas.decls.is_valid_id(sn.owner_decl):
            if arenas.decls.get_entry(sn.owner_decl).kind == DeclKind.fn_decl:
                return sn.owner_decl
        cur = sn.parent
    return DeclId.INVALID


def _lookup_scope_chain_then_prelude(
    arenas: MojocArenas,
    scope: ScopeId,
    prelude_scope: ScopeId,
    sym: UInt32,
) -> List[DeclId]:
    """Lexical lookup along `scope` chain (honoring excluded decls), then `prelude_scope`.
    """
    var cur = scope
    var steps = 0
    var max_steps = Int(arenas.scopes.count()) + 1
    var has_excl = arenas.scopes.has_excluded_ancestor_decls()
    var skip_decls = Set[DeclId]()
    while cur.is_valid() and steps < max_steps:
        if has_excl:
            arenas.scopes.collect_excluded_decls(cur, skip_decls)
        var hits = arenas.scopes.lookup_local(cur, sym)
        if len(skip_decls) == 0:
            if len(hits) > 0:
                return hits^
        else:
            var filtered = List[DeclId]()
            for i in range(len(hits)):
                if hits[i] not in skip_decls:
                    filtered.append(hits[i])
            if len(filtered) > 0:
                return filtered^
        cur = arenas.scopes.parent_of(cur)
        steps += 1
    if prelude_scope.is_valid():
        return arenas.scopes.lookup_local(prelude_scope, sym)
    return List[DeclId]()


def _mut_from_expr(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    files: SourceFileTable,
    import_resolved_target: Dict[DeclId, DeclId],
    prelude_scope: ScopeId,
    c: _OLCtx,
    e: ExprId,
) -> OriginMutability:
    var ek_opt = _ek(files, c.ai, e)
    if not ek_opt:
        return OriginMutability.mut()
    var ek = ek_opt.value()
    if case .bool_lit(b) = ek:
        return OriginMutability.mut() if b else OriginMutability.imm()
    if case .decl_ref(sym, _) = ek:
        var hits = _lookup_scope_chain_then_prelude(
            arenas, c.sc, prelude_scope, sym
        )
        if len(hits) > 0:
            var td = _uw_raw(arenas, import_resolved_target, hits[0])
            if arenas.decls.is_valid_id(td):
                var te = arenas.decls.get_entry(td).copy()
                if te.kind == DeclKind.alias_decl and arenas.decls.has_body(td):
                    if case .some(cv) = arenas.decls.get_body(
                        td
                    ).comptime_value:
                        var cv_pe = arenas.param_exprs.intern(
                            ParamExprNode.value(cv)
                        )
                        if case .some(bv) = _pe_to_bool_opt(
                            arenas, pg, import_resolved_target, cv_pe
                        ):
                            return (
                                OriginMutability.mut() if bv else OriginMutability.imm()
                            )
                var pt = arenas.decls.get_signature(
                    td
                ).type_id if arenas.decls.has_signature(
                    td
                ) else arenas.types.intern(
                    TypeKind.mlir_int_type(1, False)
                )
                var pdr = arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(td, pt)
                )
                return OriginMutability.parametric(pdr)
    if case .attr_ref(base_e, msym, _) = ek:
        var bk_opt = _ek(files, c.ai, base_e)
        if bk_opt:
            var is_self_base = False
            match bk_opt.value():
                case .self_type_lit():
                    is_self_base = True
                case .decl_ref(bsym, _):
                    if bsym == StringInterner.SYM_SELF_TYPE:
                        is_self_base = True
                case _:
                    pass
            if is_self_base:
                var mhits = _lookup_scope_chain_then_prelude(
                    arenas, c.sc, prelude_scope, msym
                )
                for mhi in range(len(mhits)):
                    var md = _uw_raw(arenas, import_resolved_target, mhits[mhi])
                    if (
                        arenas.decls.is_valid_id(md)
                        and arenas.decls.get_entry(md).kind
                        == DeclKind.param_decl
                    ):
                        var mpt = arenas.decls.get_signature(
                            md
                        ).type_id if arenas.decls.has_signature(
                            md
                        ) else arenas.types.intern(
                            TypeKind.mlir_int_type(1, False)
                        )
                        var mpdr = arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(md, mpt)
                        )
                        return OriginMutability.parametric(mpdr)
    return OriginMutability.mut()


def _decl_to_origin_impl(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    files: SourceFileTable,
    import_resolved_target: Dict[DeclId, DeclId],
    fn_arg_decls: Dict[Tuple[DeclId, UInt32], DeclId],
    fn_arg_convs: Dict[DeclId, ArgConvention],
    decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    mut parametric_interior_origins: Set[OriginId],
    prelude_scope: ScopeId,
    td: DeclId,
    depth: Int,
) -> Optional[OriginId]:
    if depth > 16 or not arenas.decls.is_valid_id(td):
        return None
    var te = arenas.decls.get_entry(td).copy()
    var tk = te.kind
    if tk == DeclKind.param_decl:
        var pt = TypeId.INVALID
        if arenas.decls.has_signature(td):
            pt = arenas.decls.get_signature(td).type_id
        var m = _origin_mut_opt(arenas, pg, import_resolved_target, pt).or_else(
            OriginMutability.parametric(ParamExprId.INVALID)
        )
        return arenas.origins.intern_param_decl_ref(td, m)
    if tk == DeclKind.import_decl:
        if is_std_package_decl_fn(arenas, pg, td):
            if case .some(nc_i) = _named_origin_const_impl(arenas, te.name_sym):
                return nc_i
        return None
    if tk == DeclKind.alias_decl:
        if is_std_package_decl_fn(arenas, pg, td):
            if case .some(nc) = _named_origin_const_impl(arenas, te.name_sym):
                return nc
        if arenas.decls.has_body(td):
            if case .some(cv) = arenas.decls.get_body(td).comptime_value:
                if case .some(ov) = extract_origin_from_pvalue(
                    arenas, pg, import_resolved_target, cv
                ):
                    return ov
        # For `.mojo_source` origin aliases (e.g. `comptime CO = Origin[_mlir_origin=__mlir_attr...]()`)
        if te.source_kind == DeclOriginSource.mojo_source:
            if case .some(aref) = decl_ast_ref.find(td):
                if files.has_file(aref[0]):
                    var a_ai = files.entries[Int(aref[0].raw)].ast_idx
                    if a_ai != 0xFFFF_FFFF and Int(a_ai) < len(files.asts):
                        var a_sk = files.asts[Int(a_ai)].get_stmt(aref[1]).kind
                        if case .comptime_decl(cd_idx) = a_sk:
                            var init_e = (
                                files.asts[Int(a_ai)]
                                .get_comptime_decl(cd_idx)
                                .init_expr
                            )
                            if init_e.is_valid():
                                var ac = _OLCtx(
                                    aref[0], Int(a_ai), te.scope, te.span
                                )
                                if case .some(init_o) = _low_o_opt_impl(
                                    arenas,
                                    pg,
                                    files,
                                    import_resolved_target,
                                    fn_arg_decls,
                                    fn_arg_convs,
                                    decl_ast_ref,
                                    parametric_interior_origins,
                                    prelude_scope,
                                    ac,
                                    init_e,
                                    depth + 1,
                                ):
                                    return init_o
        # Only return a param_decl_ref for alias_decl if its type is actually an Origin type
        if arenas.decls.has_signature(td):
            var asig_t = arenas.decls.get_signature(td).type_id
            if case .some(am) = _origin_mut_opt(
                arenas, pg, import_resolved_target, asig_t
            ):
                return arenas.origins.intern_param_decl_ref(td, am)
        return None
    if tk == DeclKind.var_decl:
        return arenas.origins.intern_param_decl_ref(td, OriginMutability.mut())
    if tk == DeclKind.struct_decl and (
        pg.disable_prebuilt_packages
        or (
            len(pg.auto_import_dirs) == 0
            and len(pg.mojoc_package_populated) == 0
        )
    ):
        if case .some(nc_s) = _named_origin_const_impl(arenas, te.name_sym):
            return nc_s
    return None


def _resolve_origin_attr_member(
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
    base: ExprId,
    msym: UInt32,
    depth: Int,
) -> Tuple[Optional[OriginId], DeclId]:
    var bk_opt = _ek(files, c.ai, base)
    if not bk_opt:
        return (None, DeclId.INVALID)
    var bk = bk_opt.value()
    var st_r = ExprKind.decl_ref(StringInterner.SYM_SELF_TYPE, False)
    if bk == ExprKind.self_type_lit() or bk == st_r:
        var h = arenas.scopes.lookup_lexical(c.sc, msym)
        if len(h) == 0:
            return (None, DeclId.INVALID)
        return (
            _decl_to_origin_impl(
                arenas,
                pg,
                files,
                import_resolved_target,
                fn_arg_decls,
                fn_arg_convs,
                decl_ast_ref,
                parametric_interior_origins,
                prelude_scope,
                _uw_raw(arenas, import_resolved_target, h[0]),
                depth + 1,
            ),
            DeclId.INVALID,
        )
    var sd = DeclId.INVALID
    var sd_pspan = SliceSpan.EMPTY
    if case .decl_ref(bsym, _) = bk:
        var enc = _enclosing_fn_for_scope(arenas, c.sc)
        if enc.is_valid():
            if case .some(ad) = fn_arg_decls.find((enc, bsym)):
                var t = TypeId.INVALID
                if arenas.decls.has_signature(ad):
                    t = _canon_t(arenas, arenas.decls.get_signature(ad).type_id)
                if t.is_valid():
                    if case .ref_type(ri, _, _) = arenas.types.get(t).kind:
                        t = _canon_t(arenas, ri)
                if t.is_valid():
                    if case .struct_type(bsd, bps) = arenas.types.get(t).kind:
                        sd = _uw_raw(arenas, import_resolved_target, bsd)
                        sd_pspan = bps
            if not sd.is_valid() and bsym == StringInterner.SYM_SELF:
                var pd = arenas.decls.get_entry(enc).parent_decl
                if arenas.decls.is_valid_id(pd):
                    var pk = arenas.decls.get_entry(pd).kind
                    if pk != DeclKind.module_decl and pk != DeclKind.fn_decl:
                        sd = pd
        if not sd.is_valid() and bsym != StringInterner.SYM_SELF:
            # Check for trait-bounded type parameter `T.assoc_origin` -> Layer 5
            # `OriginNode.witness_origin(param_decl_type(T), assoc_decl, True, mut)`.
            var thits = arenas.scopes.lookup_lexical(c.sc, bsym)
            for thi in range(len(thits)):
                var td = _uw_raw(arenas, import_resolved_target, thits[thi])
                if (
                    not arenas.decls.is_valid_id(td)
                    or arenas.decls.get_entry(td).kind != DeclKind.param_decl
                    or not arenas.decls.has_signature(td)
                ):
                    continue
                var ptid = _canon_t(
                    arenas, arenas.decls.get_signature(td).type_id
                )
                if not ptid.is_valid():
                    continue
                var trait_refs = List[TraitRefId]()
                match arenas.types.get(ptid).kind:
                    case .trait_type(tref):
                        trait_refs.append(tref)
                    case .trait_intersection(tspan):
                        var tv = arenas.types.trait_ref_slice_view(tspan)
                        for ti in range(len(tv)):
                            trait_refs.append(tv[ti])
                    case _:
                        pass
                for tri in range(len(trait_refs)):
                    var tref = trait_refs[tri]
                    if not tref.is_valid() or Int(tref.raw) >= Int(
                        arenas.traits.count()
                    ):
                        continue
                    var tdecl = _uw_raw(
                        arenas,
                        import_resolved_target,
                        arenas.traits.get(tref).decl,
                    )
                    if not arenas.decls.is_valid_id(
                        tdecl
                    ) or not arenas.decls.has_signature(tdecl):
                        continue
                    var tms = arenas.decls.get_signature(tdecl).members_scope
                    if not tms.is_valid():
                        continue
                    var tmh = arenas.scopes.lookup_local(tms, msym)
                    for mhi in range(len(tmh)):
                        var assoc_d = _uw_raw(
                            arenas, import_resolved_target, tmh[mhi]
                        )
                        if (
                            arenas.decls.is_valid_id(assoc_d)
                            and arenas.decls.get_entry(assoc_d).kind
                            == DeclKind.alias_decl
                            and arenas.decls.has_signature(assoc_d)
                        ):
                            var atid = arenas.decls.get_signature(
                                assoc_d
                            ).type_id
                            if case .some(om) = _origin_mut_opt(
                                arenas, pg, import_resolved_target, atid
                            ):
                                var base_tid = arenas.types.intern(
                                    TypeKind.param_decl_type(td)
                                )
                                return (
                                    arenas.origins.intern_witness_origin(
                                        base_tid, assoc_d, True, om
                                    ),
                                    DeclId.INVALID,
                                )
        if not sd.is_valid() and bsym == StringInterner.SYM_SELF:
            var cur_sc_s = c.sc
            for _ in range(16):
                if not cur_sc_s.is_valid() or Int(cur_sc_s.raw) >= len(
                    arenas.scopes._scopes
                ):
                    break
                var sn_s = arenas.scopes.get_node(cur_sc_s)
                if arenas.decls.is_valid_id(sn_s.owner_decl):
                    var ok_s = arenas.decls.get_entry(sn_s.owner_decl).kind
                    if (
                        ok_s == DeclKind.struct_decl
                        or ok_s == DeclKind.enum_decl
                        or ok_s == DeclKind.union_decl
                        or ok_s == DeclKind.trait_decl
                    ):
                        sd = sn_s.owner_decl
                        break
                cur_sc_s = sn_s.parent
    elif case .subscript(inner_base, inner_args) = bk:
        var iav = files.asts[c.ai].view_call_args(inner_args)
        if len(iav) == 0:
            # Pointer dereference `p[].field` (e.g. `origin_of(ctx[].chain)`):
            # unwrap `Pointer[T, ...]` to its pointee struct `T` so `field_decl` resolves cleanly.
            var ptr_sd = DeclId.INVALID
            var ptr_pspan = SliceSpan.EMPTY
            if case .some(ibk) = _ek(files, c.ai, inner_base):
                if case .decl_ref(ibsym, _) = ibk:
                    var enc_s = _enclosing_fn_for_scope(arenas, c.sc)
                    if enc_s.is_valid():
                        if case .some(ad_s) = fn_arg_decls.find((enc_s, ibsym)):
                            var pt_s = TypeId.INVALID
                            if arenas.decls.has_signature(ad_s):
                                pt_s = _canon_t(
                                    arenas,
                                    arenas.decls.get_signature(ad_s).type_id,
                                )
                            if pt_s.is_valid():
                                if case .ref_type(pri_s, _, _) = (
                                    arenas.types.get(pt_s).kind
                                ):
                                    pt_s = _canon_t(arenas, pri_s)
                            if pt_s.is_valid():
                                if case .struct_type(psd_s, pps_s) = (
                                    arenas.types.get(pt_s).kind
                                ):
                                    ptr_sd = _uw_raw(
                                        arenas, import_resolved_target, psd_s
                                    )
                                    ptr_pspan = pps_s
                elif case .attr_ref(ib_base, ib_fsym, _) = ibk:
                    var ib_res = _resolve_origin_attr_member(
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
                        ib_base,
                        ib_fsym,
                        depth + 1,
                    )
                    var ib_fd = ib_res[1]
                    if arenas.decls.is_valid_id(
                        ib_fd
                    ) and arenas.decls.has_signature(ib_fd):
                        var ib_ft = _canon_t(
                            arenas, arenas.decls.get_signature(ib_fd).type_id
                        )
                        if ib_ft.is_valid():
                            if case .ref_type(ib_fri, _, _) = (
                                arenas.types.get(ib_ft).kind
                            ):
                                ib_ft = _canon_t(arenas, ib_fri)
                        if ib_ft.is_valid():
                            if case .struct_type(ib_sd, ib_ps) = (
                                arenas.types.get(ib_ft).kind
                            ):
                                ptr_sd = _uw_raw(
                                    arenas, import_resolved_target, ib_sd
                                )
                                ptr_pspan = ib_ps
            if not ptr_pspan.is_empty():
                var ptr_k = arenas.std_symbols.kind_of_decl(ptr_sd)
                if (
                    ptr_k == StdSymbolKind.pointer
                    or ptr_k == StdSymbolKind.unsafe_pointer
                    or ptr_k == StdSymbolKind.mut_pointer
                    or ptr_k == StdSymbolKind.imm_pointer
                ):
                    var ppv = arenas.types.param_slice_view(ptr_pspan)
                    for ppi in range(len(ppv)):
                        var ppe = ppv[ppi]
                        if not ppe.is_valid() or Int(ppe.raw) >= len(
                            arenas.param_exprs.nodes
                        ):
                            continue
                        var pt_elem = TypeId.INVALID
                        match arenas.param_exprs.nodes[Int(ppe.raw)]:
                            case .value(.type_val(et_p)) | .value(
                                .singleton_val(et_p)
                            ) | .type_param(et_p, _):
                                pt_elem = et_p
                            case _:
                                pass
                        if pt_elem.is_valid():
                            var pt_ec = _canon_t(arenas, pt_elem)
                            if pt_ec.is_valid():
                                if case .struct_type(esd_p, eps_p) = (
                                    arenas.types.get(pt_ec).kind
                                ):
                                    sd = _uw_raw(
                                        arenas, import_resolved_target, esd_p
                                    )
                                    sd_pspan = eps_p
                                    break
    elif case .attr_ref(inner_base, f_sym, _) = bk:
        var inner_res = _resolve_origin_attr_member(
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
            inner_base,
            f_sym,
            depth + 1,
        )
        var f_decl = inner_res[1]
        if arenas.decls.is_valid_id(f_decl) and arenas.decls.has_signature(
            f_decl
        ):
            var ft = _canon_t(
                arenas, arenas.decls.get_signature(f_decl).type_id
            )
            if ft.is_valid():
                if case .ref_type(fri, _, _) = arenas.types.get(ft).kind:
                    ft = _canon_t(arenas, fri)
            if ft.is_valid():
                if case .struct_type(fsd, fps) = arenas.types.get(ft).kind:
                    sd = _uw_raw(arenas, import_resolved_target, fsd)
                    sd_pspan = fps
    var fd = DeclId.INVALID
    if arenas.decls.is_valid_id(sd) and arenas.decls.has_signature(sd):
        if not sd_pspan.is_empty():
            var s_pds_v = arenas.decls.decl_ids_view(
                arenas.decls.get_signature(sd).param_decls
            )
            var s_pv_v = arenas.types.param_slice_view(sd_pspan)
            var s_ps_span = arenas.decls.get_param_specs(sd)
            if s_ps_span.is_empty():
                var sd_st_o = _canon_t(
                    arenas, arenas.decls.get_signature(sd).type_id
                )
                if sd_st_o.is_valid():
                    if case .type_signature(sd_ts_o) = arenas.types.get(
                        sd_st_o
                    ).kind:
                        s_ps_span = sd_ts_o
            var s_pspecs_v = arenas.types.fn_param_slice_view(s_ps_span)
            var found_pe = ParamExprId.INVALID
            var skip_leading_infer_only = False
            if (
                len(s_pv_v) < len(s_pds_v)
                and len(s_pspecs_v) == len(s_pds_v)
                and len(s_pv_v) > 0
                and s_pspecs_v[0].passing == PassingKind.infer_only
            ):
                var sp0_t = _canon_t(arenas, s_pspecs_v[0].type_id)
                var sp0_is_type = (
                    not sp0_t.is_valid() or sp0_t == arenas.types.type_type()
                )
                if not sp0_is_type and Int(sp0_t.raw) < Int(
                    arenas.types.count()
                ):
                    match arenas.types.get(sp0_t).kind:
                        case .trait_type(_) | .trait_intersection(
                            _
                        ) | .meta_type(_):
                            sp0_is_type = True
                        case _:
                            pass
                if not sp0_is_type:
                    var pv0 = s_pv_v[0]
                    if pv0.is_valid() and Int(pv0.raw) < len(
                        arenas.param_exprs.nodes
                    ):
                        match arenas.param_exprs.nodes[Int(pv0.raw)]:
                            case .value(.type_val(_)) | .type_param(_, _):
                                skip_leading_infer_only = True
                            case _:
                                pass
            if skip_leading_infer_only:
                var pv_idx = 0
                for spi in range(len(s_pds_v)):
                    if s_pspecs_v[spi].passing == PassingKind.infer_only:
                        continue
                    if pv_idx >= len(s_pv_v):
                        break
                    var spdi = s_pds_v[spi]
                    if (
                        arenas.decls.is_valid_id(spdi)
                        and arenas.decls.get_entry(spdi).name_sym == msym
                    ):
                        found_pe = s_pv_v[pv_idx]
                        break
                    pv_idx += 1
            if not found_pe.is_valid():
                var s_n = min(len(s_pds_v), len(s_pv_v))
                for spi in range(s_n):
                    var spdi = s_pds_v[spi]
                    if (
                        arenas.decls.is_valid_id(spdi)
                        and arenas.decls.get_entry(spdi).name_sym == msym
                    ):
                        found_pe = s_pv_v[spi]
                        break
            if not found_pe.is_valid() and len(s_pspecs_v) > 0:
                var s_ns = min(len(s_pspecs_v), len(s_pv_v))
                for spi in range(s_ns):
                    if s_pspecs_v[spi].name_sym == msym:
                        found_pe = s_pv_v[spi]
                        break
            if found_pe.is_valid() and Int(found_pe.raw) < len(
                arenas.param_exprs.nodes
            ):
                var f_cur = found_pe
                var f_hops = 0
                while (
                    f_hops < 4
                    and f_cur.is_valid()
                    and Int(f_cur.raw) < len(arenas.param_exprs.nodes)
                ):
                    f_hops += 1
                    var f_nk = arenas.param_exprs.nodes[Int(f_cur.raw)]
                    if case .upcast(fu, _) = f_nk:
                        f_cur = fu
                    elif case .downcast(fu, _) = f_nk:
                        f_cur = fu
                    elif case .value(.symbolic_param_expr(fu)) = f_nk:
                        f_cur = fu
                    else:
                        break
                if f_cur.is_valid() and Int(f_cur.raw) < len(
                    arenas.param_exprs.nodes
                ):
                    match arenas.param_exprs.nodes[Int(f_cur.raw)]:
                        case .value(fpv):
                            if case .some(fov) = extract_origin_from_pvalue(
                                arenas, pg, import_resolved_target, fpv
                            ):
                                return (fov, DeclId.INVALID)
                            if case .type_val(ftv) = fpv:
                                if case .some(fov_t) = _origin_id_from_type_opt(
                                    arenas, pg, import_resolved_target, ftv
                                ):
                                    return (fov_t, DeclId.INVALID)
                            elif case .struct_val(fst_tid, _) = fpv:
                                if case .some(fov_s) = _origin_id_from_type_opt(
                                    arenas, pg, import_resolved_target, fst_tid
                                ):
                                    return (fov_s, DeclId.INVALID)
                            elif case .ellipsis_val() = fpv:
                                var ell_mut = OriginMutability.parametric(
                                    ParamExprId.INVALID
                                )
                                if len(s_pv_v) > 0 and len(s_pds_v) > 0:
                                    for emi in range(
                                        min(len(s_pds_v), len(s_pv_v))
                                    ):
                                        var em_d = s_pds_v[emi]
                                        if (
                                            arenas.decls.is_valid_id(em_d)
                                            and arenas.decls.get_entry(
                                                em_d
                                            ).name_sym
                                            == StringInterner.SYM_MUT
                                        ):
                                            var em_pe = s_pv_v[emi]
                                            if em_pe.is_valid() and Int(
                                                em_pe.raw
                                            ) < len(arenas.param_exprs.nodes):
                                                if case .value(
                                                    .bool_val(em_b)
                                                ) = arenas.param_exprs.nodes[
                                                    Int(em_pe.raw)
                                                ]:
                                                    ell_mut = (
                                                        OriginMutability.mut() if em_b else OriginMutability.imm()
                                                    )
                                            break
                                if (
                                    ell_mut == OriginMutability.mut()
                                    or ell_mut == OriginMutability.imm()
                                ):
                                    var orig_pd_e = DeclId.INVALID
                                    for eoi in range(len(s_pds_v)):
                                        if (
                                            arenas.decls.is_valid_id(
                                                s_pds_v[eoi]
                                            )
                                            and arenas.decls.get_entry(
                                                s_pds_v[eoi]
                                            ).name_sym
                                            == msym
                                        ):
                                            orig_pd_e = s_pds_v[eoi]
                                            break
                                    if arenas.decls.is_valid_id(orig_pd_e):
                                        return (
                                            arenas.origins.intern_param_decl_ref(
                                                orig_pd_e, ell_mut
                                            ),
                                            DeclId.INVALID,
                                        )
                                    return (
                                        arenas.origins.intern_untracked_origin(
                                            ell_mut
                                        ),
                                        DeclId.INVALID,
                                    )
                        case .type_param(ftp_t, _):
                            if case .some(fov_tp) = _origin_id_from_type_opt(
                                arenas, pg, import_resolved_target, ftp_t
                            ):
                                return (fov_tp, DeclId.INVALID)
                        case .param_decl_ref(f_pd_r, _):
                            var f_pd = _uw_raw(
                                arenas, import_resolved_target, f_pd_r
                            )
                            if arenas.decls.is_valid_id(f_pd):
                                if case .some(fov_d) = _decl_to_origin_impl(
                                    arenas,
                                    pg,
                                    files,
                                    import_resolved_target,
                                    fn_arg_decls,
                                    fn_arg_convs,
                                    decl_ast_ref,
                                    parametric_interior_origins,
                                    prelude_scope,
                                    f_pd,
                                    depth + 1,
                                ):
                                    return (fov_d, DeclId.INVALID)
                        case .param_index_ref(f_pi_d, f_pi_i, f_pi_t):
                            var m_pi = _origin_mut_opt(
                                arenas, pg, import_resolved_target, f_pi_t
                            ).or_else(
                                OriginMutability.parametric(ParamExprId.INVALID)
                            )
                            if (
                                m_pi != OriginMutability.mut()
                                and m_pi != OriginMutability.imm()
                                and len(s_pv_v) > 0
                                and len(s_pds_v) > 0
                            ):
                                for smi in range(
                                    min(len(s_pds_v), len(s_pv_v))
                                ):
                                    var sm_d = s_pds_v[smi]
                                    if (
                                        arenas.decls.is_valid_id(sm_d)
                                        and arenas.decls.get_entry(
                                            sm_d
                                        ).name_sym
                                        == StringInterner.SYM_MUT
                                    ):
                                        var sm_pe = s_pv_v[smi]
                                        if sm_pe.is_valid() and Int(
                                            sm_pe.raw
                                        ) < len(arenas.param_exprs.nodes):
                                            if case .value(.bool_val(sm_b)) = (
                                                arenas.param_exprs.nodes[
                                                    Int(sm_pe.raw)
                                                ]
                                            ):
                                                m_pi = (
                                                    OriginMutability.mut() if sm_b else OriginMutability.imm()
                                                )
                                        break
                            return (
                                arenas.origins.intern_param_index_ref(
                                    f_pi_d, f_pi_i, m_pi
                                ),
                                DeclId.INVALID,
                            )
                        case _:
                            pass
        var bms = arenas.decls.get_signature(sd).members_scope
        if bms.is_valid():
            var mh = arenas.scopes.lookup_local(bms, msym)
            for i in range(len(mh)):
                var md = _uw_raw(arenas, import_resolved_target, mh[i])
                if not arenas.decls.is_valid_id(md):
                    continue
                var mk = arenas.decls.get_entry(md).kind
                if mk == DeclKind.param_decl or mk == DeclKind.alias_decl:
                    return (
                        _decl_to_origin_impl(
                            arenas,
                            pg,
                            files,
                            import_resolved_target,
                            fn_arg_decls,
                            fn_arg_convs,
                            decl_ast_ref,
                            parametric_interior_origins,
                            prelude_scope,
                            md,
                            depth + 1,
                        ),
                        DeclId.INVALID,
                    )
                if mk == DeclKind.field_decl:
                    fd = md
    return (None, fd)


def _low_o_args_impl(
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
    args_span: SliceSpan,
    depth: Int,
) -> OriginId:
    var av = files.asts[c.ai].view_call_args(args_span)
    var n = len(av)
    if n == 0:
        return arenas.origins.intern_untracked_origin(OriginMutability.imm())
    var es = List[ExprId](capacity=n)
    for i in range(n):
        es.append(av[i].value)
    var oids = List[OriginId](capacity=n)
    for i in range(n):
        oids.append(
            _low_o_impl(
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
                es[i],
                depth + 1,
            )
        )
    return intern_origin_union_poc(
        arenas.origins, arenas.param_exprs, arenas.types, oids
    )


def _is_std_address_space_type(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
) -> Bool:
    var tc = _canon_t(arenas, tid)
    if not tc.is_valid():
        return False
    if case .struct_type(sd_r, _) = arenas.types.get(tc).kind:
        var sd = _uw_raw(arenas, import_resolved_target, sd_r)
        return arenas.std_symbols.is_kind(sd, StdSymbolKind.address_space)
    return False


def _is_address_space_expr_for_ref(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    files: SourceFileTable,
    import_resolved_target: Dict[DeclId, DeclId],
    prelude_scope: ScopeId,
    c: _OLCtx,
    expr_id: ExprId,
) -> Bool:
    """Returns `True` if `expr_id` is a `std.AddressSpace` expression in the
    2nd slot of `ref[origin, address_space]` (e.g. `Self.address_space`,
    `AddressSpace.GENERIC`, or an `AddressSpace`-typed parameter)."""
    var ek_opt = _ek(files, c.ai, expr_id)
    if not ek_opt:
        return False
    match ek_opt.value():
        case .decl_ref(sym, _):
            var h = _lookup_scope_chain_then_prelude(
                arenas, c.sc, prelude_scope, sym
            )
            if len(h) > 0:
                var td = _uw_raw(arenas, import_resolved_target, h[0])
                if arenas.decls.is_valid_id(td) and arenas.decls.has_signature(
                    td
                ):
                    if _is_std_address_space_type(
                        arenas,
                        pg,
                        import_resolved_target,
                        arenas.decls.get_signature(td).type_id,
                    ):
                        return True
        case .attr_ref(base, msym, _):
            var bk_opt = _ek(files, c.ai, base)
            if not bk_opt:
                return False
            var bk = bk_opt.value()
            var st_r = ExprKind.decl_ref(StringInterner.SYM_SELF_TYPE, False)
            if bk == ExprKind.self_type_lit() or bk == st_r:
                var h = arenas.scopes.lookup_lexical(c.sc, msym)
                if len(h) > 0:
                    var md = _uw_raw(arenas, import_resolved_target, h[0])
                    if arenas.decls.is_valid_id(
                        md
                    ) and arenas.decls.has_signature(md):
                        if _is_std_address_space_type(
                            arenas,
                            pg,
                            import_resolved_target,
                            arenas.decls.get_signature(md).type_id,
                        ):
                            return True
            elif case .decl_ref(bsym, _) = bk:
                var bh = _lookup_scope_chain_then_prelude(
                    arenas, c.sc, prelude_scope, bsym
                )
                if len(bh) > 0:
                    var btd = _uw_raw(arenas, import_resolved_target, bh[0])
                    if arenas.std_symbols.is_kind(
                        btd, StdSymbolKind.address_space
                    ):
                        return True
        case _:
            pass
    return False


def _low_o_opt_impl(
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
    depth: Int,
) -> Optional[OriginId]:
    if depth > 16 or not expr_id.is_valid():
        return None
    if case .some(mlir_o) = _extract_mlir_origin_attr(
        arenas, files, c.ai, expr_id
    ):
        return mlir_o
    var rk_opt = _ek(files, c.ai, expr_id)
    if not rk_opt:
        return None
    var rk = rk_opt.value()
    if case .discard_lit() = rk:
        return arenas.origins.intern_untracked_origin(
            OriginMutability.parametric(ParamExprId.INVALID)
        )
    if case .decl_ref(sym, _) = rk:
        var enc = _enclosing_fn_for_scope(arenas, c.sc)
        if enc.is_valid():
            if case .some(ad) = fn_arg_decls.find((enc, sym)):
                var ac = fn_arg_convs.find(ad).or_else(ArgConvention.imm)
                if ac == ArgConvention.ref_arg and arenas.decls.has_signature(
                    ad
                ):
                    var t = _canon_t(
                        arenas, arenas.decls.get_signature(ad).type_id
                    )
                    if t.is_valid():
                        if case .ref_type(_, ro, _) = arenas.types.get(t).kind:
                            if ro.is_valid():
                                var st_ro = arenas.origins.strip_mut_cast(ro)
                                if case .untracked_origin(_) = (
                                    arenas.origins.get(st_ro)
                                ):
                                    pass
                                else:
                                    return ro
                var m = OriginMutability.imm()
                if ac == ArgConvention.ref_arg:
                    m = OriginMutability.parametric(ParamExprId.INVALID)
                elif ac != ArgConvention.imm:
                    m = OriginMutability.mut()
                return arenas.origins.intern_param_decl_ref(ad, m)
        # Scope-first lookup: NEVER intercept user-declared symbols with stdlib origin fallbacks!
        var h = _lookup_scope_chain_then_prelude(
            arenas, c.sc, prelude_scope, sym
        )
        if len(h) > 0:
            var td = _uw_raw(arenas, import_resolved_target, h[0])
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
        # Unresolved fallback ONLY when symbol is not declared in lexical scope or prelude
        if case .some(nc) = _named_origin_const_impl(arenas, sym):
            return nc
        return None
    if case .tuple_lit(tup_span) = rk:
        var tev = files.asts[c.ai].view_expr_ids(tup_span)
        var tn = len(tev)
        if tn == 0:
            return None
        var es_t = List[ExprId](capacity=tn)
        for i in range(tn):
            es_t.append(tev[i])
        if tn == 2 and _is_address_space_expr_for_ref(
            arenas, pg, files, import_resolved_target, prelude_scope, c, es_t[1]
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
                es_t[0],
                depth + 1,
            )
        var oids_t = List[OriginId](capacity=tn)
        for i in range(tn):
            if case .some(eo_t) = _low_o_opt_impl(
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
                es_t[i],
                depth + 1,
            ):
                oids_t.append(eo_t)
            else:
                return None
        return intern_origin_union_poc(
            arenas.origins, arenas.param_exprs, arenas.types, oids_t
        )
    if case .magic_call(mk, args_span) = rk:
        if mk == AstMagicKind.magic_origin_of:
            return _low_o_args_impl(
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
                args_span,
                depth,
            )
        return None
    if case .attr_ref(base, msym, _) = rk:
        if msym == StringInterner.SYM_SUBTREE_UNDER:
            return arenas.origins.intern_subtree(
                _low_o_impl(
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
                    base,
                    depth + 1,
                )
            )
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
            base,
            msym,
            depth,
        )
        if mres[0]:
            return mres[0].value()
        var bo = _low_o_impl(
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
            base,
            depth + 1,
        )
        try:
            return arenas.origins.intern_field(bo, msym, mres[1])
        except:
            return bo
    if case .subscript(base, args_span) = rk:
        var av = files.asts[c.ai].view_call_args(args_span)
        var bk_opt = _ek(files, c.ai, base)
        if not bk_opt:
            return None
        if len(av) == 0:
            # Pointer/ref dereference `p[]` inside `origin_of(p[].field)`:
            # resolve `p.origin` so `origin_of(ctx[].chain)` tracks `ctx`'s origin.
            var deref_res = _resolve_origin_attr_member(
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
                base,
                StringInterner.SYM_ORIGIN,
                depth + 1,
            )
            if deref_res[0]:
                return deref_res[0].value()
            return None
        if not av[0].value.is_valid():
            return None
        var a0 = av[0].value
        var bk = bk_opt.value()
        if case .attr_ref(ob, msym, _) = bk:
            if (
                msym == StringInterner.SYM_GET_OWNED_INTERIOR
                or msym == StringInterner.SYM_INTERIOR_ORIGIN_UNDER
            ):
                var is_int = msym == StringInterner.SYM_GET_OWNED_INTERIOR
                var bo = _low_o_impl(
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
                    ob if is_int else a0,
                    depth + 1,
                )
                if arenas.origins._origin_is_subtree_for_field(bo):
                    return bo
                var sl = Optional[String](String("element"))
                if is_int:
                    sl = _extract_string_lit(
                        files.asts[c.ai], a0, arenas.interner
                    )
                else:
                    # Resolve the real tag string from the target/enclosing struct's
                    # `_InteriorOrigin` alias AST (e.g. `"bytes"` on `String`, `"element"` on `List`).
                    var int_alias_d = DeclId.INVALID
                    var ob_k_opt = _ek(files, c.ai, ob)
                    if ob_k_opt:
                        var ob_k = ob_k_opt.value()
                        var st_ref_i = ExprKind.decl_ref(
                            StringInterner.SYM_SELF_TYPE, False
                        )
                        if ob_k == ExprKind.self_type_lit() or ob_k == st_ref_i:
                            var ih_self = arenas.scopes.lookup_lexical(
                                c.sc, msym
                            )
                            if len(ih_self) > 0:
                                int_alias_d = _uw_raw(
                                    arenas, import_resolved_target, ih_self[0]
                                )
                        elif case .decl_ref(ob_sym, _) = ob_k:
                            var ob_hits = _lookup_scope_chain_then_prelude(
                                arenas, c.sc, prelude_scope, ob_sym
                            )
                            if len(ob_hits) > 0:
                                var ob_td = _uw_raw(
                                    arenas, import_resolved_target, ob_hits[0]
                                )
                                if arenas.decls.is_valid_id(
                                    ob_td
                                ) and arenas.decls.has_signature(ob_td):
                                    var ob_ms = arenas.decls.get_signature(
                                        ob_td
                                    ).members_scope
                                    if ob_ms.is_valid():
                                        var ih_m = arenas.scopes.lookup_local(
                                            ob_ms, msym
                                        )
                                        if len(ih_m) > 0:
                                            int_alias_d = _uw_raw(
                                                arenas,
                                                import_resolved_target,
                                                ih_m[0],
                                            )
                    if arenas.decls.is_valid_id(int_alias_d):
                        if case .some(aref_i) = decl_ast_ref.find(int_alias_d):
                            if files.has_file(aref_i[0]):
                                var ia_ai = files.entries[
                                    Int(aref_i[0].raw)
                                ].ast_idx
                                if ia_ai != 0xFFFF_FFFF and Int(ia_ai) < len(
                                    files.asts
                                ):
                                    if case .comptime_decl(icd_i) = (
                                        files.asts[Int(ia_ai)]
                                        .get_stmt(aref_i[1])
                                        .kind
                                    ):
                                        var i_init = (
                                            files.asts[Int(ia_ai)]
                                            .get_comptime_decl(icd_i)
                                            .init_expr
                                        )
                                        if case .some(
                                            .subscript(_, i_args_sp)
                                        ) = _ek(files, Int(ia_ai), i_init):
                                            var i_av = files.asts[
                                                Int(ia_ai)
                                            ].view_call_args(i_args_sp)
                                            if len(i_av) > 0:
                                                if case .some(i_tag) = (
                                                    _extract_string_lit(
                                                        files.asts[Int(ia_ai)],
                                                        i_av[0].value,
                                                        arenas.interner,
                                                    )
                                                ):
                                                    sl = Optional[String](i_tag)
                var tn = String("")
                if sl:
                    tn = sl.value()
                else:
                    var a0u = files.asts[c.ai].unwrap_parens(a0)
                    if a0u.is_valid():
                        var a0k = files.asts[c.ai].get_expr(a0u).kind
                        if case .decl_ref(asym, _) = a0k:
                            tn = (
                                "<parametric:sym:"
                                + String(arenas.interner.resolve_ref(asym))
                                + ">"
                            )
                    if tn.byte_length() == 0:
                        tn = "<parametric:" + String(a0.raw) + ">"
                var ts = arenas.interner.intern(tn)
                try:
                    var oid = arenas.origins.intern_interior(bo, ts)
                    if not sl:
                        parametric_interior_origins.add(oid)
                    return oid
                except:
                    return bo
            elif msym == StringInterner.SYM_GET_ELEMENT:
                var bo = _low_o_impl(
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
                    ob,
                    depth + 1,
                )
                if arenas.origins._origin_is_subtree_for_field(bo):
                    return bo
                var idx_pe = _lower_element_index_pe_bridge(
                    arenas,
                    pg,
                    files,
                    import_resolved_target,
                    prelude_scope,
                    c,
                    a0,
                )
                if idx_pe.is_valid():
                    try:
                        return arenas.origins.intern_element(bo, idx_pe)
                    except:
                        return bo
                return bo
        elif case .decl_ref(dsym, _) = bk:
            if dsym == StringInterner.SYM_MLIR_ATTR:
                var ma_txt = String("")
                var dyn_args = List[ExprId]()
                for ai_m in range(len(av)):
                    var ae_m = av[ai_m].value
                    var ae_mk = _ek(files, c.ai, ae_m)
                    if not ae_mk:
                        continue
                    match ae_mk.value():
                        case .string_lit(sp_m, _):
                            var sv_m = files.asts[c.ai].view_syms(sp_m)
                            for si_m in range(len(sv_m)):
                                ma_txt += String(
                                    arenas.interner.resolve_ref(sv_m[si_m])
                                )
                        case .decl_ref(ms_m, is_esc_m):
                            if is_esc_m:
                                ma_txt += String(
                                    arenas.interner.resolve_ref(ms_m)
                                )
                            else:
                                dyn_args.append(ae_m)
                        case _:
                            dyn_args.append(ae_m)
                if "#lit.origin.element<" in ma_txt and len(dyn_args) >= 2:
                    var bo_m = _low_o_impl(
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
                        dyn_args[0],
                        depth + 1,
                    )
                    if arenas.origins._origin_is_subtree_for_field(bo_m):
                        return bo_m
                    var idx_m = _lower_element_index_pe_bridge(
                        arenas,
                        pg,
                        files,
                        import_resolved_target,
                        prelude_scope,
                        c,
                        dyn_args[1],
                    )
                    if idx_m.is_valid():
                        try:
                            return arenas.origins.intern_element(bo_m, idx_m)
                        except:
                            return bo_m
                    return bo_m
            var dk = StdSymbols.classify_sym(dsym, arenas.interner)[0]
            var dh = _lookup_scope_chain_then_prelude(
                arenas, c.sc, prelude_scope, dsym
            )
            if len(dh) > 0:
                var dd = _uw_raw(arenas, import_resolved_target, dh[0])
                dk = arenas.std_symbols.kind_of_decl(dd)
            if dk == StdSymbolKind.any_origin:
                return arenas.origins.intern_any_origin(
                    _mut_from_expr(
                        arenas,
                        pg,
                        files,
                        import_resolved_target,
                        prelude_scope,
                        c,
                        a0,
                    )
                )
            if dk == StdSymbolKind.untracked_origin:
                return arenas.origins.intern_untracked_origin(
                    _mut_from_expr(
                        arenas,
                        pg,
                        files,
                        import_resolved_target,
                        prelude_scope,
                        c,
                        a0,
                    )
                )
            if dk == StdSymbolKind.origin:
                for ai_i in range(len(av)):
                    var kw = av[ai_i].keyword_sym
                    if kw == StringInterner.SYM_MLIR_ORIGIN:
                        if case .some(mo) = _extract_mlir_origin_attr(
                            arenas, files, c.ai, av[ai_i].value
                        ):
                            return mo
                        if case .some(mo2) = _low_o_opt_impl(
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
                            av[ai_i].value,
                            depth + 1,
                        ):
                            return mo2
        return None
    if case .call(callee, args_span) = rk:
        var ck_opt = _ek(files, c.ai, callee)
        if not ck_opt:
            return None
        var ck = ck_opt.value()
        if case .decl_ref(csym, _) = ck:
            if (
                csym == StringInterner.SYM_ORIGIN_OF
                or csym == StringInterner.SYM_DUNDER_ORIGIN_OF
            ):
                return _low_o_args_impl(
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
                    args_span,
                    depth,
                )
            var av = files.asts[c.ai].view_call_args(args_span)
            var ck_std = StdSymbols.classify_sym(csym, arenas.interner)[0]
            if len(av) > 0 and (
                ck_std == StdSymbolKind.imm_origin
                or ck_std == StdSymbolKind.mut_origin
            ):
                var ch = _lookup_scope_chain_then_prelude(
                    arenas, c.sc, prelude_scope, csym
                )
                if len(ch) > 0:
                    var cd = _uw_raw(arenas, import_resolved_target, ch[0])
                    ck_std = arenas.std_symbols.kind_of_decl(cd)
                if (
                    ck_std == StdSymbolKind.imm_origin
                    or ck_std == StdSymbolKind.mut_origin
                ):
                    var m = (
                        OriginMutability.mut() if ck_std
                        == StdSymbolKind.mut_origin else OriginMutability.imm()
                    )
                    return arenas.origins.intern_mut_cast(
                        _low_o_impl(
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
                            av[0].value,
                            depth + 1,
                        ),
                        m,
                    )
        elif case .subscript(sb, sargs) = ck:
            if case .some(.attr_ref(ob, msym, _)) = _ek(files, c.ai, sb):
                if msym == StringInterner.SYM_UNSAFE_MUT_CAST:
                    var sav = files.asts[c.ai].view_call_args(sargs)
                    var me = sav[0].value if len(sav) > 0 else ExprId.INVALID
                    return arenas.origins.intern_mut_cast(
                        _low_o_impl(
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
                            ob,
                            depth + 1,
                        ),
                        _mut_from_expr(
                            arenas,
                            pg,
                            files,
                            import_resolved_target,
                            prelude_scope,
                            c,
                            me,
                        ),
                    )
            # `Origin[_mlir_origin=__mlir_attr.`#lit.comptime.origin : !lit.origin<false>`]()`
            elif case .some(.decl_ref(sbsym, _)) = _ek(files, c.ai, sb):
                if (
                    StdSymbols.classify_sym(sbsym, arenas.interner)[0]
                    == StdSymbolKind.origin
                ):
                    var is_std_orig = True
                    var sh = _lookup_scope_chain_then_prelude(
                        arenas, c.sc, prelude_scope, sbsym
                    )
                    if len(sh) > 0:
                        var sd = _uw_raw(arenas, import_resolved_target, sh[0])
                        is_std_orig = arenas.std_symbols.is_kind(
                            sd, StdSymbolKind.origin
                        )
                    if is_std_orig:
                        var sav = files.asts[c.ai].view_call_args(sargs)
                        for si in range(len(sav)):
                            var kw = sav[si].keyword_sym
                            if kw == StringInterner.SYM_MLIR_ORIGIN:
                                if case .some(mo) = _extract_mlir_origin_attr(
                                    arenas, files, c.ai, sav[si].value
                                ):
                                    return mo
                                if case .some(mo2) = _low_o_opt_impl(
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
                                    sav[si].value,
                                    depth + 1,
                                ):
                                    return mo2
    return None


def _low_o_impl(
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
    depth: Int,
) -> OriginId:
    if not expr_id.is_valid():
        return arenas.origins.intern_untracked_origin(OriginMutability.imm())
    if _is_address_space_expr_for_ref(
        arenas, pg, files, import_resolved_target, prelude_scope, c, expr_id
    ):
        return arenas.origins.intern_untracked_origin(OriginMutability.imm())
    if case .some(r) = _low_o_opt_impl(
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
        expr_id,
        depth,
    ):
        return r
    return arenas.origins.intern_untracked_origin(OriginMutability.mut())


def _collect_origin_expr_syms(
    files: SourceFileTable,
    ai: Int,
    expr_id: ExprId,
    mut out_syms: List[UInt32],
    depth: Int = 0,
):
    """Collects all identifier symbols referenced inside an origin AST expression.
    """
    if depth > 6 or not expr_id.is_valid() or ai < 0 or ai >= len(files.asts):
        return
    var u = files.asts[ai].unwrap_parens(expr_id)
    if not u.is_valid():
        return
    var kind = files.asts[ai].get_expr(u).kind
    if case .decl_ref(sym_r, _) = kind:
        out_syms.append(sym_r)
    elif case .attr_ref(b_r, msym_r, _) = kind:
        if msym_r != 0:
            out_syms.append(msym_r)
        _collect_origin_expr_syms(files, ai, b_r, out_syms, depth + 1)
    elif case .subscript(b_r, sp_r) = kind:
        _collect_origin_expr_syms(files, ai, b_r, out_syms, depth + 1)
        var av = files.asts[ai].view_call_args(sp_r)
        for i in range(len(av)):
            _collect_origin_expr_syms(
                files, ai, av[i].value, out_syms, depth + 1
            )
    elif case .call(c_r, sp_r) = kind:
        _collect_origin_expr_syms(files, ai, c_r, out_syms, depth + 1)
        var av = files.asts[ai].view_call_args(sp_r)
        for i in range(len(av)):
            _collect_origin_expr_syms(
                files, ai, av[i].value, out_syms, depth + 1
            )
    elif case .magic_call(_, sp_r) = kind:
        var av = files.asts[ai].view_call_args(sp_r)
        for i in range(len(av)):
            _collect_origin_expr_syms(
                files, ai, av[i].value, out_syms, depth + 1
            )


def _try_lower_origin_pe_impl(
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
    cur: ExprId,
) -> Optional[ParamExprId]:
    var k = files.asts[c.ai].get_expr(cur).kind
    var eq_b = ExprId.INVALID
    var eq_a = SliceSpan.EMPTY
    if case .subscript(base, args_span) = k:
        eq_b = base
        eq_a = args_span
    elif case .call(callee, _) = k:
        if case .some(.subscript(sb, sargs)) = _ek(files, c.ai, callee):
            eq_b = sb
            eq_a = sargs
    if eq_b.is_valid():
        if case .some(.attr_ref(ob, msym, _)) = _ek(files, c.ai, eq_b):
            if (
                msym == StringInterner.SYM_EQUALS_LOWER
                or msym == StringInterner.SYM_CONTAINS_LOWER
            ):
                if case .some(lo) = _low_o_opt_impl(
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
                    ob,
                    0,
                ):
                    var lo_is_origin = True
                    if lo.is_valid() and Int(lo.raw) < Int(
                        arenas.origins.count()
                    ):
                        if case .param_decl_ref(lo_pd, _) = arenas.origins.get(
                            lo
                        ):
                            if arenas.decls.is_valid_id(
                                lo_pd
                            ) and arenas.decls.has_signature(lo_pd):
                                var lo_pt = arenas.decls.get_signature(
                                    lo_pd
                                ).type_id
                                if lo_pt.is_valid() and not _origin_mut_opt(
                                    arenas, pg, import_resolved_target, lo_pt
                                ):
                                    lo_is_origin = False
                    var av = files.asts[c.ai].view_call_args(eq_a)
                    if lo_is_origin and len(av) > 0:
                        if case .some(ro_raw) = _low_o_opt_impl(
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
                            av[0].value,
                            0,
                        ):
                            var ro_is_origin = True
                            if ro_raw.is_valid() and Int(ro_raw.raw) < Int(
                                arenas.origins.count()
                            ):
                                if case .param_decl_ref(
                                    ro_pd, _
                                ) = arenas.origins.get(ro_raw):
                                    if arenas.decls.is_valid_id(
                                        ro_pd
                                    ) and arenas.decls.has_signature(ro_pd):
                                        var ro_pt = arenas.decls.get_signature(
                                            ro_pd
                                        ).type_id
                                        if (
                                            ro_pt.is_valid()
                                            and not _origin_mut_opt(
                                                arenas,
                                                pg,
                                                import_resolved_target,
                                                ro_pt,
                                            )
                                        ):
                                            ro_is_origin = False
                            if ro_is_origin:
                                var ro = ro_raw
                                if msym == StringInterner.SYM_CONTAINS_LOWER:
                                    ro = intern_origin_union_poc(
                                        arenas.origins,
                                        arenas.param_exprs,
                                        arenas.types,
                                        [lo, ro],
                                    )
                                return arenas.param_exprs.intern(
                                    ParamExprNode.origin_eq(lo, ro)
                                )
    if case .some(oid) = _low_o_opt_impl(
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
        cur,
        0,
    ):
        return _pe_orig(arenas, oid)
    return None
