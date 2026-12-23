"""Phase 5 Layer 1: `__enum` and `__union` declaration & payload validation
(`08-value-semantics-and-lifetimes.md` §4.1).
"""

from std.collections import (
    List,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import EvalContext
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
    TypeConvention,
)
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileId,
    FileSpan,
    ParamExprId,
    SliceSpan,
    StmtId,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    unwrap_import_decl_cached,
)
from mo_check.sema.infer_core import (
    Phase3Summary,
    p3_expr_key,
)
from mo_check.sema.phase5_seal import (
    Phase5SealedData,
    lookup_std_trait_type_const,
    query_trait_conformance_const,
)
from mo_check.syntax.ast import (
    AstBinaryOp,
    FileAstArena,
)
from .lifecycle import (
    _trait_ref_has_std_bit,
    evaluate_is_deinitable,
    fn_decl_is_move_or_copy_ctor,
    is_trivial_register_passable,
)
from .origin_utils import (
    format_type_short,
    is_register_passable,
)


def _canon_tid_st(dm: DeclMaterializer, tid: TypeId) -> TypeId:
    var nt = Int(dm.arenas.types.count())
    if not tid.is_valid() or Int(tid.raw) >= nt:
        return TypeId.INVALID
    var ct = dm.arenas.types.resolve_canonical(tid)
    return ct if ct.is_valid() and Int(ct.raw) < nt else TypeId.INVALID


def _find_fieldwise_init_decorator(
    dm: DeclMaterializer, ast: FileAstArena, decs_span: SliceSpan
) -> FileSpan:
    var dv = ast.view_expr_ids(decs_span)
    for i in range(len(dv)):
        var de = ast.unwrap_parens(dv[i])
        if not de.is_valid():
            continue
        var dn = ast.get_expr(de)
        match dn.kind:
            case .decl_ref(sym, _):
                if dm.arenas.interner.resolve_ref(sym) == "fieldwise_init":
                    return dn.span
            case .call(callee, _):
                var cu = ast.unwrap_parens(callee)
                if cu.is_valid():
                    if case .decl_ref(sym, _) = ast.get_expr(cu).kind:
                        if (
                            dm.arenas.interner.resolve_ref(sym)
                            == "fieldwise_init"
                        ):
                            return dn.span
            case _:
                pass
    return FileSpan.INVALID


def _is_reserved_union_case_name(nm: String) -> Bool:
    return (
        nm == "__init__"
        or nm == "__deinit__"
        or nm == "__del__"
        or nm == "__copyinit__"
        or nm == "__moveinit__"
        or nm == "__unsafe_is_trivially_deinitable"
        or nm == "__unsafe_is_trivially_movable"
        or nm == "__unsafe_is_trivially_copyable"
        or nm == "is_trivially_deinitable"
        or nm == "is_trivially_movable"
        or nm == "is_trivially_copyable"
    )


def _union_has_custom_override(
    dm: DeclMaterializer, ud: DeclId, kind_idx: Int
) -> Bool:
    """`kind_idx`: 0 = `__deinit__`, 1 = move ctor, 2 = copy ctor."""
    if not dm.arenas.decls.is_valid_id(ud) or not dm.arenas.decls.has_body(ud):
        return False
    var chv = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_body(ud).child_decls
    )
    for i in range(len(chv)):
        var cd = chv[i]
        if not dm.arenas.decls.is_valid_id(cd):
            continue
        var ce = dm.arenas.decls.get_entry(cd).copy()
        if ce.kind != DeclKind.fn_decl:
            continue
        var nm = String(dm.arenas.interner.resolve_ref(ce.name_sym))
        if kind_idx == 0:
            if nm == "__deinit__" or nm == "__del__":
                return True
        elif kind_idx == 1:
            if fn_decl_is_move_or_copy_ctor(dm, ud, cd, is_copy=False):
                return True
        elif kind_idx == 2:
            if fn_decl_is_move_or_copy_ctor(dm, ud, cd, is_copy=True):
                return True
    return False


def _trait_ref_matches_or_implies_std(
    dm: DeclMaterializer, tref: TraitRefId, trait_bit: UInt64
) -> Bool:
    if not tref.is_valid() or Int(tref.raw) >= Int(dm.arenas.traits.count()):
        return False
    if _trait_ref_has_std_bit(dm, tref, trait_bit):
        return True
    var ancs = dm.arenas.traits.snapshot_canonical_ancestors(tref)
    for ai in range(len(ancs)):
        if ancs[ai].is_valid() and Int(ancs[ai].raw) < Int(
            dm.arenas.traits.count()
        ):
            if _trait_ref_has_std_bit(dm, ancs[ai], trait_bit):
                return True
    return False


def _union_unconditionally_conforms_std(
    dm: DeclMaterializer, ud: DeclId, trait_bit: UInt64
) -> Bool:
    """True if `__union` `ud` has an unconditional, non-negated conformance to stdlib `trait_bit`.
    """
    var has_neg = False
    var has_uncond = False
    var cids = dm.arenas.conformances.conformances_for_target(ud)
    for i in range(len(cids)):
        var rec = dm.arenas.conformances.get(cids[i]).copy()
        if rec.is_erroneous:
            continue
        if _trait_ref_matches_or_implies_std(dm, rec.spec.trait_ref, trait_bit):
            if rec.spec.is_negated:
                has_neg = True
            elif not rec.spec.condition.is_valid():
                has_uncond = True
    if dm.arenas.decls.has_signature(ud):
        var sig = dm.arenas.decls.get_signature(ud).copy()
        var cspecs = dm.arenas.decls.conformance_specs_view(sig.conformances)
        for i in range(len(cspecs)):
            var sp = cspecs[i]
            if _trait_ref_matches_or_implies_std(dm, sp.trait_ref, trait_bit):
                if sp.is_negated:
                    has_neg = True
                elif not sp.condition.is_valid():
                    has_uncond = True
    return has_uncond and not has_neg


def _resolve_union_case_payload_tids(
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    ud: DeclId,
    case_sym: UInt32,
    fid: FileId,
    payload_exprs: List[ExprId],
) -> List[TypeId]:
    """Pure read-only extraction of resolved payload `TypeId`s from the
    pre-materialized `enum_case_decl` signature or `sealed.ast_resolved_types`.
    """
    var out = List[TypeId]()
    if dm.arenas.decls.has_signature(ud):
        var ms = dm.arenas.decls.get_signature(ud).members_scope
        if ms.is_valid():
            var hits = dm.arenas.scopes.lookup_local(ms, case_sym)
            for i in range(len(hits)):
                var hd = hits[i]
                if (
                    dm.arenas.decls.is_valid_id(hd)
                    and dm.arenas.decls.get_entry(hd).kind
                    == DeclKind.enum_case_decl
                ):
                    if dm.arenas.decls.has_signature(hd):
                        var ct = _canon_tid_st(
                            dm, dm.arenas.decls.get_signature(hd).type_id
                        )
                        if ct.is_valid():
                            if case .tuple_type(tspan) = dm.arenas.types.get(
                                ct
                            ).kind:
                                var tv = dm.arenas.types.type_slice_view(tspan)
                                if len(tv) == len(payload_exprs):
                                    for ti in range(len(tv)):
                                        out.append(tv[ti])
                                    return out^
    for i in range(len(payload_exprs)):
        var pt = sealed.ast_resolved_types.find(
            p3_expr_key(fid, payload_exprs[i])
        ).or_else(TypeId.INVALID)
        out.append(pt)
    return out^


def _validate_union_payloads(
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    ud: DeclId,
    tname: String,
    cname: String,
    case_sym: UInt32,
    fid: FileId,
    ast_idx: UInt32,
    payload_exprs: List[ExprId],
    case_span: FileSpan,
    req_trp: Bool,
    req_movable: Bool,
    req_deinit: Bool,
    req_copyable: Bool,
    req_imp_copy: Bool,
    req_rp: Bool,
    mut eval_ctx: EvalContext,
):
    if len(payload_exprs) == 0:
        return
    # Reject labeled payload syntax (e.g. `case C(x = T)`)
    for i in range(len(payload_exprs)):
        var pe = dm.files.asts[Int(ast_idx)].unwrap_parens(payload_exprs[i])
        if pe.is_valid():
            if case .binary_op(bop, _, _) = (
                dm.files.asts[Int(ast_idx)].get_expr(pe).kind
            ):
                if bop == AstBinaryOp.assign:
                    _ = diag.emit(
                        "labeled-union-payload",
                        dm.files.asts[Int(ast_idx)].get_expr(pe).span,
                        "union case '"
                        + cname
                        + "' cannot have labeled payload arguments",
                    )
                    return

    var ptids = _resolve_union_case_payload_tids(
        dm, sealed, ud, case_sym, fid, payload_exprs
    )
    var mov_tid_opt = lookup_std_trait_type_const(
        dm, sealed, StdSymbolKind.movable
    )
    var copy_tid_opt = lookup_std_trait_type_const(
        dm, sealed, StdSymbolKind.copyable
    )
    var icopy_tid_opt = lookup_std_trait_type_const(
        dm, sealed, StdSymbolKind.implicitly_copyable
    )

    for i in range(len(ptids)):
        var pt = _canon_tid_st(dm, ptids[i])
        if not pt.is_valid() or dm.arenas.types.is_error_type(pt):
            continue
        if case .meta_type(inner) = dm.arenas.types.get(pt).kind:
            pt = _canon_tid_st(dm, inner)
        if not pt.is_valid() or dm.arenas.types.is_error_type(pt):
            continue
        var pspan = dm.files.asts[Int(ast_idx)].get_expr(payload_exprs[i]).span
        var eff_span = pspan if pspan.file.is_valid() else case_span
        var tk = dm.arenas.types.get(pt).kind

        # 1. Direct by-value recursive payload rejection
        if case .struct_type(psd_raw, _) = tk:
            var psd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, psd_raw
            )
            if psd == ud:
                _ = diag.emit(
                    "recursive-union-payload",
                    eff_span,
                    "union '"
                    + tname
                    + "' case '"
                    + cname
                    + "' cannot recursively contain itself by value",
                )
                continue

        # 2. Bare trait payload rejection
        if case .trait_type(_) = tk:
            _ = diag.emit(
                "trait-union-payload",
                eff_span,
                "union case '"
                + cname
                + "' cannot have bare trait payload type '"
                + format_type_short(pt, dm)
                + "'",
            )
            continue
        if case .trait_intersection(_) = tk:
            _ = diag.emit(
                "trait-union-payload",
                eff_span,
                "union case '"
                + cname
                + "' cannot have bare trait payload type",
            )
            continue

        # 3. Payload lifecycle/passability trait conformance checks (`08` §4.1)
        var ptype_name = format_type_short(pt, dm)
        if req_trp:
            if (
                is_trivial_register_passable(pt, dm, sealed, eval_ctx, ud)
                == TriBool.no
            ):
                _ = diag.emit(
                    "union-non-trp-payload",
                    eff_span,
                    "case '"
                    + cname
                    + "' has non-'TrivialRegisterPassable' payload type '"
                    + ptype_name
                    + "'",
                )
            continue

        if req_movable and mov_tid_opt:
            var mq = query_trait_conformance_const(
                dm, eval_ctx, pt, mov_tid_opt.value(), sealed, enc_decl=ud
            )
            if mq.verdict == TriBool.no:
                _ = diag.emit(
                    "E-UNION-NON-MOVABLE",
                    eff_span,
                    "case '"
                    + cname
                    + "' has non-'Movable' payload type '"
                    + ptype_name
                    + "'",
                )

        if req_deinit:
            var dq = evaluate_is_deinitable(pt, dm, sealed, eval_ctx, ud)
            if dq.verdict == TriBool.no:
                _ = diag.emit(
                    "union-non-deinitable-payload",
                    eff_span,
                    "case '"
                    + cname
                    + "' has non-'Deinitable' payload type '"
                    + ptype_name
                    + "'",
                )

        if req_copyable and copy_tid_opt:
            var cq = query_trait_conformance_const(
                dm, eval_ctx, pt, copy_tid_opt.value(), sealed, enc_decl=ud
            )
            if cq.verdict == TriBool.no:
                _ = diag.emit(
                    "union-non-copyable-payload",
                    eff_span,
                    "case '"
                    + cname
                    + "' has non-'Copyable' payload type '"
                    + ptype_name
                    + "'",
                )

        if req_imp_copy and icopy_tid_opt:
            var iq = query_trait_conformance_const(
                dm, eval_ctx, pt, icopy_tid_opt.value(), sealed, enc_decl=ud
            )
            if iq.verdict == TriBool.no:
                _ = diag.emit(
                    "union-non-implicitly-copyable-payload",
                    eff_span,
                    "case '"
                    + cname
                    + "' has non-'ImplicitlyCopyable' payload type '"
                    + ptype_name
                    + "'",
                )

        if req_rp:
            if is_register_passable(pt, dm) == TriBool.no:
                _ = diag.emit(
                    "union-non-rp-payload",
                    eff_span,
                    "case '"
                    + cname
                    + "' has non-'RegisterPassable' payload type '"
                    + ptype_name
                    + "'",
                )


def check_sum_types(
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    source_file_decls: List[DeclId],
    phase3: Phase3Summary,
):
    """Validates all `.mojo_source` `__enum` and `__union` declarations (`08` §4.1).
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

        if dm.arenas.decls.has_body(d):
            var chv = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_body(d).child_decls
            )
            for ci in range(len(chv) - 1, -1, -1):
                work.append(chv[ci])

        if ent.kind != DeclKind.enum_decl and ent.kind != DeclKind.union_decl:
            continue
        if ent.is_erroneous or d in phase3.typed_info.poisoned_decls:
            continue

        var fid = FileId.INVALID
        var sid = StmtId.INVALID
        if case .some(aref) = dm.decl_ast_ref.find(d):
            fid = aref[0]
            sid = aref[1]
        if not fid.is_valid() or not dm.files.has_file(fid):
            continue
        var ai = dm.files.entries[Int(fid.raw)].ast_idx
        if ai == 0xFFFF_FFFF or Int(ai) >= len(dm.files.asts):
            continue
        var sk = dm.files.asts[Int(ai)].get_stmt(sid).kind
        var td_idx: UInt32
        if case .type_decl(ti) = sk:
            td_idx = ti
        else:
            continue
        var td = dm.files.asts[Int(ai)].get_type_decl(td_idx)
        var is_enum = ent.kind == DeclKind.enum_decl
        var kind_kw = String("enum") if is_enum else String("union")
        var tname = String(dm.arenas.interner.resolve_ref(ent.name_sym))

        # 1. Reject `@fieldwise_init` on `__enum` / `__union`
        var fw_span = _find_fieldwise_init_decorator(
            dm, dm.files.asts[Int(ai)], td.decorators
        )
        if fw_span.file.is_valid():
            _ = diag.emit(
                "invalid-sum-type-decorator",
                fw_span,
                "'@fieldwise_init' is not supported on '" + kind_kw + "'",
            )

        var sig_conv = TypeConvention.memory_only
        if dm.arenas.decls.has_signature(d):
            var sig = dm.arenas.decls.get_signature(d).copy()
            sig_conv = sig.type_convention

        # Precompute required lifecycle/passability traits for `__union` payloads
        var req_trp = False
        var req_movable = False
        var req_deinit = False
        var req_copyable = False
        var req_imp_copy = False
        var req_rp = False
        if not is_enum:
            req_trp = (
                sig_conv == TypeConvention.register_passable_trivial
                or _union_unconditionally_conforms_std(
                    dm, d, StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
                )
            )
            req_movable = _union_unconditionally_conforms_std(
                dm, d, StdSymbols.TRAIT_BIT_MOVABLE
            ) and not _union_has_custom_override(dm, d, 1)
            req_deinit = _union_unconditionally_conforms_std(
                dm, d, StdSymbols.TRAIT_BIT_DEINITABLE
            ) and not _union_has_custom_override(dm, d, 0)
            req_copyable = _union_unconditionally_conforms_std(
                dm, d, StdSymbols.TRAIT_BIT_COPYABLE
            ) and not _union_has_custom_override(dm, d, 2)
            req_imp_copy = _union_unconditionally_conforms_std(
                dm, d, StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
            )
            req_rp = (
                sig_conv == TypeConvention.register_passable
                or _union_unconditionally_conforms_std(
                    dm, d, StdSymbols.TRAIT_BIT_REGISTER_PASSABLE
                )
            )

        # Install `__union`'s own `where` assumptions if any
        var scope_guard = eval_ctx.push_assumption_scope()
        if not is_enum:
            if not sealed.apply_fn_assumptions(
                d, dm, eval_ctx
            ) and dm.arenas.decls.has_signature(d):
                var wprops = List[ParamExprId]()
                var wcs = dm.arenas.decls.constraints_view(
                    dm.arenas.decls.get_signature(d).where_constraints
                )
                for wi in range(len(wcs)):
                    if dm.arenas.constraints.is_valid_id(wcs[wi]):
                        wprops.append(
                            dm.arenas.constraints.get(wcs[wi]).proposition
                        )
                for wi in range(len(wprops)):
                    eval_ctx.assumptions.push_cond_assumptions(
                        wprops[wi],
                        dm.arenas.param_exprs,
                        dm.arenas.traits,
                        False,
                    )

        # 2. Walk body statements
        var bsv = dm.files.asts[Int(ai)].view_stmt_ids(td.body)
        var body_stmts = List[StmtId](capacity=len(bsv))
        for bi in range(len(bsv)):
            body_stmts.append(bsv[bi])
        var seen_cases = Set[UInt32]()

        for bi in range(len(body_stmts)):
            var bsid = body_stmts[bi]
            var bsnode = dm.files.asts[Int(ai)].get_stmt(bsid)
            match bsnode.kind:
                case .var_decl(_, _, _, _, _):
                    _ = diag.emit(
                        "sum-type-stored-field",
                        bsnode.span,
                        "'" + kind_kw + "' cannot declare stored 'var' fields",
                    )
                case .enum_case_decl(cname_sym, payload_span, has_parens, _):
                    var cname = String(
                        dm.arenas.interner.resolve_ref(cname_sym)
                    )
                    if cname_sym in seen_cases:
                        _ = diag.emit(
                            "duplicate-sum-type-case",
                            bsnode.span,
                            "duplicate case '" + cname + "' in '" + tname + "'",
                        )
                    else:
                        seen_cases.add(cname_sym)

                    if is_enum:
                        if has_parens:
                            _ = diag.emit(
                                "E-ENUM-CASE-PAYLOAD",
                                bsnode.span,
                                "enum case '"
                                + cname
                                + "' must not have a payload; declare '"
                                + tname
                                + "' with 'union'",
                            )
                    else:
                        if not has_parens:
                            _ = diag.emit(
                                "E-UNION-CASE-PARENS",
                                bsnode.span,
                                "union case '"
                                + cname
                                + "' must have parentheses; add '()' for a case"
                                " without a payload",
                            )
                        if _is_reserved_union_case_name(cname):
                            _ = diag.emit(
                                "reserved-union-case-name",
                                bsnode.span,
                                "union case name '" + cname + "' is reserved",
                            )
                        if has_parens and not payload_span.is_empty():
                            var pev = dm.files.asts[Int(ai)].view_expr_ids(
                                payload_span
                            )
                            var p_exprs = List[ExprId](capacity=len(pev))
                            for pi in range(len(pev)):
                                p_exprs.append(pev[pi])
                            _validate_union_payloads(
                                dm,
                                sealed,
                                diag,
                                d,
                                tname,
                                cname,
                                cname_sym,
                                fid,
                                ai,
                                p_exprs,
                                bsnode.span,
                                req_trp,
                                req_movable,
                                req_deinit,
                                req_copyable,
                                req_imp_copy,
                                req_rp,
                                eval_ctx,
                            )
                case _:
                    pass

        eval_ctx.pop_assumption_scope(scope_guard)
