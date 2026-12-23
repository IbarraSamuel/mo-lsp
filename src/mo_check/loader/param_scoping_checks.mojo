"""Phase 2/3 parameter scoping & concrete-struct validation helpers (04 §1.2, §2.2, §5).

Implements:
- B4a: Forward parameter reference detection (`undeclared-param`, 04:12291)
- B4b: Unqualified struct parameter detection (`param-unqualified-struct`, 04:12294, 84866)
- B4c: Bare generic struct in concrete type position (`param-not-concrete`, 04:12368, 84870)
"""

from std.collections import List, Optional, Set
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclKind
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    SliceSpan,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.types import PassingKind
from mo_check.mojoc.materializer import MojocArenas
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstParamSpec,
    FileAstArena,
)


def find_forward_param_refs_in_expr(
    ast: FileAstArena,
    expr: ExprId,
    params: List[AstParamSpec],
    param_idx: Int,
) -> List[Tuple[UInt32, FileSpan]]:
    """Iteratively walks `expr` and returns any bare `decl_ref(sym)` referencing
    a parameter declared at index `j >= param_idx` in `params` (`04` §1.2).
    """
    var out = List[Tuple[UInt32, FileSpan]]()
    if not expr.is_valid() or param_idx >= len(params):
        return out^
    var later_syms = Set[UInt32]()
    for j in range(param_idx, len(params)):
        if params[j].name_sym != 0:
            later_syms.add(params[j].name_sym)
    if len(later_syms) == 0:
        return out^

    var work = List[Tuple[ExprId, Set[UInt32]]]()
    work.append((expr, Set[UInt32]()))
    while len(work) > 0:
        var item = work.pop()
        var cur = item[0]
        var shadowed = item[1].copy()
        if not cur.is_valid():
            continue
        var node = ast.get_expr(cur)
        match node.kind:
            case .decl_ref(sym, _):
                if sym in later_syms and sym not in shadowed:
                    out.append((sym, node.span))
            case .paren(inner):
                work.append((inner, shadowed^))
            case .attr_ref(base, _, _):
                # Only walk base; attribute member names are not lexical refs.
                work.append((base, shadowed^))
            case .subscript(base, args_sp) | .call(base, args_sp):
                var av = ast.view_call_args(args_sp)
                for i in range(len(av) - 1, -1, -1):
                    work.append((av[i].value, shadowed.copy()))
                work.append((base, shadowed^))
            case .magic_call(_, args_sp):
                var av = ast.view_call_args(args_sp)
                for i in range(len(av) - 1, -1, -1):
                    work.append((av[i].value, shadowed.copy()))
            case .unary_op(_, inner):
                work.append((inner, shadowed^))
            case .binary_op(_, lhs, rhs):
                work.append((rhs, shadowed.copy()))
                work.append((lhs, shadowed^))
            case .chained_cmp(ops_sp, _):
                var ev = ast.view_expr_ids(ops_sp)
                for i in range(len(ev) - 1, -1, -1):
                    work.append((ev[i], shadowed.copy()))
            case .if_else(cond, then_e, else_e):
                work.append((else_e, shadowed.copy()))
                work.append((then_e, shadowed.copy()))
                work.append((cond, shadowed^))
            case .tuple_lit(sp) | .list_lit(sp):
                var ev = ast.view_expr_ids(sp)
                for i in range(len(ev) - 1, -1, -1):
                    work.append((ev[i], shadowed.copy()))
            case .dict_lit(sp) | .set_init_lit(sp):
                var dv = ast.view_dict_entries(sp)
                for i in range(len(dv) - 1, -1, -1):
                    work.append((dv[i].value, shadowed.copy()))
                    work.append((dv[i].key, shadowed.copy()))
            case .slice_lit(a, b, c):
                work.append((c, shadowed.copy()))
                work.append((b, shadowed.copy()))
                work.append((a, shadowed^))
            case .fn_type(sig_idx):
                var fsig = ast.get_fn_sig(sig_idx)
                var inner_sh = shadowed.copy()
                var pv = ast.view_params(fsig.params)
                for i in range(len(pv)):
                    if pv[i].name_sym != 0:
                        inner_sh.add(pv[i].name_sym)
                var agv = ast.view_params(fsig.args)
                for i in range(len(agv)):
                    if agv[i].name_sym != 0:
                        inner_sh.add(agv[i].name_sym)
                work.append((fsig.error_type, inner_sh.copy()))
                work.append((fsig.return_type, inner_sh.copy()))
                for i in range(len(agv) - 1, -1, -1):
                    work.append((agv[i].default_expr, inner_sh.copy()))
                    work.append((agv[i].type_expr, inner_sh.copy()))
                    work.append((agv[i].ref_origin_expr, inner_sh.copy()))
                # Each inner param sees only earlier inner params shadowed.
                var p_sh = shadowed.copy()
                for i in range(len(pv)):
                    work.append((pv[i].type_expr, p_sh.copy()))
                    work.append((pv[i].default_expr, p_sh.copy()))
                    if pv[i].name_sym != 0:
                        p_sh.add(pv[i].name_sym)
            case .generator_type(ps_sp, body_e):
                var inner_sh = shadowed.copy()
                var pv = ast.view_params(ps_sp)
                for i in range(len(pv)):
                    if pv[i].name_sym != 0:
                        inner_sh.add(pv[i].name_sym)
                work.append((body_e, inner_sh.copy()))
                var p_sh = shadowed.copy()
                for i in range(len(pv)):
                    work.append((pv[i].type_expr, p_sh.copy()))
                    work.append((pv[i].default_expr, p_sh.copy()))
                    if pv[i].name_sym != 0:
                        p_sh.add(pv[i].name_sym)
            case .lambda_expr(sig_idx, body_e):
                var fsig = ast.get_fn_sig(sig_idx)
                var inner_sh = shadowed.copy()
                var pv = ast.view_params(fsig.params)
                for i in range(len(pv)):
                    if pv[i].name_sym != 0:
                        inner_sh.add(pv[i].name_sym)
                var agv = ast.view_params(fsig.args)
                for i in range(len(agv)):
                    if agv[i].name_sym != 0:
                        inner_sh.add(agv[i].name_sym)
                work.append((body_e, inner_sh.copy()))
                work.append((fsig.return_type, inner_sh.copy()))
                for i in range(len(agv) - 1, -1, -1):
                    work.append((agv[i].type_expr, inner_sh.copy()))
                var p_sh = shadowed.copy()
                for i in range(len(pv)):
                    work.append((pv[i].type_expr, p_sh.copy()))
                    if pv[i].name_sym != 0:
                        p_sh.add(pv[i].name_sym)
            case _:
                pass
    return out^


def find_forward_param_refs_in_param_list(
    ast: FileAstArena,
    params: List[AstParamSpec],
) -> List[Tuple[UInt32, FileSpan]]:
    """Checks all parameter type and default expressions in `params` for
    forward references to parameters declared later in the same list (`04` §1.2).
    """
    var out = List[Tuple[UInt32, FileSpan]]()
    var prior_syms = Set[UInt32]()
    for i in range(len(params)):
        var ap = params[i]
        if ap.type_expr.is_valid():
            var thits = find_forward_param_refs_in_expr(
                ast, ap.type_expr, params, i
            )
            for hi in range(len(thits)):
                if thits[hi][0] not in prior_syms:
                    out.append(thits[hi])
        if ap.default_expr.is_valid():
            var dhits = find_forward_param_refs_in_expr(
                ast, ap.default_expr, params, i
            )
            for hi in range(len(dhits)):
                if dhits[hi][0] not in prior_syms:
                    out.append(dhits[hi])
        if ap.name_sym != 0:
            prior_syms.add(ap.name_sym)
    return out^


def is_unqualified_enclosing_struct_param(
    arenas: MojocArenas, target_d: DeclId, active_struct_header_decl: DeclId
) -> Bool:
    """Returns True when `target_d` is a struct/enum/union parameter accessed
    without `Self.` outside its own nominal type header (`04` §1.2)."""
    if not arenas.decls.is_valid_id(target_d):
        return False
    var te = arenas.decls.get_entry(target_d).copy()
    if te.kind != DeclKind.param_decl or not te.parent_decl.is_valid():
        return False
    if te.parent_decl == active_struct_header_decl:
        return False
    if arenas.decls.is_valid_id(active_struct_header_decl):
        var ae = arenas.decls.get_entry(active_struct_header_decl).copy()
        if ae.kind == DeclKind.param_decl and ae.parent_decl == te.parent_decl:
            return False
        var walk_a = active_struct_header_decl
        for _ in range(8):
            if not arenas.decls.is_valid_id(walk_a):
                break
            var we = arenas.decls.get_entry(walk_a).copy()
            if we.kind == DeclKind.extension_decl:
                return False
            walk_a = we.parent_decl
    if not arenas.decls.is_valid_id(te.parent_decl):
        return False
    var pe_kind = arenas.decls.get_entry(te.parent_decl).kind
    return (
        pe_kind == DeclKind.struct_decl
        or pe_kind == DeclKind.enum_decl
        or pe_kind == DeclKind.union_decl
    )


def emit_unqualified_struct_param_diag(
    arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    target_d: DeclId,
    use_site: FileSpan,
) -> DiagId:
    """Emits `param-unqualified-struct` suggesting `Self.<name>` (`04` §1.2, §5).
    """
    var pname = String(
        arenas.interner.resolve_ref(arenas.decls.get_entry(target_d).name_sym)
    )
    return diag.emit(
        "param-unqualified-struct",
        use_site,
        String(
            "unqualified access to struct parameter '",
            pname,
            "'; use 'Self.",
            pname,
            "' instead",
        ),
    )


def check_unqualified_struct_param_ref(
    arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    target_d: DeclId,
    active_struct_header_decl: DeclId,
    use_site: FileSpan,
) -> Optional[DiagId]:
    if not is_unqualified_enclosing_struct_param(
        arenas, target_d, active_struct_header_decl
    ):
        return None
    var pname = String(
        arenas.interner.resolve_ref(arenas.decls.get_entry(target_d).name_sym)
    )
    return diag.emit(
        "param-unqualified-struct",
        use_site,
        String(
            "unqualified access to struct parameter '",
            pname,
            "'; use 'Self.",
            pname,
            "' instead",
        ),
    )


def _build_not_concrete_info(
    arenas: MojocArenas, target_d: DeclId, sym: UInt32, use_site: FileSpan
) -> Tuple[Bool, String, List[Tuple[FileSpan, String]]]:
    """Computes `(is_not_concrete, msg, notes)` for a bare generic struct ref.
    """
    var notes = List[Tuple[FileSpan, String]]()
    if sym == StringInterner.SYM_SELF_TYPE:
        return (False, String(""), notes^)
    if not arenas.decls.is_valid_id(target_d) or not arenas.decls.has_signature(
        target_d
    ):
        return (False, String(""), notes^)
    var te = arenas.decls.get_entry(target_d).copy()
    if (
        te.kind != DeclKind.struct_decl
        and te.kind != DeclKind.enum_decl
        and te.kind != DeclKind.union_decl
    ):
        return (False, String(""), notes^)
    var tsig = arenas.decls.get_signature(target_d).copy()
    if tsig.param_decls.is_empty():
        return (False, String(""), notes^)
    var pdecls = arenas.decls.decl_ids_view(tsig.param_decls)
    if len(pdecls) == 0:
        return (False, String(""), notes^)
    var pspecs = arenas.types.fn_param_slice_view(
        arenas.decls.get_param_specs(target_d)
    )
    var all_defaulted = len(pspecs) > 0
    for pi in range(len(pspecs)):
        if (
            pspecs[pi].passing == PassingKind.implicit
            or pspecs[pi].passing == PassingKind.infer_only
        ):
            continue
        if not pspecs[pi].has_default:
            all_defaulted = False
            break
    var sname = String(arenas.interner.resolve_ref(te.name_sym))
    var msg = String(
        "'",
        sname,
        "' is not concrete; use '[]' to apply default parameters",
    ) if all_defaulted else String(
        "'",
        sname,
        "' is not concrete; use '[]' to bind missing parameters",
    )
    for pi in range(len(pdecls)):
        if arenas.decls.is_valid_id(pdecls[pi]):
            var pe = arenas.decls.get_entry(pdecls[pi]).copy()
            var pnm = String(arenas.interner.resolve_ref(pe.name_sym))
            var pspan = pe.span if pe.span.file.is_valid() else use_site
            notes.append((pspan, String("missing parameter '", pnm, "'")))
    return (True, msg, notes^)


def check_bare_generic_struct_concrete(
    arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    target_d: DeclId,
    sym: UInt32,
    use_site: FileSpan,
) -> Optional[DiagId]:
    """Rejects bare parameterized struct/enum/union names without `[...]` in
    concrete type positions (`04` §2.2, §5 `param-not-concrete`)."""
    var info = _build_not_concrete_info(arenas, target_d, sym, use_site)
    if not info[0]:
        return None
    var did = diag.emit("param-not-concrete", use_site, info[1])
    for i in range(len(info[2])):
        var nsp = info[2][i][0]
        var nmsg = info[2][i][1]
        diag.add_note(did, nsp, nmsg)
    return did


def check_bare_generic_struct_concrete_in_arenas(
    arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    target_d: DeclId,
    sym: UInt32,
    use_site: FileSpan,
) -> Optional[DiagId]:
    """Same as `check_bare_generic_struct_concrete`, emitting into `diag`."""
    return check_bare_generic_struct_concrete(
        arenas, diag, target_d, sym, use_site
    )


def collect_ast_param_specs(
    ast: FileAstArena, span: SliceSpan
) -> List[AstParamSpec]:
    """Snapshots an AST parameter/argument slice into an owned `List[AstParamSpec]`.
    """
    var pv = ast.view_params(span)
    var out = List[AstParamSpec](capacity=len(pv))
    for i in range(len(pv)):
        out.append(pv[i])
    return out^


def collect_trait_bound_decl_targets(
    arenas: MojocArenas, raw_tid: TypeId
) -> List[DeclId]:
    """Expands a trait or trait-intersection bound type into its transitive
    trait `DeclId` targets."""
    var target_decls = List[DeclId]()
    var trait_bound_tid = raw_tid
    if trait_bound_tid.is_valid() and Int(trait_bound_tid.raw) < Int(
        arenas.types.count()
    ):
        if case .meta_type(inner_tb) = arenas.types.get(trait_bound_tid).kind:
            trait_bound_tid = arenas.types.resolve_canonical(inner_tb)
    var trait_refs = List[TraitRefId]()
    if trait_bound_tid.is_valid() and Int(trait_bound_tid.raw) < Int(
        arenas.types.count()
    ):
        match arenas.types.get(trait_bound_tid).kind:
            case .trait_type(tref):
                trait_refs.append(tref)
            case .trait_intersection(tspan):
                var tv = arenas.types.trait_ref_slice_view(tspan)
                for ti in range(len(tv)):
                    trait_refs.append(tv[ti])
            case _:
                pass
    if len(trait_refs) > 0:
        var all_trefs = List[TraitRefId]()
        var seen_trefs = Set[TraitRefId]()
        for ti in range(len(trait_refs)):
            var tr = trait_refs[ti]
            if tr.is_valid() and Int(tr.raw) < Int(arenas.traits.count()):
                if tr not in seen_trefs:
                    seen_trefs.add(tr)
                    all_trefs.append(tr)
                var ancs = arenas.traits.snapshot_canonical_ancestors(tr)
                for ai in range(len(ancs)):
                    if ancs[ai] not in seen_trefs:
                        seen_trefs.add(ancs[ai])
                        all_trefs.append(ancs[ai])
        for ti in range(len(all_trefs)):
            var tr = all_trefs[ti]
            if tr.is_valid() and Int(tr.raw) < Int(arenas.traits.count()):
                target_decls.append(arenas.traits.get(tr).decl)
    return target_decls^


def finalize_trait_ancestors_closure(
    arenas: MojocArenas,
    mut out: List[TraitRefId],
    mut seen: Set[TraitRefId],
    mut work: List[TraitRefId],
):
    """Computes the transitive supertrait closure in `work` and sorts `out`
    deterministically by raw `TraitRefId`."""
    while len(work) > 0:
        var cur = work.pop()
        if cur.is_valid() and Int(cur.raw) < Int(arenas.traits.count()):
            var cur_anc = arenas.traits.snapshot_canonical_ancestors(cur)
            for i in range(len(cur_anc)):
                if cur_anc[i] not in seen:
                    seen.add(cur_anc[i])
                    out.append(cur_anc[i])
                    work.append(cur_anc[i])
            var cur_imm = arenas.traits.snapshot_immediate_parents(cur)
            for i in range(len(cur_imm)):
                if cur_imm[i] not in seen:
                    seen.add(cur_imm[i])
                    out.append(cur_imm[i])
                    work.append(cur_imm[i])
    for i in range(1, len(out)):
        var key = out[i]
        var j = i
        while j > 0 and out[j - 1].raw > key.raw:
            out[j] = out[j - 1]
            j -= 1
        out[j] = key


def find_bare_decl_refs_in_expr(
    ast: FileAstArena,
    expr: ExprId,
) -> List[Tuple[UInt32, FileSpan]]:
    """Iteratively walks `expr` and returns all bare lexical `decl_ref(sym)`
    occurrences (skipping `attr_ref` member names, call/subscript keyword names,
    and names shadowed by inner `fn_type`/`generator_type`/`lambda_expr`
    parameter lists)."""
    var out = List[Tuple[UInt32, FileSpan]]()
    if not expr.is_valid():
        return out^
    var work = List[Tuple[ExprId, Set[UInt32]]]()
    work.append((expr, Set[UInt32]()))
    while len(work) > 0:
        var item = work.pop()
        var cur = item[0]
        var shadowed = item[1].copy()
        if not cur.is_valid():
            continue
        var node = ast.get_expr(cur)
        match node.kind:
            case .decl_ref(sym, _):
                if sym != 0 and sym not in shadowed:
                    out.append((sym, node.span))
            case .paren(inner):
                work.append((inner, shadowed^))
            case .attr_ref(base, _, _):
                work.append((base, shadowed^))
            case .subscript(base, args_sp) | .call(base, args_sp):
                var av = ast.view_call_args(args_sp)
                for i in range(len(av) - 1, -1, -1):
                    work.append((av[i].value, shadowed.copy()))
                work.append((base, shadowed^))
            case .magic_call(_, args_sp):
                var av = ast.view_call_args(args_sp)
                for i in range(len(av) - 1, -1, -1):
                    work.append((av[i].value, shadowed.copy()))
            case .unary_op(_, inner):
                work.append((inner, shadowed^))
            case .binary_op(_, lhs, rhs):
                work.append((rhs, shadowed.copy()))
                work.append((lhs, shadowed^))
            case .chained_cmp(ops_sp, _):
                var ev = ast.view_expr_ids(ops_sp)
                for i in range(len(ev) - 1, -1, -1):
                    work.append((ev[i], shadowed.copy()))
            case .if_else(cond, then_e, else_e):
                work.append((else_e, shadowed.copy()))
                work.append((then_e, shadowed.copy()))
                work.append((cond, shadowed^))
            case .tuple_lit(sp) | .list_lit(sp):
                var ev = ast.view_expr_ids(sp)
                for i in range(len(ev) - 1, -1, -1):
                    work.append((ev[i], shadowed.copy()))
            case .dict_lit(sp) | .set_init_lit(sp):
                var dv = ast.view_dict_entries(sp)
                for i in range(len(dv) - 1, -1, -1):
                    work.append((dv[i].value, shadowed.copy()))
                    work.append((dv[i].key, shadowed.copy()))
            case .slice_lit(a, b, c):
                work.append((c, shadowed.copy()))
                work.append((b, shadowed.copy()))
                work.append((a, shadowed^))
            case .tstring_lit(parts_sp, _):
                var pv = ast.view_interp_parts(parts_sp)
                for i in range(len(pv) - 1, -1, -1):
                    if pv[i].is_expr and pv[i].expr.is_valid():
                        work.append((pv[i].expr, shadowed.copy()))
            case .fn_type(sig_idx):
                var fsig = ast.get_fn_sig(sig_idx)
                var inner_sh = shadowed.copy()
                var pv = ast.view_params(fsig.params)
                for i in range(len(pv)):
                    if pv[i].name_sym != 0:
                        inner_sh.add(pv[i].name_sym)
                var agv = ast.view_params(fsig.args)
                for i in range(len(agv)):
                    if agv[i].name_sym != 0:
                        inner_sh.add(agv[i].name_sym)
                work.append((fsig.error_type, inner_sh.copy()))
                work.append((fsig.return_type, inner_sh.copy()))
                for i in range(len(agv) - 1, -1, -1):
                    work.append((agv[i].default_expr, inner_sh.copy()))
                    work.append((agv[i].type_expr, inner_sh.copy()))
                    work.append((agv[i].ref_origin_expr, inner_sh.copy()))
                for i in range(len(pv) - 1, -1, -1):
                    work.append((pv[i].default_expr, inner_sh.copy()))
                    work.append((pv[i].type_expr, inner_sh.copy()))
            case .generator_type(ps_sp, body_e):
                var inner_sh = shadowed.copy()
                var pv = ast.view_params(ps_sp)
                for i in range(len(pv)):
                    if pv[i].name_sym != 0:
                        inner_sh.add(pv[i].name_sym)
                work.append((body_e, inner_sh.copy()))
                for i in range(len(pv) - 1, -1, -1):
                    work.append((pv[i].default_expr, inner_sh.copy()))
                    work.append((pv[i].type_expr, inner_sh.copy()))
            case .lambda_expr(sig_idx, body_e):
                var fsig = ast.get_fn_sig(sig_idx)
                var inner_sh = shadowed.copy()
                var pv = ast.view_params(fsig.params)
                for i in range(len(pv)):
                    if pv[i].name_sym != 0:
                        inner_sh.add(pv[i].name_sym)
                var agv = ast.view_params(fsig.args)
                for i in range(len(agv)):
                    if agv[i].name_sym != 0:
                        inner_sh.add(agv[i].name_sym)
                work.append((body_e, inner_sh.copy()))
                work.append((fsig.return_type, inner_sh.copy()))
                for i in range(len(agv) - 1, -1, -1):
                    work.append((agv[i].type_expr, inner_sh.copy()))
                for i in range(len(pv) - 1, -1, -1):
                    work.append((pv[i].type_expr, inner_sh.copy()))
            case _:
                pass
    return out^


def find_concrete_type_arg_refs_in_type_expr(
    ast: FileAstArena,
    expr: ExprId,
    include_root: Bool,
) -> List[Tuple[UInt32, FileSpan]]:
    """Iteratively collects bare `decl_ref(sym)` occurrences in concrete type
    positions inside `expr` (root when `include_root=True`, all non-hole
    subscript arguments, `&` composition operands, `ref[o] T` inner types, and
    `fn_type` return/error/arg types), while skipping subscript/attr/call bases
    and runtime call arguments (`04` §2.2, `B4c`)."""
    var out = List[Tuple[UInt32, FileSpan]]()
    if not expr.is_valid():
        return out^
    var work = List[Tuple[ExprId, Bool]]()
    work.append((expr, include_root))
    while len(work) > 0:
        var item = work.pop()
        var cur = item[0]
        var req = item[1]
        if not cur.is_valid():
            continue
        var node = ast.get_expr(cur)
        match node.kind:
            case .decl_ref(sym, _):
                if (
                    req
                    and sym != 0
                    and sym != StringInterner.SYM_WILDCARD
                    and sym != StringInterner.SYM_SELF_TYPE
                ):
                    out.append((sym, node.span))
            case .paren(inner):
                work.append((inner, req))
            case .subscript(base, args_sp):
                var av = ast.view_call_args(args_sp)
                for i in range(len(av) - 1, -1, -1):
                    var au = ast.unwrap_parens(av[i].value)
                    if not au.is_valid():
                        continue
                    var ak = ast.get_expr(au).kind
                    var is_hole = False
                    if case .discard_lit() = ak:
                        is_hole = True
                    elif case .ellipsis_lit() = ak:
                        is_hole = True
                    elif case .decl_ref(asym, _) = ak:
                        if asym == StringInterner.SYM_WILDCARD:
                            is_hole = True
                    if not is_hole:
                        work.append((au, True))
                # Recurse into chained subscript bases (e.g. `Outer[Bad][Int]`)
                # with `req=False` so `Outer` itself is not flagged as bare.
                work.append((base, False))
            case .binary_op(bop, lhs, rhs):
                if bop == AstBinaryOp.bit_and:
                    work.append((rhs, req))
                    work.append((lhs, req))
                elif bop == AstBinaryOp.type_pat:
                    work.append((rhs, req))
            case .fn_type(sig_idx):
                var fsig = ast.get_fn_sig(sig_idx)
                if fsig.error_type.is_valid():
                    work.append((fsig.error_type, True))
                if fsig.return_type.is_valid():
                    work.append((fsig.return_type, True))
                var agv = ast.view_params(fsig.args)
                for i in range(len(agv) - 1, -1, -1):
                    if agv[i].type_expr.is_valid():
                        work.append((agv[i].type_expr, False))
            case _:
                pass
    return out^
