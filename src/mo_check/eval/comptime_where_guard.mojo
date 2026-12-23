"""Strict Soundness Allowlist for Speculative AST `where` Fallback Evaluation.

Extracted from `eval/comptime_source_alias.mojo` into a leaf module (depending
only on `ir`, `syntax`, and `loader`) to keep `comptime_source_alias.mojo` well
below the file-size cap and preserve a 0-cycle import DAG.

Preserves `propositions.mojo`'s exact `where-inconclusive` soundness for:
- Floating-point / NaN comparisons (`Self.x == Self.y`, `EqCheck[x, y]`),
- User struct equality (`Self.a == Self.b` for `struct Tag`),
- Non-`std.Bool` wrapper structs (`FakeBool`, `InvertBool`),
- Local/non-std `def len(...)` shadows (`AUD-T4A-V3`),
- Non-std user functions called directly or inside alias RHS (`PredAlias[n]`),
- Unbound `type_of(...)` arguments.
"""

from std.collections import List, Set
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclKind, DeclOriginSource
from mo_check.ir.ids import DeclId, ExprId, ParamExprId, ScopeId, TypeId
from mo_check.ir.interner import StringInterner
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import PassingKind, TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.syntax.ast import AstBinaryOp, AstMagicKind, AstUnaryOp


def _unwrap_import_decl_wg(dm: DeclMaterializer, d_in: DeclId) -> DeclId:
    var cur = d_in
    var steps = 0
    while steps < 8 and dm.arenas.decls.is_valid_id(cur):
        steps += 1
        if dm.arenas.decls.get_entry(cur).kind != DeclKind.import_decl:
            break
        if case .some(t) = dm.import_resolved_target.find(cur):
            if t == cur:
                break
            cur = t
        else:
            break
    return cur


def _lookup_lexical_then_prelude_wg(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    scope: ScopeId,
    sym: UInt32,
) -> List[DeclId]:
    if sym == 0:
        return List[DeclId]()
    var hits = dm.arenas.scopes.lookup_lexical(scope, sym)
    if len(hits) == 0:
        hits = dm.lookup_prelude_symbol(diag, sym)
    return hits^


def is_std_bool_struct_type_wg(dm: DeclMaterializer, tid: TypeId) -> Bool:
    """Returns True strictly when `tid` resolves to `i1` or `std.Bool`."""
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .mlir_int_type(1, _):
            return True
        case .struct_type(sd_r, _):
            var sd = _unwrap_import_decl_wg(dm, sd_r)
            return dm.arenas.std_symbols.is_kind(sd, StdSymbolKind.bool_type)
        case _:
            return False


def _is_floating_dtype_code_wg(dt: UInt16) -> Bool:
    return (dt & 0x40) != 0 or (dt >= 6 and dt <= 9) or dt == 13


def _unwrap_dtype_pe_wg(
    dm: DeclMaterializer, pe_in: ParamExprId
) -> Optional[UInt16]:
    var cur = pe_in
    var steps = 0
    while (
        steps < 8
        and cur.is_valid()
        and Int(cur.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        steps += 1
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(inner, _) | .downcast(inner, _):
                cur = inner
            case .value(.symbolic_param_expr(inner)):
                cur = inner
            case .value(.dtype_val(dt)):
                return dt
            case .value(.struct_val(_, fsp)):
                if fsp.count == 1:
                    var fields = dm.arenas.param_exprs._snapshot_args(fsp)
                    if (
                        len(fields) == 1
                        and fields[0].is_valid()
                        and Int(fields[0].raw)
                        < len(dm.arenas.param_exprs.nodes)
                    ):
                        match dm.arenas.param_exprs.nodes[Int(fields[0].raw)]:
                            case .value(.dtype_val(dt)):
                                return dt
                            case .value(.int_val(iv, _)):
                                if iv >= 0 and iv <= 255:
                                    return UInt16(iv)
                            case _:
                                pass
                return None
            case _:
                return None
    return None


def _is_float_type_wg(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var ct = dm.arenas.types.resolve_canonical(tid)
    var hops = 0
    while (
        hops < 6
        and ct.is_valid()
        and Int(ct.raw) < Int(dm.arenas.types.count())
    ):
        hops += 1
        var tk = dm.arenas.types.get(ct).kind
        if case .ref_type(inner, _, _) = tk:
            ct = dm.arenas.types.resolve_canonical(inner)
        elif case .generator_type(_, inner, _) = tk:
            ct = dm.arenas.types.resolve_canonical(inner)
        else:
            break
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .pop_float_literal_type():
            return True
        case .mlir_opaque_type(osym):
            if StringInterner.is_float_mlir_sym(osym):
                return True
            var os = dm.arenas.interner.resolve_ref(osym)
            return os == "f8e4m3fn" or os == "f8e5m2"
        case .simd_type(dt_pe, _):
            if case .some(dt_c) = _unwrap_dtype_pe_wg(dm, dt_pe):
                return _is_floating_dtype_code_wg(dt_c)
            return False
        case .struct_type(sd_r, psp):
            var sd = _unwrap_import_decl_wg(dm, sd_r)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if (
                sk == StdSymbolKind.float_literal
                or StdSymbols.is_float_scalar_kind(sk)
            ):
                return True
            if (
                sk == StdSymbolKind.simd or sk == StdSymbolKind.scalar
            ) and not psp.is_empty():
                var pv = dm.arenas.types.param_slice_view(psp)
                if case .some(dt_c) = _unwrap_dtype_pe_wg(dm, pv[0]):
                    return _is_floating_dtype_code_wg(dt_c)
            return False
        case _:
            return False


def _is_safe_cmp_operand_type_wg(dm: DeclMaterializer, tid: TypeId) -> Bool:
    """Allows comparisons in AST `where` fallback ONLY for known integer,
    `std.Bool`, `DType`, or type/trait values — never floats or user structs."""
    if not tid.is_valid():
        return False
    if _is_float_type_wg(dm, tid):
        return False
    var ct = dm.arenas.types.resolve_canonical(tid)
    var hops = 0
    while (
        hops < 6
        and ct.is_valid()
        and Int(ct.raw) < Int(dm.arenas.types.count())
    ):
        hops += 1
        var tk = dm.arenas.types.get(ct).kind
        if case .ref_type(inner, _, _) = tk:
            ct = dm.arenas.types.resolve_canonical(inner)
        elif case .generator_type(_, inner, _) = tk:
            ct = dm.arenas.types.resolve_canonical(inner)
        else:
            break
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .mlir_int_type(_, _)
            | .mlir_index_type()
            | .pop_int_literal_type()
            | .dtype_type()
            | .string_type()
            | .type_type()
            | .meta_type(_)
            | .trait_type(_)
            | .trait_intersection(_)
            | .some_trait(_)
            | .param_list_type(_)
        ):
            return True
        case .param_decl_type(_) | .param_index_type(_, _):
            return False
        case .simd_type(dt_pe, _):
            if case .some(dt_c) = _unwrap_dtype_pe_wg(dm, dt_pe):
                return not _is_floating_dtype_code_wg(dt_c)
            return False
        case .struct_type(sd_r, psp):
            var sd = _unwrap_import_decl_wg(dm, sd_r)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if sk == StdSymbolKind.simd or sk == StdSymbolKind.scalar:
                if not psp.is_empty():
                    var pv = dm.arenas.types.param_slice_view(psp)
                    if case .some(dt_c) = _unwrap_dtype_pe_wg(dm, pv[0]):
                        return not _is_floating_dtype_code_wg(dt_c)
                return False
            return (
                StdSymbols.is_int_scalar_kind(sk)
                or sk == StdSymbolKind.int_literal
                or sk == StdSymbolKind.bool_type
                or sk == StdSymbolKind.dtype
                or sk == StdSymbolKind.string_literal
                or sk == StdSymbolKind.static_string
                or sk == StdSymbolKind.type_list
                or sk == StdSymbolKind.parameter_list
            )
        case _:
            return False


def _is_safe_alias_param_type_wg(dm: DeclMaterializer, tid: TypeId) -> Bool:
    """Checks that a parametric alias parameter is not float or a non-std user
    struct value parameter."""
    if not tid.is_valid():
        return True
    if _is_float_type_wg(dm, tid):
        return False
    var ct = dm.arenas.types.resolve_canonical(tid)
    var hops = 0
    while (
        hops < 6
        and ct.is_valid()
        and Int(ct.raw) < Int(dm.arenas.types.count())
    ):
        hops += 1
        var tk = dm.arenas.types.get(ct).kind
        if case .ref_type(inner, _, _) = tk:
            ct = dm.arenas.types.resolve_canonical(inner)
        elif case .meta_type(inner) = tk:
            ct = dm.arenas.types.resolve_canonical(inner)
        else:
            break
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return True
    match dm.arenas.types.get(ct).kind:
        case .struct_type(sd_r, psp):
            var sd = _unwrap_import_decl_wg(dm, sd_r)
            if not dm.arenas.decls.is_valid_id(
                sd
            ) or not dm.is_std_package_decl(sd):
                return False
            if (
                dm.arenas.std_symbols.is_kind(sd, StdSymbolKind.parameter_list)
                and not psp.is_empty()
            ):
                var pv = dm.arenas.types.param_slice_view(psp)
                if pv[0].is_valid() and Int(pv[0].raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(pv[0].raw)]:
                        case .type_param(inner_t, _) | .value(
                            .type_val(inner_t)
                        ):
                            return _is_safe_alias_param_type_wg(dm, inner_t)
                        case _:
                            pass
            return True
        case .param_list_type(inner_pl):
            return _is_safe_alias_param_type_wg(dm, inner_pl)
        case _:
            return True


def _resolve_enclosing_struct_decl_wg(
    dm: DeclMaterializer, scope: ScopeId
) -> DeclId:
    var cur = scope
    var steps = 0
    while steps < 32 and cur.is_valid():
        steps += 1
        var od = dm.arenas.scopes.get_node(cur).owner_decl
        if dm.arenas.decls.is_valid_id(od):
            var pd = od
            var psteps = 0
            while psteps < 16 and dm.arenas.decls.is_valid_id(pd):
                psteps += 1
                var pe = dm.arenas.decls.get_entry(pd).copy()
                if (
                    pe.kind == DeclKind.struct_decl
                    or pe.kind == DeclKind.enum_decl
                    or pe.kind == DeclKind.union_decl
                    or pe.kind == DeclKind.trait_decl
                ):
                    return pd
                pd = pe.parent_decl
        var nxt = dm.arenas.scopes.parent_of(cur)
        if nxt == cur:
            break
        cur = nxt
    return DeclId.INVALID


def _lookup_self_attr_decl_wg(
    dm: DeclMaterializer, scope: ScopeId, attr_sym: UInt32
) -> DeclId:
    var sd = _resolve_enclosing_struct_decl_wg(dm, scope)
    if not dm.arenas.decls.is_valid_id(sd) or not dm.arenas.decls.has_signature(
        sd
    ):
        return DeclId.INVALID
    var ssig = dm.arenas.decls.get_signature(sd).copy()
    if ssig.members_scope.is_valid():
        var mhits = dm.arenas.scopes.lookup_local(ssig.members_scope, attr_sym)
        if len(mhits) > 0:
            return _unwrap_import_decl_wg(dm, mhits[0])
    var pds = dm.arenas.decls.decl_ids_view(ssig.param_decls)
    for i in range(len(pds)):
        if (
            dm.arenas.decls.is_valid_id(pds[i])
            and dm.arenas.decls.get_entry(pds[i]).name_sym == attr_sym
        ):
            return pds[i]
    return DeclId.INVALID


def _extract_self_attr_sym_wg(
    ast_idx: UInt32, expr_id: ExprId, dm: DeclMaterializer
) -> UInt32:
    if not expr_id.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return 0
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not u.is_valid():
        return 0
    var uk = dm.files.asts[Int(ast_idx)].get_expr(u).kind
    if case .attr_ref(b_e, attr_sym, _) = uk:
        var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(b_e)
        if not bu.is_valid():
            return 0
        var bk = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
        if case .self_type_lit() = bk:
            return attr_sym
        if case .decl_ref(bsym, _) = bk:
            if bsym == StringInterner.SYM_SELF_TYPE:
                return attr_sym
    return 0


def _is_std_len_call_wg(
    ast_idx: UInt32,
    cal_e: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Bool:
    var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(cal_e)
    if not cu.is_valid():
        return False
    var ck = dm.files.asts[Int(ast_idx)].get_expr(cu).kind
    if case .decl_ref(csym, _) = ck:
        if csym != StringInterner.SYM_LEN_LOWER:
            return False
        var hits = _lookup_lexical_then_prelude_wg(dm, diag, scope, csym)
        if len(hits) == 0:
            return False
        for hi in range(len(hits)):
            var hu = _unwrap_import_decl_wg(dm, hits[hi])
            if not (
                dm.arenas.decls.is_valid_id(hu)
                and dm.is_std_package_decl(hu)
                and dm.arenas.decls.get_entry(hu).name_sym
                == StringInterner.SYM_LEN_LOWER
            ):
                return False
        return True
    return False


def _is_type_of_call_wg(
    ast_idx: UInt32,
    cal_e: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Bool:
    var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(cal_e)
    if not cu.is_valid():
        return False
    var ck = dm.files.asts[Int(ast_idx)].get_expr(cu).kind
    if case .decl_ref(csym, _) = ck:
        if csym != StringInterner.SYM_TYPE_OF:
            return False
        var hits = _lookup_lexical_then_prelude_wg(dm, diag, scope, csym)
        if len(hits) == 0:
            return True
        for hi in range(len(hits)):
            var hu = _unwrap_import_decl_wg(dm, hits[hi])
            if not (
                dm.arenas.decls.is_valid_id(hu) and dm.is_std_package_decl(hu)
            ):
                return False
        return True
    return False


def _is_decl_ref_safe_operand_wg(
    sym: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    require_cmp_safe: Bool,
) -> Bool:
    var hits = _lookup_lexical_then_prelude_wg(dm, diag, scope, sym)
    if len(hits) == 0:
        return True
    var d = _unwrap_import_decl_wg(dm, hits[0])
    if not dm.arenas.decls.is_valid_id(d):
        return True
    var de = dm.arenas.decls.get_entry(d).copy()
    if (
        de.kind == DeclKind.param_decl
        or de.kind == DeclKind.field_decl
        or de.kind == DeclKind.var_decl
    ):
        if dm.arenas.decls.has_signature(d):
            var dt = dm.arenas.decls.get_signature(d).type_id
            if _is_float_type_wg(dm, dt):
                return False
            if require_cmp_safe and not _is_safe_cmp_operand_type_wg(dm, dt):
                return False
    elif de.kind == DeclKind.alias_decl:
        if dm.arenas.decls.has_signature(d):
            var at = dm.arenas.decls.get_signature(d).type_id
            if _is_float_type_wg(dm, at):
                return False
    return True


def _check_alias_decl_eligible_wg(
    ad_in: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut visited_decls: Set[DeclId],
    depth: Int,
    bound_rt_syms: Set[UInt32],
) -> Bool:
    if depth > 10:
        return False
    var ad = _unwrap_import_decl_wg(dm, ad_in)
    if not dm.arenas.decls.is_valid_id(ad):
        return False
    if ad in visited_decls:
        return True
    visited_decls.add(ad)
    var ae = dm.arenas.decls.get_entry(ad).copy()
    if ae.kind != DeclKind.alias_decl:
        return dm.is_std_package_decl(ad)
    if dm.is_std_package_decl(ad):
        return True
    if dm.arenas.decls.has_signature(ad):
        var asig = dm.arenas.decls.get_signature(ad).copy()
        var pds = dm.arenas.decls.decl_ids_view(asig.param_decls)
        for pi in range(len(pds)):
            var pd = pds[pi]
            if dm.arenas.decls.is_valid_id(
                pd
            ) and dm.arenas.decls.has_signature(pd):
                if not _is_safe_alias_param_type_wg(
                    dm, dm.arenas.decls.get_signature(pd).type_id
                ):
                    return False
        var psp = dm.arenas.decls.get_param_specs(ad)
        if not psp.is_empty():
            var pv = dm.arenas.types.fn_param_slice_view(psp)
            for pi in range(len(pv)):
                if not _is_safe_alias_param_type_wg(dm, pv[pi].type_id):
                    return False
        var at = dm.arenas.types.resolve_canonical(asig.type_id)
        if at.is_valid() and Int(at.raw) < Int(dm.arenas.types.count()):
            if case .generator_type(_, bt, _) = dm.arenas.types.get(at).kind:
                at = dm.arenas.types.resolve_canonical(bt)
            if _is_float_type_wg(dm, at):
                return False
    var ref_opt = dm.decl_ast_ref.find(ad)
    if not ref_opt:
        return True
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return True
    var aidx = dm.files.entries[Int(fid.raw)].ast_idx
    if aidx == 0xFFFF_FFFF or Int(aidx) >= len(dm.files.asts):
        return True
    var sk = dm.files.asts[Int(aidx)].get_stmt(sid).kind
    if case .comptime_decl(cdi) = sk:
        var cd = dm.files.asts[Int(aidx)].get_comptime_decl(cdi)
        var a_scope = ae.scope
        if dm.arenas.decls.has_signature(ad):
            var ams = dm.arenas.decls.get_signature(ad).members_scope
            if ams.is_valid():
                a_scope = ams
        if cd.init_expr.is_valid():
            return _check_expr_safe_in_alias_wg(
                aidx,
                cd.init_expr,
                a_scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            )
    return True


def _is_safe_std_type_ctor_kind_wg(kind: StdSymbolKind) -> Bool:
    """Allowlist of `std` type/struct/alias kinds safe to construct or invoke
    static methods on in AST `where` alias evaluation — strictly excluding
    floats/SIMD/Scalar."""
    return (
        StdSymbols.is_int_scalar_kind(kind)
        or kind == StdSymbolKind.int_literal
        or kind == StdSymbolKind.dtype
        or kind == StdSymbolKind.type_list
        or kind == StdSymbolKind.parameter_list
        or kind == StdSymbolKind.variadic
    )


def _is_safe_std_dtype_int_or_bool_expr_wg(
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Bool:
    """Returns True strictly when `expr_id` is `std.DType.<int_or_bool_member>`.
    """
    if not expr_id.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return False
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not u.is_valid():
        return False
    var uk = dm.files.asts[Int(ast_idx)].get_expr(u).kind
    if case .attr_ref(b_e, msym, _) = uk:
        var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(b_e)
        if not bu.is_valid():
            return False
        var buk = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
        if case .decl_ref(bsym, _) = buk:
            var hits = _lookup_lexical_then_prelude_wg(dm, diag, scope, bsym)
            if len(hits) == 0:
                return False
            var bd = _unwrap_import_decl_wg(dm, hits[0])
            if not dm.arenas.std_symbols.is_kind(bd, StdSymbolKind.dtype):
                return False
            var mnm = dm.arenas.interner.resolve_ref(msym)
            return (
                mnm == "bool"
                or mnm == "int"
                or mnm == "uint"
                or mnm == "int8"
                or mnm == "int16"
                or mnm == "int32"
                or mnm == "int64"
                or mnm == "uint8"
                or mnm == "uint16"
                or mnm == "uint32"
                or mnm == "uint64"
            )
    return False


def _std_fn_decl_returns_float_wg(dm: DeclMaterializer, fd: DeclId) -> Bool:
    if not dm.arenas.decls.has_signature(fd):
        return False
    var ft = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(fd).type_id
    )
    var hops = 0
    while (
        hops < 4
        and ft.is_valid()
        and Int(ft.raw) < Int(dm.arenas.types.count())
    ):
        hops += 1
        var tk = dm.arenas.types.get(ft).kind
        if case .generator_type(_, inner, _) = tk:
            ft = dm.arenas.types.resolve_canonical(inner)
        elif case .fn_type(_, _, ret_t, _) = tk:
            return _is_float_type_wg(dm, ret_t)
        else:
            break
    return False


def _is_safe_std_call_target_decl_wg(
    d_in: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut visited_decls: Set[DeclId],
    depth: Int,
    bound_rt_syms: Set[UInt32],
) -> Bool:
    if depth > 10:
        return False
    var hu = _unwrap_import_decl_wg(dm, d_in)
    if not dm.arenas.decls.is_valid_id(hu):
        return False
    var he = dm.arenas.decls.get_entry(hu).copy()
    if dm.is_std_package_decl(hu):
        if he.kind == DeclKind.fn_decl:
            return not _std_fn_decl_returns_float_wg(dm, hu)
        if he.kind == DeclKind.struct_decl or he.kind == DeclKind.alias_decl:
            return _is_safe_std_type_ctor_kind_wg(
                dm.arenas.std_symbols.kind_of_decl(hu)
            )
        return False
    if he.kind == DeclKind.alias_decl:
        if hu in visited_decls:
            return False
        visited_decls.add(hu)
        var ref_opt = dm.decl_ast_ref.find(hu)
        if not ref_opt:
            return False
        var fid = ref_opt.value()[0]
        var sid = ref_opt.value()[1]
        if not dm.files.has_file(fid):
            return False
        var aidx = dm.files.entries[Int(fid.raw)].ast_idx
        if aidx == 0xFFFF_FFFF or Int(aidx) >= len(dm.files.asts):
            return False
        var sk = dm.files.asts[Int(aidx)].get_stmt(sid).kind
        if case .comptime_decl(cdi) = sk:
            var cd = dm.files.asts[Int(aidx)].get_comptime_decl(cdi)
            var a_scope = he.scope
            if dm.arenas.decls.has_signature(hu):
                var ams = dm.arenas.decls.get_signature(hu).members_scope
                if ams.is_valid():
                    a_scope = ams
            if cd.init_expr.is_valid():
                return _is_safe_call_callee_wg(
                    aidx,
                    cd.init_expr,
                    a_scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                )
        return False
    return False


def _is_safe_std_method_receiver_type_wg(
    dm: DeclMaterializer, tid: TypeId
) -> Bool:
    """Rejects trait/type/meta receivers (`PredAlias[T, n] = T.pred(n)`),
    allowing ONLY concrete value parameter types (`DType`, `TypeList`,
    `ParameterList`, `param_list_type`, safe int/bool/string)."""
    if not tid.is_valid():
        return False
    var ct = dm.arenas.types.resolve_canonical(tid)
    var hops = 0
    while (
        hops < 6
        and ct.is_valid()
        and Int(ct.raw) < Int(dm.arenas.types.count())
    ):
        hops += 1
        var tk = dm.arenas.types.get(ct).kind
        if case .ref_type(inner, _, _) = tk:
            ct = dm.arenas.types.resolve_canonical(inner)
        elif case .generator_type(_, inner, _) = tk:
            ct = dm.arenas.types.resolve_canonical(inner)
        else:
            break
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .type_type()
            | .meta_type(_)
            | .trait_type(_)
            | .trait_intersection(_)
            | .some_trait(_)
            | .param_decl_type(_)
            | .param_index_type(_, _)
        ):
            return False
        case _:
            return _is_safe_cmp_operand_type_wg(dm, ct)


def _is_safe_std_method_receiver_wg(
    ast_idx: UInt32,
    recv_e: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut visited_decls: Set[DeclId],
    depth: Int,
    bound_rt_syms: Set[UInt32],
) -> Bool:
    """Strictly verifies that the receiver `b_e` of a method call `b_e.m(...)`
    or `b_e.m[...](...)` is a safe `std` type/module or a `std`/variadic value
    (`DType`, `TypeList`, `ParameterList`, `param_list_type`), rejecting ALL
    non-std user struct static/instance methods (`Helper.my_pred`) and floats.
    """
    if (
        depth > 10
        or not recv_e.is_valid()
        or Int(ast_idx) >= len(dm.files.asts)
    ):
        return False
    var ru = dm.files.asts[Int(ast_idx)].unwrap_parens(recv_e)
    if not ru.is_valid():
        return False
    var rk = dm.files.asts[Int(ast_idx)].get_expr(ru).kind
    match rk:
        case .self_type_lit():
            var enc_sd = _resolve_enclosing_struct_decl_wg(dm, scope)
            return _is_safe_std_type_ctor_kind_wg(
                dm.arenas.std_symbols.kind_of_decl(enc_sd)
            )
        case .decl_ref(bsym, _):
            var bsym_v: UInt32 = bsym
            if bsym_v == StringInterner.SYM_SELF_TYPE:
                var enc_sd = _resolve_enclosing_struct_decl_wg(dm, scope)
                return _is_safe_std_type_ctor_kind_wg(
                    dm.arenas.std_symbols.kind_of_decl(enc_sd)
                )
            var hits = _lookup_lexical_then_prelude_wg(dm, diag, scope, bsym_v)
            if len(hits) == 0:
                return False
            var bd = _unwrap_import_decl_wg(dm, hits[0])
            if not dm.arenas.decls.is_valid_id(bd):
                return False
            var be = dm.arenas.decls.get_entry(bd).copy()
            if dm.is_std_package_decl(bd):
                if (
                    be.kind == DeclKind.module_decl
                    or be.kind == DeclKind.package_decl
                ):
                    return True
                if (
                    be.kind == DeclKind.struct_decl
                    or be.kind == DeclKind.alias_decl
                    or be.kind == DeclKind.trait_decl
                ):
                    return _is_safe_std_type_ctor_kind_wg(
                        dm.arenas.std_symbols.kind_of_decl(bd)
                    )
                return False
            if (
                be.kind == DeclKind.param_decl
                or be.kind == DeclKind.field_decl
                or be.kind == DeclKind.var_decl
            ):
                if not dm.arenas.decls.has_signature(bd):
                    return False
                return _is_safe_std_method_receiver_type_wg(
                    dm, dm.arenas.decls.get_signature(bd).type_id
                )
            if be.kind == DeclKind.alias_decl:
                if bd in visited_decls:
                    return False
                visited_decls.add(bd)
                var ref_opt = dm.decl_ast_ref.find(bd)
                if not ref_opt:
                    return False
                var fid = ref_opt.value()[0]
                var sid = ref_opt.value()[1]
                if not dm.files.has_file(fid):
                    return False
                var aidx = dm.files.entries[Int(fid.raw)].ast_idx
                if aidx == 0xFFFF_FFFF or Int(aidx) >= len(dm.files.asts):
                    return False
                var sk_b = dm.files.asts[Int(aidx)].get_stmt(sid).kind
                if case .comptime_decl(cdi) = sk_b:
                    var cd = dm.files.asts[Int(aidx)].get_comptime_decl(cdi)
                    var a_scope = be.scope
                    if dm.arenas.decls.has_signature(bd):
                        var ams = dm.arenas.decls.get_signature(
                            bd
                        ).members_scope
                        if ams.is_valid():
                            a_scope = ams
                    if cd.init_expr.is_valid():
                        return _is_safe_std_method_receiver_wg(
                            aidx,
                            cd.init_expr,
                            a_scope,
                            dm,
                            diag,
                            visited_decls,
                            depth + 1,
                            bound_rt_syms,
                        )
            return False
        case .attr_ref(inner_b, _, _):
            var sa_sym = _extract_self_attr_sym_wg(ast_idx, ru, dm)
            if sa_sym != 0:
                var md = _lookup_self_attr_decl_wg(dm, scope, sa_sym)
                if not dm.arenas.decls.is_valid_id(md):
                    return False
                var me = dm.arenas.decls.get_entry(md).copy()
                if (
                    me.kind == DeclKind.param_decl
                    or me.kind == DeclKind.field_decl
                    or me.kind == DeclKind.var_decl
                ):
                    if not dm.arenas.decls.has_signature(md):
                        return False
                    return _is_safe_std_method_receiver_type_wg(
                        dm, dm.arenas.decls.get_signature(md).type_id
                    )
                if me.kind == DeclKind.alias_decl:
                    if dm.is_std_package_decl(md):
                        if _is_safe_std_type_ctor_kind_wg(
                            dm.arenas.std_symbols.kind_of_decl(md)
                        ):
                            return True
                        if dm.arenas.decls.has_signature(
                            md
                        ) and _is_safe_std_method_receiver_type_wg(
                            dm, dm.arenas.decls.get_signature(md).type_id
                        ):
                            return True
                        return False
                    if md in visited_decls:
                        return False
                    visited_decls.add(md)
                    var ref_opt = dm.decl_ast_ref.find(md)
                    if not ref_opt:
                        return False
                    var fid = ref_opt.value()[0]
                    var sid = ref_opt.value()[1]
                    if not dm.files.has_file(fid):
                        return False
                    var aidx = dm.files.entries[Int(fid.raw)].ast_idx
                    if aidx == 0xFFFF_FFFF or Int(aidx) >= len(dm.files.asts):
                        return False
                    var sk_m = dm.files.asts[Int(aidx)].get_stmt(sid).kind
                    if case .comptime_decl(cdi) = sk_m:
                        var cd = dm.files.asts[Int(aidx)].get_comptime_decl(cdi)
                        var a_scope = me.scope
                        if dm.arenas.decls.has_signature(md):
                            var ams = dm.arenas.decls.get_signature(
                                md
                            ).members_scope
                            if ams.is_valid():
                                a_scope = ams
                        if cd.init_expr.is_valid():
                            return _is_safe_std_method_receiver_wg(
                                aidx,
                                cd.init_expr,
                                a_scope,
                                dm,
                                diag,
                                visited_decls,
                                depth + 1,
                                bound_rt_syms,
                            )
                return False
            return _is_safe_std_method_receiver_wg(
                ast_idx,
                inner_b,
                scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            )
        case .subscript(sub_b, sub_args):
            var av = dm.files.asts[Int(ast_idx)].view_call_args(sub_args)
            var arg_exprs = List[ExprId](capacity=len(av))
            for ai in range(len(av)):
                arg_exprs.append(av[ai].value)
            for ai in range(len(arg_exprs)):
                if not _check_expr_safe_in_alias_wg(
                    ast_idx,
                    arg_exprs[ai],
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                ):
                    return False
            return _is_safe_std_method_receiver_wg(
                ast_idx,
                sub_b,
                scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            )
        case .call(cal_e, call_args):
            var av = dm.files.asts[Int(ast_idx)].view_call_args(call_args)
            var arg_exprs = List[ExprId](capacity=len(av))
            for ai in range(len(av)):
                arg_exprs.append(av[ai].value)
            for ai in range(len(arg_exprs)):
                if not _check_expr_safe_in_alias_wg(
                    ast_idx,
                    arg_exprs[ai],
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                ):
                    return False
            return _is_safe_call_callee_wg(
                ast_idx,
                cal_e,
                scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            )
        case _:
            return False


def _is_safe_call_callee_wg(
    ast_idx: UInt32,
    cal_e: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut visited_decls: Set[DeclId],
    depth: Int,
    bound_rt_syms: Set[UInt32],
) -> Bool:
    if depth > 10 or not cal_e.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return False
    var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(cal_e)
    if not cu.is_valid():
        return False
    var ck = dm.files.asts[Int(ast_idx)].get_expr(cu).kind
    match ck:
        case .decl_ref(csym, _):
            var hits = _lookup_lexical_then_prelude_wg(dm, diag, scope, csym)
            if len(hits) == 0:
                return False
            for hi in range(len(hits)):
                if not _is_safe_std_call_target_decl_wg(
                    hits[hi], dm, diag, visited_decls, depth + 1, bound_rt_syms
                ):
                    return False
            return True
        case .attr_ref(b_e, attr_sym, _):
            if not _is_safe_std_method_receiver_wg(
                ast_idx,
                b_e,
                scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            ):
                return False
            # If base is a `std` module/package, reject calling float/SIMD ctors
            var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(b_e)
            if bu.is_valid():
                var buk_m = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
                if case .decl_ref(bsym, _) = buk_m:
                    var bhits = _lookup_lexical_then_prelude_wg(
                        dm, diag, scope, bsym
                    )
                    if len(bhits) > 0:
                        var bd = _unwrap_import_decl_wg(dm, bhits[0])
                        if (
                            dm.arenas.decls.is_valid_id(bd)
                            and dm.is_std_package_decl(bd)
                            and (
                                dm.arenas.decls.get_entry(bd).kind
                                == DeclKind.module_decl
                                or dm.arenas.decls.get_entry(bd).kind
                                == DeclKind.package_decl
                            )
                        ):
                            if dm.arenas.decls.has_signature(bd):
                                var bms = dm.arenas.decls.get_signature(
                                    bd
                                ).members_scope
                                if bms.is_valid():
                                    var mhits = dm.arenas.scopes.lookup_local(
                                        bms, attr_sym
                                    )
                                    if len(mhits) > 0:
                                        return _is_safe_std_call_target_decl_wg(
                                            mhits[0],
                                            dm,
                                            diag,
                                            visited_decls,
                                            depth + 1,
                                            bound_rt_syms,
                                        )
            return True
        case .subscript(sb, sub_args_span):
            var sav = dm.files.asts[Int(ast_idx)].view_call_args(sub_args_span)
            var s_exprs = List[ExprId](capacity=len(sav))
            for ai in range(len(sav)):
                s_exprs.append(sav[ai].value)
            for ai in range(len(s_exprs)):
                if not _check_expr_safe_in_alias_wg(
                    ast_idx,
                    s_exprs[ai],
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                ):
                    return False
            var sbu = dm.files.asts[Int(ast_idx)].unwrap_parens(sb)
            if not sbu.is_valid():
                return False
            var sbuk = dm.files.asts[Int(ast_idx)].get_expr(sbu).kind
            match sbuk:
                case .decl_ref(ssym, _):
                    var hits = _lookup_lexical_then_prelude_wg(
                        dm, diag, scope, ssym
                    )
                    if len(hits) == 0:
                        return False
                    for hi in range(len(hits)):
                        var sd0 = _unwrap_import_decl_wg(dm, hits[hi])
                        if not dm.arenas.decls.is_valid_id(sd0):
                            return False
                        var sk0 = dm.arenas.std_symbols.kind_of_decl(sd0)
                        if (
                            sk0 == StdSymbolKind.simd
                            or sk0 == StdSymbolKind.scalar
                        ):
                            if len(
                                s_exprs
                            ) == 0 or not _is_safe_std_dtype_int_or_bool_expr_wg(
                                ast_idx, s_exprs[0], scope, dm, diag
                            ):
                                return False
                        elif not _is_safe_std_call_target_decl_wg(
                            sd0,
                            dm,
                            diag,
                            visited_decls,
                            depth + 1,
                            bound_rt_syms,
                        ):
                            return False
                    return True
                case .attr_ref(b_e, _, _):
                    return _is_safe_std_method_receiver_wg(
                        ast_idx,
                        b_e,
                        scope,
                        dm,
                        diag,
                        visited_decls,
                        depth + 1,
                        bound_rt_syms,
                    )
                case _:
                    return False
        case _:
            return False


def _check_expr_safe_in_alias_wg(
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut visited_decls: Set[DeclId],
    depth: Int,
    bound_rt_syms: Set[UInt32],
) -> Bool:
    if (
        depth > 14
        or not expr_id.is_valid()
        or Int(ast_idx) >= len(dm.files.asts)
    ):
        return False
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not u.is_valid():
        return False
    var uk = dm.files.asts[Int(ast_idx)].get_expr(u).kind
    match uk:
        case .float_lit(_):
            return False
        case (
            .int_lit(_, _, _)
            | .bool_lit(_)
            | .string_lit(_, _)
            | .none_lit()
            | .ellipsis_lit()
            | .discard_lit()
            | .self_type_lit()
        ):
            return True
        case .decl_ref(sym, _):
            var sym_v: UInt32 = sym
            if not _is_decl_ref_safe_operand_wg(sym_v, scope, dm, diag, False):
                return False
            var hits = _lookup_lexical_then_prelude_wg(dm, diag, scope, sym_v)
            if len(hits) > 0:
                var d = _unwrap_import_decl_wg(dm, hits[0])
                if dm.arenas.decls.is_valid_id(d):
                    if dm.arenas.decls.get_entry(d).kind == DeclKind.alias_decl:
                        return _check_alias_decl_eligible_wg(
                            d, dm, diag, visited_decls, depth + 1, bound_rt_syms
                        )
            return True
        case .attr_ref(b_e, attr_sym, _):
            var sa_sym = _extract_self_attr_sym_wg(ast_idx, u, dm)
            if sa_sym != 0:
                return _is_self_attr_safe_wg(
                    sa_sym,
                    scope,
                    dm,
                    diag,
                    require_bool_only=False,
                    visited_decls=visited_decls,
                    depth=depth + 1,
                    bound_rt_syms=bound_rt_syms,
                )
            _ = attr_sym
            return _check_expr_safe_in_alias_wg(
                ast_idx,
                b_e,
                scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            )
        case .unary_op(_, inner_e):
            return _check_expr_safe_in_alias_wg(
                ast_idx,
                inner_e,
                scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            )
        case .binary_op(bop, lhs_e, rhs_e):
            if bop == AstBinaryOp.pow:
                # R1-GAP-3: Constant integer literal powers (`where 2 ** 3 == 8`)
                # are decidable; symbolic powers (`where n ** 2 == 16`) remain inconclusive.
                var lu_p = dm.files.asts[Int(ast_idx)].unwrap_parens(lhs_e)
                var ru_p = dm.files.asts[Int(ast_idx)].unwrap_parens(rhs_e)
                var l_lit_ok = False
                var r_lit_ok = False
                if lu_p.is_valid():
                    var luk_p = dm.files.asts[Int(ast_idx)].get_expr(lu_p).kind
                    if case .int_lit(_, _, _) = luk_p:
                        l_lit_ok = True
                    elif case .unary_op(uop_lp, in_lp) = luk_p:
                        if uop_lp == AstUnaryOp.neg or uop_lp == AstUnaryOp.pos:
                            var in_lpu = dm.files.asts[
                                Int(ast_idx)
                            ].unwrap_parens(in_lp)
                            if in_lpu.is_valid():
                                if case .int_lit(_, _, _) = (
                                    dm.files.asts[Int(ast_idx)]
                                    .get_expr(in_lpu)
                                    .kind
                                ):
                                    l_lit_ok = True
                if ru_p.is_valid():
                    var ruk_p = dm.files.asts[Int(ast_idx)].get_expr(ru_p).kind
                    if case .int_lit(rv_lit, _, _) = ruk_p:
                        if rv_lit <= 62:
                            r_lit_ok = True
                    elif case .unary_op(uop_rp, in_rp) = ruk_p:
                        if uop_rp == AstUnaryOp.neg or uop_rp == AstUnaryOp.pos:
                            var in_rpu = dm.files.asts[
                                Int(ast_idx)
                            ].unwrap_parens(in_rp)
                            if in_rpu.is_valid():
                                if case .int_lit(rv_lit2, _, _) = (
                                    dm.files.asts[Int(ast_idx)]
                                    .get_expr(in_rpu)
                                    .kind
                                ):
                                    if rv_lit2 <= 62:
                                        r_lit_ok = True
                if l_lit_ok and r_lit_ok:
                    return True
                return False
            var is_cmp = (
                bop == AstBinaryOp.cmp_eq
                or bop == AstBinaryOp.cmp_ne
                or bop == AstBinaryOp.cmp_lt
                or bop == AstBinaryOp.cmp_le
                or bop == AstBinaryOp.cmp_gt
                or bop == AstBinaryOp.cmp_ge
            )
            if is_cmp:
                var lu = dm.files.asts[Int(ast_idx)].unwrap_parens(lhs_e)
                var ru = dm.files.asts[Int(ast_idx)].unwrap_parens(rhs_e)
                if lu.is_valid():
                    var luk = dm.files.asts[Int(ast_idx)].get_expr(lu).kind
                    if case .decl_ref(lsym, _) = luk:
                        if not _is_decl_ref_safe_operand_wg(
                            lsym, scope, dm, diag, True
                        ):
                            return False
                if ru.is_valid():
                    var ruk = dm.files.asts[Int(ast_idx)].get_expr(ru).kind
                    if case .decl_ref(rsym, _) = ruk:
                        if not _is_decl_ref_safe_operand_wg(
                            rsym, scope, dm, diag, True
                        ):
                            return False
            return _check_expr_safe_in_alias_wg(
                ast_idx,
                lhs_e,
                scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            ) and _check_expr_safe_in_alias_wg(
                ast_idx,
                rhs_e,
                scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            )
        case .if_else(cond_e, then_e, else_e):
            return (
                _check_expr_safe_in_alias_wg(
                    ast_idx,
                    cond_e,
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                )
                and _check_expr_safe_in_alias_wg(
                    ast_idx,
                    then_e,
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                )
                and _check_expr_safe_in_alias_wg(
                    ast_idx,
                    else_e,
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                )
            )
        case .subscript(base_e, args_span):
            var av = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
            var arg_exprs = List[ExprId](capacity=len(av))
            for ai in range(len(av)):
                arg_exprs.append(av[ai].value)
            for ai in range(len(arg_exprs)):
                if not _check_expr_safe_in_alias_wg(
                    ast_idx,
                    arg_exprs[ai],
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                ):
                    return False
            var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
            if not bu.is_valid():
                return False
            var buk = dm.files.asts[Int(ast_idx)].get_expr(bu).kind
            if case .decl_ref(bsym, _) = buk:
                var hits = _lookup_lexical_then_prelude_wg(
                    dm, diag, scope, bsym
                )
                if len(hits) > 0:
                    var bd = _unwrap_import_decl_wg(dm, hits[0])
                    if dm.arenas.decls.is_valid_id(bd):
                        var bk = dm.arenas.decls.get_entry(bd).kind
                        if bk == DeclKind.alias_decl:
                            return _check_alias_decl_eligible_wg(
                                bd,
                                dm,
                                diag,
                                visited_decls,
                                depth + 1,
                                bound_rt_syms,
                            )
                        if bk == DeclKind.fn_decl:
                            return dm.is_std_package_decl(bd)
            return _check_expr_safe_in_alias_wg(
                ast_idx,
                bu,
                scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            )
        case .call(cal_e, args_span):
            var av = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
            var arg_exprs = List[ExprId](capacity=len(av))
            for ai in range(len(av)):
                arg_exprs.append(av[ai].value)
            if _is_type_of_call_wg(ast_idx, cal_e, scope, dm, diag):
                if len(arg_exprs) != 1 or len(bound_rt_syms) == 0:
                    return False
                var au = dm.files.asts[Int(ast_idx)].unwrap_parens(arg_exprs[0])
                if not au.is_valid():
                    return False
                var auk = dm.files.asts[Int(ast_idx)].get_expr(au).kind
                if case .decl_ref(asym, _) = auk:
                    return asym in bound_rt_syms
                return False
            if not _is_safe_call_callee_wg(
                ast_idx,
                cal_e,
                scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            ):
                return False
            for ai in range(len(arg_exprs)):
                if not _check_expr_safe_in_alias_wg(
                    ast_idx,
                    arg_exprs[ai],
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                ):
                    return False
            return True
        case .magic_call(mk, args_span):
            var av = dm.files.asts[Int(ast_idx)].view_call_args(args_span)
            var arg_exprs = List[ExprId](capacity=len(av))
            for ai in range(len(av)):
                arg_exprs.append(av[ai].value)
            if mk == AstMagicKind.magic_type_of:
                if len(arg_exprs) != 1 or len(bound_rt_syms) == 0:
                    return False
                var au = dm.files.asts[Int(ast_idx)].unwrap_parens(arg_exprs[0])
                if not au.is_valid():
                    return False
                var auk = dm.files.asts[Int(ast_idx)].get_expr(au).kind
                if case .decl_ref(asym, _) = auk:
                    return asym in bound_rt_syms
                return False
            if mk == AstMagicKind.magic_conforms_to:
                for ai in range(len(arg_exprs)):
                    if not _check_expr_safe_in_alias_wg(
                        ast_idx,
                        arg_exprs[ai],
                        scope,
                        dm,
                        diag,
                        visited_decls,
                        depth + 1,
                        bound_rt_syms,
                    ):
                        return False
                return True
            return False
        case .chained_cmp(ops_sp, _):
            var ov = dm.files.asts[Int(ast_idx)].view_expr_ids(ops_sp)
            var op_exprs = List[ExprId](capacity=len(ov))
            for oi in range(len(ov)):
                op_exprs.append(ov[oi])
            for oi in range(len(op_exprs)):
                var ou = dm.files.asts[Int(ast_idx)].unwrap_parens(op_exprs[oi])
                if ou.is_valid():
                    var ouk = dm.files.asts[Int(ast_idx)].get_expr(ou).kind
                    if case .decl_ref(osym, _) = ouk:
                        if not _is_decl_ref_safe_operand_wg(
                            osym, scope, dm, diag, True
                        ):
                            return False
                if not _check_expr_safe_in_alias_wg(
                    ast_idx,
                    op_exprs[oi],
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                ):
                    return False
            return True
        case _:
            return False


def _is_self_attr_safe_wg(
    attr_sym: UInt32,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    require_bool_only: Bool,
    mut visited_decls: Set[DeclId],
    depth: Int,
    bound_rt_syms: Set[UInt32],
) -> Bool:
    var md = _lookup_self_attr_decl_wg(dm, scope, attr_sym)
    if not dm.arenas.decls.is_valid_id(md):
        return False
    var me = dm.arenas.decls.get_entry(md).copy()
    if (
        me.kind == DeclKind.param_decl
        or me.kind == DeclKind.field_decl
        or me.kind == DeclKind.var_decl
    ):
        if not dm.arenas.decls.has_signature(md):
            return False
        var mt = dm.arenas.decls.get_signature(md).type_id
        if require_bool_only:
            return is_std_bool_struct_type_wg(dm, mt)
        return _is_safe_cmp_operand_type_wg(dm, mt)
    if me.kind == DeclKind.alias_decl:
        if dm.arenas.decls.has_signature(md):
            var at = dm.arenas.types.resolve_canonical(
                dm.arenas.decls.get_signature(md).type_id
            )
            if at.is_valid() and Int(at.raw) < Int(dm.arenas.types.count()):
                var ak = dm.arenas.types.get(at).kind
                var is_placeholder = False
                match ak:
                    case .type_type() | .type_projection(_, _, _):
                        is_placeholder = True
                    case _:
                        pass
                if not is_placeholder:
                    if require_bool_only:
                        if not is_std_bool_struct_type_wg(dm, at):
                            return False
                    elif not _is_safe_cmp_operand_type_wg(dm, at):
                        return False
        return _check_alias_decl_eligible_wg(
            md, dm, diag, visited_decls, depth + 1, bound_rt_syms
        )
    return False


def _is_simple_int_or_len_expr_ast_wg(
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut visited_decls: Set[DeclId],
    depth: Int,
    bound_rt_syms: Set[UInt32],
) -> Bool:
    if not expr_id.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return False
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not u.is_valid():
        return False
    var uk = dm.files.asts[Int(ast_idx)].get_expr(u).kind
    match uk:
        case .int_lit(_, _, _):
            return True
        case .decl_ref(dsym, _):
            return _is_decl_ref_safe_operand_wg(dsym, scope, dm, diag, True)
        case .call(cal_e, _):
            return _is_std_len_call_wg(ast_idx, cal_e, scope, dm, diag)
        case .attr_ref(base_e, attr_sym, _):
            if (
                attr_sym == StringInterner.SYM_LENGTH
                or attr_sym == StringInterner.SYM_SIZE
            ):
                var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
                if bu.is_valid():
                    if case .decl_ref(bsym, _) = (
                        dm.files.asts[Int(ast_idx)].get_expr(bu).kind
                    ):
                        var bhits = _lookup_lexical_then_prelude_wg(
                            dm, diag, scope, bsym
                        )
                        if len(bhits) > 0:
                            var bd = _unwrap_import_decl_wg(dm, bhits[0])
                            if dm.arenas.decls.is_valid_id(bd):
                                var be = dm.arenas.decls.get_entry(bd).copy()
                                if be.kind == DeclKind.param_decl:
                                    if bd in dm.variadic_param_decls:
                                        return True
                                    if dm.arenas.decls.has_signature(bd):
                                        var bpt = (
                                            dm.arenas.types.resolve_canonical(
                                                dm.arenas.decls.get_signature(
                                                    bd
                                                ).type_id
                                            )
                                        )
                                        if bpt.is_valid() and Int(
                                            bpt.raw
                                        ) < Int(dm.arenas.types.count()):
                                            match dm.arenas.types.get(bpt).kind:
                                                case .param_list_type(_):
                                                    return True
                                                case .struct_type(bsd_r, _):
                                                    var bsd = (
                                                        _unwrap_import_decl_wg(
                                                            dm, bsd_r
                                                        )
                                                    )
                                                    var bsk = dm.arenas.std_symbols.kind_of_decl(
                                                        bsd
                                                    )
                                                    if (
                                                        bsk
                                                        == StdSymbolKind.type_list
                                                        or bsk
                                                        == StdSymbolKind.parameter_list
                                                        or bsk
                                                        == StdSymbolKind.variadic_list
                                                    ):
                                                        return True
                                                case _:
                                                    pass
                                    var bpar = _unwrap_import_decl_wg(
                                        dm, be.parent_decl
                                    )
                                    if dm.arenas.decls.is_valid_id(
                                        bpar
                                    ) and dm.arenas.decls.has_signature(bpar):
                                        var bp_pds = (
                                            dm.arenas.decls.decl_ids_view(
                                                dm.arenas.decls.get_signature(
                                                    bpar
                                                ).param_decls
                                            )
                                        )
                                        var bp_sp = (
                                            dm.arenas.decls.get_param_specs(
                                                bpar
                                            )
                                        )
                                        if not bp_sp.is_empty():
                                            var bp_sv = dm.arenas.types.fn_param_slice_view(
                                                bp_sp
                                            )
                                            for bpi in range(
                                                min(len(bp_pds), len(bp_sv))
                                            ):
                                                if bp_pds[bpi] == bd:
                                                    var bpk = bp_sv[bpi].passing
                                                    if (
                                                        bpk
                                                        == PassingKind.variadic_types
                                                        or bpk
                                                        == PassingKind.variadic_vals
                                                    ):
                                                        return True
                                                    break
            var sa_sym = _extract_self_attr_sym_wg(ast_idx, u, dm)
            if sa_sym != 0:
                return _is_self_attr_safe_wg(
                    sa_sym,
                    scope,
                    dm,
                    diag,
                    require_bool_only=False,
                    visited_decls=visited_decls,
                    depth=depth + 1,
                    bound_rt_syms=bound_rt_syms,
                )
            return False
        case _:
            return False


def _ast_where_eligible_impl(
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut visited_decls: Set[DeclId],
    depth: Int,
    bound_rt_syms: Set[UInt32],
) -> Bool:
    if (
        depth > 8
        or not expr_id.is_valid()
        or Int(ast_idx) >= len(dm.files.asts)
    ):
        return False
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not u.is_valid():
        return False
    var uk = dm.files.asts[Int(ast_idx)].get_expr(u).kind
    match uk:
        case .bool_lit(_):
            return True
        case .subscript(_, _):
            return _check_expr_safe_in_alias_wg(
                ast_idx,
                u,
                scope,
                dm,
                diag,
                visited_decls,
                depth + 1,
                bound_rt_syms,
            )
        case .attr_ref(_, _, _):
            var sa_sym = _extract_self_attr_sym_wg(ast_idx, u, dm)
            if sa_sym == 0:
                return False
            return _is_self_attr_safe_wg(
                sa_sym,
                scope,
                dm,
                diag,
                require_bool_only=True,
                visited_decls=visited_decls,
                depth=depth + 1,
                bound_rt_syms=bound_rt_syms,
            )
        case .unary_op(uop, inner_e):
            if uop == AstUnaryOp.bool_not:
                return _ast_where_eligible_impl(
                    ast_idx,
                    inner_e,
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                )
            return False
        case .binary_op(bop, lhs_e, rhs_e):
            if bop == AstBinaryOp.bool_and or bop == AstBinaryOp.bool_or:
                return _ast_where_eligible_impl(
                    ast_idx,
                    lhs_e,
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                ) and _ast_where_eligible_impl(
                    ast_idx,
                    rhs_e,
                    scope,
                    dm,
                    diag,
                    visited_decls,
                    depth + 1,
                    bound_rt_syms,
                )
            if (
                bop == AstBinaryOp.cmp_eq
                or bop == AstBinaryOp.cmp_ne
                or bop == AstBinaryOp.cmp_lt
                or bop == AstBinaryOp.cmp_le
                or bop == AstBinaryOp.cmp_gt
                or bop == AstBinaryOp.cmp_ge
            ):
                var l_sym = _extract_self_attr_sym_wg(ast_idx, lhs_e, dm)
                var r_sym = _extract_self_attr_sym_wg(ast_idx, rhs_e, dm)
                if (
                    l_sym != 0
                    and _is_self_attr_safe_wg(
                        l_sym,
                        scope,
                        dm,
                        diag,
                        require_bool_only=False,
                        visited_decls=visited_decls,
                        depth=depth + 1,
                        bound_rt_syms=bound_rt_syms,
                    )
                    and _is_simple_int_or_len_expr_ast_wg(
                        ast_idx,
                        rhs_e,
                        scope,
                        dm,
                        diag,
                        visited_decls,
                        depth + 1,
                        bound_rt_syms,
                    )
                ):
                    return True
                if (
                    r_sym != 0
                    and _is_self_attr_safe_wg(
                        r_sym,
                        scope,
                        dm,
                        diag,
                        require_bool_only=False,
                        visited_decls=visited_decls,
                        depth=depth + 1,
                        bound_rt_syms=bound_rt_syms,
                    )
                    and _is_simple_int_or_len_expr_ast_wg(
                        ast_idx,
                        lhs_e,
                        scope,
                        dm,
                        diag,
                        visited_decls,
                        depth + 1,
                        bound_rt_syms,
                    )
                ):
                    return True
            return False
        case .call(cal_e, call_args_sp):
            if not call_args_sp.is_empty():
                return False
            var cu_wg = dm.files.asts[Int(ast_idx)].unwrap_parens(cal_e)
            if not cu_wg.is_valid():
                return False
            var cu_wg_k = dm.files.asts[Int(ast_idx)].get_expr(cu_wg).kind
            if case .subscript(sb_wg, _) = cu_wg_k:
                var sbu_wg = dm.files.asts[Int(ast_idx)].unwrap_parens(sb_wg)
                if sbu_wg.is_valid():
                    var sbu_wg_k = (
                        dm.files.asts[Int(ast_idx)].get_expr(sbu_wg).kind
                    )
                    if case .attr_ref(rec_wg, msym_wg, _) = sbu_wg_k:
                        var mname_wg = dm.arenas.interner.resolve_ref(msym_wg)
                        if (
                            mname_wg == "contains"
                            or mname_wg == "all"
                            or mname_wg == "any"
                        ):
                            var rec_u = dm.files.asts[
                                Int(ast_idx)
                            ].unwrap_parens(rec_wg)
                            if rec_u.is_valid():
                                return _is_safe_std_method_receiver_wg(
                                    ast_idx,
                                    rec_u,
                                    scope,
                                    dm,
                                    diag,
                                    visited_decls,
                                    depth + 1,
                                    bound_rt_syms,
                                )
            return False
        case _:
            return False


def ast_where_eligible_for_comptime_fallback(
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    bound_rt_syms: Set[UInt32] = Set[UInt32](),
) -> Bool:
    """Strict allowlist for speculative AST `where` fallback evaluation: permits
    ONLY verified parametric comptime alias subscripts (`AllSameInput[...]`,
    `Same[type_of(x), Int]` when `x` is bound), `Self.<attr>` `std.Bool`
    predicates (`Self.all_dims_known`), and `Self.<attr>` integer/`std.len`
    comparisons (`Self.flat_rank == len(slices)`), preserving `propositions.mojo`'s
    exact `where-inconclusive` soundness for floats/NaN, user struct `==`,
    non-`std.Bool` wrappers, local `def len` shadows, and non-std user functions
    (`04 §3.3`, `09 §1`)."""
    var visited_decls = Set[DeclId]()
    return _ast_where_eligible_impl(
        ast_idx, expr_id, scope, dm, diag, visited_decls, 0, bound_rt_syms
    )
