"""Phase 5 Layer 1: `MatchCoveringSpace` exhaustiveness and unreachable-arm
engine (`08-value-semantics-and-lifetimes.md` §4.2 #3).

Models pattern spaces across `closed`, `unit_payload`, `open_ctors`,
`finite_ctors`, `product` (capped at `1024` cells), `literal_set`, and
`too_complex` in a flat arena (`SpaceArena`, zero recursive union types),
honoring non-covering guarded arms (`case P if cond:`), OR-patterns
(`P1 | P2`), nested constructor/tuple patterns, and `_enum_is_exhaustive`.
"""

from std.collections import (
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.ir.decls import DeclKind
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileId,
    FileSpan,
    ParamExprId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.interner import StringInterner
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
    subst_struct_field_type,
)
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstMatchCase,
    AstUnaryOp,
    FileAstArena,
)
from .lifecycle import std_decl_kind


comptime MAX_MATCH_PRODUCT_CELLS: Int = 1024
comptime MAX_MATCH_PRODUCT_ARITY: Int = 8
comptime SpaceId = UInt32


union CoveringSpace(Copyable, Movable):
    """Algebraic uncovered-pattern space node in `SpaceArena` (`08` §4.2 #3)."""

    case closed()
    case unit_payload()  # single 0-ary payload value (cleared by matching its ctor)
    case open_ctors()
    case finite_ctors(List[UInt32], List[SpaceId])
    case product(List[List[SpaceId]])
    case literal_set(List[String], Bool)  # (matched_keys, is_closed)
    case single_literal(String)  # exact literal cell from product splitting
    case too_complex()


struct SpaceArena(Copyable, Movable):
    """Flat arena of `CoveringSpace` nodes supporting nested finite/product spaces.
    """

    var nodes: List[CoveringSpace]

    def __init__(out self):
        self.nodes = List[CoveringSpace]()

    def __init__(out self, *, copy: Self):
        self.nodes = copy.nodes.copy()

    def alloc(mut self, var node: CoveringSpace) -> SpaceId:
        var sid = SpaceId(UInt32(len(self.nodes)))
        self.nodes.append(node^)
        return sid

    def is_closed(self, sid: SpaceId) -> Bool:
        if Int(sid) >= len(self.nodes):
            return False
        match self.nodes[Int(sid)]:
            case .closed():
                return True
            case .finite_ctors(cs, _):
                return len(cs) == 0
            case .product(rows):
                return len(rows) == 0
            case .literal_set(_, is_cl):
                return is_cl
            case _:
                return False

    def is_too_complex(self, sid: SpaceId) -> Bool:
        if Int(sid) >= len(self.nodes):
            return True
        if case .too_complex() = self.nodes[Int(sid)]:
            return True
        return False

    def cardinality_bound(self, sid: SpaceId) -> Int:
        if Int(sid) >= len(self.nodes):
            return MAX_MATCH_PRODUCT_CELLS + 1
        match self.nodes[Int(sid)]:
            case .closed():
                return 0
            case .unit_payload() | .single_literal(_):
                return 1
            case .finite_ctors(cs, _):
                return len(cs)
            case .product(rows):
                return len(rows)
            case .too_complex():
                return MAX_MATCH_PRODUCT_CELLS + 1
            case _:
                return 2


@fieldwise_init
struct MatchExhaustivenessResult(Copyable, Deinitable, Equatable):
    """Outcome returned to `LowerSemanticCF` (`cfg.mojo`) & tests."""

    var is_exhaustive: Bool
    var is_too_complex: Bool
    var missing_cases: List[String]
    var unreachable_arm_indices: List[Int]


def _canon_tid_ms(dm: DeclMaterializer, tid: TypeId) -> TypeId:
    var nt = Int(dm.arenas.types.count())
    if not tid.is_valid() or Int(tid.raw) >= nt:
        return TypeId.INVALID
    var ct = dm.arenas.types.resolve_canonical(tid)
    return ct if ct.is_valid() and Int(ct.raw) < nt else TypeId.INVALID


def _extract_param_type_args_ms(
    dm: DeclMaterializer, pspan: SliceSpan
) -> List[TypeId]:
    var out = List[TypeId]()
    var pv = dm.arenas.types.param_slice_view(pspan)
    var work = List[ParamExprId](capacity=len(pv))
    for i in range(len(pv) - 1, -1, -1):
        work.append(pv[i])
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
            case .value(.type_val(it)) | .type_param(it, _):
                out.append(it)
            case .value(.param_list_val(_, vspan)):
                var vv = dm.arenas.param_exprs.args_view(vspan)
                for vi in range(len(vv) - 1, -1, -1):
                    work.append(vv[vi])
            case .upcast(inner, _) | .downcast(inner, _) | .unpacked(
                inner
            ) | .value(.symbolic_param_expr(inner)):
                work.append(inner)
            case _:
                pass
    return out^


def _decl_is_marked_non_exhaustive(dm: DeclMaterializer, sd: DeclId) -> Bool:
    """True when `sd` declares `comptime _enum_is_exhaustive = False`."""
    if not dm.arenas.decls.is_valid_id(sd) or not dm.arenas.decls.has_signature(
        sd
    ):
        return False
    var ms = dm.arenas.decls.get_signature(sd).members_scope
    if not ms.is_valid():
        return False
    var sym_opt = dm.arenas.interner.lookup("_enum_is_exhaustive")
    if not sym_opt:
        return False
    var hits = dm.arenas.scopes.lookup_local(ms, sym_opt.value())
    for i in range(len(hits)):
        var hd = hits[i]
        if dm.arenas.decls.is_valid_id(hd):
            if dm.arenas.decls.has_body(hd):
                if case .some(bv) = dm.arenas.decls.get_body(hd).comptime_value:
                    if case .bool_val(exh) = bv:
                        if not exh:
                            return True
            if case .some(aref) = dm.decl_ast_ref.find(hd):
                if dm.files.has_file(aref[0]):
                    var ai = dm.files.entries[Int(aref[0].raw)].ast_idx
                    if ai != 0xFFFF_FFFF and Int(ai) < len(dm.files.asts):
                        ref ast = dm.files.asts[Int(ai)]
                        if case .comptime_decl(cdi) = ast.get_stmt(
                            aref[1]
                        ).kind:
                            var ie = ast.unwrap_parens(
                                ast.get_comptime_decl(cdi).init_expr
                            )
                            if ie.is_valid():
                                if case .bool_lit(bval) = ast.get_expr(ie).kind:
                                    if not bval:
                                        return True
    return False


def _unquote_case_name(raw: String) -> String:
    """Strips surrounding Mojo string quotes/prefixes from a `string_lit` lexeme.
    """
    var b = raw.as_bytes()
    var n = len(b)
    var s = 0
    if n >= 2 and (
        b[0] == Byte(ord("r"))
        or b[0] == Byte(ord("b"))
        or b[0] == Byte(ord("f"))
    ):
        if b[1] == Byte(ord('"')) or b[1] == Byte(ord("'")):
            s = 1
    var e = n
    if e - s >= 6 and (
        (
            b[s] == Byte(ord('"'))
            and b[s + 1] == Byte(ord('"'))
            and b[s + 2] == Byte(ord('"'))
        )
        or (
            b[s] == Byte(ord("'"))
            and b[s + 1] == Byte(ord("'"))
            and b[s + 2] == Byte(ord("'"))
        )
    ):
        s += 3
        e -= 3
    elif e - s >= 2 and (
        (b[s] == Byte(ord('"')) and b[e - 1] == Byte(ord('"')))
        or (b[s] == Byte(ord("'")) and b[e - 1] == Byte(ord("'")))
    ):
        s += 1
        e -= 1
    if s < e:
        var res = String()
        for k in range(s, e):
            res += chr(Int(b[k]))
        return res^
    return raw.copy()


def _extract_enum_like_case_names_ms(
    dm: DeclMaterializer, sd: DeclId
) -> List[UInt32]:
    """Extracts case name symbols from custom `EnumLike` structs defining `_enum_case_names`.
    """
    var out = List[UInt32]()
    if not dm.arenas.decls.is_valid_id(sd) or not dm.arenas.decls.has_body(sd):
        return out^
    var case_names_decl = DeclId.INVALID
    var chv = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_body(sd).child_decls
    )
    for i in range(len(chv)):
        var cd = chv[i]
        if not dm.arenas.decls.is_valid_id(cd):
            continue
        var ce = dm.arenas.decls.get_entry(cd).copy()
        if (
            ce.kind == DeclKind.alias_decl
            and dm.arenas.interner.resolve_ref(ce.name_sym)
            == "_enum_case_names"
        ):
            case_names_decl = cd
            break
    if not case_names_decl.is_valid():
        return out^
    var raw_syms = List[UInt32]()
    if case .some(aref) = dm.decl_ast_ref.find(case_names_decl):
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
    var seen = Set[UInt32]()
    for i in range(len(raw_syms)):
        var unq = _unquote_case_name(
            String(dm.arenas.interner.resolve_ref(raw_syms[i]))
        )
        if unq.byte_length() > 0:
            var usym = dm.arenas.interner.lookup(unq).or_else(raw_syms[i])
            if usym != 0 and usym not in seen:
                seen.add(usym)
                out.append(usym)
    return out^


def _build_initial_space_for_type(
    mut arena: SpaceArena,
    tid: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    is_top_level: Bool,
    depth: Int = 0,
) -> SpaceId:
    """Builds the initial uncovered `CoveringSpace` in `arena` for `tid`."""
    if depth > 6:
        return arena.alloc(
            CoveringSpace.too_complex() if is_top_level else (
                CoveringSpace.open_ctors()
            )
        )
    var ct = _canon_tid_ms(dm, tid)
    if not ct.is_valid() or dm.arenas.types.is_error_type(ct):
        return arena.alloc(
            CoveringSpace.too_complex() if is_top_level else (
                CoveringSpace.open_ctors()
            )
        )
    match dm.arenas.types.get(ct).kind:
        case .ref_type(inner, _, _):
            return _build_initial_space_for_type(
                arena, inner, dm, sealed, is_top_level, depth + 1
            )
        case .type_projection(_, tp_md_ms, _):
            var tp_md_u = tp_md_ms
            for _ in range(8):
                if (
                    dm.arenas.decls.is_valid_id(tp_md_u)
                    and dm.arenas.decls.get_entry(tp_md_u).kind
                    == DeclKind.import_decl
                ):
                    if case .some(nt_tp) = dm.import_resolved_target.find(
                        tp_md_u
                    ):
                        tp_md_u = nt_tp
                        continue
                break
            if dm.arenas.decls.is_valid_id(
                tp_md_u
            ) and dm.arenas.decls.has_signature(tp_md_u):
                var tp_sig_ms = _canon_tid_ms(
                    dm, dm.arenas.decls.get_signature(tp_md_u).type_id
                )
                if tp_sig_ms.is_valid() and tp_sig_ms != ct:
                    return _build_initial_space_for_type(
                        arena, tp_sig_ms, dm, sealed, is_top_level, depth + 1
                    )
            return arena.alloc(
                CoveringSpace.too_complex() if is_top_level else (
                    CoveringSpace.open_ctors()
                )
            )
        case .mlir_int_type(bits, _):
            if bits == 1:
                var syms: List[UInt32] = [
                    dm.arenas.interner.lookup("False").or_else(UInt32(0)),
                    dm.arenas.interner.lookup("True").or_else(UInt32(0)),
                ]
                var u0 = arena.alloc(CoveringSpace.unit_payload())
                var u1 = arena.alloc(CoveringSpace.unit_payload())
                var pays: List[SpaceId] = [u0, u1]
                return arena.alloc(CoveringSpace.finite_ctors(syms^, pays^))
            return arena.alloc(CoveringSpace.literal_set(List[String](), False))
        case .mlir_index_type() | .pop_int_literal_type() | .string_type():
            return arena.alloc(CoveringSpace.literal_set(List[String](), False))
        case .tuple_type(espan):
            var ev_raw = dm.arenas.types.type_slice_view(espan)
            var arity = len(ev_raw)
            if arity == 0:
                return arena.alloc(CoveringSpace.unit_payload())
            if arity > MAX_MATCH_PRODUCT_ARITY:
                return arena.alloc(CoveringSpace.too_complex())
            var ev = List[TypeId](capacity=arity)
            for i in range(arity):
                ev.append(ev_raw[i])
            var cols = List[SpaceId](capacity=arity)
            var card = 1
            for i in range(arity):
                var c = _build_initial_space_for_type(
                    arena,
                    ev[i],
                    dm,
                    sealed,
                    is_top_level=False,
                    depth=depth + 1,
                )
                if arena.is_too_complex(c):
                    return arena.alloc(CoveringSpace.too_complex())
                card *= max(1, arena.cardinality_bound(c))
                if card > MAX_MATCH_PRODUCT_CELLS:
                    return arena.alloc(CoveringSpace.too_complex())
                cols.append(c)
            var rows = List[List[SpaceId]]()
            rows.append(cols^)
            return arena.alloc(CoveringSpace.product(rows^))
        case .struct_type(sd_raw, pspan):
            var sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_raw
            )
            if not dm.arenas.decls.is_valid_id(sd):
                return arena.alloc(
                    CoveringSpace.too_complex() if is_top_level else (
                        CoveringSpace.open_ctors()
                    )
                )
            var se = dm.arenas.decls.get_entry(sd).copy()
            if se.is_erroneous:
                return arena.alloc(CoveringSpace.too_complex())
            var sd_k = std_decl_kind(dm, sd)
            # Stdlib `Bool`
            if sd_k == StdSymbolKind.bool_type:
                var syms: List[UInt32] = [
                    dm.arenas.interner.lookup("False").or_else(UInt32(0)),
                    dm.arenas.interner.lookup("True").or_else(UInt32(0)),
                ]
                var u0 = arena.alloc(CoveringSpace.unit_payload())
                var u1 = arena.alloc(CoveringSpace.unit_payload())
                var pays: List[SpaceId] = [u0, u1]
                return arena.alloc(CoveringSpace.finite_ctors(syms^, pays^))
            # Stdlib `Optional[T]` / `OptionalReg[T]`
            if StdSymbols.is_optional_kind(sd_k):
                var targs = _extract_param_type_args_ms(dm, pspan)
                var some_pay = arena.alloc(CoveringSpace.open_ctors())
                if len(targs) > 0:
                    some_pay = _build_initial_space_for_type(
                        arena,
                        targs[0],
                        dm,
                        sealed,
                        is_top_level=False,
                        depth=depth + 1,
                    )
                    if arena.is_too_complex(some_pay):
                        some_pay = arena.alloc(CoveringSpace.open_ctors())
                var syms: List[UInt32] = [
                    dm.arenas.interner.lookup("none").or_else(UInt32(0)),
                    dm.arenas.interner.lookup("some").or_else(UInt32(0)),
                ]
                var u_none = arena.alloc(CoveringSpace.unit_payload())
                var pays: List[SpaceId] = [u_none, some_pay]
                return arena.alloc(CoveringSpace.finite_ctors(syms^, pays^))
            # Stdlib `Tuple[*Ts]`
            if sd_k == StdSymbolKind.tuple:
                var targs = _extract_param_type_args_ms(dm, pspan)
                if len(targs) == 0:
                    return arena.alloc(
                        CoveringSpace.too_complex() if is_top_level else (
                            CoveringSpace.open_ctors()
                        )
                    )
                if len(targs) > MAX_MATCH_PRODUCT_ARITY:
                    return arena.alloc(CoveringSpace.too_complex())
                var cols = List[SpaceId](capacity=len(targs))
                var card = 1
                for i in range(len(targs)):
                    var c = _build_initial_space_for_type(
                        arena,
                        targs[i],
                        dm,
                        sealed,
                        is_top_level=False,
                        depth=depth + 1,
                    )
                    if arena.is_too_complex(c):
                        return arena.alloc(CoveringSpace.too_complex())
                    card *= max(1, arena.cardinality_bound(c))
                    if card > MAX_MATCH_PRODUCT_CELLS:
                        return arena.alloc(CoveringSpace.too_complex())
                    cols.append(c)
                var rows = List[List[SpaceId]]()
                rows.append(cols^)
                return arena.alloc(CoveringSpace.product(rows^))
            # Stdlib open scalar/string domains
            if (
                sd_k == StdSymbolKind.int_type
                or sd_k == StdSymbolKind.uint_type
                or StdSymbols.is_simd_or_scalar_kind(sd_k)
                or StdSymbols.is_string_kind(sd_k)
            ):
                return arena.alloc(
                    CoveringSpace.literal_set(List[String](), False)
                )
            # Closed `__enum` / `__union`
            if se.kind == DeclKind.enum_decl or se.kind == DeclKind.union_decl:
                if _decl_is_marked_non_exhaustive(dm, sd):
                    return arena.alloc(CoveringSpace.open_ctors())
                var syms = List[UInt32]()
                var pays = List[SpaceId]()
                var seen_c = Set[UInt32]()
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
                        var ce = dm.arenas.decls.get_entry(cd).copy()
                        if (
                            ce.kind == DeclKind.enum_case_decl
                            and ce.name_sym != 0
                            and ce.name_sym not in seen_c
                        ):
                            seen_c.add(ce.name_sym)
                            syms.append(ce.name_sym)
                            var pspace = arena.alloc(
                                CoveringSpace.unit_payload()
                            )
                            if (
                                se.kind == DeclKind.union_decl
                                and dm.arenas.decls.has_signature(cd)
                            ):
                                var ctid = _canon_tid_ms(
                                    dm,
                                    dm.arenas.decls.get_signature(cd).type_id,
                                )
                                if ctid.is_valid():
                                    if case .tuple_type(ptsp) = (
                                        dm.arenas.types.get(ctid).kind
                                    ):
                                        var ptv_r = (
                                            dm.arenas.types.type_slice_view(
                                                ptsp
                                            )
                                        )
                                        if len(ptv_r) == 1:
                                            var p0 = subst_struct_field_type(
                                                ptv_r[0],
                                                sd,
                                                pspan,
                                                dm,
                                                sealed,
                                                ct,
                                            )
                                            pspace = (
                                                _build_initial_space_for_type(
                                                    arena,
                                                    p0,
                                                    dm,
                                                    sealed,
                                                    is_top_level=False,
                                                    depth=depth + 1,
                                                )
                                            )
                                            if arena.is_too_complex(pspace):
                                                pspace = arena.alloc(
                                                    CoveringSpace.open_ctors()
                                                )
                                        elif len(ptv_r) > 1:
                                            if (
                                                len(ptv_r)
                                                > MAX_MATCH_PRODUCT_ARITY
                                            ):
                                                pspace = arena.alloc(
                                                    CoveringSpace.open_ctors()
                                                )
                                            else:
                                                var sub_cols = List[SpaceId](
                                                    capacity=len(ptv_r)
                                                )
                                                var sub_card = 1
                                                var too_c = False
                                                for pk in range(len(ptv_r)):
                                                    var pk_t = (
                                                        subst_struct_field_type(
                                                            ptv_r[pk],
                                                            sd,
                                                            pspan,
                                                            dm,
                                                            sealed,
                                                            ct,
                                                        )
                                                    )
                                                    var c_sub = _build_initial_space_for_type(
                                                        arena,
                                                        pk_t,
                                                        dm,
                                                        sealed,
                                                        is_top_level=False,
                                                        depth=depth + 1,
                                                    )
                                                    if arena.is_too_complex(
                                                        c_sub
                                                    ):
                                                        too_c = True
                                                        break
                                                    sub_card *= max(
                                                        1,
                                                        arena.cardinality_bound(
                                                            c_sub
                                                        ),
                                                    )
                                                    if (
                                                        sub_card
                                                        > MAX_MATCH_PRODUCT_CELLS
                                                    ):
                                                        too_c = True
                                                        break
                                                    sub_cols.append(c_sub)
                                                if too_c:
                                                    pspace = arena.alloc(
                                                        CoveringSpace.open_ctors()
                                                    )
                                                else:
                                                    var sub_rows = List[
                                                        List[SpaceId]
                                                    ]()
                                                    sub_rows.append(sub_cols^)
                                                    pspace = arena.alloc(
                                                        CoveringSpace.product(
                                                            sub_rows^
                                                        )
                                                    )
                            pays.append(pspace)
                # AST fallback for source enums/unions whose body wasn't materialized
                if len(syms) == 0:
                    if case .some(aref) = dm.decl_ast_ref.find(sd):
                        if dm.files.has_file(aref[0]):
                            var ai = dm.files.entries[Int(aref[0].raw)].ast_idx
                            if ai != 0xFFFF_FFFF and Int(ai) < len(
                                dm.files.asts
                            ):
                                if case .type_decl(td_i) = (
                                    dm.files.asts[Int(ai)]
                                    .get_stmt(aref[1])
                                    .kind
                                ):
                                    var bsv = dm.files.asts[
                                        Int(ai)
                                    ].view_stmt_ids(
                                        dm.files.asts[Int(ai)]
                                        .get_type_decl(td_i)
                                        .body
                                    )
                                    for bi in range(len(bsv)):
                                        if case .enum_case_decl(
                                            csym, psp, _, _
                                        ) = (
                                            dm.files.asts[Int(ai)]
                                            .get_stmt(bsv[bi])
                                            .kind
                                        ):
                                            if csym != 0 and csym not in seen_c:
                                                seen_c.add(csym)
                                                syms.append(csym)
                                                if psp.is_empty():
                                                    pays.append(
                                                        arena.alloc(
                                                            CoveringSpace.unit_payload()
                                                        )
                                                    )
                                                else:
                                                    pays.append(
                                                        arena.alloc(
                                                            CoveringSpace.open_ctors()
                                                        )
                                                    )
                if len(syms) > 0:
                    return arena.alloc(CoveringSpace.finite_ctors(syms^, pays^))
                return arena.alloc(
                    CoveringSpace.too_complex() if is_top_level else (
                        CoveringSpace.open_ctors()
                    )
                )
            # Custom `EnumLike` structs defining `_enum_case_names`
            if se.kind == DeclKind.struct_decl:
                if _decl_is_marked_non_exhaustive(dm, sd):
                    return arena.alloc(CoveringSpace.open_ctors())
                var el_syms = _extract_enum_like_case_names_ms(dm, sd)
                if len(el_syms) > 0:
                    var el_pays = List[SpaceId](capacity=len(el_syms))
                    for _ in range(len(el_syms)):
                        el_pays.append(
                            arena.alloc(CoveringSpace.unit_payload())
                        )
                    return arena.alloc(
                        CoveringSpace.finite_ctors(el_syms^, el_pays^)
                    )
            return arena.alloc(
                CoveringSpace.too_complex() if is_top_level else (
                    CoveringSpace.open_ctors()
                )
            )
        case _:
            return arena.alloc(
                CoveringSpace.too_complex() if is_top_level else (
                    CoveringSpace.open_ctors()
                )
            )


def _flatten_or_patterns(ast: FileAstArena, pat: ExprId) -> List[ExprId]:
    """Splits `P1 | P2 | ...` left-to-right into alternative patterns."""
    var out = List[ExprId]()
    var work: List[ExprId] = [pat]
    var steps = 0
    while len(work) > 0 and steps < 256:
        steps += 1
        var cur = ast.unwrap_parens(work.pop())
        if not cur.is_valid():
            continue
        if case .binary_op(bop, pl, pr) = ast.get_expr(cur).kind:
            if bop == AstBinaryOp.bit_or:
                work.append(pr)
                work.append(pl)
                continue
        out.append(cur)
    return out^


def _is_irrefutable_pattern(
    ast: FileAstArena, pat: ExprId, dm: DeclMaterializer, depth: Int = 0
) -> Bool:
    """True for `_`, bare variable binding `x`/`var x`/`ref x`, or tuple of irrefutable patterns.
    """
    if depth > 12 or not pat.is_valid():
        return False
    var u = ast.unwrap_parens(pat)
    if not u.is_valid():
        return False
    match ast.get_expr(u).kind:
        case .discard_lit():
            return True
        case .decl_ref(sym, _):
            if sym == StringInterner.SYM_WILDCARD:
                return True
            var nm = dm.arenas.interner.resolve_ref(sym)
            if nm == "True" or nm == "False" or nm == "None":
                return False
            return True
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.var_pat or uop == AstUnaryOp.ref_pat:
                return _is_irrefutable_pattern(ast, inner, dm, depth + 1)
            return False
        case .tuple_lit(sp):
            var ev = ast.view_expr_ids(sp)
            for i in range(len(ev)):
                if not _is_irrefutable_pattern(ast, ev[i], dm, depth + 1):
                    return False
            return True
        case .set_init_lit(sp):
            var dv = ast.view_dict_entries(sp)
            for i in range(len(dv)):
                if not dv[i].is_kw_field:
                    return False
                if not _is_irrefutable_pattern(ast, dv[i].value, dm, depth + 1):
                    return False
            return True
        case .binary_op(bop, l, r):
            if bop == AstBinaryOp.bit_or:
                return _is_irrefutable_pattern(
                    ast, l, dm, depth + 1
                ) or _is_irrefutable_pattern(ast, r, dm, depth + 1)
            if bop == AstBinaryOp.as_pat:
                return _is_irrefutable_pattern(ast, l, dm, depth + 1)
            return False
        case _:
            return False


def _extract_ctor_and_subpats(
    ast_idx: UInt32, pat: ExprId, dm: DeclMaterializer
) -> Tuple[UInt32, List[ExprId]]:
    """Extracts `(ctor_sym, sub_patterns)` for `.C`, `E.C`, `.C(p0, ...)`, `True`, `False`, `None`.
    Returns `(0, [])` if not a constructor pattern.
    """
    var subs = List[ExprId]()
    if not pat.is_valid():
        return (0, subs^)
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(pat)
    if not u.is_valid():
        return (0, subs^)
    var ek = dm.files.asts[Int(ast_idx)].get_expr(u).kind
    match ek:
        case .bool_lit(b):
            return (
                dm.arenas.interner.lookup("True" if b else "False").or_else(
                    UInt32(0)
                ),
                subs^,
            )
        case .none_lit():
            return (
                dm.arenas.interner.lookup("None").or_else(UInt32(0)),
                subs^,
            )
        case .decl_ref(sym, _):
            var nm = dm.arenas.interner.resolve_ref(sym)
            if nm == "True" or nm == "False" or nm == "None":
                return (sym, subs^)
            return (0, subs^)
        case .inferred_attr_ref(msym, _):
            return (msym, subs^)
        case .attr_ref(_, msym, _):
            return (msym, subs^)
        case .call(callee, args_sp):
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee)
            if not cu.is_valid():
                return (0, subs^)
            var csym: UInt32
            match dm.files.asts[Int(ast_idx)].get_expr(cu).kind:
                case .inferred_attr_ref(msym, _):
                    csym = msym
                case .attr_ref(_, msym, _):
                    csym = msym
                case .decl_ref(dsym, _):
                    csym = dsym
                case _:
                    return (0, subs^)
            var av = dm.files.asts[Int(ast_idx)].view_call_args(args_sp)
            for i in range(len(av)):
                subs.append(av[i].value)
            return (csym, subs^)
        case _:
            return (0, subs^)


def _extract_literal_key(
    ast: FileAstArena, pat: ExprId, dm: DeclMaterializer
) -> Optional[String]:
    if not pat.is_valid():
        return None
    var u = ast.unwrap_parens(pat)
    if not u.is_valid():
        return None
    match ast.get_expr(u).kind:
        case .int_lit(v, _, _):
            return String("i:", v)
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.neg:
                var iu = ast.unwrap_parens(inner)
                if iu.is_valid():
                    if case .int_lit(v, _, _) = ast.get_expr(iu).kind:
                        return String("i:-", v)
            return None
        case .string_lit(sspan, _):
            var sv = ast.view_syms(sspan)
            var out_s = String("s:")
            for si in range(len(sv)):
                out_s += dm.arenas.interner.resolve_ref(sv[si])
            return out_s
        case .bool_lit(b):
            return String("b:1") if b else String("b:0")
        case _:
            return None


def _resolve_matching_ctor_sym(
    cs: List[UInt32], csym: UInt32, dm: DeclMaterializer
) -> UInt32:
    """Resolves `csym` against `cs`, bridging `Optional` `.none`/`.some` and
    legacy `.None`/`.Some` (and `None` literal) ONLY when `csym` is not directly
    present in `cs` (so user enums defining both casings never collide).
    """
    for i in range(len(cs)):
        if cs[i] == csym:
            return csym
    var alt_sym = UInt32(0)
    var nm = dm.arenas.interner.resolve_ref(csym)
    if nm == "None":
        alt_sym = StringInterner.SYM_NONE_LOWER
    elif (
        StdSymbols.classify_sym(csym, dm.arenas.interner)[0]
        == StdSymbolKind.some
    ):
        alt_sym = StringInterner.SYM_SOME_LOWER
    elif csym == StringInterner.SYM_NONE_LOWER:
        alt_sym = dm.arenas.interner.lookup("None").or_else(UInt32(0))
    elif csym == StringInterner.SYM_SOME_LOWER:
        alt_sym = dm.arenas.interner.lookup(
            StdSymbols.canonical_name(StdSymbolKind.some)
        ).or_else(UInt32(0))
    if alt_sym != 0:
        for i in range(len(cs)):
            if cs[i] == alt_sym:
                return cs[i]
    return csym


def _intersect_product_with_pats(
    mut arena: SpaceArena,
    rows: List[List[SpaceId]],
    ast_idx: UInt32,
    pats: List[ExprId],
    dm: DeclMaterializer,
    depth: Int,
) -> SpaceId:
    """Intersects each product row componentwise with `pats`."""
    var arity = len(pats)
    var out_rows = List[List[SpaceId]]()
    for ri in range(len(rows)):
        var row = rows[ri].copy()
        if len(row) != arity:
            out_rows.append(row^)
            continue
        var inter_row = List[SpaceId](capacity=arity)
        var is_empty = False
        for ci in range(arity):
            var ic = _intersect_space(
                arena, row[ci], ast_idx, pats[ci], dm, depth + 1
            )
            if arena.is_closed(ic):
                is_empty = True
                break
            inter_row.append(ic)
        if not is_empty:
            out_rows.append(inter_row^)
    if len(out_rows) == 0:
        return arena.alloc(CoveringSpace.closed())
    return arena.alloc(CoveringSpace.product(out_rows^))


def _intersect_space(
    mut arena: SpaceArena,
    sid: SpaceId,
    ast_idx: UInt32,
    pat: ExprId,
    dm: DeclMaterializer,
    depth: Int = 0,
) -> SpaceId:
    """Recursively computes the portion of `sid` matched by `pat` for exact
    disjoint product splitting across `finite_ctors`, `product`, `literal_set`,
    and `single_literal`.
    """
    if depth > 12:
        return sid
    if arena.is_closed(sid):
        return arena.alloc(CoveringSpace.closed())
    if _is_irrefutable_pattern(dm.files.asts[Int(ast_idx)], pat, dm):
        return sid
    var node = arena.nodes[Int(sid)].copy()
    match node:
        case .closed():
            return arena.alloc(CoveringSpace.closed())
        case .unit_payload():
            return sid
        case .literal_set(matched, is_cl):
            if is_cl:
                return arena.alloc(CoveringSpace.closed())
            var alts = _flatten_or_patterns(dm.files.asts[Int(ast_idx)], pat)
            var unmatched_lits = List[String]()
            var has_non_lit = False
            for ai in range(len(alts)):
                if _is_irrefutable_pattern(
                    dm.files.asts[Int(ast_idx)], alts[ai], dm
                ):
                    return sid
                if case .some(lkey) = _extract_literal_key(
                    dm.files.asts[Int(ast_idx)], alts[ai], dm
                ):
                    var already = False
                    for mi in range(len(matched)):
                        if matched[mi] == lkey:
                            already = True
                            break
                    if not already:
                        var dup = False
                        for ui in range(len(unmatched_lits)):
                            if unmatched_lits[ui] == lkey:
                                dup = True
                                break
                        if not dup:
                            unmatched_lits.append(lkey)
                else:
                    has_non_lit = True
                    break
            if not has_non_lit:
                if len(unmatched_lits) == 0:
                    return arena.alloc(CoveringSpace.closed())
                if len(unmatched_lits) == 1:
                    return arena.alloc(
                        CoveringSpace.single_literal(unmatched_lits[0])
                    )
            return sid
        case .single_literal(k):
            var alts = _flatten_or_patterns(dm.files.asts[Int(ast_idx)], pat)
            for ai in range(len(alts)):
                if _is_irrefutable_pattern(
                    dm.files.asts[Int(ast_idx)], alts[ai], dm
                ):
                    return sid
                if case .some(lkey) = _extract_literal_key(
                    dm.files.asts[Int(ast_idx)], alts[ai], dm
                ):
                    if lkey == k:
                        return sid
                else:
                    return sid
            return arena.alloc(CoveringSpace.closed())
        case .finite_ctors(cs, pays):
            var alts = _flatten_or_patterns(dm.files.asts[Int(ast_idx)], pat)
            var keep_cs = List[UInt32]()
            var keep_pays = List[SpaceId]()
            for ai in range(len(alts)):
                if _is_irrefutable_pattern(
                    dm.files.asts[Int(ast_idx)], alts[ai], dm
                ):
                    return sid
                var ci = _extract_ctor_and_subpats(ast_idx, alts[ai], dm)
                if ci[0] == 0:
                    return sid
                var eff_c = _resolve_matching_ctor_sym(cs, ci[0], dm)
                var subs = ci[1].copy()
                for idx in range(len(cs)):
                    if cs[idx] != eff_c:
                        continue
                    var sub_inter = pays[idx]
                    if len(subs) == 1:
                        sub_inter = _intersect_space(
                            arena, pays[idx], ast_idx, subs[0], dm, depth + 1
                        )
                    elif len(subs) > 1:
                        var pay_node = arena.nodes[Int(pays[idx])].copy()
                        if case .product(p_rows) = pay_node:
                            sub_inter = _intersect_product_with_pats(
                                arena, p_rows, ast_idx, subs, dm, depth + 1
                            )
                    if not arena.is_closed(sub_inter):
                        var existing_pos = -1
                        for ki in range(len(keep_cs)):
                            if keep_cs[ki] == cs[idx]:
                                existing_pos = ki
                                break
                        if existing_pos >= 0:
                            # Multiple OR alternatives for the same ctor: soundly widen to full ctor payload.
                            keep_pays[existing_pos] = pays[idx]
                        else:
                            keep_cs.append(cs[idx])
                            keep_pays.append(sub_inter)
                    break
            if len(keep_cs) == 0:
                return arena.alloc(CoveringSpace.closed())
            return arena.alloc(CoveringSpace.finite_ctors(keep_cs^, keep_pays^))
        case .product(rows):
            var alts = _flatten_or_patterns(dm.files.asts[Int(ast_idx)], pat)
            if len(alts) == 1:
                var pu = dm.files.asts[Int(ast_idx)].unwrap_parens(alts[0])
                if pu.is_valid():
                    if case .tuple_lit(pspan) = (
                        dm.files.asts[Int(ast_idx)].get_expr(pu).kind
                    ):
                        var pv = dm.files.asts[Int(ast_idx)].view_expr_ids(
                            pspan
                        )
                        var pats = List[ExprId](capacity=len(pv))
                        for pi in range(len(pv)):
                            pats.append(pv[pi])
                        return _intersect_product_with_pats(
                            arena, rows, ast_idx, pats, dm, depth + 1
                        )
            return sid
        case _:
            return sid


def _subtract_product_with_pats(
    mut arena: SpaceArena,
    rows: List[List[SpaceId]],
    ast_idx: UInt32,
    pats: List[ExprId],
    dm: DeclMaterializer,
    depth: Int,
) -> Tuple[SpaceId, Bool]:
    """Subtracts a tuple/multi-arg vector of patterns `pats` from product `rows`.
    """
    var arity = len(pats)
    var next_rows = List[List[SpaceId]]()
    var any_matched = False
    for ri in range(len(rows)):
        var row = rows[ri].copy()
        if len(row) != arity:
            next_rows.append(row^)
            continue
        var rems = List[SpaceId](capacity=arity)
        var row_overlaps = True
        for ci in range(arity):
            var col_r = _subtract_pattern_depth(
                arena, row[ci], ast_idx, pats[ci], dm, depth + 1
            )
            if not col_r[1]:
                row_overlaps = False
                break
            rems.append(col_r[0])
        if not row_overlaps:
            next_rows.append(row^)
            continue
        any_matched = True
        for j in range(arity):
            if arena.is_closed(rems[j]):
                continue
            var split_row = List[SpaceId](capacity=arity)
            var empty_split = False
            for k in range(arity):
                if k < j:
                    var narrow = _intersect_space(
                        arena, row[k], ast_idx, pats[k], dm, depth + 1
                    )
                    if arena.is_closed(narrow):
                        empty_split = True
                        break
                    split_row.append(narrow)
                elif k == j:
                    split_row.append(rems[j])
                else:
                    split_row.append(row[k])
            if empty_split:
                continue
            next_rows.append(split_row^)
            if len(next_rows) > MAX_MATCH_PRODUCT_CELLS:
                return (
                    arena.alloc(CoveringSpace.too_complex()),
                    True,
                )
    if len(next_rows) == 0:
        return (arena.alloc(CoveringSpace.closed()), any_matched)
    return (
        arena.alloc(CoveringSpace.product(next_rows^)),
        any_matched,
    )


def _subtract_pattern_depth(
    mut arena: SpaceArena,
    sid: SpaceId,
    ast_idx: UInt32,
    pat: ExprId,
    dm: DeclMaterializer,
    depth: Int,
) -> Tuple[SpaceId, Bool]:
    """Subtracts a pattern (including OR-patterns `P1 | P2`) at recursion `depth`.
    """
    if depth > 12:
        return (arena.alloc(CoveringSpace.too_complex()), True)
    if arena.is_closed(sid):
        return (arena.alloc(CoveringSpace.closed()), False)
    var alts = _flatten_or_patterns(dm.files.asts[Int(ast_idx)], pat)
    var cur = sid
    var any_matched = False
    for i in range(len(alts)):
        var res = _subtract_single_pattern(
            arena, cur, ast_idx, alts[i], dm, depth
        )
        cur = res[0]
        if res[1]:
            any_matched = True
        if arena.is_closed(cur) or arena.is_too_complex(cur):
            break
    return (cur, any_matched)


def _subtract_single_pattern(
    mut arena: SpaceArena,
    sid: SpaceId,
    ast_idx: UInt32,
    pat: ExprId,
    dm: DeclMaterializer,
    depth: Int = 0,
) -> Tuple[SpaceId, Bool]:
    """Subtracts one non-OR pattern `pat` from `sid`.
    Returns `(remaining_space_id, matched_anything)`.
    """
    if depth > 12:
        return (arena.alloc(CoveringSpace.too_complex()), True)
    if arena.is_closed(sid):
        return (arena.alloc(CoveringSpace.closed()), False)
    if arena.is_too_complex(sid):
        return (sid, True)

    if _is_irrefutable_pattern(dm.files.asts[Int(ast_idx)], pat, dm):
        return (arena.alloc(CoveringSpace.closed()), True)

    var node = arena.nodes[Int(sid)].copy()
    match node:
        case .unit_payload():
            return (arena.alloc(CoveringSpace.closed()), True)

        case .open_ctors():
            return (sid, True)

        case .literal_set(matched, _):
            if case .some(lkey) = _extract_literal_key(
                dm.files.asts[Int(ast_idx)], pat, dm
            ):
                for i in range(len(matched)):
                    if matched[i] == lkey:
                        return (sid, False)
                var next_m = matched.copy()
                next_m.append(lkey)
                return (
                    arena.alloc(CoveringSpace.literal_set(next_m^, False)),
                    True,
                )
            return (sid, True)

        case .single_literal(k):
            if case .some(lkey) = _extract_literal_key(
                dm.files.asts[Int(ast_idx)], pat, dm
            ):
                if lkey == k:
                    return (arena.alloc(CoveringSpace.closed()), True)
                return (sid, False)
            return (sid, True)

        case .finite_ctors(cs, pays):
            var cinfo = _extract_ctor_and_subpats(ast_idx, pat, dm)
            var csym = cinfo[0]
            var subs = cinfo[1].copy()
            if csym == 0:
                return (sid, True)
            var eff_csym = _resolve_matching_ctor_sym(cs, csym, dm)
            var next_cs = List[UInt32]()
            var next_pays = List[SpaceId]()
            var did_match = False
            for i in range(len(cs)):
                if cs[i] != eff_csym:
                    next_cs.append(cs[i])
                    next_pays.append(pays[i])
                    continue
                if len(subs) == 0:
                    did_match = True
                    continue
                if len(subs) == 1:
                    var sub_r = _subtract_pattern_depth(
                        arena, pays[i], ast_idx, subs[0], dm, depth + 1
                    )
                    if sub_r[1]:
                        did_match = True
                    if not arena.is_closed(sub_r[0]):
                        next_cs.append(cs[i])
                        next_pays.append(sub_r[0])
                else:
                    var pay_node = arena.nodes[Int(pays[i])].copy()
                    if case .product(p_rows) = pay_node:
                        var sub_pr = _subtract_product_with_pats(
                            arena, p_rows, ast_idx, subs, dm, depth + 1
                        )
                        if sub_pr[1]:
                            did_match = True
                        if not arena.is_closed(sub_pr[0]):
                            next_cs.append(cs[i])
                            next_pays.append(sub_pr[0])
                    else:
                        var all_irref = True
                        for si in range(len(subs)):
                            if not _is_irrefutable_pattern(
                                dm.files.asts[Int(ast_idx)], subs[si], dm
                            ):
                                all_irref = False
                                break
                        did_match = True
                        if not all_irref:
                            next_cs.append(cs[i])
                            next_pays.append(pays[i])
            if len(next_cs) == 0:
                return (arena.alloc(CoveringSpace.closed()), did_match)
            return (
                arena.alloc(CoveringSpace.finite_ctors(next_cs^, next_pays^)),
                did_match,
            )

        case .product(rows):
            var pu = dm.files.asts[Int(ast_idx)].unwrap_parens(pat)
            if not pu.is_valid():
                return (sid, True)
            if case .tuple_lit(pspan) = (
                dm.files.asts[Int(ast_idx)].get_expr(pu).kind
            ):
                var pv = dm.files.asts[Int(ast_idx)].view_expr_ids(pspan)
                var arity = len(pv)
                var pats = List[ExprId](capacity=arity)
                for pi in range(arity):
                    pats.append(pv[pi])
                return _subtract_product_with_pats(
                    arena, rows, ast_idx, pats, dm, depth
                )
            return (sid, True)

        case _:
            return (sid, True)


def subtract_pattern(
    mut arena: SpaceArena,
    sid: SpaceId,
    ast_idx: UInt32,
    pat: ExprId,
    dm: DeclMaterializer,
) -> Tuple[SpaceId, Bool]:
    """Subtracts a pattern (including OR-patterns `P1 | P2`) from `sid` in `arena`.
    """
    return _subtract_pattern_depth(arena, sid, ast_idx, pat, dm, 0)


def _format_literal_key(lkey: String) -> String:
    if lkey == "b:1":
        return String("True")
    if lkey == "b:0":
        return String("False")
    if lkey.byte_length() > 2 and (
        lkey.startswith("i:") or lkey.startswith("s:")
    ):
        return String(lkey[byte=2:])
    return lkey.copy()


def _format_missing_space(
    arena: SpaceArena, sid: SpaceId, dm: DeclMaterializer
) -> List[String]:
    var out = List[String]()
    if Int(sid) >= len(arena.nodes):
        return out^
    match arena.nodes[Int(sid)]:
        case .finite_ctors(cs, _):
            for i in range(len(cs)):
                out.append(String(dm.arenas.interner.resolve_ref(cs[i])))
        case .single_literal(k):
            out.append(_format_literal_key(k))
        case .product(rows):
            var limit = min(len(rows), 4)
            for ri in range(limit):
                var cell_s = String("(")
                for ci in range(len(rows[ri])):
                    if ci > 0:
                        cell_s += ", "
                    var sub = _format_missing_space(arena, rows[ri][ci], dm)
                    if len(sub) > 0:
                        cell_s += sub[0]
                    else:
                        cell_s += "_"
                cell_s += ")"
                out.append(cell_s)
        case _:
            pass
    return out^


def _resolve_scrutinee_type_ms(
    file_id: FileId,
    fn_decl: DeclId,
    ast: FileAstArena,
    scrut: ExprId,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> TypeId:
    if not scrut.is_valid():
        return TypeId.INVALID
    var su = ast.unwrap_parens(scrut)
    if not su.is_valid():
        return TypeId.INVALID
    if case .unary_op(uop, inner) = ast.get_expr(su).kind:
        if uop == AstUnaryOp.transfer_caret:
            var it = _resolve_scrutinee_type_ms(
                file_id, fn_decl, ast, inner, dm, phase3
            )
            if it.is_valid():
                return it
    if file_id.is_valid():
        var key = p3_expr_key(file_id, su)
        if case .some(cv) = phase3.typed_info.expr_cvalues.find(key):
            if cv.type_id.is_valid():
                return cv.type_id
        if case .some(rd) = phase3.typed_info.expr_ref_decls.find(key):
            if dm.arenas.decls.is_valid_id(
                rd
            ) and dm.arenas.decls.has_signature(rd):
                return dm.arenas.decls.get_signature(rd).type_id
    if case .attr_ref(base_e, msym_a, _) = ast.get_expr(su).kind:
        var base_tid = TypeId.INVALID
        var bu_a = ast.unwrap_parens(base_e)
        if bu_a.is_valid():
            var bk_a = ast.get_expr(bu_a).kind
            if case .self_type_lit() = bk_a:
                if dm.arenas.decls.is_valid_id(fn_decl):
                    var pdecl_s = dm.arenas.decls.get_entry(fn_decl).parent_decl
                    if dm.arenas.decls.is_valid_id(
                        pdecl_s
                    ) and dm.arenas.decls.has_signature(pdecl_s):
                        base_tid = dm.arenas.decls.get_signature(
                            pdecl_s
                        ).type_id
            elif case .decl_ref(bsym_s, _) = bk_a:
                if (
                    bsym_s == StringInterner.SYM_SELF_TYPE
                    and dm.arenas.decls.is_valid_id(fn_decl)
                ):
                    var pdecl_s = dm.arenas.decls.get_entry(fn_decl).parent_decl
                    if dm.arenas.decls.is_valid_id(
                        pdecl_s
                    ) and dm.arenas.decls.has_signature(pdecl_s):
                        base_tid = dm.arenas.decls.get_signature(
                            pdecl_s
                        ).type_id
        if not base_tid.is_valid():
            base_tid = _resolve_scrutinee_type_ms(
                file_id, fn_decl, ast, base_e, dm, phase3
            )
        if base_tid.is_valid():
            var bc = dm.arenas.types.resolve_canonical(base_tid)
            for _ in range(4):
                if not bc.is_valid() or Int(bc.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    break
                var bck = dm.arenas.types.get(bc).kind
                if case .meta_type(m_in) = bck:
                    bc = dm.arenas.types.resolve_canonical(m_in)
                elif case .generator_type(_, gb_in, _) = bck:
                    bc = dm.arenas.types.resolve_canonical(gb_in)
                elif case .type_projection(_, tp_md_b, _) = bck:
                    var tp_mdu = tp_md_b
                    for _ in range(8):
                        if (
                            dm.arenas.decls.is_valid_id(tp_mdu)
                            and dm.arenas.decls.get_entry(tp_mdu).kind
                            == DeclKind.import_decl
                        ):
                            if case .some(nt_b) = (
                                dm.import_resolved_target.find(tp_mdu)
                            ):
                                tp_mdu = nt_b
                                continue
                        break
                    if dm.arenas.decls.is_valid_id(
                        tp_mdu
                    ) and dm.arenas.decls.has_signature(tp_mdu):
                        var next_bc = dm.arenas.types.resolve_canonical(
                            dm.arenas.decls.get_signature(tp_mdu).type_id
                        )
                        if next_bc.is_valid() and next_bc != bc:
                            bc = next_bc
                            continue
                    break
                else:
                    break
            if bc.is_valid() and Int(bc.raw) < Int(dm.arenas.types.count()):
                var owner_sd = DeclId.INVALID
                match dm.arenas.types.get(bc).kind:
                    case .struct_type(bsd_a, _):
                        owner_sd = bsd_a
                    case .trait_type(btref_a):
                        if btref_a.is_valid() and Int(btref_a.raw) < Int(
                            dm.arenas.traits.count()
                        ):
                            owner_sd = dm.arenas.traits.get(btref_a).decl
                    case _:
                        pass
                for _ in range(8):
                    if (
                        dm.arenas.decls.is_valid_id(owner_sd)
                        and dm.arenas.decls.get_entry(owner_sd).kind
                        == DeclKind.import_decl
                    ):
                        if case .some(nt_o) = dm.import_resolved_target.find(
                            owner_sd
                        ):
                            owner_sd = nt_o
                            continue
                    break
                if dm.arenas.decls.is_valid_id(
                    owner_sd
                ) and dm.arenas.decls.has_signature(owner_sd):
                    var ms_a = dm.arenas.decls.get_signature(
                        owner_sd
                    ).members_scope
                    if ms_a.is_valid():
                        var mh_a = dm.arenas.scopes.lookup_local(ms_a, msym_a)
                        for mhi in range(len(mh_a)):
                            var md_a = mh_a[mhi]
                            if dm.arenas.decls.is_valid_id(
                                md_a
                            ) and dm.arenas.decls.has_signature(md_a):
                                var mt_a = dm.arenas.decls.get_signature(
                                    md_a
                                ).type_id
                                if mt_a.is_valid():
                                    return mt_a
    if case .decl_ref(sym, _) = ast.get_expr(su).kind:
        if sym == StringInterner.SYM_SELF and dm.arenas.decls.is_valid_id(
            fn_decl
        ):
            var pdecl = dm.arenas.decls.get_entry(fn_decl).parent_decl
            if dm.arenas.decls.is_valid_id(
                pdecl
            ) and dm.arenas.decls.has_signature(pdecl):
                return dm.arenas.decls.get_signature(pdecl).type_id
        if case .some(bs) = phase3.typed_info.fn_local_bindings.find(fn_decl):
            for i in range(len(bs)):
                if bs[i].name_sym == sym and bs[i].type_id.is_valid():
                    return bs[i].type_id
        # Comptime parameters of the enclosing function or parent struct (`comptime match mode:`)
        if dm.arenas.decls.is_valid_id(fn_decl):
            if dm.arenas.decls.has_signature(fn_decl):
                var fpds = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(fn_decl).param_decls
                )
                for i in range(len(fpds)):
                    var pd = fpds[i]
                    if (
                        dm.arenas.decls.is_valid_id(pd)
                        and dm.arenas.decls.get_entry(pd).name_sym == sym
                        and dm.arenas.decls.has_signature(pd)
                    ):
                        return dm.arenas.decls.get_signature(pd).type_id
            var pdecl_m = dm.arenas.decls.get_entry(fn_decl).parent_decl
            if dm.arenas.decls.is_valid_id(
                pdecl_m
            ) and dm.arenas.decls.has_signature(pdecl_m):
                var ppds = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(pdecl_m).param_decls
                )
                for i in range(len(ppds)):
                    var pd = ppds[i]
                    if (
                        dm.arenas.decls.is_valid_id(pd)
                        and dm.arenas.decls.get_entry(pd).name_sym == sym
                        and dm.arenas.decls.has_signature(pd)
                    ):
                        return dm.arenas.decls.get_signature(pd).type_id
    return TypeId.INVALID


def _build_initial_space_for_scrutinee(
    mut arena: SpaceArena,
    file_id: FileId,
    fn_decl: DeclId,
    ast_idx: UInt32,
    scrut: ExprId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    phase3: Phase3Summary,
) -> SpaceId:
    if not scrut.is_valid():
        return arena.alloc(CoveringSpace.too_complex())
    var su = dm.files.asts[Int(ast_idx)].unwrap_parens(scrut)
    if not su.is_valid():
        return arena.alloc(CoveringSpace.too_complex())
    if file_id.is_valid() and p3_expr_key(file_id, su) in phase3.poisoned_exprs:
        return arena.alloc(CoveringSpace.too_complex())
    # Explicit tuple scrutinee `match (a, b):`
    if case .tuple_lit(espan) = (dm.files.asts[Int(ast_idx)].get_expr(su).kind):
        var ev_v = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
        var arity = len(ev_v)
        if arity == 0:
            return arena.alloc(CoveringSpace.unit_payload())
        if arity > MAX_MATCH_PRODUCT_ARITY:
            return arena.alloc(CoveringSpace.too_complex())
        var ev = List[ExprId](capacity=arity)
        for i in range(arity):
            ev.append(ev_v[i])
        var cols = List[SpaceId](capacity=arity)
        var card = 1
        for i in range(arity):
            var etid = _resolve_scrutinee_type_ms(
                file_id,
                fn_decl,
                dm.files.asts[Int(ast_idx)],
                ev[i],
                dm,
                phase3,
            )
            var c = _build_initial_space_for_type(
                arena, etid, dm, sealed, is_top_level=True, depth=0
            )
            if arena.is_too_complex(c):
                return arena.alloc(CoveringSpace.too_complex())
            card *= max(1, arena.cardinality_bound(c))
            if card > MAX_MATCH_PRODUCT_CELLS:
                return arena.alloc(CoveringSpace.too_complex())
            cols.append(c)
        var rows = List[List[SpaceId]]()
        rows.append(cols^)
        return arena.alloc(CoveringSpace.product(rows^))

    var scr_tid = _resolve_scrutinee_type_ms(
        file_id, fn_decl, dm.files.asts[Int(ast_idx)], su, dm, phase3
    )
    return _build_initial_space_for_type(
        arena, scr_tid, dm, sealed, is_top_level=True, depth=0
    )


def check_match_exhaustiveness(
    file_id: FileId,
    fn_decl: DeclId,
    ast_idx: UInt32,
    scrutinee: ExprId,
    cases: List[AstMatchCase],
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    sealed: Phase5SealedData = Phase5SealedData(),
    emit_warnings: Bool = True,
    match_span: FileSpan = FileSpan.INVALID,
) -> MatchExhaustivenessResult:
    """Runs `MatchCoveringSpace` over `cases` in order (`08` §4.2 #3).

    - Guarded arms (`case P if cond:`) NEVER subtract from remaining space.
    - Unreachable / duplicate arms after full coverage emit `W-UNREACHABLE-MATCH-ARM`.
    - Non-closed, non-`too_complex` remaining space emits `W-NON-EXHAUSTIVE-MATCH`.
    - Always returns `is_exhaustive` so `LowerSemanticCF` suppresses false `E-MISSING-RETURN`.
    """
    var arena = SpaceArena()
    var space = _build_initial_space_for_scrutinee(
        arena, file_id, fn_decl, ast_idx, scrutinee, dm, sealed, phase3
    )
    var unreachable_arms = List[Int]()
    var has_unguarded_wildcard = False

    for ci in range(len(cases)):
        var c = cases[ci]
        if arena.is_closed(space):
            unreachable_arms.append(ci)
            if emit_warnings:
                _ = diag.emit(
                    "W-UNREACHABLE-MATCH-ARM",
                    c.span if c.span.file.is_valid() else match_span,
                    "unreachable 'case' arm in 'match'",
                    DiagnosticSeverity.warning,
                )
            continue

        # Guarded arms (`case P if cond:`) NEVER contribute to coverage!
        if c.guard_expr.is_valid():
            continue

        if _is_irrefutable_pattern(dm.files.asts[Int(ast_idx)], c.pattern, dm):
            has_unguarded_wildcard = True

        var sres = subtract_pattern(arena, space, ast_idx, c.pattern, dm)
        if not sres[1] and not arena.is_too_complex(space):
            unreachable_arms.append(ci)
            if emit_warnings:
                _ = diag.emit(
                    "W-UNREACHABLE-MATCH-ARM",
                    c.span if c.span.file.is_valid() else match_span,
                    "unreachable 'case' arm in 'match'",
                    DiagnosticSeverity.warning,
                )
        space = sres[0]

    var is_tc = arena.is_too_complex(space)
    var is_exh = arena.is_closed(space) or has_unguarded_wildcard
    var missing = _format_missing_space(arena, space, dm)

    if not is_exh and not is_tc and emit_warnings:
        var msg: String
        if len(missing) > 0:
            var parts = String("")
            var cap = min(len(missing), 6)
            for mi in range(cap):
                if mi > 0:
                    parts += ", "
                parts += "'" + missing[mi] + "'"
            if len(missing) > cap:
                parts += ", ..."
            msg = (
                "'match' is not exhaustive; missing case(s) for "
                + parts
                + "; add a '_' case"
            )
        else:
            msg = "'match' is not exhaustive; add a '_' case"
        var wspan = match_span if match_span.file.is_valid() else (
            cases[0].span if len(cases) > 0 else FileSpan.INVALID
        )
        _ = diag.emit(
            "W-NON-EXHAUSTIVE-MATCH",
            wspan,
            msg,
            DiagnosticSeverity.warning,
        )

    return MatchExhaustivenessResult(is_exh, is_tc, missing^, unreachable_arms^)
