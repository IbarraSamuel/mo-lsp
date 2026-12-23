"""Phase 5 Layer 3: Callee body `__accesses(...)` contract enforcement
(`origin-access-refinement.md`, `CheckLifetimes.cpp`).

Enforces every checked `FnMetadata.access_sets` entry against the callee's CFG:
- Reads / loads (`AccessPerm.imm`): `read_place`, `var_decl`/`rebind` RHS (when
  NOT `is_ref_binding`), `assign` RHS, `runtime_assert`, `cond_branch`,
  `switch_branch`, `raise_exc`, and `ret` (when NOT returning `ref[...]`).
- Writes / transfers (`AccessPerm.mut`): plain `assign` LHS and `transfer` (`^`).
- Direct, indirect, and witness calls: evaluated via the single-source-of-truth
  `compute_effective_accesses(..., include_imm_reg_loads=True)` plus closure
  captures (`resolve_call_capture_origins`).
- Reference propagation (`ref r = expr`, `return expr` in `-> ref[...]`,
  `Pointer(to=x)`, `Pointer(other)`, `Span(other)`, `rebind`/`downcast`,
  reading `self._len` under `none Self.origin`) emits zero spurious access.
- Unchecked `@__unsafe_nested_origins_read_{only,none}` functions (which set
  `nested_origin_access` without `access_sets`) are not rejected in their bodies.
"""

from std.collections import (
    Dict,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
)
from mo_check.ir.sync import CancelToken
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileSpan,
    OriginId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
)
from mo_check.ir.std_symbols import StdSymbolKind
from mo_check.ir.types import (
    AccessPerm,
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    OriginAccessRoot,
    OriginAccessSetEntry,
)
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    unwrap_import_decl_cached,
)
from mo_check.sema.infer_core import (
    Phase3Summary,
    ResolvedCallInfo,
    p3_expr_key,
)
from mo_check.sema.solver_ctx import ValueCategory
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstUnaryOp,
)
from .access_contract import (
    access_perm_from_origin,
    build_call_arg_places,
    compute_effective_accesses,
    substitute_access_origin,
)
from .cfg import (
    CfgOp,
    CfgOpKind,
    SemanticCFG,
)
from .origin_utils import (
    canonical_origin_key,
    collect_embedded_origins,
    format_origin_in,
)
from .place_resolver import (
    anchor_foreign_struct_origin,
    extract_callee_meta,
    is_untracked_or_invalid_origin,
    resolve_call_capture_origins,
    resolve_place,
)
from .scratch import Phase5Scratch


struct FunctionAccessContract(Movable):
    """Per-function body access contract derived from `FnMetadata.access_sets`.
    """

    var has_contract: Bool
    var returns_ref: Bool
    var clause_span: FileSpan
    # Map from canonical root OriginId -> allowed `(origin, perm)` pairs.
    # Empty list means `none` (no access allowed under that root).
    var restricted_roots: Dict[OriginId, List[Tuple[OriginId, AccessPerm]]]
    var has_nested_all_cap: Bool
    var nested_all_cap: AccessPerm
    var body_arg_roots: Set[OriginId]

    def __init__(out self):
        self.has_contract = False
        self.returns_ref = False
        self.clause_span = FileSpan.INVALID
        self.restricted_roots = Dict[
            OriginId, List[Tuple[OriginId, AccessPerm]]
        ]()
        self.has_nested_all_cap = False
        self.nested_all_cap = AccessPerm.mut
        self.body_arg_roots = Set[OriginId]()


def _peel_origin_to_leaf(origins: OriginArena, oid: OriginId) -> OriginId:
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


def contract_covers(
    mut origins: OriginArena, allowed_oid: OriginId, accessed_oid: OriginId
) -> Bool:
    """True if `allowed_oid` covers `accessed_oid` for body-enforcement checks.

    Extends `OriginArena.covers_readonly` by normalizing `field_decl` via
    `canonical_origin_key` and peeling `interior_origin` wrappers on `accessed_oid`
    (so `imm self.arena._call_arg_pool` covers `ImmSpan(self.arena._call_arg_pool)[0]`).
    """
    if (
        not allowed_oid.is_valid()
        or not accessed_oid.is_valid()
        or Int(allowed_oid.raw) >= Int(origins.count())
        or Int(accessed_oid.raw) >= Int(origins.count())
    ):
        return False
    if origins.covers_readonly(allowed_oid, accessed_oid):
        return True
    var allow_key = canonical_origin_key(origins, allowed_oid)
    var acc_key = canonical_origin_key(origins, accessed_oid)
    if not allow_key.is_valid() or not acc_key.is_valid():
        return False
    if allow_key == acc_key:
        return True

    # If `allowed` is an `origin_subtree(b)`, also allow matching `b`.
    var allow_sub_base = OriginId.INVALID
    if case .origin_subtree(ab, _) = origins.get(allow_key):
        allow_sub_base = canonical_origin_key(origins, ab)

    var cur = acc_key
    for _ in range(32):
        if not cur.is_valid() or Int(cur.raw) >= Int(origins.count()):
            break
        if cur == allow_key or (
            allow_sub_base.is_valid() and cur == allow_sub_base
        ):
            return True
        match origins.get(cur):
            case .origin_mut_cast(_, inner):
                cur = canonical_origin_key(origins, inner)
            case .origin_field(base, _, _, _):
                cur = canonical_origin_key(origins, base)
            case .origin_element(base, _, _):
                cur = canonical_origin_key(origins, base)
            case .interior_origin(base, _, _):
                cur = canonical_origin_key(origins, base)
            case .origin_subtree(base, _):
                cur = canonical_origin_key(origins, base)
            case _:
                break
    return False


def _register_restricted_root(
    mut contract: FunctionAccessContract,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    root_oid: OriginId,
    allowed_span: SliceSpan,
    arg_tops_by_slot: Dict[Int, OriginId],
    origin_subst: Dict[OriginId, OriginId],
):
    var rkey = canonical_origin_key(origins, root_oid)
    if not rkey.is_valid():
        return
    var pairs = List[Tuple[OriginId, AccessPerm]]()
    if not allowed_span.is_empty():
        var raw_oids = List[OriginId]()
        var av = dm.arenas.types.access_origin_view(allowed_span)
        for i in range(len(av)):
            raw_oids.append(av[i])
        for i in range(len(raw_oids)):
            var a_oid = raw_oids[i]
            var perm = access_perm_from_origin(origins, a_oid)
            var sub_o = substitute_access_origin(
                origins, a_oid, arg_tops_by_slot, origin_subst
            )
            if sub_o.is_valid() and not is_untracked_or_invalid_origin(
                origins, sub_o
            ):
                pairs.append((sub_o, perm))
    contract.restricted_roots[rkey] = pairs^


def _get_enclosing_fn_type_and_meta(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> Tuple[List[FnParamSpec], TypeId, Optional[FnMetadata]]:
    var specs = List[FnParamSpec]()
    var ret_tid = TypeId.INVALID
    var fn_tid = TypeId.INVALID
    if cfg.is_lambda and cfg.file_id.is_valid() and cfg.lambda_expr.is_valid():
        if case .some(cv) = phase3.typed_info.expr_cvalues.find(
            p3_expr_key(cfg.file_id, cfg.lambda_expr)
        ):
            fn_tid = cv.type_id
    elif dm.arenas.decls.is_valid_id(
        cfg.fn_decl
    ) and dm.arenas.decls.has_signature(cfg.fn_decl):
        fn_tid = dm.arenas.decls.get_signature(cfg.fn_decl).type_id

    if not fn_tid.is_valid() or Int(fn_tid.raw) >= Int(dm.arenas.types.count()):
        return (specs^, ret_tid, None)
    var ft = dm.arenas.types.resolve_canonical(fn_tid)
    if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
        return (specs^, ret_tid, None)
    if case .generator_type(_, gb, _) = dm.arenas.types.get(ft).kind:
        ft = dm.arenas.types.resolve_canonical(gb)
    if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
        return (specs^, ret_tid, None)
    if case .fn_type(_, a_sp, r_tid, midx) = dm.arenas.types.get(ft).kind:
        ret_tid = r_tid
        var sv = dm.arenas.types.fn_param_slice_view(a_sp)
        for i in range(len(sv)):
            specs.append(sv[i])
        if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
            return (specs^, ret_tid, dm.arenas.types.fn_metadata(midx))
    return (specs^, ret_tid, None)


def build_function_access_contract(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
) -> FunctionAccessContract:
    """Builds the body enforcement `FunctionAccessContract` for `cfg`.

    Returns `has_contract = False` for unrefined functions and unchecked
    `@__unsafe_nested_origins_read_{only,none}` functions without `access_sets`.
    """
    var contract = FunctionAccessContract()
    var fn_info = _get_enclosing_fn_type_and_meta(cfg, dm, phase3)
    var ap_specs = fn_info[0].copy()
    var ret_tid = fn_info[1]
    if not fn_info[2]:
        return contract^
    var fm = fn_info[2].value()
    if fm.access_sets.is_empty():
        return contract^

    contract.has_contract = True
    if ret_tid.is_valid() and Int(ret_tid.raw) < Int(dm.arenas.types.count()):
        var crt = dm.arenas.types.resolve_canonical(ret_tid)
        if crt.is_valid() and Int(crt.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(_, _, _) = dm.arenas.types.get(crt).kind:
                contract.returns_ref = True

    if cfg.is_lambda and cfg.file_id.is_valid() and cfg.lambda_expr.is_valid():
        contract.clause_span = (
            phase3.typed_info.lambda_access_clause_spans.find(
                p3_expr_key(cfg.file_id, cfg.lambda_expr)
            ).or_else(cfg.span)
        )
    elif dm.arenas.decls.is_valid_id(cfg.fn_decl):
        contract.clause_span = dm.access_clause_spans.find(cfg.fn_decl).or_else(
            cfg.span
        )
    else:
        contract.clause_span = cfg.span

    # Map formal runtime arg slots (0..len(ap_specs)-1) to CFG body param origins & types.
    var arg_tops_by_slot = Dict[Int, OriginId]()
    var arg_types_by_slot = Dict[Int, TypeId]()
    var non_out_params = List[Int]()
    for vi in range(len(cfg.values)):
        if cfg.values[vi].is_param and not cfg.values[vi].is_named_out:
            non_out_params.append(vi)

    for slot in range(len(ap_specs)):
        var found_vi = -1
        if dm.arenas.decls.is_valid_id(cfg.fn_decl):
            if case .some(ad) = dm.fn_arg_decls.find(
                (cfg.fn_decl, UInt32(slot))
            ):
                for ni in range(len(non_out_params)):
                    if cfg.values[non_out_params[ni]].decl_id == ad:
                        found_vi = non_out_params[ni]
                        break
        if found_vi < 0 and ap_specs[slot].name_sym != 0:
            for ni in range(len(non_out_params)):
                if (
                    cfg.values[non_out_params[ni]].name_sym
                    == ap_specs[slot].name_sym
                ):
                    found_vi = non_out_params[ni]
                    break
        if found_vi < 0 and slot < len(non_out_params):
            found_vi = non_out_params[slot]

        if found_vi >= 0:
            var vo = cfg.values[found_vi].origin_id
            var vt = cfg.values[found_vi].type_id
            if not vo.is_valid() and cfg.values[found_vi].decl_id.is_valid():
                vo = origins.intern_param_decl_ref(
                    cfg.values[found_vi].decl_id, OriginMutability.mut()
                )
            if vo.is_valid() and not is_untracked_or_invalid_origin(
                origins, vo
            ):
                arg_tops_by_slot[slot] = vo
                var rkey = canonical_origin_key(origins, vo)
                if rkey.is_valid():
                    contract.body_arg_roots.add(rkey)
            if vt.is_valid():
                arg_types_by_slot[slot] = vt
            elif ap_specs[slot].type_id.is_valid():
                arg_types_by_slot[slot] = ap_specs[slot].type_id

    var entries = List[OriginAccessSetEntry]()
    var ev = dm.arenas.types.access_set_view(fm.access_sets)
    for ei in range(len(ev)):
        entries.append(ev[ei])

    var empty_subst = Dict[OriginId, OriginId]()
    for ei in range(len(entries)):
        var ent = entries[ei]
        match ent.root:
            case .arg_storage(slot):
                if case .some(body_oid) = arg_tops_by_slot.find(Int(slot)):
                    _register_restricted_root(
                        contract,
                        dm,
                        origins,
                        body_oid,
                        ent.allowed,
                        arg_tops_by_slot,
                        empty_subst,
                    )
            case .origin_param(ro):
                var ro_st = origins.strip_mut_cast(ro)
                var handled_wc = False
                # Handle synthetic wildcard origin `implicit_origin_ref(0, num_args + slot)`
                if ro_st.is_valid() and Int(ro_st.raw) < Int(origins.count()):
                    if case .implicit_origin_ref(0, widx, _) = origins.get(
                        ro_st
                    ):
                        var wslot = Int(widx) - len(ap_specs)
                        if wslot >= 0 and wslot < len(ap_specs):
                            handled_wc = True
                            var w_tid = arg_types_by_slot.find(wslot).or_else(
                                ap_specs[wslot].type_id
                            )
                            var w_base = arg_tops_by_slot.find(wslot).or_else(
                                OriginId.INVALID
                            )
                            if w_tid.is_valid():
                                var embs = collect_embedded_origins(
                                    w_tid, dm, origins
                                )
                                for emb_i in range(len(embs)):
                                    var eo = anchor_foreign_struct_origin(
                                        embs[emb_i], w_base, cfg, dm, origins
                                    )
                                    if is_untracked_or_invalid_origin(
                                        origins, eo
                                    ):
                                        continue
                                    var wc_subst = Dict[OriginId, OriginId]()
                                    var ro_k = canonical_origin_key(origins, ro)
                                    if ro_k.is_valid():
                                        wc_subst[ro_k] = eo
                                    _register_restricted_root(
                                        contract,
                                        dm,
                                        origins,
                                        eo,
                                        ent.allowed,
                                        arg_tops_by_slot,
                                        wc_subst,
                                    )
                if not handled_wc:
                    _register_restricted_root(
                        contract,
                        dm,
                        origins,
                        ro,
                        ent.allowed,
                        arg_tops_by_slot,
                        empty_subst,
                    )
                    # Also bind `ref[ro]` parameter body origins when CFG used arg_decl
                    if dm.arenas.decls.is_valid_id(cfg.fn_decl):
                        var ro_k = canonical_origin_key(origins, ro)
                        for slot in range(len(ap_specs)):
                            if case .some(aro) = dm.arg_ref_origins.find(
                                (cfg.fn_decl, UInt32(slot))
                            ):
                                if canonical_origin_key(origins, aro) == ro_k:
                                    if case .some(bo) = arg_tops_by_slot.find(
                                        slot
                                    ):
                                        var bo_k = canonical_origin_key(
                                            origins, bo
                                        )
                                        if bo_k != ro_k:
                                            var r_sub = Dict[
                                                OriginId, OriginId
                                            ]()
                                            r_sub[ro_k] = bo
                                            _register_restricted_root(
                                                contract,
                                                dm,
                                                origins,
                                                bo,
                                                ent.allowed,
                                                arg_tops_by_slot,
                                                r_sub,
                                            )
            case .nested_all():
                contract.has_nested_all_cap = True
                var na_perm = AccessPerm.none
                if not ent.allowed.is_empty():
                    var av = dm.arenas.types.access_origin_view(ent.allowed)
                    na_perm = AccessPerm.imm
                    for ai in range(len(av)):
                        if (
                            access_perm_from_origin(origins, av[ai])
                            == AccessPerm.mut
                        ):
                            na_perm = AccessPerm.mut
                            break
                if na_perm.rank() < contract.nested_all_cap.rank():
                    contract.nested_all_cap = na_perm

    return contract^


def _check_access_against_contract(
    contract: FunctionAccessContract,
    accessed_oid: OriginId,
    req_perm: AccessPerm,
    span: FileSpan,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    mut emitted_keys: Set[Tuple[UInt32, UInt32, UInt32, UInt8]],
    mut diag_count: Int,
    depth: Int = 0,
):
    if (
        depth > 16
        or req_perm == AccessPerm.none
        or not accessed_oid.is_valid()
        or Int(accessed_oid.raw) >= Int(origins.count())
    ):
        return
    var st = origins.strip_mut_cast(accessed_oid)
    if not st.is_valid() or Int(st.raw) >= Int(origins.count()):
        return
    match origins.get(st):
        case .origin_union(uspan, _):
            var ops = origins.snapshot_union_ids(uspan)
            for i in range(len(ops)):
                _check_access_against_contract(
                    contract,
                    ops[i],
                    req_perm,
                    span,
                    dm,
                    origins,
                    diag,
                    emitted_keys,
                    diag_count,
                    depth + 1,
                )
            return
        case (
            .untracked_origin(_)
            | .any_origin(_)
            | .static_origin(_)
            | .comptime_origin(_)
        ):
            return
        case _:
            pass

    var leaf = _peel_origin_to_leaf(origins, st)
    var root_key = canonical_origin_key(origins, leaf)
    if not root_key.is_valid():
        return

    var violated = False
    if case .some(allowed_list) = contract.restricted_roots.find(root_key):
        var covered = False
        for i in range(len(allowed_list)):
            var allow_oid = allowed_list[i][0]
            var allow_perm = allowed_list[i][1]
            if req_perm.le(allow_perm) and contract_covers(
                origins, allow_oid, st
            ):
                covered = True
                break
        if not covered:
            violated = True
    elif (
        contract.has_nested_all_cap and root_key not in contract.body_arg_roots
    ):
        # Check if `leaf` is an incoming origin param / witness (not a local `var_decl`)
        var is_nested_param = False
        match origins.get(leaf):
            case .param_index_ref(_, _, _) | .witness_origin(_, _, _, _):
                is_nested_param = True
            case .param_decl_ref(pd, _):
                if dm.arenas.decls.is_valid_id(pd):
                    if (
                        dm.arenas.decls.get_entry(pd).kind
                        == DeclKind.param_decl
                    ):
                        is_nested_param = True
            case _:
                pass
        if is_nested_param and not req_perm.le(contract.nested_all_cap):
            violated = True

    if not violated:
        return

    var acc_key = canonical_origin_key(origins, st)
    var dedup = (span.file.raw, span.start_byte, acc_key.raw, req_perm.rank())
    if dedup in emitted_keys:
        return
    emitted_keys.add(dedup)

    var perm_word = String("mutable") if req_perm == AccessPerm.mut else String(
        "immutable"
    )
    var orig_str = format_origin_in(st, origins, dm)
    var did = diag.emit(
        "E-ACCESS-CONTRACT-VIOLATION",
        span,
        "access to '"
        + orig_str
        + "' ("
        + perm_word
        + ") is not permitted by the function's '__accesses' contract",
    )
    if contract.clause_span.file.is_valid():
        diag.add_note(
            did, contract.clause_span, "access contract declared here"
        )
    diag_count += 1


def _expr_is_discard(
    cfg: SemanticCFG, expr_id: ExprId, dm: DeclMaterializer
) -> Bool:
    if not expr_id.is_valid() or not dm.files.has_file(cfg.file_id):
        return False
    var u = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(expr_id)
    if not u.is_valid():
        return False
    match dm.files.asts[Int(cfg.ast_idx)].get_expr(u).kind:
        case .discard_lit():
            return True
        case .decl_ref(sym, _):
            return sym == StringInterner.SYM_WILDCARD
        case _:
            return False


def _is_ref_binding_var_op(cfg: SemanticCFG, op: CfgOp) -> Bool:
    if op.target_decl.is_valid():
        for vi in range(len(cfg.values)):
            if cfg.values[vi].decl_id == op.target_decl:
                return cfg.values[vi].is_ref_binding
    return False


def _check_expr_load(
    contract: FunctionAccessContract,
    cfg: SemanticCFG,
    expr_id: ExprId,
    span: FileSpan,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    mut emitted_keys: Set[Tuple[UInt32, UInt32, UInt32, UInt8]],
    mut diag_count: Int,
    depth: Int = 0,
):
    """Checks loads (`AccessPerm.imm`) performed when evaluating `expr_id` as a value.

    Does NOT recurse into call arguments (already checked by `CfgOpKind.call`),
    and does NOT widen `base.field` to `base`.
    """
    if (
        depth > 20
        or not expr_id.is_valid()
        or not cfg.file_id.is_valid()
        or not dm.files.has_file(cfg.file_id)
    ):
        return
    var ast_i = Int(cfg.ast_idx)
    var u = dm.files.asts[ast_i].unwrap_parens(expr_id)
    if not u.is_valid():
        return
    var key = p3_expr_key(cfg.file_id, u)
    if key in phase3.poisoned_exprs:
        return

    # If `u` is itself a resolved call, its arguments were checked at `CfgOpKind.call`;
    # check a load ONLY if the call returned a reference (`lvalue`) now being read!
    if key in phase3.typed_info.call_info:
        if case .some(cv) = phase3.typed_info.expr_cvalues.find(key):
            if (
                cv.category == ValueCategory.lvalue
                and cv.origin.is_valid()
                and not is_untracked_or_invalid_origin(origins, cv.origin)
            ):
                _check_access_against_contract(
                    contract,
                    cv.origin,
                    AccessPerm.imm,
                    span,
                    dm,
                    origins,
                    diag,
                    emitted_keys,
                    diag_count,
                )
        return

    var ek = dm.files.asts[ast_i].get_expr(u).kind
    match ek:
        case .decl_ref(_, _) | .attr_ref(_, _, _):
            var p = resolve_place(cfg, u, dm, origins, phase3)
            if p.origin.is_valid() and not is_untracked_or_invalid_origin(
                origins, p.origin
            ):
                _check_access_against_contract(
                    contract,
                    p.origin,
                    AccessPerm.imm,
                    span,
                    dm,
                    origins,
                    diag,
                    emitted_keys,
                    diag_count,
                )
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.comptime_expr:
                return
            if uop == AstUnaryOp.transfer_caret:
                var p = resolve_place(cfg, inner, dm, origins, phase3)
                if p.origin.is_valid() and not is_untracked_or_invalid_origin(
                    origins, p.origin
                ):
                    _check_access_against_contract(
                        contract,
                        p.origin,
                        AccessPerm.mut,
                        span,
                        dm,
                        origins,
                        diag,
                        emitted_keys,
                        diag_count,
                    )
                return
            _check_expr_load(
                contract,
                cfg,
                inner,
                span,
                dm,
                origins,
                diag,
                phase3,
                emitted_keys,
                diag_count,
                depth + 1,
            )
        case .binary_op(_, lhs, rhs):
            _check_expr_load(
                contract,
                cfg,
                lhs,
                span,
                dm,
                origins,
                diag,
                phase3,
                emitted_keys,
                diag_count,
                depth + 1,
            )
            _check_expr_load(
                contract,
                cfg,
                rhs,
                span,
                dm,
                origins,
                diag,
                phase3,
                emitted_keys,
                diag_count,
                depth + 1,
            )
        case .if_else(te, ce, ee):
            _check_expr_load(
                contract,
                cfg,
                te,
                span,
                dm,
                origins,
                diag,
                phase3,
                emitted_keys,
                diag_count,
                depth + 1,
            )
            _check_expr_load(
                contract,
                cfg,
                ce,
                span,
                dm,
                origins,
                diag,
                phase3,
                emitted_keys,
                diag_count,
                depth + 1,
            )
            _check_expr_load(
                contract,
                cfg,
                ee,
                span,
                dm,
                origins,
                diag,
                phase3,
                emitted_keys,
                diag_count,
                depth + 1,
            )
        case .tuple_lit(sp) | .list_lit(sp):
            var ev = dm.files.asts[ast_i].view_expr_ids(sp)
            var ev_copy = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                ev_copy.append(ev[i])
            for i in range(len(ev_copy)):
                _check_expr_load(
                    contract,
                    cfg,
                    ev_copy[i],
                    span,
                    dm,
                    origins,
                    diag,
                    phase3,
                    emitted_keys,
                    diag_count,
                    depth + 1,
                )
        case .magic_call(_, _):
            return
        case _:
            pass


def _classify_ref_propagation_call(
    ci: ResolvedCallInfo, dm: DeclMaterializer
) -> UInt8:
    """Classifies Mojo 1.3.0 stdlib reference-propagation intrinsics/constructors
    that lack explicit `__accesses(...)` in `std.mojoc`:
    - `0`: normal call (use `compute_effective_accesses`)
    - `1`: pure zero-access ref propagation (`rebind`, `downcast`, `Pointer(to=x)`,
           `__get_mvalue_as_litref`, `__get_litref_as_mvalue`, `origin_of`, etc.)
    - `2`: header-only read (`Span(other)`, `Pointer(other)`, `Span(list)`):
           reads argument storage as `imm`, emits ZERO nested-origin access!
    """
    if not dm.arenas.decls.is_valid_id(ci.callee_decl):
        return 0
    var cd = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, ci.callee_decl
    )
    if not dm.arenas.decls.is_valid_id(cd) or not dm.is_std_package_decl(cd):
        return 0
    var ce = dm.arenas.decls.get_entry(cd).copy()
    var nm = dm.arenas.interner.resolve_ref(ce.name_sym)
    if (
        nm == "rebind"
        or nm == "downcast"
        or nm == "__get_mvalue_as_litref"
        or nm == "__get_litref_as_mvalue"
        or nm == "origin_of"
        or nm == "type_of"
        or nm == "size_of"
        or nm == "align_of"
        or nm == "bit_width_of"
    ):
        return 1
    if nm == "__init__" and dm.arenas.decls.is_valid_id(ce.parent_decl):
        var pk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
            ce.parent_decl, dm.arenas.decls, dm.arenas.interner
        )
        if pk == StdSymbolKind.pointer or pk == StdSymbolKind.unsafe_pointer:
            if len(ci.args) == 1:
                if ci.args[0].convention == ArgConvention.ref_arg:
                    return 1  # `Pointer(to=x)` -> zero access on `x`
                return 2  # `Pointer(other)` -> storage imm only, zero nested access
        if pk == StdSymbolKind.span:
            if len(ci.args) == 1:
                return 2  # `Span(other)` / `Span(list)` -> storage imm only, zero nested access
    return 0


def _check_call_op_against_contract(
    contract: FunctionAccessContract,
    cfg: SemanticCFG,
    op: CfgOp,
    ci: ResolvedCallInfo,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    promoted_lambda_captures: Dict[UInt64, SliceSpan],
    mut emitted_keys: Set[Tuple[UInt32, UInt32, UInt32, UInt8]],
    mut diag_count: Int,
):
    # Skip poisoned callees/arguments
    if dm.arenas.decls.is_valid_id(ci.callee_decl):
        var ce = dm.arenas.decls.get_entry(ci.callee_decl).copy()
        if (
            ce.is_erroneous
            or ci.callee_decl in phase3.typed_info.poisoned_decls
        ):
            return
    if ci.result_type.is_valid() and dm.arenas.types.is_error_type(
        ci.result_type
    ):
        return

    var prop_kind = _classify_ref_propagation_call(ci, dm)
    if prop_kind == 1:
        return
    if prop_kind == 2:
        for ai in range(len(ci.args)):
            if ci.args[ai].expr.is_valid():
                var ap = resolve_place(
                    cfg, ci.args[ai].expr, dm, origins, phase3
                )
                if ap.origin.is_valid() and not is_untracked_or_invalid_origin(
                    origins, ap.origin
                ):
                    _check_access_against_contract(
                        contract,
                        ap.origin,
                        AccessPerm.imm,
                        op.span,
                        dm,
                        origins,
                        diag,
                        emitted_keys,
                        diag_count,
                    )
        return

    # Indirect callee expression load (e.g., `self.callback()`)
    if (
        not dm.arenas.decls.is_valid_id(ci.callee_decl)
        and op.target_expr.is_valid()
    ):
        _check_expr_load(
            contract,
            cfg,
            op.target_expr,
            op.span,
            dm,
            origins,
            diag,
            phase3,
            emitted_keys,
            diag_count,
        )

    var callee_meta = extract_callee_meta(ci, dm)
    var built = build_call_arg_places(
        cfg,
        ci,
        callee_meta,
        dm,
        origins,
        phase3,
        promoted_fn_captures,
        promoted_lambda_captures,
    )
    var eff = compute_effective_accesses(
        callee_meta,
        built.places,
        built.origin_subst,
        dm,
        origins,
        include_imm_reg_loads=True,
    )
    for ei in range(len(eff)):
        _check_access_against_contract(
            contract,
            eff[ei].origin,
            eff[ei].perm,
            op.span,
            dm,
            origins,
            diag,
            emitted_keys,
            diag_count,
        )

    # Check closure capture accesses for calls to closures
    var cap_origins = resolve_call_capture_origins(
        ci,
        cfg,
        op.expr_id,
        callee_meta.capture_origins,
        dm,
        origins,
        phase3,
        promoted_fn_captures,
        promoted_lambda_captures,
    )
    if not cap_origins.is_empty() and not callee_meta.is_nested_read_none():
        var cels = origins.snapshot_origin_set(cap_origins)
        for cei in range(len(cels)):
            var co = cels[cei].origin
            if is_untracked_or_invalid_origin(origins, co):
                continue
            var cperm = AccessPerm.mut
            if (
                cels[cei].mutability == OriginMutability.imm()
                or callee_meta.is_nested_ro()
            ):
                cperm = AccessPerm.imm
            _check_access_against_contract(
                contract,
                co,
                cperm,
                op.span,
                dm,
                origins,
                diag,
                emitted_keys,
                diag_count,
            )


def check_cfg_access_contract(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    mut scratch: Phase5Scratch,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan] = Dict[DeclId, SliceSpan](),
    promoted_lambda_captures: Dict[UInt64, SliceSpan] = Dict[
        UInt64, SliceSpan
    ](),
) -> Int:
    """Enforces `__accesses(...)` on the body of a single `SemanticCFG`.

    Returns the number of `E-ACCESS-CONTRACT-VIOLATION` diagnostics emitted.
    """
    if cfg.is_skipped or len(cfg.blocks) == 0 or not cfg.file_id.is_valid():
        return 0
    if dm.arenas.decls.is_valid_id(cfg.fn_decl):
        var fe = dm.arenas.decls.get_entry(cfg.fn_decl).copy()
        if (
            fe.source_kind != DeclOriginSource.mojo_source
            or fe.is_erroneous
            or cfg.fn_decl in phase3.typed_info.poisoned_decls
        ):
            return 0

    var contract = build_function_access_contract(
        cfg, dm, scratch.origins, phase3
    )
    if not contract.has_contract:
        return 0

    var emitted_keys = Set[Tuple[UInt32, UInt32, UInt32, UInt8]]()
    var diag_count = 0

    for bi in range(len(cfg.blocks)):
        if not cfg.blocks[bi].is_reachable:
            continue
        ref bops = cfg.blocks[bi].ops
        for oi in range(len(bops)):
            var op = cfg.ops[Int(bops[oi].raw)].copy()
            if op.expr_id.is_valid():
                if (
                    p3_expr_key(cfg.file_id, op.expr_id)
                    in phase3.poisoned_exprs
                ):
                    continue
            match op.kind:
                case .call:
                    if op.expr_id.is_valid():
                        if case .some(ci) = phase3.typed_info.call_info.find(
                            p3_expr_key(cfg.file_id, op.expr_id)
                        ):
                            _check_call_op_against_contract(
                                contract,
                                cfg,
                                op,
                                ci,
                                dm,
                                scratch.origins,
                                diag,
                                phase3,
                                promoted_fn_captures,
                                promoted_lambda_captures,
                                emitted_keys,
                                diag_count,
                            )
                case .assign:
                    var handled_ci = False
                    if op.expr_id.is_valid():
                        if case .some(ci_a) = phase3.typed_info.call_info.find(
                            p3_expr_key(cfg.file_id, op.expr_id)
                        ):
                            # Check call-backed assignments (`a[i] = v`, `x += 1`),
                            # NOT plain `a = b`
                            var is_plain_assign = False
                            if dm.files.has_file(cfg.file_id):
                                var u = dm.files.asts[
                                    Int(cfg.ast_idx)
                                ].unwrap_parens(op.expr_id)
                                if u.is_valid():
                                    if case .binary_op(bop, lhs, _) = (
                                        dm.files.asts[Int(cfg.ast_idx)]
                                        .get_expr(u)
                                        .kind
                                    ):
                                        if bop == AstBinaryOp.assign:
                                            var lu = dm.files.asts[
                                                Int(cfg.ast_idx)
                                            ].unwrap_parens(lhs)
                                            var is_sub = False
                                            if lu.is_valid():
                                                if case .subscript(_, _) = (
                                                    dm.files.asts[
                                                        Int(cfg.ast_idx)
                                                    ]
                                                    .get_expr(lu)
                                                    .kind
                                                ):
                                                    is_sub = True
                                            if not is_sub:
                                                is_plain_assign = True
                            if not is_plain_assign:
                                handled_ci = True
                                _check_call_op_against_contract(
                                    contract,
                                    cfg,
                                    op,
                                    ci_a,
                                    dm,
                                    scratch.origins,
                                    diag,
                                    phase3,
                                    promoted_fn_captures,
                                    promoted_lambda_captures,
                                    emitted_keys,
                                    diag_count,
                                )
                    if not handled_ci:
                        if op.target_expr.is_valid() and not _expr_is_discard(
                            cfg, op.target_expr, dm
                        ):
                            var tp = resolve_place(
                                cfg, op.target_expr, dm, scratch.origins, phase3
                            )
                            var m_oid = (
                                tp.origin if tp.origin.is_valid() else op.origin_id
                            )
                            if m_oid.is_valid():
                                _check_access_against_contract(
                                    contract,
                                    m_oid,
                                    AccessPerm.mut,
                                    op.span,
                                    dm,
                                    scratch.origins,
                                    diag,
                                    emitted_keys,
                                    diag_count,
                                )
                        if op.rhs_expr.is_valid():
                            _check_expr_load(
                                contract,
                                cfg,
                                op.rhs_expr,
                                op.span,
                                dm,
                                scratch.origins,
                                diag,
                                phase3,
                                emitted_keys,
                                diag_count,
                            )
                case .var_decl | .rebind:
                    if (
                        not _is_ref_binding_var_op(cfg, op)
                        and op.rhs_expr.is_valid()
                    ):
                        _check_expr_load(
                            contract,
                            cfg,
                            op.rhs_expr,
                            op.span,
                            dm,
                            scratch.origins,
                            diag,
                            phase3,
                            emitted_keys,
                            diag_count,
                        )
                case .transfer:
                    var tr_oid = op.origin_id
                    if not tr_oid.is_valid() and op.target_expr.is_valid():
                        tr_oid = resolve_place(
                            cfg, op.target_expr, dm, scratch.origins, phase3
                        ).origin
                    if tr_oid.is_valid():
                        _check_access_against_contract(
                            contract,
                            tr_oid,
                            AccessPerm.mut,
                            op.span,
                            dm,
                            scratch.origins,
                            diag,
                            emitted_keys,
                            diag_count,
                        )
                case .read_place:
                    if op.expr_id.is_valid():
                        _check_expr_load(
                            contract,
                            cfg,
                            op.expr_id,
                            op.span,
                            dm,
                            scratch.origins,
                            diag,
                            phase3,
                            emitted_keys,
                            diag_count,
                        )
                    elif op.origin_id.is_valid():
                        _check_access_against_contract(
                            contract,
                            op.origin_id,
                            AccessPerm.imm,
                            op.span,
                            dm,
                            scratch.origins,
                            diag,
                            emitted_keys,
                            diag_count,
                        )
                case .runtime_assert:
                    if op.expr_id.is_valid():
                        _check_expr_load(
                            contract,
                            cfg,
                            op.expr_id,
                            op.span,
                            dm,
                            scratch.origins,
                            diag,
                            phase3,
                            emitted_keys,
                            diag_count,
                        )
                    if op.rhs_expr.is_valid():
                        _check_expr_load(
                            contract,
                            cfg,
                            op.rhs_expr,
                            op.span,
                            dm,
                            scratch.origins,
                            diag,
                            phase3,
                            emitted_keys,
                            diag_count,
                        )
                case _:
                    pass

        # Check terminators (`ret` skips load when `contract.returns_ref`)
        match cfg.blocks[bi].term:
            case .ret(re, rspan):
                if re.is_valid() and not contract.returns_ref:
                    _check_expr_load(
                        contract,
                        cfg,
                        re,
                        rspan if rspan.file.is_valid() else cfg.span,
                        dm,
                        scratch.origins,
                        diag,
                        phase3,
                        emitted_keys,
                        diag_count,
                    )
            case .cond_branch(ce, _, _):
                if ce.is_valid():
                    var cspan = (
                        dm.files.asts[Int(cfg.ast_idx)]
                        .get_expr(ce)
                        .span if dm.files.has_file(cfg.file_id) else cfg.span
                    )
                    _check_expr_load(
                        contract,
                        cfg,
                        ce,
                        cspan,
                        dm,
                        scratch.origins,
                        diag,
                        phase3,
                        emitted_keys,
                        diag_count,
                    )
            case .switch_branch(se, _):
                if se.is_valid():
                    var sspan = (
                        dm.files.asts[Int(cfg.ast_idx)]
                        .get_expr(se)
                        .span if dm.files.has_file(cfg.file_id) else cfg.span
                    )
                    _check_expr_load(
                        contract,
                        cfg,
                        se,
                        sspan,
                        dm,
                        scratch.origins,
                        diag,
                        phase3,
                        emitted_keys,
                        diag_count,
                    )
            case .raise_exc(ee, _, espan):
                if ee.is_valid():
                    _check_expr_load(
                        contract,
                        cfg,
                        ee,
                        espan if espan.file.is_valid() else cfg.span,
                        dm,
                        scratch.origins,
                        diag,
                        phase3,
                        emitted_keys,
                        diag_count,
                    )
            case _:
                pass

    return diag_count


def check_cfgs_access_contracts(
    cfgs: List[SemanticCFG],
    dm: DeclMaterializer,
    mut scratch: Phase5Scratch,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan] = Dict[DeclId, SliceSpan](),
    promoted_lambda_captures: Dict[UInt64, SliceSpan] = Dict[
        UInt64, SliceSpan
    ](),
    cancel: CancelToken = CancelToken.none(),
) -> Int:
    """Enforces `__accesses(...)` callee body contracts across all lowered CFGs.
    """
    var total = 0
    for i in range(len(cfgs)):
        if cancel.is_cancelled():
            break
        total += check_cfg_access_contract(
            cfgs[i],
            dm,
            scratch,
            diag,
            phase3,
            promoted_fn_captures,
            promoted_lambda_captures,
        )
    return total
