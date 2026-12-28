"""CFG-driven lifetime checker over `TypedBody` CoreIR and two-tier origins.

Runs in a single pass (+ bounded dataflow fixed point for interior invalidation)
directly on `SemanticCFG` + `TypedBody` + `BodyOriginArena`:
1. Call-site exclusivity checking (`E_EXCLUSIVITY_CONFLICT`).
2. `__accesses(...)` contract checking (`E_ACCESS_CONTRACT_VIOLATION`).
3. Flow-sensitive interior origin tracking & invalidation (`E_INTERIOR_INVALIDATED`).
4. Escaping local reference checking on `LIT_RETURN` (`E_ESCAPING_LOCAL_REF`).

Every diagnostic depending on `Indeterminate` bindings, values, origins, or
`ERROR_TYPE_ID` is suppressed (zero cascading false positives).

# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:3139-3433
# upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1551-1710
# upstream: Mojo/lib/MojoParser/IREmitter.cpp:2539-2567
"""

from std.collections import Dict, List, Optional, Set

from mo_v4.base import (
    AnalysisResult,
    DeclId,
    DiagId,
    DiagNote,
    Diagnostic,
    FileLineIndex,
    IndeterminateReason,
    Severity,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    ArgConvention,
    CoreOpKind,
    CoreTypeKind,
    ERROR_TYPE_ID,
    OpId,
    ORIGIN_FLAG_FIELD_PROJECTION,
    OriginKind,
    OriginRef,
    OriginTable,
    TYPE_FLAG_MUT,
    ValueId,
)
from mo_v4.lifetimes.access_contract import (
    AccessContract,
    AccessKind,
    check_access_contract,
    check_access_contract_origin,
)
from mo_v4.lifetimes.cfg import CfgOpRef, SemanticCFG
from mo_v4.lifetimes.exclusivity import ExclusivityChecker
from mo_v4.lifetimes.interior import InteriorOriginTracker, InteriorState
from mo_v4.lifetimes.origins import BodyOriginArena, origin_covers
from mo_v4.sema_expr import TypedBody


comptime _MAX_INTERIOR_ITERS: Int = 32


# ===-----------------------------------------------------------------------===#
# Span, origin, and type helpers
# ===-----------------------------------------------------------------------===#


def _resolve_span(
    body: TypedBody,
    rel_start: UInt32,
    rel_end: UInt32,
    line_index: Optional[FileLineIndex],
) -> TextSpan:
    var abs_start = body.anchor_offset + rel_start
    var abs_end = body.anchor_offset + rel_end
    if abs_end < abs_start:
        abs_end = abs_start
    var path = body.file_path if body.file_path.byte_length() > 0 else String(
        "<unknown>"
    )
    if case .some(ref li) = line_index:
        var lc = li.line_col(abs_start)
        return TextSpan(path, abs_start, abs_end, lc[0], lc[1])
    return TextSpan(path, abs_start, abs_end, UInt32(1), UInt32(1))


def _is_ref_or_pointer_type(body: TypedBody, ty: TypeId) -> Bool:
    if not ty.is_valid() or Int(ty.raw) >= len(body.ir.types):
        return False
    var k = body.ir.types.get(ty).kind
    return k == CoreTypeKind.REF or k == CoreTypeKind.POINTER


def _is_mut_ref_type(body: TypedBody, ty: TypeId) -> Optional[Bool]:
    if not ty.is_valid() or Int(ty.raw) >= len(body.ir.types):
        return None
    var rec = body.ir.types.get(ty)
    if rec.kind == CoreTypeKind.REF or rec.kind == CoreTypeKind.POINTER:
        return Optional((rec.flags & TYPE_FLAG_MUT) != UInt16(0))
    return None


def _is_value_type(body: TypedBody, ty: TypeId) -> Bool:
    var eff_ty = body.ir.types.unwrap_alias(ty)
    if not eff_ty.is_valid() or Int(eff_ty.raw) >= len(body.ir.types):
        return False
    var k = body.ir.types.get(eff_ty).kind
    return (
        k == CoreTypeKind.VOID
        or k == CoreTypeKind.NEVER
        or k == CoreTypeKind.BOOL
        or k == CoreTypeKind.INT
        or k == CoreTypeKind.INT_LITERAL
        or k == CoreTypeKind.FLOAT
        or k == CoreTypeKind.FLOAT_LITERAL
        or k == CoreTypeKind.STRING_LITERAL
        or k == CoreTypeKind.SIMD
        or k == CoreTypeKind.DTYPE
    )


def _value_origin(body: TypedBody, vid: ValueId) -> OriginRef:
    if not vid.is_valid() or Int(vid.raw) >= len(body.ir.value_origins):
        return OriginRef.INVALID
    return body.ir.value_origins[Int(vid.raw)]


def _value_type(body: TypedBody, vid: ValueId) -> TypeId:
    if not vid.is_valid() or Int(vid.raw) >= len(body.ir.value_types):
        return TypeId.INVALID
    return body.ir.value_types[Int(vid.raw)]


def _root_of_path(path: String) -> String:
    var bs = path.as_bytes()
    for i in range(len(bs)):
        if bs[i] == 0x2E:  # '.'
            return String(StringSpan(unsafe_from_utf8=bs[0:i]))
    return path


def _has_dot(path: String) -> Bool:
    var bs = path.as_bytes()
    for i in range(len(bs)):
        if bs[i] == 0x2E:  # '.'
            return True
    return False


def _peel_origin_to_root(table: OriginTable, oid: OriginRef) -> OriginRef:
    var cur = oid
    for _ in range(32):
        if not cur.is_valid():
            return OriginRef.INVALID
        if case .some(rec) = table.get(cur):
            if (
                rec.kind == OriginKind.INTERIOR
                or rec.kind == OriginKind.ORIGIN_ELEMENT
                or rec.kind == OriginKind.WITNESS_ORIGIN
            ):
                cur = rec.parent
                continue
        break
    return cur


def _origin_contains_local(
    table: OriginTable,
    oid: OriginRef,
    local_origins: Set[UInt32],
    param_origins: Set[UInt32],
    depth: Int = 0,
) -> AnalysisResult[Optional[OriginRef]]:
    """Checks if `oid` (or any union member) is rooted at a local binding.

    Returns `KNOWN(Optional(local_oid))` when rooted at a local binding,
    `KNOWN(None)` when definitely non-local, and `INDETERMINATE` when depth
    fuel is exhausted or the origin reference is invalid/missing.
    """
    if depth > 24:
        return AnalysisResult[Optional[OriginRef]].indeterminate(
            IndeterminateReason.FUEL_EXHAUSTED
        )
    if not oid.is_valid():
        return AnalysisResult[Optional[OriginRef]].indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM
        )
    if oid.raw in local_origins:
        return AnalysisResult[Optional[OriginRef]].known(Optional(oid))
    if case .some(rec) = table.get(oid):
        if rec.kind == OriginKind.UNION:
            var mems = table.get_members(oid)
            var saw_indet = False
            var indet_reason = IndeterminateReason.NONE
            for i in range(len(mems)):
                var sub = _origin_contains_local(
                    table, mems[i], local_origins, param_origins, depth + 1
                )
                if sub.is_indeterminate():
                    saw_indet = True
                    indet_reason = sub.reason
                elif sub.is_known():
                    if case .some(ref inner_opt) = sub.value:
                        if inner_opt:
                            return sub.copy()
            if saw_indet:
                return AnalysisResult[Optional[OriginRef]].indeterminate(
                    indet_reason
                )
            return AnalysisResult[Optional[OriginRef]].known(None)
        if (
            rec.kind == OriginKind.EMPTY
            or rec.kind == OriginKind.STATIC
            or rec.kind == OriginKind.EXTERNAL
            or rec.kind == OriginKind.UNTRACKED
            or rec.kind == OriginKind.ANY
            or rec.kind == OriginKind.PARAM
        ):
            return AnalysisResult[Optional[OriginRef]].known(None)
        if rec.kind == OriginKind.BINDING:
            if oid.raw in param_origins:
                return AnalysisResult[Optional[OriginRef]].known(None)
            return AnalysisResult[Optional[OriginRef]].known(Optional(oid))
        if (
            rec.kind == OriginKind.INTERIOR
            or rec.kind == OriginKind.ORIGIN_ELEMENT
            or rec.kind == OriginKind.WITNESS_ORIGIN
        ):
            return _origin_contains_local(
                table, rec.parent, local_origins, param_origins, depth + 1
            )
    return AnalysisResult[Optional[OriginRef]].indeterminate(
        IndeterminateReason.UNRESOLVED_IMPORT
    )


def _find_callee_name(body: TypedBody, op_ref: CfgOpRef) -> String:
    if op_ref.name_sym.is_valid():
        var s = body.ir.resolve_str(op_ref.name_sym)
        if s.byte_length() > 0:
            return s
    if op_ref.callee_decl.is_valid():
        for di in range(len(body.ir.decls)):
            if body.ir.decls[di].decl_id == op_ref.callee_decl:
                return body.ir.resolve_str(body.ir.decls[di].name)
    return String("")


def _arg_convention_is_mut(conv: ArgConvention) -> Bool:
    return (
        conv == ArgConvention.MUT
        or conv == ArgConvention.VAR
        or conv == ArgConvention.OUT
        or conv == ArgConvention.DEINIT
        or conv == ArgConvention.MUT_REF
        or conv == ArgConvention.OWNED
    )


def _arg_convention_to_access_kind(conv: ArgConvention) -> AccessKind:
    if conv == ArgConvention.OUT:
        return AccessKind.INIT
    if conv == ArgConvention.DEINIT:
        return AccessKind.DEINIT
    if conv == ArgConvention.VAR or conv == ArgConvention.OWNED:
        return AccessKind.TAKE
    if conv == ArgConvention.MUT or conv == ArgConvention.MUT_REF:
        return AccessKind.MUT
    return AccessKind.READ


def _call_diag_span(
    body: TypedBody,
    op_ref: CfgOpRef,
    callee_name: String,
    call_span: TextSpan,
    line_index: Optional[FileLineIndex],
) -> TextSpan:
    """Positions call exclusivity diagnostics at the call's `(` token.

    # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1684
    """
    var rel_s = op_ref.span_start
    var rel_e = op_ref.span_end
    if rel_e <= rel_s:
        return call_span.copy()
    var best_end = rel_s
    var found_expr = False
    for ei in range(len(body.exprs)):
        ref ex = body.exprs[ei]
        if ex.node_offset == rel_s and ex.node_len > UInt32(0):
            var ee = ex.node_offset + ex.node_len
            if ee < rel_e and ee > best_end:
                best_end = ee
                found_expr = True
    var lparen_rel = rel_s
    if found_expr:
        lparen_rel = best_end
    elif callee_name.byte_length() > 0:
        var candidate = rel_s + UInt32(callee_name.byte_length())
        if candidate < rel_e:
            lparen_rel = candidate
    if lparen_rel > rel_s and lparen_rel < rel_e:
        var abs_lp = body.anchor_offset + lparen_rel
        var abs_end = body.anchor_offset + rel_e
        var path = (
            body.file_path if body.file_path.byte_length()
            > 0 else String("<unknown>")
        )
        if case .some(ref li) = line_index:
            var lc = li.line_col(abs_lp)
            return TextSpan(path, abs_lp, abs_end, lc[0], lc[1])
        return TextSpan(
            path,
            abs_lp,
            abs_end,
            call_span.line,
            call_span.col + (lparen_rel - rel_s),
        )
    return call_span.copy()


def _lookup_call_arg_info(
    body: TypedBody,
    table: BodyOriginArena,
    op_ref: CfgOpRef,
    arg_idx: Int,
    arg_vid: ValueId,
    arg_orig: OriginRef,
) -> Tuple[AccessKind, String, Bool]:
    """Infers `(AccessKind, arg_name, is_imm_reg)` for arg `arg_idx` of `LIT_CALL`.
    """
    # 1. Callee `CoreDecl` signature if lowered inside `body.ir.decls`.
    if op_ref.callee_decl.is_valid():
        for di in range(len(body.ir.decls)):
            ref d = body.ir.decls[di]
            if d.decl_id != op_ref.callee_decl:
                continue
            if UInt32(arg_idx) < d.arg_count:
                var slot = Int(d.arg_start) + arg_idx
                if slot >= 0 and slot < len(body.ir.args):
                    ref spec = body.ir.args[slot]
                    var name = body.ir.resolve_str(
                        spec.name
                    ) if spec.name.is_valid() else String("")
                    # upstream: Signatures.cpp:2395 (RegisterPassableTrivial -> ImmReg)
                    # upstream: OriginTrackable.cpp:347 (!hasAddress(ImmReg) -> no alias borrow)
                    var is_imm_reg = (
                        spec.convention == ArgConvention.READ
                        and spec.type_id.is_valid()
                        and _is_value_type(body, spec.type_id)
                    )
                    return (
                        _arg_convention_to_access_kind(spec.convention),
                        name,
                        is_imm_reg,
                    )
            break

    # 2. Operand `REF`/`POINTER` type mutability flag.
    var mut_ty = _is_mut_ref_type(body, _value_type(body, arg_vid))
    if mut_ty:
        return (
            AccessKind.MUT if mut_ty.value() else AccessKind.READ,
            String(""),
            False,
        )

    # 3. Unresolved callee (`callee_decl` invalid) without explicit ref type:
    #    conservatively treat as READ so `len(xs)` / `__getitem__` never
    #    falsely invalidate interior references just because `xs` is mutable;
    #    trivial scalar value args passed by READ have no addressable alias,
    #    unless the operand carries an owned interior origin (e.g. `value.view()`
    #    passed to a `ref Int` parameter of an unresolved constructor).
    var is_val = not _is_owned_interior_origin(
        table.table, arg_orig
    ) and _is_value_type(body, _value_type(body, arg_vid))
    return (AccessKind.READ, String(""), is_val)


def _append_unique_diag(
    mut out: List[Diagnostic],
    mut seen: Set[String],
    mut next_diag_id: UInt32,
    var d: Diagnostic,
):
    var key = String(
        t"{d.code}|{d.span.file_path}|{d.span.start_byte}|{d.span.end_byte}|{d.message}"
    )
    if key in seen:
        return
    seen.add(key)
    d.id = DiagId(next_diag_id)
    next_diag_id += UInt32(1)
    out.append(d^)


def _is_owned_interior_origin(table: OriginTable, oid: OriginRef) -> Bool:
    """True only for dynamic/owned container interior origins, not struct field projections.
    """
    if not oid.is_valid():
        return False
    if case .some(rec) = table.get(oid):
        return rec.kind == OriginKind.INTERIOR and (
            rec.flags & ORIGIN_FLAG_FIELD_PROJECTION
        ) == UInt16(0)
    return False


def _origin_is_indeterminate(table: OriginTable, oid: OriginRef) -> Bool:
    if not oid.is_valid():
        return False
    var res = origin_covers(table, oid, oid)
    return res.is_indeterminate()


def _fn_decl_returns_ref(body: TypedBody, cfg: SemanticCFG) -> Bool:
    if not cfg.fn_decl_id.is_valid():
        return False
    for di in range(len(body.ir.decls)):
        ref d = body.ir.decls[di]
        if d.decl_id == cfg.fn_decl_id:
            return _is_ref_or_pointer_type(body, d.return_type)
    return False


# ===-----------------------------------------------------------------------===#
# Main CFG lifetime verification pass
# ===-----------------------------------------------------------------------===#


def check_lifetimes_cfg(
    cfg: SemanticCFG,
    body: TypedBody,
    mut table: BodyOriginArena,
    strict_origins: Bool = False,
    strict_generic_exclusivity: Bool = False,
    line_index: Optional[FileLineIndex] = None,
) -> List[Diagnostic]:
    """Runs exclusivity, interior invalidation, and escaping-ref checks on `cfg`.
    """
    var empty_calls = Dict[String, AccessContract]()
    var empty_fn = AccessContract()
    return check_lifetimes_cfg_with_contracts(
        cfg,
        body,
        table,
        empty_fn,
        empty_calls,
        strict_origins,
        strict_generic_exclusivity,
        line_index,
    )


def check_lifetimes_cfg_with_contracts(
    cfg: SemanticCFG,
    body: TypedBody,
    mut table: BodyOriginArena,
    fn_contract: AccessContract,
    call_contracts: Dict[String, AccessContract],
    strict_origins: Bool = False,
    strict_generic_exclusivity: Bool = False,
    line_index: Optional[FileLineIndex] = None,
) -> List[Diagnostic]:
    """Full lifetime verification pass with explicit `__accesses` contracts.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:3139-3433
    """
    var diags = List[Diagnostic]()
    var seen_keys = Set[String]()
    var next_diag_id: UInt32 = UInt32(0)

    if cfg.block_count() == 0:
        return diags^

    # 1. Seed bindings, locals, params, and indeterminate symbols from `TypedBody`.
    var local_names = Set[String]()
    var param_names = Set[String]()
    var indet_names = Set[String]()
    var local_decls = Set[UInt32]()
    var local_decl_spans = Dict[String, TextSpan]()

    var local_origins = Set[UInt32]()
    var param_origins = Set[UInt32]()
    var value_to_path = Dict[UInt32, String]()
    var value_to_origin = Dict[UInt32, OriginRef]()
    var value_is_local = Set[UInt32]()
    var value_is_ref = Set[UInt32]()
    var value_is_indet = Set[UInt32]()

    for bi in range(len(body.bindings)):
        ref b = body.bindings[bi]
        if b.is_indeterminate:
            indet_names.add(b.name_str)
        if b.is_param:
            param_names.add(b.name_str)
        elif not b.is_comptime and not b.is_origin and not b.is_type_value:
            local_names.add(b.name_str)
            if b.decl_id.is_valid():
                local_decls.add(b.decl_id.raw)
            local_decl_spans[b.name_str] = _resolve_span(
                body, b.decl_offset, b.decl_offset + b.decl_len, line_index
            )

    var fn_returns_ref = _fn_decl_returns_ref(body, cfg)

    # 2. Pre-scan reachable blocks once to collect local decls, value paths,
    #    origins, and interior bindings (zero AST re-walk).
    var tracker = InteriorOriginTracker()

    for ri in range(len(cfg.rpo_order)):
        var bid = cfg.rpo_order[ri]
        if not bid.is_valid() or bid.index() >= cfg.block_count():
            continue
        ref blk = cfg.blocks[bid.index()]
        if not blk.is_reachable or blk.is_dead:
            continue

        for oi in range(len(blk.ops)):
            var op_ref = blk.ops[oi]
            if op_ref.is_dead:
                continue
            var op_id = op_ref.op_id
            if not op_id.is_valid() or Int(op_id.raw) >= body.ir.op_count():
                continue
            ref ir_op = body.ir.ops[Int(op_id.raw)]
            var op_s = Int(ir_op.operand_start)
            var op_n = Int(ir_op.operand_count)
            var res_vid = body.ir.get_op_result(op_id, 0)
            var res_orig = op_ref.origin
            if not res_orig.is_valid() and res_vid.is_valid():
                res_orig = _value_origin(body, res_vid)
            var op_name = body.ir.resolve_str(
                op_ref.name_sym
            ) if op_ref.name_sym.is_valid() else String("")

            # Propagate indeterminate marker from operands, names, or ERROR_TYPE_ID.
            var op_indet = op_ref.type_id == ERROR_TYPE_ID
            if op_name.byte_length() > 0 and op_name in indet_names:
                op_indet = True
            for ai in range(op_n):
                var opv = body.ir.operands[op_s + ai]
                if opv.is_valid() and opv.raw in value_is_indet:
                    op_indet = True
            if res_orig.is_valid() and _origin_is_indeterminate(
                table.table, res_orig
            ):
                op_indet = True

            if op_ref.kind == CoreOpKind.LIT_ALLOCA:
                if op_name.byte_length() > 0:
                    local_names.add(op_name)
                    if op_name not in local_decl_spans:
                        local_decl_spans[op_name] = _resolve_span(
                            body, op_ref.span_start, op_ref.span_end, line_index
                        )
                if op_ref.callee_decl.is_valid():
                    local_decls.add(op_ref.callee_decl.raw)
                if res_vid.is_valid():
                    value_is_local.add(res_vid.raw)
                    if op_name.byte_length() > 0:
                        value_to_path[res_vid.raw] = op_name
                    if _is_ref_or_pointer_type(
                        body, op_ref.type_id
                    ) or _is_ref_or_pointer_type(
                        body, _value_type(body, res_vid)
                    ):
                        value_is_ref.add(res_vid.raw)
                    if op_indet:
                        value_is_indet.add(res_vid.raw)
                        if op_name.byte_length() > 0:
                            indet_names.add(op_name)

                # Determine initializer origin (if any) and register interior refs.
                var init_orig = res_orig
                if (
                    not init_orig.is_valid()
                    and op_n > 0
                    and body.ir.operands[op_s].is_valid()
                ):
                    var op0 = body.ir.operands[op_s]
                    if case .some(rhs_o) = value_to_origin.find(op0.raw):
                        init_orig = rhs_o
                    else:
                        init_orig = _value_origin(body, op0)

                if res_orig.is_valid() and not _is_owned_interior_origin(
                    table.table, res_orig
                ):
                    if case .some(rrec) = table.get(res_orig):
                        if rrec.kind == OriginKind.BINDING:
                            local_origins.add(res_orig.raw)
                            if res_vid.is_valid():
                                value_to_origin[res_vid.raw] = res_orig
                        elif rrec.kind == OriginKind.PARAM:
                            param_origins.add(res_orig.raw)
                            if res_vid.is_valid():
                                value_to_origin[res_vid.raw] = res_orig
                        else:
                            if res_vid.is_valid():
                                value_to_origin[res_vid.raw] = res_orig
                elif init_orig.is_valid():
                    if res_vid.is_valid():
                        value_to_origin[res_vid.raw] = init_orig
                    if _is_owned_interior_origin(table.table, init_orig):
                        var cpath = String("")
                        if op_n > 0 and body.ir.operands[op_s].is_valid():
                            if case .some(rp) = value_to_path.find(
                                body.ir.operands[op_s].raw
                            ):
                                cpath = rp
                        if cpath.byte_length() == 0:
                            if case .some(irec) = table.get(init_orig):
                                if irec.parent.is_valid():
                                    var root_o = _peel_origin_to_root(
                                        table.table, irec.parent
                                    )
                                    for kv in value_to_origin.items():
                                        if kv.value == root_o:
                                            if case .some(
                                                pn
                                            ) = value_to_path.find(kv.key):
                                                cpath = pn
                                                break
                        var lbl = (
                            String(t'{cpath}["element"]') if cpath.byte_length()
                            > 0 else op_name
                        )
                        var iid_opt = tracker.register_from_origin_table(
                            table.table, init_orig, lbl, cpath, op_indet
                        )
                        if iid_opt and op_name.byte_length() > 0:
                            tracker.bind_ref(
                                op_name, iid_opt.value(), res_vid, op_indet
                            )
                            if op_n > 0 and body.ir.operands[op_s].is_valid():
                                tracker.alias_value(
                                    op_name, body.ir.operands[op_s]
                                )

            elif op_ref.kind == CoreOpKind.LIT_REF:
                if res_vid.is_valid():
                    if op_name.byte_length() > 0:
                        value_to_path[res_vid.raw] = op_name
                    if op_name in local_names or (
                        op_ref.callee_decl.is_valid()
                        and op_ref.callee_decl.raw in local_decls
                    ):
                        value_is_local.add(res_vid.raw)
                    if res_orig.is_valid():
                        value_to_origin[res_vid.raw] = res_orig
                        if case .some(rrec) = table.get(res_orig):
                            if rrec.kind == OriginKind.PARAM:
                                param_origins.add(res_orig.raw)
                            elif (
                                rrec.kind == OriginKind.BINDING
                                and op_name in local_names
                            ):
                                local_origins.add(res_orig.raw)
                    if _is_ref_or_pointer_type(
                        body, op_ref.type_id
                    ) or _is_ref_or_pointer_type(
                        body, _value_type(body, res_vid)
                    ):
                        value_is_ref.add(res_vid.raw)
                    if op_indet:
                        value_is_indet.add(res_vid.raw)
                    if res_orig.is_valid() and _is_owned_interior_origin(
                        table.table, res_orig
                    ):
                        var cpath = _root_of_path(op_name)
                        var lbl = (
                            String(t'{cpath}["element"]') if cpath.byte_length()
                            > 0 else op_name
                        )
                        var iid_opt = tracker.register_from_origin_table(
                            table.table, res_orig, lbl, cpath, op_indet
                        )
                        if iid_opt and op_name.byte_length() > 0:
                            tracker.bind_ref(
                                op_name, iid_opt.value(), res_vid, op_indet
                            )
                    elif op_name.byte_length() > 0 and not res_orig.is_valid():
                        tracker.alias_value(op_name, res_vid)

            elif op_ref.kind == CoreOpKind.LIT_GETATTR:
                if res_vid.is_valid():
                    var base_path = String("")
                    var base_local = False
                    var base_orig = OriginRef.INVALID
                    if op_n > 0 and body.ir.operands[op_s].is_valid():
                        var op0 = body.ir.operands[op_s]
                        if case .some(bp) = value_to_path.find(op0.raw):
                            base_path = bp
                        if op0.raw in value_is_local:
                            base_local = True
                        if case .some(bo) = value_to_origin.find(op0.raw):
                            base_orig = bo
                        else:
                            base_orig = _value_origin(body, op0)
                    if (
                        base_path.byte_length() > 0
                        and op_name.byte_length() > 0
                    ):
                        value_to_path[res_vid.raw] = String(
                            t"{base_path}.{op_name}"
                        )
                    elif op_n == 0 and _has_dot(op_name):
                        value_to_path[res_vid.raw] = op_name
                    if base_local:
                        value_is_local.add(res_vid.raw)
                    if res_orig.is_valid():
                        value_to_origin[res_vid.raw] = res_orig
                    elif base_orig.is_valid():
                        value_to_origin[res_vid.raw] = base_orig
                    if _is_ref_or_pointer_type(body, op_ref.type_id):
                        value_is_ref.add(res_vid.raw)
                    if op_indet:
                        value_is_indet.add(res_vid.raw)
                    if res_orig.is_valid() and _is_owned_interior_origin(
                        table.table, res_orig
                    ):
                        var fp = value_to_path.find(res_vid.raw).or_else(
                            op_name
                        )
                        var iid_opt = tracker.register_from_origin_table(
                            table.table,
                            res_orig,
                            String(t'{fp}["element"]'),
                            base_path if base_path.byte_length() > 0 else fp,
                            op_indet,
                        )
                        if iid_opt:
                            tracker.bind_ref(
                                fp, iid_opt.value(), res_vid, op_indet
                            )

            elif op_ref.kind == CoreOpKind.LIT_LOAD:
                if res_vid.is_valid():
                    if op_n > 0 and body.ir.operands[op_s].is_valid():
                        var op0 = body.ir.operands[op_s]
                        if case .some(sp) = value_to_path.find(op0.raw):
                            value_to_path[res_vid.raw] = sp
                            tracker.alias_value(sp, res_vid)
                        if op0.raw in value_is_local:
                            value_is_local.add(res_vid.raw)
                        if op0.raw in value_is_ref:
                            value_is_ref.add(res_vid.raw)
                        if case .some(so) = value_to_origin.find(op0.raw):
                            value_to_origin[res_vid.raw] = so
                    if res_orig.is_valid():
                        value_to_origin[res_vid.raw] = res_orig
                    if op_indet:
                        value_is_indet.add(res_vid.raw)

            elif op_ref.kind == CoreOpKind.LIT_CALL:
                if res_vid.is_valid():
                    if res_orig.is_valid():
                        value_to_origin[res_vid.raw] = res_orig
                        if _is_owned_interior_origin(table.table, res_orig):
                            var cpath = String("")
                            if op_n > 0 and body.ir.operands[op_s].is_valid():
                                if case .some(ap) = value_to_path.find(
                                    body.ir.operands[op_s].raw
                                ):
                                    cpath = ap
                            if cpath.byte_length() > 0:
                                value_to_path[res_vid.raw] = cpath
                            var lbl = String(
                                t'{cpath}["element"]'
                            ) if cpath.byte_length() > 0 else _find_callee_name(
                                body, op_ref
                            )
                            var iid_opt = tracker.register_from_origin_table(
                                table.table, res_orig, lbl, cpath, op_indet
                            )
                            if iid_opt:
                                tracker.bind_ref(
                                    String(t"__call_res_{res_vid.raw}"),
                                    iid_opt.value(),
                                    res_vid,
                                    op_indet,
                                )
                        else:
                            if case .some(rrec) = table.get(res_orig):
                                if (
                                    rrec.kind == OriginKind.ORIGIN_ELEMENT
                                    and op_n > 0
                                    and body.ir.operands[op_s].is_valid()
                                ):
                                    if case .some(ap) = value_to_path.find(
                                        body.ir.operands[op_s].raw
                                    ):
                                        if ap.byte_length() > 0:
                                            value_to_path[res_vid.raw] = ap
                    if _is_ref_or_pointer_type(
                        body, op_ref.type_id
                    ) or _is_ref_or_pointer_type(
                        body, _value_type(body, res_vid)
                    ):
                        value_is_ref.add(res_vid.raw)
                        # Propagate local origin if call returned a ref/pointer derived from a local.
                        if (
                            not res_orig.is_valid()
                            and op_n > 0
                            and body.ir.operands[op_s].is_valid()
                        ):
                            var op0 = body.ir.operands[op_s]
                            if op0.raw in value_is_local:
                                value_is_local.add(res_vid.raw)
                            if case .some(ao) = value_to_origin.find(op0.raw):
                                value_to_origin[res_vid.raw] = ao
                    if op_indet:
                        value_is_indet.add(res_vid.raw)

            else:
                if res_vid.is_valid():
                    if res_orig.is_valid():
                        value_to_origin[res_vid.raw] = res_orig
                    if op_indet:
                        value_is_indet.add(res_vid.raw)

    # 3. Flow-sensitive interior invalidation + exclusivity + contract + escaping checks.
    var num_blocks = cfg.block_count()
    var block_in = List[List[InteriorState]](capacity=num_blocks)
    var block_out = List[List[InteriorState]](capacity=num_blocks)
    var has_in = List[Bool](capacity=num_blocks)
    var has_out = List[Bool](capacity=num_blocks)
    var initial_states = List[InteriorState](capacity=len(tracker.bindings))
    for _ in range(len(tracker.bindings)):
        initial_states.append(InteriorState.valid())
    for _ in range(num_blocks):
        block_in.append(initial_states.copy())
        block_out.append(initial_states.copy())
        has_in.append(False)
        has_out.append(False)

    var excl = ExclusivityChecker(
        strict_generic_exclusivity=strict_generic_exclusivity
    )

    # Run bounded dataflow iterations for interior state convergence across joins/loops.
    var iters = 0
    var changed = True
    while changed and iters < _MAX_INTERIOR_ITERS:
        changed = False
        iters += 1
        var is_final_pass = iters == 1 or len(tracker.bindings) == 0

        for ri in range(len(cfg.rpo_order)):
            var bid = cfg.rpo_order[ri]
            if not bid.is_valid() or bid.index() >= num_blocks:
                continue
            var bi = bid.index()
            ref blk = cfg.blocks[bi]
            if not blk.is_reachable or blk.is_dead:
                continue

            # Join predecessor exit states.
            var preds = cfg.predecessors(bid)
            var joined = initial_states.copy()
            var any_pred = False
            for pi in range(len(preds)):
                var pbi = preds[pi].index()
                if pbi < num_blocks and has_out[pbi]:
                    if not any_pred:
                        joined = block_out[pbi].copy()
                        any_pred = True
                    else:
                        for si in range(len(joined)):
                            joined[si] = InteriorState.merge(
                                joined[si], block_out[pbi][si]
                            )
            if not any_pred:
                joined = initial_states.copy()

            var in_changed = not has_in[bi]
            if not in_changed:
                for si in range(len(joined)):
                    if not joined[si].equals_state(block_in[bi][si]):
                        in_changed = True
                        break
            block_in[bi] = joined.copy()
            has_in[bi] = True
            tracker.restore_states(joined)

            for oi in range(len(blk.ops)):
                var op_ref = blk.ops[oi]
                if op_ref.is_dead:
                    continue
                var op_id = op_ref.op_id
                if not op_id.is_valid() or Int(op_id.raw) >= body.ir.op_count():
                    continue
                ref ir_op = body.ir.ops[Int(op_id.raw)]
                var op_s = Int(ir_op.operand_start)
                var op_n = Int(ir_op.operand_count)
                var res_vid = body.ir.get_op_result(op_id, 0)
                var op_span_ready = False
                var op_span = TextSpan.unknown()
                var op_name = body.ir.resolve_str(
                    op_ref.name_sym
                ) if op_ref.name_sym.is_valid() else String("")

                if op_ref.kind == CoreOpKind.LIT_ALLOCA:
                    if op_name.byte_length() > 0:
                        var rhs_indet = (
                            op_n > 0
                            and body.ir.operands[op_s].is_valid()
                            and body.ir.operands[op_s].raw in value_is_indet
                        )
                        tracker.redefine_ref(
                            op_name, rhs_indet or (op_name in indet_names)
                        )

                elif op_ref.kind == CoreOpKind.LIT_LOAD:
                    if op_n > 0 and body.ir.operands[op_s].is_valid():
                        op_span = _resolve_span(
                            body, op_ref.span_start, op_ref.span_end, line_index
                        )
                        var src = body.ir.operands[op_s]
                        var src_indet = src.raw in value_is_indet
                        var src_path = value_to_path.find(src.raw).or_else(
                            op_name
                        )
                        var src_orig = value_to_origin.find(src.raw).or_else(
                            op_ref.origin
                        )
                        if not src_indet and src_path.byte_length() > 0:
                            src_indet = src_path in indet_names
                        if not src_indet and src_orig.is_valid():
                            src_indet = _origin_is_indeterminate(
                                table.table, src_orig
                            )
                        var d_int = tracker.check_value_use(
                            src, op_span, src_indet
                        )
                        if d_int:
                            _append_unique_diag(
                                diags,
                                seen_keys,
                                next_diag_id,
                                d_int.value().copy(),
                            )
                        elif (
                            src_path.byte_length() > 0
                            and not src_orig.is_valid()
                        ):
                            var d_int2 = tracker.check_use(
                                src_path, op_span, src_indet
                            )
                            if d_int2:
                                _append_unique_diag(
                                    diags,
                                    seen_keys,
                                    next_diag_id,
                                    d_int2.value().copy(),
                                )
                        if is_final_pass and fn_contract.has_contract:
                            if src_path.byte_length() > 0:
                                var dc = check_access_contract(
                                    fn_contract,
                                    src_path,
                                    AccessKind.READ,
                                    op_span,
                                    src_indet,
                                )
                                if dc:
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        dc.value().copy(),
                                    )
                            if src_orig.is_valid():
                                var dco = check_access_contract_origin(
                                    fn_contract,
                                    table.table,
                                    src_orig,
                                    src_path,
                                    AccessKind.READ,
                                    op_span,
                                    src_indet,
                                )
                                if dco:
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        dco.value().copy(),
                                    )

                elif op_ref.kind == CoreOpKind.LIT_STORE:
                    # Two forms:
                    #  - 2+ operands (or unnamed 1-op): operands[0] = destination, operands[1] = rhs
                    #  - 1 operand with name_sym set: name_sym = destination, operands[0] = rhs
                    var is_one_op_named = (
                        op_n == 1 and op_name.byte_length() > 0
                    )
                    var rhs_vid = body.ir.operands[op_s + 1] if op_n >= 2 else (
                        body.ir.operands[
                            op_s
                        ] if is_one_op_named else ValueId.INVALID
                    )
                    op_span = _resolve_span(
                        body, op_ref.span_start, op_ref.span_end, line_index
                    )
                    if rhs_vid.is_valid():
                        var rhs_indet = rhs_vid.raw in value_is_indet
                        var rhs_path = value_to_path.find(rhs_vid.raw).or_else(
                            String("")
                        )
                        var rhs_orig = value_to_origin.find(
                            rhs_vid.raw
                        ).or_else(OriginRef.INVALID)
                        var d_rhs = tracker.check_value_use(
                            rhs_vid, op_span, rhs_indet
                        )
                        if d_rhs:
                            _append_unique_diag(
                                diags,
                                seen_keys,
                                next_diag_id,
                                d_rhs.value().copy(),
                            )
                        if is_final_pass and fn_contract.has_contract:
                            if rhs_path.byte_length() > 0:
                                var dcr = check_access_contract(
                                    fn_contract,
                                    rhs_path,
                                    AccessKind.READ,
                                    op_span,
                                    rhs_indet,
                                )
                                if dcr:
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        dcr.value().copy(),
                                    )
                            if rhs_orig.is_valid():
                                var dcro = check_access_contract_origin(
                                    fn_contract,
                                    table.table,
                                    rhs_orig,
                                    rhs_path,
                                    AccessKind.READ,
                                    op_span,
                                    rhs_indet,
                                )
                                if dcro:
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        dcro.value().copy(),
                                    )
                    if (
                        not is_one_op_named
                        and op_n >= 1
                        and body.ir.operands[op_s].is_valid()
                    ):
                        var dst = body.ir.operands[op_s]
                        var dst_indet = dst.raw in value_is_indet
                        var dst_path = value_to_path.find(dst.raw).or_else(
                            op_name
                        )
                        var dst_orig = value_to_origin.find(dst.raw).or_else(
                            op_ref.origin
                        )
                        if not dst_indet and dst_path.byte_length() > 0:
                            dst_indet = dst_path in indet_names
                        if is_final_pass and fn_contract.has_contract:
                            if dst_path.byte_length() > 0:
                                var dcw = check_access_contract(
                                    fn_contract,
                                    dst_path,
                                    AccessKind.MUT,
                                    op_span,
                                    dst_indet,
                                )
                                if dcw:
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        dcw.value().copy(),
                                    )
                            if dst_orig.is_valid():
                                var dcwo = check_access_contract_origin(
                                    fn_contract,
                                    table.table,
                                    dst_orig,
                                    dst_path,
                                    AccessKind.MUT,
                                    op_span,
                                    dst_indet,
                                )
                                if dcwo:
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        dcwo.value().copy(),
                                    )
                        if dst_path.byte_length() > 0:
                            tracker.invalidate_on_mutation(
                                dst_path,
                                op_id,
                                op_span,
                                String("reassigned"),
                                dst_indet,
                            )
                        if dst_orig.is_valid():
                            tracker.invalidate_on_origin_mutation(
                                table.table,
                                dst_orig,
                                op_id,
                                op_span,
                                String("reassigned"),
                                dst_indet,
                            )
                        # If reassigning an interior-ref binding itself, restore validity.
                        if (
                            dst_path.byte_length() > 0
                            and dst_path in tracker.name_to_binding
                        ):
                            tracker.redefine_ref(dst_path, dst_indet)
                    elif op_name.byte_length() > 0:
                        var ra_target = body.get_ref_alias(op_id)
                        var eff_dst_n = (
                            ra_target if ra_target.byte_length()
                            > 0 else op_name
                        )
                        var dst_indet_n = (op_name in indet_names) or (
                            eff_dst_n in indet_names
                        )
                        if is_final_pass and fn_contract.has_contract:
                            var dcwn = check_access_contract(
                                fn_contract,
                                eff_dst_n,
                                AccessKind.MUT,
                                op_span,
                                dst_indet_n,
                            )
                            if dcwn:
                                _append_unique_diag(
                                    diags,
                                    seen_keys,
                                    next_diag_id,
                                    dcwn.value().copy(),
                                )
                            if op_ref.origin.is_valid():
                                var dcwno = check_access_contract_origin(
                                    fn_contract,
                                    table.table,
                                    op_ref.origin,
                                    eff_dst_n,
                                    AccessKind.MUT,
                                    op_span,
                                    dst_indet_n,
                                )
                                if dcwno:
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        dcwno.value().copy(),
                                    )
                        tracker.invalidate_on_mutation(
                            eff_dst_n,
                            op_id,
                            op_span,
                            String("reassigned"),
                            dst_indet_n,
                        )
                        if op_ref.origin.is_valid():
                            tracker.invalidate_on_origin_mutation(
                                table.table,
                                op_ref.origin,
                                op_id,
                                op_span,
                                String("reassigned"),
                                dst_indet_n,
                            )
                        if op_name in tracker.name_to_binding:
                            tracker.redefine_ref(op_name, dst_indet_n)

                elif op_ref.kind == CoreOpKind.LIT_SETATTR:
                    if op_n >= 1:
                        op_span = _resolve_span(
                            body, op_ref.span_start, op_ref.span_end, line_index
                        )
                    if op_n >= 2 and body.ir.operands[op_s + 1].is_valid():
                        var rhs = body.ir.operands[op_s + 1]
                        var rhs_indet = rhs.raw in value_is_indet
                        var d_rhs = tracker.check_value_use(
                            rhs, op_span, rhs_indet
                        )
                        if d_rhs:
                            _append_unique_diag(
                                diags,
                                seen_keys,
                                next_diag_id,
                                d_rhs.value().copy(),
                            )
                    if op_n >= 1 and body.ir.operands[op_s].is_valid():
                        var base = body.ir.operands[op_s]
                        var base_indet = base.raw in value_is_indet
                        var base_path = value_to_path.find(base.raw).or_else(
                            String("")
                        )
                        var field_path = (
                            String(
                                t"{base_path}.{op_name}"
                            ) if base_path.byte_length()
                            > 0
                            and op_name.byte_length() > 0 else op_name
                        )
                        if is_final_pass and fn_contract.has_contract:
                            if field_path.byte_length() > 0:
                                var dcs = check_access_contract(
                                    fn_contract,
                                    field_path,
                                    AccessKind.MUT,
                                    op_span,
                                    base_indet,
                                )
                                if dcs:
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        dcs.value().copy(),
                                    )
                            var base_orig = value_to_origin.find(
                                base.raw
                            ).or_else(op_ref.origin)
                            if base_orig.is_valid():
                                var dcso = check_access_contract_origin(
                                    fn_contract,
                                    table.table,
                                    base_orig,
                                    field_path,
                                    AccessKind.MUT,
                                    op_span,
                                    base_indet,
                                )
                                if dcso:
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        dcso.value().copy(),
                                    )
                        if field_path.byte_length() > 0:
                            tracker.invalidate_on_mutation(
                                field_path,
                                op_id,
                                op_span,
                                String("field mutated"),
                                base_indet,
                            )

                elif op_ref.kind == CoreOpKind.LIT_CALL:
                    var callee_name = _find_callee_name(body, op_ref)
                    var callee_contract = AccessContract()
                    if callee_name.byte_length() > 0:
                        if case .some(ref cc) = call_contracts.find(
                            callee_name
                        ):
                            callee_contract = cc.copy()

                    var call_meta_opt = body.get_call_origin_meta(op_id)
                    var nested_code = UInt8(0)
                    if callee_name.byte_length() > 0:
                        if case .some(
                            nc
                        ) = body.callee_nested_origin_access.find(callee_name):
                            nested_code = nc
                    if case .some(ref cm) = call_meta_opt:
                        if cm.nested_origin_access > nested_code:
                            nested_code = cm.nested_origin_access
                    var eff_nested_rn = (
                        callee_contract.nested_read_none
                        or nested_code == UInt8(2)
                    )
                    var eff_nested_ro = (
                        callee_contract.nested_read_only
                        or eff_nested_rn
                        or nested_code == UInt8(1)
                    )
                    var excl_callee_name = callee_name
                    if case .some(ref cm) = call_meta_opt:
                        if cm.is_closure_call:
                            excl_callee_name = String("__call__")

                    excl.reset_for_call(
                        excl_callee_name,
                        eff_nested_ro,
                        eff_nested_rn,
                    )

                    op_span = _resolve_span(
                        body, op_ref.span_start, op_ref.span_end, line_index
                    )
                    var call_diag_span = _call_diag_span(
                        body, op_ref, callee_name, op_span, line_index
                    ) if is_final_pass else TextSpan.unknown()

                    # Determine whether any `__accesses(...)` entry refines a storage arg path.
                    var has_storage_contract = False
                    var arg_names_cache = List[String](capacity=op_n)
                    for ai_n in range(op_n):
                        var av_n = body.ir.operands[op_s + ai_n]
                        var ao_n = value_to_origin.find(av_n.raw).or_else(
                            _value_origin(body, av_n)
                        ) if av_n.is_valid() else OriginRef.INVALID
                        var info_n = _lookup_call_arg_info(
                            body, table, op_ref, ai_n, av_n, ao_n
                        ) if av_n.is_valid() else (
                            AccessKind.READ,
                            String(""),
                            False,
                        )
                        arg_names_cache.append(info_n[1])
                        if (
                            callee_contract.has_contract
                            and not callee_contract.is_indeterminate
                        ):
                            for cei in range(len(callee_contract.entries)):
                                var er = callee_contract.entries[cei].root()
                                if (
                                    info_n[1].byte_length() > 0
                                    and er == info_n[1]
                                ):
                                    has_storage_contract = True
                                    break
                                if (
                                    info_n[1].byte_length() == 0
                                    and av_n.is_valid()
                                ):
                                    var ap_n = value_to_path.find(
                                        av_n.raw
                                    ).or_else(String(""))
                                    if ap_n.byte_length() > 0 and er == ap_n:
                                        has_storage_contract = True
                                        break

                    # 3a. Pre-call checks: interior use, fn contract, arg storage exclusivity.
                    for ai in range(op_n):
                        var av = body.ir.operands[op_s + ai]
                        if not av.is_valid():
                            continue
                        var apath = value_to_path.find(av.raw).or_else(
                            String("")
                        )
                        var aorig = value_to_origin.find(av.raw).or_else(
                            _value_origin(body, av)
                        )
                        var a_indet = av.raw in value_is_indet
                        if not a_indet and apath.byte_length() > 0:
                            a_indet = apath in indet_names
                        if not a_indet and aorig.is_valid():
                            a_indet = _origin_is_indeterminate(
                                table.table, aorig
                            )

                        var arg_info = _lookup_call_arg_info(
                            body, table, op_ref, ai, av, aorig
                        )
                        var akind = arg_info[0]
                        var aname = arg_info[1]
                        var is_imm_reg = arg_info[2]
                        var excl_indet = a_indet
                        if (
                            excl_indet
                            and aorig.is_valid()
                            and apath.byte_length() > 0
                        ):
                            var ap_root = apath
                            var ap_bs = apath.as_bytes()
                            for api in range(len(ap_bs)):
                                if ap_bs[api] == UInt8(ord(".")) or ap_bs[
                                    api
                                ] == UInt8(ord("[")):
                                    ap_root = String(
                                        StringSpan(
                                            unsafe_from_utf8=ap_bs[0:api]
                                        )
                                    )
                                    break
                            if (
                                apath in body.known_origin_params
                                or ap_root in body.known_origin_params
                            ):
                                excl_indet = False
                        var is_star_arg = False
                        if case .some(ref cm) = call_meta_opt:
                            is_star_arg = cm.has_star_arg(UInt32(ai))
                            if (
                                not op_ref.callee_decl.is_valid()
                                and not is_imm_reg
                                and cm.has_imm_reg_arg(UInt32(ai))
                            ):
                                is_imm_reg = True
                            if is_imm_reg:
                                for ei_m in range(len(cm.embedded)):
                                    if not cm.embedded[
                                        ei_m
                                    ].is_capture and cm.embedded[
                                        ei_m
                                    ].arg_idx == UInt32(
                                        ai
                                    ):
                                        is_imm_reg = False
                                        break

                        var d_int = tracker.check_value_use(
                            av, op_span, a_indet
                        )
                        if d_int:
                            _append_unique_diag(
                                diags,
                                seen_keys,
                                next_diag_id,
                                d_int.value().copy(),
                            )

                        if is_final_pass and fn_contract.has_contract:
                            if apath.byte_length() > 0:
                                var dcf = check_access_contract(
                                    fn_contract,
                                    apath,
                                    akind,
                                    op_span,
                                    a_indet,
                                )
                                if dcf:
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        dcf.value().copy(),
                                    )
                            if aorig.is_valid():
                                var dcfo = check_access_contract_origin(
                                    fn_contract,
                                    table.table,
                                    aorig,
                                    apath,
                                    akind,
                                    op_span,
                                    a_indet,
                                )
                                if dcfo:
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        dcfo.value().copy(),
                                    )

                        if is_final_pass and not excl_indet and not is_imm_reg:
                            if has_storage_contract and apath.byte_length() > 0:
                                _ = excl.check_contract_filtered_arg(
                                    callee_contract,
                                    UInt32(ai),
                                    apath,
                                    akind,
                                    call_diag_span,
                                    aname,
                                    aorig,
                                    False,
                                    is_star_unpack=is_star_arg,
                                )
                            elif aorig.is_valid():
                                var orig_res = excl.check_origin_access_result(
                                    table.table,
                                    Optional(UInt32(ai)),
                                    aorig,
                                    akind.is_mutating(),
                                    call_diag_span,
                                    aname,
                                    apath,
                                    False,
                                    0,
                                    is_arg_storage=True,
                                    is_by_ref_result=False,
                                    is_star_unpack=is_star_arg,
                                )
                                if orig_res.is_indeterminate():
                                    continue
                            elif apath.byte_length() > 0:
                                _ = excl.check_contract_filtered_arg(
                                    callee_contract,
                                    UInt32(ai),
                                    apath,
                                    akind,
                                    call_diag_span,
                                    aname,
                                    aorig,
                                    False,
                                    is_star_unpack=is_star_arg,
                                )

                    # 3a-ii. Embedded origins, closure captures, and ByRefResult slot.
                    # Runs outside the `ops` loop so 0-arg closures (`inner()`) are checked.
                    if is_final_pass:
                        if case .some(ref cm) = call_meta_opt:
                            for ei_c in range(len(cm.embedded)):
                                ref eo = cm.embedded[ei_c]
                                if not eo.origin.is_valid():
                                    continue
                                var eo_arg_idx: Optional[UInt32]
                                var eo_arg_name = String("")
                                var eo_mut = eo.is_mut
                                if eo.is_capture:
                                    # Distinct synthetic unit per captured binding so
                                    # `values` (imm) vs `pointer`'s embedded `values[]` (mut) conflict.
                                    eo_arg_idx = Optional(
                                        UInt32(0xFFFF_0000) + eo.arg_idx
                                    )
                                else:
                                    eo_arg_idx = Optional(eo.arg_idx)
                                    if Int(eo.arg_idx) < len(arg_names_cache):
                                        eo_arg_name = arg_names_cache[
                                            Int(eo.arg_idx)
                                        ]
                                    var ovr = (
                                        excl.contract_override_for_embedded(
                                            callee_contract,
                                            eo.formal_origin_param,
                                            eo.place_label,
                                        )
                                    )
                                    if case .some(ovk) = ovr:
                                        if ovk == AccessKind.NONE:
                                            continue
                                        if ovk == AccessKind.READ:
                                            eo_mut = False
                                        elif ovk.is_mutating():
                                            eo_mut = True
                                # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:3050-3066
                                if fn_contract.has_contract:
                                    var eo_req = (
                                        AccessKind.MUT if eo_mut else AccessKind.READ
                                    )
                                    var eo_lbl = (
                                        eo.place_label if eo.place_label.byte_length()
                                        > 0 else eo.formal_origin_param
                                    )
                                    var dceo = check_access_contract_origin(
                                        fn_contract,
                                        table.table,
                                        eo.origin,
                                        eo_lbl,
                                        eo_req,
                                        op_span,
                                        False,
                                    )
                                    if dceo:
                                        _append_unique_diag(
                                            diags,
                                            seen_keys,
                                            next_diag_id,
                                            dceo.value().copy(),
                                        )
                                _ = excl.check_origin_access_result(
                                    table.table,
                                    eo_arg_idx,
                                    eo.origin,
                                    eo_mut,
                                    call_diag_span,
                                    eo_arg_name,
                                    eo.place_label,
                                    False,
                                    0,
                                    is_arg_storage=False,
                                    is_by_ref_result=False,
                                    is_star_unpack=eo.is_star_unpack,
                                    embedded_type_name=eo.type_name,
                                )
                            if (
                                cm.by_ref_result_origin.is_valid()
                                or cm.by_ref_result_path.byte_length() > 0
                            ):
                                var res_unit = Optional(UInt32(op_n + 1))
                                if cm.by_ref_result_origin.is_valid():
                                    _ = excl.check_origin_access_result(
                                        table.table,
                                        res_unit,
                                        cm.by_ref_result_origin,
                                        True,
                                        call_diag_span,
                                        String("result"),
                                        cm.by_ref_result_path,
                                        False,
                                        0,
                                        is_arg_storage=True,
                                        is_by_ref_result=True,
                                    )
                                else:
                                    _ = excl.check_place_access(
                                        res_unit,
                                        cm.by_ref_result_path,
                                        True,
                                        call_diag_span,
                                        String("result"),
                                        OriginRef.INVALID,
                                        False,
                                        is_arg_storage=True,
                                        is_by_ref_result=True,
                                    )
                        var ex_diags = excl.drain_diagnostics(next_diag_id)
                        for ei in range(len(ex_diags)):
                            _append_unique_diag(
                                diags,
                                seen_keys,
                                next_diag_id,
                                ex_diags[ei].copy(),
                            )

                    # 3b. Post-call interior invalidation for mutating arguments.
                    for ai in range(op_n):
                        var av = body.ir.operands[op_s + ai]
                        if not av.is_valid():
                            continue
                        var apath = value_to_path.find(av.raw).or_else(
                            String("")
                        )
                        var aorig = value_to_origin.find(av.raw).or_else(
                            _value_origin(body, av)
                        )
                        var a_indet = av.raw in value_is_indet
                        if not a_indet and apath.byte_length() > 0:
                            a_indet = apath in indet_names
                        var arg_info = _lookup_call_arg_info(
                            body, table, op_ref, ai, av, aorig
                        )
                        var is_mut = arg_info[0].is_mutating()
                        if apath.byte_length() > 0:
                            tracker.invalidate_for_call_arg(
                                callee_contract,
                                apath,
                                is_mut,
                                op_id,
                                op_span,
                                arg_info[1],
                                a_indet,
                            )
                        if (
                            is_mut
                            and aorig.is_valid()
                            and not has_storage_contract
                        ):
                            tracker.invalidate_on_origin_mutation(
                                table.table,
                                aorig,
                                op_id,
                                op_span,
                                String("mutated by call"),
                                a_indet,
                            )
                    if case .some(ref cm) = call_meta_opt:
                        if cm.mutated_self_path.byte_length() > 0:
                            tracker.invalidate_on_mutation(
                                cm.mutated_self_path,
                                op_id,
                                op_span,
                                String("mutated by method call"),
                                cm.mutated_self_path in indet_names,
                            )
                        if cm.mutated_self_origin.is_valid():
                            tracker.invalidate_on_origin_mutation(
                                table.table,
                                cm.mutated_self_origin,
                                op_id,
                                op_span,
                                String("mutated by method call"),
                                cm.mutated_self_path in indet_names,
                            )

                    # If the call returned a new interior ref, define it valid.
                    if res_vid.is_valid():
                        tracker.redefine_ref(
                            String(t"__call_res_{res_vid.raw}"),
                            res_vid.raw in value_is_indet,
                        )

                elif op_ref.kind == CoreOpKind.LIT_DROP:
                    if op_n > 0 and body.ir.operands[op_s].is_valid():
                        op_span = _resolve_span(
                            body, op_ref.span_start, op_ref.span_end, line_index
                        )
                        var dv = body.ir.operands[op_s]
                        var d_indet = dv.raw in value_is_indet
                        var dpath = value_to_path.find(dv.raw).or_else(op_name)
                        var dorig = value_to_origin.find(dv.raw).or_else(
                            op_ref.origin
                        )
                        if (
                            is_final_pass
                            and fn_contract.has_contract
                            and dpath.byte_length() > 0
                        ):
                            var dcd = check_access_contract(
                                fn_contract,
                                dpath,
                                AccessKind.DEINIT,
                                op_span,
                                d_indet,
                            )
                            if dcd:
                                _append_unique_diag(
                                    diags,
                                    seen_keys,
                                    next_diag_id,
                                    dcd.value().copy(),
                                )
                        if dpath.byte_length() > 0:
                            tracker.invalidate_on_mutation(
                                dpath,
                                op_id,
                                op_span,
                                String("value destroyed"),
                                d_indet,
                            )
                        if dorig.is_valid():
                            tracker.invalidate_on_origin_mutation(
                                table.table,
                                dorig,
                                op_id,
                                op_span,
                                String("value destroyed"),
                                d_indet,
                            )

                elif op_ref.kind == CoreOpKind.LIT_RETURN:
                    if op_n > 0 and body.ir.operands[op_s].is_valid():
                        op_span = _resolve_span(
                            body, op_ref.span_start, op_ref.span_end, line_index
                        )
                        var rv = body.ir.operands[op_s]
                        var r_indet = rv.raw in value_is_indet
                        var rpath = value_to_path.find(rv.raw).or_else(
                            String("")
                        )
                        var rroot = _root_of_path(rpath)
                        var rorig = value_to_origin.find(rv.raw).or_else(
                            op_ref.origin
                        )
                        if not rorig.is_valid():
                            rorig = _value_origin(body, rv)
                        if not r_indet and rroot.byte_length() > 0:
                            r_indet = rroot in indet_names
                        if not r_indet and rorig.is_valid():
                            r_indet = _origin_is_indeterminate(
                                table.table, rorig
                            )

                        var d_int = tracker.check_value_use(
                            rv, op_span, r_indet
                        )
                        if d_int:
                            _append_unique_diag(
                                diags,
                                seen_keys,
                                next_diag_id,
                                d_int.value().copy(),
                            )

                        if is_final_pass and not r_indet:
                            var returns_ref = (
                                fn_returns_ref
                                or _is_ref_or_pointer_type(body, op_ref.type_id)
                                or _is_ref_or_pointer_type(
                                    body, _value_type(body, rv)
                                )
                                or (
                                    rv.raw in value_is_ref
                                    and not _is_value_type(body, op_ref.type_id)
                                )
                                or (
                                    op_ref.origin.is_valid()
                                    and not _is_value_type(body, op_ref.type_id)
                                )
                            )
                            if returns_ref:
                                var esc_check = _origin_contains_local(
                                    table.table,
                                    rorig,
                                    local_origins,
                                    param_origins,
                                )
                                var esc_is_indet = esc_check.is_indeterminate()
                                var esc_has_local = False
                                if esc_check.is_known():
                                    if case .some(
                                        ref inner_opt
                                    ) = esc_check.value:
                                        esc_has_local = Bool(inner_opt)
                                var is_local_escape = (
                                    esc_has_local
                                    or (
                                        rv.raw in value_is_local
                                        and not (rroot in param_names)
                                    )
                                    or (
                                        rroot.byte_length() > 0
                                        and rroot in local_names
                                        and not (rroot in param_names)
                                    )
                                )
                                if is_local_escape:
                                    var esc_name = (
                                        rpath if rpath.byte_length()
                                        > 0 else String("<local>")
                                    )
                                    var notes = List[DiagNote]()
                                    if case .some(
                                        lspan
                                    ) = local_decl_spans.find(rroot):
                                        notes.append(
                                            DiagNote(
                                                String(
                                                    t"local variable '{rroot}'"
                                                    t" declared here"
                                                ),
                                                lspan,
                                            )
                                        )
                                    # upstream: Mojo/lib/MojoParser/IREmitter.cpp:2562-2563
                                    var msg = String(
                                        t"escaping reference to local variable"
                                        t" '{esc_name}'; origin must outlive"
                                        t" the returning function"
                                    )
                                    var esc_diag = Diagnostic(
                                        DiagId(next_diag_id),
                                        Severity.ERROR,
                                        String("E_ESCAPING_LOCAL_REF"),
                                        msg,
                                        op_span,
                                        notes,
                                        depends_on_indeterminate=False,
                                    )
                                    _append_unique_diag(
                                        diags,
                                        seen_keys,
                                        next_diag_id,
                                        esc_diag^,
                                    )
                                elif (
                                    not esc_is_indet
                                    and strict_origins
                                    and rorig.is_valid()
                                ):
                                    if case .some(rr) = table.get(rorig):
                                        if rr.kind == OriginKind.ANY:
                                            var w_diag = Diagnostic(
                                                DiagId(next_diag_id),
                                                Severity.ERROR,
                                                String("E_ESCAPING_LOCAL_REF"),
                                                String(
                                                    "escaping reference with"
                                                    " unverified 'any_origin'"
                                                    " rejected under strict"
                                                    " origins"
                                                ),
                                                op_span,
                                                depends_on_indeterminate=False,
                                            )
                                            _append_unique_diag(
                                                diags,
                                                seen_keys,
                                                next_diag_id,
                                                w_diag^,
                                            )

                elif (
                    op_ref.kind == CoreOpKind.POP_ADD
                    or op_ref.kind == CoreOpKind.POP_SUB
                    or op_ref.kind == CoreOpKind.POP_MUL
                    or op_ref.kind == CoreOpKind.POP_DIV
                    or op_ref.kind == CoreOpKind.POP_REM
                    or op_ref.kind == CoreOpKind.POP_CMP
                    or op_ref.kind == CoreOpKind.POP_LOAD
                    or op_ref.kind == CoreOpKind.POP_STORE
                ):
                    for ai in range(op_n):
                        var av = body.ir.operands[op_s + ai]
                        if not av.is_valid():
                            continue
                        if not op_span_ready:
                            op_span = _resolve_span(
                                body,
                                op_ref.span_start,
                                op_ref.span_end,
                                line_index,
                            )
                            op_span_ready = True
                        var a_indet = av.raw in value_is_indet
                        var d_int = tracker.check_value_use(
                            av, op_span, a_indet
                        )
                        if d_int:
                            _append_unique_diag(
                                diags,
                                seen_keys,
                                next_diag_id,
                                d_int.value().copy(),
                            )

            var out_snap = tracker.snapshot_states()
            var out_changed = not has_out[bi]
            if not out_changed:
                for si in range(len(out_snap)):
                    if not out_snap[si].equals_state(block_out[bi][si]):
                        out_changed = True
                        break
            if out_changed or in_changed:
                block_out[bi] = out_snap^
                has_out[bi] = True
                if iters > 1 and len(tracker.bindings) > 0:
                    changed = True
            # Trigger a second iteration when interior bindings exist so loops/joins converge.
            if iters == 1 and len(tracker.bindings) > 0 and cfg.has_back_edge:
                changed = True

    for ci in range(len(body.closure_interior_conflicts)):
        ref conf = body.closure_interior_conflicts[ci]
        if conf.depends_on_indeterminate:
            continue
        var c_rel_s = body.rel_offset(conf.abs_start)
        var c_rel_e = body.rel_offset(conf.abs_end)
        var c_span = _resolve_span(body, c_rel_s, c_rel_e, line_index)
        var c_diag = Diagnostic(
            DiagId(next_diag_id),
            Severity.ERROR,
            String("E_CLOSURE_INTERIOR_CONFLICT"),
            conf.message,
            c_span,
            List[DiagNote](),
            depends_on_indeterminate=False,
        )
        _append_unique_diag(diags, seen_keys, next_diag_id, c_diag^)

    return diags^
