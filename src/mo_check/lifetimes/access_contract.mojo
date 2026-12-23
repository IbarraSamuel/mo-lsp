"""Phase 5 Layer 2.75: Single-source-of-truth access-contract engine
(`origin-access-refinement.md`, `exclusivity-trait-abstraction.md`).

Computes effective call-site accesses (`compute_effective_accesses`) from
alpha-invariant `FnMetadata.access_sets` + `FnMetadata.nested_origin_access`,
keeping argument storage (`arg_storage(i)`) completely independent of embedded
origin parameters (`origin_param(o)`), and applying sparse per-root replacement.

Shared by all 4 enforcement/tracking points:
1. Call-site exclusivity (`exclusivity.mojo`)
2. Per-path interior invalidation & closure promotion (`interior.mojo`)
3. Callee body contract enforcement (`access_check.mojo`)
4. Function subtyping (`sema/solver_ctx.mojo::are_fn_access_contracts_compatible`)
"""

from std.collections import (
    Dict,
    List,
    Optional,
    Set,
)
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    OriginId,
    ParamExprId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
)
from mo_check.ir.types import (
    AccessPerm,
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    LoweredArgConvention,
    OriginAccessRoot,
    OriginAccessSetEntry,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.infer_core import (
    Phase3Summary,
    ResolvedCallInfo,
)
from .cfg import SemanticCFG
from .origin_utils import (
    canonical_origin_key,
    collect_embedded_origins,
    lower_arg_convention,
)
from .place_resolver import (
    ResolvedCalleeMeta,
    build_call_origin_subst,
    is_untracked_or_invalid_origin,
    param_ref_is_known_imm,
    param_ref_is_mut_ref,
    resolve_arg_embedded_origins,
    resolve_place,
)


comptime IncomingAccessGroupId = UInt16


@fieldwise_init
struct CallArgPlace(Copyable, Movable):
    """Normalized call-site argument place handed to `compute_effective_accesses`.
    """

    var arg_idx: UInt32
    var formal_slot: Int
    var convention: LoweredArgConvention
    var is_ref_pack: Bool
    var param_ref_is_known_immut: Bool
    var top_level_origin: Optional[OriginId]
    var embedded_origins: List[OriginId]
    var actual_type: TypeId
    var is_variadic_elem: Bool
    var expr_id: ExprId


@fieldwise_init
struct EffectiveAccess(Copyable, Movable):
    """One concrete caller-side origin access produced by `compute_effective_accesses`.
    """

    var arg_idx: Optional[UInt32]
    var origin: OriginId
    var perm: AccessPerm
    var is_nested: Bool
    var source_slot: Int


struct BuiltCallArgs(Movable):
    """Call-site argument places, formal-to-actual origin substitution map, and
    diagnostic naming metadata constructed once per call site.
    """

    var places: List[CallArgPlace]
    var origin_subst: Dict[OriginId, OriginId]
    var arg_names: Dict[UInt32, String]
    var arg_is_unpack: Dict[UInt32, Bool]

    def __init__(out self):
        self.places = List[CallArgPlace]()
        self.origin_subst = Dict[OriginId, OriginId]()
        self.arg_names = Dict[UInt32, String]()
        self.arg_is_unpack = Dict[UInt32, Bool]()


def access_perm_from_origin(origins: OriginArena, oid: OriginId) -> AccessPerm:
    """Decodes the permission encoded on an `OriginAccessSetEntry.allowed` element.
    """
    if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return AccessPerm.imm
    if origins.mutability_of(oid) == OriginMutability.imm():
        return AccessPerm.imm
    return AccessPerm.mut


def substitute_access_origin(
    mut origins: OriginArena,
    oid: OriginId,
    arg_tops_by_slot: Dict[Int, OriginId],
    origin_subst: Dict[OriginId, OriginId],
    depth: Int = 0,
) -> OriginId:
    """Substitutes callee-relative `implicit_origin_ref(0, slot)` and formal
    origin parameters inside an `OriginAccessSetEntry` origin into caller origins,
    preserving outer `origin_mut_cast` permission markers.
    """
    if depth > 24 or not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return OriginId.INVALID
    var node = origins.get(oid)
    match node:
        case .origin_mut_cast(m, inner):
            var ni = substitute_access_origin(
                origins, inner, arg_tops_by_slot, origin_subst, depth + 1
            )
            if not ni.is_valid():
                return OriginId.INVALID
            return origins.intern_mut_cast(ni, m)
        case .implicit_origin_ref(dep, slot, m):
            if dep == 0:
                if case .some(top_o) = arg_tops_by_slot.find(Int(slot)):
                    if top_o.is_valid():
                        return origins.intern_mut_cast(top_o, m)
            var ck = canonical_origin_key(origins, oid)
            if ck.is_valid():
                if case .some(sub_o) = origin_subst.find(ck):
                    return origins.intern_mut_cast(sub_o, m)
            return OriginId.INVALID
        case (
            .param_decl_ref(_, m)
            | .param_index_ref(_, _, m)
            | .witness_origin(_, _, _, m)
        ):
            var ck = canonical_origin_key(origins, oid)
            if ck.is_valid():
                if case .some(sub_o) = origin_subst.find(ck):
                    return origins.intern_mut_cast(sub_o, m)
            return oid
        case .origin_field(base, fsym, fdecl, m):
            var nb = substitute_access_origin(
                origins, base, arg_tops_by_slot, origin_subst, depth + 1
            )
            if not nb.is_valid():
                return OriginId.INVALID
            var nbst = origins.strip_mut_cast(nb)
            if nbst.is_valid() and Int(nbst.raw) < Int(origins.count()):
                if case .origin_subtree(_, _) = origins.get(nbst):
                    return origins.intern_mut_cast(nb, m)
            try:
                var nf = origins.intern_field(nb, fsym, fdecl)
                return origins.intern_mut_cast(nf, m)
            except:
                return origins.intern_mut_cast(nb, m)
        case .origin_element(base, idx_pe, m):
            var nb = substitute_access_origin(
                origins, base, arg_tops_by_slot, origin_subst, depth + 1
            )
            if not nb.is_valid():
                return OriginId.INVALID
            try:
                var ne = origins.intern_element(nb, idx_pe)
                return origins.intern_mut_cast(ne, m)
            except:
                return origins.intern_mut_cast(nb, m)
        case .interior_origin(base, tsym, m):
            var nb = substitute_access_origin(
                origins, base, arg_tops_by_slot, origin_subst, depth + 1
            )
            if not nb.is_valid():
                return OriginId.INVALID
            try:
                var ni = origins.intern_interior(nb, tsym)
                return origins.intern_mut_cast(ni, m)
            except:
                return origins.intern_mut_cast(nb, m)
        case .origin_subtree(base, m):
            var nb = substitute_access_origin(
                origins, base, arg_tops_by_slot, origin_subst, depth + 1
            )
            if not nb.is_valid():
                return OriginId.INVALID
            var ns = origins.intern_subtree(nb)
            return origins.intern_mut_cast(ns, m)
        case .origin_union(span, m):
            var ops = origins.snapshot_union_ids(span)
            var out = List[OriginId](capacity=len(ops))
            for i in range(len(ops)):
                var no = substitute_access_origin(
                    origins, ops[i], arg_tops_by_slot, origin_subst, depth + 1
                )
                if no.is_valid():
                    out.append(no)
            if len(out) == 0:
                return OriginId.INVALID
            return origins.intern_union_typed(out, m)
        case _:
            return oid


def _formal_slot_mentions_origin(
    callee_meta: ResolvedCalleeMeta,
    slot: Int,
    formal_root: OriginId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
) -> Bool:
    if slot < 0:
        return False
    var fk = canonical_origin_key(origins, formal_root)
    if not fk.is_valid():
        return False
    var num_args = len(callee_meta.arg_specs)
    # Wildcard synthetic slot `num_args + slot`
    var f_st = origins.strip_mut_cast(formal_root)
    if f_st.is_valid() and Int(f_st.raw) < Int(origins.count()):
        if case .implicit_origin_ref(0, idx, _) = origins.get(f_st):
            if Int(idx) == num_args + slot:
                return True
    # Check both `callee_meta.arg_specs[slot]` and uninstantiated `callee_decl` spec
    var tids = List[TypeId]()
    if (
        slot < len(callee_meta.arg_specs)
        and callee_meta.arg_specs[slot].type_id.is_valid()
    ):
        tids.append(callee_meta.arg_specs[slot].type_id)
    if dm.arenas.decls.is_valid_id(
        callee_meta.callee_decl
    ) and dm.arenas.decls.has_signature(callee_meta.callee_decl):
        var ft = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(callee_meta.callee_decl).type_id
        )
        if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
            if case .generator_type(_, gb, _) = dm.arenas.types.get(ft).kind:
                ft = dm.arenas.types.resolve_canonical(gb)
            if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
                if case .fn_type(_, a_sp, _, _) = dm.arenas.types.get(ft).kind:
                    var sv = dm.arenas.types.fn_param_slice_view(a_sp)
                    if slot < len(sv) and sv[slot].type_id.is_valid():
                        tids.append(sv[slot].type_id)
        if case .some(aro) = dm.arg_ref_origins.find(
            (callee_meta.callee_decl, UInt32(slot))
        ):
            if canonical_origin_key(origins, aro) == fk:
                return True
    for ti in range(len(tids)):
        var embs = collect_embedded_origins(tids[ti], dm, origins)
        for ei in range(len(embs)):
            if canonical_origin_key(origins, embs[ei]) == fk:
                return True
    return False


def _default_storage_perm(arg: CallArgPlace) -> AccessPerm:
    """Default storage permission (`514f99ac31`: `ref_param` defaults to `imm`).
    """
    if (
        arg.convention == LoweredArgConvention.imm_mem
        or arg.convention == LoweredArgConvention.pack_imm_mem
        or arg.convention == LoweredArgConvention.ref_param
        or arg.convention == LoweredArgConvention.imm_reg
    ):
        return AccessPerm.imm
    if (
        arg.convention.has_address()
        and arg.convention != LoweredArgConvention.mut_mem
        and arg.convention != LoweredArgConvention.pack_mut
        and arg.convention != LoweredArgConvention.mut_ref
        and arg.param_ref_is_known_immut
    ):
        return AccessPerm.imm
    if (
        arg.is_ref_pack
        and arg.convention != LoweredArgConvention.mut_mem
        and arg.convention != LoweredArgConvention.pack_mut
    ):
        return AccessPerm.imm
    return AccessPerm.mut


def _emit_allowed_entries(
    allowed_span: SliceSpan,
    arg_idx: Optional[UInt32],
    is_nested: Bool,
    source_slot: Int,
    cap_perm: AccessPerm,
    arg_tops_by_slot: Dict[Int, OriginId],
    origin_subst: Dict[OriginId, OriginId],
    dm: DeclMaterializer,
    mut origins: OriginArena,
    mut out: List[EffectiveAccess],
):
    if allowed_span.is_empty():
        return
    var raw_oids = List[OriginId]()
    var av = dm.arenas.types.access_origin_view(allowed_span)
    for i in range(len(av)):
        raw_oids.append(av[i])
    for i in range(len(raw_oids)):
        var a_oid = raw_oids[i]
        var perm = access_perm_from_origin(origins, a_oid)
        if cap_perm.rank() < perm.rank():
            perm = cap_perm
        if perm == AccessPerm.none:
            continue
        var sub_o = substitute_access_origin(
            origins, a_oid, arg_tops_by_slot, origin_subst
        )
        if not sub_o.is_valid() or is_untracked_or_invalid_origin(
            origins, sub_o
        ):
            continue
        out.append(
            EffectiveAccess(arg_idx, sub_o, perm, is_nested, source_slot)
        )


def compute_effective_accesses(
    callee_meta: ResolvedCalleeMeta,
    arg_places: List[CallArgPlace],
    origin_subst: Dict[OriginId, OriginId],
    dm: DeclMaterializer,
    mut origins: OriginArena,
    include_imm_reg_loads: Bool = False,
) -> List[EffectiveAccess]:
    """Computes effective caller-side accesses for a call using sparse per-root
    replacement over `callee_meta.access_sets` (`origin-access-refinement.md`).

    - Argument storage (`arg_storage(slot)`) and embedded origin parameters
      (`origin_param(o)`) are computed independently (NO `top_canon` skip!).
    - `out` (`by_ref_result` / `by_ref_error`) args only emit `mut` on their
      destination storage slot and never emit embedded-origin accesses on entry.
    - Set `include_imm_reg_loads=True` for callee-body enforcement so loads of
      `imm_reg` places (e.g. `helper(self.y)`) are checked against the enclosing
      contract (while still honoring `__accesses(none arg)` overrides).
    """
    var out = List[EffectiveAccess]()

    # 1. Build slot -> top-level caller origin map for `arg_storage(slot)` substitution
    var arg_tops_by_slot = Dict[Int, OriginId]()
    for i in range(len(arg_places)):
        ref ap = arg_places[i]
        if ap.formal_slot >= 0 and not ap.is_variadic_elem:
            if case .some(top) = ap.top_level_origin:
                if top.is_valid() and not is_untracked_or_invalid_origin(
                    origins, top
                ):
                    arg_tops_by_slot[ap.formal_slot] = top

    # 2. Index sparse overrides from `callee_meta.access_sets`
    var storage_overrides = Dict[Int, SliceSpan]()
    var origin_override_entries = List[Tuple[OriginId, OriginId, SliceSpan]]()
    var origin_override_indices = Dict[OriginId, List[Int]]()

    var effective_nested_cap = AccessPerm.mut
    if callee_meta.nested_origin_access == FnMetadata.NESTED_READ_NONE:
        effective_nested_cap = AccessPerm.none
    elif callee_meta.nested_origin_access == FnMetadata.NESTED_READ_ONLY:
        effective_nested_cap = AccessPerm.imm

    if not callee_meta.access_sets.is_empty():
        var entries = List[OriginAccessSetEntry]()
        var ev = dm.arenas.types.access_set_view(callee_meta.access_sets)
        for ei in range(len(ev)):
            entries.append(ev[ei])
        for ei in range(len(entries)):
            var ent = entries[ei]
            match ent.root:
                case .arg_storage(slot):
                    storage_overrides[Int(slot)] = ent.allowed
                case .origin_param(ro):
                    var sub_ro = substitute_access_origin(
                        origins, ro, arg_tops_by_slot, origin_subst
                    )
                    var sub_key = canonical_origin_key(
                        origins, sub_ro
                    ) if sub_ro.is_valid() else OriginId.INVALID
                    var raw_key = canonical_origin_key(origins, ro)
                    var eidx = len(origin_override_entries)
                    origin_override_entries.append((ro, sub_ro, ent.allowed))
                    if sub_key.is_valid():
                        ref lst = origin_override_indices.setdefault(
                            sub_key, List[Int]()
                        )
                        lst.append(eidx)
                    if raw_key.is_valid() and raw_key != sub_key:
                        ref lst2 = origin_override_indices.setdefault(
                            raw_key, List[Int]()
                        )
                        lst2.append(eidx)
                case .nested_all():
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
                    if na_perm.rank() < effective_nested_cap.rank():
                        effective_nested_cap = na_perm

    # 3. Compute per-argument storage + embedded accesses independently
    for i in range(len(arg_places)):
        ref ap = arg_places[i]

        # `out` / error result slots only write destination storage, never read embedded origins
        if (
            ap.convention == LoweredArgConvention.by_ref_result
            or ap.convention == LoweredArgConvention.by_ref_error
        ):
            if case .some(top) = ap.top_level_origin:
                if top.is_valid() and not is_untracked_or_invalid_origin(
                    origins, top
                ):
                    out.append(
                        EffectiveAccess(
                            Optional[UInt32](ap.arg_idx),
                            top,
                            AccessPerm.mut,
                            False,
                            ap.formal_slot,
                        )
                    )
            continue

        # 3a. Storage access (`arg_storage(formal_slot)`)
        var has_storage_override = False
        if ap.formal_slot >= 0 and not ap.is_variadic_elem:
            if case .some(ov_allowed) = storage_overrides.find(ap.formal_slot):
                has_storage_override = True
                _emit_allowed_entries(
                    ov_allowed,
                    Optional[UInt32](ap.arg_idx),
                    False,
                    ap.formal_slot,
                    AccessPerm.mut,
                    arg_tops_by_slot,
                    origin_subst,
                    dm,
                    origins,
                    out,
                )

        if not has_storage_override:
            var has_top_check = (
                ap.convention.has_address()
                or ap.is_ref_pack
                or (
                    include_imm_reg_loads
                    and ap.convention == LoweredArgConvention.imm_reg
                )
            )
            if has_top_check:
                if case .some(top) = ap.top_level_origin:
                    if top.is_valid() and not is_untracked_or_invalid_origin(
                        origins, top
                    ):
                        # For `ref[o]` parameters (`mut_ref`/`ref_param`), `origin_of(x)` IS `o`:
                        # honor an `origin_param(o)` override if present!
                        var matched_ref_ov = False
                        if (
                            ap.convention == LoweredArgConvention.mut_ref
                            or ap.convention == LoweredArgConvention.ref_param
                        ):
                            var top_key = canonical_origin_key(origins, top)
                            if case .some(cands) = origin_override_indices.find(
                                top_key
                            ):
                                var chosen = -1
                                if len(cands) == 1:
                                    chosen = cands[0]
                                else:
                                    for ci in range(len(cands)):
                                        var cand_i = cands[ci]
                                        if _formal_slot_mentions_origin(
                                            callee_meta,
                                            ap.formal_slot,
                                            origin_override_entries[cand_i][0],
                                            dm,
                                            origins,
                                        ):
                                            chosen = cand_i
                                            break
                                    if chosen < 0 and len(cands) > 0:
                                        chosen = cands[0]
                                if chosen >= 0:
                                    matched_ref_ov = True
                                    _emit_allowed_entries(
                                        origin_override_entries[chosen][2],
                                        Optional[UInt32](ap.arg_idx),
                                        False,
                                        ap.formal_slot,
                                        AccessPerm.mut,
                                        arg_tops_by_slot,
                                        origin_subst,
                                        dm,
                                        origins,
                                        out,
                                    )
                        if not matched_ref_ov:
                            out.append(
                                EffectiveAccess(
                                    Optional[UInt32](ap.arg_idx),
                                    top,
                                    _default_storage_perm(ap),
                                    False,
                                    ap.formal_slot,
                                )
                            )

        # 3b. Embedded origin accesses (`origin_param(o)`) — NEVER skipped via `top_canon`!
        if (
            effective_nested_cap == AccessPerm.none
            and len(origin_override_entries) == 0
        ):
            continue
        for ei in range(len(ap.embedded_origins)):
            var emb = ap.embedded_origins[ei]
            if is_untracked_or_invalid_origin(origins, emb):
                continue
            var emb_key = canonical_origin_key(origins, emb)
            if emb_key.is_valid():
                if case .some(cands) = origin_override_indices.find(emb_key):
                    var chosen = -1
                    if len(cands) == 1:
                        chosen = cands[0]
                    else:
                        for ci in range(len(cands)):
                            var cand_i = cands[ci]
                            if _formal_slot_mentions_origin(
                                callee_meta,
                                ap.formal_slot,
                                origin_override_entries[cand_i][0],
                                dm,
                                origins,
                            ):
                                chosen = cand_i
                                break
                        if chosen < 0 and len(cands) > 0:
                            chosen = cands[0]
                    if chosen >= 0:
                        _emit_allowed_entries(
                            origin_override_entries[chosen][2],
                            Optional[UInt32](ap.arg_idx),
                            True,
                            ap.formal_slot,
                            effective_nested_cap,
                            arg_tops_by_slot,
                            origin_subst,
                            dm,
                            origins,
                            out,
                        )
                        continue
            if effective_nested_cap == AccessPerm.none:
                continue
            var emb_perm = AccessPerm.mut
            if origins.mutability_of(emb) == OriginMutability.imm() or (
                ap.is_ref_pack
                and ap.convention != LoweredArgConvention.mut_mem
                and ap.convention != LoweredArgConvention.pack_mut
            ):
                emb_perm = AccessPerm.imm
            if effective_nested_cap.rank() < emb_perm.rank():
                emb_perm = effective_nested_cap
            if emb_perm != AccessPerm.none:
                out.append(
                    EffectiveAccess(
                        Optional[UInt32](ap.arg_idx),
                        emb,
                        emb_perm,
                        True,
                        ap.formal_slot,
                    )
                )

    return out^


def build_call_arg_places(
    cfg: SemanticCFG,
    ci: ResolvedCallInfo,
    callee_meta: ResolvedCalleeMeta,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    promoted_lambda_captures: Dict[UInt64, SliceSpan],
) -> BuiltCallArgs:
    """Constructs normalized `CallArgPlace`s and formal-to-actual origin
    substitutions for a resolved call site.
    """
    var res = BuiltCallArgs()
    ref specs = callee_meta.arg_specs
    var actual_types = List[TypeId]()
    var actual_origins = List[OriginId]()
    var formal_slots = List[Int]()
    var next_arg_idx: UInt32 = 0

    # 1. Receiver (`self` at formal slot 0)
    if ci.receiver_expr.is_valid():
        var rp = resolve_place(cfg, ci.receiver_expr, dm, origins, phase3)
        var rec_param_tid = specs[0].type_id if len(specs) > 0 else rp.type_id
        var rec_conv = lower_arg_convention(
            ci.receiver_convention,
            rec_param_tid if rec_param_tid.is_valid() else rp.type_id,
            False,
            dm,
        )
        var rec_ref_imm = False
        if ci.receiver_convention == ArgConvention.ref_arg:
            if param_ref_is_mut_ref(ci, 0, rec_param_tid, dm):
                rec_conv = LoweredArgConvention.mut_ref
            else:
                rec_conv = LoweredArgConvention.ref_param
                rec_ref_imm = param_ref_is_known_imm(ci, 0, rec_param_tid, dm)
        elif (
            rec_conv == LoweredArgConvention.imm_mem
            or rec_conv == LoweredArgConvention.pack_imm_mem
        ):
            rec_ref_imm = True

        var rec_top = Optional[OriginId](None)
        if rp.origin.is_valid() and not is_untracked_or_invalid_origin(
            origins, rp.origin
        ):
            if rec_conv == LoweredArgConvention.owned_mem:
                if rp.is_explicit_transfer:
                    rec_top = Optional[OriginId](rp.origin)
            elif (
                not rp.is_rvalue_temp
                or rec_conv == LoweredArgConvention.mut_mem
                or rec_conv == LoweredArgConvention.mut_ref
                or rec_conv == LoweredArgConvention.deinit_mem
            ):
                rec_top = Optional[OriginId](rp.origin)

        var rec_emb = resolve_arg_embedded_origins(
            cfg,
            ci.receiver_expr,
            rp.type_id,
            rec_param_tid,
            rp.origin,
            dm,
            origins,
            phase3,
            promoted_fn_captures,
            promoted_lambda_captures,
        )
        var rec_name = String("self")
        if len(specs) > 0 and specs[0].name_sym != 0:
            rec_name = String(dm.arenas.interner.resolve_ref(specs[0].name_sym))
        res.arg_names[next_arg_idx] = rec_name
        res.arg_is_unpack[next_arg_idx] = False
        res.places.append(
            CallArgPlace(
                next_arg_idx,
                0,
                rec_conv,
                False,
                rec_ref_imm,
                rec_top,
                rec_emb^,
                rp.type_id,
                False,
                ci.receiver_expr,
            )
        )
        actual_types.append(rp.type_id)
        actual_origins.append(rp.origin)
        formal_slots.append(0)
        next_arg_idx += 1

    # 2. Explicit arguments
    for ai in range(len(ci.args)):
        var ca = ci.args[ai].copy()
        if not ca.expr.is_valid():
            continue
        var ap = resolve_place(cfg, ca.expr, dm, origins, phase3)
        var p_tid = ap.type_id
        var p_name = "arg#" + String(ai)
        if ca.param_index >= 0 and ca.param_index < len(specs):
            if specs[ca.param_index].type_id.is_valid():
                p_tid = specs[ca.param_index].type_id
            if specs[ca.param_index].name_sym != 0:
                p_name = String(
                    dm.arenas.interner.resolve_ref(
                        specs[ca.param_index].name_sym
                    )
                )

        var elem_idx = next_arg_idx
        next_arg_idx += 1
        res.arg_names[elem_idx] = p_name
        res.arg_is_unpack[elem_idx] = ca.is_star_unpack

        if ca.is_variadic:
            var pack_conv = lower_arg_convention(
                ca.convention,
                ap.type_id if ap.type_id.is_valid() else p_tid,
                True,
                dm,
            )
            var elt_conv = pack_conv if ca.is_star_unpack else pack_conv.pack_elt_convention().or_else(
                pack_conv
            )
            var elt_ref_imm = (
                elt_conv == LoweredArgConvention.imm_mem
                or elt_conv == LoweredArgConvention.pack_imm_mem
            )
            var elt_top = Optional[OriginId](None)
            if ap.origin.is_valid() and not is_untracked_or_invalid_origin(
                origins, ap.origin
            ):
                if (
                    elt_conv == LoweredArgConvention.owned_mem
                    or elt_conv == LoweredArgConvention.pack_owned_mem
                ):
                    if ap.is_explicit_transfer:
                        elt_top = Optional[OriginId](ap.origin)
                elif (
                    not ap.is_rvalue_temp
                    or ca.is_star_unpack
                    or elt_conv == LoweredArgConvention.mut_mem
                    or elt_conv == LoweredArgConvention.pack_mut
                ):
                    elt_top = Optional[OriginId](ap.origin)
            var elt_emb = resolve_arg_embedded_origins(
                cfg,
                ca.expr,
                ap.type_id,
                p_tid,
                ap.origin,
                dm,
                origins,
                phase3,
                promoted_fn_captures,
                promoted_lambda_captures,
            )
            res.places.append(
                CallArgPlace(
                    elem_idx,
                    ca.param_index,
                    elt_conv,
                    ca.is_star_unpack,
                    elt_ref_imm,
                    elt_top,
                    elt_emb^,
                    ap.type_id,
                    True,
                    ca.expr,
                )
            )
            actual_types.append(ap.type_id)
            actual_origins.append(ap.origin)
            formal_slots.append(ca.param_index)
            continue

        var lconv = lower_arg_convention(
            ca.convention,
            p_tid if p_tid.is_valid() else ap.type_id,
            False,
            dm,
        )
        # Generic `T` callee parameter with concrete register-passable caller arg (`R7`)
        if (
            ca.convention == ArgConvention.imm
            and lconv == LoweredArgConvention.imm_mem
            and ap.type_id.is_valid()
        ):
            var concrete_conv = lower_arg_convention(
                ArgConvention.imm, ap.type_id, False, dm
            )
            if concrete_conv == LoweredArgConvention.imm_reg:
                lconv = LoweredArgConvention.imm_reg

        var ref_known_imm = False
        if ca.convention == ArgConvention.ref_arg:
            if param_ref_is_mut_ref(ci, ca.param_index, p_tid, dm):
                lconv = LoweredArgConvention.mut_ref
            else:
                lconv = LoweredArgConvention.ref_param
                ref_known_imm = param_ref_is_known_imm(
                    ci, ca.param_index, p_tid, dm
                )
        elif (
            lconv == LoweredArgConvention.imm_mem
            or lconv == LoweredArgConvention.pack_imm_mem
        ):
            ref_known_imm = True

        var a_top = Optional[OriginId](None)
        if ap.origin.is_valid() and not is_untracked_or_invalid_origin(
            origins, ap.origin
        ):
            if lconv == LoweredArgConvention.owned_mem:
                if ap.is_explicit_transfer:
                    a_top = Optional[OriginId](ap.origin)
            elif (
                not ap.is_rvalue_temp
                or lconv == LoweredArgConvention.mut_mem
                or lconv == LoweredArgConvention.mut_ref
                or lconv == LoweredArgConvention.deinit_mem
                or lconv == LoweredArgConvention.by_ref_result
            ):
                a_top = Optional[OriginId](ap.origin)

        var a_emb = resolve_arg_embedded_origins(
            cfg,
            ca.expr,
            ap.type_id,
            p_tid,
            ap.origin,
            dm,
            origins,
            phase3,
            promoted_fn_captures,
            promoted_lambda_captures,
        )
        res.places.append(
            CallArgPlace(
                elem_idx,
                ca.param_index,
                lconv,
                ca.is_star_unpack,
                ref_known_imm,
                a_top,
                a_emb^,
                ap.type_id,
                False,
                ca.expr,
            )
        )
        actual_types.append(ap.type_id)
        actual_origins.append(ap.origin)
        formal_slots.append(ca.param_index)

    res.origin_subst = build_call_origin_subst(
        ci, callee_meta, actual_types, actual_origins, formal_slots, dm, origins
    )
    return res^
