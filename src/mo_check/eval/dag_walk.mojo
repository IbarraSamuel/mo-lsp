"""Tier-2 DeclMaterializer-aware DAG walker and cached IR predicate helpers.

Reuses `mo_check.ir.transform`'s exhaustive `dag_push_*_children` and
`dag_rebuild_*` primitives (zero duplicated match arms across all 43 TypeKind,
25 ParamExprNode, 23 PValue, 12 OriginNode, 3 OriginMutability, and TraitRefNode
variants) while keeping `DeclMaterializer` un-aliased during alias/projection
callbacks.
"""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.memory import Pointer
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclArena, DeclKind, DeclOriginSource
from mo_check.ir.ids import (
    DeclId,
    OriginId,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TypeId,
)
from mo_check.ir.origins import OriginArena
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.traits_ir import ConstraintArena, TraitRefArena
from mo_check.ir.transform import (
    DAG_KIND_ORIGIN,
    DAG_KIND_PE,
    DAG_KIND_TRAIT_REF,
    DAG_KIND_TYPE,
    DagMemo,
    DagWorkItem,
    IrPredicateHook,
    dag_memo_key,
    dag_push_origin_children,
    dag_push_pe_children,
    dag_push_trait_ref_children,
    dag_push_type_children,
    dag_rebuild_origin,
    dag_rebuild_pe,
    dag_rebuild_trait_ref,
    dag_rebuild_type,
    dag_visit_key,
    run_ir_predicate,
    run_ir_predicate_cached,
)
from mo_check.ir.types import TypeArena, TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer


trait DmDagResolveHook:
    """DM-mutating post-hooks for `resolve_mojo_source_dag_iter`."""

    def on_param_decl_ref(
        self,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        cur_pe: ParamExprId,
        alias_decl: DeclId,
    ) -> ParamExprId:
        ...

    def on_struct_extract_named(
        self,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        base_pe: ParamExprId,
        member_sym: UInt32,
        fallback_pe: ParamExprId,
        alias_depth: Int,
    ) -> ParamExprId:
        ...

    def on_type_projection(
        self,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        cur_ct: TypeId,
        base_t: TypeId,
        member_decl: DeclId,
        arg_pe: ParamExprId,
        alias_depth: Int,
    ) -> Optional[TypeId]:
        ...

    def on_apply(
        self,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        fn_pe: ParamExprId,
        args_span: SliceSpan,
        fallback_pe: ParamExprId,
        alias_depth: Int,
    ) -> ParamExprId:
        ...


def _is_child_clean_dm(
    item: DagWorkItem,
    dm: DeclMaterializer,
    local_clean: Set[UInt64],
) -> Bool:
    if item.kind == DAG_KIND_PE:
        var pid = ParamExprId(item.raw_id)
        if not pid.is_valid() or Int(pid.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return True
        if pid in dm.clean_no_alias_pes:
            return True
        return dag_visit_key(DAG_KIND_PE, 0, pid.raw, False) in local_clean
    if item.kind == DAG_KIND_TYPE:
        var tid = TypeId(item.raw_id)
        if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
            return True
        var ct = dm.arenas.types.resolve_canonical(tid)
        if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
            return True
        if ct in dm.clean_no_proj_types:
            return True
        return dag_visit_key(DAG_KIND_TYPE, 0, ct.raw, False) in local_clean
    if item.kind == DAG_KIND_ORIGIN:
        var oid = OriginId(item.raw_id)
        if not oid.is_valid() or Int(oid.raw) >= Int(dm.arenas.origins.count()):
            return True
        return dag_visit_key(DAG_KIND_ORIGIN, 0, oid.raw, False) in local_clean
    if item.kind == DAG_KIND_TRAIT_REF:
        var tr = TraitRefId(item.raw_id)
        if not tr.is_valid() or Int(tr.raw) >= Int(dm.arenas.traits.count()):
            return True
        return (
            dag_visit_key(DAG_KIND_TRAIT_REF, 0, tr.raw, False) in local_clean
        )
    return True


def _record_pushed_children(
    work: List[DagWorkItem],
    child_start: Int,
    mut child_items_flat: List[DagWorkItem],
    mut parent_frames: List[Tuple[Int, Int]],
):
    var flat_start = len(child_items_flat)
    for i in range(child_start, len(work)):
        child_items_flat.append(work[i])
    parent_frames.append((flat_start, len(child_items_flat)))


def _pop_all_children_clean(
    dm: DeclMaterializer,
    local_clean: Set[UInt64],
    mut child_items_flat: List[DagWorkItem],
    mut parent_frames: List[Tuple[Int, Int]],
) -> Bool:
    var frame = parent_frames.pop()
    var f_start = frame[0]
    var f_end = frame[1]
    var all_clean = True
    for i in range(f_start, f_end):
        if not _is_child_clean_dm(child_items_flat[i], dm, local_clean):
            all_clean = False
            break
    child_items_flat.shrink(f_start)
    return all_clean


def resolve_mojo_source_dag_iter[
    H: DmDagResolveHook
](
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    start_is_type: Bool,
    start_raw: UInt32,
    hook: H,
    alias_depth: Int = 0,
) -> Tuple[TypeId, ParamExprId]:
    """Iterative O(|V|) DAG resolver for `mojo_source` alias refs and
    parameterized struct-scoped type projections, accelerated by persistent
    `dm.clean_no_proj_types` / `dm.clean_no_alias_pes` sets.
    """
    if alias_depth > 16:
        if start_is_type:
            return (TypeId(start_raw), ParamExprId.INVALID)
        return (TypeId.INVALID, ParamExprId(start_raw))

    if start_is_type:
        var tid0 = TypeId(start_raw)
        if not tid0.is_valid() or Int(tid0.raw) >= Int(dm.arenas.types.count()):
            return (tid0, ParamExprId.INVALID)
        var ct0 = dm.arenas.types.resolve_canonical(tid0)
        if not ct0.is_valid() or Int(ct0.raw) >= Int(dm.arenas.types.count()):
            return (tid0, ParamExprId.INVALID)
        if ct0 in dm.clean_no_proj_types:
            return (tid0, ParamExprId.INVALID)
    else:
        var pe0 = ParamExprId(start_raw)
        if not pe0.is_valid() or Int(pe0.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return (TypeId.INVALID, pe0)
        if pe0 in dm.clean_no_alias_pes:
            return (TypeId.INVALID, pe0)

    var work = List[DagWorkItem]()
    var memo = DagMemo()
    var visiting = Set[UInt64]()
    var local_clean = Set[UInt64]()
    var child_items_flat = List[DagWorkItem]()
    var parent_frames = List[Tuple[Int, Int]]()

    if start_is_type:
        var ct0 = dm.arenas.types.resolve_canonical(TypeId(start_raw))
        work.append(DagWorkItem(DAG_KIND_TYPE, 0, ct0.raw, False))
    else:
        work.append(DagWorkItem(DAG_KIND_PE, 0, start_raw, False))

    while len(work) > 0:
        var item = work.pop()
        var k = item.kind
        var raw = item.raw_id
        var is_post = item.is_post

        if k == DAG_KIND_PE:
            var cur_pe = ParamExprId(raw)
            if not cur_pe.is_valid() or Int(cur_pe.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            var mkey = dag_memo_key(0, cur_pe.raw, False)
            var vkey = dag_visit_key(DAG_KIND_PE, 0, cur_pe.raw, False)
            if not is_post:
                if (
                    cur_pe in dm.clean_no_alias_pes
                    or mkey in memo.pe_memo
                    or vkey in visiting
                ):
                    continue
                visiting.add(vkey)
                work.append(DagWorkItem(DAG_KIND_PE, 0, cur_pe.raw, True))
                var c_start = len(work)
                dag_push_pe_children(
                    cur_pe,
                    0,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    work,
                )
                _record_pushed_children(
                    work, c_start, child_items_flat, parent_frames
                )
            else:
                visiting.discard(vkey)
                var all_ch_clean = _pop_all_children_clean(
                    dm, local_clean, child_items_flat, parent_frames
                )
                if mkey in memo.pe_memo:
                    continue
                var node = dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]
                var is_self_clean = True
                var res_pe = cur_pe
                var handled = False

                match node:
                    case .param_decl_ref(ad0, _):
                        var cur_ad = ad0
                        var saw_import = False
                        for _ in range(8):
                            if (
                                dm.arenas.decls.is_valid_id(cur_ad)
                                and dm.arenas.decls.get_entry(cur_ad).kind
                                == DeclKind.import_decl
                            ):
                                saw_import = True
                                if case .some(ntd) = (
                                    dm.import_resolved_target.get(cur_ad)
                                ):
                                    cur_ad = ntd
                                    continue
                            break
                        if dm.arenas.decls.is_valid_id(cur_ad):
                            var ce = dm.arenas.decls.get_entry(cur_ad).copy()
                            if ce.kind == DeclKind.alias_decl:
                                is_self_clean = False
                                if (
                                    ce.source_kind
                                    == DeclOriginSource.mojo_source
                                    and not ce.is_erroneous
                                ):
                                    var rebuilt_dr = dag_rebuild_pe(
                                        cur_pe,
                                        0,
                                        False,
                                        True,
                                        memo,
                                        dm.arenas.types,
                                        dm.arenas.param_exprs,
                                        dm.arenas.origins,
                                    )
                                    res_pe = hook.on_param_decl_ref(
                                        dm, diag, rebuilt_dr, cur_ad
                                    )
                                    handled = True
                            elif saw_import or ce.kind == DeclKind.import_decl:
                                is_self_clean = False
                    case .struct_extract_named(base_pe, msym, _):
                        var base_c = base_pe
                        var msym_c = msym
                        var nb = memo.lookup_pe(0, base_c, False)
                        var rebuilt_se = dag_rebuild_pe(
                            cur_pe,
                            0,
                            False,
                            True,
                            memo,
                            dm.arenas.types,
                            dm.arenas.param_exprs,
                            dm.arenas.origins,
                        )
                        res_pe = hook.on_struct_extract_named(
                            dm, diag, nb, msym_c, rebuilt_se, alias_depth
                        )
                        if res_pe != cur_pe or len(dm.active_decls.frames) > 0:
                            is_self_clean = False
                        handled = True
                    case .struct_extract(se_b, se_fidx, _):
                        var se_bc = se_b
                        var se_fi = Int(se_fidx)
                        var nb_se = memo.lookup_pe(0, se_bc, False)
                        if nb_se.is_valid() and Int(nb_se.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            if case .value(.struct_val(_, sv_fsp)) = (
                                dm.arenas.param_exprs.nodes[Int(nb_se.raw)]
                            ):
                                var sv_fv = dm.arenas.param_exprs.args_view(
                                    sv_fsp
                                )
                                if se_fi >= 0 and se_fi < len(sv_fv):
                                    res_pe = sv_fv[se_fi]
                                    is_self_clean = False
                                    handled = True
                    case .apply(_, _, _):
                        var rebuilt_app = dag_rebuild_pe(
                            cur_pe,
                            0,
                            False,
                            True,
                            memo,
                            dm.arenas.types,
                            dm.arenas.param_exprs,
                            dm.arenas.origins,
                        )
                        if rebuilt_app.is_valid() and Int(
                            rebuilt_app.raw
                        ) < len(dm.arenas.param_exprs.nodes):
                            if case .apply(nfn_a, nasp_a, _) = (
                                dm.arenas.param_exprs.nodes[
                                    Int(rebuilt_app.raw)
                                ]
                            ):
                                var nfn_ac = nfn_a
                                var nasp_ac = nasp_a
                                var app_res = hook.on_apply(
                                    dm,
                                    diag,
                                    nfn_ac,
                                    nasp_ac,
                                    rebuilt_app,
                                    alias_depth,
                                )
                                res_pe = app_res
                                handled = True
                        if res_pe != cur_pe or len(dm.active_decls.frames) > 0:
                            is_self_clean = False
                    case .param_op(op_r, args_sp_r, _):
                        if op_r == ParamOpCode.select and args_sp_r.count == 3:
                            var abase_s = Int(args_sp_r.start)
                            if abase_s + 3 <= len(
                                dm.arenas.param_exprs.arg_pool
                            ):
                                var s0 = dm.arenas.param_exprs.arg_pool[abase_s]
                                var s1 = dm.arenas.param_exprs.arg_pool[
                                    abase_s + 1
                                ]
                                var s2 = dm.arenas.param_exprs.arg_pool[
                                    abase_s + 2
                                ]
                                var sa0 = memo.lookup_pe(0, s0, False)
                                var sa1 = memo.lookup_pe(0, s1, False)
                                var sa2 = memo.lookup_pe(0, s2, False)
                                if sa0.is_valid() and Int(sa0.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    if case .value(.bool_val(sel_b)) = (
                                        dm.arenas.param_exprs.nodes[
                                            Int(sa0.raw)
                                        ]
                                    ):
                                        res_pe = sa1 if sel_b else sa2
                                        is_self_clean = False
                                        handled = True
                        elif op_r == ParamOpCode.add and args_sp_r.count == 2:
                            var abase = Int(args_sp_r.start)
                            if abase + 2 <= len(dm.arenas.param_exprs.arg_pool):
                                var r0 = dm.arenas.param_exprs.arg_pool[abase]
                                var r1 = dm.arenas.param_exprs.arg_pool[
                                    abase + 1
                                ]
                                var a0 = memo.lookup_pe(0, r0, False)
                                var a1 = memo.lookup_pe(0, r1, False)
                                if (
                                    (a0 != r0 or a1 != r1)
                                    and a0.is_valid()
                                    and a1.is_valid()
                                    and Int(a0.raw)
                                    < len(dm.arenas.param_exprs.nodes)
                                    and Int(a1.raw)
                                    < len(dm.arenas.param_exprs.nodes)
                                ):
                                    if case .value(.string_val(lsym_r)) = (
                                        dm.arenas.param_exprs.nodes[Int(a0.raw)]
                                    ):
                                        if case .value(.string_val(rsym_r)) = (
                                            dm.arenas.param_exprs.nodes[
                                                Int(a1.raw)
                                            ]
                                        ):
                                            var cat_r = String(
                                                dm.arenas.interner.resolve_ref(
                                                    lsym_r
                                                )
                                            ) + String(
                                                dm.arenas.interner.resolve_ref(
                                                    rsym_r
                                                )
                                            )
                                            res_pe = dm.arenas.param_exprs.intern(
                                                ParamExprNode.value(
                                                    PValue.string_val(
                                                        dm.arenas.interner.intern(
                                                            cat_r
                                                        )
                                                    )
                                                )
                                            )
                                            handled = True
                    case .value(.symbolic_param_expr(inner_s)):
                        var nr = memo.lookup_pe(0, inner_s, False)
                        if nr != inner_s:
                            res_pe = nr
                            handled = True
                    case _:
                        pass

                if not handled:
                    res_pe = dag_rebuild_pe(
                        cur_pe,
                        0,
                        False,
                        True,
                        memo,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                    )

                memo.pe_memo[mkey] = res_pe
                if is_self_clean and all_ch_clean and res_pe == cur_pe:
                    local_clean.add(vkey)
                    dm.clean_no_alias_pes.add(cur_pe)

        elif k == DAG_KIND_TYPE:
            var cur_tid = TypeId(raw)
            if not cur_tid.is_valid() or Int(cur_tid.raw) >= Int(
                dm.arenas.types.count()
            ):
                continue
            var cur_ct = dm.arenas.types.resolve_canonical(cur_tid)
            if not cur_ct.is_valid() or Int(cur_ct.raw) >= Int(
                dm.arenas.types.count()
            ):
                continue
            var mkey = dag_memo_key(0, cur_ct.raw, False)
            var vkey = dag_visit_key(DAG_KIND_TYPE, 0, cur_ct.raw, False)
            if not is_post:
                if (
                    cur_ct in dm.clean_no_proj_types
                    or mkey in memo.type_memo
                    or vkey in visiting
                ):
                    continue
                visiting.add(vkey)
                work.append(DagWorkItem(DAG_KIND_TYPE, 0, cur_ct.raw, True))
                var c_start = len(work)
                dag_push_type_children(
                    cur_ct,
                    0,
                    dm.arenas.types,
                    dm.arenas.constraints,
                    work,
                )
                _record_pushed_children(
                    work, c_start, child_items_flat, parent_frames
                )
            else:
                visiting.discard(vkey)
                var all_ch_clean = _pop_all_children_clean(
                    dm, local_clean, child_items_flat, parent_frames
                )
                if mkey in memo.type_memo:
                    continue
                var tk = dm.arenas.types.get(cur_ct).kind
                var is_self_clean = True
                var res_t = cur_ct
                var handled = False

                if case .type_projection(base_t, member_d, mem_pe) = tk:
                    is_self_clean = False
                    var base_c = base_t
                    var md_c = member_d
                    var mpe_c = mem_pe
                    var nb = memo.lookup_type(dm.arenas.types, 0, base_c, False)
                    var nmpe = memo.lookup_pe(
                        0, mpe_c, False
                    ) if mpe_c.is_valid() else mpe_c
                    if case .some(proj_t) = hook.on_type_projection(
                        dm, diag, cur_ct, nb, md_c, nmpe, alias_depth
                    ):
                        res_t = proj_t
                        handled = True
                    elif not md_c.is_valid() and nmpe.is_valid():
                        var pe_u = nmpe
                        var pe_u_hops = 0
                        while (
                            pe_u_hops < 8
                            and pe_u.is_valid()
                            and Int(pe_u.raw) < len(dm.arenas.param_exprs.nodes)
                        ):
                            pe_u_hops += 1
                            var pn_u = dm.arenas.param_exprs.nodes[
                                Int(pe_u.raw)
                            ]
                            if case .downcast(in_pe, _) = pn_u:
                                pe_u = in_pe
                            elif case .upcast(in_pe, _) = pn_u:
                                pe_u = in_pe
                            else:
                                break
                        if pe_u.is_valid() and Int(pe_u.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            var ext_t = TypeId.INVALID
                            match dm.arenas.param_exprs.nodes[Int(pe_u.raw)]:
                                case .value(.type_val(rt_tp)) | .value(
                                    .singleton_val(rt_tp)
                                ) | .type_param(rt_tp, _):
                                    ext_t = dm.arenas.types.resolve_canonical(
                                        rt_tp
                                    )
                                case _:
                                    pass
                            if (
                                ext_t.is_valid()
                                and ext_t != cur_ct
                                and ext_t != dm.arenas.types.type_type()
                                and ext_t != dm.arenas.types.non_struct_type()
                            ):
                                res_t = ext_t
                                handled = True

                if not handled:
                    res_t = dag_rebuild_type(
                        cur_ct,
                        0,
                        False,
                        memo,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.constraints,
                    )

                memo.type_memo[mkey] = res_t
                if is_self_clean and all_ch_clean and res_t == cur_ct:
                    local_clean.add(vkey)
                    dm.clean_no_proj_types.add(cur_ct)

        elif k == DAG_KIND_ORIGIN:
            var oid = OriginId(raw)
            if not oid.is_valid() or Int(oid.raw) >= Int(
                dm.arenas.origins.count()
            ):
                continue
            var mkey = dag_memo_key(0, oid.raw, False)
            var vkey = dag_visit_key(DAG_KIND_ORIGIN, 0, oid.raw, False)
            if not is_post:
                if mkey in memo.origin_memo or vkey in visiting:
                    continue
                visiting.add(vkey)
                work.append(DagWorkItem(DAG_KIND_ORIGIN, 0, oid.raw, True))
                var c_start = len(work)
                dag_push_origin_children(oid, 0, dm.arenas.origins, work)
                _record_pushed_children(
                    work, c_start, child_items_flat, parent_frames
                )
            else:
                visiting.discard(vkey)
                var all_ch_clean = _pop_all_children_clean(
                    dm, local_clean, child_items_flat, parent_frames
                )
                if mkey in memo.origin_memo:
                    continue
                var res_o = dag_rebuild_origin(
                    oid,
                    0,
                    False,
                    memo,
                    dm.arenas.origins,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                )
                memo.origin_memo[mkey] = res_o
                if all_ch_clean and res_o == oid:
                    local_clean.add(vkey)

        elif k == DAG_KIND_TRAIT_REF:
            var tref = TraitRefId(raw)
            if not tref.is_valid() or Int(tref.raw) >= Int(
                dm.arenas.traits.count()
            ):
                continue
            var mkey = dag_memo_key(0, tref.raw, False)
            var vkey = dag_visit_key(DAG_KIND_TRAIT_REF, 0, tref.raw, False)
            if not is_post:
                if mkey in memo.trait_memo or vkey in visiting:
                    continue
                var tn_p = dm.arenas.traits.get(tref).params
                var tn_i = dm.arenas.traits.get(tref).immediate_parents
                var tn_c = dm.arenas.traits.get(tref).canonical_ancestors
                if tn_p.is_empty() and tn_i.is_empty() and tn_c.is_empty():
                    memo.trait_memo[mkey] = tref
                    local_clean.add(vkey)
                    continue
                visiting.add(vkey)
                work.append(DagWorkItem(DAG_KIND_TRAIT_REF, 0, tref.raw, True))
                var c_start = len(work)
                dag_push_trait_ref_children(
                    tref, 0, dm.arenas.types, dm.arenas.traits, work
                )
                _record_pushed_children(
                    work, c_start, child_items_flat, parent_frames
                )
            else:
                visiting.discard(vkey)
                var all_ch_clean = _pop_all_children_clean(
                    dm, local_clean, child_items_flat, parent_frames
                )
                if mkey in memo.trait_memo:
                    continue
                var res_tr = dag_rebuild_trait_ref(
                    tref, 0, False, memo, dm.arenas.types, dm.arenas.traits
                )
                memo.trait_memo[mkey] = res_tr
                if all_ch_clean and res_tr == tref:
                    local_clean.add(vkey)

    if start_is_type:
        var tid0 = TypeId(start_raw)
        return (
            memo.lookup_type(dm.arenas.types, 0, tid0, False),
            ParamExprId.INVALID,
        )
    var pe0 = ParamExprId(start_raw)
    return (TypeId.INVALID, memo.lookup_pe(0, pe0, False))


# ==============================================================================
# Cached O(|V|) Bound Symbolicity Predicate (Eliminates O(N^2) on Pair[U_N, U_N])
# ==============================================================================


struct _IsSymbolicForBoundPredHook[decls_o: ImmOrigin](IrPredicateHook):
    """Exact predicate matching `overload.mojo:_is_symbolic_type_for_bound`."""

    var decls: Pointer[DeclArena, Self.decls_o]

    def __init__(
        out self, decls: Pointer[DeclArena, Self.decls_o]
    ) __accesses(none Self.decls_o):
        self.decls = decls

    def ignore_meta_type_slots(self) -> Bool __accesses(none Self.decls_o):
        return True

    def check_type(
        self,
        tid: TypeId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        match types.get(tid).kind:
            case (
                .param_index_type(_, _)
                | .param_decl_type(_)
                | .type_projection(_, _, _)
                | .mlir_deferred_type(_)
                | .error_type(_)
                | .type_type()
                | .trait_type(_)
                | .trait_intersection(_)
                | .some_trait(_)
                | .meta_type(_)
            ):
                return True
            case .struct_type(sd, _):
                if (
                    not self.decls[].is_valid_id(sd)
                    or self.decls[].get_entry(sd).is_erroneous
                ):
                    return True
                return None
            case .ref_type(inner, _, _) | .pointer_type(inner, _, _):
                if not inner.is_valid():
                    return True
                return None
            case .tuple_type(_) | .simd_type(_, _):
                return None
            case _:
                return False

    def check_pe(
        self,
        pid: ParamExprId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool] __accesses(none Self.decls_o):
        match exprs.nodes[Int(pid.raw)]:
            case (
                .param_index_ref(_, _, _)
                | .param_decl_ref(_, _)
                | .param_op(_, _, _)
                | .apply(_, _, _)
                | .unpacked(_)
                | .quote_node(_)
            ):
                return True
            case (
                .upcast(_, _)
                | .downcast(_, _)
                | .value(.symbolic_param_expr(_))
                | .value(.type_val(_))
                | .value(.singleton_val(_))
                | .type_param(_, _)
                | .value(.param_list_val(_, _))
                | .param_list_concat(_, _)
                | .value(.struct_val(_, _))
            ):
                return None
            case _:
                return False

    def check_origin(
        self,
        oid: OriginId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool] __accesses(none Self.decls_o):
        return False

    def check_trait_ref(
        self,
        tref: TraitRefId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool] __accesses(none Self.decls_o):
        return False


def is_symbolic_type_for_bound(dm: DeclMaterializer, tid: TypeId) -> Bool:
    """Uncached O(|V|) DAG check for whether `tid` contains any symbolic/unbound param.
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return True
    var hook = _IsSymbolicForBoundPredHook(Pointer(to=dm.arenas.decls))
    return run_ir_predicate(
        DAG_KIND_TYPE,
        tid.raw,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        hook,
    )


def is_symbolic_type_cached(
    dm: DeclMaterializer,
    tid: TypeId,
    mut clean_non_symbolic_types: Set[TypeId],
    mut clean_non_symbolic_pes: Set[ParamExprId],
) -> Bool:
    """Bottom-up cached O(|V|) amortized O(1) symbolicity check for bound enforcement.
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return True
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return True
    if ct in clean_non_symbolic_types:
        return False
    var hook = _IsSymbolicForBoundPredHook(Pointer(to=dm.arenas.decls))
    return run_ir_predicate_cached(
        DAG_KIND_TYPE,
        ct.raw,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        hook,
        clean_non_symbolic_types,
        clean_non_symbolic_pes,
    )
