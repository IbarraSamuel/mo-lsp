"""Leaf conditional-conformance & Indexer-constraint helpers for `sema/traits.mojo`."""

from std.collections import List, Optional
from mo_check.eval.comptime_cf import is_floating_dtype_code
from mo_check.ir.decls import DeclKind
from mo_check.ir.ids import (
    ParamExprId,
    TraitRefId,
    TypeId,
)
from mo_check.ir.param_expr import PValue
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.loader.decl_bridge import DeclMaterializer


def _tr_unwrap_dtype_pe(
    dm: DeclMaterializer, pe: ParamExprId
) -> Optional[UInt16]:
    var cur = pe
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return None
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(iu, _) | .downcast(iu, _) | .value(
                .symbolic_param_expr(iu)
            ):
                cur = iu
            case .value(.dtype_val(dt)):
                return dt
            case .value(.struct_val(sv_t_dt, fspan)):
                if fspan.count == 1 and dm.arenas.types.is_std_dtype_type(
                    sv_t_dt
                ):
                    var flds = dm.arenas.param_exprs._snapshot_args(fspan)
                    if len(flds) == 1:
                        cur = flds[0]
                        continue
                return None
            case _:
                return None
    return None


def _tr_unwrap_int_pe(dm: DeclMaterializer, pe: ParamExprId) -> Optional[Int64]:
    var cur = pe
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return None
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(iu, _) | .downcast(iu, _) | .value(
                .symbolic_param_expr(iu)
            ):
                cur = iu
            case .value(.int_val(iv, _)):
                return iv
            case .value(.struct_val(sv_t_int, fspan)):
                if (
                    fspan.count == 1
                    and dm.arenas.types.is_std_int_or_simd_type(sv_t_int)
                ):
                    var flds = dm.arenas.param_exprs._snapshot_args(fspan)
                    if len(flds) == 1:
                        cur = flds[0]
                        continue
                return None
            case _:
                return None
    return None


def _tr_simd_fails_indexer(
    dm: DeclMaterializer, c_tid: TypeId, trait_ref: TraitRefId
) -> Bool:
    var td = dm.arenas.traits.get(trait_ref).decl
    var hops = 0
    while (
        hops < 8
        and dm.arenas.decls.is_valid_id(td)
        and dm.arenas.decls.get_entry(td).kind == DeclKind.import_decl
    ):
        if case .some(ntd) = dm.import_resolved_target.get(td):
            td = ntd
        else:
            break
        hops += 1
    if not dm.arenas.std_symbols.has_trait_bit(
        td, StdSymbols.TRAIT_BIT_INDEXER
    ):
        return False
    match dm.arenas.types.get(c_tid).kind:
        case .pop_float_literal_type():
            return True
        case .mlir_int_type(bw_idx, _):
            return bw_idx == 1
        case .simd_type(dt_e, sz_e):
            if case .some(dt) = _tr_unwrap_dtype_pe(dm, dt_e):
                if is_floating_dtype_code(dt) or dt == 1:
                    return True
            if case .some(sz) = _tr_unwrap_int_pe(dm, sz_e):
                if sz != 1:
                    return True
            return False
        case .struct_type(sd_raw, pspan):
            var sd = sd_raw
            var sh = 0
            while (
                sh < 8
                and dm.arenas.decls.is_valid_id(sd)
                and dm.arenas.decls.get_entry(sd).kind == DeclKind.import_decl
            ):
                if case .some(nsd) = dm.import_resolved_target.get(sd):
                    sd = nsd
                else:
                    break
                sh += 1
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if sk == StdSymbolKind.bool_type or StdSymbols.is_any_float_kind(
                sk
            ):
                return True
            if sk == StdSymbolKind.simd:
                var pv = dm.arenas.types.param_slice_view(pspan)
                if len(pv) >= 2:
                    if case .some(dt) = _tr_unwrap_dtype_pe(dm, pv[0]):
                        if is_floating_dtype_code(dt) or dt == 1:
                            return True
                    if case .some(sz) = _tr_unwrap_int_pe(dm, pv[1]):
                        if sz != 1:
                            return True
            elif sk == StdSymbolKind.scalar:
                var pv = dm.arenas.types.param_slice_view(pspan)
                if len(pv) >= 1:
                    if case .some(dt) = _tr_unwrap_dtype_pe(dm, pv[0]):
                        if is_floating_dtype_code(dt) or dt == 1:
                            return True
            return False
        case _:
            return False


def _collect_cond_param_struct_tids_pe(
    dm: DeclMaterializer, pe: ParamExprId, mut out: List[TypeId], depth: Int
):
    if (
        depth > 8
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(v):
            _collect_cond_param_struct_tids_pv(dm, v, out, depth + 1)
        case .type_param(et0, _):
            out.append(et0)
        case .unpacked(inner) | .upcast(inner, _) | .downcast(inner, _):
            _collect_cond_param_struct_tids_pe(dm, inner, out, depth + 1)
        case .param_list_concat(cspan, _):
            var cvs = dm.arenas.param_exprs._snapshot_args(cspan)
            for ci in range(len(cvs)):
                _collect_cond_param_struct_tids_pe(dm, cvs[ci], out, depth + 1)
        case _:
            pass


def _collect_cond_param_struct_tids_pv(
    dm: DeclMaterializer, pv: PValue, mut out: List[TypeId], depth: Int
):
    if depth > 8:
        return
    match pv:
        case .type_val(t0) | .singleton_val(t0):
            out.append(t0)
        case .symbolic_param_expr(inner_pe):
            _collect_cond_param_struct_tids_pe(dm, inner_pe, out, depth + 1)
        case .param_list_val(_, esp):
            var els = dm.arenas.param_exprs._snapshot_args(esp)
            for eli in range(len(els)):
                _collect_cond_param_struct_tids_pe(dm, els[eli], out, depth + 1)
        case .struct_val(sv_tid, _):
            out.append(sv_tid)
            var svc = dm.arenas.types.resolve_canonical(sv_tid)
            if svc.is_valid() and Int(svc.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(_, sv_ps) = dm.arenas.types.get(svc).kind:
                    var sv_pv = dm.arenas.types.param_slice_view(sv_ps)
                    for svi in range(len(sv_pv)):
                        _collect_cond_param_struct_tids_pe(
                            dm, sv_pv[svi], out, depth + 1
                        )
        case _:
            pass


def _collect_cond_param_struct_tids(
    dm: DeclMaterializer, pv: PValue
) -> List[TypeId]:
    """Collects all `TypeId`s carried by a bound struct parameter `PValue`,
    including elements inside variadic `param_list_val` / `param_list_concat` /
    `TypeList` packs, so their conformances are registered before evaluating
    conditional `where` clauses."""
    var out = List[TypeId]()
    _collect_cond_param_struct_tids_pv(dm, pv, out, 0)
    return out^
